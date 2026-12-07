# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone MoE-layer batch-invariance micro-tests for Muse Spark NVFP4.

Exercises `MuseMoERunner` + `MuseSparkModelOptNvFp4FusedMoE` +
`CutlassExpertsFp4` + `MusePostExpertFinalize` (CuTeDSL RMSNorm) directly
without spinning up a full vLLM engine:
- CPU unit tests for split `w1`/`w3` scale-folding algebra and BI backend
  selection / deployment guards.
- Blackwell (SM100+) GPU micro-tests checking bitwise `M=1` vs `M=N` parity
  at both tiny CI (`I=256`) and full production (`I=4096`) Muse Spark shapes
  (`E=256, H=4096, top_k=8`), row permutations, repeated launches, FP32
  split-scale numeric accuracy, 4-way EP with all-remote/padding `-1` slots,
  CUDA graph capture + RL weight reload, and untouched BI-off default mode.
"""

from __future__ import annotations

import functools

import pytest
import torch
import torch.nn.functional as F

import vllm.envs as envs
from tests.v1.determinism.muse_spark_tiny import (
    _E2M1_MIDPOINTS,
    _FP4_MAX,
    _FP8_E4M3_MAX,
    _NVFP4_GROUP_SIZE,
)
from vllm.config import (
    KernelConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    nvfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
    CutlassExpertsFp4,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    make_nvfp4_moe_kernel,
)
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
    swizzle_blockscale,
)
from vllm.models.muse_spark.common.layers import MuseSparkRMSNormWithInputScale
from vllm.models.muse_spark.nvidia.muse_moe_runner import (
    MusePostExpertFinalize,
    MuseSparkModelOptNvFp4FusedMoE,
    MuseSparkMoEConfig,
    MuseSparkTrtLlmNvFp4Experts,
)
from vllm.platforms import current_platform

_IS_SM100 = current_platform.is_cuda() and current_platform.is_device_capability_family(
    100
)
_REQUIRES_SM100 = pytest.mark.skipif(
    not _IS_SM100,
    reason="Muse Spark BI NVFP4 MoE micro-test requires Blackwell (SM100/SM103)",
)


# ---------------------------------------------------------------------------
# CPU unit tests (runnable anywhere without a GPU)
# ---------------------------------------------------------------------------


def _quantize_nvfp4_block16_cpu(
    x: torch.Tensor, gscale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference per-block-16 NVFP4 quantization matching `nvfp4_utils.cuh`.

    Args:
        x: `[E, M, K]` float32 tensor.
        gscale: `[E]` float32 global quantization multiplier (`1 / a_scale`).

    Returns:
        `(q_dequant, sf_e4m3)` where `q_dequant` is `[E, M, K]` E2M1 values
        (already multiplied by `sf_e4m3`, before `1 / gscale`) and `sf_e4m3`
        is `[E, M, K // 16]` float8_e4m3fn block scales.

    """
    e, m, k = x.shape
    blocks = x.view(e, m, k // _NVFP4_GROUP_SIZE, _NVFP4_GROUP_SIZE)
    amax = blocks.abs().amax(dim=-1)
    sf_f32 = amax * (gscale[:, None, None] / _FP4_MAX)
    sf_e4m3 = sf_f32.clamp(max=_FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    sf_val = sf_e4m3.float()
    # Match `outputScale = 1 / (sf_val / gscale)`
    scale_inv = torch.where(sf_val > 0, gscale[:, None, None] / sf_val, 0.0)
    scaled = blocks * scale_inv[..., None]
    sign = torch.where(scaled < 0, -1.0, 1.0)
    mag_idx = torch.bucketize(scaled.abs().clamp(max=_FP4_MAX), _E2M1_MIDPOINTS)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    e2m1 = torch.where(mag_idx == 0, 0.0, sign * levels[mag_idx])
    return (e2m1 * sf_val[..., None]).view(e, m, k), sf_e4m3


def test_split_w1_w3_scale_folding_algebra():
    """Folding `w3_s2 / w1_s2` into `a2_gscale` matches exact split-scale math.

    Verifies that keeping `g1_alphas = a13 * w1_s2` exact for the SiLU gate
    and setting `a2_gscale = (w3_s2 / w1_s2) / a2` yields identical E4M3 block
    scales and E2M1 codes for the intermediate activation and matches the
    separate-scale reference even under 5x `w3_s2 / w1_s2` skew, while
    dropping the ratio breaks GEMM2 accuracy.
    """
    gen = torch.Generator().manual_seed(20261207)
    num_experts, m, hidden_i = 16, 4, 64

    raw_gate = torch.randn((num_experts, m, hidden_i), generator=gen) * 20.0
    raw_up = torch.randn((num_experts, m, hidden_i), generator=gen) * 20.0
    a13 = torch.rand((num_experts,), generator=gen) * 0.5 + 0.5
    a2 = torch.rand((num_experts,), generator=gen) * 0.5 + 0.5
    w1_s2 = torch.rand((num_experts,), generator=gen) * 0.02 + 0.005
    # Extreme skew [0.2x .. 5.0x] between w3 and w1 global weight scales.
    skew = torch.exp(torch.linspace(-1.6, 1.6, num_experts))
    w3_s2 = w1_s2 * skew
    w2_s2 = torch.rand((num_experts,), generator=gen) * 0.02 + 0.005

    # 1. Exact FP32 check: proves the scale-folding algebra itself is exact.
    true_gate_f32 = raw_gate * (a13 * w1_s2)[:, None, None]
    true_up_f32 = raw_up * (a13 * w3_s2)[:, None, None]
    true_act_f32 = F.silu(true_gate_f32) * true_up_f32
    true_q_f32, true_sf_f32 = _quantize_nvfp4_block16_cpu(true_act_f32, 1.0 / a2)
    true_deq_f32 = true_q_f32 * (a2 * w2_s2)[:, None, None]

    g1_alphas = a13 * w1_s2
    up_ratio = w3_s2 / w1_s2
    a2_gscale = up_ratio / a2
    g2_alphas = a2 * w2_s2

    c1_gate_f32 = raw_gate * g1_alphas[:, None, None]
    c1_up_f32 = raw_up * g1_alphas[:, None, None]
    folded_act_f32 = F.silu(c1_gate_f32) * c1_up_f32
    folded_q_f32, folded_sf_f32 = _quantize_nvfp4_block16_cpu(folded_act_f32, a2_gscale)
    folded_deq_f32 = folded_q_f32 * g2_alphas[:, None, None]

    assert torch.equal(c1_gate_f32, true_gate_f32)
    assert torch.equal(folded_sf_f32, true_sf_f32)
    torch.testing.assert_close(folded_deq_f32, true_deq_f32, rtol=1e-5, atol=1e-6)

    # 2. BF16 GEMM1 output check: only BF16 rounding of `c1_up` before
    # `silu_and_mul_scaled_fp4_experts_quant` separates folded vs split scales.
    true_gate = true_gate_f32.bfloat16().float()
    true_up = true_up_f32.bfloat16().float()
    true_act = (F.silu(true_gate) * true_up).bfloat16().float()
    true_q, true_sf = _quantize_nvfp4_block16_cpu(true_act, 1.0 / a2)
    true_deq = true_q * (a2 * w2_s2)[:, None, None]

    c1_gate = c1_gate_f32.bfloat16().float()
    c1_up = c1_up_f32.bfloat16().float()
    folded_act = (F.silu(c1_gate) * c1_up).bfloat16().float()
    folded_q, folded_sf = _quantize_nvfp4_block16_cpu(folded_act, a2_gscale)
    folded_deq = folded_q * g2_alphas[:, None, None]

    # Without ratio compensation (naive single-scale bug):
    naive_q, _ = _quantize_nvfp4_block16_cpu(folded_act, 1.0 / a2)
    naive_deq = naive_q * g2_alphas[:, None, None]

    assert torch.equal(c1_gate, true_gate)
    rel_folded = (folded_deq - true_deq).norm() / true_deq.norm()
    rel_naive = (naive_deq - true_deq).norm() / true_deq.norm()
    assert rel_folded < 3e-2, f"folded split-scale error too high: {rel_folded:.4e}"
    assert rel_naive > 0.5, f"expected naive uncompensated error > 0.5, got {rel_naive}"
    sf_match = (folded_sf == true_sf).float().mean().item()
    assert sf_match > 0.95, f"E4M3 block scale match too low: {sf_match:.3f}"

    # 3. Dead/pruned expert (w1_s2 == 0, w3_s2 > 0) stays finite (no +Inf*0=NaN).
    zero_w1 = w1_s2.clone()
    zero_w1[0] = 0.0
    guarded_ratio = torch.where(
        zero_w1 > 0, w3_s2 / zero_w1.clamp(min=1e-30), torch.ones_like(zero_w1)
    )
    guarded_a2 = guarded_ratio / a2
    assert torch.isfinite(guarded_a2).all()
    q_zero, _ = _quantize_nvfp4_block16_cpu(
        torch.zeros_like(folded_act[:1]), guarded_a2[:1]
    )
    assert torch.equal(q_zero, torch.zeros_like(q_zero))


def test_muse_spark_nvfp4_bi_backend_selection(monkeypatch: pytest.MonkeyPatch):
    """`MuseSparkModelOptNvFp4FusedMoE` picks `CutlassExpertsFp4` under BI and
    leaves default BI=0 on `FLASHINFER_TRTLLM`."""
    quant_cfg = ModelOptNvFp4Config(
        quant_method="NVFP4",
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
        group_size=16,
    )

    def _make_moe_config(
        *,
        is_act_and_mul: bool = True,
        swiglu_limit: float | None = None,
        dp_size: int = 1,
    ) -> FusedMoEConfig:
        return MuseSparkMoEConfig(
            num_experts=256,
            experts_per_token=8,
            hidden_dim=4096,
            intermediate_size=256,
            num_local_experts=256,
            num_logical_experts=256,
            moe_parallel_config=FusedMoEParallelConfig(
                tp_size=1,
                pcp_size=1,
                dp_size=dp_size,
                ep_size=dp_size,
                tp_rank=0,
                pcp_rank=0,
                dp_rank=0,
                ep_rank=0,
                sp_size=1,
                use_ep=dp_size > 1,
                all2all_backend="allgather_reducescatter",
                enable_eplb=False,
            ),
            in_dtype=torch.bfloat16,
            max_num_tokens=64,
            activation=MoEActivation.SILU
            if is_act_and_mul
            else MoEActivation.RELU2_NO_MUL,
            device=torch.device("cpu"),
            routing_method=RoutingMethodType.MiniMax2,
            swiglu_limit=swiglu_limit,
        )

    vllm_cfg = VllmConfig(
        parallel_config=ParallelConfig(),
        kernel_config=KernelConfig(moe_backend="auto"),
    )

    # Simulate SM100 backend selection under BI=1 -> VLLM_CUTLASS.
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.modelopt.select_nvfp4_moe_backend",
        lambda **_: (NvFp4MoeBackend.VLLM_CUTLASS, CutlassExpertsFp4),
    )
    with set_current_vllm_config(vllm_cfg):
        method = MuseSparkModelOptNvFp4FusedMoE(quant_cfg, _make_moe_config())
        assert method.nvfp4_backend == NvFp4MoeBackend.VLLM_CUTLASS
        assert method.experts_cls is CutlassExpertsFp4
        assert not method.use_global_sf

        w4a16_cfg = ModelOptNvFp4Config(
            quant_method="W4A16_NVFP4",
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo=None,
            exclude_modules=[],
            group_size=16,
        )
        with pytest.raises(NotImplementedError, match="W4A4 SwiGLU"):
            MuseSparkModelOptNvFp4FusedMoE(w4a16_cfg, _make_moe_config())
        with pytest.raises(NotImplementedError, match="clamp/alpha/beta"):
            MuseSparkModelOptNvFp4FusedMoE(
                quant_cfg, _make_moe_config(swiglu_limit=7.0)
            )

    # Under BI=1, DP>1 / sequence parallelism fail closed (CUDA reduce_scatter).
    with (
        set_current_vllm_config(vllm_cfg),
        pytest.raises(NotImplementedError, match="reduce_scatter"),
    ):
        MuseSparkModelOptNvFp4FusedMoE(quant_cfg, _make_moe_config(dp_size=2))

    # Under BI=1, oracle NotImplementedError also surfaces the actionable BI msg.
    def _raise_oracle(**_):
        raise NotImplementedError("No NvFp4 MoE backend supports the config.")

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.modelopt.select_nvfp4_moe_backend",
        _raise_oracle,
    )
    with (
        set_current_vllm_config(vllm_cfg),
        pytest.raises(
            NotImplementedError, match=r"VLLM_BATCH_INVARIANT=1.*fp8_per_channel"
        ),
    ):
        MuseSparkModelOptNvFp4FusedMoE(quant_cfg, _make_moe_config())

    # Under BI=1, non-CUTLASS backends (e.g., TRT-LLM or EMULATION) fail closed.
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.modelopt.select_nvfp4_moe_backend",
        lambda **_: (NvFp4MoeBackend.FLASHINFER_TRTLLM, MuseSparkTrtLlmNvFp4Experts),
    )
    with (
        set_current_vllm_config(vllm_cfg),
        pytest.raises(
            NotImplementedError, match=r"VLLM_BATCH_INVARIANT=1.*fp8_per_channel"
        ),
    ):
        MuseSparkModelOptNvFp4FusedMoE(quant_cfg, _make_moe_config())

    # BI=0 with FLASHINFER_TRTLLM keeps the existing monolithic TRT-LLM path.
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    with set_current_vllm_config(vllm_cfg):
        method_default = MuseSparkModelOptNvFp4FusedMoE(quant_cfg, _make_moe_config())
        assert method_default.nvfp4_backend == NvFp4MoeBackend.FLASHINFER_TRTLLM
        assert method_default.experts_cls is MuseSparkTrtLlmNvFp4Experts


# ---------------------------------------------------------------------------
# Blackwell (SM100+) GPU micro-tests
# ---------------------------------------------------------------------------


def _make_nvfp4_ckpt_gpu(
    num_experts: int,
    intermediate_size: int,
    hidden_size: int,
    *,
    seed: int = 0,
    extreme_split_skew: bool = False,
) -> dict[str, torch.Tensor]:
    """Generate a ModelOpt NVFP4 checkpoint dict on GPU with split w1/w3 scales."""
    from tests.kernels.quantization.nvfp4_utils import (
        FLOAT4_E2M1_MAX,
        FLOAT8_E4M3_MAX,
    )
    from vllm import _custom_ops as ops

    sf_max = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX
    gen = torch.Generator(device="cuda").manual_seed(seed)

    w13 = (
        torch.randn(
            (num_experts, 2 * intermediate_size, hidden_size),
            generator=gen,
            device="cuda",
            dtype=torch.bfloat16,
        )
        / 15.0
    )
    w2 = (
        torch.randn(
            (num_experts, hidden_size, intermediate_size),
            generator=gen,
            device="cuda",
            dtype=torch.bfloat16,
        )
        / 15.0
    )

    w13_q = torch.empty(
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        device="cuda",
        dtype=torch.uint8,
    )
    w13_sf = torch.empty(
        (num_experts, 2 * intermediate_size, hidden_size // 16),
        device="cuda",
        dtype=torch.uint8,
    )
    w13_s2 = torch.empty((num_experts, 2), device="cuda", dtype=torch.float32)

    for e in range(num_experts):
        for col, sl in (
            (0, slice(0, intermediate_size)),
            (1, slice(intermediate_size, 2 * intermediate_size)),
        ):
            rows = w13[e, sl]
            if extreme_split_skew and col == 1:
                # 0.25x .. 4.0x skew on w3 vs w1 to stress split-scale folding.
                jitter = torch.exp(
                    torch.tensor(
                        -1.386 + 2.772 * (e / max(num_experts - 1, 1)), device="cuda"
                    )
                )
            else:
                jitter = 1.0 + 0.4 * torch.rand((), generator=gen, device="cuda")
            s2 = (rows.float().abs().max() / sf_max * jitter).clamp(min=1e-6)
            w13_s2[e, col] = s2
            q, sf = ops.scaled_fp4_quant(
                rows,
                (1.0 / s2).reshape(1),
                is_sf_swizzled_layout=False,
            )
            w13_q[e, sl] = q
            w13_sf[e, sl] = sf.view(torch.uint8)

    w2_q = torch.empty(
        (num_experts, hidden_size, intermediate_size // 2),
        device="cuda",
        dtype=torch.uint8,
    )
    w2_sf = torch.empty(
        (num_experts, hidden_size, intermediate_size // 16),
        device="cuda",
        dtype=torch.uint8,
    )
    w2_s2 = torch.empty((num_experts,), device="cuda", dtype=torch.float32)

    for e in range(num_experts):
        s2 = (w2[e].float().abs().max() / sf_max).clamp(min=1e-6)
        w2_s2[e] = s2
        q, sf = ops.scaled_fp4_quant(
            w2[e],
            (1.0 / s2).reshape(1),
            is_sf_swizzled_layout=False,
        )
        w2_q[e] = q
        w2_sf[e] = sf.view(torch.uint8)

    return {
        "w13_weight": w13_q,
        "w13_weight_scale": w13_sf.view(torch.float8_e4m3fn),
        "w13_weight_scale_2": w13_s2,
        "w13_input_scale": torch.rand(
            (num_experts, 2), generator=gen, device="cuda", dtype=torch.float32
        )
        + 0.5,
        "w2_weight": w2_q,
        "w2_weight_scale": w2_sf.view(torch.float8_e4m3fn),
        "w2_weight_scale_2": w2_s2,
        "w2_input_scale": torch.rand(
            (num_experts,), generator=gen, device="cuda", dtype=torch.float32
        )
        + 0.5,
    }


def _build_bi_muse_nvfp4_runner(
    ckpt: dict[str, torch.Tensor],
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    seed: int = 0,
):
    from tests.kernels.moe.muse_spark_utils import make_runner, nvfp4_quant_config

    gen = torch.Generator(device="cuda").manual_seed(seed + 101)
    expert_bias = (
        torch.rand((num_experts,), generator=gen, device="cuda", dtype=torch.float32)
        - 0.5
    ) * 0.4
    norm = MuseSparkRMSNormWithInputScale(
        hidden_size=hidden_size,
        eps=1e-8,
        has_weight=True,
        is_post_norm=True,
        zero_centered_gamma=True,
    ).to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(
            (
                torch.randn(
                    (hidden_size,), generator=gen, device="cuda", dtype=torch.float32
                )
                * 0.1
                - 0.2
            ).to(torch.bfloat16)
        )
    router, runner, vllm_config = make_runner(
        norm,
        expert_bias,
        ckpt,
        nvfp4_quant_config(),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
    )
    return router, runner, norm, vllm_config


def _assert_bitwise_equal(label: str, actual: torch.Tensor, expected: torch.Tensor):
    if not torch.equal(actual, expected):
        a16 = actual.contiguous().view(torch.int16)
        e16 = expected.contiguous().view(torch.int16)
        n_diff = int((a16 != e16).sum().item())
        max_abs = float((actual.float() - expected.float()).abs().max().item())
        pytest.fail(
            f"[muse-nvfp4-moe-bi] {label}: {n_diff}/{a16.numel()} elements differ "
            f"(max_abs={max_abs:.6g})"
        )


@_REQUIRES_SM100
@pytest.mark.parametrize(
    "intermediate_size,batch_sizes",
    [
        pytest.param(
            256, (3, 8, 9, 64, 128, 129, 256, 257, 1024, 1025), id="tiny_I256"
        ),
        pytest.param(4096, (3, 8, 9, 64, 257), id="prod_I4096"),
    ],
)
@torch.inference_mode()
def test_muse_spark_nvfp4_moe_layer_batch_invariant(
    intermediate_size: int,
    batch_sizes: tuple[int, ...],
    dist_init,
    workspace_init,
    monkeypatch: pytest.MonkeyPatch,
):
    """Bitwise `M=1` vs `M=N` parity for the standalone Muse Spark NVFP4 MoE
    layer (`E=256, H=4096, top_k=8`) on Blackwell under `VLLM_BATCH_INVARIANT=1`."""
    from tests.kernels.moe.muse_spark_utils import run_moe

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)

    num_experts, hidden_size, top_k = 256, 4096, 8
    ckpt = _make_nvfp4_ckpt_gpu(num_experts, intermediate_size, hidden_size, seed=7)
    _, runner, _, vllm_config = _build_bi_muse_nvfp4_runner(
        ckpt,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        seed=7,
    )
    routed = runner.routed_experts
    experts = routed.quant_method.moe_kernel.fused_experts
    finalize = runner.post_expert_finalize
    assert type(experts) is CutlassExpertsFp4
    assert CutlassExpertsFp4._supports_batch_invariance()
    assert isinstance(finalize, MusePostExpertFinalize)
    assert experts.post_gemm2_hook is finalize
    assert finalize._can_fuse_cutedsl(
        torch.empty((1, hidden_size), device="cuda", dtype=torch.bfloat16),
        torch.empty((1, top_k), device="cuda", dtype=torch.float32),
    ), "Expected production SM100 CuTeDSL moe_finalize_with_rmsnorm path"

    max_m = max(batch_sizes)
    gen = torch.Generator(device="cuda").manual_seed(1234)
    x_all = (
        torch.randn(
            (max_m, hidden_size), generator=gen, device="cuda", dtype=torch.bfloat16
        )
        / 10.0
    )
    logits_all = torch.randn(
        (max_m, num_experts), generator=gen, device="cuda", dtype=torch.float32
    )

    # Empty batch must succeed cleanly both through runner and directly in
    # CutlassExpertsFp4.apply (exercises `run_cutlass_moe_fp4`'s `m == 0` guard).
    out_empty = run_moe(runner, vllm_config, x_all[:0], logits_all[:0])
    assert out_empty.shape == (0, hidden_size)
    direct_empty_out = torch.empty(
        (0, hidden_size), device="cuda", dtype=torch.bfloat16
    )
    experts.apply(
        output=direct_empty_out,
        hidden_states=x_all[:0],
        w1=routed.w13_weight,
        w2=routed.w2_weight,
        topk_weights=torch.empty((0, top_k), device="cuda", dtype=torch.float32),
        topk_ids=torch.empty((0, top_k), device="cuda", dtype=torch.int32),
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=torch.empty((1,), device="cuda", dtype=torch.bfloat16),
        workspace2=torch.empty((1,), device="cuda", dtype=torch.bfloat16),
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )

    # Probe rows at start, early boundaries (7, 8, 63), and tail of the batch.
    probe_indices = [0, 1, 7, 8, 63, max_m - 1]
    alone_refs = {}
    for idx in probe_indices:
        ref = run_moe(
            runner,
            vllm_config,
            x_all[idx : idx + 1].contiguous(),
            logits_all[idx : idx + 1].contiguous(),
        ).clone()
        assert torch.isfinite(ref).all()
        alone_refs[idx] = ref[0]
    assert runner.post_expert_finalize._fused_weight is not None

    for m in batch_sizes:
        x_b = x_all[:m].clone()
        l_b = logits_all[:m].clone()
        tail = m - 1
        x_b[tail], l_b[tail] = x_all[max_m - 1], logits_all[max_m - 1]

        out_b = run_moe(runner, vllm_config, x_b, l_b)
        assert torch.isfinite(out_b).all()
        for idx in (0, 1, 7, 8, 63):
            if idx < tail:
                _assert_bitwise_equal(
                    f"I={intermediate_size} M={m} idx={idx}",
                    out_b[idx],
                    alone_refs[idx],
                )
        _assert_bitwise_equal(
            f"I={intermediate_size} M={m} tail", out_b[tail], alone_refs[max_m - 1]
        )

    # Reversed & interleaved permutations + repeated runs (checks atomicAdd row
    # placement in `get_cutlass_moe_mm_data` never alters output bits).
    m_perm = 64
    base_64 = run_moe(runner, vllm_config, x_all[:m_perm], logits_all[:m_perm]).clone()
    for run_idx in range(3):
        rep = run_moe(runner, vllm_config, x_all[:m_perm], logits_all[:m_perm])
        _assert_bitwise_equal(f"I={intermediate_size} repeat#{run_idx}", rep, base_64)

    arange_64 = torch.arange(m_perm, device="cuda")
    for perm_name, perm in (
        ("reversed", torch.flip(arange_64, dims=(0,))),
        ("evens_odds", torch.cat((arange_64[::2], arange_64[1::2]))),
    ):
        perm_out = run_moe(
            runner,
            vllm_config,
            x_all[:m_perm][perm].contiguous(),
            logits_all[:m_perm][perm].contiguous(),
        )
        _assert_bitwise_equal(
            f"I={intermediate_size} perm={perm_name}", perm_out, base_64[perm]
        )


@_REQUIRES_SM100
@torch.inference_mode()
def test_muse_spark_nvfp4_moe_layer_numeric_accuracy_and_split_scales(
    dist_init, workspace_init, monkeypatch: pytest.MonkeyPatch
):
    """CUTLASS BI path matches exact FP32 split-w1/w3 SwiGLU + post-expert norm
    reference, even under 4x w3/w1 global-scale skew."""
    from tests.kernels.moe.muse_spark_utils import run_moe, swiglu_moe_ref
    from tests.kernels.quantization.nvfp4_utils import dequantize_nvfp4_to_dtype
    from vllm import _custom_ops as ops

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)

    num_experts, hidden_size, intermediate_size, top_k, m = 32, 4096, 256, 8, 64
    ckpt = _make_nvfp4_ckpt_gpu(
        num_experts,
        intermediate_size,
        hidden_size,
        seed=11,
        extreme_split_skew=True,
    )
    router, runner, norm, vllm_config = _build_bi_muse_nvfp4_runner(
        ckpt,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        seed=11,
    )
    experts = runner.routed_experts.quant_method.moe_kernel.fused_experts
    assert type(experts) is CutlassExpertsFp4

    gen = torch.Generator(device="cuda").manual_seed(99)
    x = (
        torch.randn(
            (m, hidden_size), generator=gen, device="cuda", dtype=torch.bfloat16
        )
        / 10.0
    )
    logits = torch.randn(
        (m, num_experts), generator=gen, device="cuda", dtype=torch.float32
    )

    # Capture pre-norm route-major GEMM2 rows alongside the post-norm output:
    # post-expert RMSNorm is scale-invariant per expert, so checking the
    # pre-norm weighted sum directly verifies w3_s2 / w1_s2 compensation.
    captured_raw: list[torch.Tensor] = []
    orig_hook = experts.post_gemm2_hook
    assert orig_hook is not None

    def _capture_hook(unfinalized: UnfinalizedMoEOutput, output: torch.Tensor):
        assert unfinalized.route_major
        raw = (
            unfinalized.gemm2_permuted.view(m, top_k, hidden_size).float()
            * unfinalized.expert_weights.float().unsqueeze(-1)
        ).sum(dim=1)
        captured_raw.append(raw.detach().clone())
        return orig_hook(unfinalized, output)

    experts.post_gemm2_hook = _capture_hook
    try:
        out = run_moe(runner, vllm_config, x, logits)
    finally:
        experts.post_gemm2_hook = orig_hook

    assert out.shape == (m, hidden_size) and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    assert len(captured_raw) == 1
    raw_out = captured_raw[0]

    def _deq(q, sf, gs):
        return dequantize_nvfp4_to_dtype(
            q,
            sf,
            gs,
            dtype=torch.float32,
            device="cuda",
            block_size=16,
            is_sf_128x4_layout=False,
            is_sf_linear_layout=True,
        )

    w13 = torch.empty(
        (num_experts, 2 * intermediate_size, hidden_size),
        device="cuda",
        dtype=torch.float32,
    )
    w2 = torch.empty(
        (num_experts, hidden_size, intermediate_size),
        device="cuda",
        dtype=torch.float32,
    )
    for e in range(num_experts):
        for col, sl in (
            (0, slice(0, intermediate_size)),
            (1, slice(intermediate_size, 2 * intermediate_size)),
        ):
            w13[e, sl] = _deq(
                ckpt["w13_weight"][e, sl],
                ckpt["w13_weight_scale"][e, sl],
                1.0 / ckpt["w13_weight_scale_2"][e, col],
            )
        w2[e] = _deq(
            ckpt["w2_weight"][e],
            ckpt["w2_weight_scale"][e],
            1.0 / ckpt["w2_weight_scale_2"][e],
        )

    a13 = ckpt["w13_input_scale"].max(dim=1).values
    a2 = ckpt["w2_input_scale"]
    w1_s2 = ckpt["w13_weight_scale_2"][:, 0]
    w3_s2 = ckpt["w13_weight_scale_2"][:, 1]
    torch.testing.assert_close(
        runner.routed_experts._a2_gscale, (w3_s2 / w1_s2) / a2, rtol=1e-5, atol=1e-6
    )

    topk_weights, topk_ids = router._compute_routing(x, logits, None)
    norm_fn = functools.partial(norm.forward_native, out_dtype=torch.float32)

    # Exact per-expert input + intermediate QDQ reference (both post-norm and
    # pre-norm, plus pre-norm without w3_s2/w1_s2 compensation).
    ref_q = torch.zeros((m, hidden_size), device="cuda", dtype=torch.float32)
    ref_q_raw = torch.zeros_like(ref_q)
    ref_q_raw_wrong_w3 = torch.zeros_like(ref_q)
    for e in range(num_experts):
        tok_idx, slot = (topk_ids == e).nonzero(as_tuple=True)
        if tok_idx.numel() == 0:
            continue
        xq, xsf = ops.scaled_fp4_quant(
            x[tok_idx], (1.0 / a13[e]).reshape(1), is_sf_swizzled_layout=False
        )
        x_dq = _deq(xq, xsf, 1.0 / a13[e])
        gate, up = (x_dq @ w13[e].t()).chunk(2, dim=-1)
        inter = (F.silu(gate) * up).to(torch.bfloat16)
        iq, isf = ops.scaled_fp4_quant(
            inter, (1.0 / a2[e]).reshape(1), is_sf_swizzled_layout=False
        )
        i_dq = _deq(iq, isf, 1.0 / a2[e])
        y_raw = (i_dq @ w2[e].t()).to(torch.bfloat16)
        w_tok = topk_weights[tok_idx, slot, None]
        ref_q.index_add_(0, tok_idx, norm_fn(y_raw) * w_tok)
        ref_q_raw.index_add_(0, tok_idx, y_raw.float() * w_tok)
        ref_q_raw_wrong_w3.index_add_(
            0, tok_idx, (y_raw.float() * (w1_s2[e] / w3_s2[e])) * w_tok
        )

    with set_current_vllm_config(vllm_config):
        ref_unnormed = swiglu_moe_ref(x, w13, w2, topk_weights, topk_ids, lambda y: y)

    rel_q = float((out.float() - ref_q).norm() / ref_q.norm())
    rel_unnormed = float((out.float() - ref_unnormed).norm() / ref_unnormed.norm())
    rel_raw = float((raw_out - ref_q_raw).norm() / ref_q_raw.norm())
    rel_raw_wrong_w3 = float(
        (raw_out - ref_q_raw_wrong_w3).norm() / ref_q_raw_wrong_w3.norm()
    )
    assert rel_q < 5e-2, f"rel_q={rel_q:.4e} (expected < 5e-2)"
    assert rel_unnormed > 0.2, (
        f"post-expert norm appears skipped (rel={rel_unnormed:.4e})"
    )
    assert rel_raw < 5e-2, f"pre-norm rel_raw={rel_raw:.4e} (expected < 5e-2)"
    assert rel_raw_wrong_w3 > 0.5, (
        f"split w3 scale appears ignored pre-norm (rel={rel_raw_wrong_w3:.4e})"
    )


@_REQUIRES_SM100
@torch.inference_mode()
def test_muse_spark_nvfp4_moe_layer_ep_and_padding_batch_invariant(
    dist_init, workspace_init, monkeypatch: pytest.MonkeyPatch
):
    """4-way EP shards (`expert_map` with remote `-1`, all-remote token, and
    CUDA-graph padding `-1`) stay bitwise `M=1` vs `M=64` and zero remote rows."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)

    num_experts, ep_size, hidden_size, intermediate_size, top_k = 64, 4, 4096, 256, 8
    local_e = num_experts // ep_size
    ckpt = _make_nvfp4_ckpt_gpu(num_experts, intermediate_size, hidden_size, seed=21)

    norm = MuseSparkRMSNormWithInputScale(
        hidden_size=hidden_size,
        eps=1e-8,
        has_weight=True,
        is_post_norm=True,
        zero_centered_gamma=True,
    ).to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(
            torch.linspace(-0.2, 0.2, hidden_size, device="cuda", dtype=torch.bfloat16)
        )

    def _build_shard(ep_rank: int):
        sl = slice(ep_rank * local_e, (ep_rank + 1) * local_e)
        w1_s2 = ckpt["w13_weight_scale_2"][sl, 0].contiguous()
        w3_s2 = ckpt["w13_weight_scale_2"][sl, 1].contiguous()
        w2_s2 = ckpt["w2_weight_scale_2"][sl].contiguous()
        a13 = ckpt["w13_input_scale"][sl].max(dim=1).values.contiguous()
        a2 = ckpt["w2_input_scale"][sl].contiguous()

        w1_q = ckpt["w13_weight"][sl].contiguous()
        w1_sf = swizzle_blockscale(ckpt["w13_weight_scale"][sl].contiguous())
        w2_q = ckpt["w2_weight"][sl].contiguous()
        w2_sf = swizzle_blockscale(ckpt["w2_weight_scale"][sl].contiguous())

        moe_cfg = MuseSparkMoEConfig(
            num_experts=num_experts,
            experts_per_token=top_k,
            hidden_dim=hidden_size,
            intermediate_size=intermediate_size,
            num_local_experts=local_e,
            num_logical_experts=num_experts,
            moe_parallel_config=FusedMoEParallelConfig(
                tp_size=1,
                pcp_size=1,
                dp_size=1,
                ep_size=ep_size,
                tp_rank=0,
                pcp_rank=0,
                dp_rank=0,
                ep_rank=ep_rank,
                sp_size=1,
                use_ep=True,
                all2all_backend="allgather_reducescatter",
                enable_eplb=False,
            ),
            in_dtype=torch.bfloat16,
            max_num_tokens=64,
            activation=MoEActivation.SILU,
            device=torch.device("cuda"),
            routing_method=RoutingMethodType.MiniMax2,
        )
        quant_cfg = nvfp4_moe_quant_config(
            g1_alphas=(a13 * w1_s2).contiguous(),
            g2_alphas=(a2 * w2_s2).contiguous(),
            a1_gscale=(1.0 / a13).contiguous(),
            a2_gscale=((w3_s2 / w1_s2) / a2).contiguous(),
            w1_scale=w1_sf,
            w2_scale=w2_sf,
            is_scale_swizzled=True,
        )
        kernel = make_nvfp4_moe_kernel(
            moe_quant_config=quant_cfg,
            moe_config=moe_cfg,
            experts_cls=CutlassExpertsFp4,
            backend=NvFp4MoeBackend.VLLM_CUTLASS,
        )
        finalize = MusePostExpertFinalize(norm, moe_cfg, fuse_all_reduce=False)
        assert not finalize.pre_norm_all_reduce
        assert finalize._can_fuse_cutedsl(
            torch.empty((1, hidden_size), device="cuda", dtype=torch.bfloat16),
            torch.empty((1, top_k), device="cuda", dtype=torch.float32),
        )
        kernel.fused_experts.post_gemm2_hook = finalize

        expert_map = torch.full((num_experts,), -1, dtype=torch.int32, device="cuda")
        expert_map[ep_rank * local_e : (ep_rank + 1) * local_e] = torch.arange(
            local_e, dtype=torch.int32, device="cuda"
        )
        return kernel, w1_q, w2_q, expert_map

    m = 64
    gen = torch.Generator(device="cuda").manual_seed(33)
    x = (
        torch.randn(
            (m, hidden_size), generator=gen, device="cuda", dtype=torch.bfloat16
        )
        / 10.0
    )
    scores = torch.randn(
        (m, num_experts), generator=gen, device="cuda", dtype=torch.float32
    )
    topk_vals, topk_ids = torch.topk(scores, top_k, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1).to(torch.float32)
    topk_ids = topk_ids.to(torch.int32)
    # Row 0: forced all-remote for ep_rank=0 (all experts in [16..63]).
    topk_ids[0] = torch.arange(
        local_e, local_e + top_k, dtype=torch.int32, device="cuda"
    )
    # Row 1: CUDA-graph padding token (all -1).
    topk_ids[1] = -1
    topk_weights[1] = 0.0

    # Test ep_rank=0 bitwise M=1 vs M=64 and exact zero on rows 0 & 1.
    kernel0, w1_0, w2_0, map0 = _build_shard(0)
    out0_batch = kernel0.apply(
        hidden_states=x,
        w1=w1_0,
        w2=w2_0,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        expert_map=map0,
        apply_router_weight_on_input=False,
    )
    assert torch.isfinite(out0_batch).all()
    assert torch.equal(out0_batch[0], torch.zeros_like(out0_batch[0]))
    assert torch.equal(out0_batch[1], torch.zeros_like(out0_batch[1]))

    for idx in (0, 1, 2, 17, 63):
        out0_single = kernel0.apply(
            hidden_states=x[idx : idx + 1].contiguous(),
            w1=w1_0,
            w2=w2_0,
            topk_weights=topk_weights[idx : idx + 1].contiguous(),
            topk_ids=topk_ids[idx : idx + 1].contiguous(),
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            expert_map=map0,
            apply_router_weight_on_input=False,
        )
        _assert_bitwise_equal(f"ep0 row={idx}", out0_batch[idx], out0_single[0])

    # Sum all 4 EP shards and verify match against full-expert EP=1 output.
    ep_sum = out0_batch.float()
    for rank in range(1, ep_size):
        kr, w1_r, w2_r, map_r = _build_shard(rank)
        ep_sum = (
            ep_sum
            + kr.apply(
                hidden_states=x,
                w1=w1_r,
                w2=w2_r,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=MoEActivation.SILU,
                global_num_experts=num_experts,
                expert_map=map_r,
                apply_router_weight_on_input=False,
            ).float()
        )

    # Build full EP=1 kernel on the same weights.
    w1_s2_f = ckpt["w13_weight_scale_2"][:, 0].contiguous()
    w3_s2_f = ckpt["w13_weight_scale_2"][:, 1].contiguous()
    a13_f = ckpt["w13_input_scale"].max(dim=1).values.contiguous()
    a2_f = ckpt["w2_input_scale"].contiguous()
    moe_full = MuseSparkMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden_size,
        intermediate_size=intermediate_size,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        moe_parallel_config=FusedMoEParallelConfig(
            tp_size=1,
            pcp_size=1,
            dp_size=1,
            ep_size=1,
            tp_rank=0,
            pcp_rank=0,
            dp_rank=0,
            ep_rank=0,
            sp_size=1,
            use_ep=False,
            all2all_backend="allgather_reducescatter",
            enable_eplb=False,
        ),
        in_dtype=torch.bfloat16,
        max_num_tokens=64,
        activation=MoEActivation.SILU,
        device=torch.device("cuda"),
        routing_method=RoutingMethodType.MiniMax2,
    )
    q_full = nvfp4_moe_quant_config(
        g1_alphas=(a13_f * w1_s2_f).contiguous(),
        g2_alphas=(a2_f * ckpt["w2_weight_scale_2"]).contiguous(),
        a1_gscale=(1.0 / a13_f).contiguous(),
        a2_gscale=((w3_s2_f / w1_s2_f) / a2_f).contiguous(),
        w1_scale=swizzle_blockscale(ckpt["w13_weight_scale"].contiguous()),
        w2_scale=swizzle_blockscale(ckpt["w2_weight_scale"].contiguous()),
        is_scale_swizzled=True,
    )
    k_full = make_nvfp4_moe_kernel(
        moe_quant_config=q_full,
        moe_config=moe_full,
        experts_cls=CutlassExpertsFp4,
        backend=NvFp4MoeBackend.VLLM_CUTLASS,
    )
    k_full.fused_experts.post_gemm2_hook = MusePostExpertFinalize(
        norm, moe_full, fuse_all_reduce=False
    )
    out_full_raw = k_full.apply(
        hidden_states=x,
        w1=ckpt["w13_weight"].contiguous(),
        w2=ckpt["w2_weight"].contiguous(),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    assert isinstance(out_full_raw, torch.Tensor)
    out_full = out_full_raw.float()
    # Padding row 1 is exact zero on both; valid rows match within BF16 rounding
    # of partial cross-rank sums.
    assert torch.equal(ep_sum[1], torch.zeros_like(ep_sum[1]))
    rel_ep = float((ep_sum - out_full).norm() / out_full.norm())
    assert rel_ep < 1e-2, f"4-way EP sum diverged from EP=1: rel={rel_ep:.4e}"


@_REQUIRES_SM100
@torch.inference_mode()
def test_muse_spark_nvfp4_moe_layer_cudagraph_and_reload(
    dist_init, workspace_init, monkeypatch: pytest.MonkeyPatch
):
    """CUDA graph capture/replay matches eager bitwise, and RL weight reload
    refills derived scales in place for the captured graph."""
    from tests.kernels.moe.muse_spark_utils import run_moe
    from vllm.forward_context import set_forward_context

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)

    num_experts, hidden_size, intermediate_size, top_k, m = 32, 4096, 256, 8, 16
    ckpt1 = _make_nvfp4_ckpt_gpu(num_experts, intermediate_size, hidden_size, seed=41)
    _, runner, _, vllm_config = _build_bi_muse_nvfp4_runner(
        ckpt1,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        seed=41,
    )
    routed = runner.routed_experts
    assert type(routed.quant_method.moe_kernel.fused_experts) is CutlassExpertsFp4

    gen = torch.Generator(device="cuda").manual_seed(55)
    x1 = (
        torch.randn(
            (m, hidden_size), generator=gen, device="cuda", dtype=torch.bfloat16
        )
        / 10.0
    )
    l1 = torch.randn(
        (m, num_experts), generator=gen, device="cuda", dtype=torch.float32
    )
    x2 = (
        torch.randn(
            (m, hidden_size), generator=gen, device="cuda", dtype=torch.bfloat16
        )
        / 10.0
    )
    l2 = torch.randn(
        (m, num_experts), generator=gen, device="cuda", dtype=torch.float32
    )

    with set_current_vllm_config(vllm_config), set_forward_context(None, vllm_config):
        for _ in range(3):
            runner.forward(hidden_states=x1, router_logits=l1)
        torch.accelerator.synchronize()

        x_static, l_static = x1.clone(), l1.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_static = runner.forward(hidden_states=x_static, router_logits=l_static)

        eager_x2 = runner.forward(hidden_states=x2, router_logits=l2).clone()
        x_static.copy_(x2)
        l_static.copy_(l2)
        graph.replay()
    _assert_bitwise_equal("cudagraph replay ckpt1", out_static, eager_x2)

    # Record derived-scale and CuTeDSL fused-norm-weight addresses before reload.
    finalize = runner.post_expert_finalize
    assert isinstance(finalize, MusePostExpertFinalize)
    assert finalize._fused_weight is not None
    fused_weight_ptr = finalize._fused_weight.data_ptr()
    derived_ptrs = {
        name: getattr(routed, name).data_ptr()
        for name in ("_g1_alphas", "_g2_alphas", "_a1_gscale", "_a2_gscale")
    }
    ckpt2 = _make_nvfp4_ckpt_gpu(
        num_experts, intermediate_size, hidden_size, seed=77, extreme_split_skew=True
    )
    list(routed.load_weights(list(ckpt2.items())))
    routed.quant_method.process_weights_after_loading(routed)
    runner.process_weights_after_loading()

    assert finalize._fused_weight is not None
    assert finalize._fused_weight.data_ptr() == fused_weight_ptr
    for name, ptr in derived_ptrs.items():
        assert getattr(routed, name).data_ptr() == ptr, (
            f"{name} address changed on reload; captured CUDA graph "
            "would read stale scales"
        )

    eager_reloaded = run_moe(runner, vllm_config, x2, l2).clone()
    assert not torch.equal(eager_reloaded, eager_x2)
    graph.replay()
    torch.accelerator.synchronize()
    _assert_bitwise_equal("cudagraph replay after reload", out_static, eager_reloaded)


@_REQUIRES_SM100
@torch.inference_mode()
def test_muse_spark_nvfp4_default_mode_unchanged(
    dist_init, workspace_init, monkeypatch: pytest.MonkeyPatch
):
    """With `VLLM_BATCH_INVARIANT=0`, `--moe-backend auto` still binds
    `MuseSparkTrtLlmNvFp4Experts` (`FLASHINFER_TRTLLM`) untouched."""
    from tests.kernels.moe.muse_spark_utils import run_moe
    from vllm.utils.flashinfer import has_flashinfer_trtllm_fused_moe

    if not has_flashinfer_trtllm_fused_moe():
        pytest.skip("Requires FlashInfer TRT-LLM fused MoE")

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)

    num_experts, hidden_size, intermediate_size, top_k, m = 32, 4096, 1024, 8, 16
    ckpt = _make_nvfp4_ckpt_gpu(num_experts, intermediate_size, hidden_size, seed=5)
    _, runner, _, vllm_config = _build_bi_muse_nvfp4_runner(
        ckpt,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        seed=5,
    )
    experts = runner.routed_experts.quant_method.moe_kernel.fused_experts
    assert isinstance(experts, MuseSparkTrtLlmNvFp4Experts)

    x = torch.randn((m, hidden_size), device="cuda", dtype=torch.bfloat16) / 10.0
    logits = torch.randn((m, num_experts), device="cuda", dtype=torch.float32)
    out = run_moe(runner, vllm_config, x, logits)
    assert out.shape == (m, hidden_size) and torch.isfinite(out).all()
