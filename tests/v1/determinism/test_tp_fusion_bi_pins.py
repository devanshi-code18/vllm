# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests verifying token-threshold TP/SP fusions are pinned off under BI.

Each test verifies BOTH:
- Default mode (`VLLM_BATCH_INVARIANT=0`): threshold behavior is unchanged.
- Batch-invariant mode (`VLLM_BATCH_INVARIANT=1`): fusion/threshold switch is
  pinned off across all token counts and skips workspace allocation.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.config import (
    KernelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
from vllm.models.common.ops import sequence_parallel as sp_ops
from vllm.models.muse_spark.common.layers import (
    MuseSparkNormPreservingResidualConnection,
    MuseSparkRMSNorm,
    MuseSparkRMSNormWithInputScale,
)
from vllm.models.muse_spark.nvidia import mega_moe as mega_mod
from vllm.models.muse_spark.nvidia import model as muse_model
from vllm.models.muse_spark.nvidia import muse_moe_runner as muse_runner
from vllm.models.muse_spark.nvidia.ops import gemm_rs as gemm_rs_mod
from vllm.models.qwen3_5.xpu.ops import ag_gemm as xpu_ag_gemm

pytestmark = pytest.mark.cpu_test


def _set_bi(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    """Toggle VLLM_BATCH_INVARIANT cleanly (overriding conftest's autouse patch)."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1" if enabled else "0")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", enabled)


def _make_moe_config(*, tp_size: int = 2, ep_size: int = 1) -> FusedMoEConfig:
    pc = FusedMoEParallelConfig(
        tp_size=tp_size,
        tp_rank=0,
        dp_size=1,
        dp_rank=0,
        ep_size=ep_size,
        ep_rank=0,
        pcp_size=1,
        pcp_rank=0,
        sp_size=1,
        use_ep=ep_size > 1,
        all2all_backend="naive",
        enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=16,
        experts_per_token=8,
        hidden_dim=4096,
        intermediate_size=256,
        num_local_experts=16 // ep_size,
        num_logical_experts=16,
        moe_parallel_config=pc,
        in_dtype=torch.bfloat16,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.MiniMax2,
    )


def _make_post_norm(hidden_size: int = 4096) -> MuseSparkRMSNormWithInputScale:
    norm = MuseSparkRMSNormWithInputScale(
        hidden_size=hidden_size,
        eps=1e-8,
        has_weight=True,
        is_post_norm=True,
        zero_centered_gamma=True,
        post_norm_gain_center_type="one",
    )
    assert norm.weight is not None
    norm.weight.data = norm.weight.data.to(torch.bfloat16)
    return norm


def test_muse_post_expert_finalize_init_and_can_fuse_tp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MusePostExpertFinalize disables tp_moe_finalize_rmsnorm at init & runtime."""
    init_calls: list[object] = []

    def _fake_init_tp(g: object) -> bool:
        init_calls.append(g)
        return True

    fake_fi = SimpleNamespace(init_tp_moe_finalize_rmsnorm=_fake_init_tp)
    monkeypatch.setitem(sys.modules, "flashinfer.comm.tp_moe_finalize_rmsnorm", fake_fi)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        muse_runner, "get_tp_group", lambda: SimpleNamespace(device_group="tp_grp")
    )

    moe_cfg = _make_moe_config(tp_size=2, ep_size=1)
    norm = _make_post_norm(4096)

    # Default mode: init enables _tp_finalize_enabled and _can_fuse_tp honors <=8192.
    _set_bi(monkeypatch, False)
    fin_off = muse_runner.MusePostExpertFinalize(norm, moe_cfg, fuse_all_reduce=False)
    assert fin_off._tp_finalize_enabled is True
    assert len(init_calls) == 1

    rows = torch.empty((1, 4096), dtype=torch.bfloat16)
    weights = torch.empty((1, 8), dtype=torch.float32)
    assert fin_off._can_fuse_tp(rows, weights, 8192, 8) is True
    assert fin_off._can_fuse_tp(rows, weights, 8193, 8) is False

    # BI=1 at runtime also blocks _can_fuse_tp even on an enabled instance.
    _set_bi(monkeypatch, True)
    assert fin_off._can_fuse_tp(rows, weights, 8192, 8) is False

    # BI=1 at init never initializes tp_moe_finalize_rmsnorm.
    fin_on = muse_runner.MusePostExpertFinalize(norm, moe_cfg, fuse_all_reduce=False)
    assert fin_on._tp_finalize_enabled is False
    assert len(init_calls) == 1


def test_muse_post_expert_finalize_create_and_call_ar_skipped_under_bi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MusePostExpertFinalize skips EP fused all-reduce workspace & call under BI."""
    create_calls: list[tuple[int, int]] = []

    fake_ws = SimpleNamespace(compile=lambda **kw: None)

    def _fake_create(hidden: int, top_k: int, *_args: object, **_kwargs: object):
        create_calls.append((hidden, top_k))
        return fake_ws

    monkeypatch.setattr(
        muse_runner, "maybe_create_moe_finalize_all_reduce", _fake_create
    )
    monkeypatch.setattr(
        muse_runner, "get_tp_group", lambda: SimpleNamespace(world_size=4)
    )
    monkeypatch.setattr(muse_runner, "tp_group_spans_nodes", lambda: False)
    monkeypatch.setattr(muse_runner, "_FUSED_ALL_REDUCE_WORKSPACES", {})

    moe_cfg = _make_moe_config(tp_size=1, ep_size=4)
    norm = _make_post_norm(4096)

    _set_bi(monkeypatch, True)
    fin_bi = muse_runner.MusePostExpertFinalize(norm, moe_cfg, fuse_all_reduce=True)
    assert fin_bi._all_reduce is None
    assert create_calls == []

    _set_bi(monkeypatch, False)
    fin_default = muse_runner.MusePostExpertFinalize(
        norm, moe_cfg, fuse_all_reduce=True
    )
    assert fin_default._all_reduce is fake_ws
    assert create_calls == [(4096, 8)]

    # Runtime guard in __call__: bypasses fused AR under BI=1 -> output_reduced=False.
    called_unreduced: list[int] = []

    def _fake_unreduced(*args: object, **_kw: object) -> torch.Tensor:
        out_t = args[6]
        assert isinstance(out_t, torch.Tensor)
        called_unreduced.append(out_t.shape[0])
        return out_t

    monkeypatch.setattr(muse_runner, "fused_post_expert_finalize", _fake_unreduced)
    unfin = muse_runner.UnfinalizedMoEOutput(
        gemm2_permuted=torch.zeros((16, 4096), dtype=torch.bfloat16),
        expert_weights=torch.full((2, 8), 0.125, dtype=torch.float32),
        expanded_idx_to_permuted_idx=torch.arange(16, dtype=torch.int32).view(2, 8),
        route_major=True,
    )
    out = torch.zeros((2, 4096), dtype=torch.bfloat16)
    _set_bi(monkeypatch, True)
    fin_default(unfin, out)
    assert fin_default.output_reduced is False
    assert called_unreduced == [2]


@pytest.mark.parametrize("bi_enabled", [False, True])
def test_muse_is_sequence_parallel_enabled_pinned_under_bi(
    bi_enabled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Muse Spark disables sequence-parallel at init under BI (like other models)."""
    _set_bi(monkeypatch, bi_enabled)
    cfg = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=4,
            enable_expert_parallel=True,
            pipeline_parallel_size=1,
            # Satisfy ParallelConfig CPU device-count check on 1-device hosts.
            nnodes=4,
        ),
        kernel_config=KernelConfig(moe_backend="deep_gemm_mega_moe"),
    )
    assert muse_model.is_sequence_parallel_enabled(cfg) is (not bi_enabled)


@pytest.mark.parametrize("shard_tokens", [1, 1023, 1024, 2048])
@pytest.mark.parametrize("bi_enabled", [False, True])
def test_sp_all_gather_matmul_pinned_under_bi(
    shard_tokens: int, bi_enabled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """can_sp_all_gather_matmul (>=1024) is pinned off under BI, unchanged at BI=0."""
    _set_bi(monkeypatch, bi_enabled)
    monkeypatch.setattr(sp_ops, "_has_fused_all_gather_matmul", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    x = torch.empty((shard_tokens, 64), dtype=torch.bfloat16)
    w = torch.empty((64, 64), dtype=torch.bfloat16)
    expected = (not bi_enabled) and (shard_tokens >= 1024)
    assert sp_ops.can_sp_all_gather_matmul(x, w) is expected


def test_xpu_bf16_ag_gemm_pinned_under_bi(monkeypatch: pytest.MonkeyPatch) -> None:
    """BF16AgGemm.can_run (>=512) is pinned off under BI, unchanged at BI=0."""
    monkeypatch.setattr(xpu_ag_gemm, "_has_fused_all_gather_matmul", lambda: True)
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1
    )
    linear = ColumnParallelLinear(
        input_size=64,
        output_size=64,
        bias=False,
        gather_output=False,
        disable_tp=True,
    )
    ag = xpu_ag_gemm.BF16AgGemm()

    _set_bi(monkeypatch, False)
    assert ag.can_run(linear) is True
    _set_bi(monkeypatch, True)
    assert ag.can_run(linear) is False


@pytest.mark.parametrize("m", [256, 512, 640, 4096, 4224])
@pytest.mark.parametrize("bi_enabled", [False, True])
def test_muse_gemm_rs_should_run_pinned_under_bi(
    m: int, bi_enabled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MuseSparkGemmRs.should_run (512..max_M) is pinned off under BI."""
    _set_bi(monkeypatch, bi_enabled)
    kernel = SimpleNamespace(max_M=4096, world_size=4, device=torch.device("cpu"))
    gemm_rs = gemm_rs_mod.MuseSparkGemmRs(kernel)
    x = torch.empty((m, 2048), dtype=torch.bfloat16)
    expected = (not bi_enabled) and (512 <= m <= 4096) and (m % 128 == 0)
    assert gemm_rs.should_run(x) is expected


def test_maybe_create_gemm_rs_short_circuits_under_bi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """maybe_create_gemm_rs skips TP rendezvous under BI=1 and reaches it at BI=0."""
    monkeypatch.setattr(gemm_rs_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        gemm_rs_mod.current_platform, "is_device_capability", lambda cc: cc == 103
    )

    tp_group_calls: list[int] = []

    class _SentinelError(RuntimeError):
        pass

    def _probe_tp_group():
        tp_group_calls.append(1)
        raise _SentinelError("reached collective")

    monkeypatch.setattr(gemm_rs_mod, "get_tp_group", _probe_tp_group)

    cfg = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            # Satisfy ParallelConfig CPU device-count check on 1-device hosts.
            nnodes=4,
        ),
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=1024,
            max_model_len=1024,
            is_encoder_decoder=False,
        ),
    )
    cfg.model_config = SimpleNamespace(dtype=torch.bfloat16)  # type: ignore[assignment]

    # BI=1 must short-circuit BEFORE get_tp_group().
    _set_bi(monkeypatch, True)
    assert gemm_rs_mod.maybe_create_gemm_rs(cfg, []) is None
    assert tp_group_calls == []

    # BI=0 must pass all config gates and reach get_tp_group().
    _set_bi(monkeypatch, False)
    with pytest.raises(_SentinelError, match="reached collective"):
        gemm_rs_mod.maybe_create_gemm_rs(cfg, [])
    assert tp_group_calls == [1]


@pytest.mark.parametrize("tp_size,expected_default", [(4, 128), (8, 256)])
def test_get_trtllm_token_threshold_pinned_zero_under_bi(
    tp_size: int, expected_default: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """get_trtllm_token_threshold returns 0 under BI (disabling HybridMoE split)."""
    cfg = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp_size,
            # Satisfy ParallelConfig device-count check on <8-GPU hosts.
            nnodes=tp_size,
        ),
        kernel_config=KernelConfig(moe_backend="deep_gemm_mega_moe"),
    )
    cfg.quant_config = ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True)

    _set_bi(monkeypatch, False)
    assert mega_mod.get_trtllm_token_threshold(cfg) == expected_default
    _set_bi(monkeypatch, True)
    assert mega_mod.get_trtllm_token_threshold(cfg) == 0


@pytest.mark.parametrize("num_tokens", [1, 48, 49, 256])
@pytest.mark.parametrize("bi_enabled", [False, True])
def test_muse_fuses_attn_all_reduce_pinned_under_bi(
    num_tokens: int, bi_enabled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MuseSparkDecoderLayer._fuses_attn_all_reduce (<=48) is pinned off under BI."""
    _set_bi(monkeypatch, bi_enabled)
    # Provide non-None FlashInfer support probes on CPU while exercising the
    # real `_uses_flashinfer_dual_norm` predicate on real norm/connection objects.
    monkeypatch.setattr(muse_model, "gated_residual_next_rmsnorm", object())
    monkeypatch.setattr(
        muse_model, "supports_gated_residual_next_rmsnorm", lambda *a, **kw: True
    )

    layer = object.__new__(muse_model.MuseSparkDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.all_reduce_dual_norm = object()  # type: ignore[assignment]
    layer.post_attn_norm = MuseSparkRMSNorm(hidden_size=64, eps=1e-5, has_weight=False)
    layer.pre_ffn_norm = MuseSparkRMSNorm(hidden_size=64, eps=1e-5, has_weight=True)
    assert layer.pre_ffn_norm.weight is not None
    layer.pre_ffn_norm.weight.data = layer.pre_ffn_norm.weight.data.to(torch.bfloat16)
    conn = MuseSparkNormPreservingResidualConnection(dim=64, temperature=0.3)
    conn.gate.data.zero_()
    conn.materialize_coefficients()
    layer.add_attn = conn
    layer.default_dtype = torch.bfloat16

    expected = (not bi_enabled) and (num_tokens <= 48)
    assert layer._fuses_attn_all_reduce(num_tokens) is expected


def test_muse_configure_attn_all_reduce_bi_vs_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_configure_attn_all_reduce skips init under BI=1 and runs it at BI=0."""
    ar_calls: list[int] = []
    fake_op = SimpleNamespace(compiled=lambda _c: None)

    def _fake_ar(*a: object, **kw: object) -> object:
        ar_calls.append(1)
        return fake_op

    monkeypatch.setattr(muse_model, "maybe_create_all_reduce_dual_norm", _fake_ar)
    monkeypatch.setattr(muse_model, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(
        muse_model, "get_pp_group", lambda: SimpleNamespace(world_size=1)
    )

    layer = object.__new__(muse_model.MuseSparkDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.all_reduce_dual_norm = None
    layer.self_attn = SimpleNamespace(  # type: ignore[assignment]
        is_sequence_parallel_output=True,
        o_proj=SimpleNamespace(reduce_results=False),
    )
    layer.post_attn_norm = MuseSparkRMSNorm(hidden_size=64, eps=1e-5, has_weight=True)
    layer.pre_ffn_norm = MuseSparkRMSNorm(hidden_size=64, eps=1e-5, has_weight=True)
    layer._attn_boundary_constants = lambda _h: None  # type: ignore[method-assign]

    model = object.__new__(muse_model.MuseSparkModel)
    torch.nn.Module.__init__(model)
    model.start_layer = 0
    model.end_layer = 1
    model.layers = torch.nn.ModuleList([layer])
    model.config = SimpleNamespace(hidden_size=64)  # type: ignore[assignment]

    _set_bi(monkeypatch, True)
    model._configure_attn_all_reduce()
    assert ar_calls == []
    assert layer.all_reduce_dual_norm is None

    _set_bi(monkeypatch, False)
    model._configure_attn_all_reduce()
    assert ar_calls == [1]
    assert layer.all_reduce_dual_norm is fake_op


@pytest.mark.parametrize("num_tokens", [1, 256, 257])
@pytest.mark.parametrize("bi_enabled", [False, True])
def test_muse_can_fuse_megamoe_inputs_pinned_under_bi(
    num_tokens: int, bi_enabled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MuseSparkMoE._can_fuse_megamoe_inputs (<=256) is pinned off under BI."""
    _set_bi(monkeypatch, bi_enabled)
    moe = object.__new__(muse_model.MuseSparkMoE)
    torch.nn.Module.__init__(moe)
    moe.is_nvfp4_mega_moe = True
    moe.pooler = object()  # type: ignore[assignment]
    moe.pre_expert_norm = MuseSparkRMSNorm(
        hidden_size=4096, eps=1e-5, has_weight=True, zero_centered_gamma=True
    )
    moe.pre_expert_norm.weight.data = moe.pre_expert_norm.weight.data.to(torch.bfloat16)
    x = torch.empty((num_tokens, 4096), dtype=torch.bfloat16)
    expected = (not bi_enabled) and (num_tokens <= 256)
    assert moe._can_fuse_megamoe_inputs(x) is expected
