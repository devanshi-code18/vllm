# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer's batch-invariant FP8 per-tensor MoE under VLLM_BATCH_INVARIANT=1."""

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm import envs
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoeBackend,
    convert_to_fp8_moe_kernel_format,
    make_fp8_moe_kernel,
    make_fp8_moe_quant_config,
    select_fp8_moe_backend,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.model_executor.layers.quantization.utils.fp8_utils import input_to_float8
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
    kFp8StaticTensorSym,
)
from vllm.utils.flashinfer import has_flashinfer_batch_invariant_fp8_moe

# Qwen3-30B-A3B's experts.
E, TOPK, HIDDEN, INTER = 128, 8, 2048, 768
MAX_TOKENS = 512
OPT_IN = "flashinfer_batch_invariant"
PER_TENSOR = (kFp8StaticTensorSym, kFp8StaticTensorSym)

requires_flashinfer_moe = pytest.mark.skipif(
    not has_flashinfer_batch_invariant_fp8_moe(),
    reason="FlashInfer's batch-invariant FP8 MoE needs FlashInfer >= 0.7.6 on "
    "SM100 / SM103 / SM107",
)


@pytest.fixture
def batch_invariant(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")


def _quantize_per_expert(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    qs, scales = zip(*(input_to_float8(w[e]) for e in range(w.shape[0])))
    return torch.stack(qs), torch.stack(scales).reshape(-1)


def _skewed_routing(m: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Most tokens prefer experts 0-15, so a batch has a few full experts and
    many empty ones; the rest route uniformly."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn((m, E), device="cuda", generator=g)
    hot = torch.rand((m, 1), device="cuda", generator=g) < 0.9
    logits[:, :16] += 6.0 * hot
    x = torch.empty((m, HIDDEN), device="cuda", dtype=torch.bfloat16)
    weights, ids, _ = fused_topk(x, logits, TOPK, renormalize=True)
    return weights, ids


def _moe_config(moe_backend: str = OPT_IN, **overrides):
    moe_config = make_dummy_moe_config(
        num_experts=E,
        experts_per_token=TOPK,
        hidden_dim=HIDDEN,
        intermediate_size=INTER,
        max_num_tokens=MAX_TOKENS,
    )
    moe_config.routing_method = RoutingMethodType.Renormalize
    moe_config.moe_backend = moe_backend
    for name, value in overrides.items():
        setattr(moe_config, name, value)
    return moe_config


def _make_moe():
    """A static per-tensor FP8 MoE layer as the FP8 MoE methods build it, with
    the kernel the FP8 oracle selects for it."""
    torch.manual_seed(0)
    x = torch.randn((MAX_TOKENS, HIDDEN), device="cuda", dtype=torch.bfloat16)
    w13_bf16 = (
        torch.randn((E, 2 * INTER, HIDDEN), device="cuda", dtype=torch.bfloat16) / 32
    )
    w2_bf16 = torch.randn((E, HIDDEN, INTER), device="cuda", dtype=torch.bfloat16) / 32
    w13, w13_scale = _quantize_per_expert(w13_bf16)
    w2, w2_scale = _quantize_per_expert(w2_bf16)
    # Static input scales calibrated on these activations.
    a1_scale = (x.abs().amax().float() / 448.0).reshape(1)
    gate, up = (x @ w13_bf16[0].t()).float().chunk(2, dim=-1)
    a2_scale = ((torch.nn.functional.silu(gate) * up).abs().amax() / 448.0).reshape(1)

    moe_config = _moe_config()
    backend, experts_cls = select_fp8_moe_backend(moe_config, *PER_TENSOR)
    layer = torch.nn.Module()
    # The kernel's layout (FlashInfer interleaves the w13 rows); the reference
    # reads the checkpoint layout.
    w13_k, w2_k, w13_scale_k, w2_scale_k = convert_to_fp8_moe_kernel_format(
        backend,
        layer,
        w13,
        w2,
        w13_scale,
        w2_scale,
        a1_scale,
        a2_scale,
        experts_cls=experts_cls,
    )
    layer.w13_weight = torch.nn.Parameter(w13_k, requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(w2_k, requires_grad=False)
    quant_config = make_fp8_moe_quant_config(
        backend, w13_scale_k, w2_scale_k, a1_scale, a2_scale
    )
    assert experts_cls is not None
    kernel = make_fp8_moe_kernel(quant_config, moe_config, experts_cls, backend)
    kernel.fused_experts.process_weights_after_loading(layer)

    def run(hidden, topk_weights, topk_ids):
        return kernel.apply(
            hidden,
            layer.w13_weight,
            layer.w2_weight,
            topk_weights,
            topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=E,
            expert_map=None,
            apply_router_weight_on_input=False,
        )

    return backend, run, (x, w13, w13_scale, w2, w2_scale, a1_scale, a2_scale)


@pytest.fixture
def vllm_config():
    with set_current_vllm_config(
        VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))
    ):
        yield


@requires_flashinfer_moe
def test_flashinfer_is_opt_in(monkeypatch, vllm_config):
    """`--moe-backend flashinfer_batch_invariant` selects FlashInfer's class
    under VLLM_BATCH_INVARIANT=1; "auto" keeps today's backends in both modes."""
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    selected, _ = select_fp8_moe_backend(_moe_config("auto"), *PER_TENSOR)
    assert selected == Fp8MoeBackend.FLASHINFER_TRTLLM
    with pytest.raises(ValueError, match="needs VLLM_BATCH_INVARIANT=1"):
        select_fp8_moe_backend(_moe_config(), *PER_TENSOR)

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    selected, _ = select_fp8_moe_backend(_moe_config("auto"), *PER_TENSOR)
    assert selected == Fp8MoeBackend.TRITON
    selected, _ = select_fp8_moe_backend(_moe_config(), *PER_TENSOR)
    assert selected == Fp8MoeBackend.FLASHINFER_BATCH_INVARIANT


@requires_flashinfer_moe
@pytest.mark.parametrize(
    "overrides,quant_keys",
    [
        ({"swiglu_limit": 7.0}, PER_TENSOR),
        ({"swiglu_alpha": 1.702}, PER_TENSOR),
        ({"routing_method": RoutingMethodType.Llama4}, PER_TENSOR),
        ({}, (kFp8Static128BlockSym, kFp8Dynamic128Sym)),
    ],
    ids=["swiglu_limit", "swiglu_alpha", "llama4", "block_fp8"],
)
def test_flashinfer_refuses_what_it_does_not_compute(
    batch_invariant, vllm_config, overrides, quant_keys
):
    """Configs whose math the class does not implement are refused at
    selection instead of computing a different MoE."""
    with pytest.raises(ValueError):
        select_fp8_moe_backend(_moe_config(**overrides), *quant_keys)


@requires_flashinfer_moe
def test_flashinfer_fp8_moe_rows_do_not_depend_on_the_batch(
    batch_invariant, vllm_config, workspace_init
):
    """Each token's output is bitwise the same alone, in any batch size up to
    512 and at any position, with skewed routing (empty and overfull experts)."""
    backend, run, (x, *_) = _make_moe()
    assert backend == Fp8MoeBackend.FLASHINFER_BATCH_INVARIANT
    topk_weights, topk_ids = _skewed_routing(MAX_TOKENS, seed=1)
    full = run(x, topk_weights, topk_ids)
    assert torch.isfinite(full).all()
    for m in (1, 2, 3, 7, 8, 16, 31, 64, 127, 128, 255, 256, 257, 384, 511):
        assert torch.equal(run(x[:m], topk_weights[:m], topk_ids[:m]), full[:m]), m
    for row in (0, 100, 511):
        sl = slice(row, row + 1)
        assert torch.equal(run(x[sl], topk_weights[sl], topk_ids[sl]), full[sl])
    perm = torch.randperm(MAX_TOKENS, device="cuda")
    assert torch.equal(run(x[perm], topk_weights[perm], topk_ids[perm]), full[perm])


def _reference(layer_inputs, topk_weights, topk_ids):
    """fp32 math of the quantized MoE: the same e4m3 weights and activations, the
    intermediate quantized to e4m3 with its static scale, no other rounding."""
    x, w13, w13_scale, w2, w2_scale, a1_scale, a2_scale = layer_inputs

    def fake_quant(t, scale):
        q = (t.float() * (1.0 / scale)).clamp(-448.0, 448.0)
        return q.to(torch.float8_e4m3fn).float() * scale

    xq = fake_quant(x, a1_scale)
    out = torch.zeros_like(xq)
    for e in range(E):
        rows, slots = (topk_ids == e).nonzero(as_tuple=True)
        gate, up = (xq[rows] @ (w13[e].float() * w13_scale[e]).t()).chunk(2, dim=-1)
        inter = fake_quant(torch.nn.functional.silu(gate) * up, a2_scale)
        y = inter @ (w2[e].float() * w2_scale[e]).t()
        out.index_add_(0, rows, y * topk_weights[rows, slots, None])
    return out


@requires_flashinfer_moe
def test_flashinfer_fp8_moe_matches_quantized_reference(
    batch_invariant, vllm_config, workspace_init
):
    """The kernel reads vLLM's prepared FP8 weights and scales in the right
    layout: the output matches fp32 math of the same quantized layer."""
    backend, run, layer_inputs = _make_moe()
    assert backend == Fp8MoeBackend.FLASHINFER_BATCH_INVARIANT
    topk_weights, topk_ids = _skewed_routing(MAX_TOKENS, seed=2)
    out = run(layer_inputs[0], topk_weights, topk_ids).float()
    ref = _reference(layer_inputs, topk_weights, topk_ids)
    assert (out - ref).norm() / ref.norm() < 5e-3
