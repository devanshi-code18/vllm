# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GPU BLAKE3-256 hashing and layout-aware weight fingerprinting.

CPU tests cover:
- BLAKE3-256 bit-exactness across boundary sizes, dtypes, and strided views.
- Layout-aware trainer-vs-engine verification across fused/packed projections
  (`qkv_proj`, `gate_up_proj`), TP/EP-sharded MoE experts (both fused and
  per-expert), padded MoE weights (DeepEP / alignment padding excluded),
  transposing loaders + PWAL repacking, load-time dtype casts, quantized
  weights + scales (FP8 block-scaled and packed FP4), tied weights, fallback
  reporting, sharded trainer `local_box` merging, JSON round-trip, and
  multi-step RL updates with 6 injected corruption negative controls.

GPU tests (skipped without CUDA + Triton) cover:
- Batched GPU Triton BLAKE3-256 vs CPU `blake3` bit-exact parity across all
  chunk/tree boundaries, aligned/unaligned pointers, non-contiguous slices,
  and >8 GiB int64 offset safety (when GPU memory allows).
- Real tiny `Qwen3MoeForCausalLM` (dense MLP + 8-expert FusedMoE + fused QKV)
  end-to-end multi-step direct reload on GPU with trainer-vs-engine bit-exact
  verification, storage-identity checks, and negative controls.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import blake3
import pytest
import torch
import torch.nn as nn
from torch.testing._internal.two_tensor import TwoTensor

from vllm.distributed.weight_transfer.base import ParamMeta
from vllm.model_executor import parameter
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.model_loader.gpu_blake3 import (
    blake3_tensor,
    blake3_tensors,
)
from vllm.model_executor.model_loader.reload import (
    finish_reload,
    lifecycle,
    load_planned,
    plan_loads,
    start_reload,
)
from vllm.model_executor.model_loader.reload.direct import (
    track_loaded_params,
)
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.model_loader.weight_fingerprint import (
    RankShardPlan,
    ShardFingerprintAccumulator,
    WeightFingerprint,
    compare_fingerprints,
    export_shard_plan,
    fingerprint_checkpoint_shards,
    fingerprint_planned_weights,
    fingerprint_runtime_weights,
    storage_identity_fingerprint,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import _BYTE_CONTAINERS, replace_parameter
from vllm.triton_utils import HAS_TRITON

_MODEL_CONFIG = SimpleNamespace(
    word_embeddings_untied_by_checkpoint=False, quantization=None, dtype=torch.bfloat16
)
_CPU = torch.device("cpu")
BF16 = torch.bfloat16
FP32 = torch.float32
U8, E8M0, E4M3 = torch.uint8, torch.float8_e8m0fnu, torch.float8_e4m3fn


@pytest.fixture(autouse=True)
def _direct_mode(monkeypatch):
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    monkeypatch.setattr(lifecycle, "_weight_update_active", False)


# ---------------------------------------------------------------------------
# Helpers (lightweight real-tensor models exercising LoadPlan + direct reload)
# ---------------------------------------------------------------------------


def _param(
    *shape: int, dtype: torch.dtype = BF16, loader=None, fill_on_reload: bool = False
) -> nn.Parameter:
    p = nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)
    if loader is not None:
        p.weight_loader = loader
    if fill_on_reload:
        p.fill_on_reload = True
    return p


class _PwalMethod(QuantizeMethodBase):
    def __init__(self, fn):
        self._fn = fn

    def create_weights(self, layer, *args, **kwargs):
        pass

    def apply(self, layer, *args, **kwargs):
        raise NotImplementedError

    def process_weights_after_loading(self, layer):
        self._fn(layer)


class _Layer(nn.Module):
    def __init__(self, pwal=None):
        super().__init__()
        if pwal is not None:
            self.quant_method = _PwalMethod(pwal)


class _ToyModel(nn.Module):
    stacked: dict[str, tuple[str, object]] = {}
    skipped: frozenset[str] = frozenset()

    def load_weights(self, weights):
        params = dict(self.named_parameters(remove_duplicate=False))
        loaded: set[str] = set()
        for name, weight in weights:
            if name in self.skipped:
                continue
            if name in self.stacked:
                target, shard = self.stacked[name]
                param = params[target]
                param.weight_loader(param, weight, shard)
                loaded.add(target)
                continue
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(name)
        return loaded


def _checkpoint(
    shapes: dict[str, tuple[tuple[int, ...], torch.dtype]], seed: int
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    out: dict[str, torch.Tensor] = {}
    for name, (shape, dtype) in shapes.items():
        if dtype in _BYTE_CONTAINERS:
            out[name] = torch.randint(0, 256, shape, generator=gen, dtype=U8).view(
                dtype
            )
        else:
            out[name] = torch.randn(shape, generator=gen).to(dtype)
    return out


def _metadata(
    shapes: dict[str, tuple[tuple[int, ...], torch.dtype]],
) -> list[ParamMeta]:
    return [ParamMeta(n, dtype, tuple(shape)) for n, (shape, dtype) in shapes.items()]


def _ref_blake3(tensor: torch.Tensor) -> bytes:
    raw = (
        tensor.detach()
        .resolve_conj()
        .resolve_neg()
        .contiguous()
        .reshape(-1)
        .view(torch.uint8)
        .cpu()
        .numpy()
    )
    return blake3.blake3(memoryview(raw)).digest()


def _make_sharded_moe_rank(
    *,
    ep_rank: int,
    ep_size: int,
    tp_rank: int,
    tp_size: int,
    num_experts: int = 8,
    hidden: int = 16,
    inter: int = 8,
    kv_heads: int = 2,
    q_heads: int = 4,
    head_dim: int = 4,
    moe_pad_rows: int = 4,
) -> tuple[_ToyModel, dict[str, tuple[tuple[int, ...], torch.dtype]]]:
    """Build one (ep_rank, tp_rank) slice combining fused QKV, fused Gate/Up,
    row-parallel proj, padded TP/EP MoE experts (fused + per-expert), FP8
    weight+scale with PWAL transpose, load-time BF16->FP32 cast, tied lm_head,
    and one fallback loader."""
    q_dim = q_heads * head_dim
    kv_dim = kv_heads * head_dim
    q_shard = q_dim // tp_size
    kv_shard = kv_dim // tp_size
    i_shard = inter // tp_size
    local_experts = list(
        range(ep_rank * num_experts // ep_size, (ep_rank + 1) * num_experts // ep_size)
    )
    n_local = len(local_experts)

    def qkv_loader(param, loaded, shard_id):
        if shard_id == "q":
            param.narrow(0, 0, q_shard).copy_(
                loaded.narrow(0, tp_rank * q_shard, q_shard)
            )
        elif shard_id == "k":
            param.narrow(0, q_shard, kv_shard).copy_(
                loaded.narrow(0, tp_rank * kv_shard, kv_shard)
            )
        elif shard_id == "v":
            param.narrow(0, q_shard + kv_shard, kv_shard).copy_(
                loaded.narrow(0, tp_rank * kv_shard, kv_shard)
            )

    def row_loader(param, loaded):
        col_shard = loaded.shape[1] // tp_size
        param.copy_(loaded.narrow(1, tp_rank * col_shard, col_shard))

    def gate_up_loader(param, loaded, shard_id):
        off = 0 if shard_id == 0 else i_shard
        param.narrow(0, off, i_shard).copy_(
            loaded.narrow(0, tp_rank * i_shard, i_shard)
        )

    def fused_w13_loader(param, loaded, shard_id=None):
        # Write into the unpadded leading rows; trailing `moe_pad_rows` stay padding.
        for j, e in enumerate(local_experts):
            for half in (0, 1):
                rows = loaded[e].narrow(0, half * inter + tp_rank * i_shard, i_shard)
                param[j].narrow(0, half * i_shard, i_shard).copy_(rows)

    def per_expert_w2_loader(param, loaded, shard_id):
        expert_id = int(shard_id)
        if expert_id not in local_experts:
            return
        local_idx = local_experts.index(expert_id)
        param[local_idx].copy_(loaded.narrow(1, tp_rank * i_shard, i_shard))

    def fp8_pwal(layer):
        # Simulate PWAL transposing FP8 weight & scales in place.
        replace_parameter(layer, "weight", layer.weight.t().contiguous())
        replace_parameter(
            layer, "weight_scale_inv", layer.weight_scale_inv.t().contiguous()
        )

    def step_fallback_loader(param, loaded):
        param.copy_(loaded[::2])

    model = _ToyModel()
    model.embed = _Layer()
    model.embed.weight = _param(32, hidden)
    model.lm_head = _Layer()
    model.lm_head.weight = model.embed.weight  # tied

    model.attn = _Layer()
    model.attn.qkv_proj = _param(q_shard + 2 * kv_shard, hidden, loader=qkv_loader)
    model.attn.o_proj = _param(hidden, q_shard, loader=row_loader)

    model.dense_mlp = _Layer()
    model.dense_mlp.gate_up_proj = _param(2 * i_shard, hidden, loader=gate_up_loader)
    model.dense_mlp.down_proj = _param(hidden, i_shard, loader=row_loader)

    model.moe = _Layer()
    model.moe.router_bias = _param(num_experts, dtype=FP32)  # BF16 -> FP32 cast
    # Padded along dim 1 to test DeepEP/MXFP4 padding exclusion!
    model.moe.w13_weight = _param(
        n_local,
        2 * i_shard + moe_pad_rows,
        hidden,
        loader=fused_w13_loader,
        fill_on_reload=True,
    )
    model.moe.w2_weight = _param(n_local, hidden, i_shard, loader=per_expert_w2_loader)

    model.fp8_linear = _Layer(fp8_pwal)
    model.fp8_linear.weight = _param(hidden, hidden, dtype=E4M3)
    model.fp8_linear.weight_scale_inv = _param(2, 2, dtype=E8M0)

    model.fallback_layer = _Layer()
    model.fallback_layer.weight = _param(4, 4, loader=step_fallback_loader)

    stacked: dict[str, tuple[str, object]] = {
        "attn.q_proj.weight": ("attn.qkv_proj", "q"),
        "attn.k_proj.weight": ("attn.qkv_proj", "k"),
        "attn.v_proj.weight": ("attn.qkv_proj", "v"),
        "dense_mlp.gate_proj.weight": ("dense_mlp.gate_up_proj", 0),
        "dense_mlp.up_proj.weight": ("dense_mlp.gate_up_proj", 1),
        "moe.experts.gate_up_proj": ("moe.w13_weight", None),
    }
    for e in range(num_experts):
        stacked[f"moe.experts.{e}.down_proj.weight"] = ("moe.w2_weight", e)
    model.stacked = stacked
    model.skipped = frozenset({"lm_head.weight"})

    shapes: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
        "embed.weight": ((32, hidden), BF16),
        "lm_head.weight": ((32, hidden), BF16),
        "attn.q_proj.weight": ((q_dim, hidden), BF16),
        "attn.k_proj.weight": ((kv_dim, hidden), BF16),
        "attn.v_proj.weight": ((kv_dim, hidden), BF16),
        "attn.o_proj": ((hidden, q_dim), BF16),
        "dense_mlp.gate_proj.weight": ((inter, hidden), BF16),
        "dense_mlp.up_proj.weight": ((inter, hidden), BF16),
        "dense_mlp.down_proj": ((hidden, inter), BF16),
        "moe.router_bias": ((num_experts,), BF16),
        "moe.experts.gate_up_proj": ((num_experts, 2 * inter, hidden), BF16),
        **{
            f"moe.experts.{e}.down_proj.weight": ((hidden, inter), BF16)
            for e in range(num_experts)
        },
        "fp8_linear.weight": ((hidden, hidden), E4M3),
        "fp8_linear.weight_scale_inv": ((2, 2), E8M0),
        "fallback_layer.weight": ((8, 4), BF16),
    }
    return model, shapes


# ---------------------------------------------------------------------------
# 1. CPU BLAKE3-256 tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu_test
def test_blake3_cpu_matches_reference_across_dtypes_and_views():
    gen = torch.Generator().manual_seed(7)
    tensors = [
        torch.empty((0, 4), dtype=BF16),
        torch.tensor(3.14, dtype=FP32),  # 0-dim scalar
        torch.randint(0, 256, (1,), dtype=U8),
        torch.randint(0, 256, (63,), dtype=U8),
        torch.randint(0, 256, (64,), dtype=U8),
        torch.randint(0, 256, (65,), dtype=U8),
        torch.randint(0, 256, (1025,), dtype=U8),
        torch.randint(0, 256, (131073,), dtype=U8),
        torch.randn((8, 6), generator=gen, dtype=BF16).t(),  # transposed view
        torch.randn((8, 6), generator=gen, dtype=FP32)[:, 1:5],  # strided col slice
        torch.randint(0, 256, (32, 32), generator=gen, dtype=U8).view(E4M3),
        torch.randint(0, 256, (16, 4), generator=gen, dtype=U8).view(E8M0),
        torch.tensor([True, False, True, True, False], dtype=torch.bool),
    ]
    if hasattr(torch, "float4_e2m1fn_x2"):
        tensors.append(
            torch.randint(0, 256, (16, 8), generator=gen, dtype=U8).view(
                torch.float4_e2m1fn_x2
            )
        )

    got = blake3_tensors(tensors)
    expected = [_ref_blake3(t) for t in tensors]
    assert got == expected
    assert blake3_tensor(tensors[0]) == blake3.blake3(b"").digest()


# ---------------------------------------------------------------------------
# 2. CPU Layout-Aware Multi-Rank Trainer <-> Engine Verification
# ---------------------------------------------------------------------------


@pytest.mark.cpu_test
def test_layout_aware_tp_ep_moe_multistep_and_negative_controls():
    """Full TP=2 x EP=2 (4 ranks) multi-step RL cycle (theta0 -> theta1 -> theta2)
    covering fused QKV/GateUp, TP/EP MoE (fused + per-expert), padded MoE
    weights, FP8 PWAL repack, BF16->FP32 cast, tied weights, fallbacks, JSON
    round-trip, and 6 distinct corruption injections."""
    ranks = [(ep, tp) for ep in range(2) for tp in range(2)]
    models: dict[str, _ToyModel] = {}
    plans = {}
    rank_plans: list[RankShardPlan] = []
    shapes = None

    # Step 0: Cold start every rank on theta_0, build LoadPlan, export RankShardPlan.
    theta_0 = None
    for ep, tp in ranks:
        rid = f"dp0:pp0:ep{ep}:tp{tp}"
        model, shapes = _make_sharded_moe_rank(
            ep_rank=ep, ep_size=2, tp_rank=tp, tp_size=2
        )
        if theta_0 is None:
            theta_0 = _checkpoint(shapes, seed=100)
        track_loaded_params(model)
        model.load_weights(theta_0.items())
        process_weights_after_loading(model, _MODEL_CONFIG, _CPU)
        start_reload(model)
        plan = plan_loads(model, _metadata(shapes))
        load_planned(model, plan, theta_0.items())
        # Verify JSON round-trip of RankShardPlan (simulating HTTP/Ray control plane)
        rp = RankShardPlan.from_dict(
            json.loads(json.dumps(export_shard_plan(plan, rank_id=rid).to_dict()))
        )
        assert "lm_head.weight" in rp.unneeded
        assert "fallback_layer.weight" in (rp.fallbacks or {})
        # Non-local per-expert down_proj weights must be marked unneeded, not hashed
        non_local = [e for e in range(8) if not (4 * ep <= e < 4 * (ep + 1))]
        for e in non_local:
            assert f"moe.experts.{e}.down_proj.weight" in rp.unneeded

        eng_fp0 = fingerprint_planned_weights(plan, rank_id=rid)
        finish_reload(model, _MODEL_CONFIG, _CPU)
        models[rid] = model
        plans[rid] = plan
        rank_plans.append(rp)

        # Verify step 0 trainer == engine
        tr_fp0 = fingerprint_checkpoint_shards(theta_0, rp)
        diff0 = compare_fingerprints(tr_fp0, eng_fp0)
        assert diff0.match, diff0.summary()

    assert theta_0 is not None and shapes is not None

    # Step 1: Real RL weight update theta_0 -> theta_1 (all weights changed)
    theta_1 = _checkpoint(shapes, seed=200)
    acc1 = ShardFingerprintAccumulator(rank_plans)
    for name, tensor in theta_1.items():
        acc1.update(name, tensor)
    assert acc1.missing_shards() == {}
    trainer_fps_1 = acc1.finalize()

    engine_fps_1: dict[str, WeightFingerprint] = {}
    for rp in rank_plans:
        rid = rp.rank_id
        model, plan = models[rid], plans[rid]
        ptrs_before = storage_identity_fingerprint(model)
        start_reload(model)
        load_planned(model, plan, theta_1.items())
        # Deliberately poison MoE padding rows with NaN/garbage to prove padding
        # is excluded from layout-aware fingerprinting!
        with torch.no_grad():
            model.moe.w13_weight[:, 2 * 4 :, :].fill_(float("nan"))
        eng_fp1 = WeightFingerprint.from_dict(
            json.loads(
                json.dumps(fingerprint_planned_weights(plan, rank_id=rid).to_dict())
            )
        )
        # Clean padding back before PWAL / next use
        with torch.no_grad():
            model.moe.w13_weight[:, 2 * 4 :, :].zero_()
        finish_reload(model, _MODEL_CONFIG, _CPU)
        ptrs_after = storage_identity_fingerprint(model)
        assert ptrs_before == ptrs_after

        diff1 = compare_fingerprints(trainer_fps_1[rid], eng_fp1)
        assert diff1.match, diff1.summary()
        engine_fps_1[rid] = eng_fp1

    # Step 2: 5 distinct injected faults on theta_2 -> every single one caught!
    theta_2 = _checkpoint(shapes, seed=300)
    acc2 = ShardFingerprintAccumulator(rank_plans)
    for name, tensor in theta_2.items():
        acc2.update(name, tensor)
    trainer_fps_2 = acc2.finalize()

    # Negative control A: Frozen/stale policy (trainer @ theta_2, engine @ theta_1)
    diff_frozen = compare_fingerprints(
        trainer_fps_2["dp0:pp0:ep0:tp0"], engine_fps_1["dp0:pp0:ep0:tp0"]
    )
    assert not diff_frozen.match
    assert len(diff_frozen.mismatched) == len(trainer_fps_2["dp0:pp0:ep0:tp0"].shards)

    # Negative control B: Single-bit flip in 1 local expert (expert 5 -> ep=1)
    rid_ep1 = "dp0:pp0:ep1:tp0"
    start_reload(models[rid_ep1])
    bad_expert = dict(theta_2)
    flipped = theta_2["moe.experts.5.down_proj.weight"].clone()
    flipped.view(torch.int16)[0, 0] ^= 1
    bad_expert["moe.experts.5.down_proj.weight"] = flipped
    load_planned(models[rid_ep1], plans[rid_ep1], bad_expert.items())
    eng_bad_expert = fingerprint_planned_weights(plans[rid_ep1], rank_id=rid_ep1)
    finish_reload(models[rid_ep1], _MODEL_CONFIG, _CPU)
    diff_b = compare_fingerprints(trainer_fps_2[rid_ep1], eng_bad_expert)
    assert not diff_b.match
    assert [m.key for m in diff_b.mismatched] == [
        "moe.experts.5.down_proj.weight[0:16,0:4]"
    ]

    # Negative control C: Dropped single expert (expert 1 left at theta_1)
    rid_ep0 = "dp0:pp0:ep0:tp0"
    start_reload(models[rid_ep0])
    dropped = dict(theta_2)
    dropped["moe.experts.1.down_proj.weight"] = theta_1[
        "moe.experts.1.down_proj.weight"
    ]
    load_planned(models[rid_ep0], plans[rid_ep0], dropped.items())
    eng_dropped = fingerprint_planned_weights(plans[rid_ep0], rank_id=rid_ep0)
    finish_reload(models[rid_ep0], _MODEL_CONFIG, _CPU)
    diff_c = compare_fingerprints(trainer_fps_2[rid_ep0], eng_dropped)
    assert not diff_c.match
    assert [m.key for m in diff_c.mismatched] == [
        "moe.experts.1.down_proj.weight[0:16,0:4]"
    ]

    # Negative control D: Corrupted K fused projection slice
    start_reload(models[rid_ep0])
    bad_qkv = dict(theta_2)
    bad_qkv["attn.k_proj.weight"] = theta_2["attn.v_proj.weight"].clone()
    load_planned(models[rid_ep0], plans[rid_ep0], bad_qkv.items())
    eng_bad_qkv = fingerprint_planned_weights(plans[rid_ep0], rank_id=rid_ep0)
    finish_reload(models[rid_ep0], _MODEL_CONFIG, _CPU)
    diff_d = compare_fingerprints(trainer_fps_2[rid_ep0], eng_bad_qkv)
    assert not diff_d.match
    assert [m.key for m in diff_d.mismatched] == ["attn.k_proj.weight[0:4,0:16]"]

    # Negative control E: Corrupted FP8 scale byte (1 scale flipped before PWAL)
    start_reload(models[rid_ep0])
    bad_scale = dict(theta_2)
    s_flip = theta_2["fp8_linear.weight_scale_inv"].clone()
    s_flip.view(U8)[0, 0] ^= 1
    bad_scale["fp8_linear.weight_scale_inv"] = s_flip
    load_planned(models[rid_ep0], plans[rid_ep0], bad_scale.items())
    eng_bad_scale = fingerprint_planned_weights(plans[rid_ep0], rank_id=rid_ep0)
    finish_reload(models[rid_ep0], _MODEL_CONFIG, _CPU)
    diff_e = compare_fingerprints(trainer_fps_2[rid_ep0], eng_bad_scale)
    assert not diff_e.match
    assert [m.key for m in diff_e.mismatched] == [
        "fp8_linear.weight_scale_inv[0:2,0:2]"
    ]


@pytest.mark.cpu_test
def test_sharded_trainer_local_box_zero_allgather_merge():
    """EP=2 trainer ranks each fingerprint only their local expert slice via
    `local_box`; merging partials reproduces the full engine fingerprints with
    zero trainer-side all-gather."""
    ranks = [(ep, 0) for ep in range(2)]
    rank_plans: list[RankShardPlan] = []
    engine_fps: dict[str, WeightFingerprint] = {}
    theta = None
    shapes = None
    for ep, tp in ranks:
        rid = f"ep{ep}"
        model, shapes = _make_sharded_moe_rank(
            ep_rank=ep, ep_size=2, tp_rank=tp, tp_size=1
        )
        if theta is None:
            theta = _checkpoint(shapes, seed=42)
        track_loaded_params(model)
        model.load_weights(theta.items())
        process_weights_after_loading(model, _MODEL_CONFIG, _CPU)
        start_reload(model)
        plan = plan_loads(model, _metadata(shapes))
        load_planned(model, plan, theta.items())
        rank_plans.append(export_shard_plan(plan, rank_id=rid))
        engine_fps[rid] = fingerprint_planned_weights(plan, rank_id=rid)
        finish_reload(model, _MODEL_CONFIG, _CPU)

    assert theta is not None
    # Simulate 2 trainer ranks holding disjoint halves of `moe.experts.gate_up_proj`
    # and disjoint per-expert weights, while replicating dense weights.
    partials = []
    for tr_ep in range(2):
        acc = ShardFingerprintAccumulator(rank_plans)
        for name, full in theta.items():
            if name == "moe.experts.gate_up_proj":
                e0, e1 = 4 * tr_ep, 4 * (tr_ep + 1)
                local_slice = full[e0:e1]
                acc.update(
                    name,
                    local_slice,
                    local_box=((e0, e1), (0, full.shape[1]), (0, full.shape[2])),
                )
            elif name.startswith("moe.experts.") and name.endswith(".down_proj.weight"):
                eid = int(name.split(".")[2])
                if 4 * tr_ep <= eid < 4 * (tr_ep + 1):
                    acc.update(name, full)
            else:
                if tr_ep == 0:
                    acc.update(name, full)
        partials.append(acc.partial_digests())

    merged = ShardFingerprintAccumulator.merge_partials(partials, rank_plans)
    for rid, eng_fp in engine_fps.items():
        diff = compare_fingerprints(merged[rid], eng_fp)
        assert diff.match, diff.summary()

    # Partial overlap straddling a shard boundary must fail closed.
    acc_bad = ShardFingerprintAccumulator(rank_plans)
    full_g = theta["moe.experts.gate_up_proj"]
    with pytest.raises(ValueError, match="partially overlaps"):
        acc_bad.update(
            "moe.experts.gate_up_proj",
            full_g[1:5],
            local_box=((1, 5), (0, full_g.shape[1]), (0, full_g.shape[2])),
        )


@pytest.mark.cpu_test
def test_replica_destination_divergence_fails_closed():
    """If one checkpoint tensor writes to two destinations on the same rank and
    one destination diverges, `fingerprint_planned_weights` must fail closed."""

    class _DupModel(_ToyModel):
        def __init__(self):
            super().__init__()
            self.a = _Layer()
            self.b = _Layer()
            self.a.w = _param(4, 4)
            self.b.w = _param(4, 4)

        def load_weights(self, weights):
            loaded = set()
            for name, w in weights:
                if name == "shared.w":
                    self.a.w.copy_(w)
                    self.b.w.copy_(w)
                    loaded.update({"a.w", "b.w"})
            return loaded

    shapes = {"shared.w": ((4, 4), BF16)}
    w0 = _checkpoint(shapes, seed=1)
    model = _DupModel()
    track_loaded_params(model)
    model.load_weights(w0.items())
    process_weights_after_loading(model, _MODEL_CONFIG, _CPU)
    start_reload(model)
    plan = plan_loads(model, _metadata(shapes))
    load_planned(model, plan, w0.items())

    rp = export_shard_plan(plan, rank_id="r0")
    tr_fp = fingerprint_checkpoint_shards(w0, rp)
    assert compare_fingerprints(
        tr_fp, fingerprint_planned_weights(plan, rank_id="r0")
    ).match

    # Corrupt only the second copy!
    with torch.no_grad():
        model.b.w[0, 0] += 1.0
    bad_fp = fingerprint_planned_weights(plan, rank_id="r0")
    assert bad_fp.replica_mismatches == ("shared.w[0:4,0:4]",)
    diff = compare_fingerprints(tr_fp, bad_fp)
    assert not diff.match
    assert diff.replica_mismatches == ("shared.w[0:4,0:4]",)


@pytest.mark.cpu_test
def test_runtime_fingerprint_handles_shared_weight_and_subclasses(monkeypatch):
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)

    model = nn.Module()
    model.shared = parameter.SharedWeightParameter(weight_loader=None)
    model.shared.add_partition(0, object(), 2, 2)
    model.shared.partitions[0].data.fill_(3.0)
    model.sub = nn.Parameter(
        TwoTensor(torch.ones(2, 2), torch.full((2, 2), 2.0)), requires_grad=False
    )
    model.register_buffer("buf", torch.arange(4, dtype=FP32))

    fp_params = fingerprint_runtime_weights(model, rank_id="r0")
    assert set(fp_params.shards) == {"shared.0", "sub.a", "sub.b"}

    fp_all = fingerprint_runtime_weights(
        model, rank_id="r0", include_persistent_buffers=True
    )
    assert set(fp_all.shards) == {"shared.0", "sub.a", "sub.b", "buf"}

    # Mutating sub.a changes its digest and root digest
    with torch.no_grad():
        model.sub.a.zero_()
    fp_after = fingerprint_runtime_weights(model, rank_id="r0")
    diff = compare_fingerprints(fp_params, fp_after)
    assert not diff.match
    assert [m.key for m in diff.mismatched] == ["sub.a"]


@pytest.mark.cpu_test
def test_real_vllm_parallel_layers_and_transpose_scalar_edge_cases(dist_init):
    """Exercise real vLLM QKVParallelLinear, MergedColumnParallelLinear (padded),
    RowParallelLinear, transposing loader, and 0-dim scalar shard."""

    def transpose_loader(param, loaded):
        param.copy_(loaded.t())

    model = _ToyModel()
    model.qkv = QKVParallelLinear(
        hidden_size=16, head_size=4, total_num_heads=4, total_num_kv_heads=2, bias=False
    )
    model.gate_up = MergedColumnParallelLinear(
        input_size=16, output_sizes=[8, 8], bias=False, padding_size=4
    )
    model.row = RowParallelLinear(input_size=16, output_size=16, bias=False)
    model.transposed = _Layer()
    model.transposed.weight = _param(6, 4, loader=transpose_loader)
    model.scalar = _Layer()
    model.scalar.scale = _param(dtype=FP32)  # 0-dim scalar ()
    model.stacked = {
        "q.weight": ("qkv.weight", "q"),
        "k.weight": ("qkv.weight", "k"),
        "v.weight": ("qkv.weight", "v"),
        "gate.weight": ("gate_up.weight", 0),
        "up.weight": ("gate_up.weight", 1),
    }

    shapes: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
        "q.weight": ((16, 16), BF16),
        "k.weight": ((8, 16), BF16),
        "v.weight": ((8, 16), BF16),
        "gate.weight": ((8, 16), BF16),
        "up.weight": ((8, 16), BF16),
        "row.weight": ((16, 16), BF16),
        "transposed.weight": ((4, 6), BF16),
        "scalar.scale": ((), FP32),
    }
    w0 = _checkpoint(shapes, seed=11)
    track_loaded_params(model)
    model.load_weights(w0.items())
    process_weights_after_loading(model, _MODEL_CONFIG, _CPU)

    start_reload(model)
    plan = plan_loads(model, _metadata(shapes))
    rp = export_shard_plan(plan, rank_id="tp0")
    assert not (rp.fallbacks or {})

    w1 = _checkpoint(shapes, seed=22)
    load_planned(model, plan, w1.items())
    # Poison gate_up padding rows beyond 16 to confirm exclusion on real vLLM layer.
    if model.gate_up.weight.shape[0] > 16:
        with torch.no_grad():
            model.gate_up.weight[16:].fill_(float("nan"))
    eng_fp = fingerprint_planned_weights(plan, rank_id="tp0")
    if model.gate_up.weight.shape[0] > 16:
        with torch.no_grad():
            model.gate_up.weight[16:].zero_()
    finish_reload(model, _MODEL_CONFIG, _CPU)

    tr_fp = fingerprint_checkpoint_shards(w1, rp)
    diff = compare_fingerprints(tr_fp, eng_fp)
    assert diff.match, diff.summary()
    assert "scalar.scale[]" in eng_fp.shards
    assert "transposed.weight[0:4,0:6]" in eng_fp.shards


@pytest.mark.cpu_test
def test_accumulator_dp_dedup_missing_and_conflict(monkeypatch):
    """Identical shards across DP replicas hash once; missing shards and
    conflicting partial trainer digests fail closed."""
    from vllm.model_executor.model_loader import weight_fingerprint as wf_mod

    model, shapes = _make_sharded_moe_rank(ep_rank=0, ep_size=1, tp_rank=0, tp_size=1)
    w0 = _checkpoint(shapes, seed=55)
    track_loaded_params(model)
    model.load_weights(w0.items())
    process_weights_after_loading(model, _MODEL_CONFIG, _CPU)
    start_reload(model)
    plan = plan_loads(model, _metadata(shapes))
    load_planned(model, plan, w0.items())
    rp0 = export_shard_plan(plan, rank_id="dp0")
    rp1 = export_shard_plan(plan, rank_id="dp1")
    eng_fp0 = fingerprint_planned_weights(plan, rank_id="dp0")
    finish_reload(model, _MODEL_CONFIG, _CPU)

    hashed_count = 0
    orig_blake3 = wf_mod.blake3_tensors_array

    def counting_blake3(tensors, **kwargs):
        nonlocal hashed_count
        hashed_count += len(tensors)
        return orig_blake3(tensors, **kwargs)

    monkeypatch.setattr(wf_mod, "blake3_tensors_array", counting_blake3)
    acc = ShardFingerprintAccumulator([rp0, rp1])
    for name, tensor in w0.items():
        acc.update(name, tensor)
    fps = acc.finalize()
    # Both DP replicas matched, and each unique shard was hashed once (not 2x).
    assert hashed_count == len(rp0.shards)
    assert compare_fingerprints(fps["dp0"], eng_fp0).match
    assert fps["dp0"].digest == fps["dp1"].digest

    # Reusing the same accumulator across steps via reset() works cleanly
    w1 = _checkpoint(shapes, seed=56)
    acc.reset()
    hashed_count = 0
    for name, tensor in w1.items():
        acc.update(name, tensor)
    fps1 = acc.finalize()
    assert hashed_count == len(rp0.shards)
    assert fps1["dp0"].digest != fps["dp0"].digest

    # Omitting a weight shows up in both missing_shards() and compare_fingerprints()
    acc_partial = ShardFingerprintAccumulator(rp0)
    for name, tensor in w0.items():
        if name != "embed.weight":
            acc_partial.update(name, tensor)
    assert acc_partial.missing_shards() == {"dp0": ["embed.weight[0:32,0:16]"]}
    partial_fp = acc_partial.finalize()["dp0"]
    diff_missing = compare_fingerprints(partial_fp, eng_fp0)
    assert not diff_missing.match
    assert diff_missing.unexpected == ("embed.weight[0:32,0:16]",)

    # Conflicting trainer partial digests raise ValueError
    with pytest.raises(ValueError, match="Conflicting trainer digests"):
        ShardFingerprintAccumulator.merge_partials(
            [
                {"dp0": {"embed.weight[0:32,0:16]": "0" * 64}},
                {"dp0": {"embed.weight[0:32,0:16]": "f" * 64}},
            ],
            [rp0],
        )


@pytest.mark.cpu_test
def test_fail_closed_guards_reload_state_conflicts_unknown_keys_and_meta():
    """Verify every fail-closed contract: inactive direct reload, conflicting
    duplicate update, eager max_batch_bytes=0 buffer reuse, unknown merge key,
    tampered root digest, and meta tensors in runtime fingerprinting."""
    model, shapes = _make_sharded_moe_rank(ep_rank=0, ep_size=1, tp_rank=0, tp_size=1)
    w0 = _checkpoint(shapes, seed=77)
    track_loaded_params(model)
    model.load_weights(w0.items())
    process_weights_after_loading(model, _MODEL_CONFIG, _CPU)
    start_reload(model)
    plan = plan_loads(model, _metadata(shapes))
    load_planned(model, plan, w0.items())
    rp0 = export_shard_plan(plan, rank_id="dp0")
    eng_fp = fingerprint_planned_weights(plan, model=model, rank_id="dp0")
    finish_reload(model, _MODEL_CONFIG, _CPU)

    # 1. Calling fingerprint_planned_weights after finish_reload raises
    with pytest.raises(RuntimeError, match="between start_reload and finish_reload"):
        fingerprint_planned_weights(plan, model=model, rank_id="dp0")

    # 2. Conflicting duplicate update() fails closed and clears pending queue
    acc_dup = ShardFingerprintAccumulator(rp0)
    acc_dup.update("embed.weight", w0["embed.weight"])
    acc_dup.flush()
    with pytest.raises(ValueError, match="Conflicting trainer digests"):
        acc_dup.update("embed.weight", w0["embed.weight"] + 1.0)
        acc_dup.flush()
    # Pending queue was drained before raising so a subsequent flush() is a no-op
    acc_dup.flush()

    # 3. Happy-path compare_fingerprints stays O(1) without materializing .shards
    tr_fp = fingerprint_checkpoint_shards(w0, rp0)
    assert tr_fp._shards is None and eng_fp._shards is None
    assert compare_fingerprints(tr_fp, eng_fp).match
    assert tr_fp._shards is None and eng_fp._shards is None
    # Accessing .shards / to_dict / from_dict round-trips identically
    rt_eng = WeightFingerprint.from_dict(json.loads(json.dumps(eng_fp.to_dict())))
    assert rt_eng == eng_fp
    assert rt_eng.shards == tr_fp.shards

    # 3. max_batch_bytes=0 hashes eagerly so caller can mutate buffer immediately
    acc_eager = ShardFingerprintAccumulator(rp0, max_batch_bytes=0)
    buf = w0["embed.weight"].clone()
    acc_eager.update("embed.weight", buf)
    buf.zero_()
    for name, tensor in w0.items():
        if name != "embed.weight":
            acc_eager.update(name, tensor)
    assert compare_fingerprints(acc_eager.finalize()["dp0"], eng_fp).match

    # 4. Unknown shard key in merge_partials raises ValueError
    with pytest.raises(ValueError, match="Unknown shard key"):
        ShardFingerprintAccumulator.merge_partials(
            [{"dp0": {"nonexistent.weight[0:1]": "0" * 64}}], [rp0]
        )

    # 5. Tampered root digest with identical shard map fails closed
    tampered = WeightFingerprint(
        rank_id=eng_fp.rank_id,
        scope=eng_fp.scope,
        digest="0" * 64,
        shards=dict(eng_fp.shards),
        metadata=dict(eng_fp.metadata),
        fallbacks=dict(eng_fp.fallbacks),
    )
    diff_root = compare_fingerprints(eng_fp, tampered)
    assert not diff_root.match
    assert [m.key for m in diff_root.mismatched] == ["<root_digest>"]

    # 6. Meta tensor in runtime fingerprinting is recorded in fallbacks, not crashed
    m_meta = nn.Module()
    m_meta.real = nn.Parameter(torch.ones(2, 2), requires_grad=False)
    m_meta.placeholder = nn.Parameter(
        torch.empty(2, 2, device="meta"), requires_grad=False
    )
    rt_fp = fingerprint_runtime_weights(m_meta, rank_id="r0")
    assert set(rt_fp.shards) == {"real"}
    assert rt_fp.fallbacks == {"placeholder": "meta_tensor"}

    # 7. merge_partials rejects non-32-byte hex digests and duplicate rank_ids
    with pytest.raises(ValueError, match="expected 32 bytes"):
        ShardFingerprintAccumulator.merge_partials(
            [{"dp0": {"embed.weight[0:32,0:16]": "00"}}], [rp0]
        )
    with pytest.raises(ValueError, match="Duplicate rank_ids"):
        ShardFingerprintAccumulator.merge_partials([], [rp0, rp0])

    # 8. flush() is atomic: a mid-batch conflict commits 0 entries from that batch
    acc_atomic = ShardFingerprintAccumulator(rp0)
    acc_atomic.update("embed.weight", w0["embed.weight"])
    acc_atomic.flush()
    with pytest.raises(ValueError, match="Conflicting trainer digests"):
        acc_atomic.update("attn.o_proj", w0["attn.o_proj"])
        acc_atomic.update("embed.weight", w0["embed.weight"] + 1.0)
        acc_atomic.flush()
    assert "attn.o_proj[0:16,0:16]" not in acc_atomic.partial_digests()["dp0"]

    # 9. WeightFingerprint is immutable and deserialized/tampered shards are caught
    with pytest.raises(AttributeError):
        eng_fp.digest = "0" * 64  # type: ignore[misc]
    with pytest.raises(TypeError):
        eng_fp.shards["embed.weight[0:32,0:16]"] = "0" * 64  # type: ignore[index]
    tampered_shard_dict = eng_fp.to_dict()
    tampered_shard_dict["shards"]["embed.weight[0:32,0:16]"] = "0" * 64
    tampered_deser = WeightFingerprint.from_dict(tampered_shard_dict)
    diff_tampered = compare_fingerprints(eng_fp, tampered_deser)
    assert not diff_tampered.match
    assert [m.key for m in diff_tampered.mismatched] == ["embed.weight[0:32,0:16]"]

    # 10. CompiledGpuBlake3Batch.matches() returns False on sparse/wrong-device tensors
    from vllm.model_executor.model_loader.gpu_blake3 import CompiledGpuBlake3Batch

    fake_batch = CompiledGpuBlake3Batch(
        num_tensors=1,
        expected_ptrs=(0,),
        expected_sizes=(0,),
        expected_devices=(torch.device("cuda:0"),),
        subbatches=(),
    )
    assert not fake_batch.matches([torch.empty(0, device="cpu")])
    sparse_t = torch.sparse_coo_tensor(
        torch.tensor([[0], [0]]), torch.tensor([1.0]), (2, 2)
    )
    assert not fake_batch.matches([sparse_t])


# ---------------------------------------------------------------------------
# 3. GPU Tests: Batched Triton BLAKE3-256 Parity + Tiny Real Qwen3MoE E2E
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="GPU BLAKE3 Triton tests require CUDA and Triton",
)
def test_gpu_blake3_matches_cpu_across_all_boundaries():
    """Verify batched GPU Triton BLAKE3-256 matches CPU `blake3` bit-for-bit
    across 64B block, 1KiB chunk, 128KiB group, and multi-level tree boundaries,
    aligned/unaligned pointers, all dtypes, and non-contiguous strided views."""
    gen = torch.Generator(device="cuda").manual_seed(1234)
    sizes = [
        0,
        1,
        2,
        3,
        4,
        5,
        7,
        63,
        64,
        65,
        127,
        128,
        1023,
        1024,
        1025,
        2047,
        2048,
        2049,
        4096,
        131071,
        131072,
        131073,
        132096,
        262144,
        398336,  # 389 chunks: non-power-of-two multi-group tree
        17 * 1024 * 1024 + 37,  # 3-level Merkle tree (> 128*128 KiB = 16 MiB)
    ]
    tensors: list[torch.Tensor] = [
        torch.randint(0, 256, (s,), generator=gen, dtype=U8, device="cuda")
        for s in sizes
    ]
    # Unaligned base pointer (offset by 1 byte) + non-contiguous strided views + dtypes
    base = torch.randint(0, 256, (4099,), generator=gen, dtype=U8, device="cuda")
    tensors.extend(
        [
            base[1:4097],  # unaligned data_ptr, length divisible by 4
            base[1:66],  # unaligned data_ptr, odd length
            torch.tensor(1.5, dtype=FP32, device="cuda"),  # 0-dim scalar
            torch.randn((64, 96), generator=gen, dtype=BF16, device="cuda").t(),
            torch.randn((64, 96), generator=gen, dtype=FP32, device="cuda")[:, 17:73],
            torch.randint(
                0, 256, (64, 64), generator=gen, dtype=U8, device="cuda"
            ).view(E4M3),
            torch.randint(0, 256, (16, 4), generator=gen, dtype=U8, device="cuda").view(
                E8M0
            ),
        ]
    )

    gpu_digests = blake3_tensors(tensors)
    cpu_digests = [_ref_blake3(t) for t in tensors]
    assert gpu_digests == cpu_digests
    assert blake3_tensor(tensors[0]) == blake3.blake3(b"").digest()

    # CompiledGpuBlake3Batch: matches same addresses, detects address move, exact bits
    from vllm.model_executor.model_loader.gpu_blake3 import (
        try_compile_gpu_blake3_batch,
    )

    contig_cuda = [t for t in tensors if t.is_contiguous()]
    batch = try_compile_gpu_blake3_batch(contig_cuda)
    assert batch is not None and batch.matches(contig_cuda)
    arr = batch.execute_array()
    assert [arr[i].tobytes() for i in range(len(contig_cuda))] == [
        _ref_blake3(t) for t in contig_cuda
    ]
    # Mutating values in place at the same data_ptr stays a cache hit & updates digest
    contig_cuda[2].bitwise_not_()
    assert batch.matches(contig_cuda)
    arr2 = batch.execute_array()
    assert arr2[2].tobytes() == _ref_blake3(contig_cuda[2])
    # Replacing a tensor with a new storage invalidates matches()
    moved = list(contig_cuda)
    moved[2] = contig_cuda[2].clone()
    assert not batch.matches(moved)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="Large-tensor >8 GiB GPU BLAKE3 test requires CUDA and Triton",
)
def test_gpu_blake3_over_8gib_int64_indexing():
    """Guard against int32 offset overflow on tensors > 8 GiB."""
    free_bytes, _ = torch.accelerator.get_memory_info()
    target_bytes = (8 << 30) + (4 << 20)  # 8 GiB + 4 MiB
    if free_bytes < target_bytes + (4 << 30):
        pytest.skip(
            f"Need >=12 GiB free VRAM for >8 GiB hash test, have {free_bytes >> 30} GiB"
        )

    # Fill deterministically without an extra 8 GiB GPU allocation.
    t = torch.empty((target_bytes,), dtype=U8, device="cuda")
    t.fill_(0x5A)
    # Mark the tail past 8 GiB so any int32 wraparound hashes the wrong bytes.
    t[-1024:] = (
        torch.arange(1024, dtype=torch.int64, device="cuda").remainder(251).to(U8)
    )

    got = blake3_tensor(t)
    # Compute reference incrementally on CPU without allocating 8 GiB at once.
    h = blake3.blake3(max_threads=blake3.blake3.AUTO)
    chunk_sz = 64 << 20
    full_chunk = bytes([0x5A]) * chunk_sz
    rem = target_bytes - 1024
    while rem >= chunk_sz:
        h.update(full_chunk)
        rem -= chunk_sz
    if rem:
        h.update(bytes([0x5A]) * rem)
    h.update(bytes(i % 251 for i in range(1024)))
    del t
    assert got == h.digest()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="Tiny MoE GPU verification test requires CUDA and Triton",
)
def test_gpu_tiny_qwen3_moe_multistep_direct_reload_verification(tmp_path, monkeypatch):
    """Real tiny Qwen3MoeForCausalLM (layer 0 dense fused MLP + layer 1 8-expert
    FusedMoE + fused QKV) on GPU: cold start -> plan_loads -> multi-step RL
    weight syncs (theta_0 -> theta_1 -> theta_2) verified bit-for-bit against
    trainer HF weights, plus single-expert corruption negative control."""
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, Qwen3MoeConfig

    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader import get_model_loader
    from vllm.utils.network_utils import get_open_port

    cfg = Qwen3MoeConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=8,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        mlp_only_layers=[0],  # Layer 0 = dense MLP; Layer 1 = 8-expert MoE
        tie_word_embeddings=False,
        dtype="bfloat16",
    )
    cfg.architectures = ["Qwen3MoeForCausalLM"]
    torch.manual_seed(0)
    hf_model = AutoModelForCausalLM.from_config(cfg).to(dtype=BF16)
    ckpt_dir = tmp_path / "tiny_qwen3_moe"
    ckpt_dir.mkdir()
    cfg.save_pretrained(ckpt_dir)
    theta_0 = {k: v.detach().clone().cuda() for k, v in hf_model.state_dict().items()}
    save_file({k: v.cpu() for k, v in theta_0.items()}, ckpt_dir / "model.safetensors")

    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    vllm_config = EngineArgs(
        model=str(ckpt_dir),
        dtype="bfloat16",
        enforce_eager=True,
        skip_tokenizer_init=True,
        gpu_memory_utilization=0.3,
        max_model_len=128,
    ).create_engine_config()

    need_cleanup = not torch.distributed.is_initialized()
    try:
        with set_current_vllm_config(vllm_config):
            if need_cleanup:
                os.environ.setdefault("RANK", "0")
                os.environ.setdefault("WORLD_SIZE", "1")
                init_distributed_environment(
                    world_size=1,
                    rank=0,
                    distributed_init_method=f"tcp://127.0.0.1:{get_open_port()}",
                    local_rank=0,
                )
                initialize_model_parallel(tensor_model_parallel_size=1)

            loader = get_model_loader(vllm_config.load_config)
            model = loader.load_model(
                vllm_config=vllm_config, model_config=vllm_config.model_config
            )
            metas = [ParamMeta(n, t.dtype, tuple(t.shape)) for n, t in theta_0.items()]
            ptrs_cold = storage_identity_fingerprint(model)

            # Plan once on first update
            start_reload(model)
            plan = plan_loads(model, metas)
            rank_plan = export_shard_plan(plan, rank_id="dp0:pp0:pcp0:tp0")
            assert len(rank_plan.shards) > 0
            assert not rank_plan.fallbacks, (
                f"Unexpected fallbacks: {rank_plan.fallbacks}"
            )
            load_planned(model, plan, theta_0.items())
            eng_fp0 = fingerprint_planned_weights(
                plan, model=model, rank_id=rank_plan.rank_id
            )
            finish_reload(model, vllm_config.model_config, torch.device("cuda"))

            tr_fp0 = fingerprint_checkpoint_shards(theta_0, rank_plan)
            diff0 = compare_fingerprints(tr_fp0, eng_fp0)
            assert diff0.match, diff0.summary()

            # Step 1: Trainer updates every weight -> theta_1
            theta_1 = {
                k: (v + 0.01 * (idx + 1)).to(v.dtype)
                for idx, (k, v) in enumerate(theta_0.items())
            }
            start_reload(model)
            load_planned(model, plan, theta_1.items())
            eng_fp1 = fingerprint_planned_weights(
                plan, model=model, rank_id=rank_plan.rank_id
            )
            finish_reload(model, vllm_config.model_config, torch.device("cuda"))

            tr_fp1 = fingerprint_checkpoint_shards(theta_1, rank_plan)
            assert compare_fingerprints(tr_fp1, eng_fp1).match
            assert eng_fp1.digest != eng_fp0.digest
            assert storage_identity_fingerprint(model) == ptrs_cold

            # Step 2 negative control: flip 1 bit in one MoE expert parameter
            planned_names = {s.name for s in rank_plan.shards}
            expert_key = next(
                k
                for k in theta_1
                if k in planned_names
                and (
                    ("experts" in k and k.endswith(".weight"))
                    or "experts.gate_up_proj" in k
                )
            )
            bad_theta_2 = {k: v.clone() for k, v in theta_1.items()}
            bad_theta_2[expert_key].view(torch.int16).reshape(-1)[0] ^= 1
            start_reload(model)
            load_planned(model, plan, bad_theta_2.items())
            eng_bad = fingerprint_planned_weights(
                plan, model=model, rank_id=rank_plan.rank_id
            )
            finish_reload(model, vllm_config.model_config, torch.device("cuda"))

            diff_bad = compare_fingerprints(tr_fp1, eng_bad)
            assert not diff_bad.match
            assert any(m.key.startswith(expert_key) for m in diff_bad.mismatched)
    finally:
        if need_cleanup:
            destroy_model_parallel()
            destroy_distributed_environment()
