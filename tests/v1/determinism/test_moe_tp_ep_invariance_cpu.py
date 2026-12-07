# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU + multi-process gloo unit tests for TP/EP-invariant MoE reduction primitives.

Proves bitwise equality (view(torch.int16) / view(torch.int32), rtol=0, atol=0)
across real distributed gloo world sizes 1, 2, and 4 for:
- Fixed balanced FP32 tree all-reduce independent of world size (vs sequential
  sum negative control).
- EP-invariant MoE combine across EP=1/2/4, linear vs round-robin expert
  placement, EPLB physical-to-logical remapping, power-of-2 and non-power-of-2
  top_k (2, 6, 8), and both transports (`dense_slot_sum` and `packed_all_to_all`).
- DP+EP all-to-all combine (`dp_ep_invariant_moe_combine`) across world sizes
  1, 2, and 4.
- Full two-level TP+EP MoE forward across all 5 layouts (TP1 EP-off, TP2
  EP-off, TP4 EP-off, TP2 EP-on, TP4 EP-on) for both standard MoE and Muse
  Spark post-expert-norm MoE, plus naive partial-sum negative control.
- Fail-closed init validation, BLOCK_SIZE_K config pinning, naive block
  assignment pinning, VocabParallelEmbedding -0.0 canonicalization, and
  unchanged default behavior when VLLM_TP_INVARIANT=0.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import vllm.envs as envs
from vllm.model_executor.determinism import batch_invariant_configs as bi_cfg
from vllm.model_executor.determinism.moe_tp_ep_invariant import (
    TP_INVARIANT_LEAVES,
    _StreamingBinaryTreeFold,
    canonical_expert_order,
    canonicalize_zero,
    dp_ep_invariant_moe_combine,
    ep_invariant_moe_combine,
    finalize_tree_root,
    fixed_tree_all_reduce_fp32,
    tp_ep_invariant_moe_reference,
    tree_fold_fp32,
    validate_moe_tp_ep_invariant_config,
)
from vllm.model_executor.layers.fused_moe import fused_moe as fused_moe_mod
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.models.muse_spark.common.layers import MuseSparkRMSNormWithInputScale

pytestmark = pytest.mark.cpu_test


def _assert_bf16_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == torch.bfloat16 and expected.dtype == torch.bfloat16
    torch.testing.assert_close(
        actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
    )


def _assert_fp32_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == torch.float32 and expected.dtype == torch.float32
    torch.testing.assert_close(
        actual.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0
    )


def _torture_leaves() -> torch.Tensor:
    """8 FP32 leaves designed to break any non-tree reduction order or -0 handling."""
    rng = torch.Generator().manual_seed(20261207)
    leaves = torch.randn((TP_INVARIANT_LEAVES, 24, 64), generator=rng) * 16.0
    leaves[:, 0, :8] = torch.tensor(
        [[2**24, 1.0, 1.0, -(2**24), 0.5, -0.5, 1e-4, -1e-4]],
        dtype=torch.float32,
    ).T.expand(TP_INVARIANT_LEAVES, 8)
    # Catastrophic cancellation: pairwise tree gives 1.0, sequential gives 0.0.
    leaves[:, 1, 0] = torch.tensor(
        [2**24, 1.0, 1.0, -(2**24), 0.0, 0.0, 0.0, 0.0], dtype=torch.float32
    )
    leaves[:, 2, :] = -0.0
    leaves[:, 3, :] = torch.finfo(torch.bfloat16).tiny / 2.0
    return leaves


def _ep_combine_inputs(
    num_tokens: int, num_experts: int, top_k: int, hidden: int
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = torch.Generator().manual_seed(917 + top_k)
    logits = torch.randn((num_tokens, num_experts), generator=rng)
    _, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_ids = topk_ids.to(torch.int32)
    leaves = torch.randn((num_tokens, top_k, hidden), generator=rng) * (
        10.0 ** torch.randint(-3, 5, (num_tokens, top_k, 1), generator=rng).float()
    )
    leaves[0, :, :4] = -0.0
    return leaves, topk_ids


def _make_expert_map(
    num_experts: int, ep_rank: int, ep_size: int, *, placement: str
) -> torch.Tensor:
    expert_map = torch.full((num_experts,), -1, dtype=torch.int32)
    if placement == "linear":
        per_rank = num_experts // ep_size
        start = ep_rank * per_rank
        for local_i, global_e in enumerate(range(start, start + per_rank)):
            expert_map[global_e] = local_i
    elif placement == "round_robin":
        local_i = 0
        for global_e in range(num_experts):
            if global_e % ep_size == ep_rank:
                expert_map[global_e] = local_i
                local_i += 1
    else:
        raise ValueError(placement)
    return expert_map


def _two_level_moe_inputs() -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    MuseSparkRMSNormWithInputScale,
]:
    rng = torch.Generator().manual_seed(4242)
    num_tokens, hidden, inter, num_experts, top_k = 6, 32, 256, 8, 4
    x = torch.randn((num_tokens, hidden), generator=rng, dtype=torch.bfloat16)
    w13 = (
        torch.randn(
            (num_experts, 2 * inter, hidden), generator=rng, dtype=torch.bfloat16
        )
        * 0.1
    )
    w2 = (
        torch.randn((num_experts, hidden, inter), generator=rng, dtype=torch.bfloat16)
        * 0.1
    )
    logits = torch.randn((num_tokens, num_experts), generator=rng)
    vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(vals, dim=-1).to(torch.float32)
    post_norm = MuseSparkRMSNormWithInputScale(
        hidden_size=hidden,
        eps=1e-8,
        has_weight=True,
        is_post_norm=True,
        zero_centered_gamma=True,
        post_norm_gain_center_type="one",
    )
    assert post_norm.weight is not None
    post_norm.weight.data = (
        torch.randn((hidden,), generator=rng, dtype=torch.bfloat16) * 0.05
    )
    return x, w13, w2, topk_weights, topk_ids.to(torch.int32), post_norm


def _gloo_suite_worker(
    rank: int,
    world_size: int,
    rendezvous: str,
    out_prefix: str,
) -> None:
    """Run all distributed gloo checks for one world_size in a single spawn."""
    dist.init_process_group(
        backend="gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        results: dict[str, Any] = {}

        # 1. Fixed balanced FP32 tree all-reduce.
        leaves = _torture_leaves()
        leaves_per_rank = TP_INVARIANT_LEAVES // world_size
        local_leaves = leaves[rank * leaves_per_rank : (rank + 1) * leaves_per_rank]
        local_root = tree_fold_fp32(local_leaves, dim=0)
        results["tree_fp32"] = fixed_tree_all_reduce_fp32(
            local_root, group=dist.group.WORLD
        )
        results["tree_bf16"] = fixed_tree_all_reduce_fp32(
            local_root, group=dist.group.WORLD, out_dtype=torch.bfloat16
        )

        # 2. EP-invariant MoE combine across top_k, transports, placements, EPLB.
        num_experts = 16
        ep_cases = [("linear", False)]
        if world_size > 1:
            ep_cases.append(("round_robin", True))
        ep_out: dict[tuple[int, str, str, bool], torch.Tensor] = {}
        for top_k in (2, 6, 8):
            ep_leaves, logical_ids = _ep_combine_inputs(12, num_experts, top_k, 32)
            for transport in ("dense_slot_sum", "packed_all_to_all"):
                for placement, use_eplb in ep_cases:
                    if use_eplb:
                        l2p = torch.arange(num_experts - 1, -1, -1, dtype=torch.int32)
                        physical_ids = l2p[logical_ids]
                    else:
                        physical_ids = logical_ids
                    emap = (
                        _make_expert_map(
                            num_experts, rank, world_size, placement=placement
                        )
                        if world_size > 1
                        else None
                    )
                    rank_leaves = ep_leaves.clone()
                    if emap is not None:
                        remote = emap[physical_ids] < 0
                        rank_leaves = rank_leaves.masked_fill(
                            remote.unsqueeze(-1), float("nan")
                        )
                    ep_out[(top_k, transport, placement, use_eplb)] = (
                        ep_invariant_moe_combine(
                            rank_leaves,
                            logical_ids,
                            physical_topk_ids=physical_ids,
                            expert_map=emap,
                            ep_group=dist.group.WORLD if world_size > 1 else None,
                            out_dtype=torch.bfloat16,
                            transport=transport,  # type: ignore[arg-type]
                        )
                    )
        results["ep_combine"] = ep_out

        # 3. DP+EP all-to-all combine with uneven token splits.
        dp_leaves, dp_ids = _ep_combine_inputs(12, num_experts, 8, 32)
        splits = torch.tensor_split(torch.arange(12), world_size)
        local_toks = splits[rank]
        token_owner = torch.empty((12,), dtype=torch.int64)
        token_local_idx = torch.empty((12,), dtype=torch.int64)
        for r, tok_slice in enumerate(splits):
            for loc_i, g_tok in enumerate(tok_slice.tolist()):
                token_owner[g_tok] = r
                token_local_idx[g_tok] = loc_i
        emap_dp = _make_expert_map(
            num_experts, rank, world_size, placement="round_robin"
        )
        rows: list[torch.Tensor] = []
        dest_ranks: list[int] = []
        dest_toks: list[int] = []
        dest_slots: list[int] = []
        for t in range(12):
            for s in range(8):
                e = int(dp_ids[t, s].item())
                if int(emap_dp[e].item()) >= 0:
                    rows.append(dp_leaves[t, s])
                    dest_ranks.append(int(token_owner[t].item()))
                    dest_toks.append(int(token_local_idx[t].item()))
                    dest_slots.append(s)
        local_rows = (
            torch.stack(rows) if rows else torch.empty((0, 32), dtype=torch.float32)
        )
        dp_out_local = dp_ep_invariant_moe_combine(
            local_rows,
            torch.tensor(dest_ranks, dtype=torch.int64),
            torch.tensor(dest_toks, dtype=torch.int64),
            torch.tensor(dest_slots, dtype=torch.int64),
            dp_ids[local_toks],
            ep_group=dist.group.WORLD if world_size > 1 else None,
            out_dtype=torch.bfloat16,
        )
        results["dp_toks"] = local_toks
        results["dp_out"] = dp_out_local

        # 4. Full two-level TP+EP MoE forward (standard and Muse Spark post-norm).
        x, w13, w2, topk_weights, topk_ids, post_norm = _two_level_moe_inputs()
        n_exp = w13.shape[0]
        inter = w13.shape[1] // 2
        two_level: dict[tuple[bool, bool], torch.Tensor] = {}
        ep_modes = [False] if world_size == 1 else [False, True]
        for with_post_norm in (False, True):
            for enable_ep in ep_modes:
                if enable_ep:
                    moe_tp_size = 1
                    emap_tl = _make_expert_map(
                        n_exp, rank, world_size, placement="linear"
                    )
                    loc_e = (emap_tl >= 0).nonzero(as_tuple=False).squeeze(-1)
                    w13_loc = w13.index_select(0, loc_e)
                    w2_loc = w2.index_select(0, loc_e)
                    tp_g = None
                    ep_g = dist.group.WORLD
                else:
                    moe_tp_size = world_size
                    emap_tl = None
                    i_loc = inter // world_size
                    lo = rank * i_loc
                    hi = lo + i_loc
                    w13_loc = torch.cat(
                        [w13[:, lo:hi, :], w13[:, inter + lo : inter + hi, :]], dim=1
                    )
                    w2_loc = w2[:, :, lo:hi]
                    tp_g = dist.group.WORLD if world_size > 1 else None
                    ep_g = None
                two_level[(with_post_norm, enable_ep)] = tp_ep_invariant_moe_reference(
                    x,
                    w13_loc,
                    w2_loc,
                    topk_weights,
                    topk_ids,
                    expert_map=emap_tl,
                    moe_tp_size=moe_tp_size,
                    tp_group=tp_g,
                    ep_group=ep_g,
                    post_expert_norm=post_norm if with_post_norm else None,
                )
        results["two_level"] = two_level

        torch.save(results, f"{out_prefix}.r{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_gloo_world_sizes_1_2_4_bitwise_equality(tmp_path: Path) -> None:
    """Real gloo multi-process proof across world sizes 1, 2, 4 for all primitives."""
    # Single-process reference checks + negative controls.
    leaves = _torture_leaves()
    expected_fp32 = tree_fold_fp32(leaves, dim=0)
    expected_bf16 = finalize_tree_root(expected_fp32, torch.bfloat16)
    seq = leaves[0].clone()
    for i in range(1, TP_INVARIANT_LEAVES):
        seq = seq + leaves[i]
    assert seq[1, 0].item() != expected_fp32[1, 0].item()
    assert torch.all(expected_bf16[2].view(torch.int16) == 0)

    ep_refs: dict[int, torch.Tensor] = {}
    for top_k in (2, 6, 8):
        ep_leaves, logical_ids = _ep_combine_inputs(12, 16, top_k, 32)
        ep_refs[top_k] = ep_invariant_moe_combine(
            ep_leaves, logical_ids, out_dtype=torch.bfloat16
        )
        if top_k >= 6:
            # Negative control: naive per-rank BF16 local sum + AR drifts vs EP=1.
            naive_ep1 = (
                ep_leaves.to(torch.bfloat16).float().sum(dim=1).to(torch.bfloat16)
            )
            partials = []
            for r in range(4):
                emap = _make_expert_map(16, r, 4, placement="linear")
                mask = (emap[logical_ids] >= 0).unsqueeze(-1)
                part = (
                    torch.where(mask, ep_leaves.to(torch.bfloat16), 0.0)
                    .float()
                    .sum(dim=1)
                    .to(torch.bfloat16)
                )
                partials.append(part)
            naive_ep4 = sum(p.float() for p in partials).to(torch.bfloat16)  # type: ignore[union-attr]
            assert not torch.equal(
                naive_ep1.view(torch.int16), naive_ep4.view(torch.int16)
            )

    by_world: dict[int, list[dict[str, Any]]] = {}
    for world_size in (1, 2, 4):
        prefix = tmp_path / f"suite_w{world_size}"
        rendezvous = (tmp_path / f"rdzv_w{world_size}").as_uri()
        mp.spawn(
            _gloo_suite_worker,
            args=(world_size, rendezvous, str(prefix)),
            nprocs=world_size,
            join=True,
        )
        by_world[world_size] = [
            torch.load(f"{prefix}.r{r}.pt", weights_only=True)
            for r in range(world_size)
        ]

    # Verify every world size matches the exact reference bit-for-bit.
    two_level_ref = by_world[1][0]["two_level"]
    for _world_size, rank_results in by_world.items():
        r0 = rank_results[0]
        # 1. Tree all-reduce (every rank agrees with single-rank tree).
        for rr in rank_results:
            _assert_fp32_bits(rr["tree_fp32"], expected_fp32)
            _assert_bf16_bits(rr["tree_bf16"], expected_bf16)

        # 2. EP-invariant MoE combine (all top_k, transports, placements, EPLB).
        for (top_k, _tr, _pl, _eplb), got in r0["ep_combine"].items():
            _assert_bf16_bits(got, ep_refs[top_k])

        # 3. DP+EP all-to-all combine reassembled across ranks.
        reassembled = torch.empty_like(ep_refs[8])
        for rr in rank_results:
            reassembled[rr["dp_toks"]] = rr["dp_out"]
        _assert_bf16_bits(reassembled, ep_refs[8])

        # 4. Two-level TP+EP MoE: all 5 layouts (TP 1/2/4 x EP off/on) match.
        for (with_post_norm, _enable_ep), got in r0["two_level"].items():
            _assert_bf16_bits(got, two_level_ref[(with_post_norm, False)])


def test_validate_moe_tp_ep_invariant_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported MoE configs fail fast with ValueError under VLLM_TP_INVARIANT."""
    from vllm.model_executor.layers.fused_moe import config as moe_cfg_mod
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
    )

    monkeypatch.setattr(moe_cfg_mod.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)

    def _cfg(
        *,
        tp_size: int = 2,
        ep_size: int = 1,
        dp_size: int = 1,
        is_sp: bool = False,
        enable_eplb: bool = False,
        global_inter: int = 256,
        in_dtype: torch.dtype = torch.bfloat16,
        has_bias: bool = False,
        is_lora: bool = False,
        skip_final_ar: bool = False,
        activation: MoEActivation = MoEActivation.SILU,
        inter_unpadded: int | None = None,
    ) -> FusedMoEConfig:
        pc = FusedMoEParallelConfig(
            tp_size=tp_size,
            tp_rank=0,
            dp_size=dp_size,
            dp_rank=0,
            ep_size=ep_size,
            ep_rank=0,
            pcp_size=1,
            pcp_rank=0,
            sp_size=tp_size if is_sp else 1,
            use_ep=ep_size > 1,
            all2all_backend="naive",
            enable_eplb=enable_eplb,
        )
        cfg = FusedMoEConfig(
            num_experts=16,
            experts_per_token=4,
            hidden_dim=512,
            intermediate_size=global_inter,
            num_local_experts=16 // ep_size,
            num_logical_experts=16,
            moe_parallel_config=pc,
            in_dtype=in_dtype,
            activation=activation,
            device=torch.device("cpu"),
            routing_method=RoutingMethodType.Renormalize,
            has_bias=has_bias,
            is_lora_enabled=is_lora,
            skip_final_all_reduce=skip_final_ar,
        )
        if inter_unpadded is not None:
            cfg.intermediate_size_per_partition_unpadded = inter_unpadded
        return cfg

    valid_cfg = _cfg(tp_size=2, global_inter=256)
    valid_qm = object.__new__(UnquantizedFusedMoEMethod)
    valid_qm.unquantized_backend = UnquantizedMoeBackend.TRITON
    validate_moe_tp_ep_invariant_config(
        valid_cfg,
        quant_method=valid_qm,
        params_dtype=torch.bfloat16,
        has_shared_experts=False,
        has_routed_output_transform=False,
    )

    # Require VLLM_BATCH_INVARIANT=1.
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    with pytest.raises(ValueError, match="VLLM_TP_INVARIANT: .*VLLM_BATCH_INVARIANT=1"):
        validate_moe_tp_ep_invariant_config(
            valid_cfg,
            quant_method=valid_qm,
            params_dtype=torch.bfloat16,
            has_shared_experts=False,
            has_routed_output_transform=False,
        )
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)

    non_triton_qm = object.__new__(UnquantizedFusedMoEMethod)
    non_triton_qm.unquantized_backend = UnquantizedMoeBackend.FLASHINFER_TRTLLM

    bad_cases: list[
        tuple[FusedMoEConfig, object, torch.dtype, dict[str, bool], str]
    ] = [
        (
            _cfg(tp_size=3, global_inter=768),
            valid_qm,
            torch.bfloat16,
            {},
            "expert TP size",
        ),
        (_cfg(dp_size=2), valid_qm, torch.bfloat16, {}, "DP=1"),
        (_cfg(is_sp=True), valid_qm, torch.bfloat16, {}, "sequence-parallel"),
        (_cfg(enable_eplb=True), valid_qm, torch.bfloat16, {}, "EPLB"),
        (valid_cfg, object(), torch.bfloat16, {}, "unquantized BF16"),
        (valid_cfg, non_triton_qm, torch.bfloat16, {}, "Triton or CPU"),
        (_cfg(in_dtype=torch.float16), valid_qm, torch.bfloat16, {}, "BF16"),
        (valid_cfg, valid_qm, torch.float16, {}, "BF16"),
        (_cfg(has_bias=True), valid_qm, torch.bfloat16, {}, "bias"),
        (_cfg(is_lora=True), valid_qm, torch.bfloat16, {}, "LoRA"),
        (
            _cfg(skip_final_ar=True),
            valid_qm,
            torch.bfloat16,
            {},
            "skip_final_all_reduce",
        ),
        (
            _cfg(activation=MoEActivation.SILU_NO_MUL),
            valid_qm,
            torch.bfloat16,
            {},
            "packed gated",
        ),
        (
            _cfg(activation=MoEActivation.SWIGLUOAI),
            valid_qm,
            torch.bfloat16,
            {},
            "packed gated",
        ),
        (
            _cfg(activation=MoEActivation.RELU2),
            valid_qm,
            torch.bfloat16,
            {},
            "packed gated",
        ),
        (
            _cfg(tp_size=1, global_inter=128),
            valid_qm,
            torch.bfloat16,
            {},
            "divisible by 256",
        ),
        (
            _cfg(tp_size=2, global_inter=256, inter_unpadded=120),
            valid_qm,
            torch.bfloat16,
            {},
            "padding",
        ),
        (
            valid_cfg,
            valid_qm,
            torch.bfloat16,
            {"has_shared_experts": True},
            "shared experts",
        ),
        (
            valid_cfg,
            valid_qm,
            torch.bfloat16,
            {"has_routed_output_transform": True},
            "routed_output_transform",
        ),
        (
            valid_cfg,
            valid_qm,
            torch.bfloat16,
            {"apply_router_weight_on_input": True},
            "apply_router_weight_on_input",
        ),
        (
            valid_cfg,
            valid_qm,
            torch.bfloat16,
            {"is_substituted_experts": True},
            "SubstitutedRoutedExperts",
        ),
        (
            valid_cfg,
            valid_qm,
            torch.bfloat16,
            {"is_zero_expert_router": True},
            "ZeroExpertRouter",
        ),
    ]
    for cfg, qm, dtype, flags, match in bad_cases:
        with pytest.raises(ValueError, match=f"VLLM_TP_INVARIANT: .*{match}"):
            validate_moe_tp_ep_invariant_config(
                cfg,
                quant_method=qm,
                params_dtype=dtype,
                has_shared_experts=flags.get("has_shared_experts", False),
                has_routed_output_transform=flags.get(
                    "has_routed_output_transform", False
                ),
                apply_router_weight_on_input=flags.get(
                    "apply_router_weight_on_input", False
                ),
                is_substituted_experts=flags.get("is_substituted_experts", False),
                is_zero_expert_router=flags.get("is_zero_expert_router", False),
            )


@pytest.mark.parametrize("num_leaves", [1, 2, 3, 4, 6, 8])
def test_streaming_binary_tree_fold_matches_tree_fold_bitwise(num_leaves: int) -> None:
    """O(log2(L)) streaming tree fold produces 0-bit diff vs full tree_fold_fp32."""
    leaves = _torture_leaves()[:num_leaves]
    expected = tree_fold_fp32(leaves, dim=0)
    folder = _StreamingBinaryTreeFold()
    for i in range(num_leaves):
        folder.push(leaves[i])
    got = folder.finalize()
    _assert_fp32_bits(got, expected)


def test_batch_invariant_configs_pin_block_k_under_tp_invariant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tuned BLOCK_SIZE_K tables cannot diverge across TP/EP under VLLM_TP_INVARIANT."""
    monkeypatch.setattr(bi_cfg.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        bi_cfg.current_platform,
        "get_device_capability",
        lambda: SimpleNamespace(major=10, minor=0),
    )

    monkeypatch.setenv("VLLM_TP_INVARIANT", "0")
    monkeypatch.setattr(envs, "VLLM_TP_INVARIANT", False)
    cfg_tp1_off = bi_cfg.get_batch_invariant_moe_config(128, 768, 2048, None, None)
    cfg_tp2_off = bi_cfg.get_batch_invariant_moe_config(128, 384, 2048, None, None)
    assert cfg_tp1_off["BLOCK_SIZE_K"] == 64
    assert cfg_tp2_off["BLOCK_SIZE_K"] == 32

    monkeypatch.setenv("VLLM_TP_INVARIANT", "1")
    monkeypatch.setattr(envs, "VLLM_TP_INVARIANT", True)
    cfg_tp1_on = bi_cfg.get_batch_invariant_moe_config(128, 768, 2048, None, None)
    cfg_tp2_on = bi_cfg.get_batch_invariant_moe_config(128, 384, 2048, None, None)
    cfg_ep2_on = bi_cfg.get_batch_invariant_moe_config(64, 768, 2048, None, None)
    assert cfg_tp1_on == cfg_tp2_on == cfg_ep2_on
    assert cfg_tp1_on["BLOCK_SIZE_K"] == 32

    bw_table = bi_cfg._BATCH_INVARIANT_MATMUL_TUNED_CONFIGS["blackwell"]
    shape_128 = next(k for k, v in bw_table.items() if v.block_k == 128)
    monkeypatch.setattr(bi_cfg, "_TUNED_MATMUL_CONFIGS_FOR_DEVICE", bw_table)
    monkeypatch.setattr(bi_cfg, "_TUNED_MATMUL_CONFIGS_RESOLVED", True)
    default = {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "num_stages": 3,
        "num_warps": 8,
    }
    monkeypatch.setattr(envs, "VLLM_TP_INVARIANT", False)
    assert (
        bi_cfg._get_matmul_config(
            16, shape_128[0], shape_128[1], torch.bfloat16, default
        )["BLOCK_SIZE_K"]
        == 128
    )
    monkeypatch.setattr(envs, "VLLM_TP_INVARIANT", True)
    assert (
        bi_cfg._get_matmul_config(
            16, shape_128[0], shape_128[1], torch.bfloat16, default
        )["BLOCK_SIZE_K"]
        == 64
    )


def test_prepare_expert_assignment_disables_naive_under_tp_invariant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EP=off and EP=on both use moe_align_block_size when VLLM_TP_INVARIANT=1."""
    align_calls: list[int] = []

    def _fake_align(topk_ids, block_size, num_experts, expert_map, **kwargs):
        align_calls.append(num_experts)
        return (
            torch.zeros((block_size,), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.int32),
            torch.tensor([block_size], dtype=torch.int32),
        )

    monkeypatch.setattr(fused_moe_mod, "moe_align_block_size", _fake_align)
    monkeypatch.setattr(
        fused_moe_mod.current_platform, "is_integrated_gpu", lambda idx: False
    )
    topk_ids = torch.tensor([[0, 1]], dtype=torch.int32)
    cfg = {"BLOCK_SIZE_M": 64}

    # Default mode: small batch takes naive_block_assignment (sorted_ids is None).
    monkeypatch.setattr(envs, "VLLM_TP_INVARIANT", False)
    sorted_off, _, _ = fused_moe_mod._prepare_expert_assignment(
        topk_ids, cfg, num_tokens=1, top_k_num=2, global_num_experts=64, expert_map=None
    )
    assert sorted_off is None and align_calls == []

    # TP-invariant mode: forces moe_align_block_size even when expert_map is None.
    monkeypatch.setattr(envs, "VLLM_TP_INVARIANT", True)
    sorted_on, _, _ = fused_moe_mod._prepare_expert_assignment(
        topk_ids, cfg, num_tokens=1, top_k_num=2, global_num_experts=64, expert_map=None
    )
    assert sorted_on is not None and align_calls == [64]


def test_vocab_parallel_embedding_canonicalizes_neg_zero_under_tp_invariant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TP=1 VocabParallelEmbedding maps -0.0 -> +0.0 under VLLM_TP_INVARIANT."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    ids = torch.tensor([0, 3], dtype=torch.long)

    monkeypatch.setattr(envs, "VLLM_TP_INVARIANT", False)
    emb_off = VocabParallelEmbedding(
        num_embeddings=16,
        embedding_dim=8,
        params_dtype=torch.bfloat16,
        disable_tp=True,
    )
    emb_off.weight.data.fill_(-0.0)
    out_off = emb_off(ids)
    assert torch.all(out_off.view(torch.int16) == -32768)

    monkeypatch.setattr(envs, "VLLM_TP_INVARIANT", True)
    emb_on = VocabParallelEmbedding(
        num_embeddings=16,
        embedding_dim=8,
        params_dtype=torch.bfloat16,
        disable_tp=True,
    )
    emb_on.weight.data.fill_(-0.0)
    out_on = emb_on(ids)
    assert torch.all(out_on.view(torch.int16) == 0)


def test_breakable_cudagraph_invariant_across_tp_under_tp_invariant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Breakable CUDA graph / CompilationMode stays constant across TP=1/2/4/8.

    Reproduces the Qwen3-30B-A3B Hopper divergence where per-TP matmul-table
    hits enabled CompilationMode.NONE (vllm_c RMSNorm/RoPE) at TP=1/2 while
    TP=4/8 missed the table and switched to VLLM_COMPILE (Inductor native).
    """
    from vllm.config import ParallelConfig, VllmConfig
    from vllm.config import vllm as vllm_cfg_mod

    monkeypatch.setattr(vllm_cfg_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        vllm_cfg_mod.current_platform,
        "get_device_capability",
        lambda: SimpleNamespace(major=9, minor=0),
    )
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)

    def _check(tp_size: int, tp_inv: bool) -> bool:
        monkeypatch.setattr(envs, "VLLM_TP_INVARIANT", tp_inv)
        cfg = VllmConfig(
            parallel_config=ParallelConfig(tensor_parallel_size=tp_size, nnodes=tp_size)
        )
        cfg.model_config = SimpleNamespace(  # type: ignore[assignment]
            enforce_eager=False,
            dtype=torch.bfloat16,
            quantization=None,
            quantization_config=None,
            hf_text_config=SimpleNamespace(intermediate_size=6144),
            get_hidden_size=lambda: 2048,
            get_head_size=lambda: 128,
            get_num_attention_heads=lambda p: 32 // p.tensor_parallel_size,
            get_num_kv_heads=lambda p: 4 // p.tensor_parallel_size,
        )
        return cfg._uses_breakable_cudagraph_for_batch_invariance()

    # Without VLLM_TP_INVARIANT, Hopper Qwen3-30B-A3B flips at TP=4.
    assert [_check(tp, False) for tp in (1, 2, 4, 8)] == [True, True, False, False]
    # Under VLLM_TP_INVARIANT, all TP sizes select the exact same mode.
    assert [_check(tp, True) for tp in (1, 2, 4, 8)] == [True, True, True, True]


def test_canonical_expert_order_pushes_padding_to_tail() -> None:
    """Negative padding slots stay behind all valid logical expert IDs."""
    ids = torch.tensor([[5, -1, 2, 0], [-1, -1, 7, 3]], dtype=torch.int32)
    order = canonical_expert_order(ids)
    sorted_ids = ids.gather(1, order)
    assert torch.equal(
        sorted_ids, torch.tensor([[0, 2, 5, -1], [3, 7, -1, -1]], dtype=torch.int32)
    )


def test_canonicalize_zero_preserves_nonzero_and_flips_neg_zero() -> None:
    x = torch.tensor([-0.0, 0.0, -1.5, 2.25], dtype=torch.bfloat16)
    y = canonicalize_zero(x)
    assert y[0].view(torch.int16).item() == 0
    assert y[1].view(torch.int16).item() == 0
    _assert_bf16_bits(y[2:], x[2:])
