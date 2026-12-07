# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP- and EP-invariant MoE reduction primitives and execution path.

Implements the two-level balanced FP32 tree contract reconciled with #71774
(qsunnyy, dense RowParallelLinear 8-leaf FP32 tree) and Kimi-K3.1 (aoshen02,
canonical ascending logical expert-id MoE combine and -0.0 -> +0.0 root
canonicalization), following TBIK (arXiv:2511.17826).

Contract (identical bits across TP in {1, 2, 4, 8} and EP off/on):
1. Inner I-tree: split global intermediate_size into G=8 equal leaves
   (L = G // moe_tp_size local leaves per rank). Each leaf accumulates GEMM2
   in FP32 with fixed BLOCK_SIZE_K=32, folds local leaves via a streaming
   balanced binary FP32 tree (mathematically identical to `tree_fold_fp32`,
   O(log2(L)) memory), and (if moe_tp_size > 1) gathers rank subtree roots in
   rank order and folds the upper levels in FP32.
2. Optional per-expert post-norm (e.g. Muse Spark): round the I-tree root once
   to activation dtype, canonicalize -0.0 -> +0.0, and apply the norm in FP32.
3. Route weight multiplication in FP32 and -0.0 -> +0.0 canonicalization.
4. Outer EP-invariant top-k tree: exchange single-owner slots across EP ranks,
   reorder each token's top-k slots by ascending logical expert_id, fold with
   the balanced binary FP32 tree, cast once to out_dtype (RTNE), and
   canonicalize -0.0 -> +0.0.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

import torch
import torch.distributed as dist

from vllm import envs
from vllm.model_executor.determinism.batch_invariant_configs import (
    _BATCH_INVARIANT_MOE_DEFAULT_CONFIG,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
        MoEActivation,
    )
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig

TP_INVARIANT_LEAVES = 8
TP_INVARIANT_SUPPORTED_TP = (1, 2, 4, 8)
MOE_TP_INVARIANT_BLOCK_K = _BATCH_INVARIANT_MOE_DEFAULT_CONFIG["BLOCK_SIZE_K"]
MOE_TP_INVARIANT_MIN_INTERMEDIATE = TP_INVARIANT_LEAVES * MOE_TP_INVARIANT_BLOCK_K
# Cap FP32 leaf-fold workspace (~512 MiB max even on 8192-token prefills).
_TP_INVARIANT_CHUNK_ELEMS = 32_000_000

CombineTransport = Literal["dense_slot_sum", "packed_all_to_all"]


def canonicalize_zero(x: torch.Tensor) -> torch.Tensor:
    """Map -0.0 to +0.0 so single-rank and multi-rank zero-padded sums match."""
    return torch.where(x == 0, torch.zeros_like(x), x)


def tree_fold_fp32(leaves: torch.Tensor, *, dim: int = 0) -> torch.Tensor:
    """Balanced bottom-up pairwise binary tree sum in FP32 along `dim`.

    For power-of-two leaf counts G (e.g. 8), partitioning G leaves across any
    world size W dividing G and folding locally then across ranks executes the
    exact same FP32 additions in the exact same parenthesization.
    For non-power-of-two counts (e.g. top_k=6), an unpaired tail element is
    carried unchanged to the next level.
    """
    if leaves.ndim == 0:
        raise ValueError("tree_fold_fp32 requires at least a 1-D tensor")
    dim = dim % leaves.ndim
    n = leaves.shape[dim]
    if n <= 0:
        raise ValueError(f"tree_fold_fp32 requires positive dim size, got {n}")
    level = list(leaves.to(torch.float32).unbind(dim))
    while len(level) > 1:
        nxt: list[torch.Tensor] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                nxt.append(level[i] + level[i + 1])
            else:
                nxt.append(level[i])
        level = nxt
    return level[0]


class _StreamingBinaryTreeFold:
    """Streaming balanced binary FP32 tree fold with O(log2(L)) memory.

    Executes the exact same pairwise additions in the exact same left-to-right
    parenthesization as `tree_fold_fp32` while storing at most `log2(L) + 1`
    intermediate tensors instead of materializing all `L` leaves at once.
    """

    def __init__(self) -> None:
        self._stack: list[tuple[int, torch.Tensor]] = []

    def push(self, leaf_fp32: torch.Tensor) -> None:
        level = 0
        cur = leaf_fp32.to(torch.float32)
        while self._stack and self._stack[-1][0] == level:
            _, left = self._stack.pop()
            cur = left + cur
            level += 1
        self._stack.append((level, cur))

    def finalize(self) -> torch.Tensor:
        if not self._stack:
            raise ValueError("Cannot finalize empty streaming tree fold")
        # Fold any remaining unequal-height carry frames right-to-left,
        # matching `tree_fold_fp32`'s unpaired-tail carry rule.
        _, acc = self._stack.pop()
        while self._stack:
            _, left = self._stack.pop()
            acc = left + acc
        return acc


def finalize_tree_root(root_fp32: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Single RTNE downcast from FP32 tree root plus -0.0 -> +0.0."""
    return canonicalize_zero(root_fp32.to(out_dtype))


def fixed_tree_all_reduce_fp32(
    local_subtree_fp32: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Gather FP32 rank subtree roots in rank order and fold with `tree_fold_fp32`.

    Pure data movement (`all_gather_into_tensor`) followed by the upper levels
    of the fixed balanced binary tree guarantees bit-identical results across
    world sizes dividing the global leaf count on both CPU (gloo) and CUDA (NCCL).
    """
    x = local_subtree_fp32.to(torch.float32).contiguous()
    if group is None or not dist.is_initialized():
        world_size = 1
    else:
        world_size = dist.get_world_size(group)

    if world_size == 1 or x.numel() == 0:
        root = x
    else:
        gathered = torch.empty(
            (world_size, *x.shape), dtype=torch.float32, device=x.device
        )
        dist.all_gather_into_tensor(gathered.view(-1), x.view(-1), group)
        root = tree_fold_fp32(gathered, dim=0)

    if out_dtype is not None:
        return finalize_tree_root(root, out_dtype)
    return root


def canonical_expert_order(topk_ids: torch.Tensor) -> torch.Tensor:
    """Slot permutation sorting each token's routes by ascending logical expert_id.

    Negative padding slots (`< 0`) are mapped to the maximum integer sentinel so
    valid experts always occupy leading canonical slots in ascending order.
    """
    sentinel = torch.iinfo(topk_ids.dtype).max
    sort_keys = torch.where(topk_ids >= 0, topk_ids, sentinel)
    return sort_keys.argsort(dim=-1, stable=True)


def _exchange_slots_packed(
    slots: torch.Tensor,
    local_mask: torch.Tensor,
    ep_group: dist.ProcessGroup,
) -> torch.Tensor:
    """Gather locally owned non-zero slots via padded all_gather (zero wire FP ops).

    Note: calls `counts.tolist()` (host sync), so eager-only; CUDA-graph capture
    uses `dense_slot_sum`.
    """
    num_tokens, top_k, hidden = slots.shape
    world_size = dist.get_world_size(ep_group)
    flat_idx = local_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    local_count = torch.tensor(
        [flat_idx.numel()], dtype=torch.int64, device=slots.device
    )
    counts = torch.empty((world_size,), dtype=torch.int64, device=slots.device)
    dist.all_gather_into_tensor(counts, local_count, group=ep_group)
    count_list = [int(c) for c in counts.tolist()]
    max_count = max(count_list, default=0)
    if max_count == 0:
        return torch.zeros_like(slots)

    send_idx = torch.full((max_count,), -1, dtype=torch.int64, device=slots.device)
    send_rows = torch.zeros(
        (max_count, hidden), dtype=torch.float32, device=slots.device
    )
    n_local = flat_idx.numel()
    if n_local > 0:
        send_idx[:n_local] = flat_idx
        send_rows[:n_local] = slots.reshape(-1, hidden).index_select(0, flat_idx)

    recv_idx = torch.empty(
        (world_size, max_count), dtype=torch.int64, device=slots.device
    )
    recv_rows = torch.empty(
        (world_size, max_count, hidden), dtype=torch.float32, device=slots.device
    )
    dist.all_gather_into_tensor(recv_idx.view(-1), send_idx, group=ep_group)
    dist.all_gather_into_tensor(
        recv_rows.view(world_size * max_count, hidden), send_rows, group=ep_group
    )

    combined = torch.zeros(
        (num_tokens * top_k, hidden), dtype=torch.float32, device=slots.device
    )
    for rank, count in enumerate(count_list):
        if count > 0:
            combined.index_copy_(0, recv_idx[rank, :count], recv_rows[rank, :count])
    return combined.view(num_tokens, top_k, hidden)


def ep_invariant_moe_combine(
    local_leaves_fp32: torch.Tensor,
    logical_topk_ids: torch.Tensor,
    *,
    physical_topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    ep_group: dist.ProcessGroup | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    transport: CombineTransport = "dense_slot_sum",
) -> torch.Tensor:
    """Layout-independent MoE combine across EP sizes and expert placements.

    Args:
        local_leaves_fp32: `[T, top_k, H]` FP32 weighted (and optionally
            post-normed) per-route contributions; remote slots are ignored.
        logical_topk_ids: `[T, top_k]` logical expert IDs (pre-EPLB) used to
            define canonical ascending slot order.
        physical_topk_ids: `[T, top_k]` physical expert IDs (post-EPLB) used
            with `expert_map` to determine local ownership; defaults to
            `logical_topk_ids`.
        expert_map: `[num_physical_experts]` int32 mapping physical expert ID
            to local slot (`>= 0`) or `-1` for remote experts.
        ep_group: Expert-parallel process group (None or size 1 for EP=off).
        out_dtype: Final output dtype (single RTNE cast at tree root).
        transport: `"dense_slot_sum"` (CUDA-graph-safe fixed-shape sum of
            canonicalized single-owner slots) or `"packed_all_to_all"`
            (eager-only padded gather of owned slots with zero wire FP ops).

    """
    num_tokens, _top_k, hidden = local_leaves_fp32.shape
    if num_tokens == 0:
        return torch.empty(
            (0, hidden), dtype=out_dtype, device=local_leaves_fp32.device
        )

    phys_ids = logical_topk_ids if physical_topk_ids is None else physical_topk_ids
    valid = phys_ids >= 0
    if expert_map is not None:
        local_mask = valid & (expert_map[phys_ids.clamp_min(0)] >= 0)
    else:
        local_mask = valid

    zero = torch.zeros((), dtype=torch.float32, device=local_leaves_fp32.device)
    slots = torch.where(
        local_mask.unsqueeze(-1), local_leaves_fp32.to(torch.float32), zero
    )
    slots = canonicalize_zero(slots)

    ep_size = (
        dist.get_world_size(ep_group)
        if ep_group is not None and dist.is_initialized()
        else 1
    )
    if ep_size > 1:
        assert ep_group is not None
        if transport == "dense_slot_sum":
            # Every (t, k) slot has at most one non-zero owner rank and every
            # zero is +0.0 (canonicalized above), so x + (+0.0) == x bit-exact
            # in IEEE-754 FP32 under any collective reduction order.
            slots = slots.contiguous()
            dist.all_reduce(slots, op=dist.ReduceOp.SUM, group=ep_group)
        elif transport == "packed_all_to_all":
            slots = _exchange_slots_packed(slots, local_mask, ep_group)
        else:
            raise ValueError(f"Unsupported combine transport: {transport!r}")

    order = canonical_expert_order(logical_topk_ids)
    ordered = slots.gather(1, order.unsqueeze(-1).expand_as(slots))
    return finalize_tree_root(tree_fold_fp32(ordered, dim=1), out_dtype)


def dp_ep_invariant_moe_combine(
    local_rows_fp32: torch.Tensor,
    send_dest_ranks: torch.Tensor,
    send_token_ids: torch.Tensor,
    send_slot_ids: torch.Tensor,
    logical_topk_ids: torch.Tensor,
    *,
    ep_group: dist.ProcessGroup | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """All-to-all DP+EP combine that preserves canonical expert-id tree order.

    Each rank supplies the `[N_send, H]` FP32 weighted expert outputs computed
    for its local experts along with each row's `(dest_rank, local_token_id,
    router_slot_id)`. Pure `all_to_all_single` delivers rows back to each
    token's owning rank without intermediate reduction; the owner scatters them
    into `[T_local, top_k, H]`, sorts by ascending logical `expert_id`, and
    folds with `tree_fold_fp32`.
    """
    num_local_tokens, top_k = logical_topk_ids.shape
    hidden = local_rows_fp32.shape[-1]
    device = local_rows_fp32.device

    if (
        num_local_tokens == 0
        and local_rows_fp32.shape[0] == 0
        and (ep_group is None or not dist.is_initialized())
    ):
        return torch.empty((0, hidden), dtype=out_dtype, device=device)

    world_size = (
        dist.get_world_size(ep_group)
        if ep_group is not None and dist.is_initialized()
        else 1
    )

    slots = torch.zeros(
        (num_local_tokens, top_k, hidden), dtype=torch.float32, device=device
    )
    if world_size == 1:
        if local_rows_fp32.shape[0] > 0:
            slots[send_token_ids, send_slot_ids] = canonicalize_zero(
                local_rows_fp32.to(torch.float32)
            )
    else:
        assert ep_group is not None
        sort_by_dest = send_dest_ranks.argsort(stable=True)
        dest_sorted = send_dest_ranks.index_select(0, sort_by_dest)
        rows_sorted = canonicalize_zero(
            local_rows_fp32.to(torch.float32).index_select(0, sort_by_dest)
        ).contiguous()
        meta_sorted = (
            torch.stack(
                (
                    send_token_ids.index_select(0, sort_by_dest),
                    send_slot_ids.index_select(0, sort_by_dest),
                ),
                dim=-1,
            )
            .to(torch.int64)
            .contiguous()
        )

        send_counts = torch.bincount(dest_sorted, minlength=world_size).to(torch.int64)
        recv_counts = torch.empty((world_size,), dtype=torch.int64, device=device)
        dist.all_to_all_single(recv_counts, send_counts, group=ep_group)

        in_splits = [int(c) for c in send_counts.tolist()]
        out_splits = [int(c) for c in recv_counts.tolist()]
        total_recv = sum(out_splits)

        recv_rows = torch.empty(
            (total_recv, hidden), dtype=torch.float32, device=device
        )
        recv_meta = torch.empty((total_recv, 2), dtype=torch.int64, device=device)
        dist.all_to_all_single(
            recv_rows,
            rows_sorted,
            output_split_sizes=out_splits,
            input_split_sizes=in_splits,
            group=ep_group,
        )
        dist.all_to_all_single(
            recv_meta,
            meta_sorted,
            output_split_sizes=out_splits,
            input_split_sizes=in_splits,
            group=ep_group,
        )
        if total_recv > 0:
            slots[recv_meta[:, 0], recv_meta[:, 1]] = recv_rows

    if num_local_tokens == 0:
        return torch.empty((0, hidden), dtype=out_dtype, device=device)
    order = canonical_expert_order(logical_topk_ids)
    ordered = slots.gather(1, order.unsqueeze(-1).expand_as(slots))
    return finalize_tree_root(tree_fold_fp32(ordered, dim=1), out_dtype)


def _finalize_from_local_root(
    local_root_fp32: torch.Tensor,
    topk_weights: torch.Tensor,
    logical_topk_ids: torch.Tensor,
    *,
    physical_topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    tp_group: dist.ProcessGroup | None = None,
    ep_group: dist.ProcessGroup | None = None,
    post_expert_norm: Callable[..., torch.Tensor] | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    transport: CombineTransport = "dense_slot_sum",
) -> torch.Tensor:
    """Finish TP upper-tree fold, optional post-norm, weighting, and EP combine."""
    expert_fp32 = fixed_tree_all_reduce_fp32(
        local_root_fp32, group=tp_group, out_dtype=None
    )

    phys_ids = logical_topk_ids if physical_topk_ids is None else physical_topk_ids
    valid = phys_ids >= 0
    if expert_map is not None:
        local_mask = valid & (expert_map[phys_ids.clamp_min(0)] >= 0)
    else:
        local_mask = valid

    if post_expert_norm is not None:
        zero = torch.zeros((), dtype=torch.float32, device=expert_fp32.device)
        masked = torch.where(local_mask.unsqueeze(-1), expert_fp32, zero)
        norm_in = finalize_tree_root(masked, out_dtype)
        flat_in = norm_in.reshape(-1, norm_in.shape[-1]).contiguous()
        forward_native = getattr(post_expert_norm, "forward_native", None)
        if not flat_in.is_cuda and callable(forward_native):
            normed = forward_native(flat_in, out_dtype=torch.float32)
        else:
            normed = post_expert_norm(flat_in, out_dtype=torch.float32)
        expert_fp32 = normed.view_as(expert_fp32)

    weighted_fp32 = expert_fp32 * topk_weights.to(torch.float32).unsqueeze(-1)
    return ep_invariant_moe_combine(
        weighted_fp32,
        logical_topk_ids,
        physical_topk_ids=physical_topk_ids,
        expert_map=expert_map,
        ep_group=ep_group,
        out_dtype=out_dtype,
        transport=transport,
    )


def tp_ep_invariant_moe_combine_from_leaves(
    local_leaf_partials_fp32: torch.Tensor,
    topk_weights: torch.Tensor,
    logical_topk_ids: torch.Tensor,
    *,
    physical_topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    tp_group: dist.ProcessGroup | None = None,
    ep_group: dist.ProcessGroup | None = None,
    post_expert_norm: Callable[..., torch.Tensor] | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    transport: CombineTransport = "dense_slot_sum",
) -> torch.Tensor:
    """Two-level TP+EP-invariant MoE combine from per-leaf FP32 GEMM2 partials."""
    local_root = tree_fold_fp32(local_leaf_partials_fp32, dim=0)
    return _finalize_from_local_root(
        local_root,
        topk_weights,
        logical_topk_ids,
        physical_topk_ids=physical_topk_ids,
        expert_map=expert_map,
        tp_group=tp_group,
        ep_group=ep_group,
        post_expert_norm=post_expert_norm,
        out_dtype=out_dtype,
        transport=transport,
    )


def validate_moe_tp_ep_invariant_config(
    moe_config: FusedMoEConfig,
    *,
    quant_method: object,
    params_dtype: torch.dtype,
    has_shared_experts: bool,
    has_routed_output_transform: bool,
    apply_router_weight_on_input: bool = False,
    is_substituted_experts: bool = False,
    is_zero_expert_router: bool = False,
) -> None:
    """Fail closed at MoERunner init when VLLM_TP_INVARIANT cannot cover a layer."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
    )
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )

    if not envs.VLLM_BATCH_INVARIANT:
        raise ValueError(
            "VLLM_TP_INVARIANT: MoE requires VLLM_BATCH_INVARIANT=1 so kernels "
            "and weight layouts stay on the batch-invariant Triton path"
        )
    pc = moe_config.moe_parallel_config
    if pc.tp_size not in TP_INVARIANT_SUPPORTED_TP:
        raise ValueError(
            "VLLM_TP_INVARIANT: MoE requires expert TP size in (1, 2, 4, 8), "
            f"got {pc.tp_size}"
        )
    if pc.dp_size > 1 or pc.pcp_size > 1 or pc.is_sequence_parallel:
        raise ValueError(
            "VLLM_TP_INVARIANT: MoE runner currently requires DP=1, PCP=1, and "
            "non-sequence-parallel MoE"
        )
    if pc.enable_eplb:
        raise ValueError(
            "VLLM_TP_INVARIANT: MoE with EPLB (enable_eplb=True) is not yet "
            "supported in v1"
        )
    if not isinstance(quant_method, UnquantizedFusedMoEMethod):
        raise ValueError(
            "VLLM_TP_INVARIANT: MoE requires an unquantized BF16 MoE method, "
            f"got {type(quant_method).__name__}"
        )
    backend = getattr(quant_method, "unquantized_backend", None)
    if backend not in (UnquantizedMoeBackend.TRITON, UnquantizedMoeBackend.CPU):
        raise ValueError(
            "VLLM_TP_INVARIANT: MoE requires Triton or CPU unquantized backend "
            f"(standard [gate; up] weight layout), got {backend!r}"
        )
    if moe_config.in_dtype != torch.bfloat16 or params_dtype != torch.bfloat16:
        raise ValueError("VLLM_TP_INVARIANT: MoE requires BF16 activations and weights")
    if moe_config.has_bias:
        raise ValueError("VLLM_TP_INVARIANT: MoE with expert bias is not yet supported")
    if moe_config.is_lora_enabled:
        raise ValueError("VLLM_TP_INVARIANT: MoE with LoRA is not yet supported")
    if apply_router_weight_on_input:
        raise ValueError(
            "VLLM_TP_INVARIANT: MoE with apply_router_weight_on_input is not "
            "yet supported"
        )
    if moe_config.skip_final_all_reduce:
        raise ValueError(
            "VLLM_TP_INVARIANT: MoE with skip_final_all_reduce is not yet supported"
        )
    if is_substituted_experts:
        raise ValueError(
            "VLLM_TP_INVARIANT: SubstitutedRoutedExperts is not yet supported"
        )
    if is_zero_expert_router:
        raise ValueError("VLLM_TP_INVARIANT: ZeroExpertRouter is not yet supported")

    supported_activations = (
        MoEActivation.SILU,
        MoEActivation.GELU,
        MoEActivation.GELU_TANH,
        MoEActivation.SWIGLUSTEP,
        MoEActivation.SITU,
    )
    if moe_config.activation not in supported_activations:
        raise ValueError(
            "VLLM_TP_INVARIANT: MoE requires a packed gated activation in "
            f"{tuple(a.value for a in supported_activations)}, "
            f"got {moe_config.activation.value!r}"
        )
    if (
        moe_config.intermediate_size_per_partition
        != moe_config.intermediate_size_per_partition_unpadded
    ):
        raise ValueError(
            "VLLM_TP_INVARIANT: MoE does not support per-TP intermediate padding "
            f"({moe_config.intermediate_size_per_partition} != "
            f"{moe_config.intermediate_size_per_partition_unpadded})"
        )
    global_inter = moe_config.intermediate_size_per_partition * pc.tp_size
    if global_inter <= 0 or global_inter % MOE_TP_INVARIANT_MIN_INTERMEDIATE != 0:
        raise ValueError(
            "VLLM_TP_INVARIANT: MoE requires positive global intermediate_size "
            f"divisible by {MOE_TP_INVARIANT_MIN_INTERMEDIATE}, got {global_inter}"
        )
    if has_shared_experts:
        raise ValueError(
            "VLLM_TP_INVARIANT: MoE layers with shared experts are not yet supported"
        )
    if has_routed_output_transform:
        raise ValueError(
            "VLLM_TP_INVARIANT: MoE layers with routed_output_transform are not "
            "yet supported"
        )


def tp_ep_invariant_moe_reference(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    logical_topk_ids: torch.Tensor,
    *,
    physical_topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    moe_tp_size: int = 1,
    tp_group: dist.ProcessGroup | None = None,
    ep_group: dist.ProcessGroup | None = None,
    post_expert_norm: Callable[..., torch.Tensor] | None = None,
    transport: CombineTransport = "dense_slot_sum",
) -> torch.Tensor:
    """Device-agnostic reference MoE forward implementing the two-level contract.

    Computes exact per-leaf SiLU-gated BF16 GEMM1 + FP32 GEMM2 partials over
    `L = TP_INVARIANT_LEAVES // moe_tp_size` local leaves and delegates to
    `tp_ep_invariant_moe_combine_from_leaves`. Used on CPU/gloo distributed
    tests and as a trainer-side reference.
    """
    num_tokens, hidden = x.shape
    if num_tokens == 0:
        return torch.empty((0, hidden), dtype=x.dtype, device=x.device)

    top_k = logical_topk_ids.shape[1]
    local_leaves = TP_INVARIANT_LEAVES // moe_tp_size
    i_local = w13.shape[1] // 2
    assert i_local % local_leaves == 0, (
        f"i_local={i_local} not divisible by {local_leaves} leaves"
    )
    i_leaf = i_local // local_leaves

    phys_ids = logical_topk_ids if physical_topk_ids is None else physical_topk_ids
    leaf_partials = torch.zeros(
        (local_leaves, num_tokens, top_k, hidden), dtype=torch.float32, device=x.device
    )
    x_f32 = x.to(torch.float32)

    for t in range(num_tokens):
        xt = x_f32[t]
        for slot in range(top_k):
            pid = int(phys_ids[t, slot].item())
            if pid < 0:
                continue
            local_e = pid if expert_map is None else int(expert_map[pid].item())
            if local_e < 0:
                continue
            w13_e = w13[local_e]
            w2_e = w2[local_e]
            for leaf in range(local_leaves):
                lo = leaf * i_leaf
                hi = lo + i_leaf
                gate = (xt @ w13_e[lo:hi].to(torch.float32).t()).to(x.dtype)
                up = (xt @ w13_e[i_local + lo : i_local + hi].to(torch.float32).t()).to(
                    x.dtype
                )
                act = (
                    torch.nn.functional.silu(gate.to(torch.float32))
                    * up.to(torch.float32)
                ).to(x.dtype)
                leaf_partials[leaf, t, slot] = (
                    act.to(torch.float32) @ w2_e[:, lo:hi].to(torch.float32).t()
                )

    return tp_ep_invariant_moe_combine_from_leaves(
        leaf_partials,
        topk_weights,
        logical_topk_ids,
        physical_topk_ids=physical_topk_ids,
        expert_map=expert_map,
        tp_group=tp_group if moe_tp_size > 1 else None,
        ep_group=ep_group if expert_map is not None else None,
        post_expert_norm=post_expert_norm,
        out_dtype=x.dtype,
        transport=transport,
    )


def _run_triton_moe_chunk(
    xc: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    logical_topk_ids: torch.Tensor,
    physical_topk_ids: torch.Tensor,
    *,
    activation: MoEActivation,
    act_cfg: ApplyMoEActivationConfig,
    global_num_experts: int,
    expert_map: torch.Tensor | None,
    moe_tp_size: int,
    tp_group: dist.ProcessGroup | None,
    ep_group: dist.ProcessGroup | None,
    post_expert_norm: Callable[..., torch.Tensor] | None,
) -> torch.Tensor:
    """Execute one token chunk with streaming O(log2(L)) FP32 tree fold."""
    from vllm.model_executor.layers.fused_moe.activation import (
        MoEActivation as _MoEActivation,
    )
    from vllm.model_executor.layers.fused_moe.activation import apply_moe_activation
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        invoke_fused_moe_triton_kernel,
    )
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.model_executor.layers.fused_moe.utils import swiglu_limit_func
    from vllm.triton_utils import tl

    num_tokens, hidden = xc.shape
    top_k = physical_topk_ids.shape[1]
    local_leaves = TP_INVARIANT_LEAVES // moe_tp_size
    i_local = w13.shape[1] // 2
    assert i_local % local_leaves == 0
    i_leaf = i_local // local_leaves

    config = dict(_BATCH_INVARIANT_MOE_DEFAULT_CONFIG)
    num_align_experts = w13.shape[0] if expert_map is None else global_num_experts
    skip_invalid = expert_map is not None
    sorted_ids, expert_ids, num_post_pad = moe_align_block_size(
        physical_topk_ids,
        config["BLOCK_SIZE_M"],
        num_align_experts,
        expert_map,
        ignore_invalid_experts=skip_invalid,
    )

    gu = xc.new_empty((num_tokens, top_k, 2 * i_leaf))
    half_out = xc.new_empty((num_tokens, top_k, i_leaf))
    act = xc.new_empty((num_tokens * top_k, i_leaf))
    c3 = torch.empty((num_tokens, top_k, hidden), dtype=torch.float32, device=xc.device)

    folder = _StreamingBinaryTreeFold()
    for leaf in range(local_leaves):
        for half, row0 in enumerate((leaf * i_leaf, i_local + leaf * i_leaf)):
            invoke_fused_moe_triton_kernel(
                xc,
                w13[:, row0 : row0 + i_leaf, :],
                half_out,
                None,
                None,
                None,
                sorted_ids,
                expert_ids,
                num_post_pad,
                False,
                top_k,
                config,
                compute_type=tl.bfloat16,
                use_fp8_w8a8=False,
                use_int8_w8a8=False,
                use_int8_w8a16=False,
                use_int4_w4a16=False,
                per_channel_quant=False,
                per_out_ch_quant=False,
            )
            gu[..., half * i_leaf : (half + 1) * i_leaf] = half_out

        if activation == _MoEActivation.SILU and act_cfg.clamp_limit is not None:
            swiglu_limit_func(act, gu.view(-1, 2 * i_leaf), act_cfg.clamp_limit)
        else:
            apply_moe_activation(
                activation, act, gu.view(-1, 2 * i_leaf), activation_config=act_cfg
            )

        c3.zero_()
        invoke_fused_moe_triton_kernel(
            act,
            w2[:, :, leaf * i_leaf : (leaf + 1) * i_leaf],
            c3,
            None,
            None,
            None,
            sorted_ids,
            expert_ids,
            num_post_pad,
            False,
            1,
            config,
            compute_type=tl.float32,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
            per_out_ch_quant=False,
        )
        # Clone when pushing an even leaf so the next leaf can reuse `c3` safely;
        # odd leaves are immediately summed into a fresh tensor by `push()`.
        folder.push(c3.clone() if (leaf % 2 == 0 and local_leaves > 1) else c3)

    local_root = folder.finalize()
    return _finalize_from_local_root(
        local_root,
        topk_weights,
        logical_topk_ids,
        physical_topk_ids=physical_topk_ids,
        expert_map=expert_map,
        tp_group=tp_group if moe_tp_size > 1 else None,
        ep_group=ep_group if expert_map is not None else None,
        post_expert_norm=post_expert_norm,
        out_dtype=xc.dtype,
        transport="dense_slot_sum",
    )


def tp_ep_invariant_triton_moe(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    logical_topk_ids: torch.Tensor,
    physical_topk_ids: torch.Tensor,
    *,
    activation: MoEActivation,
    activation_config: ApplyMoEActivationConfig | None,
    global_num_experts: int,
    expert_map: torch.Tensor | None,
    moe_tp_size: int,
    tp_group: dist.ProcessGroup | None,
    ep_group: dist.ProcessGroup | None,
    post_expert_norm: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    """Execute BF16 MoE experts under the TP/EP-invariant two-level tree on CUDA.

    Bounds FP32 intermediate memory via streaming O(log2(L)) tree folding and
    deterministic token chunking (zero host syncs, CUDA-graph safe, bit-exact).
    """
    from vllm.model_executor.layers.fused_moe.activation import ApplyMoEActivationConfig

    if not x.is_cuda:
        return tp_ep_invariant_moe_reference(
            x,
            w13,
            w2,
            topk_weights,
            logical_topk_ids,
            physical_topk_ids=physical_topk_ids,
            expert_map=expert_map,
            moe_tp_size=moe_tp_size,
            tp_group=tp_group,
            ep_group=ep_group,
            post_expert_norm=post_expert_norm,
        )

    num_tokens, hidden = x.shape
    if num_tokens == 0:
        return torch.empty((0, hidden), dtype=x.dtype, device=x.device)

    top_k = physical_topk_ids.shape[1]
    act_cfg = activation_config or ApplyMoEActivationConfig()
    chunk_tokens = max(1, _TP_INVARIANT_CHUNK_ELEMS // max(1, top_k * hidden))

    if num_tokens <= chunk_tokens:
        return _run_triton_moe_chunk(
            x.contiguous(),
            w13,
            w2,
            topk_weights,
            logical_topk_ids,
            physical_topk_ids,
            activation=activation,
            act_cfg=act_cfg,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            moe_tp_size=moe_tp_size,
            tp_group=tp_group,
            ep_group=ep_group,
            post_expert_norm=post_expert_norm,
        )

    out = torch.empty((num_tokens, hidden), dtype=x.dtype, device=x.device)
    for start in range(0, num_tokens, chunk_tokens):
        end = min(start + chunk_tokens, num_tokens)
        out[start:end] = _run_triton_moe_chunk(
            x[start:end].contiguous(),
            w13,
            w2,
            topk_weights[start:end],
            logical_topk_ids[start:end],
            physical_topk_ids[start:end],
            activation=activation,
            act_cfg=act_cfg,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            moe_tp_size=moe_tp_size,
            tp_group=tp_group,
            ep_group=ep_group,
            post_expert_norm=post_expert_norm,
        )
    return out
