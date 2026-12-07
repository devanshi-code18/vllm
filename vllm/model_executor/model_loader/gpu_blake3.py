# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standard unkeyed BLAKE3-256 hashing for PyTorch tensors on GPU and CPU.

Implements https://c2sp.org/BLAKE3 so GPU (Triton) and CPU (`blake3`) produce
bit-identical 32-byte digests for every tensor shape, dtype, alignment, and
byte length (including 0-byte tensors and tensors larger than 8 GiB).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import blake3 as _blake3
import numpy as np
import torch

from vllm.triton_utils import HAS_TRITON, tl, triton

_IV = (
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
)

# 128 chunks (128 KiB) per threadblock matches BLAKE3's power-of-two Merkle
# tree so multi-level reduction preserves the canonical left-full topology.
_GROUP = 128
# 20 binary-search steps cover up to 2**20 tensors in a single launch.
_BSEARCH_STEPS = 20
_MAX_BATCH_TENSORS = 1 << 19
# Threshold above which CPU blake3 uses multi-threading (digest is identical).
_CPU_PARALLEL_MIN_BYTES = 1 << 20
# Cap transient GPU allocations when materializing non-contiguous views.
_DEFAULT_MAX_STAGING_BYTES = 128 << 20


@triton.jit
def _rotr(x, n: tl.constexpr):
    return (x >> n) | (x << (32 - n))


@triton.jit
def _g(a, b, c, d, x, y):
    a = a + b + x
    d = _rotr(d ^ a, 16)
    c = c + d
    b = _rotr(b ^ c, 12)
    a = a + b + y
    d = _rotr(d ^ a, 8)
    c = c + d
    b = _rotr(b ^ c, 7)
    return a, b, c, d


@triton.jit
def _compress(h, m, counter, block_len, flags, IV: tl.constexpr):
    v0, v1, v2, v3, v4, v5, v6, v7 = h
    shape: tl.constexpr = h[0].shape
    v8 = tl.full(shape, IV[0], tl.uint32)
    v9 = tl.full(shape, IV[1], tl.uint32)
    v10 = tl.full(shape, IV[2], tl.uint32)
    v11 = tl.full(shape, IV[3], tl.uint32)
    v12 = tl.broadcast_to(counter.to(tl.uint32), shape)
    v13 = tl.broadcast_to((counter.to(tl.uint64) >> 32).to(tl.uint32), shape)
    v14 = tl.broadcast_to(block_len.to(tl.uint32), shape)
    v15 = tl.broadcast_to(flags.to(tl.uint32), shape)
    for _ in range(7):
        v0, v4, v8, v12 = _g(v0, v4, v8, v12, m[0], m[1])
        v1, v5, v9, v13 = _g(v1, v5, v9, v13, m[2], m[3])
        v2, v6, v10, v14 = _g(v2, v6, v10, v14, m[4], m[5])
        v3, v7, v11, v15 = _g(v3, v7, v11, v15, m[6], m[7])
        v0, v5, v10, v15 = _g(v0, v5, v10, v15, m[8], m[9])
        v1, v6, v11, v12 = _g(v1, v6, v11, v12, m[10], m[11])
        v2, v7, v8, v13 = _g(v2, v7, v8, v13, m[12], m[13])
        v3, v4, v9, v14 = _g(v3, v4, v9, v14, m[14], m[15])
        m = (
            m[2],
            m[6],
            m[3],
            m[10],
            m[7],
            m[0],
            m[4],
            m[13],
            m[1],
            m[11],
            m[12],
            m[5],
            m[9],
            m[14],
            m[15],
            m[8],
        )
    return (
        v0 ^ v8,
        v1 ^ v9,
        v2 ^ v10,
        v3 ^ v11,
        v4 ^ v12,
        v5 ^ v13,
        v6 ^ v14,
        v7 ^ v15,
    )


@triton.jit
def _initial_cv(SIZE: tl.constexpr, IV: tl.constexpr):
    return (
        tl.full((SIZE,), IV[0], tl.uint32),
        tl.full((SIZE,), IV[1], tl.uint32),
        tl.full((SIZE,), IV[2], tl.uint32),
        tl.full((SIZE,), IV[3], tl.uint32),
        tl.full((SIZE,), IV[4], tl.uint32),
        tl.full((SIZE,), IV[5], tl.uint32),
        tl.full((SIZE,), IV[6], tl.uint32),
        tl.full((SIZE,), IV[7], tl.uint32),
    )


@triton.jit
def _reduce_cv(h, count, is_root_group, GROUP: tl.constexpr, IV: tl.constexpr):
    for _ in tl.static_range(GROUP.bit_length() - 1):
        l0, r0 = tl.split(tl.reshape(h[0], (h[0].shape[0] // 2, 2)))
        l1, r1 = tl.split(tl.reshape(h[1], (h[0].shape[0] // 2, 2)))
        l2, r2 = tl.split(tl.reshape(h[2], (h[0].shape[0] // 2, 2)))
        l3, r3 = tl.split(tl.reshape(h[3], (h[0].shape[0] // 2, 2)))
        l4, r4 = tl.split(tl.reshape(h[4], (h[0].shape[0] // 2, 2)))
        l5, r5 = tl.split(tl.reshape(h[5], (h[0].shape[0] // 2, 2)))
        l6, r6 = tl.split(tl.reshape(h[6], (h[0].shape[0] // 2, 2)))
        l7, r7 = tl.split(tl.reshape(h[7], (h[0].shape[0] // 2, 2)))
        flags = tl.full((), 4, tl.uint32) | tl.where(
            is_root_group & (count == 2), 8, 0
        ).to(tl.uint32)
        parent = _compress(
            _initial_cv(h[0].shape[0] // 2, IV),
            (l0, l1, l2, l3, l4, l5, l6, l7, r0, r1, r2, r3, r4, r5, r6, r7),
            tl.zeros((), dtype=tl.uint64),
            tl.full((), 64, tl.uint32),
            flags,
            IV,
        )
        paired = 2 * tl.arange(0, h[0].shape[0] // 2) + 1 < count
        h = (
            tl.where(paired, parent[0], l0),
            tl.where(paired, parent[1], l1),
            tl.where(paired, parent[2], l2),
            tl.where(paired, parent[3], l3),
            tl.where(paired, parent[4], l4),
            tl.where(paired, parent[5], l5),
            tl.where(paired, parent[6], l6),
            tl.where(paired, parent[7], l7),
        )
        count = (count + 1) // 2
    return h


@triton.jit
def _bsearch_group(group_offsets, num_items, pid, STEPS: tl.constexpr):
    lo = tl.zeros((), dtype=tl.int64)
    hi = tl.cast(num_items, tl.int64)
    for _ in tl.static_range(STEPS):
        mid = (lo + hi) >> 1
        go_right = tl.load(group_offsets + mid) <= pid
        lo = tl.where(go_right, mid, lo)
        hi = tl.where(go_right, hi, mid)
    return lo


@triton.jit
def _load_word(data_u8, offset, nbytes, ALIGNED: tl.constexpr):
    if ALIGNED:
        return tl.load(
            data_u8.to(tl.pointer_type(tl.uint32)) + (offset >> 2),
            mask=offset < nbytes,
            other=0,
        )
    else:
        b0 = tl.load(data_u8 + offset, mask=offset < nbytes, other=0).to(tl.uint32)
        b1 = tl.load(data_u8 + offset + 1, mask=offset + 1 < nbytes, other=0).to(
            tl.uint32
        )
        b2 = tl.load(data_u8 + offset + 2, mask=offset + 2 < nbytes, other=0).to(
            tl.uint32
        )
        b3 = tl.load(data_u8 + offset + 3, mask=offset + 3 < nbytes, other=0).to(
            tl.uint32
        )
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)


@triton.jit
def _store_cv_1(out_ptr, slot, h):
    idx = tl.arange(0, 1)
    base = out_ptr + slot * 8
    for i in tl.static_range(8):
        tl.store(base + i + idx, h[i])


@triton.jit
def _store_cv_lane0(out_ptr, slot, h, GROUP: tl.constexpr):
    idx = tl.arange(0, GROUP)
    mask = idx == 0
    base = out_ptr + slot * 8
    for i in tl.static_range(8):
        tl.store(base + i + idx, h[i], mask=mask)


@triton.jit(do_not_specialize=["num_tensors"])
def _batched_chunk_kernel(
    ptrs,
    sizes,
    group_offsets,
    mid_offsets,
    final_out,
    mid_out,
    num_tensors,
    GROUP: tl.constexpr,
    ALIGNED: tl.constexpr,
    STEPS: tl.constexpr,
    IV: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tid = _bsearch_group(group_offsets, num_tensors, pid, STEPS)
    local_group = pid - tl.load(group_offsets + tid)
    data_u8 = tl.load(ptrs + tid).to(tl.pointer_type(tl.uint8))
    nbytes = tl.load(sizes + tid).to(tl.int64)

    n_chunks = tl.maximum(tl.cdiv(nbytes, 1024), 1)
    chunk_base = local_group * GROUP
    chunk = chunk_base + tl.arange(0, GROUP).to(tl.int64)
    count = tl.minimum(n_chunks - chunk_base, GROUP)
    is_root_group = n_chunks <= GROUP
    is_single_chunk = n_chunks == 1

    max_chunk_bytes = tl.minimum(nbytes - chunk_base * 1024, 1024)
    n_blocks = tl.maximum(tl.cdiv(max_chunk_bytes, 64), 1).to(tl.int32)

    h = _initial_cv(GROUP, IV)
    for block in range(n_blocks):
        offset = chunk * 1024 + block * 64
        m = (
            _load_word(data_u8, offset + 0, nbytes, ALIGNED),
            _load_word(data_u8, offset + 4, nbytes, ALIGNED),
            _load_word(data_u8, offset + 8, nbytes, ALIGNED),
            _load_word(data_u8, offset + 12, nbytes, ALIGNED),
            _load_word(data_u8, offset + 16, nbytes, ALIGNED),
            _load_word(data_u8, offset + 20, nbytes, ALIGNED),
            _load_word(data_u8, offset + 24, nbytes, ALIGNED),
            _load_word(data_u8, offset + 28, nbytes, ALIGNED),
            _load_word(data_u8, offset + 32, nbytes, ALIGNED),
            _load_word(data_u8, offset + 36, nbytes, ALIGNED),
            _load_word(data_u8, offset + 40, nbytes, ALIGNED),
            _load_word(data_u8, offset + 44, nbytes, ALIGNED),
            _load_word(data_u8, offset + 48, nbytes, ALIGNED),
            _load_word(data_u8, offset + 52, nbytes, ALIGNED),
            _load_word(data_u8, offset + 56, nbytes, ALIGNED),
            _load_word(data_u8, offset + 60, nbytes, ALIGNED),
        )
        is_last = (block == 15) | (offset + 64 >= nbytes)
        flags = tl.where(block == 0, 1, 0).to(tl.uint32) | tl.where(is_last, 2, 0).to(
            tl.uint32
        )
        flags = flags | tl.where(is_single_chunk & is_last, 8, 0).to(tl.uint32)
        block_len = tl.minimum(tl.maximum(nbytes - offset, 0), 64)
        next_h = _compress(h, m, chunk, block_len, flags, IV)
        active = (chunk < n_chunks) & (
            (offset < nbytes) | ((nbytes == 0) & (block == 0))
        )
        h = (
            tl.where(active, next_h[0], h[0]),
            tl.where(active, next_h[1], h[1]),
            tl.where(active, next_h[2], h[2]),
            tl.where(active, next_h[3], h[3]),
            tl.where(active, next_h[4], h[4]),
            tl.where(active, next_h[5], h[5]),
            tl.where(active, next_h[6], h[6]),
            tl.where(active, next_h[7], h[7]),
        )

    if count > 1:
        reduced = _reduce_cv(h, count, is_root_group, GROUP, IV)
        if is_root_group:
            _store_cv_1(final_out, tid, reduced)
        else:
            slot = tl.load(mid_offsets + tid) + local_group
            _store_cv_1(mid_out, slot, reduced)
    else:
        if is_root_group:
            _store_cv_lane0(final_out, tid, h, GROUP)
        else:
            slot = tl.load(mid_offsets + tid) + local_group
            _store_cv_lane0(mid_out, slot, h, GROUP)


@triton.jit(do_not_specialize=["num_active"])
def _batched_parent_kernel(
    in_nodes,
    in_offsets,
    in_counts,
    orig_tids,
    group_offsets,
    next_offsets,
    final_out,
    next_nodes,
    num_active,
    GROUP: tl.constexpr,
    STEPS: tl.constexpr,
    IV: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    aid = _bsearch_group(group_offsets, num_active, pid, STEPS)
    local_group = pid - tl.load(group_offsets + aid)
    n_nodes = tl.load(in_counts + aid).to(tl.int64)
    base_node = tl.load(in_offsets + aid).to(tl.int64) + local_group * GROUP
    count = tl.minimum(n_nodes - local_group * GROUP, GROUP)
    is_root_group = n_nodes <= GROUP

    lane = tl.arange(0, GROUP).to(tl.int64)
    node = base_node + lane
    valid = lane < count
    h = (
        tl.load(in_nodes + node * 8 + 0, mask=valid, other=0),
        tl.load(in_nodes + node * 8 + 1, mask=valid, other=0),
        tl.load(in_nodes + node * 8 + 2, mask=valid, other=0),
        tl.load(in_nodes + node * 8 + 3, mask=valid, other=0),
        tl.load(in_nodes + node * 8 + 4, mask=valid, other=0),
        tl.load(in_nodes + node * 8 + 5, mask=valid, other=0),
        tl.load(in_nodes + node * 8 + 6, mask=valid, other=0),
        tl.load(in_nodes + node * 8 + 7, mask=valid, other=0),
    )

    if count > 1:
        reduced = _reduce_cv(h, count, is_root_group, GROUP, IV)
        if is_root_group:
            orig_tid = tl.load(orig_tids + aid).to(tl.int64)
            _store_cv_1(final_out, orig_tid, reduced)
        else:
            slot = tl.load(next_offsets + aid).to(tl.int64) + local_group
            _store_cv_1(next_nodes, slot, reduced)
    else:
        if is_root_group:
            orig_tid = tl.load(orig_tids + aid).to(tl.int64)
            _store_cv_lane0(final_out, orig_tid, h, GROUP)
        else:
            slot = tl.load(next_offsets + aid).to(tl.int64) + local_group
            _store_cv_lane0(next_nodes, slot, h, GROUP)


@dataclass(frozen=True, slots=True)
class _ParentLevelSchedule:
    num_active: int
    total_groups: int
    next_total: int
    in_offsets_t: torch.Tensor
    in_counts_t: torch.Tensor
    orig_tids_t: torch.Tensor
    group_offsets_t: torch.Tensor
    next_offsets_t: torch.Tensor


@dataclass(frozen=True, slots=True)
class _GpuSubbatchSchedule:
    """Reusable GPU launch metadata for a fixed-address contiguous tensor set."""

    device: torch.device
    aligned: bool
    num_tensors: int
    total_groups: int
    mid_total: int
    ptrs_t: torch.Tensor
    sizes_t: torch.Tensor
    group_offsets_t: torch.Tensor
    mid_offsets_t: torch.Tensor
    parent_levels: tuple[_ParentLevelSchedule, ...]


def _i64_device(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr).to(device=device)


def _build_subbatch_schedule(
    ptr_arr: np.ndarray,
    size_arr: np.ndarray,
    device: torch.device,
    *,
    aligned: bool,
) -> _GpuSubbatchSchedule:
    """Compute leaf and parent Merkle schedules in vectorized numpy + H2D."""
    n = int(size_arr.shape[0])
    n_chunks = np.maximum((size_arr + 1023) >> 10, 1)
    group_counts = (n_chunks + (_GROUP - 1)) // _GROUP
    group_offsets = np.empty(n + 1, dtype=np.int64)
    group_offsets[0] = 0
    np.cumsum(group_counts, out=group_offsets[1:])
    total_groups = int(group_offsets[-1])

    multi_mask = group_counts > 1
    active_tids = np.flatnonzero(multi_mask).astype(np.int64)
    active_counts = group_counts[multi_mask]
    mid_offsets = np.zeros(n, dtype=np.int64)
    if active_counts.size:
        active_offs = np.empty(active_counts.size, dtype=np.int64)
        active_offs[0] = 0
        if active_counts.size > 1:
            np.cumsum(active_counts[:-1], out=active_offs[1:])
        mid_offsets[multi_mask] = active_offs
        mid_total = int(active_offs[-1] + active_counts[-1])
    else:
        active_offs = np.empty(0, dtype=np.int64)
        mid_total = 0

    with torch.accelerator.device_index(device.index):
        ptrs_t = _i64_device(ptr_arr, device)
        sizes_t = _i64_device(size_arr, device)
        group_offsets_t = _i64_device(group_offsets, device)
        mid_offsets_t = _i64_device(mid_offsets, device)

        levels: list[_ParentLevelSchedule] = []
        while active_tids.size:
            num_active = int(active_tids.size)
            pg_counts = (active_counts + (_GROUP - 1)) // _GROUP
            pg_offsets = np.empty(num_active + 1, dtype=np.int64)
            pg_offsets[0] = 0
            np.cumsum(pg_counts, out=pg_offsets[1:])
            next_mask = pg_counts > 1
            next_counts = pg_counts[next_mask]
            next_offs = np.zeros(num_active, dtype=np.int64)
            if next_counts.size:
                compact_next = np.empty(next_counts.size, dtype=np.int64)
                compact_next[0] = 0
                if next_counts.size > 1:
                    np.cumsum(next_counts[:-1], out=compact_next[1:])
                next_offs[next_mask] = compact_next
                next_total = int(compact_next[-1] + next_counts[-1])
            else:
                compact_next = np.empty(0, dtype=np.int64)
                next_total = 0

            levels.append(
                _ParentLevelSchedule(
                    num_active=num_active,
                    total_groups=int(pg_offsets[-1]),
                    next_total=next_total,
                    in_offsets_t=_i64_device(active_offs, device),
                    in_counts_t=_i64_device(active_counts, device),
                    orig_tids_t=_i64_device(active_tids, device),
                    group_offsets_t=_i64_device(pg_offsets, device),
                    next_offsets_t=_i64_device(next_offs, device),
                )
            )
            active_tids = active_tids[next_mask]
            active_counts = next_counts
            active_offs = compact_next

    return _GpuSubbatchSchedule(
        device=device,
        aligned=aligned,
        num_tensors=n,
        total_groups=total_groups,
        mid_total=mid_total,
        ptrs_t=ptrs_t,
        sizes_t=sizes_t,
        group_offsets_t=group_offsets_t,
        mid_offsets_t=mid_offsets_t,
        parent_levels=tuple(levels),
    )


def _execute_subbatch_schedule(schedule: _GpuSubbatchSchedule) -> np.ndarray:
    """Run one compiled GPU BLAKE3 schedule and return an `(N, 32)` uint8 array."""
    with torch.accelerator.device_index(schedule.device.index):
        final_out = torch.empty(
            (schedule.num_tensors, 8), dtype=torch.uint32, device=schedule.device
        )
        mid_out = torch.empty(
            (max(schedule.mid_total, 1), 8), dtype=torch.uint32, device=schedule.device
        )
        _batched_chunk_kernel[(schedule.total_groups,)](
            schedule.ptrs_t,
            schedule.sizes_t,
            schedule.group_offsets_t,
            schedule.mid_offsets_t,
            final_out,
            mid_out,
            schedule.num_tensors,
            GROUP=_GROUP,
            ALIGNED=schedule.aligned,
            STEPS=_BSEARCH_STEPS,
            IV=_IV,
            num_warps=4,
        )
        in_nodes = mid_out
        for lvl in schedule.parent_levels:
            next_nodes = torch.empty(
                (max(lvl.next_total, 1), 8), dtype=torch.uint32, device=schedule.device
            )
            _batched_parent_kernel[(lvl.total_groups,)](
                in_nodes,
                lvl.in_offsets_t,
                lvl.in_counts_t,
                lvl.orig_tids_t,
                lvl.group_offsets_t,
                lvl.next_offsets_t,
                final_out,
                next_nodes,
                lvl.num_active,
                GROUP=_GROUP,
                STEPS=_BSEARCH_STEPS,
                IV=_IV,
                num_warps=4,
            )
            in_nodes = next_nodes
        # Single digest-only D2H readback synchronizes before caller frees inputs.
        return (
            final_out.view(torch.uint8).reshape(schedule.num_tensors, 32).cpu().numpy()
        )


@dataclass(frozen=True, slots=True)
class CompiledGpuBlake3Batch:
    """Pre-compiled GPU BLAKE3 schedule for repeated hashing at fixed addresses.

    Under direct weight reload, parameter storages stay at fixed CUDA addresses
    across RL steps. Reusing this schedule avoids rebuilding GPU metadata
    tensors and skips PyTorch view construction on every step.
    """

    num_tensors: int
    expected_ptrs: tuple[int, ...]
    expected_sizes: tuple[int, ...]
    expected_devices: tuple[torch.device, ...]
    subbatches: tuple[tuple[np.ndarray, _GpuSubbatchSchedule], ...]

    def matches(self, tensors: Sequence[torch.Tensor]) -> bool:
        if len(tensors) != self.num_tensors:
            return False
        for t, ptr, sz, dev in zip(
            tensors,
            self.expected_ptrs,
            self.expected_sizes,
            self.expected_devices,
        ):
            if (
                t.layout != torch.strided
                or t.device != dev
                or t.data_ptr() != ptr
                or t.nbytes != sz
                or not t.is_contiguous()
                or t.is_conj()
                or t.is_neg()
            ):
                return False
        return True

    def execute_array(self) -> np.ndarray:
        """Hash all tensors in the batch; returns a contiguous `(N, 32)` uint8 array."""
        if self.num_tensors == 0:
            return np.empty((0, 32), dtype=np.uint8)
        if len(self.subbatches) == 1:
            indices, sched = self.subbatches[0]
            arr = _execute_subbatch_schedule(sched)
            if int(indices.shape[0]) == self.num_tensors and np.array_equal(
                indices, np.arange(self.num_tensors, dtype=np.int64)
            ):
                return arr
            out = np.empty((self.num_tensors, 32), dtype=np.uint8)
            out[indices] = arr
            return out
        out = np.empty((self.num_tensors, 32), dtype=np.uint8)
        for indices, sched in self.subbatches:
            out[indices] = _execute_subbatch_schedule(sched)
        return out


def try_compile_gpu_blake3_batch(
    tensors: Sequence[torch.Tensor],
) -> CompiledGpuBlake3Batch | None:
    """Build a reusable `CompiledGpuBlake3Batch` for contiguous CUDA tensors."""
    if not tensors or not HAS_TRITON:
        return None
    n = len(tensors)
    by_device: dict[torch.device, tuple[list[int], list[int], list[int]]] = {}
    all_ptrs: list[int] = []
    all_sizes: list[int] = []
    all_devices: list[torch.device] = []
    for idx, t in enumerate(tensors):
        if (
            t.layout != torch.strided
            or t.device.type != "cuda"
            or not t.is_contiguous()
            or t.is_conj()
            or t.is_neg()
        ):
            return None
        ptr = t.data_ptr()
        sz = t.nbytes
        all_ptrs.append(ptr)
        all_sizes.append(sz)
        all_devices.append(t.device)
        entry = by_device.get(t.device)
        if entry is None:
            by_device[t.device] = ([idx], [ptr], [sz])
        else:
            entry[0].append(idx)
            entry[1].append(ptr)
            entry[2].append(sz)

    subbatches: list[tuple[np.ndarray, _GpuSubbatchSchedule]] = []
    for dev, (idxs, ptrs, sizes) in by_device.items():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        ptr_arr = np.asarray(ptrs, dtype=np.uint64).view(np.int64)
        sz_arr = np.asarray(sizes, dtype=np.int64)
        aligned_mask = (sz_arr > 0) & ((ptr_arr & 3) == 0) & ((sz_arr & 3) == 0)
        for is_aligned, mask in ((True, aligned_mask), (False, ~aligned_mask)):
            sub_idx = idx_arr[mask]
            if sub_idx.size == 0:
                continue
            sub_ptrs = ptr_arr[mask]
            sub_sizes = sz_arr[mask]
            for start in range(0, int(sub_idx.size), _MAX_BATCH_TENSORS):
                end = start + _MAX_BATCH_TENSORS
                sched = _build_subbatch_schedule(
                    sub_ptrs[start:end],
                    sub_sizes[start:end],
                    dev,
                    aligned=is_aligned,
                )
                subbatches.append((sub_idx[start:end], sched))

    return CompiledGpuBlake3Batch(
        num_tensors=n,
        expected_ptrs=tuple(all_ptrs),
        expected_sizes=tuple(all_sizes),
        expected_devices=tuple(all_devices),
        subbatches=tuple(subbatches),
    )


def _blake3_cpu(tensor: torch.Tensor) -> bytes:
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
    mv = memoryview(raw)
    threads = _blake3.blake3.AUTO if mv.nbytes >= _CPU_PARALLEL_MIN_BYTES else 1
    return _blake3.blake3(mv, max_threads=threads).digest()


def _flush_gpu_ptrs(
    indices: list[int],
    ptrs: list[int],
    sizes: list[int],
    keepalive: list[torch.Tensor],
    device: torch.device,
    out_arr: np.ndarray,
) -> None:
    if not indices:
        return
    idx_arr = np.asarray(indices, dtype=np.int64)
    ptr_arr = np.asarray(ptrs, dtype=np.uint64).view(np.int64)
    sz_arr = np.asarray(sizes, dtype=np.int64)
    aligned_mask = (sz_arr > 0) & ((ptr_arr & 3) == 0) & ((sz_arr & 3) == 0)
    for is_aligned, mask in ((True, aligned_mask), (False, ~aligned_mask)):
        sub_idx = idx_arr[mask]
        if sub_idx.size == 0:
            continue
        sub_ptrs = ptr_arr[mask]
        sub_sizes = sz_arr[mask]
        for start in range(0, int(sub_idx.size), _MAX_BATCH_TENSORS):
            end = start + _MAX_BATCH_TENSORS
            sched = _build_subbatch_schedule(
                sub_ptrs[start:end], sub_sizes[start:end], device, aligned=is_aligned
            )
            out_arr[sub_idx[start:end]] = _execute_subbatch_schedule(sched)
    # Keep staged/source tensors alive until D2H readback finishes above.
    del keepalive


def blake3_tensors_array(
    tensors: Sequence[torch.Tensor],
    *,
    max_staging_bytes: int = _DEFAULT_MAX_STAGING_BYTES,
) -> np.ndarray:
    """Compute unkeyed BLAKE3-256 digests as a contiguous `(N, 32)` uint8 array.

    Contiguous CUDA/ROCm tensors are hashed in place with zero intermediate
    PyTorch view allocations and one digest-only host readback. Non-contiguous
    GPU views are staged in bounded batches (`max_staging_bytes`) so peak extra
    VRAM stays small. CPU and non-CUDA tensors use the `blake3` library and
    produce bit-identical digests.
    """
    n = len(tensors)
    if n == 0:
        return np.empty((0, 32), dtype=np.uint8)
    out = np.empty((n, 32), dtype=np.uint8)
    # dev -> (indices, ptrs, sizes, keepalive, staged_bytes)
    gpu_groups: dict[
        torch.device,
        tuple[list[int], list[int], list[int], list[torch.Tensor], int],
    ] = {}

    for idx, tensor in enumerate(tensors):
        if tensor.layout != torch.strided:
            raise ValueError(
                f"BLAKE3 requires strided dense tensors, got layout={tensor.layout}"
            )
        # Check device.type == "cuda" rather than tensor.is_cuda so accelerator
        # shims that alias is_cuda do not enter the CUDA/ROCm Triton kernel.
        if HAS_TRITON and tensor.device.type == "cuda":
            dev = tensor.device
            needs_copy = (
                not tensor.is_contiguous() or tensor.is_conj() or tensor.is_neg()
            )
            staged_bytes = tensor.nbytes if needs_copy else 0
            grp = gpu_groups.get(dev)
            if grp is not None:
                idxs, ptrs, sizes, keep, cur_staged = grp
                if (
                    needs_copy
                    and cur_staged > 0
                    and cur_staged + staged_bytes > max_staging_bytes
                ):
                    _flush_gpu_ptrs(idxs, ptrs, sizes, keep, dev, out)
                    idxs, ptrs, sizes, keep, cur_staged = [], [], [], [], 0
            else:
                idxs, ptrs, sizes, keep, cur_staged = [], [], [], [], 0

            if needs_copy:
                src = tensor.detach().resolve_conj().resolve_neg().contiguous()
            else:
                src = tensor
            idxs.append(idx)
            ptrs.append(src.data_ptr())
            sizes.append(src.nbytes)
            keep.append(src)
            gpu_groups[dev] = (idxs, ptrs, sizes, keep, cur_staged + staged_bytes)
        else:
            out[idx] = np.frombuffer(_blake3_cpu(tensor), dtype=np.uint8)

    for dev, (idxs, ptrs, sizes, keep, _) in gpu_groups.items():
        _flush_gpu_ptrs(idxs, ptrs, sizes, keep, dev, out)

    return out


def blake3_tensors(
    tensors: Sequence[torch.Tensor],
    *,
    max_staging_bytes: int = _DEFAULT_MAX_STAGING_BYTES,
) -> list[bytes]:
    """Compute unkeyed BLAKE3-256 digests of each tensor's logical row-major bytes."""
    if not tensors:
        return []
    arr = blake3_tensors_array(tensors, max_staging_bytes=max_staging_bytes)
    raw = arr.tobytes()
    return [raw[i : i + 32] for i in range(0, len(raw), 32)]


def blake3_tensor(tensor: torch.Tensor) -> bytes:
    """Compute the 32-byte unkeyed BLAKE3-256 digest of a tensor's raw bytes."""
    return blake3_tensors([tensor])[0]
