# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layout-aware, GPU-native weight fingerprinting for RL weight sync verification.

Verifies bit-for-bit that engine weights match trainer weights on every RL step
(not only step-0 reset-and-compare), across TP/PP/EP sharding, fused/packed
parameters (`qkv_proj`, `gate_up_proj`, stacked MoE experts), padded MoE/vocab
weights, load-time dtype casts, and quantized checkpoints (FP8/NVFP4/MXFP4
weights + scales before post-load weight processing).
"""

import weakref
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, cast

import blake3 as _blake3
import numpy as np
import torch
import torch.nn as nn
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from vllm.model_executor.model_loader.gpu_blake3 import (
    CompiledGpuBlake3Batch,
    blake3_tensors_array,
    try_compile_gpu_blake3_batch,
)
from vllm.model_executor.model_loader.reload.direct import (
    direct_reload_active,
    loadable_tensors,
)
from vllm.model_executor.model_loader.reload.geometry import Box
from vllm.model_executor.model_loader.reload.plan import LoadPlan, _same_bits
from vllm.model_executor.parameter import SharedWeightParameter

__all__ = [
    "FINGERPRINT_ALGORITHM",
    "FingerprintDiff",
    "RankShardPlan",
    "ShardFingerprintAccumulator",
    "ShardMismatch",
    "ShardSpec",
    "WeightFingerprint",
    "compare_fingerprints",
    "export_shard_plan",
    "fingerprint_checkpoint_shards",
    "fingerprint_planned_weights",
    "fingerprint_runtime_weights",
    "storage_identity_fingerprint",
]

FINGERPRINT_ALGORITHM = "blake3-256"
_SCHEMA_DOMAIN = b"vllm-weight-fingerprint-schema-v1\x00"
_ROOT_DOMAIN = b"vllm-weight-fingerprint-v1\x00"
_REPLICA_MISMATCH_DIGEST = "<replica-mismatch>"
_DEFAULT_ACCUMULATOR_BATCH_BYTES = 1 << 30  # 1 GiB unique parent storages


def _dtype_to_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _name_to_dtype(name: str) -> torch.dtype:
    clean = name.removeprefix("torch.")
    dtype = getattr(torch, clean, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unknown torch dtype name: {name!r}")
    return dtype


def _format_box(box: Box) -> str:
    return "[" + ",".join(f"{start}:{stop}" for start, stop in box) + "]"


def _parse_box(raw: Sequence[Sequence[int]]) -> Box:
    return tuple((int(pair[0]), int(pair[1])) for pair in raw)


def _box_shape(box: Box) -> tuple[int, ...]:
    return tuple(stop - start for start, stop in box)


def _shard_key(name: str, box: Box, dtype_suffix: str | None = None) -> str:
    base = f"{name}{_format_box(box)}"
    return f"{base}@{dtype_suffix}" if dtype_suffix is not None else base


def _compute_schema_digest(
    *,
    algorithm: str,
    scope: str,
    sorted_keys: Sequence[str],
    metadata: Mapping[str, tuple[str, tuple[int, ...]]],
) -> bytes:
    """Commit uniquely to `(algorithm, scope)` and ordered `(key, dtype, shape)`."""
    h = _blake3.blake3()
    h.update(_SCHEMA_DOMAIN)
    h.update(algorithm.encode())
    h.update(b"\x00")
    h.update(scope.encode())
    h.update(b"\x00")
    lines = [
        f"{key}\x1f{metadata[key][0]}\x1f{list(metadata[key][1])}\n"
        for key in sorted_keys
    ]
    h.update("".join(lines).encode())
    return h.digest()


def _compute_root_digest_from_raw(
    schema_digest: bytes,
    raw_digests_concat: bytes | memoryview,
    replica_mismatches: Sequence[str],
) -> str:
    """Domain-separated BLAKE3-256 over cached schema digest + raw 32B digests."""
    h = _blake3.blake3()
    h.update(_ROOT_DOMAIN)
    h.update(schema_digest)
    h.update(len(raw_digests_concat).to_bytes(8, "little"))
    h.update(raw_digests_concat)
    h.update(b"\x00replicas\x00")
    for key in sorted(replica_mismatches):
        h.update(f"{key}\n".encode())
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class ShardSpec:
    """One checkpoint-coordinate slice owned by an engine rank."""

    name: str
    box: Box
    dtype: str
    shape: tuple[int, ...]
    key: str

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "box": [[s, e] for s, e in self.box],
            "dtype": self.dtype,
        }
        if self.key != _shard_key(self.name, self.box):
            out["key"] = self.key
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ShardSpec":
        box = _parse_box(data["box"])
        raw_shape = data.get("shape")
        shape = (
            tuple(int(x) for x in raw_shape)
            if raw_shape is not None
            else _box_shape(box)
        )
        name = str(data["name"])
        dtype = str(data["dtype"])
        key = str(data.get("key") or _shard_key(name, box))
        return cls(name=name, box=box, dtype=dtype, shape=shape, key=key)


@dataclass(frozen=True)
class RankShardPlan:
    """Serializable description of every checkpoint shard an engine rank owns."""

    rank_id: str
    shards: tuple[ShardSpec, ...]
    unneeded: tuple[str, ...] = ()
    fallbacks: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank_id": self.rank_id,
            "shards": [s.to_dict() for s in self.shards],
            "unneeded": list(self.unneeded),
            "fallbacks": dict(self.fallbacks),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RankShardPlan":
        return cls(
            rank_id=str(data.get("rank_id", "")),
            shards=tuple(ShardSpec.from_dict(s) for s in data["shards"]),
            unneeded=tuple(str(n) for n in data.get("unneeded", ())),
            fallbacks={
                str(k): str(v) for k, v in (data.get("fallbacks") or {}).items()
            },
        )


class WeightFingerprint:
    """Bit-exact per-shard BLAKE3-256 fingerprint for one engine rank.

    Immutable after construction. Stores raw 32-byte digests compactly on the
    steady-state happy path so comparing root `digest`s across 30k+ MoE shards
    allocates zero Python hex strings; `.shards` materializes lazily as a
    read-only mapping on first access (e.g., on mismatch or `to_dict()`).
    """

    __slots__ = (
        "rank_id",
        "scope",
        "digest",
        "fallbacks",
        "replica_mismatches",
        "algorithm",
        "_shards",
        "_shards_view",
        "_metadata_view",
        "_sorted_keys",
        "_raw_digests",
        "_replica_set",
        "_verified_digest",
    )

    rank_id: str
    scope: str
    digest: str
    fallbacks: Mapping[str, str]
    replica_mismatches: tuple[str, ...]
    algorithm: str
    _shards: dict[str, str] | None
    _shards_view: Mapping[str, str] | None
    _metadata_view: Mapping[str, tuple[str, tuple[int, ...]]]
    _sorted_keys: tuple[str, ...]
    _raw_digests: bytes
    _replica_set: frozenset[str]
    _verified_digest: bool

    def __init__(
        self,
        rank_id: str,
        scope: str,
        digest: str,
        shards: Mapping[str, str],
        metadata: Mapping[str, tuple[str, tuple[int, ...]]],
        fallbacks: Mapping[str, str],
        replica_mismatches: tuple[str, ...] = (),
        algorithm: str = FINGERPRINT_ALGORITHM,
    ) -> None:
        shards_copy = dict(shards)
        meta_copy = dict(metadata)
        object.__setattr__(self, "rank_id", rank_id)
        object.__setattr__(self, "scope", scope)
        object.__setattr__(self, "digest", digest)
        object.__setattr__(self, "fallbacks", MappingProxyType(dict(fallbacks)))
        object.__setattr__(self, "replica_mismatches", tuple(replica_mismatches))
        object.__setattr__(self, "algorithm", algorithm)
        object.__setattr__(self, "_shards", shards_copy)
        object.__setattr__(self, "_shards_view", MappingProxyType(shards_copy))
        object.__setattr__(self, "_metadata_view", MappingProxyType(meta_copy))
        object.__setattr__(self, "_sorted_keys", ())
        object.__setattr__(self, "_raw_digests", b"")
        object.__setattr__(self, "_replica_set", frozenset(replica_mismatches))
        object.__setattr__(self, "_verified_digest", False)

    @classmethod
    def _from_packed(
        cls,
        *,
        rank_id: str,
        scope: str,
        digest: str,
        sorted_keys: tuple[str, ...],
        raw_digests: bytes,
        metadata: Mapping[str, tuple[str, tuple[int, ...]]],
        fallbacks: Mapping[str, str],
        replica_mismatches: tuple[str, ...] = (),
        algorithm: str = FINGERPRINT_ALGORITHM,
    ) -> "WeightFingerprint":
        obj = cls.__new__(cls)
        object.__setattr__(obj, "rank_id", rank_id)
        object.__setattr__(obj, "scope", scope)
        object.__setattr__(obj, "digest", digest)
        object.__setattr__(obj, "fallbacks", MappingProxyType(dict(fallbacks)))
        object.__setattr__(obj, "replica_mismatches", tuple(replica_mismatches))
        object.__setattr__(obj, "algorithm", algorithm)
        object.__setattr__(obj, "_shards", None)
        object.__setattr__(obj, "_shards_view", None)
        object.__setattr__(
            obj,
            "_metadata_view",
            metadata
            if isinstance(metadata, MappingProxyType)
            else MappingProxyType(dict(metadata)),
        )
        object.__setattr__(obj, "_sorted_keys", sorted_keys)
        object.__setattr__(obj, "_raw_digests", raw_digests)
        object.__setattr__(obj, "_replica_set", frozenset(replica_mismatches))
        object.__setattr__(obj, "_verified_digest", True)
        return obj

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"WeightFingerprint is immutable (cannot set {name!r})")

    @property
    def num_shards(self) -> int:
        if self._shards is not None:
            return len(self._shards)
        return len(self._sorted_keys)

    @property
    def shards(self) -> Mapping[str, str]:
        view = self._shards_view
        if view is None:
            big_hex = self._raw_digests.hex()
            if not self._replica_set:
                built = {
                    key: big_hex[i * 64 : (i + 1) * 64]
                    for i, key in enumerate(self._sorted_keys)
                }
            else:
                rset = self._replica_set
                built = {
                    key: (
                        _REPLICA_MISMATCH_DIGEST
                        if key in rset
                        else big_hex[i * 64 : (i + 1) * 64]
                    )
                    for i, key in enumerate(self._sorted_keys)
                }
            view = MappingProxyType(built)
            object.__setattr__(self, "_shards", built)
            object.__setattr__(self, "_shards_view", view)
        return view

    @property
    def metadata(self) -> Mapping[str, tuple[str, tuple[int, ...]]]:
        return self._metadata_view

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, WeightFingerprint):
            return NotImplemented
        return (
            self.algorithm == other.algorithm
            and self.rank_id == other.rank_id
            and self.scope == other.scope
            and self.digest == other.digest
            and self.replica_mismatches == other.replica_mismatches
            and self.fallbacks == other.fallbacks
            and self.metadata == other.metadata
            and self.shards == other.shards
        )

    def __repr__(self) -> str:
        return (
            f"WeightFingerprint(rank_id={self.rank_id!r}, scope={self.scope!r}, "
            f"num_shards={self.num_shards}, digest={self.digest[:16]!r}...)"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "rank_id": self.rank_id,
            "scope": self.scope,
            "digest": self.digest,
            "shards": dict(self.shards),
            "metadata": {
                k: [dt, list(shape)] for k, (dt, shape) in self.metadata.items()
            },
            "fallbacks": dict(self.fallbacks),
            "replica_mismatches": list(self.replica_mismatches),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WeightFingerprint":
        return cls(
            algorithm=str(data.get("algorithm", FINGERPRINT_ALGORITHM)),
            rank_id=str(data.get("rank_id", "")),
            scope=str(data["scope"]),
            digest=str(data["digest"]),
            shards={str(k): str(v) for k, v in data["shards"].items()},
            metadata={
                str(k): (str(v[0]), tuple(int(x) for x in v[1]))
                for k, v in data["metadata"].items()
            },
            fallbacks={
                str(k): str(v) for k, v in (data.get("fallbacks") or {}).items()
            },
            replica_mismatches=tuple(
                str(k) for k in data.get("replica_mismatches", ())
            ),
        )


@dataclass(frozen=True, slots=True)
class ShardMismatch:
    """One mismatched shard between trainer expected and engine actual fingerprints."""

    key: str
    expected_digest: str | None
    actual_digest: str | None
    reason: str


@dataclass(frozen=True, slots=True)
class FingerprintDiff:
    """Comparison result between two `WeightFingerprint` objects."""

    match: bool
    rank_id: str
    mismatched: tuple[ShardMismatch, ...] = ()
    missing: tuple[str, ...] = ()
    unexpected: tuple[str, ...] = ()
    replica_mismatches: tuple[str, ...] = ()

    def summary(self, max_items: int = 8) -> str:
        if self.match:
            return f"rank={self.rank_id or '0'}: match"
        parts: list[str] = []
        if self.mismatched:
            keys = [m.key for m in self.mismatched[:max_items]]
            parts.append(f"{len(self.mismatched)} mismatched ({keys})")
        if self.missing:
            parts.append(
                f"{len(self.missing)} missing ({list(self.missing[:max_items])})"
            )
        if self.unexpected:
            unexp = list(self.unexpected[:max_items])
            parts.append(f"{len(self.unexpected)} unexpected ({unexp})")
        if self.replica_mismatches:
            parts.append(
                f"{len(self.replica_mismatches)} replica_mismatches "
                f"({list(self.replica_mismatches[:max_items])})"
            )
        return f"rank={self.rank_id or '0'}: " + "; ".join(parts)


@dataclass(slots=True)
class _CompiledLoadPlanFingerprint:
    """Cached per-LoadPlan shard schedule, schema digest, and GPU launch plan.

    Holds no strong references to `LoadPlan` or model weight tensors so GPU
    memory is released immediately when the `LoadPlan` is garbage-collected.
    """

    specs: tuple[ShardSpec, ...]
    sorted_keys: tuple[str, ...]
    unneeded: tuple[str, ...]
    fallbacks: dict[str, str]
    metadata: Mapping[str, tuple[str, tuple[int, ...]]]
    schema_digest: bytes
    tensor_locs: tuple[tuple[str, int], ...]
    # None when every spec has exactly 1 destination (the 99.9% fast path).
    spans: tuple[tuple[int, int], ...] | None
    gpu_batch: CompiledGpuBlake3Batch | None = None


_MAX_LOAD_PLAN_CACHE = 32
_LOAD_PLAN_CACHE: dict[
    tuple[int, int, int],
    tuple[weakref.ref[torch.Tensor], _CompiledLoadPlanFingerprint],
] = {}


def _plan_shard_groups(
    plan: LoadPlan,
) -> tuple[
    list[tuple[ShardSpec, list[int]]],
    list[str],
    dict[str, str],
]:
    """Group each direct LoadPlan entry's writes into canonical `ShardSpec`s."""
    groups: list[tuple[ShardSpec, list[int]]] = []
    unneeded: list[str] = []
    fallbacks: dict[str, str] = {}

    for name in sorted(plan.entries):
        entry = plan.entries[name]
        if entry.writes is None:
            fallbacks[name] = entry.reason or "fallback"
            continue
        if not entry.writes:
            unneeded.append(name)
            continue

        by_box_dtype: dict[tuple[Box, str], list[int]] = {}
        dtypes_per_box: dict[Box, set[str]] = {}
        for idx, write in enumerate(entry.writes):
            target_dtype = _dtype_to_name(write.dtype or entry.dtype)
            by_box_dtype.setdefault((write.src, target_dtype), []).append(idx)
            dtypes_per_box.setdefault(write.src, set()).add(target_dtype)

        for box, target_dtype in sorted(by_box_dtype):
            suffix = target_dtype if len(dtypes_per_box[box]) > 1 else None
            spec = ShardSpec(
                name=name,
                box=box,
                dtype=target_dtype,
                shape=_box_shape(box),
                key=_shard_key(name, box, suffix),
            )
            groups.append((spec, by_box_dtype[(box, target_dtype)]))

    groups.sort(key=lambda item: item[0].key)
    return groups, unneeded, fallbacks


def _first_dest_tensor(plan: LoadPlan) -> torch.Tensor | None:
    for dests in plan.dests.values():
        if dests:
            return dests[0][1]
    return None


def _resolve_plan_tensors(
    plan: LoadPlan, tensor_locs: tuple[tuple[str, int], ...]
) -> list[torch.Tensor]:
    dests = plan.dests
    return [dests[name][wi][1] for name, wi in tensor_locs]


def _compile_load_plan(plan: LoadPlan) -> _CompiledLoadPlanFingerprint:
    anchor = _first_dest_tensor(plan)
    cache_key = (id(plan), id(plan.entries), id(plan.dests))
    if anchor is not None:
        hit = _LOAD_PLAN_CACHE.get(cache_key)
        if hit is not None and hit[0]() is anchor:
            return hit[1]

    groups, unneeded, fallbacks = _plan_shard_groups(plan)
    specs = tuple(spec for spec, _ in groups)
    sorted_keys = tuple(spec.key for spec in specs)
    metadata = {spec.key: (spec.dtype, spec.shape) for spec in specs}
    schema_digest = _compute_schema_digest(
        algorithm=FINGERPRINT_ALGORITHM,
        scope="checkpoint_shards",
        sorted_keys=sorted_keys,
        metadata=metadata,
    )

    tensor_locs: list[tuple[str, int]] = []
    tensors: list[torch.Tensor] = []
    spans_list: list[tuple[int, int]] = []
    has_replicas = False
    for spec, write_indices in groups:
        dests = plan.dests[spec.name]
        start = len(tensors)
        count = len(write_indices)
        if count != 1:
            has_replicas = True
        for wi in write_indices:
            tensor_locs.append((spec.name, wi))
            tensors.append(dests[wi][1])
        spans_list.append((start, count))

    compiled = _CompiledLoadPlanFingerprint(
        specs=specs,
        sorted_keys=sorted_keys,
        unneeded=tuple(unneeded),
        fallbacks=fallbacks,
        metadata=MappingProxyType(metadata),
        schema_digest=schema_digest,
        tensor_locs=tuple(tensor_locs),
        spans=tuple(spans_list) if has_replicas else None,
        gpu_batch=try_compile_gpu_blake3_batch(tensors),
    )
    if anchor is not None:
        if len(_LOAD_PLAN_CACHE) >= _MAX_LOAD_PLAN_CACHE:
            _LOAD_PLAN_CACHE.pop(next(iter(_LOAD_PLAN_CACHE)))
        _LOAD_PLAN_CACHE[cache_key] = (weakref.ref(anchor), compiled)
        weakref.finalize(anchor, _LOAD_PLAN_CACHE.pop, cache_key, None)
    return compiled


def export_shard_plan(plan: LoadPlan, *, rank_id: str = "") -> RankShardPlan:
    """Export the checkpoint-coordinate shards this rank owns from a `LoadPlan`.

    Send the returned `RankShardPlan` (via `to_dict()`) to the trainer once
    after `plan_loads()` so the trainer can hash the exact matching shards on
    every subsequent RL weight sync.
    """
    compiled = _compile_load_plan(plan)
    return RankShardPlan(
        rank_id=rank_id,
        shards=compiled.specs,
        unneeded=compiled.unneeded,
        fallbacks=dict(compiled.fallbacks),
    )


def fingerprint_planned_weights(
    plan: LoadPlan,
    *,
    model: nn.Module | None = None,
    rank_id: str = "",
) -> WeightFingerprint:
    """Hash every direct-planned destination shard on this engine rank.

    Call while the model is in checkpoint layout — after weight loading and
    before `finish_reload` runs post-load weight processing (PWAL). Pass
    `model` to fail closed if `direct_reload_active(model)` is false. All
    shards are hashed in one batched GPU BLAKE3-256 call with zero padding
    bytes read and one digest-only host sync.
    """
    if model is not None and not direct_reload_active(model):
        raise RuntimeError(
            "fingerprint_planned_weights must be called between start_reload "
            "and finish_reload while weights are in checkpoint layout"
        )
    compiled = _compile_load_plan(plan)
    tensors = _resolve_plan_tensors(plan, compiled.tensor_locs)

    gpu_batch = compiled.gpu_batch
    if gpu_batch is not None and gpu_batch.matches(tensors):
        digests_arr = gpu_batch.execute_array()
    else:
        rebuilt = try_compile_gpu_blake3_batch(tensors)
        if rebuilt is not None:
            compiled.gpu_batch = rebuilt
            digests_arr = rebuilt.execute_array()
        else:
            digests_arr = blake3_tensors_array(tensors)

    replica_mismatches: list[str] = []
    if compiled.spans is None:
        raw_bytes = digests_arr.tobytes()
    else:
        out_arr = np.empty((len(compiled.sorted_keys), 32), dtype=np.uint8)
        for i, (start, count) in enumerate(compiled.spans):
            first = digests_arr[start]
            if count == 1:
                out_arr[i] = first
            else:
                same = all(
                    np.array_equal(first, digests_arr[start + j])
                    for j in range(1, count)
                )
                if same:
                    out_arr[i] = first
                else:
                    replica_mismatches.append(compiled.sorted_keys[i])
                    out_arr[i] = 0
        raw_bytes = out_arr.tobytes()

    root = _compute_root_digest_from_raw(
        compiled.schema_digest, raw_bytes, replica_mismatches
    )
    return WeightFingerprint._from_packed(
        rank_id=rank_id,
        scope="checkpoint_shards",
        digest=root,
        sorted_keys=compiled.sorted_keys,
        raw_digests=raw_bytes,
        metadata=compiled.metadata,
        fallbacks=compiled.fallbacks,
        replica_mismatches=tuple(replica_mismatches),
    )


@dataclass(frozen=True, slots=True)
class _CompiledRankPlan:
    sorted_keys: tuple[str, ...]
    spec_by_key: dict[str, ShardSpec]
    metadata: Mapping[str, tuple[str, tuple[int, ...]]]
    schema_digest: bytes


_RANK_PLAN_CACHE: dict[int, tuple[weakref.ref[RankShardPlan], _CompiledRankPlan]] = {}


def _compile_rank_plan(plan: RankShardPlan) -> _CompiledRankPlan:
    pid = id(plan)
    hit = _RANK_PLAN_CACHE.get(pid)
    if hit is not None and hit[0]() is plan:
        return hit[1]
    spec_by_key = {spec.key: spec for spec in plan.shards}
    sorted_keys = tuple(sorted(spec_by_key))
    metadata = {k: (spec_by_key[k].dtype, spec_by_key[k].shape) for k in sorted_keys}
    schema_digest = _compute_schema_digest(
        algorithm=FINGERPRINT_ALGORITHM,
        scope="checkpoint_shards",
        sorted_keys=sorted_keys,
        metadata=metadata,
    )
    compiled = _CompiledRankPlan(
        sorted_keys=sorted_keys,
        spec_by_key=spec_by_key,
        metadata=MappingProxyType(metadata),
        schema_digest=schema_digest,
    )
    _RANK_PLAN_CACHE[pid] = (weakref.ref(plan), compiled)
    weakref.finalize(plan, _RANK_PLAN_CACHE.pop, pid, None)
    return compiled


def _slice_for_spec(
    tensor: torch.Tensor,
    spec: ShardSpec,
    target_dtype: torch.dtype,
    starts_at_zero: bool,
    local_box: Box | None,
) -> torch.Tensor | None:
    """Return `tensor` sliced to `spec.box` (cast to `target_dtype` if needed).

    When `local_box` is provided (sharded trainer rank), returns `None` if
    `spec.box` is disjoint from `local_box`, returns the relative slice if
    contained, and raises `ValueError` if it partially straddles `local_box`.
    """
    ndim = len(spec.box)
    if tensor.ndim != ndim:
        raise ValueError(
            f"Tensor {spec.name!r} has ndim={tensor.ndim}, "
            f"expected {ndim} for {spec.key}"
        )

    if local_box is None:
        if starts_at_zero and tuple(tensor.shape) == spec.shape:
            part = tensor
        else:
            for dim_idx, ((start, stop), size) in enumerate(
                zip(spec.box, tensor.shape)
            ):
                if start < 0 or stop > size or start > stop:
                    raise ValueError(
                        f"Shard {spec.key} dim {dim_idx} out of bounds "
                        f"for shape {tuple(tensor.shape)}"
                    )
            part = (
                tensor
                if ndim == 0
                else tensor[tuple(slice(start, stop) for start, stop in spec.box)]
            )
    else:
        if len(local_box) != ndim:
            raise ValueError(
                f"local_box for {spec.name!r} has ndim={len(local_box)}, "
                f"expected {ndim}"
            )
        expected_local_shape = _box_shape(local_box)
        if tuple(tensor.shape) != expected_local_shape:
            raise ValueError(
                f"Local tensor {spec.name!r} shape {tuple(tensor.shape)} "
                f"does not match local_box shape {expected_local_shape}"
            )
        contained = True
        disjoint = False
        for (ls, le), (s, e) in zip(local_box, spec.box):
            if e <= ls or le <= s:
                disjoint = True
                break
            if not (ls <= s and e <= le):
                contained = False
        if disjoint:
            return None
        if not contained:
            raise ValueError(
                f"Shard {spec.key} partially overlaps trainer local_box "
                f"{_format_box(local_box)}; gather {spec.name!r} before fingerprinting"
            )
        if local_box == spec.box:
            part = tensor
        else:
            rel_slices = tuple(
                slice(s - ls, e - ls) for (ls, _), (s, e) in zip(local_box, spec.box)
            )
            part = tensor if ndim == 0 else tensor[rel_slices]

    if part.dtype != target_dtype and not _same_bits(part.dtype, target_dtype):
        part = part.to(target_dtype)
    return part


@dataclass(frozen=True, slots=True)
class _CompiledConsumerGroup:
    spec: ShardSpec
    target_dtype: torch.dtype
    starts_at_zero: bool
    targets: tuple[tuple[int, str], ...]


class ShardFingerprintAccumulator:
    """Streaming trainer-side fingerprinter across one or more engine ranks.

    Feed `(name, tensor)` pairs as `send_weights()` streams them. Identical
    `(name, box, dtype)` slices shared across DP replicas are hashed once and
    reused across all matching ranks. Call `reset()` between RL steps to reuse
    the compiled shard lookup table.

    Contract: passed tensors must remain unmodified until `flush()`,
    `partial_digests()`, or `finalize()` returns (set `max_batch_bytes=0` to
    hash eagerly inside each `update()` when reusing a single staging buffer,
    or `max_batch_bytes=None` when the caller keeps all tensors alive until
    `finalize()`).
    """

    def __init__(
        self,
        plans: RankShardPlan | Sequence[RankShardPlan],
        *,
        max_batch_bytes: int | None = _DEFAULT_ACCUMULATOR_BATCH_BYTES,
    ) -> None:
        plan_list = [plans] if isinstance(plans, RankShardPlan) else list(plans)
        if not plan_list:
            raise ValueError("ShardFingerprintAccumulator requires at least one plan")
        rank_ids = [p.rank_id for p in plan_list]
        if len(set(rank_ids)) != len(rank_ids):
            raise ValueError(f"Duplicate rank_ids in shard plans: {rank_ids}")

        self._plans = plan_list
        self._compiled_plans = [_compile_rank_plan(p) for p in plan_list]
        self._max_batch_bytes = max_batch_bytes

        # Pre-deduplicate identical (box, dtype) slices across DP replicas once.
        raw_by_name: dict[
            str, dict[tuple[Box, str], tuple[list[tuple[int, str]], ShardSpec]]
        ] = {}
        for plan_idx, plan in enumerate(plan_list):
            for spec in plan.shards:
                by_bd = raw_by_name.setdefault(spec.name, {})
                bd_key = (spec.box, spec.dtype)
                if bd_key not in by_bd:
                    by_bd[bd_key] = ([(plan_idx, spec.key)], spec)
                else:
                    by_bd[bd_key][0].append((plan_idx, spec.key))

        self._by_name: dict[str, tuple[_CompiledConsumerGroup, ...]] = {}
        for name, by_bd in raw_by_name.items():
            groups: list[_CompiledConsumerGroup] = []
            for targets, spec in by_bd.values():
                groups.append(
                    _CompiledConsumerGroup(
                        spec=spec,
                        target_dtype=_name_to_dtype(spec.dtype),
                        starts_at_zero=all(s == 0 for s, _ in spec.box),
                        targets=tuple(targets),
                    )
                )
            self._by_name[name] = tuple(groups)

        self._pending_targets: list[tuple[tuple[int, str], ...]] = []
        self._pending_tensors: list[torch.Tensor] = []
        self._pending_storages: dict[int, int] = {}
        self._pending_bytes = 0
        self._digests: list[dict[str, bytes]] = [{} for _ in plan_list]

    def reset(self) -> None:
        """Clear accumulated digests for the next RL step, keeping compiled tables."""
        self._pending_targets.clear()
        self._pending_tensors.clear()
        self._pending_storages.clear()
        self._pending_bytes = 0
        for d in self._digests:
            d.clear()

    def flush(self) -> None:
        """Hash all queued tensors now and release tensor references."""
        if not self._pending_tensors:
            return
        targets_batch = self._pending_targets
        tensors_batch = self._pending_tensors
        self._pending_targets = []
        self._pending_tensors = []
        self._pending_storages.clear()
        self._pending_bytes = 0

        arr = blake3_tensors_array(tensors_batch)
        raw_all = arr.tobytes()
        # Validate the entire batch atomically before committing to self._digests.
        staged: dict[tuple[int, str], bytes] = {}
        for i, targets in enumerate(targets_batch):
            raw_digest = raw_all[i * 32 : (i + 1) * 32]
            for plan_idx, key in targets:
                prev = staged.get((plan_idx, key))
                if prev is None:
                    prev = self._digests[plan_idx].get(key)
                if prev is not None and prev != raw_digest:
                    rank_id = self._plans[plan_idx].rank_id
                    raise ValueError(
                        f"Conflicting trainer digests for rank={rank_id!r} "
                        f"shard={key!r}: {prev.hex()[:12]} vs {raw_digest.hex()[:12]}"
                    )
                staged[(plan_idx, key)] = raw_digest
        for (plan_idx, key), raw_digest in staged.items():
            self._digests[plan_idx][key] = raw_digest

    def update(
        self,
        name: str,
        tensor: torch.Tensor,
        *,
        local_box: Box | None = None,
    ) -> None:
        """Record one HF-coordinate tensor (full or sharded via `local_box`)."""
        groups = self._by_name.get(name)
        if not groups:
            return

        limit = self._max_batch_bytes
        for grp in groups:
            sliced = _slice_for_spec(
                tensor, grp.spec, grp.target_dtype, grp.starts_at_zero, local_box
            )
            if sliced is None:
                continue
            self._pending_targets.append(grp.targets)
            self._pending_tensors.append(sliced)
            if limit is not None:
                if limit <= 0:
                    self.flush()
                else:
                    storage = sliced.untyped_storage()
                    sid = storage._cdata
                    if sid not in self._pending_storages:
                        sbytes = storage.nbytes()
                        self._pending_storages[sid] = sbytes
                        self._pending_bytes += sbytes
                    if self._pending_bytes >= limit:
                        self.flush()

    def partial_digests(self) -> dict[str, dict[str, str]]:
        """Flush and return `{rank_id: {shard_key: hex}}` for distributed merge."""
        self.flush()
        return {
            plan.rank_id: {k: v.hex() for k, v in digests.items()}
            for plan, digests in zip(self._plans, self._digests)
        }

    def missing_shards(self) -> dict[str, list[str]]:
        """Return expected shard keys not yet supplied via `update()`, per rank."""
        self.flush()
        missing: dict[str, list[str]] = {}
        for plan, digests in zip(self._plans, self._digests):
            absent = [spec.key for spec in plan.shards if spec.key not in digests]
            if absent:
                missing[plan.rank_id] = absent
        return missing

    def finalize(self) -> dict[str, WeightFingerprint]:
        """Flush pending hashes and build one `WeightFingerprint` per rank."""
        self.flush()
        out: dict[str, WeightFingerprint] = {}
        for plan, compiled, digests in zip(
            self._plans, self._compiled_plans, self._digests
        ):
            if len(digests) == len(compiled.sorted_keys):
                sorted_keys = compiled.sorted_keys
                schema_digest = compiled.schema_digest
                metadata: Mapping[str, tuple[str, tuple[int, ...]]] = compiled.metadata
            else:
                sorted_keys = tuple(k for k in compiled.sorted_keys if k in digests)
                metadata = {k: compiled.metadata[k] for k in sorted_keys}
                schema_digest = _compute_schema_digest(
                    algorithm=FINGERPRINT_ALGORITHM,
                    scope="checkpoint_shards",
                    sorted_keys=sorted_keys,
                    metadata=metadata,
                )
            raw_bytes = b"".join(digests[k] for k in sorted_keys)
            root = _compute_root_digest_from_raw(schema_digest, raw_bytes, ())
            out[plan.rank_id] = WeightFingerprint._from_packed(
                rank_id=plan.rank_id,
                scope="checkpoint_shards",
                digest=root,
                sorted_keys=sorted_keys,
                raw_digests=raw_bytes,
                metadata=metadata,
                fallbacks=plan.fallbacks,
            )
        return out

    @staticmethod
    def merge_partials(
        partials: Sequence[Mapping[str, Mapping[str, str]]],
        plans: Sequence[RankShardPlan],
    ) -> dict[str, WeightFingerprint]:
        """Merge partial shard digest maps from distributed trainer ranks."""
        rank_ids = [p.rank_id for p in plans]
        if len(set(rank_ids)) != len(rank_ids):
            raise ValueError(f"Duplicate rank_ids in shard plans: {rank_ids}")
        out: dict[str, WeightFingerprint] = {}
        for plan in plans:
            compiled = _compile_rank_plan(plan)
            merged: dict[str, bytes] = {}
            for partial in partials:
                rank_partial = partial.get(plan.rank_id)
                if not rank_partial:
                    continue
                for key, hex_digest in rank_partial.items():
                    if key not in compiled.spec_by_key:
                        raise ValueError(
                            f"Unknown shard key {key!r} for rank={plan.rank_id!r}"
                        )
                    raw_dig = bytes.fromhex(hex_digest)
                    if len(raw_dig) != 32:
                        raise ValueError(
                            f"Invalid digest length for rank={plan.rank_id!r} "
                            f"shard={key!r}: expected 32 bytes (64 hex chars), "
                            f"got {len(raw_dig)} bytes"
                        )
                    prev = merged.get(key)
                    if prev is not None and prev != raw_dig:
                        raise ValueError(
                            f"Conflicting trainer digests for rank={plan.rank_id!r} "
                            f"shard={key!r}: {prev.hex()[:12]} vs {hex_digest[:12]}"
                        )
                    merged[key] = raw_dig

            if len(merged) == len(compiled.sorted_keys):
                sorted_keys = compiled.sorted_keys
                schema_digest = compiled.schema_digest
                metadata: Mapping[str, tuple[str, tuple[int, ...]]] = compiled.metadata
            else:
                sorted_keys = tuple(k for k in compiled.sorted_keys if k in merged)
                metadata = {k: compiled.metadata[k] for k in sorted_keys}
                schema_digest = _compute_schema_digest(
                    algorithm=FINGERPRINT_ALGORITHM,
                    scope="checkpoint_shards",
                    sorted_keys=sorted_keys,
                    metadata=metadata,
                )
            raw_bytes = b"".join(merged[k] for k in sorted_keys)
            root = _compute_root_digest_from_raw(schema_digest, raw_bytes, ())
            out[plan.rank_id] = WeightFingerprint._from_packed(
                rank_id=plan.rank_id,
                scope="checkpoint_shards",
                digest=root,
                sorted_keys=sorted_keys,
                raw_digests=raw_bytes,
                metadata=metadata,
                fallbacks=plan.fallbacks,
            )
        return out


def fingerprint_checkpoint_shards(
    weights: Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]],
    shard_plan: RankShardPlan,
    *,
    max_batch_bytes: int | None = None,
) -> WeightFingerprint:
    """Compute a trainer-side `WeightFingerprint` matching an engine `RankShardPlan`.

    When `weights` is a `Mapping`, `max_batch_bytes` defaults to `None` (one
    batched GPU hash pass over all shards, since the caller already holds the
    tensors); for streaming iterators, pass `max_batch_bytes` (defaults to
    1 GiB) to bound resident staging memory.
    """
    if isinstance(weights, Mapping):
        batch_limit = max_batch_bytes
        items: Iterable[tuple[str, torch.Tensor]] = cast(
            Mapping[str, torch.Tensor], weights
        ).items()
    else:
        batch_limit = (
            max_batch_bytes
            if max_batch_bytes is not None
            else _DEFAULT_ACCUMULATOR_BATCH_BYTES
        )
        items = weights
    acc = ShardFingerprintAccumulator(shard_plan, max_batch_bytes=batch_limit)
    for name, tensor in items:
        acc.update(name, tensor)
    return acc.finalize()[shard_plan.rank_id]


def compare_fingerprints(
    expected: WeightFingerprint, actual: WeightFingerprint
) -> FingerprintDiff:
    """Compare trainer expected and engine actual `WeightFingerprint`s.

    Fast path checks the single 256-bit root digest in O(1) without allocating
    per-shard hex dicts; on any difference, pinpoints every mismatched,
    missing, unexpected, or internally-diverged shard.
    """
    rank_id = actual.rank_id or expected.rank_id
    if (
        expected._verified_digest
        and actual._verified_digest
        and expected.algorithm == actual.algorithm
        and expected.scope == actual.scope
        and expected.digest == actual.digest
        and not expected.replica_mismatches
        and not actual.replica_mismatches
        and expected.num_shards == actual.num_shards
    ):
        return FingerprintDiff(match=True, rank_id=rank_id)

    mismatched: list[ShardMismatch] = []
    missing: list[str] = []
    unexpected: list[str] = []

    if expected.algorithm != actual.algorithm:
        mismatched.append(
            ShardMismatch(
                key="<algorithm>",
                expected_digest=expected.algorithm,
                actual_digest=actual.algorithm,
                reason="algorithm_mismatch",
            )
        )
    if expected.scope != actual.scope:
        mismatched.append(
            ShardMismatch(
                key="<scope>",
                expected_digest=expected.scope,
                actual_digest=actual.scope,
                reason="scope_mismatch",
            )
        )

    exp_shards = expected.shards
    act_shards = actual.shards
    for key in sorted(exp_shards.keys() | act_shards.keys()):
        in_exp = key in exp_shards
        in_act = key in act_shards
        if in_exp and not in_act:
            missing.append(key)
        elif in_act and not in_exp:
            unexpected.append(key)
        else:
            exp_dig = exp_shards[key]
            act_dig = act_shards[key]
            exp_meta = expected.metadata.get(key)
            act_meta = actual.metadata.get(key)
            if exp_meta != act_meta:
                mismatched.append(
                    ShardMismatch(
                        key=key,
                        expected_digest=exp_dig,
                        actual_digest=act_dig,
                        reason=f"metadata_mismatch({exp_meta} vs {act_meta})",
                    )
                )
            elif exp_dig != act_dig:
                reason = (
                    "replica_mismatch"
                    if act_dig == _REPLICA_MISMATCH_DIGEST
                    else "digest_mismatch"
                )
                mismatched.append(
                    ShardMismatch(
                        key=key,
                        expected_digest=exp_dig,
                        actual_digest=act_dig,
                        reason=reason,
                    )
                )

    replicas = tuple(
        sorted(set(expected.replica_mismatches) | set(actual.replica_mismatches))
    )
    if (
        not (mismatched or missing or unexpected or replicas)
        and expected.digest != actual.digest
    ):
        mismatched.append(
            ShardMismatch(
                key="<root_digest>",
                expected_digest=expected.digest,
                actual_digest=actual.digest,
                reason="root_digest_mismatch",
            )
        )
    return FingerprintDiff(
        match=not (mismatched or missing or unexpected or replicas),
        rank_id=rank_id,
        mismatched=tuple(mismatched),
        missing=tuple(missing),
        unexpected=tuple(unexpected),
        replica_mismatches=replicas,
    )


def _iter_runtime_tensors(
    name: str, tensor: torch.Tensor
) -> Iterator[tuple[str, torch.Tensor]]:
    if isinstance(tensor, SharedWeightParameter):
        for index, partition in sorted(tensor.partitions.items()):
            yield from _iter_runtime_tensors(f"{name}.{index}", partition)
    elif is_traceable_wrapper_subclass(tensor):
        for attr in tensor.__tensor_flatten__()[0]:
            yield from _iter_runtime_tensors(f"{name}.{attr}", getattr(tensor, attr))
    else:
        yield name, tensor


def fingerprint_runtime_weights(
    model: nn.Module,
    *,
    rank_id: str = "",
    include_persistent_buffers: bool = False,
) -> WeightFingerprint:
    """Fast GPU BLAKE3-256 fingerprint of a model's live runtime parameters."""
    names: list[str] = []
    tensors: list[torch.Tensor] = []
    fallbacks: dict[str, str] = {}

    raw_items: Iterable[tuple[str, torch.Tensor]] = (
        loadable_tensors(model)
        if include_persistent_buffers
        else model.named_parameters()
    )
    for name, param in sorted(raw_items, key=lambda kv: kv[0]):
        for leaf_name, leaf in _iter_runtime_tensors(name, param):
            if leaf.is_meta:
                fallbacks[leaf_name] = "meta_tensor"
                continue
            names.append(leaf_name)
            tensors.append(leaf)

    # Sort leaves by leaf_name so schema_digest matches sorted(shards) order.
    order = sorted(range(len(names)), key=names.__getitem__)
    sorted_keys = tuple(names[i] for i in order)
    sorted_tensors = [tensors[i] for i in order]

    digests_arr = blake3_tensors_array(sorted_tensors)
    metadata = {
        k: (_dtype_to_name(t.dtype), tuple(t.shape))
        for k, t in zip(sorted_keys, sorted_tensors)
    }
    schema_digest = _compute_schema_digest(
        algorithm=FINGERPRINT_ALGORITHM,
        scope="runtime_params",
        sorted_keys=sorted_keys,
        metadata=metadata,
    )
    raw_bytes = digests_arr.tobytes()
    root = _compute_root_digest_from_raw(schema_digest, raw_bytes, ())
    return WeightFingerprint._from_packed(
        rank_id=rank_id,
        scope="runtime_params",
        digest=root,
        sorted_keys=sorted_keys,
        raw_digests=raw_bytes,
        metadata=metadata,
        fallbacks=fallbacks,
    )


def storage_identity_fingerprint(
    model: nn.Module,
) -> dict[str, tuple[int, int, tuple[int, ...], tuple[int, ...], str]]:
    """Record `(data_ptr, nbytes, shape, stride, dtype)` for loadable tensors.

    Catches CUDA-graph-breaking storage reallocations across weight reloads in <1 ms.
    """
    out: dict[str, tuple[int, int, tuple[int, ...], tuple[int, ...], str]] = {}
    for name, tensor in loadable_tensors(model):
        for leaf_name, leaf in _iter_runtime_tensors(name, tensor):
            if leaf.is_meta:
                continue
            out[leaf_name] = (
                leaf.data_ptr(),
                leaf.untyped_storage().nbytes(),
                tuple(leaf.shape),
                tuple(leaf.stride()),
                _dtype_to_name(leaf.dtype),
            )
    return out
