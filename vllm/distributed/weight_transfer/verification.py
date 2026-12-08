# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end RL weight-sync verification helpers (trainer + worker).

Wires layout-aware GPU BLAKE3-256 weight fingerprinting into vLLM's RL
weight-update lifecycle (`start_weight_update` -> `update_weights` ->
`finish_weight_update`) without touching core engine loops:

- Workers export their owned `(name, box, dtype)` shards via `LoadPlan` and
  verify incoming checkpoint-layout weights right before post-load processing
  (PWAL) inside `finish_weight_update` (or standalone `verify_weight_update`).
- Trainers compute matching per-rank fingerprints with `WeightSyncVerifier`,
  supporting both full-tensor streams (`iter_full`) and sharded trainer streams
  (`iter_local` via `ParamMeta.placements` with zero trainer all-gather).
"""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, Literal, cast

import torch

from vllm.distributed.weight_transfer.base import (
    ParamMeta,
    Replicate,
    Shard,
    WeightSource,
)
from vllm.logger import init_logger
from vllm.model_executor.model_loader.reload.geometry import Box
from vllm.model_executor.model_loader.reload.plan import LoadPlan
from vllm.model_executor.model_loader.weight_fingerprint import (
    FingerprintDiff,
    RankShardPlan,
    ShardFingerprintAccumulator,
    ShardMismatch,
    WeightFingerprint,
    compare_fingerprints,
)

logger = init_logger(__name__)

__all__ = [
    "WeightFingerprintMismatchError",
    "WeightSyncVerifier",
    "WeightSyncVerifySession",
    "compact_fingerprint_dict",
    "deserialize_param_metadata",
    "local_box_for_param_meta",
    "param_metadata_manifest",
    "plan_matches_manifest",
    "serialize_param_metadata",
    "verify_worker_fingerprint",
]

MismatchPolicy = Literal["raise", "log", "return"]
_DEFAULT_VERIFIER_BATCH_BYTES = 1 << 30  # 1 GiB unique parent storages


class WeightFingerprintMismatchError(RuntimeError):
    """Raised when an engine rank's weights diverge from the trainer fingerprint."""

    def __init__(
        self,
        message: str,
        *,
        diff: FingerprintDiff | None = None,
        report: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.diff = diff
        self.report = report


def _dtype_to_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _name_to_dtype(name: str) -> torch.dtype:
    clean = name.removeprefix("torch.")
    dtype = getattr(torch, clean, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unknown torch dtype name: {name!r}")
    return dtype


def serialize_param_metadata(metadata: Iterable[ParamMeta]) -> list[dict[str, Any]]:
    """Serialize `ParamMeta` objects into plain JSON/RPC dicts for `plan_loads`."""
    return [
        {
            "name": m.name,
            "dtype": _dtype_to_name(m.dtype),
            "shape": list(m.shape),
        }
        for m in metadata
    ]


def deserialize_param_metadata(
    raw: Sequence[Mapping[str, Any]],
) -> list[ParamMeta]:
    """Reconstruct `ParamMeta` objects from serialized RPC metadata dicts."""
    return [
        ParamMeta(
            name=str(entry["name"]),
            dtype=_name_to_dtype(str(entry["dtype"])),
            shape=tuple(int(d) for d in entry["shape"]),
        )
        for entry in raw
    ]


def param_metadata_manifest(
    metadata: Sequence[ParamMeta],
) -> tuple[tuple[str, str, tuple[int, ...]], ...]:
    """Canonical hashable key identifying a checkpoint metadata set."""
    return tuple((m.name, _dtype_to_name(m.dtype), m.shape) for m in metadata)


def plan_matches_manifest(
    plan: LoadPlan,
    manifest: tuple[tuple[str, str, tuple[int, ...]], ...],
) -> bool:
    """Return True iff `plan.entries` matches `manifest` in names, dtypes, shapes."""
    if len(plan.entries) != len(manifest):
        return False
    seen: set[str] = set()
    for name, dtype_name, shape in manifest:
        if name in seen:
            return False
        seen.add(name)
        entry = plan.entries.get(name)
        if (
            entry is None
            or _dtype_to_name(entry.dtype) != dtype_name
            or entry.shape != shape
        ):
            return False
    return True


def local_box_for_param_meta(meta: ParamMeta, rank: int) -> Box | None:
    """Compute the HF-coordinate slice `WeightSource.iter_local()` yields on `rank`.

    Matches `ParamMeta.placements` (`torch.chunk` semantics, outer mesh axis
    first when multiple axes shard the same dim). Returns `None` if `rank` does
    not own `meta`.
    """
    if meta.owners is not None:
        if rank not in meta.owners:
            return None
        if meta.placements is None or meta.mesh_shape is None:
            return tuple((0, d) for d in meta.shape)
        pos = meta.owners.index(rank)
        coords: list[int] = [0] * len(meta.mesh_shape)
        rem = pos
        for axis in range(len(meta.mesh_shape) - 1, -1, -1):
            dim_size = meta.mesh_shape[axis]
            coords[axis] = rem % dim_size
            rem //= dim_size
        bounds = [[0, d] for d in meta.shape]
        for placement, coord, axis_size in zip(
            meta.placements, coords, meta.mesh_shape
        ):
            if isinstance(placement, Replicate):
                continue
            if isinstance(placement, Shard):
                start, stop = bounds[placement.dim]
                length = stop - start
                step = (length + axis_size - 1) // axis_size if length > 0 else 0
                bounds[placement.dim] = [
                    min(start + coord * step, stop),
                    min(start + (coord + 1) * step, stop),
                ]
        return tuple((s, e) for s, e in bounds)
    return tuple((0, d) for d in meta.shape)


def compact_fingerprint_dict(fp: WeightFingerprint) -> dict[str, Any]:
    """Serialize a ~150-byte wire summary of `fp` (omitting per-shard hex map)."""
    return {
        "algorithm": fp.algorithm,
        "rank_id": fp.rank_id,
        "scope": fp.scope,
        "digest": fp.digest,
        "num_shards": fp.num_shards,
        "fallbacks": dict(fp.fallbacks),
        "replica_mismatches": list(fp.replica_mismatches),
    }


def _compare_compact(
    expected_entry: Mapping[str, Any], actual_fp: WeightFingerprint
) -> FingerprintDiff:
    required = ("digest", "num_shards", "algorithm", "scope")
    missing_fields = [k for k in required if k not in expected_entry]
    if missing_fields:
        raise ValueError(
            f"Compact expected fingerprint missing required fields: {missing_fields}"
        )
    exp_alg = str(expected_entry["algorithm"])
    exp_scope = str(expected_entry["scope"])
    exp_digest = str(expected_entry["digest"])
    exp_num_raw = expected_entry["num_shards"]
    if not isinstance(exp_num_raw, int) or isinstance(exp_num_raw, bool):
        raise ValueError(f"Expected int num_shards, got {exp_num_raw!r}")
    raw_replicas = expected_entry.get("replica_mismatches", ())
    if (
        raw_replicas is None
        or isinstance(raw_replicas, str | bytes)
        or not isinstance(raw_replicas, Sequence)
    ):
        raise ValueError(
            f"Expected sequence of strings for replica_mismatches, got {raw_replicas!r}"
        )
    exp_replicas = tuple(str(k) for k in raw_replicas)

    raw_fallbacks = expected_entry.get("fallbacks")
    exp_fallbacks: dict[str, str] | None = None
    if raw_fallbacks is not None:
        if not isinstance(raw_fallbacks, Mapping):
            raise ValueError(
                f"Expected mapping for fallbacks, got {type(raw_fallbacks)}"
            )
        exp_fallbacks = {str(k): str(v) for k, v in raw_fallbacks.items()}

    mismatched: list[ShardMismatch] = []
    if exp_alg != actual_fp.algorithm:
        mismatched.append(
            ShardMismatch(
                key="<algorithm>",
                expected_digest=exp_alg,
                actual_digest=actual_fp.algorithm,
                reason="algorithm_mismatch",
            )
        )
    if exp_scope != actual_fp.scope:
        mismatched.append(
            ShardMismatch(
                key="<scope>",
                expected_digest=exp_scope,
                actual_digest=actual_fp.scope,
                reason="scope_mismatch",
            )
        )
    if exp_num_raw != actual_fp.num_shards:
        mismatched.append(
            ShardMismatch(
                key="<num_shards>",
                expected_digest=str(exp_num_raw),
                actual_digest=str(actual_fp.num_shards),
                reason="num_shards_mismatch",
            )
        )
    if exp_digest != actual_fp.digest:
        mismatched.append(
            ShardMismatch(
                key="<root_digest>",
                expected_digest=exp_digest,
                actual_digest=actual_fp.digest,
                reason="root_digest_mismatch",
            )
        )
    if exp_fallbacks is not None and exp_fallbacks != dict(actual_fp.fallbacks):
        mismatched.append(
            ShardMismatch(
                key="<fallbacks>",
                expected_digest=str(sorted(exp_fallbacks)),
                actual_digest=str(sorted(actual_fp.fallbacks)),
                reason="fallbacks_mismatch",
            )
        )
    replicas = tuple(sorted(set(exp_replicas) | set(actual_fp.replica_mismatches)))
    return FingerprintDiff(
        match=not (mismatched or replicas),
        rank_id=actual_fp.rank_id,
        mismatched=tuple(mismatched),
        replica_mismatches=replicas,
    )


def verify_worker_fingerprint(
    expected_fingerprints: Mapping[str, Mapping[str, Any]],
    actual_fp: WeightFingerprint,
    *,
    on_mismatch: MismatchPolicy = "raise",
) -> dict[str, Any]:
    """Compare one worker's `actual_fp` against the trainer's expected map.

    Accepts either a full `WeightFingerprint.to_dict()` (exact per-shard diff)
    or a compact summary from `compact_fingerprint_dict()` (O(1) root check).
    """
    if on_mismatch not in ("raise", "log", "return"):
        raise ValueError(
            f"on_mismatch must be 'raise', 'log', or 'return', got {on_mismatch!r}"
        )
    rank_id = actual_fp.rank_id
    expected_entry = expected_fingerprints.get(rank_id)
    if expected_entry is None:
        diff = FingerprintDiff(
            match=False,
            rank_id=rank_id,
            mismatched=(
                ShardMismatch(
                    key="<rank_id>",
                    expected_digest=None,
                    actual_digest=actual_fp.digest,
                    reason=f"missing_expected_rank({rank_id!r})",
                ),
            ),
        )
        exp_digest: str | None = None
    elif not isinstance(expected_entry, Mapping):
        raise ValueError(
            f"Expected mapping for rank {rank_id!r}, got {type(expected_entry)}"
        )
    elif (shards_val := expected_entry.get("shards")) is not None:
        if not isinstance(shards_val, Mapping):
            raise ValueError(
                f"Expected mapping for 'shards' on rank {rank_id!r}, "
                f"got {type(shards_val)}"
            )
        expected_fp = WeightFingerprint.from_dict(expected_entry)
        diff = compare_fingerprints(expected_fp, actual_fp)
        exp_digest = expected_fp.digest
    else:
        diff = _compare_compact(expected_entry, actual_fp)
        exp_digest = str(expected_entry["digest"])

    report: dict[str, Any] = {
        "match": diff.match,
        "rank_id": rank_id,
        "algorithm": actual_fp.algorithm,
        "scope": actual_fp.scope,
        "expected_digest": exp_digest,
        "actual_digest": actual_fp.digest,
        "num_shards": actual_fp.num_shards,
        "mismatched": [m.key for m in diff.mismatched],
        "missing": list(diff.missing),
        "unexpected": list(diff.unexpected),
        "replica_mismatches": list(diff.replica_mismatches),
        "fallbacks": dict(actual_fp.fallbacks),
        "summary": diff.summary(),
    }
    if not diff.match:
        msg = (
            f"Weight sync verification failed on {rank_id}: {diff.summary()} "
            f"(expected={str(exp_digest)[:16]}, actual={actual_fp.digest[:16]})"
        )
        if on_mismatch == "raise":
            raise WeightFingerprintMismatchError(msg, diff=diff, report=report)
        if on_mismatch == "log":
            logger.error("%s", msg)
    return report


def _format_expected_map(
    fps: Mapping[str, WeightFingerprint], *, compact: bool
) -> dict[str, dict[str, Any]]:
    if compact:
        return {rid: compact_fingerprint_dict(fp) for rid, fp in fps.items()}
    return {rid: fp.to_dict() for rid, fp in fps.items()}


class WeightSyncVerifySession:
    """Single-step streaming verification session from `WeightSyncVerifier.step()`."""

    def __init__(
        self,
        acc: ShardFingerprintAccumulator,
        plans: Sequence[RankShardPlan],
    ) -> None:
        self._acc = acc
        self._plans = plans
        self._finalized: dict[str, WeightFingerprint] | None = None
        self._finalized_missing: dict[str, list[str]] = {}

    def __enter__(self) -> "WeightSyncVerifySession":
        self._acc.reset()
        self._finalized = None
        self._finalized_missing = {}
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        # Always release queued tensor references (even on early break from
        # wrap_weights()); finalized WeightFingerprints remain on self._finalized.
        self._acc.reset()

    def update(
        self,
        name: str,
        tensor: torch.Tensor,
        *,
        local_box: Box | None = None,
    ) -> None:
        if self._finalized is not None:
            raise RuntimeError("Cannot call update() after finalize()/fingerprints()")
        self._acc.update(name, tensor, local_box=local_box)

    def wrap_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
        *,
        local_boxes: Mapping[str, Box] | None = None,
        eager_flush: bool = False,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Pass-through iterator that hashes each `(name, tensor)` as it streams.

        Set `eager_flush=True` (or configure `max_batch_bytes=0` on the
        verifier) if the upstream iterator reuses a staging buffer across items.
        """
        for name, tensor in weights:
            box = local_boxes.get(name) if local_boxes is not None else None
            self.update(name, tensor, local_box=box)
            if eager_flush:
                self._acc.flush()
            yield name, tensor

    def partial_digests(self) -> dict[str, dict[str, str]]:
        """Flush and return per-rank partial hex digests for distributed merge."""
        return self._acc.partial_digests()

    def missing_shards(self) -> dict[str, list[str]]:
        return self._acc.missing_shards()

    def fingerprints(
        self, *, allow_partial: bool = False
    ) -> dict[str, WeightFingerprint]:
        """Finalize and return `{rank_id: WeightFingerprint}` for this step."""
        if self._finalized is None:
            missing = self._acc.missing_shards()
            if not allow_partial and missing:
                sample = {k: v[:4] for k, v in list(missing.items())[:4]}
                raise ValueError(
                    f"Incomplete trainer fingerprint before finalize: "
                    f"missing shards on {len(missing)} rank(s): {sample}"
                )
            self._finalized_missing = missing
            self._finalized = self._acc.finalize()
        elif not allow_partial and self._finalized_missing:
            sample = {k: v[:4] for k, v in list(self._finalized_missing.items())[:4]}
            raise ValueError(
                f"Incomplete trainer fingerprint: "
                f"missing shards on {len(self._finalized_missing)} rank(s): {sample}"
            )
        return self._finalized

    def expected_fingerprints(
        self, *, compact: bool = True, allow_partial: bool = False
    ) -> dict[str, dict[str, Any]]:
        """Build wire payload for `finish_weight_update(expected_fingerprints=...)`."""
        return _format_expected_map(
            self.fingerprints(allow_partial=allow_partial), compact=compact
        )


class WeightSyncVerifier:
    """Trainer-side layout-aware verifier paired with engine `RankShardPlan`s.

    Construct once from `get_weight_shard_plans()` and reuse across all RL steps
    (reuses compiled shard tables via `ShardFingerprintAccumulator.reset()`).
    """

    def __init__(
        self,
        plans: Sequence[RankShardPlan],
        *,
        max_batch_bytes: int | None = _DEFAULT_VERIFIER_BATCH_BYTES,
    ) -> None:
        if not plans:
            raise ValueError("WeightSyncVerifier requires at least one RankShardPlan")
        self._plans = tuple(plans)
        self._acc = ShardFingerprintAccumulator(
            self._plans, max_batch_bytes=max_batch_bytes
        )

    @classmethod
    def from_plan_dicts(
        cls,
        plan_dicts: Sequence[Mapping[str, Any]],
        *,
        max_batch_bytes: int | None = _DEFAULT_VERIFIER_BATCH_BYTES,
    ) -> "WeightSyncVerifier":
        """Build a verifier from JSON dicts returned by `get_weight_shard_plans()`."""
        return cls(
            [RankShardPlan.from_dict(d) for d in plan_dicts],
            max_batch_bytes=max_batch_bytes,
        )

    @property
    def plans(self) -> tuple[RankShardPlan, ...]:
        return self._plans

    @property
    def rank_ids(self) -> tuple[str, ...]:
        return tuple(p.rank_id for p in self._plans)

    def step(self) -> WeightSyncVerifySession:
        """Start a streaming verification step (resets per-step state on entry)."""
        return WeightSyncVerifySession(self._acc, self._plans)

    def fingerprint_weights(
        self,
        weights: Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]],
        *,
        compact: bool = True,
        allow_partial: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Compute expected per-rank fingerprint payloads from full HF tensors."""
        items: Iterable[tuple[str, torch.Tensor]] = (
            cast(Mapping[str, torch.Tensor], weights).items()
            if isinstance(weights, Mapping)
            else weights
        )
        with self.step() as session:
            for name, tensor in items:
                session.update(name, tensor)
            return session.expected_fingerprints(
                compact=compact, allow_partial=allow_partial
            )

    def fingerprint_source_full(
        self,
        source: WeightSource,
        *,
        compact: bool = True,
        allow_partial: bool = False,
        eager_flush: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Compute expected fingerprints from `WeightSource.iter_full()`."""
        with self.step() as session:
            for name, tensor in source.iter_full():
                session.update(name, tensor)
                if eager_flush:
                    self._acc.flush()
            return session.expected_fingerprints(
                compact=compact, allow_partial=allow_partial
            )

    def fingerprint_source_local_partials(
        self,
        source: WeightSource,
        *,
        trainer_rank: int,
        eager_flush: bool = False,
    ) -> dict[str, dict[str, str]]:
        """Hash only `trainer_rank`'s local shards via `WeightSource.iter_local()`.

        Derives each parameter's exact HF `local_box` from `ParamMeta.placements`
        with zero trainer-side all-gather. Gather the returned dicts across
        trainer ranks and pass them to `merge_partials()`.
        """
        meta_by_name = {m.name: m for m in source.metadata}
        with self.step() as session:
            for name, local_tensor in source.iter_local():
                meta = meta_by_name.get(name)
                if meta is None:
                    raise ValueError(
                        f"WeightSource.iter_local() yielded undeclared param {name!r}"
                    )
                local_box = local_box_for_param_meta(meta, trainer_rank)
                if local_box is None:
                    continue
                session.update(name, local_tensor, local_box=local_box)
                if eager_flush:
                    self._acc.flush()
            return session.partial_digests()

    def merge_partials(
        self,
        partials: Sequence[Mapping[str, Mapping[str, str]]],
        *,
        compact: bool = True,
        allow_partial: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Merge distributed trainer partials into per-rank expected payloads."""
        fps = ShardFingerprintAccumulator.merge_partials(partials, self._plans)
        if not allow_partial:
            for plan in self._plans:
                fp = fps[plan.rank_id]
                if fp.num_shards != len(plan.shards):
                    present = set(fp.shards)
                    missing = [s.key for s in plan.shards if s.key not in present]
                    raise ValueError(
                        f"Incomplete merged fingerprint for rank {plan.rank_id!r}: "
                        f"missing {len(missing)} shard(s) (e.g. {missing[:4]})"
                    )
        return _format_expected_map(fps, compact=compact)

    @staticmethod
    def diagnose_mismatch(
        expected_fingerprints: Mapping[str, WeightFingerprint],
        actual_fingerprint_dicts: Sequence[Mapping[str, Any] | None],
    ) -> dict[str, FingerprintDiff]:
        """Diff trainer `WeightFingerprint`s vs `get_last_weight_fingerprint()`."""
        diffs: dict[str, FingerprintDiff] = {}
        for raw in actual_fingerprint_dicts:
            if raw is None:
                continue
            if not isinstance(raw.get("shards"), Mapping) or not isinstance(
                raw.get("metadata"), Mapping
            ):
                raise ValueError(
                    "diagnose_mismatch requires full worker fingerprints with "
                    "'shards' and 'metadata' (call get_last_weight_fingerprint("
                    "include_shards=True))"
                )
            actual_fp = WeightFingerprint.from_dict(raw)
            expected_fp = expected_fingerprints.get(actual_fp.rank_id)
            if expected_fp is None:
                diffs[actual_fp.rank_id] = FingerprintDiff(
                    match=False,
                    rank_id=actual_fp.rank_id,
                    mismatched=(
                        ShardMismatch(
                            key="<rank_id>",
                            expected_digest=None,
                            actual_digest=actual_fp.digest,
                            reason=f"missing_expected_rank({actual_fp.rank_id!r})",
                        ),
                    ),
                )
            else:
                diffs[actual_fp.rank_id] = compare_fingerprints(expected_fp, actual_fp)
        return diffs
