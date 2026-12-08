# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for RL weight-sync verification wiring (worker, clients, trainer).

Covers:
1. ParamMeta JSON serialization & `local_box_for_param_meta` placement math
   against `torch.chunk` (divisible, non-divisible, 2D multi-axis meshes).
2. End-to-end `GPUWorker` + `InprocWeightTransferEngine` + `WeightSyncVerifier`
   multi-step direct reload (`theta_0 -> theta_1 -> theta_2`), compact O(1) vs
   full payloads, 1-bit mismatch aborting before PWAL (`on_mismatch="raise"`),
   logging mode (`on_mismatch="log"`), mismatch triage via
   `get_last_weight_fingerprint` + `diagnose_mismatch`, and recovery reload.
3. Engine `_plan` reuse, draft-model plan isolation, missing expected rank,
   non-direct-reload refusal, and post-PWAL runtime fingerprinting.
4. Sharded `WeightSource.iter_local()` verification across 2 trainer ranks
   with zero trainer all-gather (`fingerprint_source_local_partials` +
   `merge_partials`).
5. `RLOfflineMixin` + `LLMWeightSyncClient` delegation (preserving zero extra
   RPC kwargs when `expected_fingerprints` is omitted).
6. GPU end-to-end test: real tiny `Qwen3MoeForCausalLM` through `GPUWorker` +
   `InprocWeightTransferEngine` + `WeightSyncVerifier` (multi-step + 1-bit
   expert negative control).
"""

import json
import logging
import os
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from functools import cached_property
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from vllm.config import ModelConfig, ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed.weight_transfer import (
    VerifiedWeightSyncCoordinator,
    WeightFingerprintMismatchError,
    WeightSyncVerifier,
    WeightTransferTrainerFactory,
    broadcast_shard_plans,
    gather_and_merge_partials,
    serialize_param_metadata,
)
from vllm.distributed.weight_transfer.base import (
    ParamMeta,
    Replicate,
    Shard,
    VLLMWeightSyncClient,
    WeightSource,
)
from vllm.distributed.weight_transfer.clients import LLMWeightSyncClient
from vllm.distributed.weight_transfer.inproc_engine import (
    InprocTrainerInitInfo,
    InprocWeightTransferEngine,
)
from vllm.distributed.weight_transfer.ipc_engine import IPCWeightTransferEngine
from vllm.distributed.weight_transfer.m2n_engine import M2NWeightTransferEngine
from vllm.distributed.weight_transfer.packed_tensor import PackedIpcConsumer
from vllm.distributed.weight_transfer.verification import (
    compact_fingerprint_dict,
    deserialize_param_metadata,
    local_box_for_param_meta,
    param_metadata_manifest,
    plan_matches_manifest,
    verify_worker_fingerprint,
)
from vllm.entrypoints.rl.offline import RLOfflineMixin
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.model_loader.reload import plan_loads
from vllm.model_executor.model_loader.reload.direct import (
    direct_reload_active,
    record_checkpoint_layout,
    track_loaded_params,
)
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.v1.worker.gpu_worker import Worker

BF16 = torch.bfloat16
FP8 = torch.float8_e4m3fn
FP32 = torch.float32
_CPU = torch.device("cpu")


class _RepackQuantMethod(QuantizeMethodBase):
    """Minimal PWAL hook that transposes a weight in-place to prove PWAL timing."""

    def __init__(self) -> None:
        self.pwal_calls = 0

    def create_weights(self, *args: Any, **kwargs: Any) -> None:
        pass

    def apply(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise NotImplementedError

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        self.pwal_calls += 1
        w = layer.weight
        assert isinstance(w, torch.Tensor)
        # In-place repack preserves storage address (direct-reload contract).
        w.data.copy_(w.data.t().clone())


class _ToyDirectMoEModel(nn.Module):
    """Direct-reloadable fused QKV + padded MoE + PWAL-repacked model."""

    def __init__(
        self,
        *,
        ep_rank: int = 0,
        ep_size: int = 1,
        num_experts: int = 4,
        hidden: int = 8,
        inter: int = 4,
        device: torch.device = _CPU,
    ) -> None:
        super().__init__()
        self.ep_rank = ep_rank
        self.ep_size = ep_size
        self.num_experts = num_experts
        self.local_experts = num_experts // ep_size

        self.qkv = nn.Module()
        self.qkv.weight = nn.Parameter(
            torch.empty(3 * hidden, hidden, dtype=BF16, device=device),
            requires_grad=False,
        )
        self.o_proj = nn.Module()
        self.o_proj.weight = nn.Parameter(
            torch.empty(hidden, hidden, dtype=BF16, device=device),
            requires_grad=False,
        )
        self.o_proj.quant_method = _RepackQuantMethod()

        # Padded stacked MoE parameter (extra padded rows past `inter`)
        self.experts = nn.Module()
        self.experts.w13 = nn.Parameter(
            torch.empty(
                self.local_experts, 2 * inter + 4, hidden, dtype=FP8, device=device
            ),
            requires_grad=False,
        )
        self.experts.w13.fill_on_reload = True  # type: ignore[attr-defined]
        self.experts.scale = nn.Parameter(
            torch.empty(self.local_experts, 2, dtype=FP32, device=device),
            requires_grad=False,
        )
        self.router = nn.Module()
        self.router.weight = nn.Parameter(
            torch.empty(num_experts, hidden, dtype=FP32, device=device),
            requires_grad=False,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        h = self.qkv.weight.shape[1]
        inter = (self.experts.w13.shape[1] - 4) // 2
        e0 = self.ep_rank * self.local_experts
        e1 = e0 + self.local_experts
        for name, w in weights:
            if name == "q.weight":
                self.qkv.weight[:h].copy_(w)
                loaded.add("qkv.weight")
            elif name == "k.weight":
                self.qkv.weight[h : 2 * h].copy_(w)
                loaded.add("qkv.weight")
            elif name == "v.weight":
                self.qkv.weight[2 * h :].copy_(w)
                loaded.add("qkv.weight")
            elif name == "o.weight":
                self.o_proj.weight.copy_(w)
                loaded.add("o_proj.weight")
            elif name == "router.weight":
                # BF16 -> FP32 load-time cast
                self.router.weight.copy_(w)
                loaded.add("router.weight")
            elif name.startswith("experts."):
                parts = name.split(".")
                e_idx = int(parts[1])
                if not (e0 <= e_idx < e1):
                    continue
                le = e_idx - e0
                kind = parts[2]
                if kind == "gate":
                    self.experts.w13[le, :inter].copy_(w)
                    loaded.add("experts.w13")
                elif kind == "up":
                    self.experts.w13[le, inter : 2 * inter].copy_(w)
                    loaded.add("experts.w13")
                elif kind == "scale":
                    self.experts.scale[le].copy_(w)
                    loaded.add("experts.scale")
        return loaded


def _toy_shapes(
    num_experts: int = 4, hidden: int = 8, inter: int = 4
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    shapes: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
        "q.weight": ((hidden, hidden), BF16),
        "k.weight": ((hidden, hidden), BF16),
        "v.weight": ((hidden, hidden), BF16),
        "o.weight": ((hidden, hidden), BF16),
        "router.weight": ((num_experts, hidden), BF16),
    }
    for e in range(num_experts):
        shapes[f"experts.{e}.gate"] = ((inter, hidden), FP8)
        shapes[f"experts.{e}.up"] = ((inter, hidden), FP8)
        shapes[f"experts.{e}.scale"] = ((2,), FP32)
    return shapes


def _toy_checkpoint(
    shapes: dict[str, tuple[tuple[int, ...], torch.dtype]],
    seed: int,
    device: torch.device = _CPU,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    out: dict[str, torch.Tensor] = {}
    for name, (shape, dt) in shapes.items():
        if dt == FP8:
            raw = torch.randint(1, 120, shape, generator=g, dtype=torch.uint8)
            out[name] = raw.view(FP8).to(device)
        else:
            out[name] = torch.randn(shape, generator=g, dtype=dt).to(device)
    return out


class _StubModelRunner:
    def __init__(self, model: nn.Module) -> None:
        self._model = model
        self.replaced_calls = 0

    def get_model(self) -> nn.Module:
        return self._model

    def get_draft_model(self) -> nn.Module | None:
        return None

    def on_target_weights_replaced(self) -> None:
        self.replaced_calls += 1


def _make_stub_model_config(
    *,
    hf_config: Any = None,
    dtype: torch.dtype = BF16,
) -> ModelConfig:
    cfg = object.__new__(ModelConfig)
    cfg.hf_config = hf_config
    cfg.hf_text_config = hf_config
    cfg.dtype = dtype
    cfg.quantization = None
    cfg.sleep_preserve_parameter_names = ()
    return cfg


def _make_direct_worker(
    model: nn.Module,
    init_weights: dict[str, torch.Tensor],
    *,
    rank_id: str = "dp0:pp0:pcp0:tp0",
    device: torch.device = _CPU,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Worker, _StubModelRunner]:
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    vllm_config = VllmConfig(
        parallel_config=ParallelConfig(distributed_executor_backend="uni")
    )
    model_cfg = _make_stub_model_config()
    vllm_config.model_config = model_cfg

    track_loaded_params(model)
    model.load_weights(init_weights.items())
    record_checkpoint_layout(model)
    process_weights_after_loading(model, model_cfg, device)

    engine = InprocWeightTransferEngine(
        WeightTransferConfig(backend="inproc"), vllm_config, device, model
    )
    worker = object.__new__(Worker)
    worker.vllm_config = vllm_config
    worker.device = device
    worker.rank = 0
    worker.weight_transfer_engine = engine
    worker._weight_update_active = False
    worker._incomplete_weight_updates = set()
    worker._weight_update_is_draft = False
    worker._kv_cache_reclaimable = False
    worker._weight_update_kv_cache_loan = ExitStack()
    worker._weight_fingerprint_plans = {}
    worker._last_weight_fingerprint = None
    runner = _StubModelRunner(model)
    worker.model_runner = runner
    monkeypatch.setattr(worker, "_weight_checksum_prefix", lambda: f"{rank_id}:")
    return worker, runner


@pytest.mark.cpu_test
def test_param_metadata_roundtrip_and_local_box_matches_torch_chunk():
    """ParamMeta JSON round-trip and `local_box_for_param_meta` `torch.chunk` parity."""
    metas = [
        ParamMeta("w_bf16", BF16, (16, 8)),
        ParamMeta("w_fp8", FP8, (4, 12, 8)),
        ParamMeta("scalar", FP32, ()),
    ]
    wire = json.loads(json.dumps(serialize_param_metadata(metas)))
    rt = deserialize_param_metadata(wire)
    assert [(m.name, m.dtype, m.shape) for m in rt] == [
        (m.name, m.dtype, m.shape) for m in metas
    ]

    # 1D non-divisible sharding: L=10, C=3 -> chunks [0:4], [4:8], [8:10]
    t10 = torch.arange(10 * 6).reshape(10, 6)
    m_1d = ParamMeta(
        "t10",
        torch.int64,
        (10, 6),
        owners=(10, 20, 30),
        mesh_shape=(3,),
        placements=(Shard(0),),
    )
    chunks_1d = torch.chunk(t10, 3, dim=0)
    assert local_box_for_param_meta(m_1d, rank=99) is None
    for rank, expected_chunk in zip((10, 20, 30), chunks_1d):
        box = local_box_for_param_meta(m_1d, rank=rank)
        assert box is not None
        actual = t10[tuple(slice(s, e) for s, e in box)]
        assert torch.equal(actual, expected_chunk)

    # 2D mesh: two axes sharding the SAME dim (outer axis first) + Replicate
    t2d = torch.arange(12 * 8).reshape(12, 8)
    m_2d = ParamMeta(
        "t2d",
        torch.int64,
        (12, 8),
        owners=(0, 1, 2, 3, 4, 5),
        mesh_shape=(2, 3),
        placements=(Shard(0), Shard(0)),
    )
    outer_chunks = torch.chunk(t2d, 2, dim=0)
    for r0 in range(2):
        inner_chunks = torch.chunk(outer_chunks[r0], 3, dim=0)
        for r1 in range(3):
            rank = r0 * 3 + r1
            box = local_box_for_param_meta(m_2d, rank=rank)
            assert box is not None
            assert torch.equal(
                t2d[tuple(slice(s, e) for s, e in box)], inner_chunks[r1]
            )

    # Replicated owners
    m_rep = ParamMeta(
        "rep",
        BF16,
        (4, 4),
        owners=(0, 1),
        mesh_shape=(2,),
        placements=(Replicate(),),
    )
    assert local_box_for_param_meta(m_rep, rank=1) == ((0, 4), (0, 4))
    assert local_box_for_param_meta(m_rep, rank=2) is None


@pytest.mark.cpu_test
def test_gpu_worker_verified_multistep_reload_mismatch_abort_and_recovery(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """End-to-end GPUWorker + InprocWeightTransferEngine + WeightSyncVerifier.

    Verifies:
    - Step 1: lazy shard-plan export, streaming `wrap_weights`, compact O(1) match.
    - Step 2: 1-bit expert corruption with `on_fingerprint_mismatch='raise'`
      aborts BEFORE PWAL, keeps update marked incomplete, caches worker
      fingerprint for `diagnose_mismatch` naming exact corrupted expert shard.
    - Step 3: recovery reload succeeds cleanly and restores complete state.
    - Step 4: `on_fingerprint_mismatch='log'` logs error and completes finish.
    """
    shapes = _toy_shapes()
    w0 = _toy_checkpoint(shapes, seed=10)
    metas_wire = serialize_param_metadata(
        [ParamMeta(n, dt, sh) for n, (sh, dt) in shapes.items()]
    )
    model = _ToyDirectMoEModel()
    worker, runner = _make_direct_worker(model, w0, monkeypatch=monkeypatch)
    pwal_counter = model.o_proj.quant_method
    assert pwal_counter.pwal_calls == 1

    # Step 1: start reload, export shard plan once, stream theta_1, verify & finish
    w1 = _toy_checkpoint(shapes, seed=11)
    Worker.start_weight_update(worker)
    plan_dict = Worker.get_weight_shard_plan(worker, metadata=metas_wire)
    verifier = WeightSyncVerifier.from_plan_dicts([plan_dict])
    assert verifier.rank_ids == ("dp0:pp0:pcp0:tp0",)

    with verifier.step() as session:
        Worker.update_weights(worker, {"weights": session.wrap_weights(w1.items())})
        expected_compact = session.expected_fingerprints(compact=True)
        assert "shards" not in expected_compact["dp0:pp0:pcp0:tp0"]
    report = Worker.finish_weight_update(worker, expected_fingerprints=expected_compact)
    assert report is not None and report["match"] is True
    assert not Worker.has_incomplete_weight_update(worker)
    assert runner.replaced_calls == 1
    assert pwal_counter.pwal_calls == 2

    # Step 2: 1-bit flip in expert 2 gate delivered to engine (trainer expects w2)
    w2 = _toy_checkpoint(shapes, seed=12)
    w2_corrupt = dict(w2)
    bad_gate = w2["experts.2.gate"].clone()
    bad_gate.view(torch.uint8).reshape(-1)[0] ^= 1
    w2_corrupt["experts.2.gate"] = bad_gate

    Worker.start_weight_update(worker)
    with verifier.step() as session:
        for name, tensor in w2.items():
            session.update(name, tensor)
        expected_w2_fps = session.fingerprints()
        expected_w2_compact = session.expected_fingerprints(compact=True)
    Worker.update_weights(worker, {"weights": w2_corrupt.items()})

    with pytest.raises(WeightFingerprintMismatchError) as exc_info:
        Worker.finish_weight_update(
            worker,
            expected_fingerprints=expected_w2_compact,
            on_fingerprint_mismatch="raise",
        )
    assert exc_info.value.diff is not None and not exc_info.value.diff.match
    assert exc_info.value.report is not None
    assert exc_info.value.report["match"] is False
    # Failed BEFORE PWAL, ended broken session, kept incomplete flag set
    assert pwal_counter.pwal_calls == 2
    assert runner.replaced_calls == 1
    assert worker._weight_update_active is False
    assert Worker.has_incomplete_weight_update(worker)
    assert direct_reload_active(model)  # finish_reload never ran on corrupt bytes

    # Triage exact corrupted shard from cached worker fingerprint without re-hashing
    last_fp_dict = Worker.get_last_weight_fingerprint(worker, include_shards=True)
    assert last_fp_dict is not None
    diffs = verifier.diagnose_mismatch(expected_w2_fps, [last_fp_dict])
    diff = diffs["dp0:pp0:pcp0:tp0"]
    assert not diff.match
    assert [m.key for m in diff.mismatched] == ["experts.2.gate[0:4,0:8]"]

    # Step 3: clean recovery reload with full payload succeeds and runs PWAL
    Worker.start_weight_update(worker)
    expected_w2_full = verifier.fingerprint_weights(w2, compact=False)
    Worker.update_weights(worker, {"weights": w2.items()})
    report_ok = Worker.finish_weight_update(
        worker, expected_fingerprints=expected_w2_full
    )
    assert report_ok is not None and report_ok["match"] is True
    assert not Worker.has_incomplete_weight_update(worker)
    assert pwal_counter.pwal_calls == 3
    assert runner.replaced_calls == 2

    # Step 4: `on_fingerprint_mismatch="log"` logs error, completes PWAL, returns diff
    Worker.start_weight_update(worker)
    Worker.update_weights(worker, {"weights": w2_corrupt.items()})
    with caplog.at_level(logging.ERROR):
        report_log = Worker.finish_weight_update(
            worker,
            expected_fingerprints=expected_w2_full,
            on_fingerprint_mismatch="log",
        )
    assert report_log is not None and report_log["match"] is False
    assert report_log["mismatched"] == ["experts.2.gate[0:4,0:8]"]
    assert any("Weight sync verification failed" in r.message for r in caplog.records)
    assert pwal_counter.pwal_calls == 4
    assert not Worker.has_incomplete_weight_update(worker)


@pytest.mark.cpu_test
def test_worker_plan_reuse_draft_isolation_runtime_mode_and_missing_rank(
    monkeypatch: pytest.MonkeyPatch,
):
    """Engine `_plan` reuse, draft-model cache isolation, post-PWAL runtime mode,
    and fail-closed checks on missing rank / uncached plan."""
    shapes = _toy_shapes()
    w0 = _toy_checkpoint(shapes, seed=20)
    metas = [ParamMeta(n, dt, sh) for n, (sh, dt) in shapes.items()]
    metas_wire = serialize_param_metadata(metas)
    model = _ToyDirectMoEModel()
    worker, _ = _make_direct_worker(model, w0, monkeypatch=monkeypatch)

    # Outside direct reload with metadata=None -> runtime GPU/CPU fingerprint works
    rt_compact = Worker.compute_weight_fingerprint(worker, include_shards=False)
    assert rt_compact["scope"] == "runtime_params"
    assert "shards" not in rt_compact

    # Calling get_weight_shard_plan with no cached plan and no metadata fails closed
    with pytest.raises(RuntimeError, match="No cached LoadPlan"):
        Worker.get_weight_shard_plan(worker)

    # Attach an engine-owned `_plan` (as NCCLWeightTransferEngine does) and prove reuse
    Worker.start_weight_update(worker)
    engine_plan = plan_loads(model, metas)
    worker.weight_transfer_engine._plan = engine_plan  # type: ignore[union-attr]
    plan_calls = 0

    def _forbid_plan_loads(*args, **kwargs):
        nonlocal plan_calls
        plan_calls += 1
        raise AssertionError("Should have reused engine._plan")

    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.plan_loads", _forbid_plan_loads
    )
    # metadata=None and matching metadata both reuse engine._plan without replanning
    rp_a = Worker.get_weight_shard_plan(worker)
    rp_b = Worker.get_weight_shard_plan(worker, metadata=metas_wire)
    assert rp_a == rp_b and plan_calls == 0

    # Standalone verify_weight_update fails closed if worker rank_id is missing
    Worker.update_weights(worker, {"weights": w0.items()})
    with pytest.raises(WeightFingerprintMismatchError, match="<rank_id>") as exc_miss:
        Worker.verify_weight_update(worker, {"dp9:pp0:pcp0:tp0": {"digest": "0" * 64}})
    assert exc_miss.value.diff is not None
    assert exc_miss.value.diff.mismatched[0].reason.startswith("missing_expected_rank")

    # Standalone verify_weight_update succeeds on match before finish
    verifier = WeightSyncVerifier.from_plan_dicts([rp_a])
    expected = verifier.fingerprint_weights(w0, compact=True)
    res = Worker.verify_weight_update(worker, expected)
    assert res["match"] is True
    Worker.finish_weight_update(worker)

    # Draft model target does NOT reuse target engine's `_plan`
    draft_model = _ToyDirectMoEModel()
    worker.weight_transfer_engine.set_weight_update_target(  # type: ignore[union-attr]
        draft_model, worker.vllm_config.model_config
    )
    with pytest.raises(RuntimeError, match="No cached LoadPlan"):
        Worker.get_weight_shard_plan(worker)


@pytest.mark.cpu_test
def test_sharded_weight_source_local_partials_verify_two_ep_ranks(
    monkeypatch: pytest.MonkeyPatch,
):
    """Two trainer ranks stream local shards via `WeightSource.iter_local()` with
    zero all-gather; merged partials verify two EP=2 engine workers bit-for-bit."""
    shapes = _toy_shapes(num_experts=4)
    w0 = _toy_checkpoint(shapes, seed=30)
    w1 = _toy_checkpoint(shapes, seed=31)

    # Build 2 EP=2 workers
    workers = []
    plan_dicts = []
    metas_wire = serialize_param_metadata(
        [ParamMeta(n, dt, sh) for n, (sh, dt) in shapes.items()]
    )
    for ep in range(2):
        m = _ToyDirectMoEModel(ep_rank=ep, ep_size=2, num_experts=4)
        w, _ = _make_direct_worker(
            m, w0, rank_id=f"dp0:pp0:pcp0:tp{ep}", monkeypatch=monkeypatch
        )
        Worker.start_weight_update(w)
        plan_dicts.append(Worker.get_weight_shard_plan(w, metadata=metas_wire))
        Worker.update_weights(w, {"weights": w1.items()})
        workers.append(w)

    class _ShardedSource(WeightSource):
        """2-rank trainer: rank 0 owns experts 0-1 + first half of q/k/v/o/router;
        rank 1 owns experts 2-3 + second half of q/k/v/o/router."""

        def __init__(self, weights: dict[str, torch.Tensor], rank: int) -> None:
            self._weights = weights
            self._rank = rank

        @cached_property
        def metadata(self) -> list[ParamMeta]:
            out: list[ParamMeta] = []
            for name, (shape, dt) in shapes.items():
                if name.startswith("experts."):
                    e = int(name.split(".")[1])
                    owner = 0 if e < 2 else 1
                    out.append(ParamMeta(name, dt, shape, owners=(owner,)))
                else:
                    # Non-expert weights replicated on rank 0/1 (or sharded on dim 0
                    # for q/k/v where engine owns full box -> keep replicated on 0,1)
                    out.append(
                        ParamMeta(
                            name,
                            dt,
                            shape,
                            owners=(0, 1),
                            mesh_shape=(2,),
                            placements=(Replicate(),),
                        )
                    )
            return out

        def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
            for m in self.metadata:
                yield m.name, self._weights[m.name]

        def iter_local(self) -> Iterator[tuple[str, torch.Tensor]]:
            for m in self.metadata:
                if m.owners is None or self._rank in m.owners:
                    box = local_box_for_param_meta(m, self._rank)
                    assert box is not None
                    t = self._weights[m.name]
                    yield m.name, t[tuple(slice(s, e) for s, e in box)]

    verifier = WeightSyncVerifier.from_plan_dicts(plan_dicts)
    partials = [
        verifier.fingerprint_source_local_partials(
            _ShardedSource(w1, rank=tr), trainer_rank=tr
        )
        for tr in range(2)
    ]
    expected = verifier.merge_partials(partials, compact=True)
    expected_full = verifier.fingerprint_source_full(
        _ShardedSource(w1, rank=0), compact=True
    )
    assert expected == expected_full
    for w in workers:
        rep = Worker.finish_weight_update(w, expected_fingerprints=expected)
        assert rep is not None and rep["match"] is True


@pytest.mark.cpu_test
def test_offline_mixin_and_llm_client_protocol_and_rpc_delegation():
    """RLOfflineMixin & LLMWeightSyncClient preserve zero extra kwargs on default
    `finish_weight_update` and satisfy `VLLMWeightSyncClient` protocol."""

    class _FakeEngine:
        def __init__(self) -> None:
            self.rpcs: list[tuple[str, dict[str, Any] | None]] = []
            self.versions: list[str] = []

        def collective_rpc(
            self, method: str, kwargs: dict[str, Any] | None = None
        ) -> list[dict[str, Any]]:
            self.rpcs.append((method, kwargs))
            return [{"match": True, "rank_id": "dp0:pp0:pcp0:tp0"}]

        def set_weight_version(self, v: str) -> None:
            self.versions.append(v)

    fake_engine = _FakeEngine()

    class _FakeLLM(RLOfflineMixin):
        def __init__(self) -> None:
            self.llm_engine = fake_engine  # type: ignore[assignment]

    llm = _FakeLLM()
    client = LLMWeightSyncClient(llm)  # type: ignore[arg-type]
    assert isinstance(client, VLLMWeightSyncClient)

    # Default finish_weight_update passes NO extra kwargs
    client.finish_weight_update("v1")
    assert fake_engine.rpcs[-1] == ("finish_weight_update", None)
    assert fake_engine.versions == ["v1"]

    # Verified finish_weight_update forwards expected_fingerprints
    exp = {"dp0:pp0:pcp0:tp0": {"digest": "a" * 64}}
    client.finish_weight_update("v2", expected_fingerprints=exp)
    assert fake_engine.rpcs[-1] == (
        "finish_weight_update",
        {
            "expected_fingerprints": exp,
            "fingerprint_metadata": None,
            "on_fingerprint_mismatch": "raise",
        },
    )
    assert fake_engine.versions == ["v1", "v2"]

    # Plan export & standalone verify RPCs
    client.get_weight_shard_plans([{"name": "w", "dtype": "bfloat16", "shape": [2]}])
    assert fake_engine.rpcs[-1][0] == "get_weight_shard_plan"
    client.verify_weight_update(exp, on_mismatch="return")
    assert fake_engine.rpcs[-1][0] == "verify_weight_update"
    client.get_last_weight_fingerprints(include_shards=True)
    assert fake_engine.rpcs[-1] == (
        "get_last_weight_fingerprint",
        {"include_shards": True},
    )


@pytest.mark.cpu_test
def test_verification_edge_cases_abort_cleanup_and_fail_closed_guards(
    monkeypatch: pytest.MonkeyPatch,
):
    """Cover every fail-closed guard and abort cleanup contract:
    - Default 1 GiB max_batch_bytes on WeightSyncVerifier.
    - Worker._weight_checksum_prefix works without worker.parallel_config attr.
    - Packed IPC & M2N abort_weight_update release buffers on verification failure.
    - Compact verification validates shards/replica_mismatches/fallbacks types.
    - Session partial-finalize enforcement & early-break pending tensor cleanup.
    - diagnose_mismatch rejects compact dicts; plan_matches_manifest rejects dups.
    - Late plan_loads inside verify_weight_update is refused; non-LoadPlan `_plan`
      on an engine is ignored.
    """
    shapes = _toy_shapes()
    w0 = _toy_checkpoint(shapes, seed=40)
    metas = [ParamMeta(n, dt, sh) for n, (sh, dt) in shapes.items()]
    metas_wire = serialize_param_metadata(metas)
    model = _ToyDirectMoEModel()
    worker, _ = _make_direct_worker(model, w0, monkeypatch=monkeypatch)

    # 1. Worker._weight_checksum_prefix falls back to vllm_config.parallel_config
    assert not hasattr(worker, "parallel_config")
    monkeypatch.undo()
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    fake_group = type("_G", (), {"rank_in_group": 0})()
    monkeypatch.setattr("vllm.v1.worker.gpu_worker.get_pp_group", lambda: fake_group)
    monkeypatch.setattr("vllm.v1.worker.gpu_worker.get_pcp_group", lambda: fake_group)
    monkeypatch.setattr("vllm.v1.worker.gpu_worker.get_tp_group", lambda: fake_group)
    assert Worker._weight_fingerprint_rank_id(worker) == "dp0:pp0:pcp0:tp0"

    # 2. Late verify_weight_update refuses to run plan_loads after update_weights
    Worker.start_weight_update(worker)
    Worker.update_weights(worker, {"weights": w0.items()})
    with pytest.raises(RuntimeError, match="before update_weights"):
        Worker.verify_weight_update(
            worker, {"dp0:pp0:pcp0:tp0": {"digest": "0" * 64}}, metadata=metas_wire
        )
    Worker.finish_weight_update(worker)

    # 3. Non-LoadPlan engine._plan is ignored (not mistaken for LoadPlan)
    Worker.start_weight_update(worker)
    worker.weight_transfer_engine._plan = "not-a-load-plan"  # type: ignore[union-attr]
    plan_dict = Worker.get_weight_shard_plan(worker, metadata=metas_wire)
    verifier = WeightSyncVerifier.from_plan_dicts([plan_dict])
    assert verifier._acc._max_batch_bytes == (1 << 30)

    # 4. Duplicate names in manifest fail plan_matches_manifest
    cached_plan = next(iter(worker._weight_fingerprint_plans.values()))[2]
    dup_manifest = (param_metadata_manifest(metas)[0],) * len(cached_plan.entries)
    assert not plan_matches_manifest(cached_plan, dup_manifest)

    # 5. Session early-break clears pending tensors; partial->full raises
    with verifier.step() as session:
        for _ in session.wrap_weights(w0.items()):
            break
    assert len(verifier._acc._pending_tensors) == 0

    with verifier.step() as session:
        session.update("q.weight", w0["q.weight"])
        partial_fps = session.fingerprints(allow_partial=True)
        assert "dp0:pp0:pcp0:tp0" in partial_fps
        with pytest.raises(ValueError, match="Incomplete trainer fingerprint"):
            session.fingerprints(allow_partial=False)

    # 6. verify_worker_fingerprint & diagnose_mismatch validation edge cases
    with verifier.step() as session:
        for n, t in w0.items():
            session.update(n, t)
        full_fps = session.fingerprints()
    actual_fp = full_fps["dp0:pp0:pcp0:tp0"]
    compact_ok = compact_fingerprint_dict(actual_fp)

    with pytest.raises(ValueError, match="required fields"):
        verify_worker_fingerprint({"dp0:pp0:pcp0:tp0": {"shards": None}}, actual_fp)
    with pytest.raises(ValueError, match="replica_mismatches"):
        verify_worker_fingerprint(
            {"dp0:pp0:pcp0:tp0": {**compact_ok, "replica_mismatches": "abc"}},
            actual_fp,
        )
    bad_fb_rep = verify_worker_fingerprint(
        {"dp0:pp0:pcp0:tp0": {**compact_ok, "fallbacks": {"x": "arith"}}},
        actual_fp,
        on_mismatch="return",
    )
    assert not bad_fb_rep["match"] and bad_fb_rep["mismatched"] == ["<fallbacks>"]

    with pytest.raises(ValueError, match="include_shards=True"):
        verifier.diagnose_mismatch(full_fps, [compact_ok])

    # 7. Abort cleanup releases IPC packed consumer & M2N staging without masking error
    ipc_eng = object.__new__(IPCWeightTransferEngine)
    consumer = PackedIpcConsumer(device_index=0, gpu_uuid="gpu-0")
    consumer._buf = torch.empty(4, dtype=torch.uint8)
    consumer._unpacker = object()  # type: ignore[assignment]
    ipc_eng._packed_consumer = consumer
    ipc_eng.abort_weight_update()
    assert ipc_eng._packed_consumer is None
    assert consumer._buf is None and consumer._unpacker is None

    m2n_eng = object.__new__(M2NWeightTransferEngine)
    m2n_eng._staging = torch.empty(4, dtype=torch.uint8)
    m2n_eng.abort_weight_update()
    assert m2n_eng._staging is None

    # End the active update on `worker` via mismatch and verify abort_weight_update runs
    abort_calls = 0

    def _rec_abort() -> None:
        nonlocal abort_calls
        abort_calls += 1

    monkeypatch.setattr(
        worker.weight_transfer_engine, "abort_weight_update", _rec_abort
    )
    Worker.update_weights(worker, {"weights": w0.items()})
    bad_compact = {**compact_ok, "digest": "0" * 64}
    with pytest.raises(WeightFingerprintMismatchError):
        Worker.finish_weight_update(
            worker, expected_fingerprints={"dp0:pp0:pcp0:tp0": bad_compact}
        )
    assert abort_calls == 1


@pytest.mark.cpu_test
def test_verified_weight_sync_coordinator_inproc_cadence_and_auto_triage(
    monkeypatch: pytest.MonkeyPatch,
):
    """End-to-end VerifiedWeightSyncCoordinator + InprocTrainerWeightTransferEngine:
    - Preserves `implements_iter_full` / `implements_iter_local` accurately.
    - `verify_every_n_steps=2` verifies steps 1 & 3 and skips step 2.
    - Auto-triages compact mismatch into exact corrupted HF `(name, box)` key.
    - Cleans up active session if `update_weights` raises mid-step.
    """
    shapes = _toy_shapes()
    w0 = _toy_checkpoint(shapes, seed=60)
    model = _ToyDirectMoEModel()
    worker, _ = _make_direct_worker(model, w0, monkeypatch=monkeypatch)

    class _WorkerBackedClient:
        """Minimal `VLLMWeightSyncClient` + verification RPCs backed by `worker`."""

        def __init__(self, w: Worker) -> None:
            self.w = w
            self.corrupt_next_key: str | None = None
            self.raise_on_update = False

        def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
            Worker.init_weight_transfer_engine(self.w, init_info)

        def shutdown_weight_transfer_engine(self) -> None:
            Worker.shutdown_weight_transfer_engine(self.w)

        def start_weight_update(self) -> None:
            Worker.start_weight_update(self.w)

        def get_weight_shard_plans(
            self, metadata: list[dict[str, Any]] | None = None
        ) -> list[dict[str, Any]]:
            return [Worker.get_weight_shard_plan(self.w, metadata=metadata)]

        def update_weights(self, update_info: dict[str, Any] | list[dict[str, Any]]):
            assert isinstance(update_info, dict)
            if self.raise_on_update:
                self.w._end_weight_update(refresh=False)
                raise RuntimeError("transport_drop")
            weights = update_info["weights"]
            if self.corrupt_next_key is not None:
                key = self.corrupt_next_key
                self.corrupt_next_key = None

                def _corrupt(it):
                    for n, t in it:
                        if n == key:
                            bad = t.clone()
                            bad.reshape(-1).view(torch.uint8)[0] ^= 1
                            yield n, bad
                        else:
                            yield n, t

                weights = _corrupt(weights)
            Worker.update_weights(self.w, {"weights": weights})

        def get_last_weight_fingerprints(
            self, *, include_shards: bool = True
        ) -> list[dict[str, Any] | None]:
            return [
                Worker.get_last_weight_fingerprint(
                    self.w, include_shards=include_shards
                )
            ]

        def finish_weight_update(
            self,
            weight_version: str | None = None,
            *,
            expected_fingerprints: dict[str, dict[str, Any]] | None = None,
            fingerprint_metadata: list[dict[str, Any]] | None = None,
            on_fingerprint_mismatch: Any = "raise",
        ) -> None:
            Worker.finish_weight_update(
                self.w,
                expected_fingerprints=expected_fingerprints,
                fingerprint_metadata=fingerprint_metadata,
                on_fingerprint_mismatch=on_fingerprint_mismatch,
            )

    class _FullOnlySource(WeightSource):
        def __init__(self, weights: dict[str, torch.Tensor]) -> None:
            self.weights = weights

        @cached_property
        def metadata(self) -> list[ParamMeta]:
            return [
                ParamMeta(n, t.dtype, tuple(t.shape)) for n, t in self.weights.items()
            ]

        def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
            yield from self.weights.items()

    class _LocalOnlySource(WeightSource):
        @cached_property
        def metadata(self) -> list[ParamMeta]:
            return [ParamMeta("q.weight", BF16, (8, 8))]

        def iter_local(self) -> Iterator[tuple[str, torch.Tensor]]:
            yield "q.weight", w0["q.weight"]

    src = _FullOnlySource(_toy_checkpoint(shapes, seed=61))
    raw_client = _WorkerBackedClient(worker)
    coord = VerifiedWeightSyncCoordinator(
        source=src,
        client=raw_client,
        verify_every_n_steps=2,
        on_mismatch="raise",
        compact=True,
        diagnose_on_mismatch=True,
    )
    assert isinstance(coord.client, VLLMWeightSyncClient)
    assert coord.source.implements_iter_full()
    assert not coord.source.implements_iter_local()

    local_coord = VerifiedWeightSyncCoordinator(
        source=_LocalOnlySource(), client=raw_client
    )
    assert local_coord.source.implements_iter_local()
    assert not local_coord.source.implements_iter_full()

    trainer = WeightTransferTrainerFactory.trainer_init(
        InprocTrainerInitInfo(rank=0), client=coord.client, source=coord.source
    )

    # Step 1: verified (step 1 % 2 == 1 -> checked)
    trainer.send_weights()
    assert coord.step_count == 1 and coord.verified_steps == 1
    assert coord.verifier is not None

    # Step 2: unverified cadence step -> passes without hashing
    src.weights = _toy_checkpoint(shapes, seed=62)
    trainer.send_weights()
    assert coord.step_count == 2 and coord.verified_steps == 1

    # Step 3: verified step with 1-bit corruption -> auto-diagnosed exact shard!
    src.weights = _toy_checkpoint(shapes, seed=63)
    raw_client.corrupt_next_key = "experts.1.up"
    with pytest.raises(WeightFingerprintMismatchError) as exc_info:
        trainer.send_weights()
    assert exc_info.value.diff is not None
    assert [m.key for m in exc_info.value.diff.mismatched] == ["experts.1.up[0:4,0:8]"]
    assert "experts.1.up[0:4,0:8]" in str(exc_info.value)
    assert coord.step_count == 3 and coord.verified_steps == 1

    # Transport error mid-update cleans up session and leaves no pending tensors
    src.weights = _toy_checkpoint(shapes, seed=64)
    raw_client.raise_on_update = True
    coord_every = VerifiedWeightSyncCoordinator(
        source=src, client=raw_client, verify_every_n_steps=1
    )
    trainer_every = WeightTransferTrainerFactory.trainer_init(
        InprocTrainerInitInfo(rank=0),
        client=coord_every.client,
        source=coord_every.source,
    )
    with pytest.raises(RuntimeError, match="transport_drop"):
        trainer_every.send_weights()
    assert coord_every._active_session is None
    assert coord_every.verifier is not None
    assert len(coord_every.verifier._acc._pending_tensors) == 0

    # Non-verification client (e.g. HTTPVLLMWeightSyncClient) fails fast in __init__
    from vllm.distributed.weight_transfer import HTTPVLLMWeightSyncClient

    with pytest.raises(TypeError, match="get_weight_shard_plans"):
        VerifiedWeightSyncCoordinator(
            source=src, client=HTTPVLLMWeightSyncClient("http://localhost:8000")
        )

    # Stringified MultiprocExecutor / MPClient RPC error still triggers auto-triage
    class _StringifyingClient(_WorkerBackedClient):
        def finish_weight_update(
            self,
            weight_version: str | None = None,
            *,
            expected_fingerprints: dict[str, dict[str, Any]] | None = None,
            fingerprint_metadata: list[dict[str, Any]] | None = None,
            on_fingerprint_mismatch: Any = "raise",
        ) -> None:
            try:
                super().finish_weight_update(
                    weight_version,
                    expected_fingerprints=expected_fingerprints,
                    fingerprint_metadata=fingerprint_metadata,
                    on_fingerprint_mismatch=on_fingerprint_mismatch,
                )
            except WeightFingerprintMismatchError as e:
                raise RuntimeError(
                    f"Call to collective_rpc method failed: {e}"
                ) from None

    str_client = _StringifyingClient(worker)
    str_client.corrupt_next_key = "experts.1.up"
    coord_mp = VerifiedWeightSyncCoordinator(
        source=src, client=str_client, verify_every_n_steps=1, compact=True
    )
    trainer_mp = WeightTransferTrainerFactory.trainer_init(
        InprocTrainerInitInfo(rank=0), client=coord_mp.client, source=coord_mp.source
    )
    with pytest.raises(WeightFingerprintMismatchError) as exc_mp:
        trainer_mp.send_weights()
    assert exc_mp.value.diff is not None
    assert [m.key for m in exc_mp.value.diff.mismatched] == ["experts.1.up[0:4,0:8]"]

    # Source iterator error closes active session even outside client.update_weights
    class _FailingSource(WeightSource):
        @cached_property
        def metadata(self) -> list[ParamMeta]:
            return src.metadata

        def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
            yield "q.weight", w0["q.weight"]
            raise RuntimeError("source_boom")

    raw_client.raise_on_update = False
    coord_fail = VerifiedWeightSyncCoordinator(
        source=_FailingSource(), client=raw_client
    )
    coord_fail.client.start_weight_update()
    with pytest.raises(RuntimeError, match="source_boom"):
        list(coord_fail.source.iter_full())
    assert coord_fail._active_session is None
    assert coord_fail.verifier is not None
    assert len(coord_fail.verifier._acc._pending_tensors) == 0


@pytest.mark.cpu_test
def test_distributed_helpers_broadcast_and_gather_four_rank_ep(
    monkeypatch: pytest.MonkeyPatch,
):
    """`broadcast_shard_plans` and `gather_and_merge_partials` work cleanly across
    single-rank and multi-rank distributed groups over 4 EP engine ranks."""
    shapes = _toy_shapes(num_experts=4)
    w0 = _toy_checkpoint(shapes, seed=70)
    w1 = _toy_checkpoint(shapes, seed=71)
    metas_wire = serialize_param_metadata(
        [ParamMeta(n, dt, sh) for n, (sh, dt) in shapes.items()]
    )

    workers: list[Worker] = []
    plan_dicts: list[dict[str, Any]] = []
    for ep in range(4):
        m = _ToyDirectMoEModel(ep_rank=ep, ep_size=4, num_experts=4)
        w, _ = _make_direct_worker(
            m, w0, rank_id=f"dp0:pp0:pcp0:tp{ep}", monkeypatch=monkeypatch
        )
        Worker.start_weight_update(w)
        plan_dicts.append(Worker.get_weight_shard_plan(w, metadata=metas_wire))
        Worker.update_weights(w, {"weights": w1.items()})
        workers.append(w)

    # Single-rank / uninitialized fallback
    assert broadcast_shard_plans(plan_dicts) == plan_dicts
    with pytest.raises(ValueError, match="cannot be None"):
        broadcast_shard_plans(None)

    # Simulate 2-rank trainer broadcast + all_gather_object over 4 EP engine ranks
    verifier = WeightSyncVerifier.from_plan_dicts(plan_dicts)
    rank0_weights = {
        k: v
        for k, v in w1.items()
        if not k.startswith("experts.") or int(k.split(".")[1]) < 2
    }
    rank1_weights = {
        k: v
        for k, v in w1.items()
        if k.startswith("experts.") and int(k.split(".")[1]) >= 2
    }
    with verifier.step() as s0:
        for k, v in rank0_weights.items():
            s0.update(k, v)
        p0 = s0.partial_digests()
    with verifier.step() as s1:
        for k, v in rank1_weights.items():
            s1.update(k, v)
        p1 = s1.partial_digests()

    # Monkeypatch torch.distributed collectives to verify multi-rank path on CPU
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 2)

    bcast_kwargs: list[dict[str, Any]] = []

    def _fake_bcast(obj_list, **kwargs):
        bcast_kwargs.append(kwargs)
        obj_list[0] = plan_dicts

    def _fake_allgather(out_list, obj, group=None):
        out_list[0] = p0
        out_list[1] = p1

    monkeypatch.setattr("torch.distributed.broadcast_object_list", _fake_bcast)
    monkeypatch.setattr("torch.distributed.all_gather_object", _fake_allgather)

    assert broadcast_shard_plans(None, src=0) == plan_dicts
    assert bcast_kwargs[-1] == {"src": 0}
    # Subgroup broadcast uses group_src so subgroups without global rank 0 work
    fake_subgroup = object()
    assert (
        broadcast_shard_plans(None, src=0, group=fake_subgroup)  # type: ignore[arg-type]
        == plan_dicts
    )
    assert bcast_kwargs[-1] == {"group_src": 0, "group": fake_subgroup}
    expected = gather_and_merge_partials(p0, verifier, compact=True)
    assert set(expected) == {f"dp0:pp0:pcp0:tp{ep}" for ep in range(4)}

    for w in workers:
        rep = Worker.finish_weight_update(w, expected_fingerprints=expected)
        assert rep is not None and rep["match"] is True


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="GPU direct-reload worker test requires CUDA"
)
def test_gpu_worker_tiny_qwen3_moe_verified_reload_and_negctl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Tiny Qwen3MoeForCausalLM on GPU through GPUWorker + WeightSyncVerifier."""
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, Qwen3MoeConfig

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
        mlp_only_layers=[0],
        tie_word_embeddings=False,
        dtype="bfloat16",
    )
    cfg.architectures = ["Qwen3MoeForCausalLM"]
    torch.manual_seed(0)
    hf_model = AutoModelForCausalLM.from_config(cfg).to(dtype=BF16)
    ckpt_dir = tmp_path / "tiny_qwen3_moe_pr2"
    ckpt_dir.mkdir()
    cfg.save_pretrained(ckpt_dir)
    w0 = {k: v.detach().clone().cuda() for k, v in hf_model.state_dict().items()}
    save_file({k: v.cpu() for k, v in w0.items()}, ckpt_dir / "model.safetensors")

    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    device = torch.device("cuda:0")
    vllm_config = EngineArgs(
        model=str(ckpt_dir),
        dtype="bfloat16",
        distributed_executor_backend="uni",
        enforce_eager=True,
        skip_tokenizer_init=True,
        gpu_memory_utilization=0.3,
        max_model_len=128,
    ).create_engine_config()

    need_cleanup = not torch.distributed.is_initialized()
    try:
        with set_current_vllm_config(vllm_config):
            if need_cleanup:
                if "RANK" not in os.environ:
                    monkeypatch.setenv("RANK", "0")
                if "WORLD_SIZE" not in os.environ:
                    monkeypatch.setenv("WORLD_SIZE", "1")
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

            engine = InprocWeightTransferEngine(
                WeightTransferConfig(backend="inproc"), vllm_config, device, model
            )
            worker = object.__new__(Worker)
            worker.vllm_config = vllm_config
            worker.parallel_config = vllm_config.parallel_config
            worker.device = device
            worker.rank = 0
            worker.weight_transfer_engine = engine
            worker._weight_update_active = False
            worker._incomplete_weight_updates = set()
            worker._weight_update_is_draft = False
            worker._kv_cache_reclaimable = False
            worker._weight_update_kv_cache_loan = ExitStack()
            worker._weight_fingerprint_plans = {}
            worker._last_weight_fingerprint = None
            worker.model_runner = _StubModelRunner(model)

            metas_wire = serialize_param_metadata(
                [ParamMeta(n, t.dtype, tuple(t.shape)) for n, t in w0.items()]
            )

            # Step 1: verified direct reload match on GPU (theta_1 != theta_0)
            w1 = {
                k: (v + 0.01 * (idx + 1)).to(v.dtype)
                for idx, (k, v) in enumerate(w0.items())
            }
            Worker.start_weight_update(worker)
            plan_dict = Worker.get_weight_shard_plan(worker, metadata=metas_wire)
            verifier = WeightSyncVerifier.from_plan_dicts([plan_dict])
            with verifier.step() as session:
                Worker.update_weights(
                    worker, {"weights": session.wrap_weights(w1.items())}
                )
                expected = session.expected_fingerprints(compact=True)
            rep = Worker.finish_weight_update(worker, expected_fingerprints=expected)
            assert rep is not None and rep["match"] is True

            # Step 2: 1-bit flip in a planned MoE expert caught before PWAL
            exp_spec = next(s for s in verifier.plans[0].shards if "experts" in s.name)
            w2 = {
                k: (v - 0.02 * (idx + 1)).to(v.dtype)
                for idx, (k, v) in enumerate(w1.items())
            }
            w2_bad = dict(w2)
            bad_exp = w2[exp_spec.name].clone()
            coord = tuple(start for start, _ in exp_spec.box)
            elem = (
                bad_exp[coord[:-1]][coord[-1] : coord[-1] + 1]
                if len(coord) >= 1
                else bad_exp
            )
            elem.reshape(-1).view(torch.uint8)[0] ^= 1
            w2_bad[exp_spec.name] = bad_exp

            Worker.start_weight_update(worker)
            with verifier.step() as session:
                for n, t in w2.items():
                    session.update(n, t)
                exp_fps = session.fingerprints()
                exp_compact = session.expected_fingerprints(compact=True)
            Worker.update_weights(worker, {"weights": w2_bad.items()})
            with pytest.raises(WeightFingerprintMismatchError):
                Worker.finish_weight_update(worker, expected_fingerprints=exp_compact)
            assert Worker.has_incomplete_weight_update(worker)
            assert direct_reload_active(model)
            last = Worker.get_last_weight_fingerprint(worker, include_shards=True)
            diff = verifier.diagnose_mismatch(exp_fps, [last])[plan_dict["rank_id"]]
            assert not diff.match
            assert [m.key for m in diff.mismatched] == [exp_spec.key]

            # Step 3: VerifiedWeightSyncCoordinator + InprocTrainerWeightTransferEngine
            class _GpuDictSource(WeightSource):
                def __init__(self, weights: dict[str, torch.Tensor]) -> None:
                    self.weights = weights

                @cached_property
                def metadata(self) -> list[ParamMeta]:
                    return [
                        ParamMeta(n, t.dtype, tuple(t.shape))
                        for n, t in self.weights.items()
                    ]

                def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
                    yield from self.weights.items()

            class _GpuWorkerClient:
                def __init__(self, w: Worker) -> None:
                    self.w = w

                def init_weight_transfer_engine(self, init_info: dict[str, Any]):
                    Worker.init_weight_transfer_engine(self.w, init_info)

                def shutdown_weight_transfer_engine(self) -> None:
                    Worker.shutdown_weight_transfer_engine(self.w)

                def start_weight_update(self) -> None:
                    Worker.start_weight_update(self.w)

                def get_weight_shard_plans(
                    self, metadata: list[dict[str, Any]] | None = None
                ) -> list[dict[str, Any]]:
                    return [Worker.get_weight_shard_plan(self.w, metadata=metadata)]

                def update_weights(self, update_info: dict[str, Any]):
                    Worker.update_weights(self.w, update_info)

                def get_last_weight_fingerprints(
                    self, *, include_shards: bool = True
                ) -> list[dict[str, Any] | None]:
                    return [
                        Worker.get_last_weight_fingerprint(
                            self.w, include_shards=include_shards
                        )
                    ]

                def finish_weight_update(
                    self,
                    weight_version: str | None = None,
                    *,
                    expected_fingerprints: dict[str, dict[str, Any]] | None = None,
                    fingerprint_metadata: list[dict[str, Any]] | None = None,
                    on_fingerprint_mismatch: Any = "raise",
                ) -> None:
                    Worker.finish_weight_update(
                        self.w,
                        expected_fingerprints=expected_fingerprints,
                        fingerprint_metadata=fingerprint_metadata,
                        on_fingerprint_mismatch=on_fingerprint_mismatch,
                    )

            coord = VerifiedWeightSyncCoordinator(
                source=_GpuDictSource(w2),
                client=_GpuWorkerClient(worker),
                verify_every_n_steps=1,
                compact=True,
                diagnose_on_mismatch=True,
            )
            trainer = WeightTransferTrainerFactory.trainer_init(
                InprocTrainerInitInfo(rank=0),
                client=coord.client,
                source=coord.source,
            )
            trainer.send_weights()
            assert coord.step_count == 1 and coord.verified_steps == 1
            assert not Worker.has_incomplete_weight_update(worker)
    finally:
        if need_cleanup:
            destroy_model_parallel()
            destroy_distributed_environment()
