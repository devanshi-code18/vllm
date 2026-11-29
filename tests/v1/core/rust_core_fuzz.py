# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Property-based lockstep fuzzing of the Rust engine core, with shrinking.

`rust_core_diff.py` drives the Python and the Rust scheduler with a request
stream drawn from one seed. This module adds what a seed alone cannot give:

- **Scenarios**: every input (KV cache layout, scheduler config, requests with
  their arrival step and prompt segments, aborts) is an explicit,
  JSON-serializable script. Model outputs are a pure function of
  `(seed, request id, output index)`, so a scenario replays bit for bit in any
  process (no dependence on `PYTHONHASHSEED`) and survives the removal of
  other requests.
- **Layouts the seed fuzzer does not draw**: Mamba (align and none, fine-grained
  hits, prefill checkpoints, shared prefix checkpoints), chunked local
  attention, several groups with equal specs, mixed block sizes, sparse
  retention (`prefix_cache_retention_interval`), and encoder inputs.
- **Workloads**: identical prompts in one step (`n > 1` fan-out), multi-turn
  prompts that contain an earlier request's output (decode-written blocks),
  `cache_salt`, connector loads on hybrid layouts.
- **Knobs and engine calls**: scheduler settings left at their defaults
  elsewhere (`max_num_active_seqs`, `max_num_scheduled_tokens`, chunked prefill
  off, admission window, watermark, KV load caps, dynamic spec decode, PP batch
  queue depth), `schedule(throttle_prefills=True)`, `reset_prefix_cache`,
  `set_pause_state` and `reset_encoder_cache`. Every `SchedulerStats` field
  except timing is compared, and each request's block ids every step.
- **Shrinking**: a failing scenario is reduced (delta debugging over requests
  and aborts, then prompt lengths, output lengths and config knobs) to a
  minimal one that fails with the same first diverging field.

Run:

    .venv/bin/python -m tests.v1.core.rust_core_fuzz --profile all \
        --seeds 0-1000 --jobs 32 --shrink --out /tmp/rustcore_fuzz

    .venv/bin/python -m tests.v1.core.rust_core_fuzz --replay case.json
"""

import argparse
import contextlib
import dataclasses
import functools
import json
import math
import os
import random
import sys
import time
import traceback
from collections import deque
from collections.abc import Callable
from typing import Any

import regex as re

os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")

from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # noqa: E402
    KVConnectorBase_V1,
    KVConnectorMetadata,
    SupportsHMA,
)

EOS = 50256
TEXT_MODEL = "Qwen/Qwen3-0.6B"
MM_MODEL = "llava-hf/llava-1.5-7b-hf"


def _rng(*key: Any) -> random.Random:
    """A process-independent RNG (string seeds are hashed with SHA-512)."""
    return random.Random("\x1f".join(map(str, key)))


# --------------------------------------------------------------------------
# Scenario
# --------------------------------------------------------------------------


@dataclasses.dataclass
class Group:
    kind: str  # full | mla | swa | swa_mla | local | mamba
    block_size: int
    window: int = 0
    extra: int = 0
    chunk: int = 0
    bounded_replay: bool = False
    spec_blocks: int = 0
    ckpt_blocks: int = 0
    ckpt_align: int | None = None


@dataclasses.dataclass
class Config:
    groups: list[Group]
    num_blocks: int
    hash_block_size: int | None = None
    enable_prefix_caching: bool = True
    max_num_seqs: int = 16
    max_num_batched_tokens: int = 1024
    long_prefill_token_threshold: int = 0
    policy: str = "fcfs"
    num_spec_tokens: int = 0
    hash_fn: str = "sha256"
    retention_interval: int | None = None
    mamba_cache_mode: str = "align"
    shared_ckpt: bool = False
    async_sched: bool = False
    connector: str | None = None  # None | sync | async
    load_failures: bool = False
    kv_events: bool = False
    mm: bool = False
    max_model_len: int = 4096
    accept_rate: float = 0.6
    # Scheduler knobs the seed fuzzer leaves at their defaults.
    max_num_active_seqs: int | None = None
    max_num_scheduled_tokens: int | None = None
    chunked_prefill: bool = True
    lpt_adaptive: bool = False
    reserve_full_isl: bool = True
    watermark: float = 0.0
    admission_window: int = 0
    admission_threshold: float = 0.5
    inflight_kv_loads: int | None = None
    async_loads_per_step: int | None = None
    throttle_every: int = 0
    dynamic_sd: bool = False
    spec_metrics: str = "none"
    include_finished_set: bool = False
    pp: int = 1


@dataclasses.dataclass
class Req:
    rid: str
    step: int
    # Prompt segments: ["p", pool_id, n] (n tokens of a shared pool prompt),
    # ["o", rid, n] (the first n output tokens of request `rid`),
    # ["u", k, n] (n tokens unique to this request).
    segments: list[list[Any]]
    max_tokens: int = 16
    stop_token_ids: list[int] | None = None
    ignore_eos: bool = True
    min_tokens: int = 0
    priority: int = 0
    cache_salt: str | None = None
    # Encoder inputs: [offset, length, identifier].
    mm: list[list[Any]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Scenario:
    seed: int
    profile: str
    config: Config
    requests: list[Req]
    aborts: list[list[Any]]  # [step, rid]
    num_steps: int
    # Engine calls: [step, kind]; kind in reset, reset_running, reset_encoder,
    # pause_new, pause_all, unpause.
    events: list[list[Any]] = dataclasses.field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Scenario":
        cfg = dict(d["config"])
        cfg["groups"] = [Group(**g) for g in cfg["groups"]]
        return cls(
            seed=d["seed"],
            profile=d["profile"],
            config=Config(**cfg),
            requests=[Req(**r) for r in d["requests"]],
            aborts=[list(a) for a in d["aborts"]],
            num_steps=d["num_steps"],
            events=[list(e) for e in d.get("events", [])],
        )


POOL_LEN = 4096


@functools.lru_cache(maxsize=64)
def pool_tokens(seed: int, pool_id: int) -> tuple[int, ...]:
    r = _rng("pool", seed, pool_id)
    return tuple(r.randrange(1, 30000) for _ in range(POOL_LEN))


@functools.lru_cache(maxsize=1 << 16)
def output_token(seed: int, rid: str, idx: int) -> int:
    return _rng("tok", seed, rid, idx).randrange(1, 64)


def prompt_of(scn: Scenario, req: Req) -> list[int]:
    toks: list[int] = []
    for kind, key, n in req.segments:
        if kind == "p":
            toks += pool_tokens(scn.seed, key)[:n]
        elif kind == "o":
            toks += [output_token(scn.seed, key, i) for i in range(n)]
        else:
            r = _rng("uniq", scn.seed, req.rid, key)
            toks += [r.randrange(1, 30000) for _ in range(n)]
    return toks


# --------------------------------------------------------------------------
# Random scenarios
# --------------------------------------------------------------------------

PROFILES = (
    "base",
    "hybrid",
    "mamba",
    "local",
    "retention",
    "burst",
    "multiturn",
    "salt",
    "connector",
    "mm",
    "knobs",
    "seeds",  # her edge cases (see `edge_scenario`)
)


def _rand_layout(r: random.Random, profile: str) -> tuple[list[Group], int | None]:
    bs = r.choice([16, 16, 32, 64])
    w = lambda: r.choice([bs, 2 * bs, 3 * bs, bs + bs // 2])  # noqa: E731
    mamba = lambda b=bs: Group(  # noqa: E731
        "mamba",
        b,
        spec_blocks=0,
        ckpt_blocks=0,
    )
    if profile == "mamba":
        choices = [
            [Group("full", bs), mamba()],
            [Group("full", bs), Group("swa", bs, window=w()), mamba()],
            [mamba()],
            [Group("full", bs), mamba(), mamba()],
        ]
        groups = r.choice(choices)
        hash_bs = None
        if bs >= 32 and r.random() < 0.5:
            # Fine-grained hits: hash blocks smaller than the Mamba block.
            hash_bs = 16
            groups = [Group("full", 16) if g.kind == "full" else g for g in groups]
            if r.random() < 0.4:
                for g in groups:
                    if g.kind == "mamba":
                        g.ckpt_blocks = 1
                        g.ckpt_align = 16
        return groups, hash_bs
    if profile == "local":
        chunk = r.choice([2 * bs, 4 * bs, 3 * bs])
        return r.choice(
            [
                [Group("full", bs), Group("local", bs, chunk=chunk)],
                [Group("local", bs, chunk=chunk)],
                [
                    Group("full", bs),
                    Group("swa", bs, window=w()),
                    Group("local", bs, chunk=chunk),
                ],
            ]
        ), None
    if profile == "hybrid":
        groups = r.choice(
            [
                [Group("full", bs), Group("swa", bs, window=w())],
                [
                    Group("full", bs),
                    Group("swa", bs, window=w()),
                    Group("swa", bs, window=w()),
                ],
                [Group("full", bs), Group("full", bs), Group("swa", bs, window=w())],
                [Group("swa", bs, window=w())],
                [
                    Group("full", bs),
                    Group("swa", bs, window=w(), extra=r.choice([0, bs])),
                ],
                [
                    Group("mla", bs),
                    Group("swa_mla", bs, window=w(), bounded_replay=r.random() < 0.5),
                ],
            ]
        )
        hash_bs = None
        if bs >= 32 and r.random() < 0.3:
            # Mixed block sizes: a full group at 2x the SWA block.
            groups = [Group("full", bs)] + [
                dataclasses.replace(g, block_size=bs // 2, window=max(g.window // 2, 1))
                for g in groups
                if g.kind == "swa"
            ] or [Group("swa", bs // 2, window=bs)]
            hash_bs = bs // 2
        return groups, hash_bs
    # base / everything else
    return r.choice(
        [
            [Group("full", bs)],
            [Group("full", bs), Group("swa", bs, window=w())],
            [Group("full", bs), mamba()],
            [Group("full", bs), Group("swa", bs, window=w()), mamba()],
            [Group("full", bs), Group("local", bs, chunk=4 * bs)],
        ]
    ), None


def random_scenario(seed: int, profile: str) -> Scenario:
    if profile == "all":
        profile = PROFILES[seed % (len(PROFILES) - 1)]
    if profile == "seeds":
        return edge_scenario(seed)
    r = _rng("scenario", seed, profile)
    groups, hash_bs = _rand_layout(r, profile)
    has_mamba = any(g.kind == "mamba" for g in groups)
    cfg = Config(
        groups=groups,
        hash_block_size=hash_bs,
        num_blocks=r.choice([24, 48, 96, 256, 2048]),
        enable_prefix_caching=r.random() < 0.85,
        max_num_seqs=r.choice([1, 4, 16, 64]),
        max_num_batched_tokens=r.choice([64, 256, 1024, 4096]),
        long_prefill_token_threshold=r.choice([0, 0, 64, 128]),
        policy=r.choice(["fcfs", "fcfs", "priority"]),
        num_spec_tokens=r.choice([0, 0, 1, 3, 5]),
        hash_fn=r.choice(["sha256", "sha256_cbor"]),
        async_sched=r.random() < 0.3,
        kv_events=r.random() < 0.4,
        accept_rate=r.choice([0.0, 0.5, 0.9]),
    )
    if has_mamba:
        cfg.mamba_cache_mode = (
            "align" if cfg.enable_prefix_caching else r.choice(["none", "align"])
        )
        if cfg.mamba_cache_mode == "none":
            cfg.enable_prefix_caching = False
        cfg.shared_ckpt = (
            hash_bs is not None and cfg.enable_prefix_caching and r.random() < 0.3
        )
        if cfg.num_spec_tokens:
            for g in groups:
                if g.kind == "mamba":
                    g.spec_blocks = math.ceil(cfg.num_spec_tokens / g.block_size)
    if len(cfg.groups) == 1:
        cfg.hash_block_size = None
    if (
        profile == "retention" or (profile in ("hybrid", "mamba") and r.random() < 0.4)
    ) and any(g.kind in ("swa", "mamba") for g in cfg.groups):
        sbs = _sched_block_size(cfg)
        cfg.retention_interval = r.choice([0, sbs, 2 * sbs, 4 * sbs])
    if profile == "knobs" or r.random() < 0.25:
        _random_knobs(r, cfg)
    if profile == "connector" or r.random() < 0.15:
        cfg.connector = r.choice(["sync", "async"])
        cfg.load_failures = cfg.connector == "async" and r.random() < 0.3
    if profile == "mm":
        cfg.mm = True
        cfg.groups = [Group("full", 16)] + [
            dataclasses.replace(g, block_size=16, window=max(16, g.window // 4))
            for g in cfg.groups
            if g.kind == "swa"
        ][:1]
        cfg.hash_block_size = None
        cfg.mamba_cache_mode = "align"
        cfg.shared_ckpt = False
    num_steps = r.choice([80, 160, 320])
    reqs = _random_requests(r, seed, profile, cfg, num_steps)
    aborts = []
    for req in reqs:
        if r.random() < 0.08:
            aborts.append([req.step + r.randrange(0, 12), req.rid])
    aborts.sort(key=lambda a: (a[0], a[1]))
    events = []
    if profile == "knobs" or r.random() < 0.15:
        for _ in range(r.choice([1, 2, 4])):
            kind = r.choice(
                [
                    "reset",
                    "reset_running",
                    "pause_new",
                    "pause_all",
                    "unpause",
                    "unpause",
                ]
                + (["reset_encoder"] if cfg.mm else [])
            )
            events.append([r.randrange(1, num_steps), kind])
        events.sort()
    return Scenario(seed, profile, cfg, reqs, aborts, num_steps, events)


def _random_knobs(r: random.Random, cfg: Config) -> None:
    if r.random() < 0.3:
        cfg.max_num_active_seqs = r.choice([1, 2, max(cfg.max_num_seqs // 2, 1)])
    if r.random() < 0.3:
        cfg.max_num_scheduled_tokens = r.choice(
            [max(cfg.max_num_batched_tokens // 2, 1), 32, 100]
        )
    if r.random() < 0.2:
        cfg.chunked_prefill = False
    cfg.lpt_adaptive = cfg.long_prefill_token_threshold > 0 and r.random() < 0.5
    cfg.reserve_full_isl = r.random() < 0.6
    cfg.watermark = r.choice([0.0, 0.0, 0.01, 0.1])
    if r.random() < 0.3:
        cfg.admission_window = r.choice([1, 4, 16])
        cfg.admission_threshold = r.choice([0.0, 0.5, 1.0])
    if cfg.connector == "async" or r.random() < 0.2:
        cfg.inflight_kv_loads = r.choice([None, 1, 2])
        cfg.async_loads_per_step = r.choice([None, 1])
    cfg.throttle_every = r.choice([0, 0, 2, 3])
    if cfg.num_spec_tokens and r.random() < 0.4:
        cfg.dynamic_sd = True
    if cfg.num_spec_tokens:
        cfg.spec_metrics = r.choice(["none", "summary", "detailed"])
    cfg.include_finished_set = r.random() < 0.3
    cfg.pp = r.choice([1, 1, 2])
    cfg.max_model_len = r.choice([cfg.max_model_len, 512, 1024])


def _random_requests(
    r: random.Random, seed: int, profile: str, cfg: Config, num_steps: int
) -> list[Req]:
    reqs: list[Req] = []
    sbs = _sched_block_size(cfg)
    n_pools = r.choice([1, 2, 4])

    def new(step: int, segments, **kw) -> Req:
        req = Req(rid=f"r{len(reqs)}", step=step, segments=segments, **kw)
        reqs.append(req)
        return req

    def prompt_segments() -> list[list[Any]]:
        segs: list[list[Any]] = []
        if r.random() < 0.75:
            plen = r.choice(
                [sbs, 2 * sbs, 3 * sbs + 1, r.randrange(1, 900), r.randrange(1, 64)]
            )
            segs.append(["p", r.randrange(n_pools), plen])
        if r.random() < 0.8 or not segs:
            segs.append(["u", 0, r.choice([1, 7, sbs - 1, sbs, r.randrange(1, 400)])])
        return segs

    def sampling() -> dict[str, Any]:
        ignore_eos = r.random() < 0.6
        return dict(
            max_tokens=r.choice([1, 2, 5, 16, 40, 100]),
            stop_token_ids=[r.randrange(1, 64)] if r.random() < 0.25 else None,
            ignore_eos=ignore_eos,
            min_tokens=r.choice([0, 0, 3]),
            priority=r.randrange(0, 3),
        )

    num = r.choice([4, 8, 16, 32])
    for _ in range(num):
        step = r.randrange(0, max(num_steps // 3, 1))
        if profile == "burst" or r.random() < 0.15:
            # n > 1 fan-out: identical prompts in one step.
            segs = [["p", r.randrange(n_pools), r.randrange(1, 600)]]
            kw = sampling()
            for _ in range(r.choice([2, 3, 4, 8])):
                new(step, [list(s) for s in segs], **kw)
            continue
        if (profile == "multiturn" or r.random() < 0.2) and reqs:
            prev = r.choice(reqs)
            if prev.max_tokens >= 2 and not prev.mm:
                n_out = r.randrange(1, prev.max_tokens + 1)
                segs = [list(s) for s in prev.segments] + [["o", prev.rid, n_out]]
                if r.random() < 0.8:
                    segs.append(["u", 1, r.randrange(1, 200)])
                kw = sampling()
                req = new(max(step, prev.step + r.randrange(5, 60)), segs, **kw)
                req.cache_salt = prev.cache_salt
                continue
        req = new(step, prompt_segments(), **sampling())
        if profile == "salt" or r.random() < 0.1:
            req.cache_salt = r.choice(["a", "b", None])
        if cfg.mm and r.random() < 0.7:
            req.mm = _random_mm(r, req, seed)
    reqs.sort(key=lambda q: (q.step, int(q.rid[1:])))
    return reqs


def _random_mm(r: random.Random, req: Req, seed: int) -> list[list[Any]]:
    total = sum(n for _, _, n in req.segments)
    items: list[list[Any]] = []
    pos = r.randrange(0, 40)
    for _ in range(r.choice([1, 1, 2, 3])):
        length = r.choice([16, 64, 144, 576])
        if pos + length > total:
            req.segments.append(["u", 9 + len(items), pos + length - total + 1])
            total = pos + length + 1
        items.append([pos, length, f"img{r.randrange(6)}-{length}"])
        pos += length + r.randrange(0, 50)
    return items


def _sched_block_size(cfg: Config) -> int:
    return math.lcm(*(g.block_size for g in cfg.groups))


# --------------------------------------------------------------------------
# Her edge cases
# --------------------------------------------------------------------------

EDGE_CASES = (
    "same_step_hits",  # vllm#70473 / #70043: same-step hits on SWA/conv state
    "superseded_mamba",  # vllm#69626: superseded Mamba prefix-cache states
    "swa_decode_resume",  # decode-written windows reused by the next turn
    "equal_spec_groups",  # per-pass KV coordinator: many groups, equal specs
    "same_step_cow",  # vllm#69899: same-step partial-block (CoW) hits
    "connector_mamba",  # vllm#58901: connector-loaded Mamba state
)


def edge_scenario(seed: int) -> Scenario:
    case = EDGE_CASES[seed % len(EDGE_CASES)]
    r = _rng("edge", seed, case)
    bs = r.choice([16, 32])
    swa = Group("swa", bs, window=r.choice([bs, 2 * bs, bs + bs // 2]))
    mamba = Group("mamba", bs)
    cfg = Config(
        groups=[Group("full", bs), swa],
        num_blocks=r.choice([32, 64, 512]),
        max_num_seqs=r.choice([4, 16]),
        max_num_batched_tokens=r.choice([128, 512, 2048]),
        num_spec_tokens=r.choice([0, 0, 2]),
        async_sched=r.random() < 0.3,
        kv_events=r.random() < 0.5,
        accept_rate=0.6,
    )
    reqs: list[Req] = []

    def new(step, segments, **kw) -> Req:
        req = Req(rid=f"r{len(reqs)}", step=step, segments=segments, **kw)
        reqs.append(req)
        return req

    if case == "same_step_hits":
        cfg.groups = r.choice(
            [
                [Group("full", bs), swa],
                [swa],
                [Group("full", bs), mamba],
                [Group("full", bs), swa, mamba],
            ]
        )
        for burst in range(r.choice([1, 2, 3])):
            step = burst * r.randrange(1, 20)
            plen = r.choice([bs, 2 * bs, 3 * bs, 2 * bs + 5, r.randrange(1, 300)])
            for _ in range(r.choice([2, 3, 5])):
                new(step, [["p", burst % 2, plen]], max_tokens=r.choice([1, 8, 32]))
    elif case == "superseded_mamba":
        cfg.groups = [Group("full", bs), mamba]
        cfg.num_blocks = r.choice([24, 40, 64])
        base = r.choice([2 * bs, 3 * bs + 3, 5 * bs])
        prev = new(0, [["p", 0, base]], max_tokens=r.choice([bs, 2 * bs + 3]))
        step = 0
        for turn in range(r.choice([2, 3, 4])):
            step += r.randrange(10, 50)
            segs = [list(s) for s in prev.segments]
            segs += [["o", prev.rid, prev.max_tokens], ["u", turn, r.randrange(1, 40)]]
            prev = new(step, segs, max_tokens=r.choice([bs, 2 * bs + 3]))
        for _ in range(r.choice([2, 6])):
            new(
                r.randrange(0, step + 1),
                [["u", 0, r.randrange(bs, 6 * bs)]],
                max_tokens=r.choice([4, 40]),
            )
    elif case == "swa_decode_resume":
        cfg.groups = r.choice([[Group("full", bs), swa], [swa]])
        cfg.retention_interval = r.choice([None, 0, bs, 4 * bs])
        prev = new(
            0,
            [["p", 0, r.choice([bs, 3 * bs + 1, 70])]],
            max_tokens=r.choice([2 * bs, 3 * bs + 5]),
        )
        step = 0
        for turn in range(r.choice([1, 2, 3])):
            step += r.randrange(prev.max_tokens + 2, prev.max_tokens + 30)
            segs = [list(s) for s in prev.segments]
            segs += [["o", prev.rid, prev.max_tokens], ["u", turn, r.randrange(1, 50)]]
            prev = new(step, segs, max_tokens=r.choice([bs, 2 * bs + 1]))
    elif case == "equal_spec_groups":
        cfg.groups = r.choice(
            [
                [Group("full", bs)] * 3 + [swa, dataclasses.replace(swa)],
                [Group("full", bs), swa, Group("full", bs), swa],
                [swa, Group("swa", bs, window=swa.window + bs), Group("full", bs)],
            ]
        )
        cfg.groups = [dataclasses.replace(g) for g in cfg.groups]
        for i in range(r.choice([6, 12])):
            new(
                r.randrange(0, 30),
                [["p", i % 2, r.randrange(bs, 8 * bs)], ["u", 0, r.randrange(1, 60)]],
                max_tokens=r.choice([4, 20]),
            )
    elif case == "same_step_cow":
        cfg.groups = r.choice([[Group("full", bs)], [Group("full", bs), swa]])
        plen = 2 * bs + r.randrange(1, bs)
        step = r.randrange(0, 5)
        new(step, [["p", 0, plen]], max_tokens=r.choice([1, 16]))
        new(step, [["p", 0, plen - r.randrange(1, bs)]], max_tokens=8)
        new(step, [["p", 0, plen], ["u", 0, r.randrange(1, bs)]], max_tokens=8)
        new(step + 1, [["p", 0, plen]], max_tokens=4)
    else:  # connector_mamba
        cfg.groups = [Group("full", bs), mamba]
        cfg.connector = r.choice(["sync", "async"])
        cfg.load_failures = False
        cfg.num_blocks = r.choice([16, 24, 48])
        for i in range(r.choice([3, 6, 10])):
            new(
                r.randrange(0, 20),
                [["p", i % 2, r.randrange(bs, 6 * bs)], ["u", 0, r.randrange(1, 40)]],
                max_tokens=r.choice([2, 16, 48]),
            )
    reqs.sort(key=lambda q: (q.step, int(q.rid[1:])))
    aborts = []
    for req in reqs:
        if r.random() < 0.1:
            aborts.append([req.step + r.randrange(0, 6), req.rid])
    if any(g.kind == "mamba" for g in cfg.groups) and cfg.num_spec_tokens:
        for g in cfg.groups:
            if g.kind == "mamba":
                g.spec_blocks = math.ceil(cfg.num_spec_tokens / g.block_size)
    return Scenario(seed, f"seeds:{case}", cfg, reqs, aborts, r.choice([80, 160]))


# --------------------------------------------------------------------------
# Building the schedulers
# --------------------------------------------------------------------------


def make_kv_cache_config(cfg: Config):
    import torch

    from vllm.v1.kv_cache_interface import (
        ChunkedLocalAttentionSpec,
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
        MLAAttentionSpec,
        SlidingWindowMLASpec,
        SlidingWindowSpec,
    )

    def spec(g: Group):
        common = dict(
            block_size=g.block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
        if g.kind == "full":
            return FullAttentionSpec(**common)
        if g.kind == "mla":
            return MLAAttentionSpec(**common)
        if g.kind == "swa":
            return SlidingWindowSpec(
                **common, sliding_window=g.window, extra_retained_tokens=g.extra
            )
        if g.kind == "swa_mla":
            return SlidingWindowMLASpec(
                **common, sliding_window=g.window, bounded_replay=g.bounded_replay
            )
        if g.kind == "local":
            return ChunkedLocalAttentionSpec(**common, attention_chunk_size=g.chunk)
        if g.kind == "mamba":
            return MambaSpec(
                block_size=g.block_size,
                shapes=((1, 1),),
                dtypes=(torch.float32,),
                mamba_cache_mode=cfg.mamba_cache_mode,
                num_speculative_blocks=g.spec_blocks,
                num_prefill_checkpoint_blocks=g.ckpt_blocks,
                prefill_checkpoint_alignment=g.ckpt_align,
            )
        raise ValueError(g.kind)

    return KVCacheConfig(
        num_blocks=cfg.num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec([f"layer{i}"], spec(g)) for i, g in enumerate(cfg.groups)
        ],
        prefix_cache_retention_interval=cfg.retention_interval,
        hash_block_size=cfg.hash_block_size or _sched_block_size(cfg),
    )


def build_scheduler(scn: Scenario, scheduler_cls: type):
    import copy

    from tests.v1.core.utils import create_scheduler
    from vllm.config import KVEventsConfig, KVTransferConfig
    from vllm.v1.structured_output import StructuredOutputManager

    cfg = scn.config
    sbs = _sched_block_size(cfg)
    mnbt = max(cfg.max_num_batched_tokens, 1)
    if not cfg.chunked_prefill:
        mnbt = max(mnbt, cfg.max_model_len)
    dynamic_sd = None
    if cfg.dynamic_sd and cfg.num_spec_tokens:
        k = cfg.num_spec_tokens
        dynamic_sd = [(1, 2, k), (3, 8, max(k - 1, 1)), (9, 1024, 1)]
    base = create_scheduler(
        model=MM_MODEL if cfg.mm else TEXT_MODEL,
        block_size=sbs,
        num_blocks=cfg.num_blocks,
        enable_prefix_caching=cfg.enable_prefix_caching,
        max_num_seqs=cfg.max_num_seqs,
        max_num_active_seqs=cfg.max_num_active_seqs,
        max_num_batched_tokens=mnbt,
        enable_chunked_prefill=cfg.chunked_prefill,
        long_prefill_token_threshold=cfg.long_prefill_token_threshold,
        long_prefill_token_threshold_adaptive=cfg.lpt_adaptive,
        num_speculative_tokens=cfg.num_spec_tokens or None,
        num_speculative_tokens_per_batch_size=dynamic_sd,
        per_request_spec_decode_metrics=cfg.spec_metrics,
        cache_aware_admission_window=cfg.admission_window,
        cache_aware_admission_threshold=cfg.admission_threshold,
        scheduling_policy=cfg.policy,
        max_model_len=cfg.max_model_len,
        async_scheduling=cfg.async_sched,
    )
    vllm_config = copy.copy(base.vllm_config)
    if cfg.pp > 1:
        # The scheduler only reads the PP size (batch queue depth, decode
        # stagger); set it after validation, which wants that many GPUs.
        object.__setattr__(
            vllm_config.parallel_config, "pipeline_parallel_size", cfg.pp
        )
    sc = vllm_config.scheduler_config
    sc.scheduler_reserve_full_isl = cfg.reserve_full_isl
    sc.watermark = cfg.watermark
    if cfg.max_num_scheduled_tokens is not None:
        sc.max_num_scheduled_tokens = min(cfg.max_num_scheduled_tokens, mnbt)
    sc.max_num_inflight_kv_loads = cfg.inflight_kv_loads
    sc.max_async_kv_loads_per_step = cfg.async_loads_per_step
    vllm_config.cache_config.num_gpu_blocks = cfg.num_blocks
    vllm_config.cache_config.mamba_cache_mode = cfg.mamba_cache_mode
    vllm_config.cache_config.enable_mamba_shared_prefix_checkpoint = cfg.shared_ckpt
    if cfg.kv_events:
        vllm_config.kv_events_config = KVEventsConfig(
            enable_kv_cache_events=True, publisher="null"
        )
    if cfg.connector is not None:
        vllm_config.kv_transfer_config = KVTransferConfig(
            kv_connector=FuzzConnector.__name__,
            kv_connector_module_path=__name__,
            kv_role="kv_both",
            kv_connector_extra_config={
                "seed": scn.seed,
                "is_async": cfg.connector == "async",
            },
        )
    kv_cache_config = make_kv_cache_config(cfg)
    return scheduler_cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=sbs,
        hash_block_size=cfg.hash_block_size,
        log_stats=True,
        include_finished_set=cfg.include_finished_set,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )


class FuzzConnectorMetadata(KVConnectorMetadata):
    def __init__(self, records: list[Any]):
        self.records = records


class FuzzConnector(KVConnectorBase_V1, SupportsHMA):
    """External hits decided by a stable hash of the request state; records
    what it sees of the KV cache manager in its metadata."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        extra = self._kv_transfer_config.kv_connector_extra_config
        self.seed = extra["seed"]
        self.is_async = extra["is_async"]
        self.block_size = vllm_config.cache_config.block_size
        self.records: list[Any] = []

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        r = _rng(
            "conn",
            self.seed,
            request.request_id,
            num_computed_tokens,
            request.num_tokens,
        )
        if r.random() < 0.4:
            return 0, False
        avail = max(request.num_tokens - 1 - num_computed_tokens, 0)
        n = r.randrange(0, avail // self.block_size + 1) * self.block_size
        return n, self.is_async and n > 0

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.records.append(
            (
                "alloc",
                request.request_id,
                num_external_tokens,
                blocks.get_block_ids(),
                blocks.get_unhashed_block_ids_all_groups(),
            )
        )

    def build_connector_meta(self, scheduler_output):
        records, self.records = self.records, []
        return FuzzConnectorMetadata(records)

    def request_finished_all_groups(self, request, block_ids):
        self.records.append(("finished", request.request_id, block_ids))
        return False, None

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass


def make_request(scn: Scenario, req: Req, hasher: Callable):
    from vllm.multimodal.inputs import (
        MultiModalFeatureSpec,
        MultiModalKwargsItem,
        PlaceholderRange,
    )
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    sp = SamplingParams(
        max_tokens=req.max_tokens,
        stop_token_ids=req.stop_token_ids,
        ignore_eos=req.ignore_eos,
        min_tokens=min(req.min_tokens, req.max_tokens),
    )
    sp.update_from_generation_config({}, EOS)
    mm_features = [
        MultiModalFeatureSpec(
            data=MultiModalKwargsItem.dummy(),
            mm_position=PlaceholderRange(offset=off, length=n),
            identifier=ident,
            modality="image",
        )
        for off, n, ident in req.mm
    ] or None
    return Request(
        request_id=req.rid,
        prompt_token_ids=prompt_of(scn, req),
        sampling_params=sp,
        pooling_params=None,
        arrival_time=float(req.step * 1000 + int(req.rid[1:])),
        mm_features=mm_features,
        cache_salt=req.cache_salt,
        priority=req.priority,
        block_hasher=hasher,
    )


# --------------------------------------------------------------------------
# Fake model
# --------------------------------------------------------------------------


class FakeModel:
    """The model and worker of one scheduler: sampled tokens are a function
    of `(seed, request id, output index)`, so every request's output stream is
    fixed in advance (multi-turn prompts can contain it)."""

    def __init__(self, scn: Scenario):
        self.scn = scn
        self.produced: dict[str, int] = {}
        self.recv_reported: set[str] = set()

    def output(self, scheduler, so):
        from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
        from vllm.v1.request import RequestStatus

        cfg = self.scn.config
        req_ids = list(so.num_scheduled_tokens)
        sampled: list[list[int]] = []
        draft_ids, drafts = [], []
        for rid in req_ids:
            req = scheduler.requests[rid]
            if req.num_computed_tokens < req.num_tokens:
                sampled.append([])
                continue
            k = max(self.produced.get(rid, 0), req.num_output_tokens)
            r = _rng("acc", self.scn.seed, rid, k)
            n_spec = len(so.scheduled_spec_decode_tokens.get(rid, ()))
            n = 1
            while n <= n_spec and r.random() < cfg.accept_rate:
                n += 1
            toks = []
            for j in range(n):
                t = output_token(self.scn.seed, rid, k + j)
                if not req.sampling_params.ignore_eos and r.random() < 0.03:
                    t = EOS
                toks.append(t)
            self.produced[rid] = k + n
            sampled.append(toks)
            if cfg.num_spec_tokens:
                draft_ids.append(rid)
                drafts.append([r.randrange(1, 64) for _ in range(cfg.num_spec_tokens)])
        out = ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled)
        if cfg.connector == "async":
            recving = {
                rid
                for rid, q in scheduler.requests.items()
                if q.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            }
            self.recv_reported &= recving
            new = recving - self.recv_reported
            self.recv_reported |= new
            if new:
                invalid: set[int] = set()
                if cfg.load_failures and len(cfg.groups) == 1:
                    for rid in sorted(new):
                        fr = _rng("fail", self.scn.seed, rid)
                        if fr.random() < 0.3:
                            ids = scheduler.kv_cache_manager.get_block_ids(rid)[0]
                            if ids:
                                invalid.add(fr.choice(list(ids)))
                out.kv_connector_output = KVConnectorOutput(
                    finished_recving=new, invalid_block_ids=invalid
                )
        draft = DraftTokenIds(draft_ids, drafts) if draft_ids else None
        return out, draft


# --------------------------------------------------------------------------
# Lockstep driver
# --------------------------------------------------------------------------


@dataclasses.dataclass
class Result:
    ok: bool
    step: int = -1
    where: str = ""
    detail: str = ""

    @property
    def signature(self) -> str:
        """The diverging field without indices and values, for shrinking."""
        return re.sub(r"\[\d+\]", "[]", self.where)


def _norm(obj):
    from tests.v1.core.rust_core_diff import normalize

    return normalize(obj)


def _diff(a, b, path):
    from tests.v1.core.rust_core_diff import first_diff

    return first_diff(_norm(a), _norm(b), path)


def _split(d: str) -> tuple[str, str]:
    where, _, detail = d.partition(": ")
    return where, detail


def _call_both(call_ref, call_test):
    """Run both; if one raises, the other must raise the same type."""
    try:
        a = call_ref()
    except BaseException as e:  # noqa: BLE001 (PanicException is BaseException)
        if isinstance(e, (KeyboardInterrupt, _Timeout)):
            raise
        try:
            call_test()
        except BaseException as e2:  # noqa: BLE001
            if isinstance(e2, (KeyboardInterrupt, _Timeout)):
                raise
            if type(e2) is type(e):
                return None, None, ("both", f"{type(e).__name__}: {e}"[:300])
            return None, None, ("both", f"reference {e!r}, test {e2!r}"[:600])
        return None, None, ("raise", f"reference {e!r}, test did not")
    try:
        b = call_test()
    except BaseException as e2:  # noqa: BLE001
        if isinstance(e2, (KeyboardInterrupt, _Timeout)):
            raise
        return None, None, ("raise", f"test {e2!r}, reference did not")
    return a, b, None


def run_scenario(scn: Scenario, make_ref, make_test) -> Result:
    from vllm.utils.hashing import sha256, sha256_cbor
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import RequestStatus

    cfg = scn.config
    hash_fn = {"sha256": sha256, "sha256_cbor": sha256_cbor}[cfg.hash_fn]
    init_none_hash(hash_fn)
    hbs = cfg.hash_block_size or _sched_block_size(cfg)
    try:
        ref = make_ref(scn)
    except Exception as e:
        return Result(True, -1, "config", f"reference rejects: {e!r}")
    try:
        test = make_test(scn)
    except Exception as e:
        return Result(False, -1, "construct", f"test rejects, reference accepts: {e!r}")
    ref_hasher = get_request_block_hasher(hbs, hash_fn)
    test_hasher = get_request_block_hasher(hbs, hash_fn)
    events_ref: list[Any] = []
    events_test: list[Any] = []
    if cfg.kv_events:
        ref.kv_event_publisher.publish = lambda b: events_ref.append(b.events)
        test.kv_event_publisher.publish = lambda b: events_test.append(b.events)
    by_step: dict[int, list[Req]] = {}
    for req in scn.requests:
        # The frontend rejects prompts that leave no room to generate.
        if sum(n for _, _, n in req.segments) < cfg.max_model_len:
            by_step.setdefault(req.step, []).append(req)
    aborts: dict[int, list[str]] = {}
    for step, rid in scn.aborts:
        aborts.setdefault(step, []).append(rid)
    events: dict[int, list[str]] = {}
    for step, kind in scn.events:
        events.setdefault(step, []).append(kind)
    model_ref, model_test = FakeModel(scn), FakeModel(scn)
    pending: deque[Any] = deque()
    # Batches in flight, as EngineCore's batch queue (async scheduling, PP).
    depth = (
        ref.vllm_config.max_concurrent_batches if cfg.async_sched or cfg.pp > 1 else 1
    )
    cov = COVERAGE
    cov.clear()

    def fail(step, d) -> Result:
        where, detail = _split(d)
        return Result(False, step, where, detail)

    for step in range(scn.num_steps):
        for req in by_step.get(step, ()):
            ra, rb, raised = _call_both(
                functools.partial(ref.add_request, make_request(scn, req, ref_hasher)),
                functools.partial(
                    test.add_request, make_request(scn, req, test_hasher)
                ),
            )
            if raised and raised[0] == "raise":
                return Result(False, step, "add_request", raised[1])
        live = [rid for rid in aborts.get(step, ()) if rid in ref.requests]
        if live:
            a, b, raised = _call_both(
                functools.partial(
                    ref.finish_requests, live, RequestStatus.FINISHED_ABORTED
                ),
                functools.partial(
                    test.finish_requests, live, RequestStatus.FINISHED_ABORTED
                ),
            )
            if raised:
                return Result(raised[0] == "both", step, "finish_requests", raised[1])
            if d := _diff(a, b, "finish_requests"):
                return fail(step, d)
        for kind in events.get(step, ()):
            from vllm.v1.core.sched.interface import PauseState

            if kind in ("reset", "reset_running"):
                a, b, raised = _call_both(
                    functools.partial(ref.reset_prefix_cache, kind == "reset_running"),
                    functools.partial(test.reset_prefix_cache, kind == "reset_running"),
                )
            elif kind == "reset_encoder":
                a, b, raised = _call_both(
                    ref.reset_encoder_cache, test.reset_encoder_cache
                )
            else:
                state = {
                    "pause_new": PauseState.PAUSED_NEW,
                    "pause_all": PauseState.PAUSED_ALL,
                }.get(kind, PauseState.UNPAUSED)
                a, b, raised = _call_both(
                    functools.partial(ref.set_pause_state, state),
                    functools.partial(test.set_pause_state, state),
                )
            if raised:
                return Result(raised[0] == "both", step, kind, raised[1])
            if d := _diff(a, b, kind):
                return fail(step, d)
        throttle = bool(cfg.throttle_every) and step % cfg.throttle_every != 0
        so_ref, so_test, raised = _call_both(
            functools.partial(ref.schedule, throttle),
            functools.partial(test.schedule, throttle),
        )
        if raised:
            return Result(raised[0] == "both", step, "schedule", raised[1])
        if d := _diff(so_ref, so_test, "SchedulerOutput"):
            return fail(step, d)
        _count(cov, so_ref)
        out, draft = model_ref.output(ref, so_ref)
        out_t, draft_t = model_test.output(test, so_test)
        pending.append((step, so_ref, so_test, out, out_t, draft, draft_t))
        if len(pending) < depth:
            continue
        sched_step, so_r, so_t, out, out_t, draft, draft_t = pending.popleft()
        eco_ref, eco_test, raised = _call_both(
            functools.partial(ref.update_from_output, so_r, out),
            functools.partial(test.update_from_output, so_t, out_t),
        )
        if raised:
            return Result(raised[0] == "both", step, "update_from_output", raised[1])
        if d := _diff(eco_ref, eco_test, "EngineCoreOutputs"):
            return fail(step, d)
        if d := _diff(events_ref, events_test, "KVEvents"):
            return fail(step, d)
        if d := _diff(_cache_stats(eco_ref), _cache_stats(eco_test), "SchedulerStats"):
            return fail(step, d)
        if draft is not None and not cfg.async_sched:
            ref.update_draft_token_ids(draft)
            test.update_draft_token_ids(draft_t)
        a = (
            ref.get_kv_cache_usage(),
            ref.get_request_counts(),
            ref.get_num_unfinished_requests(),
            ref.has_finished_requests(),
        )
        b = (
            test.get_kv_cache_usage(),
            test.get_request_counts(),
            test.get_num_unfinished_requests(),
            test.has_finished_requests(),
        )
        if a != b:
            return Result(False, step, "usage/counts", f"{a} != {b}")
        ids_ref = {rid: _block_ids(ref, rid) for rid in sorted(ref.requests)}
        ids_test = {rid: _block_ids(test, rid) for rid in sorted(ref.requests)}
        if d := _diff(ids_ref, ids_test, "block_ids"):
            return fail(step, d)
    return Result(True)


COVERAGE: dict[str, int] = {}


def _count(cov: dict[str, int], so) -> None:
    """What the reference scheduler did this step (campaign coverage)."""
    n = sum(so.num_scheduled_tokens.values())
    cov["steps"] = cov.get("steps", 0) + (n > 0)
    cov["tokens"] = cov.get("tokens", 0) + n
    cov["preempted"] = cov.get("preempted", 0) + len(so.preempted_req_ids or ())
    cov["new"] = cov.get("new", 0) + len(so.scheduled_new_reqs)
    cov["hit_reqs"] = cov.get("hit_reqs", 0) + sum(
        r.num_computed_tokens > 0 for r in so.scheduled_new_reqs
    )
    cov["hit_tokens"] = cov.get("hit_tokens", 0) + sum(
        r.num_computed_tokens for r in so.scheduled_new_reqs
    )
    cov["spec_tokens"] = cov.get("spec_tokens", 0) + sum(
        len(v) for v in so.scheduled_spec_decode_tokens.values()
    )
    cov["encoder_inputs"] = cov.get("encoder_inputs", 0) + sum(
        len(v) for v in so.scheduled_encoder_inputs.values()
    )
    cov["finished"] = cov.get("finished", 0) + len(so.finished_req_ids)
    cov["max_batch"] = max(cov.get("max_batch", 0), len(so.num_scheduled_tokens))


def _block_ids(scheduler, rid):
    try:
        return [list(g) for g in scheduler.kv_cache_manager.get_block_ids(rid)]
    except Exception as e:  # finished or never allocated
        return type(e).__name__


_STATS_SKIP = {"iteration_details", "cudagraph_stats", "perf_stats", "timestamp"}


def _cache_stats(eco: dict[int, Any]) -> Any:
    """Every `SchedulerStats` field except timing ones (the seed fuzzer
    compares only KV usage and the prefix cache stats)."""
    out = []
    for o in eco.values():
        if o.scheduler_stats is None:
            continue
        d = _norm(o.scheduler_stats)
        if isinstance(d, dict):
            d = {k: v for k, v in d.items() if k not in _STATS_SKIP}
        out.append(d)
    return out


# --------------------------------------------------------------------------
# Shrinking
# --------------------------------------------------------------------------


def _without_requests(scn: Scenario, drop: set[str]) -> Scenario:
    """Drop requests (and the multi-turn segments that quote their output)."""
    reqs = []
    for q in scn.requests:
        if q.rid in drop:
            continue
        segs = [s for s in q.segments if not (s[0] == "o" and s[1] in drop)]
        if not segs:
            continue
        reqs.append(dataclasses.replace(q, segments=segs))
    aborts = [a for a in scn.aborts if a[1] not in drop]
    return dataclasses.replace(scn, requests=reqs, aborts=aborts)


def shrink(
    scn: Scenario,
    check: Callable[[Scenario], Result],
    budget: int = 600,
    log: Callable[[str], None] = lambda s: None,
) -> tuple[Scenario, Result]:
    first = check(scn)
    assert not first.ok
    sig = first.signature
    runs = 1
    best, best_res = scn, first

    def try_(cand: Scenario) -> bool:
        nonlocal runs, best, best_res
        if runs >= budget:
            return False
        runs += 1
        res = check(cand)
        if not res.ok and res.signature == sig:
            best, best_res = cand, res
            return True
        return False

    # Steps past the divergence are irrelevant.
    try_(
        dataclasses.replace(
            best, num_steps=best_res.step + 1 + int(best.config.async_sched)
        )
    )
    progress = True
    while progress and runs < budget:
        progress = False
        # ddmin over requests.
        n = 2
        while len(best.requests) > 1 and runs < budget:
            rids = [q.rid for q in best.requests]
            chunk = math.ceil(len(rids) / n)
            removed = False
            for i in range(0, len(rids), chunk):
                drop = set(rids[i : i + chunk])
                if try_(_without_requests(best, drop)):
                    n = max(n - 1, 2)
                    removed = progress = True
                    break
            if not removed:
                if chunk == 1:
                    break
                n = min(n * 2, len(rids))
        for e in list(best.events):
            if try_(
                dataclasses.replace(best, events=[x for x in best.events if x != e])
            ):
                progress = True
        # Aborts.
        for a in list(best.aborts):
            if try_(
                dataclasses.replace(best, aborts=[x for x in best.aborts if x != a])
            ):
                progress = True
        # Per request.
        for i in range(len(best.requests)):
            for mut in _request_mutations(best.requests[i]):
                reqs = list(best.requests)
                if i >= len(reqs):
                    break
                reqs[i] = mut
                if try_(dataclasses.replace(best, requests=reqs)):
                    progress = True
        # Config.
        for mut in _config_mutations(best.config):
            if try_(dataclasses.replace(best, config=mut)):
                progress = True
        if try_(
            dataclasses.replace(
                best, num_steps=best_res.step + 1 + int(best.config.async_sched)
            )
        ):
            progress = True
    log(f"shrink: {runs} runs, {len(scn.requests)} -> {len(best.requests)} requests")
    return best, best_res


def _request_mutations(q: Req):
    if q.max_tokens > 1:
        yield dataclasses.replace(q, max_tokens=1)
        yield dataclasses.replace(q, max_tokens=max(q.max_tokens // 2, 1))
    if q.stop_token_ids:
        yield dataclasses.replace(q, stop_token_ids=None)
    if not q.ignore_eos:
        yield dataclasses.replace(q, ignore_eos=True)
    if q.min_tokens:
        yield dataclasses.replace(q, min_tokens=0)
    if q.priority:
        yield dataclasses.replace(q, priority=0)
    if q.cache_salt is not None:
        yield dataclasses.replace(q, cache_salt=None)
    for j in range(len(q.mm)):
        yield dataclasses.replace(q, mm=q.mm[:j] + q.mm[j + 1 :])
    if q.step:
        yield dataclasses.replace(q, step=0)
        yield dataclasses.replace(q, step=q.step // 2)
    for j, (_, _, n) in enumerate(q.segments):
        if len(q.segments) > 1:
            yield dataclasses.replace(q, segments=q.segments[:j] + q.segments[j + 1 :])
        for m in (1, n // 2, n - 1):
            if 0 < m < n:
                segs = [list(s) for s in q.segments]
                segs[j][2] = m
                if q.mm and sum(s[2] for s in segs) < max(
                    off + length for off, length, _ in q.mm
                ):
                    continue
                yield dataclasses.replace(q, segments=segs)


def _config_mutations(c: Config):
    rep = dataclasses.replace
    defaults = Config(groups=[], num_blocks=0)
    for knob in (
        "max_num_active_seqs",
        "max_num_scheduled_tokens",
        "chunked_prefill",
        "lpt_adaptive",
        "reserve_full_isl",
        "watermark",
        "admission_window",
        "inflight_kv_loads",
        "async_loads_per_step",
        "throttle_every",
        "dynamic_sd",
        "spec_metrics",
        "include_finished_set",
        "max_model_len",
        "pp",
    ):
        if getattr(c, knob) != getattr(defaults, knob):
            yield rep(c, **{knob: getattr(defaults, knob)})
    if c.async_sched:
        yield rep(c, async_sched=False)
    if c.kv_events:
        yield rep(c, kv_events=False)
    if c.num_spec_tokens:
        yield rep(
            c, num_spec_tokens=0, groups=[rep(g, spec_blocks=0) for g in c.groups]
        )
    if c.connector:
        yield rep(c, connector=None, load_failures=False)
    if c.load_failures:
        yield rep(c, load_failures=False)
    if c.policy != "fcfs":
        yield rep(c, policy="fcfs")
    if c.long_prefill_token_threshold:
        yield rep(c, long_prefill_token_threshold=0)
    if c.retention_interval is not None:
        yield rep(c, retention_interval=None)
    if c.shared_ckpt:
        yield rep(c, shared_ckpt=False)
    if c.hash_fn != "sha256":
        yield rep(c, hash_fn="sha256")
    if c.max_num_batched_tokens < 4096:
        yield rep(c, max_num_batched_tokens=4096)
    if c.max_num_seqs < 64:
        yield rep(c, max_num_seqs=64)
    if c.num_blocks < 4096:
        yield rep(c, num_blocks=4096)
    if len(c.groups) > 1:
        for j in range(len(c.groups)):
            groups = c.groups[:j] + c.groups[j + 1 :]
            yield rep(c, groups=groups)
    if not c.enable_prefix_caching and not any(g.kind == "mamba" for g in c.groups):
        pass
    elif c.enable_prefix_caching:
        yield rep(
            c,
            enable_prefix_caching=False,
            mamba_cache_mode="none"
            if any(g.kind == "mamba" for g in c.groups)
            else c.mamba_cache_mode,
        )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


MUTATIONS = ("evict_order", "swa_window", "mamba_split")


def _mutate(scheduler, name: str) -> None:
    """Inject a bug into one Python scheduler instance (harness self-test)."""
    if name == "evict_order":
        # Evict the second-oldest free block when the oldest one is cached.
        q = scheduler.kv_cache_manager.block_pool.free_block_queue
        orig = q.popleft

        def popleft():
            head = q.fake_free_list_head.next_free_block
            nxt = head.next_free_block if head is not None else None
            if (
                head is not None
                and head.block_hash is not None
                and nxt is not None
                and nxt is not q.fake_free_list_tail
            ):
                q.remove(nxt)
                return nxt
            return orig()

        q.popleft = popleft
        q.popleft_n = lambda n: [popleft() for _ in range(n)]
    elif name == "mamba_split":
        orig = scheduler._mamba_block_aligned_split

        def split(*a, **kw):
            n = orig(*a, **kw)
            return n - 1 if n > scheduler.block_size + 1 else n

        scheduler._mamba_block_aligned_split = split


def _schedulers(mode: str, async_sched: bool):
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler

    ref_cls = AsyncScheduler if async_sched else Scheduler
    if mode == "py-py" or mode.startswith("py-mut:"):
        return ref_cls, ref_cls
    from vllm.v1.core.sched.rust_scheduler import RustAsyncScheduler, RustScheduler

    return ref_cls, RustAsyncScheduler if async_sched else RustScheduler


def check_fn(mode: str) -> Callable[[Scenario], Result]:
    def check(scn: Scenario) -> Result:
        ref_cls, test_cls = _schedulers(mode, scn.config.async_sched)
        mutation = mode.split(":", 1)[1] if mode.startswith("py-mut:") else None

        def make_test(s: Scenario):
            if mutation == "swa_window":
                c = s.config
                s = dataclasses.replace(
                    s,
                    config=dataclasses.replace(
                        c,
                        groups=[
                            dataclasses.replace(g, window=g.window + 1)
                            if g.kind == "swa"
                            else g
                            for g in c.groups
                        ],
                    ),
                )
            sched = build_scheduler(s, test_cls)
            if mutation is not None:
                _mutate(sched, mutation)
            return sched

        try:
            return run_scenario(scn, lambda s: build_scheduler(s, ref_cls), make_test)
        except Exception:
            return Result(False, -1, "harness", traceback.format_exc(limit=8))

    return check


class _Timeout(BaseException):
    pass


def _with_timeout(check: Callable[[Scenario], Result], secs: int):
    import signal

    def handler(signum, frame):
        raise _Timeout()

    def run(scn: Scenario) -> Result:
        old = signal.signal(signal.SIGALRM, handler)
        signal.alarm(secs)
        try:
            return check(scn)
        except _Timeout:
            return Result(False, -1, "timeout", f"no result in {secs}s")
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)

    return run


def _job(args: tuple) -> dict[str, Any]:
    seed, profile, mode, do_shrink, out = args
    with contextlib.redirect_stdout(sys.stderr):
        scn = random_scenario(seed, profile)
        check = _with_timeout(check_fn(mode), 120)
        t0 = time.time()
        res = check(scn)
        rec = dict(
            seed=seed,
            profile=scn.profile,
            ok=res.ok,
            step=res.step,
            where=res.where,
            detail=res.detail[:2000],
            secs=round(time.time() - t0, 2),
            n_req=len(scn.requests),
            groups=[g.kind for g in scn.config.groups],
            cov=dict(COVERAGE),
        )
        if res.ok or res.where in ("harness", "timeout"):
            return rec
        base = None
        if out:
            os.makedirs(out, exist_ok=True)
            base = os.path.join(out, f"{scn.profile.replace(':', '_')}_{seed}")
            with open(base + ".json", "w") as f:
                json.dump(
                    dict(scenario=scn.to_json(), result=dataclasses.asdict(res)),
                    f,
                    indent=1,
                )
        if do_shrink:
            small, sres = shrink(scn, check)
            rec["min_requests"] = len(small.requests)
            rec["min_step"] = sres.step
            rec["min_where"] = sres.where
            rec["min_detail"] = sres.detail[:600]
            if base is None:
                rec["min_scenario"] = small.to_json()
            else:
                with open(base + ".min.json", "w") as f:
                    json.dump(
                        dict(scenario=small.to_json(), result=dataclasses.asdict(sres)),
                        f,
                        indent=1,
                    )
        return rec


def _warm_hf_cache(profile: str) -> None:
    """Fetch the model files once and keep the workers offline: every
    scenario builds two configs, and per-scenario Hub lookups get rate
    limited (HTTP 429) over a long campaign."""
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        return
    from tests.v1.core.utils import create_scheduler

    models = [TEXT_MODEL] + ([MM_MODEL] if profile in ("all", "mm") else [])
    for model in models:
        create_scheduler(model=model, max_model_len=4096)
    os.environ["HF_HUB_OFFLINE"] = "1"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="0-50")
    p.add_argument("--profile", default="all", choices=PROFILES + ("all",))
    p.add_argument(
        "--mode",
        default="rust-sched",
        choices=["py-py", "rust-sched"] + [f"py-mut:{m}" for m in MUTATIONS],
    )
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--shrink", action="store_true")
    p.add_argument("--out", default="")
    p.add_argument("--replay", default="")
    p.add_argument("--log", default="")
    args = p.parse_args()

    if args.replay:
        with open(args.replay) as f:
            scn = Scenario.from_json(json.load(f)["scenario"])
        res = check_fn(args.mode)(scn)
        print(json.dumps(dataclasses.asdict(res), indent=1))
        sys.exit(0 if res.ok else 1)

    from tests.v1.core.rust_core_diff import _parse_seeds

    jobs = [
        (s, args.profile, args.mode, args.shrink, args.out)
        for s in _parse_seeds(args.seeds)
    ]
    if args.jobs > 1:
        _warm_hf_cache(args.profile)
    failures = 0
    with contextlib.ExitStack() as stack:
        log = stack.enter_context(open(args.log, "a")) if args.log else None
        if args.jobs > 1:
            import multiprocessing as mp

            # `multiprocessing.Pool` respawns retired workers reliably
            # (`ProcessPoolExecutor(max_tasks_per_child=...)` can hang once
            # every worker has retired).
            pool = stack.enter_context(
                mp.get_context("spawn").Pool(args.jobs, maxtasksperchild=100)
            )
            results = pool.imap_unordered(_job, jobs, chunksize=1)
        else:
            results = map(_job, jobs)
        for rec in results:
            failures += not rec["ok"]
            line = json.dumps(rec)
            print(line, flush=True)
            if log:
                log.write(line + "\n")
                log.flush()
    print(f"{failures} failures / {len(jobs)}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
