# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-invariance conformance suite for Muse Spark Open (tiny 4-layer config).

Real Muse Spark Open (`meta-models/Muse-Spark-Open-816B-A42B`, 62 layers,
816B/42B MoE, ~1.64 TB BF16 / ~533 GB NVFP4) cannot run on a single GPU. This
suite generates a deterministic 4-layer `MuseSparkConfig` checkpoint (and
matching 2-layer `MuseSparkDSparkConfig` draft checkpoint) on the fly with zero
network downloads, preserving every dimension-gated production kernel:

- 4-layer 3:1 hybrid cycle (3 SWA + RoPE layers, 1 full-attention NoPE layer)
- `head_dim=64`, `128 Q / 16 KV` (8:1 GQA), weightless QK-norm, per-head O-norm
  and sigmoid O-gate
- `hidden_size=8192`, `moe_hidden_size=4096`, `num_local_experts=256`,
  `num_experts_per_tok=8`, `moe_intermediate_size=256`, `num_shared_experts=0`
- FP32 norm-preserving gated residual stream, `post_expert_norm`, and
  `final_logit_softcapping=20.0`

Every module-scoped engine fixture sets `VLLM_BATCH_INVARIANT=1` before engine
construction and verifies via `collective_rpc` that the worker activated BI
mode, disabled TF32, and bound the intended attention and MoE backends —
failing loudly otherwise.
"""

from __future__ import annotations

import contextlib
import math
import os
import random
from pathlib import Path
from typing import Any

import pytest
import torch

import vllm.envs as envs
from tests.v1.determinism.muse_spark_tiny import (
    TINY_VOCAB_SIZE,
    TinyMuseSparkSpec,
    assert_engine_bi_state,
    build_tiny_dspark_config,
    build_tiny_muse_spark_config,
    engine_bi_state,
    save_tiny_dspark_checkpoint,
    save_tiny_muse_spark_checkpoint,
)
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.platforms import current_platform

IS_CUDA = current_platform.is_cuda()
IS_HOPPER = IS_CUDA and current_platform.is_device_capability(90)
IS_BLACKWELL = IS_CUDA and current_platform.is_device_capability_family(100)
SUPPORTS_FP8 = IS_CUDA and current_platform.has_device_capability(89)
SUPPORTS_NVFP4 = IS_HOPPER or IS_BLACKWELL

skip_unsupported = pytest.mark.skipif(
    not (IS_CUDA and current_platform.has_device_capability(80)),
    reason="Muse Spark NVIDIA batch-invariance tests require CUDA SM80+",
)

# Defined directly (independent of VLLM_TEST_MODEL in tests/v1/determinism/utils.py).
MUSE_ATTN_BACKENDS = (
    ["FLASH_ATTN", "TRITON_ATTN"]
    if (IS_CUDA and current_platform.has_device_capability(80))
    else []
)

MAX_MODEL_LEN = 2048
# 8192-token budget so BS=64 (~9,700 tokens) crosses 128/256/1024/2048/8192 on
# step 0 and deterministically runs a mixed prefill+decode step on step 1.
WHOLE_PREFILL_BUDGET = 8192
# Prime budget (not a multiple of block_size=16 or KV tile=64/128) so chunk
# boundaries are misaligned and split every >197-token prompt.
CHUNKED_PREFILL_BUDGET = 197
MAX_NUM_SEQS = 64
MAX_TOKENS = 16
PROMPT_LOGPROB_TAIL = 16
# Exceeds TINY_SLIDING_WINDOW (256) so SWA eviction & tail retention exercise.
PREFIX_TOKENS = 512
SUFFIX_TOKENS = 192
# Avoid special tokens at the start/end of TINY_VOCAB_SIZE (0..2, V-5..V-1).
TOKEN_LO = 16
TOKEN_HI = TINY_VOCAB_SIZE - 32


class BatchInvarianceMismatch(AssertionError):
    """Token IDs or float32 logprobs differed bitwise under BI."""


class BatchInvarianceBackendError(AssertionError):
    """Engine started under BI with a non-BI MoE backend."""


class NVFP4BIStartupFailure(AssertionError):
    """NVFP4 engine failed at startup under VLLM_BATCH_INVARIANT=1."""


class Float32PrecisionStartupFailure(AssertionError):
    """Engine failed at startup under VLLM_FLOAT32_MATMUL_PRECISION=high + BI."""


# ---------------------------------------------------------------------------
# Trace extraction & bitwise comparison
# ---------------------------------------------------------------------------


def _trace(
    out, *, expect_prompt_logprobs: bool = False
) -> list[tuple[int, int, float]]:
    """Return `(position, token_id, logprob)` for scored prompt rows + decodes."""
    rows: list[tuple[int, int, float]] = []
    if expect_prompt_logprobs:
        assert out.prompt_logprobs is not None, (
            "prompt_logprobs missing from RequestOutput"
        )
    if out.prompt_logprobs is not None:
        scored = 0
        for i, (tid, lps) in enumerate(zip(out.prompt_token_ids, out.prompt_logprobs)):
            if lps is not None:
                lp = lps[tid].logprob
                assert math.isfinite(lp), f"non-finite prompt logprob at pos {i}: {lp}"
                rows.append((i, int(tid), float(lp)))
                scored += 1
        if expect_prompt_logprobs:
            assert scored > 0, "expected at least one scored prompt logprob row"
    gen = out.outputs[0]
    start = len(out.prompt_token_ids)
    assert gen.logprobs is not None, "decode logprobs missing from RequestOutput"
    for i, (tid, lps) in enumerate(zip(gen.token_ids, gen.logprobs)):
        lp = lps[tid].logprob
        assert math.isfinite(lp), f"non-finite decode logprob at step {i}: {lp}"
        rows.append((start + i, int(tid), float(lp)))
    return rows


def _compare_traces(
    label: str,
    ref: list[tuple[int, int, float]],
    got: list[tuple[int, int, float]],
) -> tuple[bool, str]:
    """Compare two `(pos, token_id, logprob)` traces bit-for-bit (`int32` bits)."""
    assert [r[0] for r in ref] == [r[0] for r in got], (
        f"{label}: trace positions differ ({len(ref)} vs {len(got)})"
    )
    same_tok = [a[1] == b[1] for a, b in zip(ref, got)]
    prefix_match = same_tok.index(False) if False in same_tok else len(ref)
    lp_ref = torch.tensor([r[2] for r in ref[:prefix_match]], dtype=torch.float32)
    lp_got = torch.tensor([r[2] for r in got[:prefix_match]], dtype=torch.float32)
    differ = (
        (lp_ref.view(torch.int32) != lp_got.view(torch.int32))
        .nonzero()
        .flatten()
        .tolist()
    )
    max_delta = (lp_ref - lp_got).abs().max().item() if prefix_match else 0.0
    equal = prefix_match == len(ref) and not differ
    line = (
        f"[muse-bi] {label} rows={len(ref)} "
        f"result={'equal' if equal else 'differs'} "
        f"logprobs_differ={len(differ)}/{prefix_match} "
        f"first_lp_pos={ref[differ[0]][0] if differ else None} "
        f"first_tok_pos={ref[prefix_match][0] if prefix_match < len(ref) else None} "
        f"max_abs_dlogprob={max_delta:.3e}"
    )
    return equal, line


def _rand_token_ids(rng: random.Random, length: int) -> list[int]:
    return [rng.randint(TOKEN_LO, TOKEN_HI) for _ in range(length)]


def _spec_decode_num_drafts(llm: LLM) -> float:
    """Read cumulative `vllm:spec_decode_num_drafts` counter from metrics."""
    total = 0.0
    for metric in llm.get_metrics():
        if metric.name == "vllm:spec_decode_num_drafts":
            total += float(getattr(metric, "value", 0.0))
    return total


def _build_llm(
    model_dir: Path,
    *,
    backend: str,
    fa_version: int | None,
    chunked: bool,
    max_num_seqs: int = MAX_NUM_SEQS,
    precision: str = "bf16",
    moe_backend: str = "auto",
    enable_expert_parallel: bool = False,
    enable_prefix_caching: bool = True,
    disable_log_stats: bool = True,
    speculative_config: dict[str, Any] | None = None,
) -> LLM:
    attention_config: dict[str, Any] = {"backend": backend}
    if fa_version is not None:
        attention_config["flash_attn_version"] = fa_version
    kwargs: dict[str, Any] = {
        "model": str(model_dir),
        "dtype": "bfloat16",
        "language_model_only": True,
        "skip_tokenizer_init": True,
        "max_model_len": MAX_MODEL_LEN,
        "max_num_seqs": max_num_seqs,
        "enable_prefix_caching": enable_prefix_caching,
        "enable_chunked_prefill": chunked,
        "max_num_batched_tokens": (
            CHUNKED_PREFILL_BUDGET if chunked else WHOLE_PREFILL_BUDGET
        ),
        "gpu_memory_utilization": float(
            os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.55")
        ),
        "attention_config": attention_config,
        "moe_backend": moe_backend,
        "enable_expert_parallel": enable_expert_parallel,
        "disable_log_stats": disable_log_stats,
    }
    if precision == "fp8_per_channel":
        kwargs["quantization"] = "online"
        kwargs["quantization_config"] = {"moe": "fp8_per_channel"}
    if speculative_config is not None:
        kwargs["speculative_config"] = speculative_config
    return LLM(**kwargs)


# ---------------------------------------------------------------------------
# Known breaks on upstream/main (strict xfails narrowed to exact failure class)
# ---------------------------------------------------------------------------


def _known_bitwise_xfail(
    precision: str,
    backend: str,
    fa_version: int | None,
    chunked: bool,
    case: str,
) -> str | None:
    """Return the strict-xfail reason for proven breaks on `main`, else None.

    Every marker is applied with `strict=True, raises=BatchInvarianceMismatch`
    so any non-mismatch error still fails and any unexpected pass forces marker
    removal. Empirically verified on both B200 (SM100) and H100 (SM90):
    - On SM100, both `bf16` and `fp8_per_channel` pass `0/N` for `T <= 450`
      (`chunked` budget 197, `decode_vs_prefill` `T <= 315`) and drift for
      `whole` `bs3/8/64` and `prefix_*` (`T > 512`).
    - On SM90 default `FLASH_ATTN` (FA3), `chunked`, `prefix_*`,
      `decode_vs_prefill`, and mixed-step `whole-bs64` deterministically break
      (`#70717` / `flash-attention#231`), while `whole-bs3/8` stay in a single
      FA3 tile regime and pass.
    """
    if IS_BLACKWELL and not chunked and case != "decode_vs_prefill":
        if precision == "bf16":
            return (
                "Muse Spark BI (C/E2/M1/M2/M4): MuseSparkUnquantizedFusedMoE "
                "on SM100/103 overwrites TritonExperts with non-BI "
                "TrtLlmBf16ExpertsMonolithic (muse_moe_runner.py:805-808) and "
                "width-8192 norms drift past T>512"
            )
        if precision == "fp8_per_channel":
            return (
                "Muse Spark BI (E2/M1/M2/M4): SM100 width-8192 FlashInfer "
                "auto norms / T=1024 dual-norm switch drift past T>512 even "
                "with BI TritonExperts (model.py:316,1389)"
            )
    if (
        IS_HOPPER
        and backend == "FLASH_ATTN"
        and fa_version is None
        and (
            chunked
            or case == "bs64"
            or case.startswith("prefix_")
            or case == "decode_vs_prefill"
        )
    ):
        return (
            "Muse Spark BI (D, #70717 / flash-attention#231): Hopper FA3 "
            "head_dim=64 GQA=8 switches 1-WG/2-WG & causal variants at "
            "max_seqlen_q*8<=64 across all layers plus SWA chunk-start drift"
        )
    return None


# ---------------------------------------------------------------------------
# Checkpoint fixtures (local disk, deterministic, zero downloads)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_bf16_dir(tmp_path_factory) -> Path:
    return save_tiny_muse_spark_checkpoint(
        tmp_path_factory.mktemp("muse_spark_tiny_bf16"), nvfp4=False
    )


@pytest.fixture(scope="module")
def tiny_nvfp4_dir(tmp_path_factory) -> Path:
    return save_tiny_muse_spark_checkpoint(
        tmp_path_factory.mktemp("muse_spark_tiny_nvfp4"), nvfp4=True
    )


@pytest.fixture(scope="module")
def tiny_dspark_dir(tmp_path_factory) -> Path:
    return save_tiny_dspark_checkpoint(
        tmp_path_factory.mktemp("muse_spark_tiny_dspark")
    )


# ---------------------------------------------------------------------------
# Engine matrix
# ---------------------------------------------------------------------------


def _engine_params():
    precisions = ["bf16"]
    if SUPPORTS_FP8:
        precisions.append("fp8_per_channel")
    entries: list[tuple[str, str, int | None, bool]] = []
    for precision in precisions:
        for backend in MUSE_ATTN_BACKENDS:
            for chunked in (False, True):
                entries.append((precision, backend, None, chunked))
    if IS_HOPPER and "FLASH_ATTN" in MUSE_ATTN_BACKENDS:
        for chunked in (False, True):
            entries.append(("bf16", "FLASH_ATTN", 2, chunked))
    return [
        pytest.param(
            (precision, backend, fa_version, chunked),
            id=(
                f"{precision}-{backend}"
                f"{f'-fa{fa_version}' if fa_version else ''}-"
                f"{'chunked' if chunked else 'whole'}"
            ),
        )
        for precision, backend, fa_version, chunked in entries
    ]


@pytest.fixture(scope="module", params=_engine_params())
def muse_engine(request, tiny_bf16_dir):
    precision, backend, fa_version, chunked = request.param
    # Module-scoped fixtures execute before conftest.py's function-scoped
    # autouse fixture, so set VLLM_BATCH_INVARIANT=1 before LLM construction
    # and verify worker-side BI state via collective_rpc.
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("VLLM_BATCH_INVARIANT", "1")
        mp.setattr(envs, "VLLM_BATCH_INVARIANT", True)
        mp.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        mp.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)
        llm = _build_llm(
            tiny_bf16_dir,
            backend=backend,
            fa_version=fa_version,
            chunked=chunked,
            precision=precision,
        )
        try:
            state = llm.collective_rpc(engine_bi_state)[0]
            assert_engine_bi_state(
                state,
                expect_bi=True,
                backend=backend,
                fa_version=fa_version,
                precision=precision,
            )
            print(
                f"[muse-bi-engine] {request.param} attn={state['attn_backends']} "
                f"cudagraph={state['cudagraph_mode']} "
                f"moe0={state['moe_layers'][0]['experts_cls']}"
            )
            yield llm, state, request.param
        finally:
            with contextlib.suppress(Exception):
                llm.llm_engine.engine_core.shutdown()


# ---------------------------------------------------------------------------
# CPU config & checkpoint fidelity tests (no GPU required)
# ---------------------------------------------------------------------------


def test_tiny_muse_spark_config_preserves_architecture_features(tmp_path):
    """Verify the tiny config uses `MuseSparkConfig`, preserves dimension-gated
    production features (H=8192, moe_h=4096, E=256, top_k=8, 128Q/16KV, hd=64,
    SWA+Full/NoPE, softcap, gated residual), and rejects shared experts."""
    from vllm.transformers_utils.config import get_config
    from vllm.transformers_utils.configs.muse_spark import (
        MuseSparkConfig,
        MuseSparkTextConfig,
    )

    cfg = build_tiny_muse_spark_config()
    assert isinstance(cfg, MuseSparkConfig)
    assert cfg.architectures == ["MuseSparkForConditionalGeneration"]
    tc = cfg.text_config
    assert tc.num_hidden_layers == 4
    assert tc.layer_types == [
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
    ]
    assert tc.layer_rope_theta == [500000.0, 0, 500000.0, 500000.0]
    assert tc.head_dim == 64
    assert tc.num_attention_heads == 128 and tc.num_key_value_heads == 16
    assert tc.hidden_size == 8192
    assert tc.moe_hidden_size == 4096 and tc.moe_intermediate_size == 256
    assert tc.mlp_layer_types == ["sparse"] * 4
    assert tc.num_local_experts == 256 and tc.num_experts_per_tok == 8
    assert tc.num_shared_experts == 0
    assert tc.final_logit_softcapping == 20.0
    assert tc.residual_gate_temperature == 0.3

    # Verify HF config.json round-trip via vLLM's get_config using a fast spec.
    spec_small = TinyMuseSparkSpec(
        hidden_size=512,
        moe_hidden_size=256,
        moe_intermediate_size=128,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_local_experts=8,
        num_experts_per_tok=2,
        vocab_size=512,
    )
    ckpt_dir = save_tiny_muse_spark_checkpoint(tmp_path / "bf16", spec=spec_small)
    loaded = get_config(ckpt_dir, trust_remote_code=False)
    assert isinstance(loaded, MuseSparkConfig)
    assert loaded.text_config.layer_types == spec_small.layer_types

    # Muse Spark has no shared experts; MuseSparkTextConfig refuses non-zero.
    bad = tc.to_dict() | {"num_shared_experts": 1}
    with pytest.raises(ValueError, match="shared experts are not supported"):
        MuseSparkTextConfig(**bad)


def test_tiny_dspark_config_preserves_architecture_features(tmp_path):
    """Verify the tiny DSpark draft config round-trips via `get_config`."""
    from vllm.transformers_utils.config import get_config
    from vllm.transformers_utils.configs.muse_spark import MuseSparkDSparkConfig

    spec_small = TinyMuseSparkSpec(
        hidden_size=512,
        moe_hidden_size=256,
        moe_intermediate_size=128,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_local_experts=8,
        num_experts_per_tok=2,
        vocab_size=512,
    )
    cfg = build_tiny_dspark_config(spec_small)
    assert isinstance(cfg, MuseSparkDSparkConfig)
    assert cfg.target_layer_ids == [1, 3]
    assert cfg.markov_rank == 512

    draft_dir = save_tiny_dspark_checkpoint(tmp_path / "dspark", target_spec=spec_small)
    loaded = get_config(draft_dir, trust_remote_code=False)
    assert isinstance(loaded, MuseSparkDSparkConfig)
    assert loaded.architectures == ["MuseSparkDSparkModel"]
    assert loaded.target_layer_ids == [1, 3]
    assert loaded.intermediate_size_mlp == cfg.intermediate_size_mlp


def test_tiny_checkpoint_weight_mapping_matches_omni_and_modelopt(tmp_path):
    """Verify generated BF16/NVFP4 safetensor keys map cleanly through
    `OMNI_WEIGHTS_MAPPER` and ModelOpt exclusions cover all non-NVFP4 modules."""
    from safetensors import safe_open

    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
    from vllm.models.muse_spark.common.omni import OMNI_WEIGHTS_MAPPER
    from vllm.transformers_utils.config import get_config

    spec_small = TinyMuseSparkSpec(
        hidden_size=512,
        moe_hidden_size=256,
        moe_intermediate_size=128,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_local_experts=8,
        num_experts_per_tok=2,
        vocab_size=512,
    )
    fp4_dir = save_tiny_muse_spark_checkpoint(
        tmp_path / "nvfp4", spec=spec_small, nvfp4=True
    )
    cfg = get_config(fp4_dir, trust_remote_code=False)
    qc = ModelOptNvFp4Config.from_config(cfg.quantization_config)
    qc.apply_vllm_mapper(OMNI_WEIGHTS_MAPPER)

    assert qc.is_layer_excluded("lm_head")
    assert qc.is_layer_excluded("model.layers.0.self_attn.qkv_proj")
    assert qc.is_layer_excluded("model.layers.1.self_attn.o_proj")
    assert qc.is_layer_excluded("model.layers.1.feed_forward.router")
    assert qc.is_layer_excluded("model.layers.1.feed_forward.pooler")
    assert qc.is_layer_excluded("model.layers.1.feed_forward.unpooler")
    assert qc.is_layer_excluded("model.layers.0.feed_forward.experts")
    assert not qc.is_layer_excluded("model.layers.1.feed_forward.experts")
    assert not qc.is_layer_excluded("model.layers.2.feed_forward.experts")
    assert qc.is_layer_excluded("model.layers.3.feed_forward.experts")

    with safe_open(fp4_dir / "model.safetensors", framework="pt") as f:
        mapped = {
            k
            for k, _ in OMNI_WEIGHTS_MAPPER.apply(
                [(k, f.get_tensor(k)) for k in list(f.keys())]
            )
        }
    assert "model.layers.1.feed_forward.experts.w13_weight_scale_2" in mapped
    assert "model.layers.1.feed_forward.experts.w2_input_scale" in mapped
    assert "model.layers.0.feed_forward.experts.w13_weight" in mapped
    assert "model.layers.0.feed_forward.experts.w13_weight_scale" not in mapped


# ---------------------------------------------------------------------------
# GPU BI conformance tests (shared module-scoped engines)
# ---------------------------------------------------------------------------


@skip_unsupported
def test_muse_spark_moe_backend_supports_batch_invariance(muse_engine, request):
    """Under VLLM_BATCH_INVARIANT=1 every MoE layer must select a BI experts
    backend (catches Blackwell BF16 overwriting TritonExperts with TRT-LLM)."""
    _, state, (precision, backend, fa_version, chunked) = muse_engine
    if IS_BLACKWELL and precision == "bf16":
        request.applymarker(
            pytest.mark.xfail(
                raises=BatchInvarianceBackendError,
                strict=True,
                reason=(
                    "Muse Spark BI (C): MuseSparkUnquantizedFusedMoE on "
                    "SM100/103 overwrites TritonExperts with non-BI "
                    "TrtLlmBf16ExpertsMonolithic (muse_moe_runner.py:805-808)"
                ),
            )
        )
    non_bi = [(i, m) for i, m in enumerate(state["moe_layers"]) if not m["supports_bi"]]
    if non_bi:
        raise BatchInvarianceBackendError(
            f"{request.node.callspec.id}: non-BI MoE layers active under "
            f"VLLM_BATCH_INVARIANT=1: {non_bi}"
        )


@skip_unsupported
@pytest.mark.timeout(600)
@pytest.mark.parametrize("batch_size", [3, 8, 64], ids=["bs3", "bs8", "bs64"])
def test_muse_spark_alone_vs_batched(muse_engine, batch_size: int, request):
    """Each target prompt must produce bitwise-identical prompt logprobs,
    decoded token IDs, and decode logprobs when run alone (BS=1) vs mixed into
    batches of size 3, 8, and 64 (crossing 128/256/1024/2048/8192 prefill
    thresholds and the M=8->9 decode threshold)."""
    llm, _, (precision, backend, fa_version, chunked) = muse_engine
    if reason := _known_bitwise_xfail(
        precision, backend, fa_version, chunked, f"bs{batch_size}"
    ):
        request.applymarker(
            pytest.mark.xfail(
                raises=BatchInvarianceMismatch, strict=True, reason=reason
            )
        )

    rng = random.Random(f"{os.getenv('VLLM_TEST_SEED', '12345')}-bs{batch_size}")
    # Mix short (<128) and long (>sliding_window=256) target prompts; BS=64
    # fillers average ~150 tokens (~9,700 total prefill tokens > 8192).
    target_lens = [48, 320] if batch_size == 3 else [48, 96, 300, 340]
    targets = [_rand_token_ids(rng, n) for n in target_lens]
    num_fillers = batch_size - len(targets)
    if batch_size == 64:
        filler_lo, filler_hi = 120, 180
    elif batch_size == 8:
        filler_lo, filler_hi = 220, 320
    else:
        filler_lo, filler_hi = 160, 220
    fillers = [
        _rand_token_ids(rng, rng.randint(filler_lo, filler_hi))
        for _ in range(num_fillers)
    ]

    def score_params(prompt_len: int, target_idx: int) -> SamplingParams:
        # Exercise both greedy (even targets) and seeded stochastic sampling
        # (odd targets, top_p=1.0) in the same batch without extra wall time.
        stochastic = target_idx % 2 == 1
        return SamplingParams(
            temperature=0.8 if stochastic else 0.0,
            top_p=1.0,
            seed=1234 if stochastic else None,
            max_tokens=MAX_TOKENS,
            ignore_eos=True,
            logprobs=0,
            prompt_logprobs=0,
            prompt_logprob_start=max(0, prompt_len - PROMPT_LOGPROB_TAIL),
        )

    plain = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True)

    # Alone (BS=1) baselines, each with a cold prefix cache.
    alone_traces: list[list[tuple[int, int, float]]] = []
    for i, p in enumerate(targets):
        assert llm.reset_prefix_cache()
        out = llm.generate(
            [TokensPrompt(prompt_token_ids=p)],
            [score_params(len(p), i)],
            use_tqdm=False,
        )[0]
        assert out.num_cached_tokens == 0
        alone_traces.append(_trace(out, expect_prompt_logprobs=True))

    # Place target prompts at first, middle, and last slots inside the batch.
    slots: list[int] = sorted(
        {
            0,
            batch_size - 1,
            *(
                int(round(k * (batch_size - 1) / max(1, len(targets) - 1)))
                for k in range(len(targets))
            ),
        }
    )
    while len(slots) < len(targets):
        for cand in range(batch_size):
            if cand not in slots:
                slots.append(cand)
                if len(slots) == len(targets):
                    break
    slots = sorted(slots[: len(targets)])

    batch_prompts: list[TokensPrompt] = []
    batch_params: list[SamplingParams] = []
    t_idx = f_idx = 0
    for pos in range(batch_size):
        if t_idx < len(targets) and pos == slots[t_idx]:
            p = targets[t_idx]
            batch_prompts.append(TokensPrompt(prompt_token_ids=p))
            batch_params.append(score_params(len(p), t_idx))
            t_idx += 1
        else:
            batch_prompts.append(TokensPrompt(prompt_token_ids=fillers[f_idx]))
            batch_params.append(plain)
            f_idx += 1

    assert llm.reset_prefix_cache()
    batch_outs = llm.generate(batch_prompts, batch_params, use_tqdm=False)

    failures: list[str] = []
    for i, (slot, ref) in enumerate(zip(slots, alone_traces)):
        got = _trace(batch_outs[slot], expect_prompt_logprobs=True)
        equal, line = _compare_traces(
            f"{request.node.callspec.id}-t{i}(len={len(targets[i])},slot={slot})",
            ref,
            got,
        )
        print(line)
        if not equal:
            failures.append(line)

    if failures:
        raise BatchInvarianceMismatch("\n".join(failures))


@skip_unsupported
@pytest.mark.timeout(600)
@pytest.mark.parametrize("case", ["aligned", "mid_block", "resend", "batched"])
def test_muse_spark_prefix_cache_hit_matches_miss(muse_engine, case: str, request):
    """A prefix-cache hit on Muse Spark's hybrid SWA + full/NoPE layers must
    return bitwise-identical prompt logprobs and decode outputs as a cold miss."""
    llm, _, (precision, backend, fa_version, chunked) = muse_engine
    if reason := _known_bitwise_xfail(
        precision, backend, fa_version, chunked, f"prefix_{case}"
    ):
        request.applymarker(
            pytest.mark.xfail(
                raises=BatchInvarianceMismatch, strict=True, reason=reason
            )
        )

    block = llm.llm_engine.vllm_config.cache_config.block_size
    rng = random.Random(f"{os.getenv('VLLM_TEST_SEED', '12345')}-pc-{case}")

    def fillers() -> list[TokensPrompt]:
        if case != "batched":
            return []
        return [
            TokensPrompt(prompt_token_ids=_rand_token_ids(rng, rng.randint(180, 420)))
            for _ in range(6)
        ]

    prefix = PREFIX_TOKENS // block * block + (block // 2 if case == "mid_block" else 0)
    shared = _rand_token_ids(rng, prefix)
    suffix = _rand_token_ids(rng, SUFFIX_TOKENS)
    target = shared + suffix
    # With prefix_cache_retention_interval=0 (default), SWA groups cache only
    # the window ending at the prompt's end, so warm up with `shared` alone.
    warm = target if case == "resend" else shared
    score_from = len(target) - 8 if case == "resend" else prefix
    score = SamplingParams(
        temperature=0.0,
        max_tokens=MAX_TOKENS,
        ignore_eos=True,
        logprobs=0,
        prompt_logprobs=0,
        prompt_logprob_start=score_from,
        skip_reading_prefix_cache=False,
    )
    plain = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True)

    def generate(prompt: list[int], params: SamplingParams, others: list[TokensPrompt]):
        prompts = [TokensPrompt(prompt_token_ids=prompt), *others]
        params_list = [params] + [plain] * len(others)
        return llm.generate(prompts, params_list, use_tqdm=False)[0]

    assert llm.reset_prefix_cache()
    miss = generate(target, score, [])
    assert llm.reset_prefix_cache()
    generate(warm, plain, fillers())
    hit = generate(target, score, fillers())

    assert miss.num_cached_tokens == 0
    expected_hit = score_from // block * block
    assert hit.num_cached_tokens == expected_hit, (
        f"prefix cache hit mismatch: got {hit.num_cached_tokens}, "
        f"expected {expected_hit} (block={block}, case={case})"
    )

    equal, line = _compare_traces(
        f"{request.node.callspec.id}(cached={hit.num_cached_tokens})",
        _trace(miss, expect_prompt_logprobs=True),
        _trace(hit, expect_prompt_logprobs=True),
    )
    print(line)
    if not equal:
        raise BatchInvarianceMismatch(line)


@skip_unsupported
@pytest.mark.timeout(600)
def test_muse_spark_decode_matches_prefill(muse_engine, request):
    """Every decoded token and float32 logprob must match a cold prefill of
    `prompt + generated[:t]` bit-for-bit (tests M=1 decode vs M=L prefill across
    both SWA and full/NoPE layers)."""
    llm, _, (precision, backend, fa_version, chunked) = muse_engine
    if reason := _known_bitwise_xfail(
        precision, backend, fa_version, chunked, "decode_vs_prefill"
    ):
        request.applymarker(
            pytest.mark.xfail(
                raises=BatchInvarianceMismatch, strict=True, reason=reason
            )
        )

    rng = random.Random(f"{os.getenv('VLLM_TEST_SEED', '12345')}-dec-pref")
    prompts = [_rand_token_ids(rng, 48), _rand_token_ids(rng, 300)]
    dec_sp = SamplingParams(
        temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=0
    )
    pref_sp = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, logprobs=0)

    failures: list[str] = []
    for p_idx, prompt in enumerate(prompts):
        assert llm.reset_prefix_cache()
        dec_out = llm.generate(
            [TokensPrompt(prompt_token_ids=prompt)], [dec_sp], use_tqdm=False
        )[0]
        assert dec_out.num_cached_tokens == 0
        gen = dec_out.outputs[0]
        assert gen.logprobs is not None and len(gen.token_ids) == MAX_TOKENS
        dec_trace: list[tuple[int, int, float]] = []
        for t, tid in enumerate(gen.token_ids):
            lp = float(gen.logprobs[t][tid].logprob)
            assert math.isfinite(lp), f"non-finite decode logprob at step {t}: {lp}"
            dec_trace.append((len(prompt) + t, int(tid), lp))

        pref_trace: list[tuple[int, int, float]] = []
        for t in range(MAX_TOKENS):
            prefix = prompt + list(gen.token_ids[:t])
            assert llm.reset_prefix_cache()
            p_out = llm.generate(
                [TokensPrompt(prompt_token_ids=prefix)], [pref_sp], use_tqdm=False
            )[0]
            assert p_out.num_cached_tokens == 0
            p_gen = p_out.outputs[0]
            assert p_gen.logprobs is not None
            tid = int(p_gen.token_ids[0])
            lp = float(p_gen.logprobs[0][tid].logprob)
            assert math.isfinite(lp), f"non-finite prefill logprob at step {t}: {lp}"
            pref_trace.append((len(prompt) + t, tid, lp))

        equal, line = _compare_traces(
            f"{request.node.callspec.id}-p{p_idx}(len={len(prompt)})",
            dec_trace,
            pref_trace,
        )
        print(line)
        if not equal:
            failures.append(line)

    if failures:
        raise BatchInvarianceMismatch("\n".join(failures))


@skip_unsupported
@pytest.mark.timeout(120)
def test_muse_spark_top_p_sampling_batch_invariance(
    monkeypatch: pytest.MonkeyPatch,
):
    """Direct GPU check of `apply_top_k_top_p_triton` at production Muse Spark
    vocab size (`202048`) with `top_p=0.9` across `rows=1` vs `rows=64` (M5).

    Kept active (un-xfailed) because Gaussian + bf16-rounded logits matched
    `0/1616384` on both B200 and H100; guards against regressions while open
    fixes #71823 / #62370 address `num_splits(rows, sms)` and histogram
    `atomic_add` edge cases."""
    from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)

    vocab = 202048
    gen = torch.Generator(device="cuda").manual_seed(20261207)
    # Rows 0..3: fp32 Gaussian; rows 4..7: bf16-rounded logits (creates crowded
    # ties that also exercise the histogram fallback's relaxed fp64 atomic_add).
    logits = torch.randn((64, vocab), dtype=torch.float32, device="cuda", generator=gen)
    logits[4:8] = logits[4:8].to(torch.bfloat16).float()
    p_alone = torch.tensor([0.9], dtype=torch.float32, device="cuda")
    p_batch = torch.full((64,), 0.9, dtype=torch.float32, device="cuda")

    batched = apply_top_k_top_p_triton(logits.clone(), None, p_batch)
    total_mask_diff = 0
    total_val_diff = 0
    for i in range(8):
        ref = apply_top_k_top_p_triton(logits[i : i + 1].clone(), None, p_alone)
        got = batched[i : i + 1]
        ref_mask = torch.isfinite(ref)
        got_mask = torch.isfinite(got)
        total_mask_diff += int((ref_mask != got_mask).sum().item())
        both_fin = ref_mask & got_mask
        total_val_diff += int(
            (ref[both_fin].view(torch.int32) != got[both_fin].view(torch.int32))
            .sum()
            .item()
        )
    total_diff = total_mask_diff + total_val_diff
    print(
        f"[muse-bi] top_p_triton_v202048_m1_vs_m64 "
        f"result={'equal' if total_diff == 0 else 'differs'} "
        f"logprobs_differ={total_diff}/{8 * vocab} "
        f"max_abs_dlogprob={float(total_mask_diff):.3e}"
    )
    if total_diff:
        raise BatchInvarianceMismatch(
            f"apply_top_k_top_p_triton drifted between rows=1 and rows=64 at "
            f"V={vocab} across 8 rows (mask_diff={total_mask_diff}, "
            f"val_diff={total_val_diff})"
        )


# ---------------------------------------------------------------------------
# Standalone tests: chunked==whole, DSpark (fixed-k & adaptive), NVFP4, M7, M8,
# and BI-off negative control
# ---------------------------------------------------------------------------


@skip_unsupported
@pytest.mark.timeout(600)
@pytest.mark.parametrize("backend", MUSE_ATTN_BACKENDS)
def test_muse_spark_chunked_matches_whole_prefill(
    tiny_bf16_dir, backend: str, request, monkeypatch: pytest.MonkeyPatch
):
    """Chunked prefill (max_num_batched_tokens=197) must produce bitwise-identical
    prompt logprobs and decode outputs as whole prefill on the same prompts."""
    if IS_BLACKWELL:
        request.applymarker(
            pytest.mark.xfail(
                raises=BatchInvarianceMismatch,
                strict=True,
                reason=(
                    "Muse Spark BI (C/E2/M1/M2/M4): SM100 BF16 runs non-BI "
                    "TrtLlmBf16ExpertsMonolithic"
                ),
            )
        )
    elif IS_HOPPER and backend == "FLASH_ATTN":
        request.applymarker(
            pytest.mark.xfail(
                raises=BatchInvarianceMismatch,
                strict=True,
                reason=(
                    "Muse Spark BI (D, #70717 / flash-attention#231): Hopper "
                    "FA3 head_dim=64 chunked != whole prefill"
                ),
            )
        )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)

    rng = random.Random(f"{os.getenv('VLLM_TEST_SEED', '12345')}-chunk-vs-whole")
    # Include a 1152-token prompt (> 1024) so whole prefill crosses both
    # TrtLlmBf16Experts tactic switches and the T=1024 FlashInfer/Triton
    # dual-norm boundary while chunked prefill stays <= 197.
    prompts = [
        _rand_token_ids(rng, 280),
        _rand_token_ids(rng, 450),
        _rand_token_ids(rng, 1152),
    ]

    def run_mode(chunked: bool) -> list[list[tuple[int, int, float]]]:
        llm = _build_llm(
            tiny_bf16_dir,
            backend=backend,
            fa_version=None,
            chunked=chunked,
            max_num_seqs=8,
            enable_prefix_caching=False,
        )
        try:
            state = llm.collective_rpc(engine_bi_state)[0]
            assert_engine_bi_state(
                state,
                expect_bi=True,
                backend=backend,
                fa_version=None,
                precision="bf16",
            )
            traces = []
            for p in prompts:
                sp = SamplingParams(
                    temperature=0.0,
                    max_tokens=MAX_TOKENS,
                    ignore_eos=True,
                    logprobs=0,
                    prompt_logprobs=0,
                    prompt_logprob_start=len(p) - PROMPT_LOGPROB_TAIL,
                )
                out = llm.generate(
                    [TokensPrompt(prompt_token_ids=p)], [sp], use_tqdm=False
                )[0]
                traces.append(_trace(out, expect_prompt_logprobs=True))
            return traces
        finally:
            with contextlib.suppress(Exception):
                llm.llm_engine.engine_core.shutdown()

    whole = run_mode(False)
    chunked_traces = run_mode(True)
    failures: list[str] = []
    for i, (ref, got) in enumerate(zip(whole, chunked_traces)):
        equal, line = _compare_traces(
            f"chunked_vs_whole-{backend}-p{i}(len={len(prompts[i])})", ref, got
        )
        print(line)
        if not equal:
            failures.append(line)
    if failures:
        raise BatchInvarianceMismatch("\n".join(failures))


@skip_unsupported
@pytest.mark.timeout(600)
@pytest.mark.parametrize("backend", MUSE_ATTN_BACKENDS)
def test_muse_spark_dspark_on_vs_off_and_batched(
    tiny_bf16_dir,
    tiny_dspark_dir,
    backend: str,
    request,
    monkeypatch: pytest.MonkeyPatch,
):
    """Fixed-K DSpark (`enable_adaptive_verification=False`) under BI:
    1. DSpark ON (verify forward M=k+1=8) must match DSpark OFF (M=1 decode)
       bitwise on greedy token IDs and float32 logprobs.
    2. DSpark ON alone (BS=1) must match DSpark ON batched at BS=3 and BS=8
       (both greedy and seeded probabilistic), verifying speculative drafts
       actually ran via `vllm:spec_decode_num_drafts`."""
    if IS_BLACKWELL:
        request.applymarker(
            pytest.mark.xfail(
                raises=BatchInvarianceMismatch,
                strict=True,
                reason=(
                    "Muse Spark BI (C/E2/M1/M2): SM100 BF16 target runs non-BI "
                    "TrtLlmBf16ExpertsMonolithic and FlashInfer auto dual-norm "
                    "/ o_norm_sigmoid_gate across M=1 vs M=k+1 verify batches"
                ),
            )
        )
    elif IS_HOPPER and backend == "FLASH_ATTN":
        request.applymarker(
            pytest.mark.xfail(
                raises=BatchInvarianceMismatch,
                strict=True,
                reason=(
                    "Muse Spark BI (D/M3, #70717): Hopper FA3 head_dim=64 "
                    "switches tile/causal kernels between M=1 decode and "
                    "M=k+1 DSpark verify, plus aux fused_rmsnorm_fwd T>=128"
                ),
            )
        )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)

    rng = random.Random(f"{os.getenv('VLLM_TEST_SEED', '12345')}-dspark")
    targets = [_rand_token_ids(rng, 48), _rand_token_ids(rng, 300)]
    fillers = [_rand_token_ids(rng, rng.randint(48, 220)) for _ in range(6)]
    sp_greedy = SamplingParams(
        temperature=0.0, seed=1234, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=0
    )
    sp_stoch = SamplingParams(
        temperature=0.8,
        top_p=1.0,
        seed=1234,
        max_tokens=MAX_TOKENS,
        ignore_eos=True,
        logprobs=0,
    )

    # Reference: DSpark OFF.
    llm_off = _build_llm(
        tiny_bf16_dir,
        backend=backend,
        fa_version=None,
        chunked=False,
        max_num_seqs=16,
        enable_prefix_caching=False,
    )
    try:
        state_off = llm_off.collective_rpc(engine_bi_state)[0]
        assert_engine_bi_state(
            state_off,
            expect_bi=True,
            backend=backend,
            fa_version=None,
            precision="bf16",
            expect_dspark=False,
        )
        off_traces = [
            _trace(
                llm_off.generate(
                    [TokensPrompt(prompt_token_ids=p)], [sp_greedy], use_tqdm=False
                )[0]
            )
            for p in targets
        ]
    finally:
        with contextlib.suppress(Exception):
            llm_off.llm_engine.engine_core.shutdown()

    # DSpark ON (fixed k=7, adaptive verification off, log stats on to assert
    # non-zero speculative drafts).
    spec_cfg = {
        "method": "dspark",
        "model": str(tiny_dspark_dir),
        "num_speculative_tokens": 7,
        "draft_sample_method": "probabilistic",
        "rejection_sample_method": "block",
        "enable_adaptive_verification": False,
        "attention_backend": backend,
    }
    llm_on = _build_llm(
        tiny_bf16_dir,
        backend=backend,
        fa_version=None,
        chunked=False,
        max_num_seqs=16,
        enable_prefix_caching=False,
        disable_log_stats=False,
        speculative_config=spec_cfg,
    )
    failures: list[str] = []
    try:
        state_on = llm_on.collective_rpc(engine_bi_state)[0]
        assert_engine_bi_state(
            state_on,
            expect_bi=True,
            backend=backend,
            fa_version=None,
            precision="bf16",
            expect_dspark=True,
        )
        if IS_BLACKWELL:
            assert state_on["dspark_fused_context_norms"] is True, (
                "expected Blackwell DSpark _fused_context_norms active"
            )
            assert state_on["dspark_fused_draft_norms"] is True, (
                "expected Blackwell DSpark _fused_draft_norms active"
            )

        # (1) DSpark ON alone vs DSpark OFF alone.
        on_alone = [
            _trace(
                llm_on.generate(
                    [TokensPrompt(prompt_token_ids=p)], [sp_greedy], use_tqdm=False
                )[0]
            )
            for p in targets
        ]
        drafts_ran = _spec_decode_num_drafts(llm_on)
        assert drafts_ran > 0, (
            f"DSpark executed 0 speculative drafts (metrics={drafts_ran}); "
            "test would pass vacuously"
        )
        for i, (ref, got) in enumerate(zip(off_traces, on_alone)):
            equal, line = _compare_traces(f"dspark_on_vs_off-{backend}-t{i}", ref, got)
            print(line)
            if not equal:
                failures.append(line)

        # (2) DSpark ON alone vs batched BS=3 and BS=8 (greedy + seeded stoch).
        on_stoch_alone = [
            _trace(
                llm_on.generate(
                    [TokensPrompt(prompt_token_ids=p)], [sp_stoch], use_tqdm=False
                )[0]
            )
            for p in targets
        ]
        for mode_label, sp_mode, refs in (
            ("greedy", sp_greedy, on_alone),
            ("stoch", sp_stoch, on_stoch_alone),
        ):
            for bs in (3, 8):
                batch_prompts = [
                    TokensPrompt(prompt_token_ids=p)
                    for p in [*targets, *fillers[: bs - len(targets)]]
                ]
                outs = llm_on.generate(
                    batch_prompts, [sp_mode] * len(batch_prompts), use_tqdm=False
                )
                for i, ref in enumerate(refs):
                    equal, line = _compare_traces(
                        f"dspark_{mode_label}_alone_vs_bs{bs}-{backend}-t{i}",
                        ref,
                        _trace(outs[i]),
                    )
                    print(line)
                    if not equal:
                        failures.append(line)
    finally:
        with contextlib.suppress(Exception):
            llm_on.llm_engine.engine_core.shutdown()

    if failures:
        raise BatchInvarianceMismatch("\n".join(failures))


@skip_unsupported
@pytest.mark.timeout(600)
def test_muse_spark_dspark_adaptive_verification_batch_invariance(
    tiny_bf16_dir,
    tiny_dspark_dir,
    request,
    monkeypatch: pytest.MonkeyPatch,
):
    """Recipe-default DSpark (`enable_adaptive_verification=True`) under BI.

    `AdaptiveVerificationManager` dynamically trims per-request draft lengths
    from batch size, other requests' confidences, and startup GPU timing,
    violating batch invariance even when target kernels are BI-clean (M6).
    """
    if IS_BLACKWELL:
        request.applymarker(
            pytest.mark.xfail(
                raises=BatchInvarianceMismatch,
                strict=True,
                reason=(
                    "Muse Spark BI (M6): AdaptiveVerificationManager dynamically "
                    "trims per-request draft budgets from batch size and startup "
                    "timing (adaptive_verification.py:59-160,407-478)"
                ),
            )
        )
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)

    backend = "TRITON_ATTN"
    spec_cfg = {
        "method": "dspark",
        "model": str(tiny_dspark_dir),
        "num_speculative_tokens": 7,
        "draft_sample_method": "probabilistic",
        "rejection_sample_method": "block",
        "enable_adaptive_verification": True,
        "attention_backend": backend,
    }
    llm = _build_llm(
        tiny_bf16_dir,
        backend=backend,
        fa_version=None,
        chunked=False,
        max_num_seqs=16,
        enable_prefix_caching=False,
        disable_log_stats=False,
        speculative_config=spec_cfg,
    )
    try:
        state = llm.collective_rpc(engine_bi_state)[0]
        assert_engine_bi_state(
            state,
            expect_bi=True,
            backend=backend,
            fa_version=None,
            precision="bf16",
            expect_dspark=True,
        )
        rng = random.Random(f"{os.getenv('VLLM_TEST_SEED', '12345')}-dspark-adapt")
        targets = [_rand_token_ids(rng, 48), _rand_token_ids(rng, 300)]
        fillers = [_rand_token_ids(rng, rng.randint(48, 220)) for _ in range(14)]
        sp = SamplingParams(
            temperature=0.8,
            top_p=1.0,
            seed=1234,
            max_tokens=MAX_TOKENS,
            ignore_eos=True,
            logprobs=0,
        )
        alone = [
            _trace(
                llm.generate([TokensPrompt(prompt_token_ids=p)], [sp], use_tqdm=False)[
                    0
                ]
            )
            for p in targets
        ]
        assert _spec_decode_num_drafts(llm) > 0, "DSpark adaptive ran 0 drafts"
        batch = [TokensPrompt(prompt_token_ids=p) for p in [*targets, *fillers]]
        outs = llm.generate(batch, [sp] * len(batch), use_tqdm=False)
        failures = []
        for i, ref in enumerate(alone):
            equal, line = _compare_traces(
                f"dspark_adaptive_bs16-t{i}", ref, _trace(outs[i])
            )
            print(line)
            if not equal:
                failures.append(line)
        if failures:
            raise BatchInvarianceMismatch("\n".join(failures))
    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()


@pytest.mark.skipif(
    not SUPPORTS_NVFP4,
    reason="Muse Spark NVFP4 MoE requires Hopper (SM90) or Blackwell",
)
@pytest.mark.timeout(600)
def test_muse_spark_nvfp4_auto_batch_invariance(
    tiny_nvfp4_dir, request, monkeypatch: pytest.MonkeyPatch, capfd
):
    """Muse Spark ModelOpt NVFP4 with `--moe-backend auto` under BI.

    On SM100, `oracle/nvfp4.py` rejects `FLASHINFER_TRTLLM` under BI and picks
    `VLLM_CUTLASS` (`CutlassExpertsFp4._supports_batch_invariance() -> True`),
    which `MuseSparkModelOptNvFp4FusedMoE.__init__` (`muse_moe_runner.py:628`)
    rejects with `NotImplementedError`. On SM90, `MARLIN` fails BI and crashes
    at startup as well.
    """
    request.applymarker(
        pytest.mark.xfail(
            raises=(NVFP4BIStartupFailure, BatchInvarianceMismatch),
            strict=True,
            reason=(
                "Muse Spark BI (A): NVFP4 --moe-backend auto crashes at "
                "startup under VLLM_BATCH_INVARIANT=1 (muse_moe_runner.py:628 "
                "requires FLASHINFER_TRTLLM or Marlin, neither BI-enabled)"
            ),
        )
    )
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)

    backend = "TRITON_ATTN"
    capfd.readouterr()
    try:
        llm = _build_llm(
            tiny_nvfp4_dir,
            backend=backend,
            fa_version=None,
            chunked=False,
            max_num_seqs=16,
            precision="nvfp4",
            moe_backend="auto",
            enable_prefix_caching=False,
        )
    except Exception as exc:
        captured = capfd.readouterr()
        combined = f"{type(exc).__name__}: {exc}\n{captured.out}\n{captured.err}"
        if any(
            needle in combined
            for needle in (
                "NotImplementedError",
                "No NvFp4 MoE backend",
                "requires FLASHINFER_TRTLLM or Marlin",
            )
        ):
            raise NVFP4BIStartupFailure(
                f"[muse-bi-nvfp4-auto] {type(exc).__name__}: {exc}"
            ) from exc
        if captured.err:
            print(captured.err)
        raise

    try:
        state = llm.collective_rpc(engine_bi_state)[0]
        assert_engine_bi_state(
            state,
            expect_bi=True,
            backend=backend,
            fa_version=None,
            precision="nvfp4",
        )
        rng = random.Random(12345)
        targets = [_rand_token_ids(rng, 48), _rand_token_ids(rng, 300)]
        fillers = [_rand_token_ids(rng, rng.randint(48, 220)) for _ in range(6)]
        sp = SamplingParams(
            temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=0
        )
        alone = [
            _trace(
                llm.generate([TokensPrompt(prompt_token_ids=p)], [sp], use_tqdm=False)[
                    0
                ]
            )
            for p in targets
        ]
        batch = [TokensPrompt(prompt_token_ids=p) for p in [*targets, *fillers]]
        outs = llm.generate(batch, [sp] * len(batch), use_tqdm=False)
        failures = []
        for i, ref in enumerate(alone):
            equal, line = _compare_traces(f"nvfp4-auto-bs8-t{i}", ref, _trace(outs[i]))
            print(line)
            if not equal:
                failures.append(line)
        if failures:
            raise BatchInvarianceMismatch("\n".join(failures))
    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()


@pytest.mark.skipif(
    not IS_BLACKWELL, reason="Muse Spark MegaMoE requires Blackwell (SM100+)"
)
@pytest.mark.timeout(600)
def test_muse_spark_nvfp4_megamoe_batch_invariance(
    tiny_nvfp4_dir, request, monkeypatch: pytest.MonkeyPatch
):
    """Muse Spark ModelOpt NVFP4 with `--moe-backend deep_gemm_mega_moe` under BI.

    `MuseSparkMegaMoEExperts` (`mega_moe.py:90`) and `MuseSparkHybridMoEExperts`
    (`hybrid_moe.py:33`) inherit `nn.Module` directly, bypassing
    `FusedMoEFactory` and `modular_kernel.py:729`, so they silently start
    without BI and violate batch invariance.
    """
    pytest.importorskip("deep_gemm")
    request.applymarker(
        pytest.mark.xfail(
            raises=(BatchInvarianceBackendError, BatchInvarianceMismatch),
            strict=True,
            reason=(
                "Muse Spark BI (B/E4): MuseSparkMegaMoEExperts bypasses "
                "FusedMoEFactory BI check (mega_moe.py:90) and silently runs "
                "non-BI experts"
            ),
        )
    )
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)

    backend = "TRITON_ATTN"
    llm = _build_llm(
        tiny_nvfp4_dir,
        backend=backend,
        fa_version=None,
        chunked=False,
        max_num_seqs=16,
        precision="nvfp4",
        moe_backend="deep_gemm_mega_moe",
        enable_expert_parallel=True,
        enable_prefix_caching=False,
    )
    try:
        state = llm.collective_rpc(engine_bi_state)[0]
        assert_engine_bi_state(
            state,
            expect_bi=True,
            backend=backend,
            fa_version=None,
            precision="nvfp4",
            check_moe_bi=False,
        )
        non_bi = [
            (i, m) for i, m in enumerate(state["moe_layers"]) if not m["supports_bi"]
        ]
        if non_bi:
            raise BatchInvarianceBackendError(
                f"[muse-bi-megamoe] non-BI MegaMoE started silently under BI: {non_bi}"
            )
        rng = random.Random(12345)
        targets = [_rand_token_ids(rng, 48), _rand_token_ids(rng, 300)]
        fillers = [_rand_token_ids(rng, rng.randint(48, 220)) for _ in range(6)]
        sp = SamplingParams(
            temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=0
        )
        alone = [
            _trace(
                llm.generate([TokensPrompt(prompt_token_ids=p)], [sp], use_tqdm=False)[
                    0
                ]
            )
            for p in targets
        ]
        batch = [TokensPrompt(prompt_token_ids=p) for p in [*targets, *fillers]]
        outs = llm.generate(batch, [sp] * len(batch), use_tqdm=False)
        failures = []
        for i, ref in enumerate(alone):
            equal, line = _compare_traces(
                f"nvfp4-megamoe-bs8-t{i}", ref, _trace(outs[i])
            )
            print(line)
            if not equal:
                failures.append(line)
        if failures:
            raise BatchInvarianceMismatch("\n".join(failures))
    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()


@skip_unsupported
@pytest.mark.timeout(600)
def test_muse_spark_float32_matmul_precision_high_with_bi(
    tiny_bf16_dir, request, monkeypatch: pytest.MonkeyPatch, capfd
):
    """Fail-closed startup check for `VLLM_FLOAT32_MATMUL_PRECISION=high` +
    `VLLM_BATCH_INVARIANT=1` (M8).

    `gpu_worker.py:226` calls legacy `torch.set_float32_matmul_precision("high")`,
    then `batch_invariant.py:1529` sets new `fp32_precision="ieee"` without
    updating legacy state; `nvidia/model.py:462` reading `allow_tf32` triggers
    PyTorch's `TORCH_CHECK(legacy_allow_tf32 == allow_tf32_new)` crash.
    """
    request.applymarker(
        pytest.mark.xfail(
            raises=Float32PrecisionStartupFailure,
            strict=True,
            reason=(
                "Muse Spark BI (M8): VLLM_FLOAT32_MATMUL_PRECISION=high + "
                "VLLM_BATCH_INVARIANT=1 crashes at nvidia/model.py:462 when "
                "reading torch.backends.cuda.matmul.allow_tf32"
            ),
        )
    )
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setenv("VLLM_FLOAT32_MATMUL_PRECISION", "high")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)

    capfd.readouterr()
    try:
        llm = _build_llm(
            tiny_bf16_dir,
            backend="TRITON_ATTN",
            fa_version=None,
            chunked=False,
            max_num_seqs=8,
            precision="bf16",
            enable_prefix_caching=False,
        )
    except Exception as exc:
        captured = capfd.readouterr()
        combined = f"{type(exc).__name__}: {exc}\n{captured.out}\n{captured.err}"
        if any(
            needle in combined
            for needle in (
                "allow_tf32",
                "fp32_precision",
                "legacy_allow_tf32",
                "set_float32_matmul_precision",
            )
        ):
            raise Float32PrecisionStartupFailure(
                f"[muse-bi-m8] {type(exc).__name__}: {exc}"
            ) from exc
        if captured.err:
            print(captured.err)
        raise

    try:
        state = llm.collective_rpc(engine_bi_state)[0]
        assert_engine_bi_state(
            state,
            expect_bi=True,
            backend="TRITON_ATTN",
            fa_version=None,
            precision="bf16",
        )
    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()


@skip_unsupported
@pytest.mark.timeout(120)
def test_muse_spark_fp32_logits_head_batch_invariance(monkeypatch: pytest.MonkeyPatch):
    """Direct GPU probe for `LogitsProcessor._apply_head` with
    `head_dtype=torch.float32` (M7): `torch.mm(..., out_dtype=torch.float32)`
    is not overridden by `enable_batch_invariant_mode` on SM90/SM100."""
    import vllm.model_executor.determinism.batch_invariant as bi_mod
    from vllm import _custom_ops as ops

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    bi_mod.init_batch_invariance()
    assert bi_mod._batch_invariant_MODE

    gen = torch.Generator(device="cuda").manual_seed(20261207)
    hidden = torch.randn((64, 8192), dtype=torch.bfloat16, device="cuda", generator=gen)
    weight = torch.randn(
        (TINY_VOCAB_SIZE, 8192), dtype=torch.bfloat16, device="cuda", generator=gen
    ) * (20.0 * (8192**-0.5))

    def head_fp32(x: torch.Tensor) -> torch.Tensor:
        logits = torch.mm(x, weight.t(), out_dtype=torch.float32)
        return ops.muse_spark_mul_tanh_soft_cap(logits, 0.17677669529663687, 20.0)

    ref = head_fp32(hidden[:1])
    batched = head_fp32(hidden)[:1]
    diff = (ref.view(torch.int32) != batched.view(torch.int32)).sum().item()
    max_d = (ref - batched).abs().max().item()
    res = "equal" if diff == 0 else "differs"
    print(
        f"[muse-bi] fp32_logits_head_m1_vs_m64 result={res} "
        f"logprobs_differ={diff}/{TINY_VOCAB_SIZE} max_abs_dlogprob={max_d:.3e}"
    )
    if diff:
        raise BatchInvarianceMismatch(
            f"LogitsProcessor head_dtype=float32 drifted between M=1 and M=64 "
            f"({diff}/{TINY_VOCAB_SIZE} elements, max_abs={max_d:.3e})"
        )


@skip_unsupported
@pytest.mark.timeout(600)
def test_muse_spark_bi_off_negative_control(
    tiny_bf16_dir, monkeypatch: pytest.MonkeyPatch
):
    """Negative control: with `VLLM_BATCH_INVARIANT=0`, the harness MUST detect
    numerical drift across BS=1 vs BS=64 and prefix-cache hit vs miss, proving
    the bitwise comparisons cannot pass vacuously."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)

    backend = "FLASH_ATTN" if "FLASH_ATTN" in MUSE_ATTN_BACKENDS else "TRITON_ATTN"
    llm = _build_llm(
        tiny_bf16_dir,
        backend=backend,
        fa_version=None,
        chunked=False,
        max_num_seqs=MAX_NUM_SEQS,
        precision="bf16",
        enable_prefix_caching=True,
    )
    try:
        state = llm.collective_rpc(engine_bi_state)[0]
        assert_engine_bi_state(
            state,
            expect_bi=False,
            backend=backend,
            fa_version=None,
            precision="bf16",
        )

        rng = random.Random(f"{os.getenv('VLLM_TEST_SEED', '12345')}-negctl")
        targets = [_rand_token_ids(rng, n) for n in (48, 96, 300, 340)]
        fillers = [_rand_token_ids(rng, rng.randint(120, 180)) for _ in range(60)]

        def score_params(prompt_len: int) -> SamplingParams:
            return SamplingParams(
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                ignore_eos=True,
                logprobs=0,
                prompt_logprobs=0,
                prompt_logprob_start=max(0, prompt_len - PROMPT_LOGPROB_TAIL),
            )

        plain = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True)

        alone = []
        for p in targets:
            assert llm.reset_prefix_cache()
            out = llm.generate(
                [TokensPrompt(prompt_token_ids=p)],
                [score_params(len(p))],
                use_tqdm=False,
            )[0]
            assert out.num_cached_tokens == 0
            alone.append(_trace(out, expect_prompt_logprobs=True))

        assert llm.reset_prefix_cache()
        batch_prompts = [TokensPrompt(prompt_token_ids=p) for p in [*targets, *fillers]]
        batch_params = [score_params(len(p)) for p in targets] + [plain] * len(fillers)
        outs = llm.generate(batch_prompts, batch_params, use_tqdm=False)

        diffs = 0
        for i, ref in enumerate(alone):
            equal, line = _compare_traces(
                f"negctl-bi-off-bs64-t{i}",
                ref,
                _trace(outs[i], expect_prompt_logprobs=True),
            )
            print(line)
            if not equal:
                diffs += 1

        # Also exercise a prefix-cache hit vs miss pair with BI OFF.
        block = llm.llm_engine.vllm_config.cache_config.block_size
        prefix_len = PREFIX_TOKENS // block * block
        shared = _rand_token_ids(rng, prefix_len)
        suffix = _rand_token_ids(rng, SUFFIX_TOKENS)
        pc_target = shared + suffix
        pc_sp = SamplingParams(
            temperature=0.0,
            max_tokens=MAX_TOKENS,
            ignore_eos=True,
            logprobs=0,
            prompt_logprobs=0,
            prompt_logprob_start=prefix_len,
            skip_reading_prefix_cache=False,
        )
        assert llm.reset_prefix_cache()
        pc_miss = llm.generate(
            [TokensPrompt(prompt_token_ids=pc_target)], [pc_sp], use_tqdm=False
        )[0]
        assert pc_miss.num_cached_tokens == 0
        assert llm.reset_prefix_cache()
        llm.generate([TokensPrompt(prompt_token_ids=shared)], [plain], use_tqdm=False)
        pc_hit = llm.generate(
            [TokensPrompt(prompt_token_ids=pc_target)], [pc_sp], use_tqdm=False
        )[0]
        assert pc_hit.num_cached_tokens == prefix_len
        equal, line = _compare_traces(
            "negctl-bi-off-prefix-aligned",
            _trace(pc_miss, expect_prompt_logprobs=True),
            _trace(pc_hit, expect_prompt_logprobs=True),
        )
        print(line)
        if not equal:
            diffs += 1

        assert diffs > 0, (
            "BI-off negative control matched bitwise on all BS=1 vs BS=64 and "
            "prefix-cache hit/miss checks; the harness failed to detect drift."
        )
    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()
