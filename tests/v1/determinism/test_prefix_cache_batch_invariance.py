# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Under VLLM_BATCH_INVARIANT=1, a prefix-cache hit must give the same bits as a
cold miss, on every attention backend that reports batch invariance."""

import contextlib
import os
import random

import pytest
import torch
from utils import BACKENDS, TEST_MODEL, skip_unsupported

import vllm.envs as envs
from vllm import LLM, SamplingParams
from vllm.config import get_layers_from_vllm_config
from vllm.inputs import TokensPrompt
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.platforms import current_platform
from vllm.v1.attention.backends.fa_utils import flash_attn_supports_mla

# Each mixes sliding-window (128 tokens) and full-attention layers, with sinks.
GRANITE_SWA = "ibm-granite/granite-swash-2b"
GPT_OSS = "openai/gpt-oss-20b"
MLA_MODEL = "deepseek-ai/DeepSeek-V2-Lite-Chat"
IS_HOPPER = current_platform.is_cuda() and current_platform.is_device_capability(90)
MAX_MODEL_LEN = 2048
# Not a multiple of any block size, so chunk starts differ between hit and miss.
CHUNKED_PREFILL_BUDGET = 197
PREFIX_TOKENS = 1024
SUFFIX_TOKENS = 300
MAX_TOKENS = 16


class HitMissMismatch(AssertionError):
    """The hit and the miss returned different bits."""


def _engines() -> list[tuple[str, str, int | None]]:
    """(model, backend, flash_attn_version) for each batch-invariant backend."""
    swa_backends = [b for b in ("FLASH_ATTN", "TRITON_ATTN") if b in BACKENDS]
    swa_models = [GRANITE_SWA]
    if current_platform.is_cuda() and current_platform.has_device_capability(90):
        swa_models.append(GPT_OSS)
    # Under batch invariance FLASH_ATTN runs FA3 on Hopper and FA2 elsewhere
    # (FA4 falls back). FA2 has no sinks, so the sliding-window models need FA3.
    engines: list[tuple[str, str, int | None]] = [
        (TEST_MODEL, b, None) for b in BACKENDS
    ]
    engines += [
        (m, b, None)
        for m in swa_models
        for b in swa_backends
        if IS_HOPPER or b != "FLASH_ATTN"
    ]
    if IS_HOPPER and "FLASH_ATTN" in BACKENDS:
        engines.append((TEST_MODEL, "FLASH_ATTN", 2))
    # TRITON_MLA, the other batch-invariant MLA backend, turns prefix caching
    # off under batch invariance, so it has no hit to compare.
    if IS_HOPPER and flash_attn_supports_mla():
        engines.append((MLA_MODEL, "FLASH_ATTN_MLA", None))
    return engines


def _known_failure(
    model: str, backend: str, flash_attn_version: int | None, chunked: bool
):
    # FA3 sliding-window prefill bits depend on where the chunk starts. Granite's
    # whole-prompt hits start on an FA3 query-tile boundary, so only chunks move it.
    if (
        IS_HOPPER
        and backend == "FLASH_ATTN"
        and flash_attn_version is None
        and (model == GPT_OSS or (model == GRANITE_SWA and chunked))
    ):
        return "https://github.com/vllm-project/vllm/issues/70717"
    return None


ENGINES = [
    pytest.param(
        (model, backend, version, chunked),
        id=f"{model.split('/')[-1]}-{backend}{'-fa2' if version else ''}-"
        f"{'chunked' if chunked else 'whole'}",
    )
    for model, backend, version in _engines()
    for chunked in (False, True)
]


def _engine_state(worker) -> dict:
    """Runs in the engine core: its batch invariance flag and attention backends."""
    layers = get_layers_from_vllm_config(
        worker.model_runner.vllm_config,
        AttentionLayerBase,  # type: ignore[type-abstract]
    )
    backends = set()
    for layer in layers.values():
        name = layer.get_attn_backend().get_name()
        fa = getattr(layer.impl, "vllm_flash_attn_version", None)
        backends.add(f"{name}-fa{fa}" if fa else name)
    return {"batch_invariant": envs.VLLM_BATCH_INVARIANT, "backends": sorted(backends)}


@pytest.fixture(scope="module", params=ENGINES)
def engine(request):
    model, backend, version, chunked = request.param
    attention_config: dict = {"backend": backend}
    if version is not None:
        attention_config["flash_attn_version"] = version
    backends = [backend]
    if backend == "FLASH_ATTN":
        backends = [f"FLASH_ATTN-fa{version or (3 if IS_HOPPER else 2)}"]
    expected = {"batch_invariant": True, "backends": backends}
    # conftest's autouse fixture is function-scoped, so it runs only after this
    # engine is built. collective_rpc needs insecure serialization for callables.
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("VLLM_BATCH_INVARIANT", "1")
        mp.setattr(envs, "VLLM_BATCH_INVARIANT", True)
        mp.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        llm = LLM(
            model=model,
            max_model_len=MAX_MODEL_LEN,
            max_num_seqs=16,
            enable_prefix_caching=True,
            enable_chunked_prefill=chunked,
            max_num_batched_tokens=CHUNKED_PREFILL_BUDGET if chunked else MAX_MODEL_LEN,
            gpu_memory_utilization=float(
                os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.5")
            ),
            attention_config=attention_config,
        )
        try:
            state = llm.collective_rpc(_engine_state)[0]
            if state != expected:
                pytest.fail(f"engine core runs {state}, expected {expected}")
            yield llm, request.param
        finally:
            with contextlib.suppress(Exception):
                llm.llm_engine.engine_core.shutdown()


def _trace(out) -> list[tuple[int, int, float]]:
    """(position, token id, logprob) for each scored prompt row and decode step."""
    rows = [
        (i, tid, lps[tid].logprob)
        for i, (tid, lps) in enumerate(zip(out.prompt_token_ids, out.prompt_logprobs))
        if lps is not None
    ]
    gen = out.outputs[0]
    start = len(out.prompt_token_ids)
    rows += [
        (start + i, tid, lps[tid].logprob)
        for i, (tid, lps) in enumerate(zip(gen.token_ids, gen.logprobs))
    ]
    return rows


@skip_unsupported
@pytest.mark.timeout(900)
@pytest.mark.parametrize("case", ["aligned", "mid_block", "resend", "batched"])
def test_prefix_cache_hit_matches_miss(engine, case, request):
    """Every scored prompt row and every decode step of a hit must be bitwise
    equal to a cold, unbatched miss of the same prompt.

    aligned: the shared prefix ends on a block boundary.
    mid_block: it ends half a block later, so part of a shared block is
        recomputed.
    resend: the same prompt is sent again.
    batched: the prefix is cached inside one batch and hit inside another,
        next to other prefills and decodes.
    """
    llm, (model, backend, version, chunked) = engine
    if issue := _known_failure(model, backend, version, chunked):
        request.applymarker(
            pytest.mark.xfail(raises=HitMissMismatch, strict=True, reason=issue)
        )
    block = llm.llm_engine.vllm_config.cache_config.block_size
    rng = random.Random(f"{os.getenv('VLLM_TEST_SEED', '12345')}-{case}")

    def ids(n: int) -> list[int]:
        return [rng.randint(1000, 30000) for _ in range(n)]

    def fillers() -> list[TokensPrompt]:
        if case != "batched":
            return []
        return [
            TokensPrompt(prompt_token_ids=ids(rng.randint(200, 1400))) for _ in range(6)
        ]

    prefix = PREFIX_TOKENS // block * block + (block // 2 if case == "mid_block" else 0)
    shared, suffix = ids(prefix), ids(SUFFIX_TOKENS)
    target = shared + suffix
    # With prefix_cache_retention_interval=0 (the default), sliding-window groups
    # cache only the window ending at the prompt's end, so a warm-up that runs
    # past the prefix leaves them no blocks to hit at the prefix.
    warm = target if case == "resend" else shared
    # Rows from here on are scored; the cache may serve whole blocks before it.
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

    def generate(prompt: list[int], params: SamplingParams, others: list):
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
    assert hit.num_cached_tokens == expected_hit, (hit.num_cached_tokens, expected_hit)

    ref, got = _trace(miss), _trace(hit)
    assert [r[0] for r in ref] == [r[0] for r in got]
    same_token = [a[1] == b[1] for a, b in zip(ref, got)]
    n = same_token.index(False) if False in same_token else len(ref)
    lp_ref = torch.tensor([r[2] for r in ref[:n]])
    lp_got = torch.tensor([r[2] for r in got[:n]])
    differ = (lp_ref != lp_got).nonzero().flatten().tolist()
    max_delta = (lp_ref - lp_got).abs().max().item() if n else 0.0
    line = (
        f"[bi-prefix-cache] {request.node.callspec.id} block={block} "
        f"cached={hit.num_cached_tokens} rows={len(ref)} "
        f"result={'equal' if n == len(ref) and not differ else 'differs'} "
        f"logprobs_differ={len(differ)}/{n} "
        f"first_position={ref[differ[0]][0] if differ else None} "
        f"first_token_diff={ref[n][0] if n < len(ref) else None} "
        f"max_abs_dlogprob={max_delta:.3e}"
    )
    print(line)
    if n < len(ref) or differ:
        raise HitMissMismatch(line)
