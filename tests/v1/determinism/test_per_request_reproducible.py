# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`--reproducible per-request`: only requests that ask pay for invariance."""

import contextlib
import random

import pytest
import torch
from utils import _extract_step_logprobs, skip_if_not_cuda

import vllm.envs as envs
from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.inputs import TokensPrompt


@pytest.fixture(autouse=True)
def enable_batch_invariant_mode(monkeypatch: pytest.MonkeyPatch):
    """Override the directory fixture: per-request mode runs without the env."""
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)


@skip_if_not_cuda
@pytest.mark.timeout(900)
@pytest.mark.parametrize("backend", ["FLASH_ATTN", "TRITON_ATTN"])
def test_reproducible_request_alone_vs_mixed_default_batch(backend: str):
    """A reproducible request decodes the same bits alone and next to default
    requests (mixed prefill chunks, eager and CUDA graph steps)."""
    rng = random.Random(12345)

    def prompt(num_tokens: int) -> TokensPrompt:
        ids = [rng.randint(1000, 30000) for _ in range(num_tokens)]
        return TokensPrompt(prompt_token_ids=ids)

    targets = [prompt(rng.randint(32, 700)) for _ in range(6)]
    fillers = [prompt(rng.randint(32, 1500)) for _ in range(12)]
    max_tokens = 24
    repro = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        logprobs=1,
        ignore_eos=True,
        reproducible=True,
    )
    default = SamplingParams(temperature=0.7, max_tokens=64, ignore_eos=True)
    llm = LLM(
        model="Qwen/Qwen3-1.7B",
        attention_config={"backend": backend},
        reproducible="per-request",
        max_model_len=2048,
        max_num_batched_tokens=512,
        max_num_seqs=len(targets) + len(fillers),
        gpu_memory_utilization=0.4,
    )
    try:
        alone = [
            _extract_step_logprobs(llm.generate([p], repro, use_tqdm=False)[0])
            for p in targets
        ]
        prompts = [p for pair in zip(targets, fillers) for p in pair]
        prompts += fillers[len(targets) :]
        params = [repro, default] * len(targets)
        params += [default] * (len(fillers) - len(targets))
        outputs = llm.generate(prompts, params, use_tqdm=False)
        batched = [_extract_step_logprobs(o) for o in outputs[: 2 * len(targets) : 2]]
    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()

    for i, ((lp1, tok1), (lpN, tokN)) in enumerate(zip(alone, batched)):
        assert tok1 == tokN, f"Prompt {i}: tokens differ: {tok1} vs {tokN}"
        assert torch.equal(lp1, lpN), (
            f"Prompt {i}: logprobs differ alone vs batched; "
            f"max abs diff {(lp1 - lpN).abs().max():.3e}"
        )


@skip_if_not_cuda
@pytest.mark.timeout(900)
def test_default_cache_salt_cannot_reach_reproducible_blocks():
    """Reproducible requests hash their prefix blocks under their own key, not
    a `cache_salt` suffix, so no salt a default request sends (the same salt,
    or one ending in "\\x00reproducible") makes them read KV written by
    default steps."""
    rng = random.Random(0)
    ids = [rng.randint(1000, 30000) for _ in range(512)]
    repro = SamplingParams(
        temperature=0.0, max_tokens=8, logprobs=1, ignore_eos=True, reproducible=True
    )
    default = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
    llm = LLM(
        model="Qwen/Qwen3-1.7B",
        attention_config={"backend": "FLASH_ATTN"},
        reproducible="per-request",
        max_model_len=2048,
        gpu_memory_utilization=0.4,
    )

    def run(params: SamplingParams, cache_salt: str | None):
        prompt = TokensPrompt(prompt_token_ids=ids)
        if cache_salt is not None:
            prompt["cache_salt"] = cache_salt
        (output,) = llm.generate([prompt], params, use_tqdm=False)
        return output.num_cached_tokens, _extract_step_logprobs(output)

    try:
        for salt in ("victim", None):
            assert llm.reset_prefix_cache()
            _, (cold_lp, cold_tok) = run(repro, salt)
            assert llm.reset_prefix_cache()
            for default_salt in (salt, f"{salt or ''}\x00reproducible"):
                run(default, default_salt)
            num_cached, after_default = run(repro, salt)
            assert num_cached == 0, f"salt={salt!r}: hit {num_cached} default tokens"
            num_cached, warm = run(repro, salt)
            assert num_cached > 0, f"salt={salt!r}: reproducible blocks not shared"
            for name, (lp, tok) in [("after default", after_default), ("warm", warm)]:
                assert tok == cold_tok, f"salt={salt!r}, {name}: tokens differ"
                assert torch.equal(lp, cold_lp), (
                    f"salt={salt!r}, {name}: logprobs differ from cold; "
                    f"max abs diff {(lp - cold_lp).abs().max():.3e}"
                )
    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()


@skip_if_not_cuda
@pytest.mark.timeout(900)
def test_reproducible_prefix_namespace_under_mixed_load():
    """Reproducible and default requests that share prompt prefixes, batched
    together: a reproducible request hits only blocks other reproducible
    requests wrote and decodes the bits of a cold run alone, whatever it is
    batched with; default requests keep their own hits and never reach
    reproducible blocks."""
    rng = random.Random(2)
    llm = LLM(
        model="Qwen/Qwen3-1.7B",
        attention_config={"backend": "FLASH_ATTN"},
        reproducible="per-request",
        max_model_len=2048,
        max_num_batched_tokens=512,
        max_num_seqs=64,
        gpu_memory_utilization=0.4,
    )
    block_size = llm.llm_engine.vllm_config.cache_config.block_size
    repro = SamplingParams(
        temperature=0.0, max_tokens=16, logprobs=1, ignore_eos=True, reproducible=True
    )
    default = SamplingParams(temperature=0.7, max_tokens=32, ignore_eos=True)
    # A distinct first suffix token per prompt: prompts share only the prefix.
    first_tokens = iter(range(30001, 31000))

    def tokens(n: int) -> list[int]:
        return [rng.randint(1000, 30000) for _ in range(n)]

    prefixes = [tokens(n) for n in (4 * block_size, 7 * block_size - 1, 643, 1000)]
    hits = [len(p) // block_size * block_size for p in prefixes]

    def prompts(per_prefix: int) -> list[list[int]]:
        return [
            p + [next(first_tokens)] + tokens(rng.randint(16, 90))
            for p in prefixes
            for _ in range(per_prefix)
        ]

    def generate(batch: list[tuple[list[int], SamplingParams]]):
        order = rng.sample(range(len(batch)), len(batch))
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=batch[i][0]) for i in order],
            [batch[i][1] for i in order],
            use_tqdm=False,
        )
        return [o for _, o in sorted(zip(order, outputs))]

    def check_bits(output, ref, name: str):
        lp, tok = _extract_step_logprobs(output)
        assert tok == ref[1], f"{name}: tokens differ from cold"
        assert torch.equal(lp, ref[0]), (
            f"{name}: logprobs differ from cold; "
            f"max abs diff {(lp - ref[0]).abs().max():.3e}"
        )

    try:
        repro_ids = prompts(2)
        cold = []
        for ids in repro_ids:
            assert llm.reset_prefix_cache()
            (output,) = generate([(ids, repro)])
            cold.append(_extract_step_logprobs(output))
        assert llm.reset_prefix_cache()
        generate([(ids, default) for ids in prompts(1)])

        # Default blocks for every prefix are cached: reproducible requests
        # miss them, then hit the blocks the first round wrote.
        for round_ in (0, 1):
            batch = [(ids, repro) for ids in repro_ids[round_::2]]
            batch += [(ids, default) for ids in prompts(6)]
            outputs = generate(batch)
            for k, output in enumerate(outputs[: len(prefixes)]):
                expected = hits[k] if round_ else 0
                assert output.num_cached_tokens == expected, (
                    f"round {round_}, prefix {k}: reproducible request hit "
                    f"{output.num_cached_tokens} tokens, expected {expected}"
                )
                check_bits(output, cold[2 * k + round_], f"round {round_}, prefix {k}")
            assert [o.num_cached_tokens for o in outputs[len(prefixes) :]] == [
                h for h in hits for _ in range(6)
            ], f"round {round_}: default requests lost their prefix hits"

        # Only reproducible blocks are cached: default requests miss them.
        assert llm.reset_prefix_cache()
        for i, output in enumerate(generate([(ids, repro) for ids in repro_ids])):
            check_bits(output, cold[i], f"all-reproducible batch, request {i}")
        outputs = generate([(ids, default) for ids in prompts(1)])
        assert [o.num_cached_tokens for o in outputs] == [0] * len(prefixes), (
            "default requests hit reproducible blocks"
        )
    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()


def _cudagraph_memory_estimate(worker) -> int:
    """Runs on the worker: the CUDA graph memory reserved before KV sizing."""
    return worker.cudagraph_memory_estimate


@skip_if_not_cuda
@pytest.mark.timeout(900)
def test_kv_cache_sizing_counts_invariant_graphs(monkeypatch: pytest.MonkeyPatch):
    """Per-request mode captures a second CUDA graph set (same descriptors,
    batch-invariant kernels). Where the KV cache is sized from a profiling
    estimate (extensible KV cache off or unsupported), the estimate must count
    it, or the second set comes out of the memory headroom."""
    # collective_rpc ships the function to the EngineCore process.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    estimates = {}
    for mode in ("off", "per-request"):
        llm = LLM(
            model="Qwen/Qwen3-0.6B",
            attention_config={"backend": "FLASH_ATTN"},
            reproducible=mode,
            max_model_len=2048,
            gpu_memory_utilization=0.4,
            # The extensible KV cache is sized after capture, without an estimate.
            enable_extensible_kv_cache=False,
        )
        try:
            (estimates[mode],) = llm.collective_rpc(_cudagraph_memory_estimate)
        finally:
            with contextlib.suppress(Exception):
                llm.llm_engine.engine_core.shutdown()
            del llm
            cleanup_dist_env_and_memory()
    assert estimates["off"] > 0
    # The second set costs about as much as the first (B200, Qwen3-8B: 1.51 vs
    # 1.49 GiB), so counting it about doubles the estimate.
    assert estimates["per-request"] > 1.5 * estimates["off"], estimates
