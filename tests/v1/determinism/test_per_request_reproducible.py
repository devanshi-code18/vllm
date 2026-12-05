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
        enable_prefix_caching=False,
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
