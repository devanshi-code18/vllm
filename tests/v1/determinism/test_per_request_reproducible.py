# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`--reproducible per-request`: only requests that ask pay for invariance."""

import contextlib
import random

import pytest
import torch
from utils import _extract_step_logprobs, skip_unsupported

import vllm.envs as envs
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


@pytest.fixture(autouse=True)
def enable_batch_invariant_mode(monkeypatch: pytest.MonkeyPatch):
    """Override the directory fixture: per-request mode runs without the env."""
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)


@skip_unsupported
@pytest.mark.timeout(900)
@pytest.mark.parametrize("backend", ["FLASH_ATTN", "TRITON_ATTN"])
def test_reproducible_request_alone_vs_mixed_default_batch(backend: str):
    """A reproducible request decodes the same bits alone and next to default
    requests (mixed prefill chunks, eager and CUDA graph steps), while the
    default requests of the same server stay on the default kernels."""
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
