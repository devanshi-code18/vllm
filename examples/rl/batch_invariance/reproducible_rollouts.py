# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""On-policy RL needs the sampler's logprobs to equal a recompute of the same
tokens. This example samples rollouts as reproducible requests next to
default traffic (`--reproducible per-request`), recomputes each rollout's
logprobs in a single prefill with vLLM (`prompt_logprobs`), and checks that
the two are bitwise equal. Steps that carry a rollout run every request in
them, default ones included, on batch-invariant kernels; other steps keep
the default kernels.

Docs: https://docs.vllm.ai/en/latest/features/reproducible_requests.html

Run: python examples/rl/batch_invariance/reproducible_rollouts.py
(on B200, the default attention backend is not batch-invariant, so the
script picks FLASH_ATTN explicitly).
"""

import random

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


def main():
    llm = LLM(
        model="Qwen/Qwen3-1.7B",
        reproducible="per-request",
        attention_config={"backend": "FLASH_ATTN"},
        max_model_len=2048,
        gpu_memory_utilization=0.5,
    )
    tokenizer = llm.get_tokenizer()
    rng = random.Random(0)

    questions = [
        "What is 17 * 23? Think step by step.",
        "Name three prime numbers greater than 50.",
        "Explain why the sky is blue in two sentences.",
        "Write a haiku about gradient descent.",
    ]
    rollout_prompts = [tokenizer.encode(q) for q in questions]
    # Unrelated traffic in the same batches, with default sampling.
    other_prompts = [
        [rng.randint(1000, 30000) for _ in range(rng.randint(16, 600))]
        for _ in range(12)
    ]

    # Sampled rollouts: a seed per request; top_p/top_k stay off until the
    # top-k/top-p kernel is batch-invariant.
    rollout_params = [
        SamplingParams(
            temperature=1.0,
            seed=i,
            max_tokens=64,
            logprobs=0,
            reproducible=True,
        )
        for i in range(len(rollout_prompts))
    ]
    other_params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=128)

    outputs = llm.generate(
        [TokensPrompt(prompt_token_ids=p) for p in rollout_prompts + other_prompts],
        rollout_params + [other_params] * len(other_prompts),
        use_tqdm=False,
    )

    # Recompute: one prefill over prompt + completion per rollout, next to
    # other traffic again. prompt_logprobs=0 returns the logprob of each
    # actual token.
    sequences, sampled = [], []
    for prompt, output in zip(rollout_prompts, outputs):
        completion = output.outputs[0]
        sequences.append(prompt + list(completion.token_ids))
        sampled.append(
            [
                lp[tok].logprob
                for tok, lp in zip(completion.token_ids, completion.logprobs)
            ]
        )
    score = SamplingParams(
        temperature=0.0, max_tokens=1, prompt_logprobs=0, reproducible=True
    )
    rescored = llm.generate(
        [TokensPrompt(prompt_token_ids=s) for s in sequences + other_prompts],
        [score] * len(sequences) + [other_params] * len(other_prompts),
        use_tqdm=False,
    )

    num_equal = num_tokens = 0
    for prompt, seq, sampled_lps, output in zip(
        rollout_prompts, sequences, sampled, rescored
    ):
        recomputed = [
            output.prompt_logprobs[pos][seq[pos]].logprob
            for pos in range(len(prompt), len(seq))
        ]
        num_equal += sum(a == b for a, b in zip(sampled_lps, recomputed))
        num_tokens += len(sampled_lps)
        max_diff = max(abs(a - b) for a, b in zip(sampled_lps, recomputed))
        print(f"rollout of {len(sampled_lps)} tokens: max |diff| {max_diff:.3e}")
    print(f"{num_equal}/{num_tokens} sampled logprobs equal the recompute")
    assert num_equal == num_tokens


if __name__ == "__main__":
    main()
