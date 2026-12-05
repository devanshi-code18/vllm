# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure what reproducible requests cost a server that also runs default
traffic (`vllm serve --reproducible per-request`).

Keeps `--concurrency` streaming completions requests in flight with fixed
prompt and output lengths, and marks each request reproducible with
probability `--fraction` (the same requests in every run, from `--seed`).
Prints output tokens/s, and time to first token (TTFT) and time per output
token (TPOT) for reproducible and default requests.
Prompts are random words (256 words are ~1,220 Qwen3 tokens: Qwen splits
digits into single tokens), new in every run, so the prefix cache never hits.

Example:
    vllm serve Qwen/Qwen3-8B --reproducible per-request \\
        --attention-backend FLASH_ATTN
    python benchmarks/benchmark_reproducible_traffic.py \\
        --model Qwen/Qwen3-8B --fractions 0,0.01,1

A step that schedules a reproducible request runs every request in it on
batch-invariant kernels, so the cost grows with the share of steps that carry
one: about 1 - (1 - fraction) ** concurrency.

"""

import argparse
import asyncio
import json
import random
import statistics
import time

import aiohttp


async def one_request(session, args, prompt: str, reproducible: bool, out: list):
    body = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": args.output_len,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reproducible:
        body["reproducible"] = True
    start = time.perf_counter()
    first = last = None
    num_tokens = 0
    async with session.post(args.url, json=body) as response:
        if response.status != 200:
            raise RuntimeError(f"{response.status}: {await response.text()}")
        async for raw in response.content:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[len("data:") :])
            if chunk["choices"] and chunk["choices"][0].get("text"):
                last = time.perf_counter()
                first = first or last
            if chunk.get("usage"):
                # A lagging client gets several tokens per chunk: count them
                # from the final usage chunk.
                num_tokens = chunk["usage"]["completion_tokens"]
    assert first is not None and last is not None
    tpot = (last - first) / max(num_tokens - 1, 1)
    out.append((reproducible, first - start, tpot, num_tokens))


async def run(args, fraction: float) -> dict:
    words = [f"w{i}" for i in range(5000)]
    prompt_rng = random.Random(time.time_ns())
    num_warmup = min(args.concurrency, args.num_requests)
    prompts = [
        " ".join(prompt_rng.choices(words, k=args.input_len))
        for _ in range(args.num_requests + num_warmup)
    ]
    warmup_prompts, prompts = prompts[args.num_requests :], prompts[: args.num_requests]
    repro_rng = random.Random(args.seed)
    reproducible = [repro_rng.random() < fraction for _ in prompts]
    results: list = []
    limit = asyncio.Semaphore(args.concurrency)
    timeout = aiohttp.ClientTimeout(total=3600)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:

        async def bounded(i: int):
            async with limit:
                await one_request(session, args, prompts[i], reproducible[i], results)

        # Warm up both kinds of step (and their JIT kernels) at the measured
        # prompt length before timing.
        warmup = argparse.Namespace(**{**vars(args), "output_len": 8})
        await asyncio.gather(
            *(
                one_request(session, warmup, p, i % 2 == 1 and fraction > 0, [])
                for i, p in enumerate(warmup_prompts)
            )
        )
        start = time.perf_counter()
        await asyncio.gather(*(bounded(i) for i in range(len(prompts))))
        wall = time.perf_counter() - start
    row = {
        "fraction": fraction,
        "out_tok_s": sum(r[3] for r in results) / wall,
        "num_reproducible": sum(reproducible),
    }
    for name, is_repro in (("reproducible", True), ("default", False)):
        sel = [r for r in results if r[0] == is_repro]
        if sel:
            row[f"{name}_ttft_ms_p50"] = 1000 * statistics.median(r[1] for r in sel)
            row[f"{name}_tpot_ms_mean"] = 1000 * statistics.mean(r[2] for r in sel)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://localhost:8000/v1/completions")
    parser.add_argument("--model", required=True)
    parser.add_argument("--fractions", default="0,0.01,1")
    parser.add_argument("--num-requests", type=int, default=256)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--input-len", type=int, default=256, help="words")
    parser.add_argument("--output-len", type=int, default=256, help="tokens")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = [asyncio.run(run(args, float(f))) for f in args.fractions.split(",")]
    base = rows[0]["out_tok_s"]
    for row in rows:
        row["vs_first"] = row["out_tok_s"] / base - 1
        print(json.dumps(row))


if __name__ == "__main__":
    main()
