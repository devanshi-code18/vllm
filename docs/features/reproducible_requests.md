# Reproducible Requests

A request can ask for output bits that do not depend on which other requests share its batch, how many there are, how its prompt is split into prefill chunks, or whether its prefix comes from the prefix cache. vLLM then runs every step that carries such a request on batch-invariant kernels. Steps without one keep the default, faster kernels; default requests that share a step with a reproducible one run that step on the batch-invariant kernels too.

This is the per-request form of [batch invariance](batch_invariance.md), which, with `VLLM_BATCH_INVARIANT=1`, runs every step of the server on batch-invariant kernels.

Uses:

- **On-policy RL**: the sampler's logprobs must equal a recompute of the same tokens bit for bit, while the same server keeps serving other traffic. See [examples/rl/batch_invariance/reproducible_rollouts.py](../../examples/rl/batch_invariance/reproducible_rollouts.py).
- **Evals and debugging**: rerun one request and get the same tokens and logprobs, so a difference means a change, not noise.

## What Is Guaranteed

A request with `reproducible=True` produces the same token ids and logprobs every time it runs with the same model, the same vLLM, PyTorch, Triton and CUDA versions, the same server flags and the same GPU type: alone, next to any other requests, at any batch size, and with or without a prefix-cache hit. Greedy requests and seeded sampled requests both qualify.

Not guaranteed:

- the same bits on a different GPU type or software version;
- the same bits as `VLLM_BATCH_INVARIANT=1` (`--reproducible all`) where that mode runs `torch.compile` (models outside the tuned batch-invariant matmul tables): per-request steps run uncompiled;
- anything for requests without `reproducible=True`.

## How to Enable

Start the server in per-request mode:

```bash
vllm serve Qwen/Qwen3-8B --reproducible per-request
```

On GPUs whose default attention backend is not batch-invariant (on B200, `FLASHINFER`), the server refuses to start until `--attention-backend` names one that is, such as `FLASH_ATTN`, because default traffic then runs that backend too:

```bash
vllm serve Qwen/Qwen3-8B --reproducible per-request --attention-backend FLASH_ATTN
```

Then ask for it per request:

```python
from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
response = client.completions.create(
    model="Qwen/Qwen3-8B",
    prompt="The future of AI is",
    max_tokens=100,
    temperature=0.7,
    seed=42,
    # Qwen3's generation config sets top_p=0.95 and top_k=20; a reproducible
    # request must turn both off (see Request Rules).
    top_p=1.0,
    extra_body={"reproducible": True, "top_k": 0},
)
```

Offline:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-8B",
    reproducible="per-request",
    attention_config={"backend": "FLASH_ATTN"},  # needed on B200
)
params = SamplingParams(temperature=0.0, max_tokens=100, reproducible=True)
outputs = llm.generate(["The future of AI is"], params)
```

`--reproducible` takes `off` (default: requests with `reproducible=True` get a 400), `per-request`, or `all` (every request, the same as `VLLM_BATCH_INVARIANT=1`, which must be set at launch).

## Request Rules

A server answers a reproducible request with a 400 instead of answering without the guarantee when:

- it runs with `--reproducible off`;
- the request samples (`temperature > 0`, including a temperature from the model's generation config) without a `seed`;
- it sets `top_p < 1` or `top_k > 0`, including values from the generation config: the top-k/top-p kernel is not batch-invariant yet ([#71823](https://github.com/vllm-project/vllm/pull/71823));
- it uses beam search, or it is a streaming-input session.

## Interactions

- **Prefix caching** stays on. Reproducible requests hash their prefix blocks under their own key, so they share blocks only with other reproducible requests, and a default request cannot reach those blocks with any `cache_salt`. A prefix-cache hit gives the same bits as a miss.
- **Attention backends**: `FLASH_ATTN` and `TRITON_ATTN`. On Blackwell GPUs (B200), where `FLASH_ATTN` runs FlashAttention 4 (FA4), steps with a reproducible request run FlashAttention 2 (FA2) on the same KV cache. Layers FA2 cannot run (attention sinks, quantized KV cache, multimodal-prefix or R-SWA masks) refuse at startup.
- **Refused at startup** (the server names what it refuses): tensor, pipeline, data or context parallelism; micro-batching; speculative decoding; LoRA; quantized weights or KV cache; mixture-of-experts, multimodal, hybrid and attention-free models; KV or encoder cache transfer; auxiliary outputs; `--enforce-eager`, `-O0` or a compile backend other than Inductor; platforms other than CUDA. `--reproducible all` (`VLLM_BATCH_INVARIANT=1`) supports some of these, for example tensor parallelism and MoE models (see [Tested Models](batch_invariance.md#tested-models)).
- **Memory**: steps with a reproducible request replay a second set of CUDA graphs, captured at startup and counted when the KV cache is sized (1.51 GiB for Qwen3-8B on B200).

## What It Costs

A step that schedules at least one reproducible request runs all of its requests on the batch-invariant kernels, uncompiled, on the second graph set. So the cost is the share of steps that carry a reproducible request times how much slower such a step is. At concurrency `c` with a fraction `x` of requests reproducible, about `1 - (1 - x)^c` of decode steps carry one (28% at `x = 1%`, `c = 32`); long requests carry more. In the 1% runs below, 3 of 256 requests were reproducible, and they were in flight for about 37% of decode steps.

Output tokens/s, Qwen3-8B, 32 concurrent requests, prompts of 256 random words (~1,220 tokens), 256 output tokens, closed loop:

| GPU | 1% reproducible (3 of 256) | 100% reproducible |
| --- | --- | --- |
| H100 | -5.4% | -13.2% |
| B200, Qwen3-8B in the Blackwell matmul table | -15.6% | -35.1% |
| B200, Qwen3-8B not in the table | -43.3% | -68.0% |

H100: the RFC prototype (same runtime code), against `--reproducible off`. B200: against per-request mode with no reproducible request in flight. On B200 a step with a reproducible request takes 1.5x as long as a default step (time per output token 6.20 vs 4.08 ms with 16-word prompts); without the table entries, 3.3x.

With no reproducible request in flight, per-request mode is 0-1.7% slower than `--reproducible off` on the same attention backend (B200; H100: within 0.25%). On B200 it is 3.9% (32 concurrent requests) to 8.9% (8) slower than `--reproducible off` on the default `FLASHINFER` backend, most of it from running `FLASH_ATTN`.

Models whose matmul shapes are missing from the GPU's tuned table (`vllm/model_executor/determinism/batch_invariant_configs.py`) pay the most, as the last row shows.

To measure your own model and traffic mix, start a per-request server and run:

```bash
python benchmarks/benchmark_reproducible_traffic.py --model Qwen/Qwen3-8B --fractions 0,0.01,1
```
