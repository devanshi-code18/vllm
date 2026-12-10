# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end smoke test of a tiny random-weight Inkling2 model (TP=1)."""

import json
import logging
from typing import Any

import numpy as np
import pytest
import torch

from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.models.inkling2.amd import is_supported_rocm_arch
from vllm.models.inkling2.configs import (
    Inkling2DSparkConfig,
    Inkling2LoopMMConfig,
    Inkling2MMConfig,
    Inkling2ModelConfig,
)
from vllm.platforms import current_platform

_is_rocm = current_platform.is_rocm()
_HOPPER_OR_BLACKWELL = (
    current_platform.is_device_capability_family(100)
    or current_platform.is_device_capability(90)
    or current_platform.is_device_capability_family(120)
)
requires_hopper_or_blackwell = pytest.mark.skipif(
    not (_HOPPER_OR_BLACKWELL or (_is_rocm and is_supported_rocm_arch())),
    reason="Inkling2 requires Hopper, Blackwell, gfx942 or gfx950",
)

NUM_LAYERS = 2
TINY_CONFIG: dict[str, Any] = {
    "architectures": ["Inkling2ForConditionalGeneration"],
    "model_type": "inkling2",
    "eos_token_id": 1,
    "text_config": {
        "torch_dtype": "bfloat16",
        "hidden_size": 512,
        "num_hidden_layers": NUM_LAYERS,
        "local_layer_ids": [0],
        "sliding_window_size": 128,
        "vocab_size": 1024,
        "unpadded_vocab_size": 1000,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "n_routed_experts": 16,
        "num_experts_per_tok": 8,
        "intermediate_size": 256,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
    },
    "mtp_config": {
        "hidden_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "intermediate_size": 512,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
        "max_position_embeddings": 4096,
        "local_layer_ids": [0],
        "sliding_window_size": 128,
        "block_size": 8,
        "markov_rank": 32,
        "markov_head_type": "rnn_hidden",
        "target_layer_ids": [1, 2],
    },
}
# Experts default to NVFP4; ROCm runs MXFP8 experts only.
MXFP8_QUANT_CONFIG = {
    "quant_method": "inkling2",
    "model": {
        "parameter_groups": [
            {
                "compute_dtype": "mxfp8",
                "tensors": [
                    f"model.llm.layers.{layer}.mlp.experts.{name}"
                    for layer in range(NUM_LAYERS)
                    for name in ("w13_weight", "w2_weight")
                ],
            }
        ]
    },
}


def _write_model(path, config: dict[str, Any]) -> str:
    (path / "config.json").write_text(json.dumps(config))
    if _is_rocm:
        (path / "hf_quant_config.json").write_text(json.dumps(MXFP8_QUANT_CONFIG))
    return str(path)


# A looped variant: layer 0 is the prelude, layers 1-2 (one local, one full)
# run three passes, layer 3 is the coda; one-layer AttnRes blocks make every
# layer a block, so later passes read a two-block message bank.
TINY_LOOP_CONFIG: dict[str, Any] = {
    **TINY_CONFIG,
    "architectures": ["Inkling2LoopForConditionalGeneration"],
    "model_type": "inkling2_loop",
    "text_config": {
        **TINY_CONFIG["text_config"],
        # The loop runs the fused conv + mix kernels (hidden size 2304 or 4608).
        "hidden_size": 2304,
        "num_hidden_layers": 4,
        "local_layer_ids": [0, 1, 3],
        "n_layers_per_attn_res_block": 1,
        "loop_config": {
            "core_start": 1,
            "core_end": 3,
            "num_passes": 3,
            "gate_rank": 16,
            "is_varloop": True,
        },
    },
    "mtp_config": {
        **TINY_CONFIG["mtp_config"],
        "hidden_size": 2304,
        "target_layer_ids": [3, 8],
    },
}


def _tiny_looped_llm(
    tmp_path, text_overrides: dict[str, Any], **engine_overrides: Any
) -> LLM:
    (tmp_path / "config.json").write_text(json.dumps(TINY_LOOP_CONFIG))
    options: dict[str, Any] = dict(
        model=str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        tokenizer_mode="hf",
        gpu_memory_utilization=0.035,
        # These cache comparisons use at most 216 tokens in a single prefill.
        max_num_batched_tokens=256,
        max_model_len=2048,
        max_num_seqs=4,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0},
        hf_overrides={"text_config": text_overrides},
    )
    options.update(engine_overrides)
    return LLM(**options)


def _prompt_logprobs(llm: LLM, prompt: list[int]) -> list[float]:
    out = llm.generate(
        [{"prompt_token_ids": prompt}],
        SamplingParams(
            max_tokens=1, prompt_logprobs=0, ignore_eos=True, detokenize=False
        ),
    )[0]
    assert out.prompt_logprobs is not None
    return [
        entry[token].logprob
        for token, entry in zip(prompt[1:], out.prompt_logprobs[1:])
        if entry is not None
    ]


@pytest.mark.skipif(_is_rocm, reason="ROCm runs no looped checkpoints")
@pytest.mark.parametrize("text_overrides", [{}, {"loop_num_passes": 1}])
@requires_hopper_or_blackwell
def test_tiny_looped_model_decode_matches_prefill(tmp_path, text_overrides):
    """Each loop pass keeps its own KV and conv-state caches: greedy decode
    steps (reading the caches of earlier tokens) give the tokens and
    logprobs of a single prefill over the same sequence, at the checkpoint's
    or an overridden pass count (variable-loop checkpoints)."""
    llm = _tiny_looped_llm(tmp_path, text_overrides)
    prompt = list(range(2, 202))
    decoded = llm.generate(
        [{"prompt_token_ids": prompt}],
        SamplingParams(
            max_tokens=16, temperature=0, logprobs=0, ignore_eos=True, detokenize=False
        ),
    )[0].outputs[0]
    full = llm.generate(
        [{"prompt_token_ids": prompt + list(decoded.token_ids)}],
        SamplingParams(
            max_tokens=1, prompt_logprobs=0, ignore_eos=True, detokenize=False
        ),
    )[0]
    assert full.prompt_logprobs is not None and decoded.logprobs is not None
    for step, token in enumerate(decoded.token_ids):
        step_logprob = decoded.logprobs[step][token].logprob
        prefill = full.prompt_logprobs[len(prompt) + step]
        assert prefill is not None and token in prefill
        assert abs(prefill[token].logprob - step_logprob) < 2e-2
        assert prefill[token].rank == 1


@pytest.mark.skipif(_is_rocm, reason="ROCm runs no looped checkpoints")
@requires_hopper_or_blackwell
def test_tiny_looped_model_shared_cache(tmp_path):
    """With one KV cache shared by the loop passes, a single prefill (each
    pass writes its K/V before reading them) gives the per-pass caches'
    logprobs; later tokens read the last pass's K/V."""
    prompt = list(range(2, 202))
    llm = _tiny_looped_llm(tmp_path, {"loop_share_cache": True})
    shared = _prompt_logprobs(llm, prompt)
    del llm
    cleanup_dist_env_and_memory()
    separate = _prompt_logprobs(_tiny_looped_llm(tmp_path, {}), prompt)
    torch.testing.assert_close(shared, separate, atol=1e-3, rtol=0)


@pytest.mark.skipif(
    not (_HOPPER_OR_BLACKWELL or current_platform.is_device_capability(80)),
    reason="Requires SM80, Hopper, or Blackwell",
)
@pytest.mark.usefixtures("disable_log_dedup")
@pytest.mark.parametrize(
    ("text_overrides", "engine_overrides", "warns"),
    [
        pytest.param(
            {"loop_share_cache": True},
            {"max_num_batched_tokens": 2047},
            True,
            id="single-chunk-budget",
        ),
        pytest.param(
            {"loop_share_cache": True},
            {
                "max_num_batched_tokens": 2048,
                "enable_chunked_prefill": False,
            },
            True,
            id="chunked-prefill-and-prefix-caching-disabled",
        ),
        pytest.param(
            {"loop_share_cache": True, "loop_num_passes": 1},
            {},
            False,
            id="single-pass",
        ),
        pytest.param({}, {}, False, id="separate-pass-caches"),
    ],
)
def test_loop_shared_cache_warning(
    tmp_path,
    text_overrides,
    engine_overrides,
    warns,
    caplog_vllm,
    monkeypatch,
):
    """Warn once at startup for multiple loop passes with a shared KV cache."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    llm = _tiny_looped_llm(
        tmp_path,
        text_overrides,
        enforce_eager=True,
        **{"enable_chunked_prefill": True, **engine_overrides},
    )
    del llm
    cleanup_dist_env_and_memory()

    prefix = "Inkling2 loop_share_cache=True with multiple loop passes"
    warnings = [
        record
        for record in caplog_vllm.records
        if record.levelno == logging.WARNING and record.getMessage().startswith(prefix)
    ]
    assert len(warnings) == int(warns)


@requires_hopper_or_blackwell
def test_loop_serving_options_validation(tmp_path):
    """The pass-count and shared-cache options need a variable-loop
    checkpoint, and DSpark the checkpoint's pass count; looped checkpoints
    declare model_type inkling2_loop and their own architecture."""
    text = {**TINY_LOOP_CONFIG["text_config"]}
    fixed = {**text, "loop_config": {**text["loop_config"], "is_varloop": False}}
    with pytest.raises(ValueError, match="is_varloop"):
        Inkling2ModelConfig(**fixed, loop_share_cache=True)
    with pytest.raises(ValueError, match="at least 2 passes"):
        Inkling2ModelConfig(
            **{**fixed, "loop_config": {**fixed["loop_config"], "num_passes": 1}}
        )
    with pytest.raises(ValueError, match="inkling2_loop"):
        Inkling2MMConfig(text_config=text)
    with pytest.raises(ValueError, match="architectures"):
        Inkling2LoopMMConfig(
            text_config=text, architectures=["Inkling2ForConditionalGeneration"]
        )
    config = Inkling2LoopMMConfig(
        text_config=text, mtp_config=TINY_LOOP_CONFIG["mtp_config"]
    )
    config.save_pretrained(tmp_path)
    restored = Inkling2LoopMMConfig.from_pretrained(tmp_path)
    assert restored.text_config.loop_config == config.text_config.loop_config
    assert restored.text_config.num_layer_visits == 8
    Inkling2DSparkConfig.from_target(config)
    config.text_config.loop_num_passes = 2
    with pytest.raises(ValueError, match="loop passes"):
        Inkling2DSparkConfig.from_target(config)


@pytest.mark.parametrize("looped", [False, True])
@requires_hopper_or_blackwell
def test_portable_fp16_kv_config(tmp_path, looped):
    """Only SM12 Inkling2 accepts FP16 KV with a BF16 model."""
    from vllm.config import CacheConfig, ModelConfig, VllmConfig

    (tmp_path / "config.json").write_text(
        json.dumps(TINY_LOOP_CONFIG if looped else TINY_CONFIG)
    )
    model = ModelConfig(
        model=str(tmp_path),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        tokenizer_mode="hf",
        max_model_len=2048,
    )
    cache = CacheConfig(cache_dtype="float16")
    if current_platform.is_device_capability_family(120):
        config = VllmConfig(model_config=model, cache_config=cache)
        assert config.model_config.dtype == torch.bfloat16
        assert config.cache_config.cache_dtype == "float16"
    else:
        with pytest.raises(ValueError, match="kv_cache_dtype"):
            VllmConfig(model_config=model, cache_config=cache)


@pytest.mark.parametrize("looped", [False, True])
@pytest.mark.parametrize(
    "draft_sample_method,kv_cache_dtype,moe_backend",
    [
        (None, "auto", "auto"),
        ("greedy", "auto", "auto"),
        ("probabilistic", "auto", "auto"),
    ]
    + (
        [
            (None, "float16", "auto"),
            (None, "fp8_e4m3", "auto"),
            ("greedy", "fp8_e4m3", "auto"),
            ("probabilistic", "fp8_e4m3", "auto"),
            (None, "fp8_e4m3", "humming"),
            ("greedy", "fp8_e4m3", "humming"),
        ]
        if current_platform.is_device_capability_family(120)
        else []
    ),
)
@requires_hopper_or_blackwell
def test_tiny_model_generates(
    tmp_path, draft_sample_method, kv_cache_dtype, moe_backend, looped
):
    """One local and one full layer load (dummy weights) and decode with the
    paged KV and conv-state caches and CUDA graphs, optionally speculating
    with the DSpark draft (target feature capture, draft KV and graphs).
    Probabilistic drafting caches the draft's bf16 logits for rejection."""
    if looped and _is_rocm:
        pytest.skip("ROCm runs no looped checkpoints")
    model = _write_model(tmp_path, TINY_LOOP_CONFIG if looped else TINY_CONFIG)
    llm = LLM(
        speculative_config=(
            None
            if draft_sample_method is None
            else {
                "method": "dspark",
                "num_speculative_tokens": 7,
                "draft_sample_method": draft_sample_method,
            }
        ),
        model=model,
        load_format="dummy",
        skip_tokenizer_init=True,
        tokenizer_mode="hf",
        kv_cache_dtype=kv_cache_dtype,
        kernel_config={"moe_backend": moe_backend},
        gpu_memory_utilization=0.10 if looped else 0.035,
        # Bound warmup memory and exercise chunking of the 298-token prompt.
        max_num_batched_tokens=256,
        max_model_len=2048,
        max_num_seqs=4,
        limit_mm_per_prompt={"image": 0},
        disable_log_stats=False,
    )
    prompts = [list(range(2, 300)), [5, 5, 5]]
    outputs = llm.generate(
        [{"prompt_token_ids": p} for p in prompts],
        SamplingParams(
            max_tokens=24,
            temperature=1.0 if draft_sample_method == "probabilistic" else 0,
            ignore_eos=True,
            detokenize=False,
        ),
    )
    for output in outputs:
        token_ids = output.outputs[0].token_ids
        assert len(token_ids) == 24
        assert all(0 <= t < 1000 for t in token_ids)
    if looped and draft_sample_method is None:
        single = llm.generate(
            [{"prompt_token_ids": prompts[1]}],
            SamplingParams(
                max_tokens=24, temperature=0, ignore_eos=True, detokenize=False
            ),
        )
        assert len(single[0].outputs[0].token_ids) == 24
        assert all(0 <= t < 1000 for t in single[0].outputs[0].token_ids)
    if draft_sample_method is not None:
        from tests.v1.e2e.spec_decode.utils import get_spec_decode_metric_value

        metrics = llm.get_metrics()
        drafted = get_spec_decode_metric_value(
            metrics, "vllm:spec_decode_num_draft_tokens"
        )
        accepted = get_spec_decode_metric_value(
            metrics, "vllm:spec_decode_num_accepted_tokens"
        )
        assert drafted > 0
        assert 0 <= accepted <= drafted


def _record_moe_routing(model: torch.nn.Module) -> None:
    """Redraw the routers (dummy weights route every token alike) and the
    loop message controllers (dummy ones leave every pass alike), then
    record, in call order, the torch reference routing of every MoE call's
    input (sorted expert ids per token)."""
    from vllm.models.inkling2.nvidia.loop import Inkling2LoopDecoderLayer
    from vllm.models.inkling2.nvidia.moe import Inkling2MoE
    from vllm.models.inkling2.nvidia.ops.linear import linear_k_groups
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed

    calls: list[torch.Tensor] = []
    model.routing_calls = calls
    generator = torch.Generator(device="cuda").manual_seed(0)

    def hook(moe: Inkling2MoE, args: tuple) -> None:
        gate = moe.gate
        logits = linear_k_groups(args[0].contiguous(), gate.weight)
        ids = torch.topk(logits.sigmoid() + gate.bias, gate.topk).indices
        # The test's own reference copy; CI runs with VLLM_GPU_SYNC_CHECK=error.
        with gpu_sync_allowed():
            calls.append(ids.sort(-1).values.cpu())

    for module in model.modules():
        if isinstance(module, Inkling2LoopDecoderLayer):
            # Unit-scale gates: tanh(gain), tanh(forget) ~ O(1).
            down, gain_forget = module.controller_down, module.controller_gain_forget
            down.normal_(std=down.shape[-1] ** -0.5, generator=generator)
            gain_forget.normal_(std=gain_forget.shape[-1] ** -0.5, generator=generator)
        if isinstance(module, Inkling2MoE):
            module.gate.weight.normal_(generator=generator)
            module.gate.bias.zero_()
            module.register_forward_pre_hook(hook)


def _routing_calls(model: torch.nn.Module) -> list[torch.Tensor]:
    return model.routing_calls


@pytest.mark.skipif(_is_rocm, reason="routed-experts capture is not supported on ROCm")
@pytest.mark.parametrize("looped", [False, True])
@requires_hopper_or_blackwell
def test_tiny_model_routed_experts(tmp_path, enable_pickle, looped):
    """Routed-experts capture keeps a row per layer visit, in execution
    order (a loop core layer has one per pass), each the experts that visit's
    MoE call routed every prompt token to."""
    config = TINY_LOOP_CONFIG if looped else TINY_CONFIG
    (tmp_path / "config.json").write_text(json.dumps(config))
    llm = LLM(
        model=str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        tokenizer_mode="hf",
        gpu_memory_utilization=0.035,
        max_model_len=2048,
        max_num_seqs=4,
        enforce_eager=True,
        enable_return_routed_experts=True,
        limit_mm_per_prompt={"image": 0},
    )
    # Looped: the prelude, 3 passes of the 2 core layers, then the coda.
    num_visits = 8 if looped else 2
    assert llm.llm_engine.model_config.hf_text_config.num_layer_visits == num_visits
    llm.apply_model(_record_moe_routing)
    prompt = list(range(2, 202))
    output = llm.generate(
        [{"prompt_token_ids": prompt}],
        SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False),
    )[0]
    calls = llm.apply_model(_routing_calls)[0]
    # One prefill forward: one MoE call per layer visit.
    assert len(calls) == num_visits and all(len(c) == len(prompt) for c in calls)
    experts = output.outputs[0].routed_experts
    assert experts is not None and experts.shape[1:] == (num_visits, 8)
    n = len(prompt) - 1  # the last prompt token's row may be the sampled token's
    captured = torch.from_numpy(experts[:n].astype("int64")).sort(-1).values
    for visit, call in enumerate(calls):
        torch.testing.assert_close(captured[:, visit], call[:n], atol=0, rtol=0)
    if looped:
        # The passes of a core layer route differently (no row is reused).
        assert not torch.equal(captured[:, 1], captured[:, 3])


def _tiny_loop_objects_llm(tmp_path, monkeypatch, async_scheduling):
    """An in-process engine on the tiny loop model, writing to a dict store
    that `object_store` names."""
    from tests.distributed.aux_output_connector.utils import DictObjectStore

    # The engine and its worker run in this process, on the store they create.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setattr(DictObjectStore, "created", [])
    (tmp_path / "config.json").write_text(json.dumps(TINY_LOOP_CONFIG))
    llm = LLM(
        model=str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        tokenizer_mode="hf",
        gpu_memory_utilization=0.035,
        max_model_len=2048,
        max_num_seqs=4,
        enforce_eager=True,
        enable_prefix_caching=True,
        async_scheduling=async_scheduling,
        aux_output_config={
            "enable_return_routed_experts": True,
            "object_key_prefix": "job",
            "object_store": f"{DictObjectStore.__module__}.DictObjectStore",
            "object_store_extra_config": {"bucket": "b"},
        },
        limit_mm_per_prompt={"image": 0},
    )
    [store] = DictObjectStore.created
    assert store.extra_config == {"bucket": "b"}
    return llm, store


@pytest.mark.skipif(_is_rocm, reason="ROCm runs no looped checkpoints")
@pytest.mark.parametrize("async_scheduling", [True, False], ids=["async", "sync"])
def test_tiny_loop_model_routed_experts_objects(
    tmp_path, enable_pickle, monkeypatch, async_scheduling
):
    """Objects hold a row per layer visit, in execution order, each the
    experts that visit's MoE call routed the prompt token to. The engine runs
    in-process, so its next step hands the last request's writes to the
    worker."""
    from vllm.distributed.aux_output_connector.object_store import (
        aux_salt_prefix,
        read_aux_rows,
    )

    llm, store = _tiny_loop_objects_llm(tmp_path, monkeypatch, async_scheduling)
    num_visits = llm.llm_engine.model_config.hf_text_config.num_layer_visits
    assert num_visits == 8
    llm.apply_model(_record_moe_routing)
    prompt = list(range(2, 202))
    params = SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False)
    output = llm.generate([{"prompt_token_ids": prompt, "cache_salt": "g/1"}], params)[
        0
    ].outputs[0]
    # One prefill forward: one MoE call per layer visit.
    calls = list(llm.apply_model(_routing_calls)[0])
    llm.generate([{"prompt_token_ids": [2, 3]}], params)
    listing = output.aux_objects
    assert output.routed_experts is None and listing
    assert all(key.startswith(aux_salt_prefix("job", "g/1")) for key, _, _ in listing)
    assert [start for _, start, _ in listing][0] == 0
    assert all(a[2] == b[1] for a, b in zip(listing, listing[1:]))
    rows = [
        read_aux_rows(store, [key], "routed_experts", timeout_s=30)[: end - start]
        for key, start, end in listing
    ]
    objects = np.concatenate(rows)
    assert objects.shape == (len(prompt), num_visits, 8)
    assert len(calls) == num_visits and all(len(c) == len(prompt) for c in calls)
    n = len(prompt) - 1  # the last prompt token's row may be the sampled token's
    captured = torch.from_numpy(objects[:n].astype("int64")).sort(-1).values
    for visit, call in enumerate(calls):
        torch.testing.assert_close(captured[:, visit], call[:n], atol=0, rtol=0)


def _chunked_mixed_run(model: str, enforce_eager: bool) -> list[list[float]]:
    llm = LLM(
        model=model,
        load_format="dummy",
        skip_tokenizer_init=True,
        tokenizer_mode="hf",
        gpu_memory_utilization=0.035,
        max_model_len=2048,
        max_num_seqs=16,
        max_num_batched_tokens=256,
        enforce_eager=enforce_eager,
        # The 256-token piecewise graph is captured on 16 verify-sized requests.
        compilation_config={"cudagraph_capture_sizes": [8, 16, 256]},
        limit_mm_per_prompt={"image": 0},
    )
    # The short prompts decode while the long one prefills in 256-token chunks.
    prompts = [[7, 8, 9], [5, 5, 5], list(range(2, 702))]
    outputs = llm.generate(
        [{"prompt_token_ids": p} for p in prompts],
        SamplingParams(
            max_tokens=8,
            temperature=0,
            ignore_eos=True,
            detokenize=False,
            prompt_logprobs=0,
        ),
    )
    del llm
    logprobs = []
    for o in outputs:
        assert o.prompt_logprobs is not None
        logprobs.append(
            [next(iter(d.values())).logprob for d in o.prompt_logprobs[1:] if d]
        )
    return logprobs


@requires_hopper_or_blackwell
def test_piecewise_graphs_match_eager(tmp_path):
    """Piecewise CUDA graphs are captured on a dummy decode-sized batch and
    replayed for any batch of the same token count, so attention must plan
    from the live batch: a chunked prompt prefilling alongside decodes runs
    and matches eager."""
    model = _write_model(tmp_path, TINY_CONFIG)
    graph = _chunked_mixed_run(model, enforce_eager=False)
    eager = _chunked_mixed_run(model, enforce_eager=True)
    for g, e in zip(graph, eager):
        torch.testing.assert_close(torch.tensor(g), torch.tensor(e), rtol=0, atol=1e-2)


# `quantization_config` of the released checkpoints' config.json.
RELEASED_QUANTIZATION_CONFIGS = {
    "NVFP4": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
    "MXFP8": {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "scale_fmt": "ue8m0",
        "weight_block_size": [1, 32],
        "modules_to_not_convert": [
            "model.llm.unembed",
            "model.visual",
            "model.llm.layers.*.attn.*",
        ],
    },
}


def _update_layer0(worker, dtype: torch.dtype) -> bool:
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.reload import finish_reload, start_reload

    torch.manual_seed(0)
    weights = {
        "model.layers.0.mlp.gate.weight": torch.randn(16, 512),
        "model.layers.0.mlp_sconv.weight": torch.randn(512, 1, 4),
    }
    with set_current_vllm_config(worker.vllm_config):
        model = worker.get_model()
        start_reload(model)
        model.load_weights(
            (n.replace("model.", "model.llm.", 1), w.to(dtype))
            for n, w in weights.items()
        )
        finish_reload(model, worker.model_config, worker.device)
        return all(
            torch.equal(model.get_parameter(n).cpu(), w.bfloat16())
            for n, w in weights.items()
        )


@requires_hopper_or_blackwell
def test_weight_update_in_trainer_dtypes(tmp_path, monkeypatch):
    """A weight update in a trainer's fp32 (router, short convolution) loads
    as the checkpoint's bf16."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    llm = LLM(
        model=_write_model(tmp_path, TINY_CONFIG),
        load_format="dummy",
        skip_tokenizer_init=True,
        tokenizer_mode="hf",
        gpu_memory_utilization=0.035,
        max_model_len=2048,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 0},
    )
    assert llm.collective_rpc(_update_layer0, args=(torch.float32,)) == [True]


@pytest.mark.parametrize("quant_algo", ["NVFP4", "MXFP8"])
@requires_hopper_or_blackwell
def test_released_checkpoint_quant_config(tmp_path, quant_algo):
    """Released checkpoints declare a ModelOpt (NVFP4) or FP8 (MXFP8)
    `quantization_config` in config.json; the per-tensor precisions in
    hf_quant_config.json win."""
    from vllm.config import LoadConfig, ModelConfig
    from vllm.model_executor.model_loader.weight_utils import get_quant_config
    from vllm.models.inkling2.quant_config import Inkling2QuantConfig

    config = {
        **TINY_CONFIG,
        "quantization_config": RELEASED_QUANTIZATION_CONFIGS[quant_algo],
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    experts = "model.llm.layers.{}.mlp.experts.w13_weight"
    mxfp8 = [0, 1] if quant_algo == "MXFP8" else [1]
    groups = [
        {"compute_dtype": "mxfp8", "tensors": [experts.format(i) for i in mxfp8]},
        {"compute_dtype": "bfloat16", "tensors": ["model.llm.embed_tokens.weight"]},
    ]
    if quant_algo == "NVFP4":
        groups.append({"compute_dtype": "nvfp4", "tensors": [experts.format(0)]})
    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps({"quant_method": "inkling2", "model": {"parameter_groups": groups}})
    )
    model_config = ModelConfig(
        model=str(tmp_path), skip_tokenizer_init=True, tokenizer_mode="hf"
    )
    assert model_config.quantization == "inkling2"
    quant_config = get_quant_config(model_config, LoadConfig())
    assert isinstance(quant_config, Inkling2QuantConfig)
    assert [quant_config.is_mxfp8_layer(i) for i in range(2)] == [
        i in mxfp8 for i in range(2)
    ]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="the low-M head is CUDA's")
@pytest.mark.parametrize("tokens", [1, 8, 17])
@requires_hopper_or_blackwell
def test_sm12x_logits_preserve_softcap_and_vocabulary(tmp_path, dist_init, tokens):
    """The low-M head still applies softcaps and excludes padded vocabulary."""
    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.models.inkling2.nvidia.model import Inkling2LogitsProcessor

    (tmp_path / "config.json").write_text(json.dumps(TINY_CONFIG))
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            dtype="bfloat16",
            skip_tokenizer_init=True,
            tokenizer_mode="hf",
            max_model_len=2048,
            hf_overrides={"head_dtype": "float32"},
        )
    )
    torch.manual_seed(0)
    with set_current_vllm_config(config), torch.device("cuda"):
        head = ParallelLMHead(1024, 512, params_dtype=torch.bfloat16)
        head.weight.data.normal_(std=0.02)
        candidate = Inkling2LogitsProcessor(1024, org_vocab_size=1000, soft_cap=3.0)
        control = LogitsProcessor(1024, org_vocab_size=1000, soft_cap=3.0)
        x = torch.randn(tokens, 512).bfloat16()
        actual, expected = candidate(head, x), control(head, x)
    assert actual.shape == (tokens, 1000)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))


def _tiny_checkpoint_tensors(mxfp8: bool) -> dict[str, torch.Tensor]:
    """Random checkpoint tensors for `TINY_CONFIG` (text only, NVFP4 or MXFP8)."""
    cfg = Inkling2ModelConfig(**TINY_CONFIG["text_config"])
    hidden, inter, vocab = cfg.hidden_size, cfg.intermediate_size, cfg.padded_vocab_size
    heads, kv_heads, head_dim = (
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
    )
    q_size, kv_size = heads * head_dim, kv_heads * head_dim
    d_rel, sconv_k = cfg.d_rel, cfg.sconv_kernel_size
    num_experts = cfg.n_routed_experts
    local_ids = set(cfg.local_layer_ids)
    gen = torch.Generator().manual_seed(0)

    def bf16(*shape: int, std: float = 0.02) -> torch.Tensor:
        return (torch.randn(shape, generator=gen) * std).bfloat16()

    def fp32(*shape: int, std: float = 0.02) -> torch.Tensor:
        return torch.randn(shape, generator=gen) * std

    tensors: dict[str, torch.Tensor] = {
        "model.llm.embed.weight": bf16(vocab, hidden),
        "model.llm.embed_norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "model.llm.unembed.weight": bf16(vocab, hidden),
        "model.llm.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "model.llm.attn_res.output_query": fp32(1, hidden),
    }
    for i in range(cfg.num_hidden_layers):
        is_local = i in local_ids
        p = f"model.llm.layers.{i}"
        if i > 0:
            tensors[f"model.llm.attn_res.attn_queries.{i - 1}"] = fp32(
                1 if is_local else 3, hidden
            )
        tensors[f"model.llm.attn_res.mlp_queries.{i}"] = fp32(1, hidden)
        if is_local:
            tensors[f"{p}.attn_norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        else:
            for k in ("q", "k", "v"):
                tensors[f"{p}.{k}_input_norm.weight"] = torch.ones(
                    hidden, dtype=torch.bfloat16
                )
        tensors[f"{p}.mlp_norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        for proj, rows in (
            ("wq_du", q_size),
            ("wr_du", heads * d_rel),
            ("gate_attn", q_size),
            ("attn_sink_proj", heads),
            ("wk_dv", kv_size),
            ("wv_dv", kv_size),
        ):
            tensors[f"{p}.attn.{proj}.weight"] = bf16(rows, hidden)
        tensors[f"{p}.attn.wo_ud.weight"] = bf16(hidden, q_size)
        rel_extent = cfg.sliding_window_size if is_local else cfg.rel_extent
        tensors[f"{p}.attn.rel_logits_proj.proj"] = bf16(d_rel, rel_extent)
        tensors[f"{p}.attn.q_l2_clip.scale"] = torch.ones(
            heads, head_dim, dtype=torch.bfloat16
        )
        tensors[f"{p}.attn.rel_l2_clip.scale"] = torch.ones(
            heads, d_rel, dtype=torch.bfloat16
        )
        for stream in ("k_sconv", "v_sconv"):
            if is_local:
                tensors[f"{p}.attn.{stream}.weight"] = bf16(kv_size, 1, sconv_k)
            else:
                tensors[f"{p}.attn.{stream}.static_w"] = bf16(sconv_k, kv_size)
                tensors[f"{p}.attn.{stream}.weight_proj"] = bf16(
                    kv_heads * sconv_k, hidden
                )
        for stream in ("attn_sconv", "mlp_sconv"):
            tensors[f"{p}.{stream}.weight"] = bf16(hidden, 1, sconv_k)
        tensors[f"{p}.mlp.gate.weight"] = bf16(num_experts, hidden, std=0.05)
        tensors[f"{p}.mlp.gate.bias"] = fp32(num_experts, std=0.01)
        for name, n, k in (("w13", 2 * inter, hidden), ("w2", hidden, inter)):
            ep = f"{p}.mlp.experts.{name}"
            if mxfp8:
                tensors[f"{ep}_weight"] = (
                    torch.randn((num_experts, n, k), generator=gen)
                    .clamp(-4, 4)
                    .to(torch.float8_e4m3fn)
                )
                tensors[f"{ep}_weight_scale"] = torch.randint(
                    120,
                    128,
                    (num_experts, n, k // 32),
                    generator=gen,
                    dtype=torch.uint8,
                )
            else:
                tensors[f"{ep}_weight"] = torch.randint(
                    0, 256, (num_experts, n, k // 2), generator=gen, dtype=torch.uint8
                )
                tensors[f"{ep}_weight_scale"] = (
                    torch.rand((num_experts, n, k // 16), generator=gen) + 0.5
                ).to(torch.float8_e4m3fn)
                tensors[f"{ep}_weight_amax"] = (
                    torch.rand((num_experts,), generator=gen) * 10 + 10
                )
                tensors[f"{ep}_weight_outer_scale_denominator"] = torch.tensor(
                    [2688.0], dtype=torch.float32
                )
    return tensors


def _snapshot_reload_state(worker) -> dict[str, tuple[int, bytes]]:
    """Address and raw bytes of every parameter and reload-refilled tensor."""
    model = worker.get_model()
    snap: dict[str, tuple[int, bytes]] = {}

    def record(key: str, tensor: torch.Tensor) -> None:
        raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        snap[key] = (tensor.data_ptr(), raw)

    for name, param in model.named_parameters():
        record(name.replace(".base_layer.", "."), param)
    for i, layer in enumerate(model.model.layers):
        record(f"layer.{i}.rel_proj_shifted", layer.attn.rel_proj_shifted)
        humming = getattr(layer.mlp.experts, "humming", None)
        if humming is not None:
            record(f"layer.{i}.humming.locks", humming.locks)
            for proj, tensors in humming.tensors.items():
                for key, tensor in tensors.items():
                    record(f"layer.{i}.humming.{proj}.{key}", tensor)
    return snap


def _reload_one_per_call(
    worker, ckpt_path: str, only_names: list[str] | None = None
) -> bool:
    """Reload weights one tensor per call and return `reloads_directly(model)`."""
    from safetensors.torch import load_file

    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.reload import finish_reload, start_reload
    from vllm.model_executor.model_loader.reload.direct import reloads_directly

    tensors = load_file(ckpt_path, device=str(worker.device))
    names = only_names if only_names is not None else list(tensors)
    with set_current_vllm_config(worker.vllm_config):
        model = worker.get_model()
        direct = reloads_directly(model)
        start_reload(model)
        for name in names:
            model.load_weights([(name, tensors[name])])
        finish_reload(model, worker.model_config, worker.device)
    return direct


@pytest.mark.parametrize(
    ("reload_mode", "enable_lora"),
    [
        pytest.param("layerwise", False, id="layerwise"),
        pytest.param(
            "auto",
            True,
            id="auto-lora",
            marks=pytest.mark.skipif(_is_rocm, reason="ROCm Inkling2 has no LoRA"),
        ),
    ],
)
@requires_hopper_or_blackwell
def test_tiny_model_layerwise_weight_reload(
    tmp_path, enable_pickle, monkeypatch, reload_mode, enable_lora
):
    """Layerwise reload (explicit and `auto` + LoRA) handles partial and full
    one-tensor-per-call updates, updates `q_scale`/`r_scale` and Humming
    experts at fixed addresses, and keeps no-op reloads bitwise identical."""
    from safetensors.torch import save_file

    monkeypatch.setenv("VLLM_RELOAD_MODE", reload_mode)
    ckpt = _tiny_checkpoint_tensors(mxfp8=_is_rocm)
    model_path = _write_model(tmp_path, TINY_CONFIG)
    base_ckpt = tmp_path / "model.safetensors"
    save_file(ckpt, base_ckpt)

    llm_kwargs: dict[str, Any] = {
        "model": model_path,
        "skip_tokenizer_init": True,
        "tokenizer_mode": "hf",
        "gpu_memory_utilization": 0.05,
        "max_model_len": 2048,
        "max_num_seqs": 4,
        "enable_prefix_caching": False,
        "compilation_config": {"cudagraph_capture_sizes": [1, 8]},
        "limit_mm_per_prompt": {"image": 0},
    }
    if enable_lora:
        llm_kwargs |= {"enable_lora": True, "max_loras": 1, "max_lora_rank": 8}

    llm = LLM(**llm_kwargs)
    try:
        prompt = list(range(2, 34))
        params = SamplingParams(
            max_tokens=8,
            temperature=0,
            prompt_logprobs=0,
            ignore_eos=True,
            detokenize=False,
        )

        def run_eval(engine: LLM) -> tuple[tuple[int, ...], list[float]]:
            out = engine.generate([{"prompt_token_ids": prompt}], params)[0]
            assert out.prompt_logprobs is not None
            lps = [
                entry[tok].logprob
                for tok, entry in zip(prompt[1:], out.prompt_logprobs[1:])
                if entry is not None
            ]
            return tuple(out.outputs[0].token_ids), lps

        base_tokens, base_lps = run_eval(llm)
        before = llm.collective_rpc(_snapshot_reload_state)[0]

        updates_dir = tmp_path / "updates"
        updates_dir.mkdir()
        updated = dict(ckpt)
        updated["model.llm.embed.weight"] = -ckpt["model.llm.embed.weight"]
        updated["model.llm.layers.0.attn.q_l2_clip.scale"] = (
            ckpt["model.llm.layers.0.attn.q_l2_clip.scale"] * 2.0
        )
        updated["model.llm.layers.0.attn.rel_l2_clip.scale"] = (
            ckpt["model.llm.layers.0.attn.rel_l2_clip.scale"] * 2.0
        )
        updated["model.llm.layers.0.attn.rel_logits_proj.proj"] = -ckpt[
            "model.llm.layers.0.attn.rel_logits_proj.proj"
        ]
        updated["model.llm.layers.0.attn.wq_du.weight"] = -ckpt[
            "model.llm.layers.0.attn.wq_du.weight"
        ]
        for proj in ("w13", "w2"):
            w = ckpt[f"model.llm.layers.0.mlp.experts.{proj}_weight"]
            updated[f"model.llm.layers.0.mlp.experts.{proj}_weight"] = (
                (-w.float()).to(w.dtype) if _is_rocm else (w ^ 0xFF)
            )
            s = ckpt[f"model.llm.layers.0.mlp.experts.{proj}_weight_scale"]
            updated[f"model.llm.layers.0.mlp.experts.{proj}_weight_scale"] = (
                (s ^ 0x01) if _is_rocm else (s.float() * 0.5).to(s.dtype)
            )
            if not _is_rocm:
                updated[f"model.llm.layers.0.mlp.experts.{proj}_weight_amax"] = (
                    ckpt[f"model.llm.layers.0.mlp.experts.{proj}_weight_amax"] * 1.5
                )
        updated_ckpt = updates_dir / "updated.safetensors"
        save_file(updated, updated_ckpt)

        # 1. Partial one-tensor update (repro of #73114 under layerwise / LoRA).
        used_direct = llm.collective_rpc(
            _reload_one_per_call,
            args=(str(updated_ckpt), ["model.llm.embed.weight"]),
        )[0]
        assert not used_direct
        after_partial = llm.collective_rpc(_snapshot_reload_state)[0]
        assert (
            after_partial["model.embed_tokens.weight"][1]
            != before["model.embed_tokens.weight"][1]
        )
        for key in before:
            assert after_partial[key][0] == before[key][0], f"{key} moved"
            if key != "model.embed_tokens.weight":
                assert after_partial[key][1] == before[key][1], f"{key} changed"
        assert run_eval(llm) != (base_tokens, base_lps)

        # 2. Full no-op reload of the original checkpoint, one tensor per call.
        llm.collective_rpc(_reload_one_per_call, args=(str(base_ckpt),))
        after_noop = llm.collective_rpc(_snapshot_reload_state)[0]
        assert after_noop.keys() == before.keys()
        for key in before:
            assert after_noop[key][0] == before[key][0], f"{key} moved"
            assert after_noop[key][1] == before[key][1], f"{key} changed on no-op"
        assert run_eval(llm) == (base_tokens, base_lps)

        # 3. Full update touching q_scale, r_scale, rel_proj, fused qkvr, and
        # layer 0 experts while keeping layer 1 experts and all ptrs intact.
        llm.collective_rpc(_reload_one_per_call, args=(str(updated_ckpt),))
        after_upd = llm.collective_rpc(_snapshot_reload_state)[0]
        changed = {
            "model.embed_tokens.weight",
            "model.layers.0.attn.q_scale",
            "model.layers.0.attn.r_scale",
            "model.layers.0.attn.rel_logits_proj",
            "layer.0.rel_proj_shifted",
            "model.layers.0.attn.qkvr.weight",
            "model.layers.0.mlp.experts.w13_weight",
            "model.layers.0.mlp.experts.w13_weight_scale",
            "model.layers.0.mlp.experts.w2_weight",
            "model.layers.0.mlp.experts.w2_weight_scale",
            "layer.0.humming.w13.weight",
            "layer.0.humming.w13.weight_scale",
            "layer.0.humming.w2.weight",
            "layer.0.humming.w2.weight_scale",
        }
        if not _is_rocm:
            changed |= {
                "model.layers.0.mlp.experts.w13_weight_amax",
                "model.layers.0.mlp.experts.w2_weight_amax",
                "layer.0.humming.w13.weight_scale_2",
                "layer.0.humming.w2.weight_scale_2",
            }
        for key in before:
            assert after_upd[key][0] == before[key][0], f"{key} moved"
            if key in changed:
                assert after_upd[key][1] != before[key][1], f"{key} did not update"
            else:
                assert after_upd[key][1] == before[key][1], f"untouched {key} changed"
        assert run_eval(llm) != (base_tokens, base_lps)

        # Restore base checkpoint and verify bitwise parity.
        llm.collective_rpc(_reload_one_per_call, args=(str(base_ckpt),))
        assert run_eval(llm) == (base_tokens, base_lps)

        # 4. Humming-specific partial checks (amax-only refresh and skew guards).
        if not _is_rocm and "layer.0.humming.w13.weight" in before:
            llm.collective_rpc(
                _reload_one_per_call,
                args=(
                    str(updated_ckpt),
                    ["model.llm.layers.0.mlp.experts.w13_weight_amax"],
                ),
            )
            after_amax = llm.collective_rpc(_snapshot_reload_state)[0]
            assert (
                after_amax["layer.0.humming.w13.weight_scale_2"][0]
                == before["layer.0.humming.w13.weight_scale_2"][0]
            )
            assert (
                after_amax["layer.0.humming.w13.weight_scale_2"][1]
                != before["layer.0.humming.w13.weight_scale_2"][1]
            )
            with pytest.raises(Exception, match="reload both together"):
                llm.collective_rpc(
                    _reload_one_per_call,
                    args=(
                        str(updated_ckpt),
                        ["model.llm.layers.0.mlp.experts.w13_weight"],
                    ),
                )
            llm.collective_rpc(_reload_one_per_call, args=(str(base_ckpt),))
            with pytest.raises(Exception, match="reload w13 and w2 together"):
                llm.collective_rpc(
                    _reload_one_per_call,
                    args=(
                        str(updated_ckpt),
                        [
                            "model.llm.layers.0.mlp.experts.w13_weight",
                            "model.llm.layers.0.mlp.experts.w13_weight_scale",
                        ],
                    ),
                )
    finally:
        del llm
        cleanup_dist_env_and_memory()
