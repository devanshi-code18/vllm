# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`reproducible=True` fails closed on servers that cannot honor it."""

from typing import Any

import pytest

from vllm import SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.exceptions import VLLMValidationError
from vllm.inputs import TokensPrompt
from vllm.v1.engine.input_processor import InputProcessor

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


@pytest.fixture(scope="module")
def vllm_config():
    return EngineArgs(
        model="facebook/opt-125m", skip_tokenizer_init=True
    ).create_engine_config()


def make_processor(vllm_config, reproducible: str) -> InputProcessor:
    vllm_config.scheduler_config.reproducible = reproducible
    return InputProcessor(vllm_config)


def process(input_processor: InputProcessor, params: SamplingParams):
    return input_processor.process_inputs(
        "req", TokensPrompt(prompt_token_ids=[1, 2, 3]), params, ("generate",)
    )


def test_reproducible_rejected_without_reproducible_mode(vllm_config):
    input_processor = make_processor(vllm_config, "off")
    process(input_processor, SamplingParams(temperature=0.0, max_tokens=4))
    with pytest.raises(VLLMValidationError, match="--reproducible") as exc:
        process(
            input_processor,
            SamplingParams(temperature=0.0, max_tokens=4, reproducible=True),
        )
    assert exc.value.parameter == "reproducible"


@pytest.mark.parametrize("reproducible", ["per-request", "all"])
def test_reproducible_sampling_requires_seed(vllm_config, reproducible):
    input_processor = make_processor(vllm_config, reproducible)
    request = process(
        input_processor,
        SamplingParams(temperature=0.0, max_tokens=4, reproducible=True),
    )
    assert request.sampling_params.reproducible
    process(
        input_processor,
        SamplingParams(temperature=0.7, seed=1, max_tokens=4, reproducible=True),
    )
    with pytest.raises(VLLMValidationError, match="requires a seed") as exc:
        process(
            input_processor,
            SamplingParams(temperature=0.7, max_tokens=4, reproducible=True),
        )
    assert exc.value.parameter == "seed"


def test_reproducible_sampling_rejects_top_p_and_top_k(vllm_config):
    """The top-k/top-p kernel splits its work by batch size, so a sampled
    reproducible request may not filter with it; greedy requests clear both."""
    input_processor = make_processor(vllm_config, "per-request")
    process(
        input_processor,
        SamplingParams(temperature=0.0, top_p=0.9, top_k=20, reproducible=True),
    )
    for name, value in [("top_p", 0.9), ("top_k", 20)]:
        params = SamplingParams(
            temperature=0.7, seed=1, reproducible=True, **{name: value}
        )
        with pytest.raises(VLLMValidationError, match="top_p or top_k") as exc:
            process(input_processor, params)
        assert exc.value.parameter == name


def test_reproducible_rejected_with_streaming_input(vllm_config):
    """A later chunk of a streaming-input session could change the request's
    kernels and cache keys, so reproducible sessions are rejected."""
    params = SamplingParams(temperature=0.0, max_tokens=4, reproducible=True)
    with pytest.raises(VLLMValidationError, match="streaming input") as exc:
        make_processor(vllm_config, "per-request").process_inputs(
            "req",
            TokensPrompt(prompt_token_ids=[1, 2, 3]),
            params,
            ("generate",),
            resumable=True,
        )
    assert exc.value.parameter == "reproducible"


@pytest.mark.parametrize("request_cls", [CompletionRequest, ChatCompletionRequest])
def test_reproducible_rejected_with_beam_search(request_cls):
    """Beam search builds its own sampling params without `reproducible`, so
    the pair is rejected instead of silently dropping the requirement."""
    body: dict[str, Any] = {"model": "m", "reproducible": True, "use_beam_search": True}
    body |= (
        {"prompt": "hi"}
        if request_cls is CompletionRequest
        else {"messages": [{"role": "user", "content": "hi"}]}
    )
    with pytest.raises(VLLMValidationError, match="beam search"):
        request_cls.model_validate(body)
