# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`set_batch_invariant_step` switches kernels for one step: an invariant step
gets the bits of `VLLM_BATCH_INVARIANT=1`, and the next default step gets the
default kernels and backend flags back."""

import pytest
import torch
from utils import skip_unsupported

import vllm.envs as envs
from vllm.model_executor.determinism import batch_invariant as bi
from vllm.model_executor.determinism import step
from vllm.model_executor.layers.layernorm import RMSNorm


@pytest.fixture(autouse=True)
def enable_batch_invariant_mode(monkeypatch: pytest.MonkeyPatch):
    """Override the directory fixture: the step flag runs without the env."""
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    # Restores the process to "no per-request steps" after the test.
    monkeypatch.setattr(step, "_per_request", False)


def _numerics() -> tuple:
    matmul = torch.backends.cuda.matmul
    return (
        matmul.allow_fp16_reduced_precision_reduction,
        matmul.allow_bf16_reduced_precision_reduction,
        matmul.fp32_precision,
        torch.backends.cuda.preferred_blas_library(),
    )


@skip_unsupported
def test_batch_invariant_step_round_trip(default_vllm_config):
    torch.manual_seed(0)
    logits = torch.randn(257, 151936, device="cuda")
    default_lsm = torch.log_softmax(logits, dim=-1)
    default_numerics = _numerics()

    bi.init_per_request_batch_invariance(default_vllm_config)
    norm = RMSNorm(4096, dtype=torch.bfloat16).cuda()
    norm.weight.data.normal_()
    # 300 rows: the C++ fused add + RMSNorm launch changes at 256 rows by default.
    h, r = torch.randn(2, 300, 4096, device="cuda", dtype=torch.bfloat16)
    default_norm, default_add_norm = norm(h), norm(h.clone(), r.clone())
    try:
        bi.set_batch_invariant_step(True)
        assert step.is_batch_invariant()
        invariant_lsm, invariant_norm = torch.log_softmax(logits, dim=-1), norm(h)
        assert torch.equal(invariant_lsm, bi.log_softmax(logits, dim=-1))
        assert torch.equal(invariant_lsm[:1], torch.log_softmax(logits[:1], dim=-1))
        assert torch.equal(
            invariant_norm,
            bi.rms_norm_batch_invariant(h, norm.weight, norm.variance_epsilon),
        )
        # With a residual the batch-invariant path is the C++ fused kernel,
        # whose launch must not depend on the number of rows either.
        out, res = norm(h.clone(), r.clone())
        for i in range(len(h)):
            out1, res1 = norm(h[i : i + 1].clone(), r[i : i + 1].clone())
            assert torch.equal(out[i : i + 1], out1), f"row {i}"
            assert torch.equal(res[i : i + 1], res1), f"row {i}"
    finally:
        bi.set_batch_invariant_step(False)

    assert not step.is_batch_invariant()
    assert _numerics() == default_numerics
    assert torch.equal(torch.log_softmax(logits, dim=-1), default_lsm)
    assert torch.equal(norm(h), default_norm)
    for got, want in zip(norm(h.clone(), r.clone()), default_add_norm):
        assert torch.equal(got, want)
    # Otherwise the round trip above could not tell the two kernels apart.
    assert not torch.equal(invariant_lsm, default_lsm)
