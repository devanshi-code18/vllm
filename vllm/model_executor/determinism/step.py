# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step batch invariance state for `--reproducible per-request`.

With `--reproducible per-request`, a step runs batch-invariant kernels only
when the scheduler marks it invariant (some scheduled request asked for
`reproducible=True`). Per-call dispatch points read `is_batch_invariant()`
instead of `envs.VLLM_BATCH_INVARIANT`. Invariant steps never run compiled
code, so traced graphs only ever see `False` from the step flag.
"""

import vllm.envs as envs

_per_request: bool = False
_step_invariant: bool = False


def is_batch_invariant() -> bool:
    """Whether the current call must use batch-invariant kernels."""
    return _step_invariant or envs.VLLM_BATCH_INVARIANT


def per_request_enabled() -> bool:
    """Whether this process serves `--reproducible per-request`."""
    return _per_request


def batch_invariance_possible() -> bool:
    """Whether any step of this process may run batch-invariant kernels.

    Startup checks (backend support, refused features) use this.
    """
    return _per_request or envs.VLLM_BATCH_INVARIANT
