# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Example: per-step bit-exact RL weight-sync verification with vLLM.

Wraps a trainer `ModuleSource` and `LLMWeightSyncClient` with
`VerifiedWeightSyncCoordinator` so every `send_weights()` step hashes outgoing
weights on GPU (BLAKE3-256) and verifies each worker rank's pre-PWAL direct
reload destination shards bit-for-bit before post-load processing runs.

Run (1 GPU):
    VLLM_RELOAD_MODE=direct VLLM_ENABLE_V1_MULTIPROCESSING=0 \
        python examples/rl/verified_weight_sync.py --model Qwen/Qwen3-0.6B
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM

from vllm import LLM
from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed.weight_transfer import (
    LLMWeightSyncClient,
    ModuleSource,
    VerifiedWeightSyncCoordinator,
    WeightFingerprintMismatchError,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.inproc_engine import InprocTrainerInitInfo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--verify-every-n-steps", type=int, default=1)
    args = parser.parse_args()

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        distributed_executor_backend="uni",
        enforce_eager=True,
        gpu_memory_utilization=0.4,
        weight_transfer_config=WeightTransferConfig(backend="inproc"),
    )

    trainer_model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16
    ).to("cuda")

    verified = VerifiedWeightSyncCoordinator(
        source=ModuleSource(trainer_model),
        client=LLMWeightSyncClient(llm),
        verify_every_n_steps=args.verify_every_n_steps,
        on_mismatch="raise",
        diagnose_on_mismatch=True,
    )
    trainer = WeightTransferTrainerFactory.trainer_init(
        InprocTrainerInitInfo(rank=0),
        client=verified.client,
        source=verified.source,
    )

    # Step 1: verified sync succeeds bit-for-bit.
    trainer.send_weights()
    print(f"Step {verified.step_count}: verified ({verified.verified_steps} checked)")

    # Step 2: simulate an RL optimizer step and verify again.
    with torch.no_grad():
        for param in trainer_model.parameters():
            if param.is_floating_point():
                param.mul_(1.0001)
    try:
        trainer.send_weights()
        print(
            f"Step {verified.step_count}: verified ({verified.verified_steps} checked)"
        )
    except WeightFingerprintMismatchError as exc:
        print(f"Caught weight-sync corruption: {exc}")
        raise


if __name__ == "__main__":
    main()
