# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any, Literal

from vllm.distributed.weight_transfer.base import (
    WeightTransferInitRequest,
    WeightTransferUpdateRequest,
)
from vllm.entrypoints.common.offline import OfflineInferenceMixin


class RLOfflineMixin(OfflineInferenceMixin):
    def init_weight_transfer_engine(
        self, request: WeightTransferInitRequest | dict
    ) -> None:
        """Initialize weight transfer for RL training.

        Args:
            request: Weight transfer initialization request with backend-specific info

        """
        init_info_dict = (
            request["init_info"] if isinstance(request, dict) else request.init_info
        )

        self.llm_engine.collective_rpc(
            "init_weight_transfer_engine", kwargs={"init_info": init_info_dict}
        )

    def shutdown_weight_transfer_engine(self) -> None:
        """Release the trainer connection without shutting down inference."""
        self.llm_engine.collective_rpc("shutdown_weight_transfer_engine")

    def start_weight_update(self) -> None:
        """Start a new weight update."""
        self.llm_engine.collective_rpc("start_weight_update")

    def start_draft_weight_update(self) -> None:
        """Start a new weight update targeting the speculative draft model."""
        self.llm_engine.collective_rpc("start_draft_weight_update")

    def update_weights(self, request: WeightTransferUpdateRequest | dict) -> None:
        """Update the weights of the model.

        Args:
            request: Weight update request with backend-specific update info

        """
        update_info_dict = (
            request["update_info"] if isinstance(request, dict) else request.update_info
        )

        self.llm_engine.collective_rpc(
            "update_weights", kwargs={"update_info": update_info_dict}
        )

    def get_weight_shard_plans(
        self, metadata: list[dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        """Export per-worker `RankShardPlan` dicts for layout-aware verification."""
        kwargs = {"metadata": metadata} if metadata is not None else None
        return self.llm_engine.collective_rpc("get_weight_shard_plan", kwargs=kwargs)

    def verify_weight_update(
        self,
        expected_fingerprints: dict[str, dict[str, Any]],
        *,
        metadata: list[dict[str, Any]] | None = None,
        on_mismatch: Literal["raise", "log", "return"] = "raise",
    ) -> list[dict[str, Any]]:
        """Verify pre-PWAL direct-reloaded weights across all workers."""
        return self.llm_engine.collective_rpc(
            "verify_weight_update",
            kwargs={
                "expected_fingerprints": expected_fingerprints,
                "metadata": metadata,
                "on_mismatch": on_mismatch,
            },
        )

    def get_last_weight_fingerprints(
        self, *, include_shards: bool = True
    ) -> list[dict[str, Any] | None]:
        """Fetch each worker's latest computed fingerprint (for mismatch triage)."""
        return self.llm_engine.collective_rpc(
            "get_last_weight_fingerprint", kwargs={"include_shards": include_shards}
        )

    def finish_weight_update(
        self,
        weight_version: str | None = None,
        *,
        expected_fingerprints: dict[str, dict[str, Any]] | None = None,
        fingerprint_metadata: list[dict[str, Any]] | None = None,
        on_fingerprint_mismatch: Literal["raise", "log", "return"] = "raise",
    ) -> list[dict[str, Any] | None] | None:
        """Finish the weight update and optionally verify against trainer digests."""
        if expected_fingerprints is None:
            self.llm_engine.collective_rpc("finish_weight_update")
            result: list[dict[str, Any] | None] | None = None
        else:
            result = self.llm_engine.collective_rpc(
                "finish_weight_update",
                kwargs={
                    "expected_fingerprints": expected_fingerprints,
                    "fingerprint_metadata": fingerprint_metadata,
                    "on_fingerprint_mismatch": on_fingerprint_mismatch,
                },
            )
        if weight_version is not None:
            self.llm_engine.set_weight_version(weight_version)
        return result

    def update_weight_version(self, new_version: str) -> None:
        """Set the weight version without updating weights."""
        self.llm_engine.set_weight_version(new_version)

    def get_weight_version(self) -> str:
        """Return the latest committed weight version."""
        return self.llm_engine.get_weight_version()
