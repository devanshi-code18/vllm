# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer's batch-invariant FP8 per-tensor MoE for VLLM_BATCH_INVARIANT=1."""

from typing import TYPE_CHECKING

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import fi_moe_largest_bucket
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8StaticTensorSym,
)
from vllm.utils.flashinfer import has_flashinfer_batch_invariant_fp8_moe

if TYPE_CHECKING:
    from flashinfer.fused_moe import MoEWeightPack

# FlashInfer's class needs 16-byte e4m3 rows of the activations and weights,
# at most 16 experts per token and at most 1024 experts.
_ROW_ALIGN = 16
_MAX_TOP_K = 16
_MAX_EXPERTS = 1024


class FlashInferBatchInvariantFp8Experts(mk.FusedMoEExpertsModular):
    """FlashInfer's `BatchInvariantFp8PerTensorConfig` MoE (FlashInfer >= 0.7.6)
    on SM100 / SM103 / SM107, selected by `--moe-backend
    flashinfer_batch_invariant` under VLLM_BATCH_INVARIANT=1.

    A token's output bits depend only on its own FP8 row, its top-k experts and
    routing weights: every tile config the class picks for a batch gives the
    same bits, and it adds up the top-k expert outputs in slot order in fp32.
    vLLM's router picks the experts. The class reads the e4m3 weights and
    per-expert scales vLLM prepares for every FP8 MoE backend.
    """

    kept_constants: tuple[str, ...] = ("_m_inter",)

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)
        from flashinfer.fused_moe import (
            BackendOptions,
            BatchInvariantFp8PerTensorConfig,
            ExecutionConfig,
            ExpertConfig,
            MoEConfig,
            MoELayer,
            QuantConfig,
            QuantFormat,
            RoutingConfig,
        )

        self._layer = MoELayer(
            MoEConfig(
                routing=RoutingConfig(
                    num_experts=moe_config.num_experts,
                    top_k=moe_config.experts_per_token,
                ),
                quant=QuantConfig(
                    weight=QuantFormat.FP8PerTensor,
                    activation=QuantFormat.FP8PerTensor,
                ),
                experts=ExpertConfig(
                    intermediate_size=moe_config.intermediate_size_per_partition
                ),
                backend=BackendOptions((BatchInvariantFp8PerTensorConfig(),)),
                execution=ExecutionConfig(
                    tune_max_num_tokens=fi_moe_largest_bucket(moe_config)
                ),
            )
        )
        # GEMM1's epilogue requantizes the intermediate with this multiplier,
        # as vLLM's static quantization multiplies by the scale's reciprocal.
        assert quant_config.a2_scale is not None
        self._m_inter = (1.0 / quant_config.a2_scale.float()).reshape(1)
        self._weights: MoEWeightPack | None = None

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        name = "FlashInfer's batch-invariant MoE"
        if not envs.VLLM_BATCH_INVARIANT:
            return False, f"{name} needs VLLM_BATCH_INVARIANT=1"
        if (
            moe_config.hidden_dim % _ROW_ALIGN
            or moe_config.intermediate_size_per_partition % _ROW_ALIGN
        ):
            return False, (
                f"{name} needs hidden and intermediate sizes that are multiples "
                f"of {_ROW_ALIGN}"
            )
        if moe_config.experts_per_token > _MAX_TOP_K:
            return False, f"{name} supports at most {_MAX_TOP_K} experts per token"
        if moe_config.num_experts > _MAX_EXPERTS:
            return False, f"{name} supports at most {_MAX_EXPERTS} experts"
        if (
            moe_config.has_bias
            or moe_config.swiglu_limit is not None
            or moe_config.swiglu_alpha is not None
            or moe_config.swiglu_beta is not None
        ):
            return False, (
                f"{name} applies plain SwiGLU without expert biases or "
                "SwiGLU alpha/beta/limit"
            )
        return mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )

    @staticmethod
    def prepare_fp8_weights(
        layer: torch.nn.Module,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reorder vLLM's `[E, 2I, H]` w13 (gate rows, then up rows) into the
        GEMM1 weight of FlashInfer's class (up and gate rows interleaved). A row
        permutation: the FP8 bytes are kept."""
        from flashinfer.fused_moe.batch_invariant.api import interleave_fc1

        gate, up = w13.chunk(2, dim=1)
        return interleave_fc1(torch.cat([up, gate], dim=1)), w2, w13_scale, w2_scale

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return has_flashinfer_batch_invariant_fp8_moe()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # The class takes static per-tensor multipliers for the input and the
        # intermediate: a dynamic scale would depend on the batch.
        return (weight_key, activation_key) == (
            kFp8StaticTensorSym,
            kFp8StaticTensorSym,
        )

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_routing_method(
        routing_method: RoutingMethodType,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # Llama 4 applies the router weight to the input; the class always
        # weights the expert outputs.
        return routing_method != RoutingMethodType.Llama4

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        # The class computes the full expert set: no expert-parallel shards.
        return (
            moe_parallel_config.ep_size == 1
            and not moe_parallel_config.use_all2all_kernels
            and not moe_parallel_config.enable_eplb
        )

    @staticmethod
    def _supports_batch_invariance() -> bool:
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from flashinfer.fused_moe import MoEWeightPack, SwiGLU
        from flashinfer.fused_moe.batch_invariant.api_fp8 import MoEWeightsE4M3
        from flashinfer.fused_moe.batch_invariant.spec import activation_of

        qc = self.quant_config
        assert qc.w1_scale is not None and qc.w2_scale is not None
        assert qc.a1_scale is not None and qc.a2_scale is not None
        chain = activation_of(SwiGLU())
        # The class's weight view built from vLLM's prepared FP8 weights and
        # scales: FlashInfer's prepare_weights() takes bf16 experts and would
        # quantize them again.
        weights = MoEWeightsE4M3(
            w1q=layer.w13_weight,
            w2q=layer.w2_weight,
            s_w1=qc.w1_scale.float().reshape(-1).contiguous(),
            s_w2=qc.w2_scale.float().reshape(-1).contiguous(),
            s_x=qc.a1_scale.float().reshape(1),
            s_inter=qc.a2_scale.float().reshape(1),
            m_inter=self._m_inter,
            gated=chain.gated,
            act=chain.act,
            params=chain.params,
        )
        pack = MoEWeightPack()
        pack.prepare_for("batch_invariant_fp8_per_tensor", weights.view())
        self._weights = pack

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return (0,), (0,), (M, K)

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        from flashinfer.fused_moe import MoEActivationPack, RoutingInputMode

        assert self._weights is not None, "process_weights_after_loading not run"
        assert expert_map is None and not apply_router_weight_on_input
        assert hidden_states.dtype == torch.float8_e4m3fn
        pack = MoEActivationPack(
            hidden_states,
            None,
            topk_ids.to(torch.int32),
            topk_weights.to(torch.float32),
            routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
            output=output,
        )
        # FlashInfer 0.7.6's batch-invariant runner returns its own buffer.
        result = self._layer(pack, self._weights)
        if result is not output:
            output.copy_(result)
