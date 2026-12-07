# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deployment policy for the Muse Spark post-expert-norm MoE (CPU only)."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.models.muse_spark.nvidia.muse_moe_runner import (
    _validate_route_major_deployment,
    needs_pre_norm_all_reduce,
    validate_deployment,
)


def _moe_config(
    *,
    tp_size: int = 1,
    ep_size: int = 1,
    dp_size: int = 1,
    sp_size: int = 1,
    enable_eplb: bool = False,
    routing_method: RoutingMethodType = RoutingMethodType.MiniMax2,
    skip_final_all_reduce: bool = False,
) -> FusedMoEConfig:
    parallel_config = FusedMoEParallelConfig(
        tp_size=tp_size,
        pcp_size=1,
        dp_size=dp_size,
        ep_size=ep_size,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=sp_size,
        use_ep=ep_size > 1,
        all2all_backend="allgather_reducescatter",
        enable_eplb=enable_eplb,
    )
    return FusedMoEConfig(
        num_experts=32,
        experts_per_token=8,
        hidden_dim=2048,
        intermediate_size=1024,
        num_local_experts=32 // ep_size,
        num_logical_experts=32,
        moe_parallel_config=parallel_config,
        in_dtype=torch.bfloat16,
        max_num_tokens=64,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=routing_method,
        skip_final_all_reduce=skip_final_all_reduce,
    )


@pytest.mark.parametrize(
    "kwargs,expect_pre",
    [
        # TP shards the intermediate dim, so GEMM2 rows are partial sums and
        # must be summed *before* the row-wise norm.
        ({"tp_size": 8}, True),
        # EP leaves every expert whole on its owning rank, so the ranks hold
        # disjoint addends, summed after the norm by the runner's all-reduce...
        ({"ep_size": 8}, False),
        # ...or, with DP+EP, by the prepare/finalize combine.
        ({"ep_size": 8, "dp_size": 2, "sp_size": 4}, False),
        ({"ep_size": 8, "dp_size": 2}, False),
        ({}, False),
    ],
)
def test_supported_deployments_reduce_only_before_the_norm(kwargs, expect_pre):
    """The finalizer's only collective is the pre-norm TP all-reduce.

    Under EP, DP ranks call it with different token counts, so any other
    collective would hang.
    """
    config = _moe_config(**kwargs)
    validate_deployment(config, kernel_routes=True)
    assert needs_pre_norm_all_reduce(config) is expect_pre


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"routing_method": RoutingMethodType.Unspecified}, "MiniMax2"),
        ({"routing_method": RoutingMethodType.DeepSeekV3}, "MiniMax2"),
        ({"enable_eplb": True}, "EPLB"),
        # Sequence parallel without an all2all combine has nothing to fold
        # the reduce-scatter into.
        ({"tp_size": 8, "sp_size": 8}, "sequence-parallel"),
        # The runner reduces inside, so an un-reduced output cannot be honored.
        ({"tp_size": 8, "skip_final_all_reduce": True}, "un-reduced"),
    ],
)
def test_unsupported_deployments_are_rejected(kwargs, reason):
    """Unsupported deployments must raise, not skip the norm or miscount sums."""
    with pytest.raises((NotImplementedError, ValueError), match=reason):
        validate_deployment(_moe_config(**kwargs), kernel_routes=True)


def test_routing_is_only_constrained_when_the_kernel_routes():
    """Modular experts take topk_ids from MuseSparkRouter, so any routing works."""
    config = _moe_config(routing_method=RoutingMethodType.Unspecified)
    validate_deployment(config, kernel_routes=False)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"tp_size": 8}, None),
        ({"ep_size": 8}, None),
        ({"dp_size": 2}, "DP1"),
        ({"sp_size": 2}, "sequence-parallel"),
        ({"enable_eplb": True}, "EPLB"),
    ],
)
def test_hopper_route_major_deployments(kwargs, match):
    if match is None:
        _validate_route_major_deployment(_moe_config(**kwargs))
        return
    with pytest.raises(NotImplementedError, match=match):
        _validate_route_major_deployment(_moe_config(**kwargs))


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_muse_spark_unquantized_moe_bi_and_default_backend(
    default_vllm_config, batch_invariant: bool, monkeypatch: pytest.MonkeyPatch
):
    """On Blackwell (SM100), MuseSparkUnquantizedFusedMoE routes to BI
    TritonExperts under VLLM_BATCH_INVARIANT=1, rejects explicit non-BI
    backends under BI, and keeps TrtLlmBf16ExpertsMonolithic in default mode."""
    import vllm.envs as envs
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe import (
        TrtLlmBf16ExpertsMonolithic,
    )
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
    )
    from vllm.models.muse_spark.nvidia.muse_moe_runner import (
        MuseSparkUnquantizedFusedMoE,
    )
    from vllm.platforms import current_platform

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    monkeypatch.setattr(
        type(current_platform),
        "is_device_capability_family",
        lambda _self, cap: cap == 100,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method."
        "select_unquantized_moe_backend",
        lambda moe_config: (UnquantizedMoeBackend.TRITON, TritonExperts),
    )

    method = MuseSparkUnquantizedFusedMoE(_moe_config())
    if batch_invariant:
        assert method.unquantized_backend == UnquantizedMoeBackend.TRITON
        assert method.experts_cls is TritonExperts
        assert method.use_route_major is True

        explicit_trtllm = _moe_config()
        explicit_trtllm.moe_backend = "flashinfer_trtllm"
        with pytest.raises(NotImplementedError, match="TritonExperts"):
            MuseSparkUnquantizedFusedMoE(explicit_trtllm)
    else:
        assert method.unquantized_backend == UnquantizedMoeBackend.FLASHINFER_TRTLLM
        assert method.experts_cls is TrtLlmBf16ExpertsMonolithic
        assert method.use_route_major is False


def test_muse_spark_nvfp4_moe_fails_closed_under_bi(
    default_vllm_config, monkeypatch: pytest.MonkeyPatch
):
    """Under VLLM_BATCH_INVARIANT=1, ModelOpt NVFP4 accepts VLLM_CUTLASS
    (Blackwell), fails closed on non-CUTLASS backends (e.g., Hopper EMULATION),
    and online nvfp4_per_token still fails closed."""
    from types import SimpleNamespace

    import vllm.envs as envs
    from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
        CutlassExpertsFp4,
    )
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
    from vllm.model_executor.layers.quantization.online.nvfp4 import (
        Nvfp4OnlineMoEMethod,
    )
    from vllm.models.muse_spark.nvidia.muse_moe_runner import (
        MuseSparkModelOptNvFp4FusedMoE,
        MuseSparkRoutedExperts,
    )

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    quant_cfg = ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True, exclude_modules=[]
    )

    # Blackwell: oracle selects VLLM_CUTLASS -> accepted and binds CutlassExpertsFp4.
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.modelopt.select_nvfp4_moe_backend",
        lambda **_: (NvFp4MoeBackend.VLLM_CUTLASS, CutlassExpertsFp4),
    )
    method = MuseSparkModelOptNvFp4FusedMoE(quant_cfg, _moe_config())
    assert method.nvfp4_backend == NvFp4MoeBackend.VLLM_CUTLASS
    assert method.experts_cls is CutlassExpertsFp4

    # Non-Blackwell (e.g., Hopper oracle falls back to EMULATION): fails closed.
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.modelopt.select_nvfp4_moe_backend",
        lambda **_: (NvFp4MoeBackend.EMULATION, None),
    )
    with pytest.raises(
        NotImplementedError,
        match=r"VLLM_BATCH_INVARIANT=1.*fp8_per_channel",
    ):
        MuseSparkModelOptNvFp4FusedMoE(quant_cfg, _moe_config())

    # Online nvfp4_per_token on excluded BF16 layers (0 & 61) also fails closed.
    fake_online = SimpleNamespace(
        resolve_quant_method_cls=lambda _cls, _prefix: (
            None,
            "nvfp4_per_token",
            None,
            None,
            Nvfp4OnlineMoEMethod,
        )
    )
    fake_quant = SimpleNamespace(online_quantization_config=fake_online)
    routed = object.__new__(MuseSparkRoutedExperts)
    with pytest.raises(
        NotImplementedError,
        match=r"nvfp4_per_token.*VLLM_BATCH_INVARIANT=1",
    ):
        routed._get_quant_method(
            "model.layers.0.feed_forward.experts",
            fake_quant,  # type: ignore[arg-type]
            _moe_config(),
        )


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_post_expert_finalize_tp_threshold_bi_vs_default(
    batch_invariant: bool, monkeypatch: pytest.MonkeyPatch
):
    """Under BI, MusePostExpertFinalize.__init__ disables TP finalize across
    all token counts (eliminating the 8192 switch); default mode is unchanged."""
    import sys
    import types

    import vllm.envs as envs
    import vllm.models.muse_spark.nvidia.muse_moe_runner as runner_mod
    from vllm.models.muse_spark.common.layers import MuseSparkRMSNormWithInputScale
    from vllm.models.muse_spark.nvidia.muse_moe_runner import MusePostExpertFinalize

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        runner_mod,
        "get_tp_group",
        lambda: types.SimpleNamespace(device_group=object()),
    )
    fake_tp_mod = types.ModuleType("flashinfer.comm.tp_moe_finalize_rmsnorm")
    monkeypatch.setattr(
        fake_tp_mod,
        "init_tp_moe_finalize_rmsnorm",
        lambda _group: True,
        raising=False,
    )
    monkeypatch.setitem(
        sys.modules, "flashinfer.comm.tp_moe_finalize_rmsnorm", fake_tp_mod
    )

    norm = MuseSparkRMSNormWithInputScale(hidden_size=4096, eps=1e-8)
    norm.weight.data = norm.weight.data.to(torch.bfloat16)
    finalize = MusePostExpertFinalize(norm, _moe_config(tp_size=4))
    rows = torch.empty((1, 4096), dtype=torch.bfloat16)
    weights = torch.empty((1, 8), dtype=torch.float32)

    if batch_invariant:
        assert finalize._tp_finalize_enabled is False
        assert finalize._create_all_reduce(_moe_config(ep_size=4)) is None
        for num_tokens in (1, 16, 256, 8192, 8193, 16384):
            assert finalize._can_fuse_tp(rows, weights, num_tokens, 8) is False
    else:
        assert finalize._tp_finalize_enabled is True
        assert finalize._can_fuse_tp(rows, weights, 1, 8) is True
        assert finalize._can_fuse_tp(rows, weights, 8192, 8) is True
        assert finalize._can_fuse_tp(rows, weights, 8193, 8) is False
