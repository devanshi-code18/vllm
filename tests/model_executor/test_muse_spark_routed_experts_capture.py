# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for R3 (--enable-return-routed-experts) on Muse Spark fast paths.

Covers:
- MuseSparkMegaMoEExperts & MuseSparkHybridMoEExperts implementing
  RoutedExpertsCaptureSource, binding cleanly in both pure-MegaMoE and mixed
  boundary-runner + MegaMoE models with zero skipped layers.
- Routing capture on MegaMoE.forward, HybridMoE._forward_trtllm_bf16, and
  MuseSparkMoE._stage_megamoe_inputs (TRT-LLM decode, MegaMoE prefill, and
  TP-sharded SP rows restored via all_gather + truncation).
- MuseMoERunner.forward_prepared_nvfp4 capturing decode rows for both pre-routed
  `(topk_ids, topk_weights)` and monolithic `router_logits` paths (no dropped
  decode rows), fail-closed on unsupported monolithic kernels, and default mode
  unchanged when `routing_sink is None`.
- specialized_decode.runtime.unsupported() refusing enable_return_routed_experts.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from vllm.config import (
    AuxOutputConfig,
    CacheConfig,
    CompilationConfig,
    CompilationMode,
    CUDAGraphMode,
    KernelConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.forward_context import (
    BatchDescriptor,
    ForwardContext,
    override_forward_context,
)
from vllm.model_executor.layers.fused_moe import (
    routed_experts_capturer as capturer_mod,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEExpertsMonolithic,
)
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsCapturer,
    RoutedExpertsCaptureSource,
    bind_routed_experts_capturer,
)
from vllm.models.muse_spark.common.layers import (
    MuseSparkRMSNorm,
    MuseSparkRMSNormWithInputScale,
)
from vllm.models.muse_spark.common.moe import MuseSparkRouter
from vllm.models.muse_spark.nvidia import hybrid_moe as hybrid_mod
from vllm.models.muse_spark.nvidia import mega_moe as mega_mod
from vllm.models.muse_spark.nvidia import model as muse_model
from vllm.models.muse_spark.nvidia import muse_moe_runner as runner_mod
from vllm.models.muse_spark.nvidia.specialized_decode import runtime as sd_runtime

pytestmark = pytest.mark.cpu_test


def _make_capturer(
    *, max_tokens: int = 16, num_layers: int = 4, top_k: int = 8, tp_size: int = 1
) -> RoutedExpertsCapturer:
    c = RoutedExpertsCapturer.__new__(RoutedExpertsCapturer)
    c.dp_rank = 0
    c.tp_size = tp_size
    c.restore_rows = c._restore_local_topk_ids
    c.output_dtype = torch.uint8
    c.device_buffer = torch.full((max_tokens, num_layers, top_k), -1, dtype=torch.int32)
    return c


def _make_post_norm(hidden: int = 256) -> MuseSparkRMSNormWithInputScale:
    norm = MuseSparkRMSNormWithInputScale(
        hidden_size=hidden,
        eps=1e-8,
        has_weight=True,
        is_post_norm=True,
        zero_centered_gamma=True,
        post_norm_gain_center_type="one",
    )
    assert norm.weight is not None
    norm.weight.data = norm.weight.data.to(torch.bfloat16)
    return norm


def _make_megamoe(
    *, layer_idx: int, is_nvfp4: bool, vllm_config: VllmConfig | None = None
) -> mega_mod.MuseSparkMegaMoEExperts:
    return mega_mod.MuseSparkMegaMoEExperts(
        vllm_config or VllmConfig(),
        num_experts=16,
        num_local_experts=4,
        experts_start_idx=0,
        top_k=8,
        hidden_size=256,
        intermediate_size=256,
        post_expert_norm=_make_post_norm(256),
        num_max_tokens_per_rank=16,
        is_sequence_parallel=False,
        is_nvfp4=is_nvfp4,
        prefix=f"model.layers.{layer_idx}.feed_forward.experts",
    )


def _forward_ctx(num_tokens: int) -> ForwardContext:
    return ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
    )


def _make_monolithic_moe_runner(
    *,
    layer_idx: int,
    experts: Any,
    max_num_tokens: int = 8,
) -> runner_mod.MuseMoERunner:
    pc = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        dp_size=1,
        dp_rank=0,
        ep_size=1,
        ep_rank=0,
        pcp_size=1,
        pcp_rank=0,
        sp_size=1,
        use_ep=False,
        all2all_backend="naive",
        enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=256,
        experts_per_token=8,
        hidden_dim=256,
        intermediate_size=256,
        num_local_experts=256,
        num_logical_experts=256,
        moe_parallel_config=pc,
        in_dtype=torch.bfloat16,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.MiniMax2,
        max_num_tokens=max_num_tokens,
    )
    experts.moe_config = moe_cfg
    quant_method = SimpleNamespace(
        is_monolithic=True,
        moe_kernel=SimpleNamespace(impl=SimpleNamespace(fused_experts=experts)),
    )
    r = object.__new__(runner_mod.MuseMoERunner)
    nn.Module.__init__(r)
    r.layer_name = f"model.layers.{layer_idx}.feed_forward.experts"
    r.moe_config = moe_cfg
    r.router = MuseSparkRouter(
        top_k=8,
        num_experts=256,
        expert_bias=torch.zeros(256),
        route_scale=1.0,
    )
    r.routed_experts = SimpleNamespace(  # type: ignore[assignment]
        quant_method=quant_method,
        routing_sink=None,
        w13_weight=None,
        w2_weight=None,
        activation=MoEActivation.SILU,
        global_num_experts=256,
        expert_map=None,
        apply_router_weight_on_input=False,
        e_score_correction_bias=None,
        routed_scaling_factor=1.0,
    )
    r._prepared_experts_override = experts  # type: ignore[attr-defined]
    return r


class _FakePreparedExperts(FusedMoEExpertsMonolithic):
    @staticmethod
    def _supports_current_device() -> bool:
        return True

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(*args: object, **kwargs: object) -> bool:
        return True

    @staticmethod
    def _supports_activation(*args: object, **kwargs: object) -> bool:
        return True

    @staticmethod
    def _supports_parallel_config(*args: object, **kwargs: object) -> bool:
        return True

    @staticmethod
    def activation_format() -> Any:  # type: ignore[override]
        return None

    def __init__(
        self,
        *,
        supports_capture: bool = True,
        planted: torch.Tensor | None = None,
    ) -> None:
        self._supports = supports_capture
        self._planted = planted
        self.apply_replay_outs: list[torch.Tensor | None] = []

    def supports_routing_replay_capture(self) -> bool:
        return self._supports

    def apply_routed(self, a1q: torch.Tensor, *args: object) -> torch.Tensor:
        return torch.zeros((a1q.shape[0], 256), dtype=torch.bfloat16)

    def apply(
        self,
        hidden_states: torch.Tensor,
        *args: Any,
        routing_replay_out: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        self.apply_replay_outs.append(routing_replay_out)
        if routing_replay_out is not None and self._planted is not None:
            routing_replay_out.copy_(self._planted[: len(hidden_states)])
        return torch.zeros((hidden_states.shape[0], 256), dtype=torch.bfloat16)


@pytest.mark.parametrize("is_nvfp4", [False, True])
def test_megamoe_binds_and_records_forward(
    is_nvfp4: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pure-MegaMoE models bind cleanly and capture logical IDs in forward()."""
    vllm_config = VllmConfig()
    layers = nn.ModuleList(
        [
            _make_megamoe(layer_idx=i, is_nvfp4=is_nvfp4, vllm_config=vllm_config)
            for i in range(4)
        ]
    )
    for idx, mod in enumerate(layers):
        assert isinstance(mod, RoutedExpertsCaptureSource)
        assert mod.layer_id == idx
        assert mod.capture_fn is None

    capturer = _make_capturer(max_tokens=8, num_layers=4, top_k=8)
    bind_routed_experts_capturer(layers, capturer)
    assert all(mod.capture_fn is not None for mod in layers)

    fake_buf = SimpleNamespace(
        x=torch.zeros((8, 256), dtype=torch.bfloat16),
        x_sf=torch.zeros((8, 16), dtype=torch.uint8),
        topk_idx=torch.zeros((8, 8), dtype=torch.int64),
        topk_weights=torch.zeros((8, 8), dtype=torch.float32),
    )
    monkeypatch.setattr(mega_mod, "prepare_megamoe_nvfp4_inputs", lambda *a, **kw: None)
    monkeypatch.setattr(mega_mod, "prepare_megamoe_bf16_inputs", lambda *a, **kw: None)

    hidden = torch.zeros((3, 256), dtype=torch.bfloat16)
    weights = torch.full((3, 8), 0.125, dtype=torch.float32)
    with override_forward_context(_forward_ctx(3)):
        for idx, mod in enumerate(layers):
            mod._transformed_l1 = torch.empty(0)
            monkeypatch.setattr(mod, "get_symm_buffer", lambda: fake_buf)
            monkeypatch.setattr(mod, "forward_prepared", lambda h, b: h)
            planted = torch.arange(24, dtype=torch.int64).view(3, 8) + idx * 10
            mod(hidden, weights, planted)
            torch.testing.assert_close(
                capturer.device_buffer[:3, idx], planted.to(torch.int32)
            )


def test_mixed_boundary_runner_and_megamoe_binding() -> None:
    """Mixed MuseMoERunner (layers 0, 3) + MegaMoE (layers 1, 2) binds all 4 layers."""
    vllm_config = VllmConfig()
    runner0 = _make_monolithic_moe_runner(layer_idx=0, experts=_FakePreparedExperts())
    mega1 = _make_megamoe(layer_idx=1, is_nvfp4=True, vllm_config=vllm_config)
    mega2 = _make_megamoe(layer_idx=2, is_nvfp4=True, vllm_config=vllm_config)
    runner3 = _make_monolithic_moe_runner(layer_idx=3, experts=_FakePreparedExperts())

    model = nn.ModuleList([runner0, mega1, mega2, runner3])
    capturer = _make_capturer(max_tokens=8, num_layers=4, top_k=8)
    bind_routed_experts_capturer(model, capturer)

    assert runner0.routed_experts.routing_sink is not None
    assert runner3.routed_experts.routing_sink is not None
    assert mega1.capture_fn is not None
    assert mega2.capture_fn is not None


def test_megamoe_prefix_without_layer_index_does_not_fail_init() -> None:
    """Lazy layer_id property keeps unit-test prefixes without digits working."""
    mod = mega_mod.MuseSparkMegaMoEExperts(
        VllmConfig(),
        num_experts=16,
        num_local_experts=16,
        experts_start_idx=0,
        top_k=8,
        hidden_size=256,
        intermediate_size=256,
        post_expert_norm=_make_post_norm(256),
        num_max_tokens_per_rank=8,
        is_nvfp4=False,
        prefix="shared_layout.native",
    )
    assert mod.capture_fn is None


def test_hybrid_bf16_trtllm_decode_captures_pre_padding_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MuseSparkHybridMoEExperts._forward_trtllm_bf16 captures logical IDs."""
    hybrid = hybrid_mod.MuseSparkHybridMoEExperts(
        VllmConfig(),
        num_experts=16,
        num_local_experts=4,
        experts_start_idx=0,
        top_k=8,
        hidden_size=256,
        intermediate_size=256,
        post_expert_norm=_make_post_norm(256),
        num_max_tokens_per_rank=16,
        is_nvfp4=False,
        prefix="model.layers.2.feed_forward.experts",
    )
    assert isinstance(hybrid, RoutedExpertsCaptureSource)
    capturer = _make_capturer(max_tokens=8, num_layers=4, top_k=8)
    bind_routed_experts_capturer(hybrid, capturer)

    seen_masked: list[torch.Tensor] = []

    def _fake_trtllm_bf16(**kwargs: object) -> str:
        ids = kwargs["topk_ids"]
        assert isinstance(ids, tuple)
        seen_masked.append(ids[0].clone())
        return "raw"

    fake_fi_moe = SimpleNamespace(
        WeightLayout=SimpleNamespace(BlockMajorK="bmk"),
        trtllm_bf16_routed_moe=_fake_trtllm_bf16,
    )
    monkeypatch.setitem(
        sys.modules, "flashinfer", SimpleNamespace(fused_moe=fake_fi_moe)
    )
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe", fake_fi_moe)
    monkeypatch.setattr(
        hybrid, "_finalize_all_reduce", lambda raw, n, dev: torch.zeros((n, 256))
    )
    monkeypatch.setattr(
        hybrid, "get_padding_mask", lambda n: torch.tensor([False, False, True])
    )

    planted = torch.arange(24, dtype=torch.int32).view(3, 8)
    with override_forward_context(_forward_ctx(3)):
        hybrid._forward_trtllm_bf16(
            torch.zeros((3, 256), dtype=torch.bfloat16),
            torch.full((3, 8), 0.125, dtype=torch.float32),
            planted,
        )
    torch.testing.assert_close(capturer.device_buffer[:3, 2], planted)
    assert torch.all(seen_masked[0][2] == -1)
    assert torch.equal(seen_masked[0][:2], planted[:2])


@pytest.mark.parametrize(
    "use_trtllm,sp_active,tp_size,num_tokens",
    [
        (False, False, 1, 4),
        (True, False, 1, 4),
        # TP=4 SP-sharded with non-divisible batch (5 tokens -> shard_n=2).
        (False, True, 4, 5),
    ],
)
def test_stage_megamoe_inputs_captures_after_aux_join(
    use_trtllm: bool,
    sp_active: bool,
    tp_size: int,
    num_tokens: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_stage_megamoe_inputs captures routing for TRT-LLM, MegaMoE, and SP shards."""
    capturer = _make_capturer(max_tokens=8, num_layers=4, top_k=8, tp_size=tp_size)
    experts = _make_megamoe(layer_idx=1, is_nvfp4=True)
    experts._transformed_l1 = torch.empty(0)
    bind_routed_experts_capturer(experts, capturer)

    shard_n = (num_tokens + tp_size - 1) // tp_size if sp_active else num_tokens
    full_planted = (
        torch.arange(num_tokens * 8, dtype=torch.int32).view(num_tokens, 8) + 3
    )
    padded_planted = torch.zeros((shard_n * tp_size, 8), dtype=torch.int32)
    padded_planted[:num_tokens] = full_planted
    rank0_shard = padded_planted[:shard_n]

    if sp_active:
        # Simulate TP all_gather across 4 ranks returning full padded shards.
        monkeypatch.setattr(
            capturer_mod,
            "get_tp_group",
            lambda: SimpleNamespace(
                all_gather=lambda local, dim=0: torch.cat(
                    [local, padded_planted[shard_n:]], dim=dim
                )
            ),
        )

    fake_buf = SimpleNamespace(
        x=torch.zeros((8, 128), dtype=torch.uint8),
        x_sf=torch.zeros((8, 16), dtype=torch.uint8),
        topk_idx=torch.zeros((8, 8), dtype=torch.int64),
        topk_weights=torch.zeros((8, 8), dtype=torch.float32),
    )
    monkeypatch.setattr(experts, "get_symm_buffer", lambda: fake_buf)
    monkeypatch.setattr(experts, "forward_prepared", lambda p, b: p)
    monkeypatch.setattr(experts, "use_trtllm", lambda n, sp: use_trtllm, raising=False)
    monkeypatch.setattr(
        experts, "prepare_decode_inputs", lambda *a: ("packed", "scales"), raising=False
    )
    monkeypatch.setattr(
        experts,
        "forward_trtllm",
        lambda q, b, ids: torch.zeros((ids.shape[0], 256)),
        raising=False,
    )

    def _fake_routing(
        *args: object,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        **kwargs: object,
    ) -> None:
        topk_ids.copy_(rank0_shard.to(topk_ids.dtype))
        topk_weights.fill_(0.125)

    monkeypatch.setattr(muse_model, "fused_muse_spark_routing", _fake_routing)
    monkeypatch.setattr(
        muse_model, "prepare_megamoe_nvfp4_with_norm", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        muse_model, "maybe_execute_in_parallel", lambda fn1, fn2, *a: (fn1(), fn2())
    )

    moe = object.__new__(muse_model.MuseSparkMoE)
    nn.Module.__init__(moe)
    moe.use_hybrid_moe = use_trtllm
    moe.experts = experts
    moe.shard_pooler = False
    moe.pooler = lambda x: (x, None)  # type: ignore[assignment]
    moe.router = lambda x: (torch.zeros((x.shape[0], 16)), None)  # type: ignore[assignment]
    moe.pre_expert_norm = MuseSparkRMSNorm(
        hidden_size=256, eps=1e-5, has_weight=True, zero_centered_gamma=True
    )
    moe.moe_router = MuseSparkRouter(
        top_k=8, num_experts=16, expert_bias=torch.zeros(16), route_scale=1.0
    )
    moe._router_events = (None, None)  # type: ignore[assignment]
    moe._router_aux_stream = None

    x = torch.zeros((shard_n, 256), dtype=torch.bfloat16)
    with override_forward_context(_forward_ctx(num_tokens)):
        moe._stage_megamoe_inputs(x, x, sp_active=sp_active)

    torch.testing.assert_close(capturer.device_buffer[:num_tokens, 1], full_planted)


def test_prepared_nvfp4_decode_captures_pre_routed_and_monolithic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MuseMoERunner.forward_prepared_nvfp4 never drops decode R3 rows."""
    capturer = _make_capturer(max_tokens=8, num_layers=4, top_k=8)
    layer_id = 3
    capturer.device_buffer[:, layer_id] = 99  # stale prefill sentinel

    planted_mono = torch.arange(16, dtype=torch.int16).view(2, 8) + 20
    experts = _FakePreparedExperts(supports_capture=True, planted=planted_mono)
    runner = _make_monolithic_moe_runner(layer_idx=layer_id, experts=experts)
    bind_routed_experts_capturer(runner, capturer)
    assert runner.routed_experts.routing_sink is not None

    monkeypatch.setattr(
        runner_mod.MuseMoERunner,
        "_prepared_nvfp4_experts",
        property(lambda self: self._prepared_experts_override),
    )
    monkeypatch.setattr(
        runner_mod.MuseMoERunner,
        "_fused_output_is_reduced",
        property(lambda self: True),
    )
    monkeypatch.setattr(runner, "_maybe_reduce_final_output", lambda out, *a: out)

    a1q = torch.zeros((2, 128), dtype=torch.uint8)
    a1q_scale = torch.zeros((2, 16), dtype=torch.uint8)

    # 1. Pre-routed tuple path (aux_stream_routing=True, default decode path).
    decode_ids = torch.arange(16, dtype=torch.int32).view(2, 8) + 5
    decode_w = torch.full((2, 8), 0.125, dtype=torch.float32)
    with override_forward_context(_forward_ctx(2)):
        runner.forward_prepared_nvfp4(a1q, a1q_scale, (decode_ids, decode_w))
    torch.testing.assert_close(capturer.device_buffer[:2, layer_id], decode_ids)

    # 2. Monolithic router_logits path (aux_stream_routing=False).
    logits = torch.zeros((2, 256), dtype=torch.float32)
    with override_forward_context(_forward_ctx(2)):
        runner.forward_prepared_nvfp4(a1q, a1q_scale, logits)
    assert len(experts.apply_replay_outs) == 1
    assert experts.apply_replay_outs[0] is not None
    assert experts.apply_replay_outs[0].shape == (2, 8)
    torch.testing.assert_close(
        capturer.device_buffer[:2, layer_id], planted_mono.to(torch.int32)
    )

    # 3. Fail-closed when monolithic kernel lacks replay capture support.
    bad_experts = _FakePreparedExperts(supports_capture=False)
    bad_runner = _make_monolithic_moe_runner(layer_idx=layer_id, experts=bad_experts)
    bad_runner.routed_experts.routing_sink = runner.routed_experts.routing_sink
    monkeypatch.setattr(bad_runner, "_maybe_reduce_final_output", lambda out, *a: out)
    with (
        override_forward_context(_forward_ctx(2)),
        pytest.raises(ValueError, match="Routed-experts capture is not supported"),
    ):
        bad_runner.forward_prepared_nvfp4(a1q, a1q_scale, logits)

    # 4. Default mode (routing_sink is None): passes routing_replay_out=None.
    runner.routed_experts.routing_sink = None
    with override_forward_context(_forward_ctx(2)):
        runner.forward_prepared_nvfp4(a1q, a1q_scale, logits)
    assert experts.apply_replay_outs[-1] is None


def test_specialized_decode_rejects_routed_experts_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """specialized_decode fails closed at config time when R3 is enabled."""
    monkeypatch.setattr(
        "vllm.platforms.current_platform.is_device_capability_family",
        lambda fam: fam == 100,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.muse_spark.nvidia.specialized_decode.runtime.decode",
        SimpleNamespace(provider_requirements=lambda cfg: None),
    )

    def _cfg(enable_r3: bool) -> VllmConfig:
        cfg = VllmConfig(
            parallel_config=ParallelConfig(
                tensor_parallel_size=4, enable_expert_parallel=True, nnodes=4
            ),
            cache_config=CacheConfig(cache_dtype="auto", block_size=16),
            compilation_config=CompilationConfig(
                mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL
            ),
            kernel_config=KernelConfig(moe_backend="auto"),
        )
        cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
        cfg.aux_output_config = AuxOutputConfig(enable_return_routed_experts=enable_r3)
        cfg.model_config = SimpleNamespace(  # type: ignore[assignment]
            hf_text_config=SimpleNamespace(**sd_runtime.MUSE_SPARK_CONFIG),
            dtype=torch.bfloat16,
            enable_sleep_mode=False,
            head_dtype=torch.bfloat16,
            use_fp64_gumbel=False,
        )
        cfg.speculative_config = SimpleNamespace(  # type: ignore[assignment]
            method="dspark",
            enable_adaptive_verification=False,
            num_speculative_tokens=7,
            draft_sample_method="probabilistic",
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    dspark_draft_topk=None,
                    sample_from_anchor=True,
                    draft_vocab_size=202048,
                    vocab_size=202048,
                )
            ),
        )
        return cfg

    assert sd_runtime.unsupported(_cfg(False)) is None
    assert (
        sd_runtime.unsupported(_cfg(True))
        == "routed-experts capture (--enable-return-routed-experts)"
    )
