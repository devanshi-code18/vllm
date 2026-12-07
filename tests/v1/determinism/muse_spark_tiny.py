# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""On-the-fly tiny Muse Spark Open and DSpark HF-style checkpoint builder.

Real Muse Spark Open (`meta-models/Muse-Spark-Open-816B-A42B`: 62 layers,
816B total / 42B active parameters, ~1.64 TB BF16 / ~533 GB NVFP4) cannot fit
on a single GPU. This module constructs a deterministic 4-layer random-weight
`MuseSparkConfig` checkpoint (and matching 2-layer `MuseSparkDSparkConfig`
draft checkpoint) on local disk with zero network downloads.

Dimensions shrink only `num_hidden_layers` (62 -> 4), `moe_intermediate_size`
(4096 -> 256), `vocab_size` (202048 -> 8192), and `sliding_window` (2048 -> 256)
so every dimension-gated NVIDIA kernel remains active on a single GPU (~8.0 GB
BF16, ~6.4 GB NVFP4, ~0.9 GB DSpark):
- `hidden_size=8192`: FlashInfer/Triton dual-norm (`T=1024`), FlashInfer
  `gated_residual_rmsnorm`, SM100 Triton `_norm_residual_norm` (`T=256`), and
  Triton `fused_rmsnorm_fwd` (`T=128/2048`).
- `moe_hidden_size=4096`: `_can_fuse_megamoe_inputs`, `MusePostExpertFinalize`,
  and CuTeDSL `moe_finalize_with_rmsnorm`.
- `num_local_experts=256, num_experts_per_tok=8`: CUDA `ops.muse_spark_routing`
  and `TritonExperts` `naive_block_assignment` (`M <= 8`).
- `num_attention_heads=128, num_key_value_heads=16, head_dim=64`: FlashInfer
  `o_norm_sigmoid_gate` (`heads=128`), fused QK-norm+RoPE+KV insert, and Hopper
  FA3 `max_seqlen_q * 8 <= 64`.
- 4-layer 3:1 hybrid cycle (`[sliding_attention, full_attention,
  sliding_attention, sliding_attention]`, `layer_rope_theta=[500000, 0, ...]`),
  `num_shared_experts=0` (`MuseSparkTextConfig` rejects non-zero), FP32 gated
  residual stream, `post_expert_norm`, and `final_logit_softcapping=20.0`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from vllm.transformers_utils.configs.muse_spark import (
    MuseSparkAudioConfig,
    MuseSparkConfig,
    MuseSparkDSparkConfig,
    MuseSparkTextConfig,
    MuseSparkVisionConfig,
)

# ModelOpt NVFP4 quantization constants (E2M1 x E4M3 block-16).
# Midpoints between E2M1 magnitudes [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0].
_E2M1_MIDPOINTS = torch.tensor(
    [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32
)
_FP4_MAX = 6.0
_FP8_E4M3_MAX = 448.0
_FP4_SF_MAX = _FP4_MAX * _FP8_E4M3_MAX
_NVFP4_GROUP_SIZE = 16

# Default dimension-exact 4-layer Muse Spark geometry (~8.0 GB BF16, ~6.4 GB
# NVFP4; exercises 100% of Muse Spark's dimension-gated kernels on 1 GPU).
TINY_NUM_LAYERS = 4
TINY_HIDDEN_SIZE = 8192
TINY_MOE_HIDDEN_SIZE = 4096
TINY_MOE_INTERMEDIATE_SIZE = 256
TINY_NUM_ATTENTION_HEADS = 128
TINY_NUM_KEY_VALUE_HEADS = 16
TINY_HEAD_DIM = 64
TINY_NUM_LOCAL_EXPERTS = 256
TINY_NUM_EXPERTS_PER_TOK = 8
# Smaller than production (2048) so short CI prompts (>256 tokens) genuinely
# exercise sliding-window masking and SWA prefix-cache tail retention.
TINY_SLIDING_WINDOW = 256
TINY_VOCAB_SIZE = 8192
TINY_MAX_POSITION_EMBEDDINGS = 16384

# Production Muse Spark Open constants.
MUSE_ROPE_THETA = 500000.0
MUSE_OUTPUT_MULTIPLIER = 0.17677669529663687
MUSE_FINAL_LOGIT_SOFTCAPPING = 20.0
MUSE_QK_SCALE_FACTOR = 5.4730064863875
MUSE_RESIDUAL_GATE_TEMPERATURE = 0.3
MUSE_RMS_NORM_EPS = 1e-5
MUSE_POST_NORM_EPS = 1e-8

# Default paired 2-layer DSpark draft geometry (~0.9 GB BF16).
TINY_DSPARK_NUM_LAYERS = 2
TINY_DSPARK_FFN_MULTIPLIER = 0.25  # 8192 * 0.25 = 2048
TINY_DSPARK_MARKOV_RANK = 512
TINY_DSPARK_BLOCK_SIZE = 7


@dataclass(frozen=True)
class TinyMuseSparkSpec:
    """Geometry for a tiny Muse Spark checkpoint."""

    num_hidden_layers: int = TINY_NUM_LAYERS
    hidden_size: int = TINY_HIDDEN_SIZE
    moe_hidden_size: int = TINY_MOE_HIDDEN_SIZE
    moe_intermediate_size: int = TINY_MOE_INTERMEDIATE_SIZE
    num_attention_heads: int = TINY_NUM_ATTENTION_HEADS
    num_key_value_heads: int = TINY_NUM_KEY_VALUE_HEADS
    head_dim: int = TINY_HEAD_DIM
    num_local_experts: int = TINY_NUM_LOCAL_EXPERTS
    num_experts_per_tok: int = TINY_NUM_EXPERTS_PER_TOK
    sliding_window: int = TINY_SLIDING_WINDOW
    vocab_size: int = TINY_VOCAB_SIZE
    max_position_embeddings: int = TINY_MAX_POSITION_EMBEDDINGS

    @property
    def layer_types(self) -> list[str]:
        return [
            "full_attention" if i % 4 == 1 else "sliding_attention"
            for i in range(self.num_hidden_layers)
        ]

    @property
    def layer_rope_theta(self) -> list[float | int]:
        return [
            0 if i % 4 == 1 else MUSE_ROPE_THETA for i in range(self.num_hidden_layers)
        ]

    @property
    def nvfp4_layers(self) -> set[int]:
        """Middle layers quantized to NVFP4 (boundary layers stay BF16, matching
        the production 62-layer checkpoint's layers 0 and 61)."""
        if self.num_hidden_layers >= 3:
            return set(range(1, self.num_hidden_layers - 1))
        return set(range(self.num_hidden_layers))


def build_tiny_muse_spark_config(
    spec: TinyMuseSparkSpec | None = None,
) -> MuseSparkConfig:
    """Build a `MuseSparkConfig` reproducing Muse Spark Open's architecture."""
    s = spec or TinyMuseSparkSpec()
    text_config = MuseSparkTextConfig(
        model_type="muse_spark_text",
        attention_bias=False,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
        final_logit_softcapping=MUSE_FINAL_LOGIT_SOFTCAPPING,
        head_dim=s.head_dim,
        hidden_act="silu",
        hidden_size=s.hidden_size,
        intermediate_size=s.moe_intermediate_size * 4,
        max_position_embeddings=s.max_position_embeddings,
        moe_hidden_size=s.moe_hidden_size,
        moe_intermediate_size=s.moe_intermediate_size,
        num_attention_heads=s.num_attention_heads,
        num_experts_per_tok=s.num_experts_per_tok,
        num_hidden_layers=s.num_hidden_layers,
        num_key_value_heads=s.num_key_value_heads,
        num_local_experts=s.num_local_experts,
        num_shared_experts=0,
        output_multiplier=MUSE_OUTPUT_MULTIPLIER,
        post_norm_eps=MUSE_POST_NORM_EPS,
        qk_scale_factor=MUSE_QK_SCALE_FACTOR,
        residual_gate_temperature=MUSE_RESIDUAL_GATE_TEMPERATURE,
        rms_norm_eps=MUSE_RMS_NORM_EPS,
        rope_parameters={"rope_theta": MUSE_ROPE_THETA, "rope_type": "default"},
        routed_scaling_factor=1.0,
        sliding_window=s.sliding_window,
        tie_word_embeddings=False,
        vocab_size=s.vocab_size,
        layer_types=s.layer_types,
        layer_rope_theta=s.layer_rope_theta,
        mlp_layer_types=["sparse"] * s.num_hidden_layers,
    )
    vision_config = MuseSparkVisionConfig(
        model_type="muse_spark_vision",
        hidden_act="gelu",
        hidden_size=64,
        intermediate_size=128,
        layer_norm_eps=1e-5,
        layer_types=["full_attention"],
        max_position_embeddings=64,
        merge_size=2,
        num_attention_heads=2,
        num_hidden_layers=1,
        patch_size=14,
        patch_temporal=2,
        pos_emb_height=4,
        pos_emb_width=4,
        rope_parameters={"rope_theta": 10000, "rope_type": "axial"},
    )
    audio_config = MuseSparkAudioConfig(
        model_type="muse_spark_audio",
        conv_kernel_size=7,
        depths=[1],
        hidden_act="gelu",
        hidden_sizes=[64],
        mlp_ratio=4.0,
        num_hidden_layers=1,
        out_hidden_size=s.hidden_size,
        patch_sizes=[16],
        rms_norm_eps=1e-6,
    )
    return MuseSparkConfig(
        text_config=text_config,
        vision_config=vision_config,
        audio_config=audio_config,
        projector_hidden_size=64,
        out_hidden_size=256,
        projector_hidden_act="gelu",
        image_token_id=s.vocab_size - 5,
        audio_token_id=s.vocab_size - 4,
        video_token_id=s.vocab_size - 3,
    )


def build_tiny_dspark_config(
    target_spec: TinyMuseSparkSpec | None = None,
    *,
    num_hidden_layers: int = TINY_DSPARK_NUM_LAYERS,
    ffn_dim_multiplier: float = TINY_DSPARK_FFN_MULTIPLIER,
    markov_rank: int = TINY_DSPARK_MARKOV_RANK,
    block_size: int = TINY_DSPARK_BLOCK_SIZE,
) -> MuseSparkDSparkConfig:
    """Build a matching `MuseSparkDSparkConfig` for the tiny Muse Spark target."""
    s = target_spec or TinyMuseSparkSpec()
    if s.num_hidden_layers >= 4:
        target_layer_ids = [1, s.num_hidden_layers - 1]
    elif s.num_hidden_layers >= 2:
        target_layer_ids = [0, s.num_hidden_layers - 1]
    else:
        target_layer_ids = [0]
    mask_token_id = s.vocab_size - 2
    inter_mlp = int(ffn_dim_multiplier * s.hidden_size)
    return MuseSparkDSparkConfig(
        attention_bias=False,
        bos_token_id=0,
        eos_token_id=[1, 2],
        pad_token_id=mask_token_id,
        draft_position_mode="rope",
        ffn_dim_multiplier=ffn_dim_multiplier,
        head_dim=s.head_dim,
        hidden_act="silu",
        hidden_size=s.hidden_size,
        intermediate_size=inter_mlp,
        layer_types=["sliding_attention"] * num_hidden_layers,
        max_position_embeddings=s.max_position_embeddings,
        metap={
            "base_width": 256.0,
            "m_emb": 1.0,
            "metap_mode": "sp",
            "router_has_one_inf_dim": True,
            "use_metap": True,
            "use_metap_output_multiplier_without_metap": False,
        },
        non_linearity="swiglu",
        norm_affine=True,
        norm_zero_centered_gamma=True,
        num_attention_heads=s.num_attention_heads,
        num_hidden_layers=num_hidden_layers,
        num_key_value_heads=s.num_key_value_heads,
        output_norm_gain_center_type="zero",
        output_soft_cap_temp=MUSE_FINAL_LOGIT_SOFTCAPPING,
        post_norm_affine=False,
        post_norm_gain_center_type="one",
        residual_dtype="fp32",
        rms_norm_eps=MUSE_RMS_NORM_EPS,
        rms_post_norm_eps=MUSE_POST_NORM_EPS,
        rope_theta=MUSE_ROPE_THETA,
        rope_use_fp32_in_outer_product=True,
        sliding_window=s.sliding_window,
        tie_word_embeddings=False,
        use_attn_o_gate=True,
        use_attn_o_norm=True,
        use_ffn_learnable_scales=True,
        use_qk_norm=True,
        use_residual_gate=True,
        use_rope=True,
        use_sliding_window=True,
        use_sqrt_attn_scaling=False,
        vocab_size=s.vocab_size,
        moe={"is_enabled": False},
        global_attn_cfg=[s.sliding_window],
        every_n_layers_nope=None,
        num_target_layers=len(target_layer_ids),
        target_hidden_size=s.hidden_size,
        target_num_hidden_layers=s.num_hidden_layers,
        target_layer_ids=target_layer_ids,
        draft_vocab_size=s.vocab_size,
        mask_token_id=mask_token_id,
        markov_rank=markov_rank,
        markov_head_type="vanilla",
        enable_confidence_head=True,
        confidence_head_with_markov=True,
        sample_from_anchor=True,
        block_size=block_size,
        sliding_window_non_causal=False,
        full_attention_causal=False,
        use_aux_hidden_state=True,
        dflash_config={
            "causal": True,
            "mask_token_id": mask_token_id,
            "target_layer_ids": target_layer_ids,
            "use_aux_hidden_state": True,
        },
    )


def _quantize_matrix_nvfp4_cpu(
    weight: torch.Tensor, scale_2: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D `[M, K]` tensor to packed E2M1 (`uint8`) + linear E4M3
    block-16 scales on CPU (no CUDA needed)."""
    rows, cols = weight.shape
    assert cols % _NVFP4_GROUP_SIZE == 0
    w = weight.float().view(rows, cols // _NVFP4_GROUP_SIZE, _NVFP4_GROUP_SIZE)
    block_amax = w.abs().amax(dim=-1)
    bs_fp32 = (block_amax / (_FP4_MAX * scale_2)).clamp(max=_FP8_E4M3_MAX)
    bs_fp8 = bs_fp32.to(torch.float8_e4m3fn)
    denom = bs_fp8.float() * scale_2
    scaled = torch.where(denom[..., None] > 0, w / denom[..., None], 0.0)
    sign = (scaled < 0).to(torch.uint8)
    mag_code = torch.bucketize(scaled.abs().clamp(max=_FP4_MAX), _E2M1_MIDPOINTS).to(
        torch.uint8
    )
    # Canonicalize -0.0 to +0.0.
    nibble = torch.where(
        mag_code == 0, torch.zeros_like(mag_code), (sign << 3) | mag_code
    )
    nibble = nibble.view(rows, cols // 2, 2)
    packed = nibble[..., 0] | (nibble[..., 1] << 4)
    return packed.contiguous(), bs_fp8.contiguous()


def _quantize_experts_nvfp4_cpu(
    w13: torch.Tensor,
    w2: torch.Tensor,
    gen: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Quantize consolidated `[E, 2I, H]` and `[E, H, I]` BF16 experts to
    Muse Spark's ModelOpt NVFP4 checkpoint format with split w1/w3 scales."""
    num_experts, two_i, moe_h = w13.shape
    moe_i = two_i // 2

    w13_q = torch.empty((num_experts, two_i, moe_h // 2), dtype=torch.uint8)
    w13_sf = torch.empty(
        (num_experts, two_i, moe_h // _NVFP4_GROUP_SIZE), dtype=torch.float8_e4m3fn
    )
    w13_s2 = torch.empty((num_experts, 2), dtype=torch.float32)

    for e in range(num_experts):
        for col, sl in ((0, slice(0, moe_i)), (1, slice(moe_i, two_i))):
            rows = w13[e, sl]
            jitter = 1.0 + 0.3 * torch.rand((), generator=gen).item()
            s2 = max(rows.float().abs().max().item() / _FP4_SF_MAX * jitter, 1e-6)
            w13_s2[e, col] = s2
            q, sf = _quantize_matrix_nvfp4_cpu(rows, s2)
            w13_q[e, sl] = q
            w13_sf[e, sl] = sf

    w2_q = torch.empty((num_experts, moe_h, moe_i // 2), dtype=torch.uint8)
    w2_sf = torch.empty(
        (num_experts, moe_h, moe_i // _NVFP4_GROUP_SIZE), dtype=torch.float8_e4m3fn
    )
    w2_s2 = torch.empty((num_experts,), dtype=torch.float32)

    for e in range(num_experts):
        s2 = max(w2[e].float().abs().max().item() / _FP4_SF_MAX, 1e-6)
        w2_s2[e] = s2
        q, sf = _quantize_matrix_nvfp4_cpu(w2[e], s2)
        w2_q[e] = q
        w2_sf[e] = sf

    return {
        "gate_up_proj": w13_q,
        "gate_up_proj_weight_scale": w13_sf,
        "gate_up_proj_weight_scale_2": w13_s2,
        "gate_up_proj_input_scale": torch.rand(
            (num_experts, 2), generator=gen, dtype=torch.float32
        )
        + 0.5,
        "down_proj": w2_q,
        "down_proj_weight_scale": w2_sf,
        "down_proj_weight_scale_2": w2_s2,
        "down_proj_input_scale": torch.rand(
            (num_experts,), generator=gen, dtype=torch.float32
        )
        + 0.5,
    }


def _modelopt_nvfp4_quantization_config(spec: TinyMuseSparkSpec) -> dict[str, Any]:
    """ModelOpt NVFP4 `quantization_config` excluding dense/attention/boundary
    experts (matching production Muse Spark Open NVFP4)."""
    bf16_layers = sorted(set(range(spec.num_hidden_layers)) - spec.nvfp4_layers)
    exclude_modules = [
        "lm_head",
        "model.language_model.layers.*.self_attn.*",
        "model.layers.*.feed_forward.router",
        "model.layers.*.feed_forward.pooler",
        "model.layers.*.feed_forward.unpooler",
    ]
    for i in bf16_layers:
        exclude_modules.append(f"model.language_model.layers.{i}.mlp.experts")
    return {
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "group_size": _NVFP4_GROUP_SIZE,
        "kv_cache_quant_algo": None,
        "exclude_modules": exclude_modules,
    }


def _rand_bf16(
    shape: tuple[int, ...], scale: float, gen: torch.Generator
) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.bfloat16).normal_(0.0, scale, generator=gen)


def save_tiny_muse_spark_checkpoint(
    output_dir: str | Path,
    *,
    spec: TinyMuseSparkSpec | None = None,
    nvfp4: bool = False,
    seed: int = 20261207,
) -> Path:
    """Generate a deterministic local HF-style Muse Spark checkpoint directory.

    Writes `config.json` (built from `MuseSparkConfig`) and `model.safetensors`
    containing all language-model weights in HF naming convention (mapped by
    `OMNI_WEIGHTS_MAPPER`). Load with `language_model_only=True` and
    `skip_tokenizer_init=True`.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    s = spec or TinyMuseSparkSpec()
    cfg = build_tiny_muse_spark_config(s)
    cfg_dict = cfg.to_dict()
    cfg_dict["dtype"] = "bfloat16"
    if nvfp4:
        cfg_dict["quantization_config"] = _modelopt_nvfp4_quantization_config(s)
    (out / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n")

    gen = torch.Generator().manual_seed(seed)
    h = s.hidden_size
    q_dim = s.num_attention_heads * s.head_dim
    kv_dim = s.num_key_value_heads * s.head_dim
    moe_h = s.moe_hidden_size
    moe_i = s.moe_intermediate_size
    num_experts = s.num_local_experts
    nvfp4_layers = s.nvfp4_layers if nvfp4 else set()

    tensors: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": _rand_bf16(
            (s.vocab_size, h), 0.1, gen
        ),
        # Final norm uses residual_id=-1 -> gain_center=0.0, so center around 1.0.
        "model.language_model.norm.weight": torch.empty(
            (h,), dtype=torch.bfloat16
        ).normal_(1.0, 0.05, generator=gen),
        # Scale so pre-softcap logits span ~[-12, 12] after output_multiplier.
        "lm_head.weight": _rand_bf16((s.vocab_size, h), 20.0 * (h**-0.5), gen),
    }

    for i in range(s.num_hidden_layers):
        p = f"model.language_model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = _rand_bf16((h,), 0.05, gen)
        tensors[f"{p}.self_attn.q_proj.weight"] = _rand_bf16((q_dim, h), h**-0.5, gen)
        tensors[f"{p}.self_attn.k_proj.weight"] = _rand_bf16((kv_dim, h), h**-0.5, gen)
        tensors[f"{p}.self_attn.v_proj.weight"] = _rand_bf16((kv_dim, h), h**-0.5, gen)
        tensors[f"{p}.self_attn.gate_proj.weight"] = _rand_bf16(
            (q_dim, h), h**-0.5, gen
        )
        tensors[f"{p}.self_attn.o_proj.weight"] = _rand_bf16(
            (h, q_dim), q_dim**-0.5, gen
        )
        tensors[f"{p}.post_attention_residual_gate.gate"] = (
            torch.empty((h,), dtype=torch.float32).uniform_(-0.4, 0.4, generator=gen)
        ).to(torch.bfloat16)

        tensors[f"{p}.pre_feedforward_layernorm.weight"] = _rand_bf16((h,), 0.05, gen)
        # Router weight & bias live in fp32 (non-zero bias exercises biased
        # top-k selection vs unbiased weight normalization).
        tensors[f"{p}.mlp.gate.weight"] = torch.randn(
            (num_experts, h), generator=gen, dtype=torch.float32
        ) * (h**-0.5)
        tensors[f"{p}.mlp.gate.e_score_correction_bias"] = torch.empty(
            (num_experts,), dtype=torch.float32
        ).uniform_(-0.2, 0.2, generator=gen)

        tensors[f"{p}.mlp.pre_expert_proj.weight"] = _rand_bf16(
            (moe_h, h), h**-0.5, gen
        )
        tensors[f"{p}.mlp.pre_expert_norm.weight"] = _rand_bf16((moe_h,), 0.05, gen)

        w13 = _rand_bf16((num_experts, 2 * moe_i, moe_h), moe_h**-0.5, gen)
        w2 = _rand_bf16((num_experts, moe_h, moe_i), moe_i**-0.5, gen)
        if i in nvfp4_layers:
            for suffix, tensor in _quantize_experts_nvfp4_cpu(w13, w2, gen).items():
                tensors[f"{p}.mlp.experts.{suffix}"] = tensor
        else:
            tensors[f"{p}.mlp.experts.gate_up_proj"] = w13
            tensors[f"{p}.mlp.experts.down_proj"] = w2

        tensors[f"{p}.mlp.experts.post_expert_norm.weight"] = _rand_bf16(
            (moe_h,), 0.05, gen
        )
        tensors[f"{p}.mlp.post_expert_proj.weight"] = _rand_bf16(
            (h, moe_h), moe_h**-0.5, gen
        )
        tensors[f"{p}.post_feedforward_layernorm.weight"] = _rand_bf16((h,), 0.05, gen)
        tensors[f"{p}.post_feedforward_residual_gate.gate"] = (
            torch.empty((h,), dtype=torch.float32).uniform_(-0.4, 0.4, generator=gen)
        ).to(torch.bfloat16)

    save_file(tensors, str(out / "model.safetensors"))
    return out


def save_tiny_dspark_checkpoint(
    output_dir: str | Path,
    *,
    target_spec: TinyMuseSparkSpec | None = None,
    num_hidden_layers: int = TINY_DSPARK_NUM_LAYERS,
    ffn_dim_multiplier: float = TINY_DSPARK_FFN_MULTIPLIER,
    markov_rank: int = TINY_DSPARK_MARKOV_RANK,
    block_size: int = TINY_DSPARK_BLOCK_SIZE,
    seed: int = 20261208,
) -> Path:
    """Generate a deterministic local HF-style Muse Spark DSpark draft dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    s = target_spec or TinyMuseSparkSpec()
    cfg = build_tiny_dspark_config(
        s,
        num_hidden_layers=num_hidden_layers,
        ffn_dim_multiplier=ffn_dim_multiplier,
        markov_rank=markov_rank,
        block_size=block_size,
    )
    cfg_dict = cfg.to_dict()
    cfg_dict["dtype"] = "bfloat16"
    # MuseSparkDSparkConfig.__init__ consumes ffn_dim_multiplier without storing
    # it as an attribute, so persist it explicitly to preserve
    # intermediate_size_mlp on reload.
    cfg_dict["ffn_dim_multiplier"] = ffn_dim_multiplier
    (out / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n")

    gen = torch.Generator().manual_seed(seed)
    h = cfg.hidden_size
    inter = cfg.intermediate_size_mlp
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    fc_in = cfg.target_hidden_size * len(cfg.target_layer_ids)
    vocab = cfg.vocab_size
    r = cfg.markov_rank

    tensors: dict[str, torch.Tensor] = {
        "d2t": torch.zeros((vocab,), dtype=torch.long),
        "lm_head.weight": _rand_bf16((vocab, h), 20.0 * (h**-0.5), gen),
        "fc.weight": _rand_bf16((h, fc_in), fc_in**-0.5, gen),
        "hidden_norm.weight": _rand_bf16((h,), 0.05, gen),
        "norm.weight": _rand_bf16((h,), 0.05, gen),
        "markov_head.markov_w1.weight": _rand_bf16((vocab, r), r**-0.5, gen),
        "markov_head.markov_w2.weight": _rand_bf16((vocab, r), r**-0.5, gen),
        "confidence_head.proj.weight": (
            torch.randn((1, h + r), generator=gen, dtype=torch.float32)
            * ((h + r) ** -0.5)
        ),
        "confidence_head.proj.bias": torch.zeros((1,), dtype=torch.float32),
    }

    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}"
        tensors[f"{p}.self_attn.pre_qkv_proj_norm.weight"] = _rand_bf16((h,), 0.05, gen)
        tensors[f"{p}.self_attn.q_proj.weight"] = _rand_bf16((q_dim, h), h**-0.5, gen)
        tensors[f"{p}.self_attn.k_proj.weight"] = _rand_bf16((kv_dim, h), h**-0.5, gen)
        tensors[f"{p}.self_attn.v_proj.weight"] = _rand_bf16((kv_dim, h), h**-0.5, gen)
        tensors[f"{p}.self_attn.o_gate_proj.weight"] = _rand_bf16(
            (q_dim, h), h**-0.5, gen
        )
        tensors[f"{p}.self_attn.o_proj.weight"] = _rand_bf16(
            (h, q_dim), q_dim**-0.5, gen
        )
        tensors[f"{p}.add_attn.gate"] = (
            torch.empty((h,), dtype=torch.float32).uniform_(-0.4, 0.4, generator=gen)
        ).to(torch.bfloat16)
        tensors[f"{p}.pre_ffn_norm.weight"] = _rand_bf16((h,), 0.05, gen)
        tensors[f"{p}.feed_forward.gate_proj.weight"] = _rand_bf16(
            (inter, h), h**-0.5, gen
        )
        tensors[f"{p}.feed_forward.up_proj.weight"] = _rand_bf16(
            (inter, h), h**-0.5, gen
        )
        tensors[f"{p}.feed_forward.down_proj.weight"] = _rand_bf16(
            (h, inter), inter**-0.5, gen
        )
        tensors[f"{p}.post_ffn_norm.weight"] = _rand_bf16((h,), 0.05, gen)
        tensors[f"{p}.add_ffn.gate"] = (
            torch.empty((h,), dtype=torch.float32).uniform_(-0.4, 0.4, generator=gen)
        ).to(torch.bfloat16)

    save_file(tensors, str(out / "model.safetensors"))
    return out


def engine_bi_state(worker) -> dict[str, Any]:
    """Run inside the engine worker via `collective_rpc` to inspect BI mode,
    TF32 state, CUDA-graph mode, attention backends, layer SWA/RoPE geometry,
    MoE experts, and DSpark fused paths."""
    import vllm.envs as envs
    import vllm.model_executor.determinism.batch_invariant as bi_mod
    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

    vllm_config = worker.model_runner.vllm_config
    layers = get_layers_from_vllm_config(
        vllm_config,
        AttentionLayerBase,  # type: ignore[type-abstract]
    )
    target_attn_backends: set[str] = set()
    draft_attn_backends: set[str] = set()
    num_target_layers = vllm_config.model_config.get_total_num_hidden_layers()
    for name, layer in layers.items():
        backend_name = layer.get_attn_backend().get_name()
        fa_ver = getattr(layer.impl, "vllm_flash_attn_version", None)
        tag = f"{backend_name}-fa{fa_ver}" if fa_ver else backend_name
        is_draft = any(
            part.isdigit() and int(part) >= num_target_layers
            for part in name.split(".")
        )
        if is_draft:
            draft_attn_backends.add(tag)
        else:
            target_attn_backends.add(tag)

    model = worker.get_model()
    lm = model.get_language_model() if hasattr(model, "get_language_model") else model
    decoder_layers = lm.model.layers

    layer_sliding_windows: list[int | None] = []
    layer_use_rope: list[bool] = []
    moe_layers: list[dict[str, Any]] = []
    for layer in decoder_layers:
        attn = layer.self_attn
        sw = getattr(attn.attn.impl, "sliding_window", None)
        if isinstance(sw, tuple):
            # FlashAttention and TritonAttention store (sliding_window - 1, 0),
            # or (-1, -1) for full attention.
            sw = None if sw[0] is None or sw[0] < 0 else sw[0] + 1
        layer_sliding_windows.append(sw)
        layer_use_rope.append(bool(attn.use_rope))

        ff = layer.feed_forward
        if getattr(ff, "use_mega_moe", False):
            experts_cls = type(ff.experts)
            moe_layers.append(
                {
                    "quant_method": "MegaMoE",
                    "experts_cls": experts_cls.__name__,
                    "supports_bi": False,
                    "use_mega_moe": True,
                }
            )
        elif hasattr(ff, "experts") and hasattr(ff.experts, "routed_experts"):
            qm = ff.experts.routed_experts.quant_method
            mk = getattr(qm, "moe_kernel", None)
            experts_obj = getattr(mk, "fused_experts", None)
            experts_cls = type(experts_obj) if experts_obj is not None else None
            supports_bi_fn = (
                getattr(experts_cls, "_supports_batch_invariance", None)
                if experts_cls is not None
                else None
            )
            moe_layers.append(
                {
                    "quant_method": type(qm).__name__,
                    "experts_cls": experts_cls.__name__ if experts_cls else None,
                    "supports_bi": bool(supports_bi_fn()) if supports_bi_fn else False,
                    "use_mega_moe": False,
                }
            )

    speculator = getattr(worker.model_runner, "speculator", None)
    draft_model = getattr(speculator, "model", None) if speculator is not None else None
    draft_inner = (
        getattr(draft_model, "model", None) if draft_model is not None else None
    )
    cg_mode = getattr(vllm_config.compilation_config, "cudagraph_mode", None)
    return {
        "batch_invariant": bool(envs.VLLM_BATCH_INVARIANT),
        "bi_mode_active": bool(bi_mod._batch_invariant_MODE),
        "fp32_precision": getattr(torch.backends.cuda.matmul, "fp32_precision", None),
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudagraph_mode": str(cg_mode),
        "attn_backends": sorted(target_attn_backends),
        "draft_attn_backends": sorted(draft_attn_backends),
        "layer_sliding_windows": layer_sliding_windows,
        "layer_use_rope": layer_use_rope,
        "moe_layers": moe_layers,
        "dspark_active": speculator is not None,
        "adaptive_verification_active": (
            getattr(worker.model_runner, "adaptive_verification", None) is not None
        ),
        "dspark_fused_context_norms": (
            getattr(draft_inner, "_fused_context_norms", None) is not None
            if draft_inner is not None
            else False
        ),
        "dspark_fused_draft_norms": (
            getattr(draft_inner, "_fused_draft_norms", None) is not None
            if draft_inner is not None
            else False
        ),
    }


def assert_engine_bi_state(
    state: dict[str, Any],
    *,
    expect_bi: bool,
    backend: str | None,
    fa_version: int | None,
    precision: str,
    expect_dspark: bool = False,
    check_moe_bi: bool = True,
    expected_num_layers: int = TINY_NUM_LAYERS,
    expected_sliding_window: int = TINY_SLIDING_WINDOW,
) -> None:
    """Fail loudly (plain AssertionError, never masked by xfail) if the engine
    core did not activate the intended BI mode or attention/MoE backends."""
    from vllm.platforms import current_platform

    is_hopper = current_platform.is_cuda() and current_platform.is_device_capability(90)
    assert state["batch_invariant"] is expect_bi, (
        f"engine core batch_invariant={state['batch_invariant']}, expected {expect_bi}"
    )
    assert state["bi_mode_active"] is expect_bi, (
        f"engine core bi_mode_active={state['bi_mode_active']}, expected {expect_bi}"
    )
    if expect_bi:
        assert state["fp32_precision"] == "ieee", (
            f"engine core fp32_precision={state['fp32_precision']!r}, expected 'ieee'"
        )
        assert state["allow_tf32"] is False, (
            f"engine core allow_tf32={state['allow_tf32']}, expected False"
        )
        if backend is None:
            # On Hopper with default FA3, automatic selection puts
            # full-attention layers on FA3 (with batch_invariant_min_seqlen_q)
            # and SWA layers (plus all DSpark draft SWA layers) on TRITON_ATTN.
            # With explicit fa_version=2, all layers stay on FLASH_ATTN-fa2.
            if is_hopper and fa_version != 2:
                expected_attn = ["FLASH_ATTN-fa3", "TRITON_ATTN"]
                expected_draft_attn = ["TRITON_ATTN"]
            else:
                expected_attn = ["FLASH_ATTN-fa2"]
                expected_draft_attn = ["FLASH_ATTN-fa2"]
        elif backend == "FLASH_ATTN":
            ver = fa_version or (3 if is_hopper else 2)
            expected_attn = [f"FLASH_ATTN-fa{ver}"]
            expected_draft_attn = expected_attn
        else:
            expected_attn = [backend]
            expected_draft_attn = expected_attn
        assert state["attn_backends"] == expected_attn, (
            f"engine core attn_backends={state['attn_backends']}, "
            f"expected {expected_attn}"
        )
        if expect_dspark:
            assert state["dspark_active"] is True, "DSpark speculator not active"
            assert state["draft_attn_backends"] == expected_draft_attn, (
                f"draft attn_backends={state['draft_attn_backends']}, "
                f"expected {expected_draft_attn}"
            )
    else:
        assert state["attn_backends"], "no target attention layers found in engine"

    expected_sw = [
        None if i % 4 == 1 else expected_sliding_window
        for i in range(expected_num_layers)
    ]
    assert state["layer_sliding_windows"] == expected_sw, (
        f"layer_sliding_windows={state['layer_sliding_windows']}, "
        f"expected {expected_sw}"
    )
    expected_rope = [i % 4 != 1 for i in range(expected_num_layers)]
    assert state["layer_use_rope"] == expected_rope, (
        f"layer_use_rope={state['layer_use_rope']}, expected {expected_rope}"
    )
    assert len(state["moe_layers"]) == expected_num_layers, (
        f"expected {expected_num_layers} sparse MoE layers, got "
        f"{len(state['moe_layers'])}"
    )

    if precision == "fp8_per_channel":
        for idx, m in enumerate(state["moe_layers"]):
            assert m["quant_method"] == "MuseSparkFp8FusedMoE", (
                f"layer {idx}: expected MuseSparkFp8FusedMoE, got {m}"
            )
            assert m["experts_cls"] == "TritonExperts" and m["supports_bi"], (
                f"layer {idx}: online FP8 must run BI TritonExperts, got {m}"
            )
    elif precision == "bf16":
        for idx, m in enumerate(state["moe_layers"]):
            assert m["quant_method"] == "MuseSparkUnquantizedFusedMoE", (
                f"layer {idx}: expected MuseSparkUnquantizedFusedMoE, got {m}"
            )
            if expect_bi and check_moe_bi:
                assert m["experts_cls"] == "TritonExperts" and m["supports_bi"], (
                    f"layer {idx}: BF16 under BI must run BI TritonExperts, got {m}"
                )
    elif precision == "nvfp4" and expect_bi and check_moe_bi:
        for idx, m in enumerate(state["moe_layers"]):
            assert m["supports_bi"], (
                f"layer {idx}: NVFP4 under BI must run BI MoE experts, got {m}"
            )
