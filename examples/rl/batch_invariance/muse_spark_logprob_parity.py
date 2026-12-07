# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Trainer-side reference logprob parity check for tiny Muse Spark Open.

Runs a packed PyTorch forward of the tiny 4-layer Muse Spark model using vLLM's
batch-invariant kernels and compares every sampled token's float32 logprob
bit-for-bit against vLLM's rollout engine under `VLLM_BATCH_INVARIANT=1`.

Real Muse Spark Open (816B/42B MoE, ~1.64 TB BF16) cannot run on one GPU; this
script generates a deterministic local 4-layer `MuseSparkConfig` checkpoint on
the fly (or reads `--model-dir`) with zero network downloads.

Strict CUDA bitwise parity supports `--backend FLASH_ATTN` (matching vLLM's
`flash_attn_varlen_func` with `num_splits=1` and fused QK-norm/RoPE),
`--backend TRITON_ATTN` (matching paged `unified_attention` and CuTeDSL
`qk_norm`), and `--backend auto` (Hopper mixed FA3 full-NoPE + Triton SWA;
FA2 on Blackwell/Ampere).

Usage (1x GPU):
    VLLM_WORKER_MULTIPROC_METHOD=spawn \\
    python examples/rl/batch_invariance/muse_spark_logprob_parity.py \\
        --backend FLASH_ATTN --check-bi-off

Usage (CPU smoke check of the reference forward, no GPU needed):
    python examples/rl/batch_invariance/muse_spark_logprob_parity.py --cpu-smoke
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import math
import os
import random
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

# Allow running directly as a script from the vLLM repo root.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import vllm.envs as envs  # noqa: E402
from tests.v1.determinism.muse_spark_tiny import (  # noqa: E402
    TINY_VOCAB_SIZE,
    TinyMuseSparkSpec,
    save_tiny_muse_spark_checkpoint,
)
from vllm.transformers_utils.config import get_config  # noqa: E402


def _deinterleave_qk(weight: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Match `MuseSparkForCausalLM.load_weights`: HF stores Q/K as `[even | odd]`
    per head; restore interleaved pairs before projection."""
    shape = weight.shape
    return (
        weight.reshape(-1, 2, head_dim // 2, shape[1])
        .transpose(1, 2)
        .reshape(shape)
        .contiguous()
    )


def _norm_preserving_coeffs(
    gate: torch.Tensor, temperature: float, eps: float = 1e-3
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match `MuseSparkNormPreservingResidualConnection.materialize_coefficients`."""
    w = gate.float() / temperature
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=eps))
    return alpha.contiguous(), beta.contiguous()


def _rms_norm_ref(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    *,
    gain_center: float = 0.0,
    input_scale: bool = False,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Exact fp32 RMSNorm (matches `MuseSparkRMSNorm.forward_native` and
    `MuseSparkRMSNormWithInputScale.forward_native`)."""
    out_dtype = out_dtype or x.dtype
    xf = x.float()
    if weight is not None:
        wf = weight.float() + gain_center
        if input_scale:
            xf = xf * wf
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv_rms
    if weight is not None and not input_scale:
        y = y * wf
    return y.to(out_dtype)


def _apply_rope_non_neox_fp32(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Non-NeoX (interleaved pairs) RoPE in fp32, rounded once to input dtype."""
    orig_dtype = x.dtype
    xf = x.float().view(*x.shape[:-1], -1, 2)
    x0, x1 = xf[..., 0], xf[..., 1]
    c = cos.unsqueeze(1)  # [T, 1, hd/2]
    s = sin.unsqueeze(1)
    out0 = x0 * c - x1 * s
    out1 = x1 * c + x0 * s
    return torch.stack((out0, out1), dim=-1).reshape_as(x).to(orig_dtype)


def _sdpa_causal_swa_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lens: list[int],
    scale: float,
    sliding_window: int | None,
) -> torch.Tensor:
    """Packed causal (+ optional sliding-window) attention reference in fp32."""
    num_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    rep = num_heads // num_kv_heads
    outputs: list[torch.Tensor] = []
    offset = 0
    for seq_len in lens:
        qs = q[offset : offset + seq_len].float().transpose(0, 1)  # [H, L, D]
        ks = (
            k[offset : offset + seq_len]
            .float()
            .repeat_interleave(rep, dim=1)
            .transpose(0, 1)
        )
        vs = (
            v[offset : offset + seq_len]
            .float()
            .repeat_interleave(rep, dim=1)
            .transpose(0, 1)
        )
        scores = torch.matmul(qs, ks.transpose(-2, -1)) * scale
        pos = torch.arange(seq_len, device=q.device)
        diff = pos[:, None] - pos[None, :]
        mask = diff < 0
        if sliding_window is not None:
            mask = mask | (diff >= sliding_window)
        scores = scores.masked_fill(mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, vs).transpose(0, 1).to(q.dtype)  # [L, H, D]
        outputs.append(out)
        offset += seq_len
    return torch.cat(outputs, dim=0)


def _load_hf_weights(model_dir: Path, device: torch.device) -> dict[str, torch.Tensor]:
    weights: dict[str, torch.Tensor] = {}
    with safe_open(model_dir / "model.safetensors", framework="pt") as f:
        for key in list(f.keys()):
            weights[key] = f.get_tensor(key).to(device)
    return weights


def _moe_forward_ref(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    post_norm_w: torch.Tensor,
    post_norm_eps: float,
    *,
    use_cuda_bi_kernels: bool,
) -> torch.Tensor:
    """Muse Spark MoE experts + per-expert `post_expert_norm` + weighted sum."""
    if use_cuda_bi_kernels:
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            invoke_fused_moe_triton_kernel,
            moe_align_block_size,
            try_get_optimal_moe_config,
        )
        from vllm.model_executor.layers.fused_moe.post_expert_norm import (
            fused_post_expert_finalize,
        )
        from vllm.models.muse_spark.nvidia.ops.cute_dsl.moe_finalize_rmsnorm import (
            moe_finalize_with_rmsnorm,
            supports_moe_finalize,
        )
        from vllm.platforms import current_platform
        from vllm.triton_utils import tl

        num_tokens, moe_h = x.shape
        num_experts, two_i, _ = w13.shape
        moe_i = two_i // 2
        top_k = topk_ids.shape[1]

        config = try_get_optimal_moe_config(
            w13.size(), w2.size(), top_k, None, num_tokens, block_shape=None
        )
        sorted_ids, expert_ids, num_post_padded = moe_align_block_size(
            topk_ids, config["BLOCK_SIZE_M"], num_experts
        )
        cache1 = torch.empty((num_tokens, top_k, two_i), dtype=x.dtype, device=x.device)
        invoke_fused_moe_triton_kernel(
            x,
            w13,
            cache1,
            None,
            None,
            None,
            sorted_ids,
            expert_ids,
            num_post_padded,
            False,
            top_k,
            config,
            compute_type=tl.bfloat16,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
        )
        act = torch.empty((num_tokens * top_k, moe_i), dtype=x.dtype, device=x.device)
        torch.ops._C.silu_and_mul(act, cache1.view(-1, two_i))

        cache2 = torch.empty((num_tokens, top_k, moe_h), dtype=x.dtype, device=x.device)
        invoke_fused_moe_triton_kernel(
            act,
            w2,
            cache2,
            None,
            None,
            None,
            sorted_ids,
            expert_ids,
            num_post_padded,
            False,
            1,
            config,
            compute_type=tl.bfloat16,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
        )
        out = torch.empty((num_tokens, moe_h), dtype=x.dtype, device=x.device)
        permuted_idx = torch.arange(
            num_tokens * top_k, device=x.device, dtype=torch.int32
        ).view(num_tokens, top_k)
        rows_flat = cache2.view(num_tokens * top_k, moe_h)
        if (
            current_platform.is_device_capability_family(100)
            and topk_weights.is_contiguous()
            and post_norm_w.dtype == rows_flat.dtype
            and supports_moe_finalize(rows_flat.dtype, moe_h)
        ):
            moe_finalize_with_rmsnorm(
                rows_flat,
                topk_weights,
                permuted_idx,
                post_norm_w.contiguous(),
                out,
                topk=top_k,
                eps=post_norm_eps,
                gain_center=1.0,
                weight_before_norm=True,
            )
        else:
            fused_post_expert_finalize(
                rows_flat,
                post_norm_w,
                topk_weights,
                post_norm_eps,
                1.0,
                True,
                out,
                permuted_idx=permuted_idx,
            )
        return out

    # Pure-PyTorch CPU/reference fallback.
    num_tokens, moe_h = x.shape
    out_f32 = torch.zeros((num_tokens, moe_h), dtype=torch.float32, device=x.device)
    for e in range(w13.shape[0]):
        tok_idx, slot = (topk_ids == e).nonzero(as_tuple=True)
        if tok_idx.numel() == 0:
            continue
        gate_up = F.linear(x[tok_idx].float(), w13[e].float())
        gate, up = gate_up.chunk(2, dim=-1)
        act = (F.silu(gate) * up).to(x.dtype)
        gemm2 = F.linear(act.float(), w2[e].float()).to(x.dtype)
        normed = _rms_norm_ref(
            gemm2,
            post_norm_w,
            post_norm_eps,
            gain_center=1.0,
            input_scale=True,
            out_dtype=torch.float32,
        )
        out_f32.index_add_(0, tok_idx, normed * topk_weights[tok_idx, slot, None])
    return out_f32.to(x.dtype)


@torch.inference_mode()
def trainer_logprobs_muse_spark(
    model_dir: Path,
    prompts: list[list[int]],
    completions: list[list[int]],
    *,
    device: torch.device,
    attn_backend: str = "FLASH_ATTN",
    fa_version: int | None = None,
    dual_norm_backend: str = "auto",
) -> list[torch.Tensor]:
    """Score `completions` with one packed PyTorch forward of the tiny Muse
    Spark checkpoint using vLLM's batch-invariant kernels on CUDA (or exact
    PyTorch math on CPU)."""
    cfg = get_config(model_dir, trust_remote_code=False)
    tc = cfg.text_config
    weights = _load_hf_weights(model_dir, device)
    use_cuda = device.type == "cuda"

    if use_cuda:
        from vllm import _custom_ops as ops
        from vllm.model_executor.determinism.batch_invariant import (
            init_batch_invariance,
            linear_batch_invariant,
        )
        from vllm.models.muse_spark.common.ops.fused_rmsnorm import (
            fused_norm_residual_norm_fwd,
            fused_rmsnorm_fwd,
        )
        from vllm.models.muse_spark.common.ops.fused_routing import (
            fused_muse_spark_routing,
        )
        from vllm.models.muse_spark.nvidia.model import (
            _FLASHINFER_DUAL_NORM_MAX_TOKENS,
            gated_residual_next_rmsnorm,
            supports_gated_residual_next_rmsnorm,
        )
        from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

        os.environ["VLLM_BATCH_INVARIANT"] = "1"
        envs.VLLM_BATCH_INVARIANT = True
        init_batch_invariance()

        def linear_fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return linear_batch_invariant(x, w)

        def rms_norm_fn(
            x: torch.Tensor,
            w: torch.Tensor | None,
            eps: float,
            *,
            gain_center: float = 0.0,
            input_scale: bool = False,
            out_dtype: torch.dtype | None = None,
        ) -> torch.Tensor:
            return fused_rmsnorm_fwd(
                x,
                w,
                eps,
                gain_center=gain_center,
                input_scale=input_scale,
                use_kahan_summation=True,
                out_dtype=out_dtype,
            )

        def dual_norm_fn(
            branch: torch.Tensor,
            stream: torch.Tensor,
            post_w: torch.Tensor | None,
            pre_w: torch.Tensor,
            post_eps: float,
            pre_eps: float,
            alpha: torch.Tensor,
            beta: torch.Tensor,
            *,
            post_gain_center: float,
            pre_gain_center: float,
            post_input_scale: bool,
            out_dtype: torch.dtype,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if (
                dual_norm_backend == "auto"
                and gated_residual_next_rmsnorm is not None
                and (
                    envs.VLLM_BATCH_INVARIANT
                    or branch.shape[0] < _FLASHINFER_DUAL_NORM_MAX_TOKENS
                )
                and out_dtype == torch.bfloat16
            ):
                supports_params = inspect.signature(
                    supports_gated_residual_next_rmsnorm
                ).parameters
                kernel_params = inspect.signature(
                    gated_residual_next_rmsnorm
                ).parameters
                if post_w is None or "post_weight" in supports_params:
                    post_args = {"post_weight": post_w} if post_w is not None else {}
                    backend_args = (
                        {"backend": "cute"}
                        if envs.VLLM_BATCH_INVARIANT
                        and "backend" in supports_params
                        and "backend" in kernel_params
                        else {}
                    )
                    if supports_gated_residual_next_rmsnorm(
                        branch,
                        stream,
                        pre_w,
                        alpha,
                        beta,
                        **post_args,
                        **backend_args,
                    ):
                        new_stream, out = gated_residual_next_rmsnorm(
                            branch,
                            stream,
                            pre_w,
                            alpha,
                            beta,
                            post_eps=post_eps,
                            next_eps=pre_eps,
                            next_gain_center=pre_gain_center,
                            enable_pdl=True,
                            **post_args,
                            **backend_args,
                            **(
                                {"post_gain_center": post_gain_center}
                                if post_w is not None
                                else {}
                            ),
                        )
                        return out, new_stream
            return fused_norm_residual_norm_fwd(
                branch,
                stream,
                post_w,
                pre_w,
                post_eps,
                pre_eps,
                alpha=alpha,
                beta=beta,
                post_gain_center=post_gain_center,
                pre_gain_center=pre_gain_center,
                post_input_scale=post_input_scale,
                pre_input_scale=False,
                out_dtype=out_dtype,
            )

    else:

        def linear_fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return F.linear(x, w)

        rms_norm_fn = _rms_norm_ref

        def dual_norm_fn(
            branch: torch.Tensor,
            stream: torch.Tensor,
            post_w: torch.Tensor | None,
            pre_w: torch.Tensor,
            post_eps: float,
            pre_eps: float,
            alpha: torch.Tensor,
            beta: torch.Tensor,
            *,
            post_gain_center: float,
            pre_gain_center: float,
            post_input_scale: bool,
            out_dtype: torch.dtype,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            normed = _rms_norm_ref(
                branch,
                post_w,
                post_eps,
                gain_center=post_gain_center,
                input_scale=post_input_scale,
                out_dtype=torch.float32,
            )
            new_stream = (alpha * stream + beta * normed).to(torch.float32)
            out = _rms_norm_ref(
                new_stream,
                pre_w,
                pre_eps,
                gain_center=pre_gain_center,
                out_dtype=out_dtype,
            )
            return out, new_stream

    hd = tc.head_dim
    num_heads = tc.num_attention_heads
    num_kv_heads = tc.num_key_value_heads
    q_size = num_heads * hd
    kv_size = num_kv_heads * hd
    attn_scale = (hd**-0.5) * tc.qk_scale_factor

    lens = [len(p) + len(c) for p, c in zip(prompts, completions)]
    num_tokens = sum(lens)
    max_len = max(lens)
    flat_ids = torch.tensor(
        [tok for p, c in zip(prompts, completions) for tok in p + c],
        dtype=torch.long,
        device=device,
    )
    positions = torch.cat(
        [torch.arange(n, dtype=torch.long, device=device) for n in lens]
    )
    cu_seqlens = torch.tensor([0, *lens], dtype=torch.int32, device=device).cumsum(
        0, dtype=torch.int32
    )

    # Precompute FP32 RoPE tables keyed by theta (matches vLLM's shared get_rope).
    rope_tables: dict[float, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for theta in set(tc.layer_rope_theta):
        if theta and theta > 0:
            inv_freq = 1.0 / (
                float(theta)
                ** (torch.arange(0, hd, 2, dtype=torch.float32, device=device) / hd)
            )
            t = torch.arange(
                tc.max_position_embeddings, dtype=torch.float32, device=device
            )
            freqs = torch.einsum("i,j -> ij", t, inv_freq)
            cos, sin = freqs.cos(), freqs.sin()
            cos_sin_cache = torch.cat((cos, sin), dim=-1).contiguous()
            rope_tables[float(theta)] = (cos, sin, cos_sin_cache)

    # Token embedding + weightless tok_embeddings_norm -> FP32 residual stream.
    emb = F.embedding(flat_ids, weights["model.language_model.embed_tokens.weight"])
    stream = rms_norm_fn(emb, None, tc.rms_norm_eps, out_dtype=torch.float32)
    deferred: dict[str, Any] | None = None

    for i in range(tc.num_hidden_layers):
        p = f"model.language_model.layers.{i}"
        pre_qkv_w = weights[f"{p}.input_layernorm.weight"]
        if deferred is None:
            attn_in = rms_norm_fn(
                stream,
                pre_qkv_w,
                tc.rms_norm_eps,
                gain_center=1.0,
                out_dtype=torch.bfloat16,
            )
        else:
            attn_in, stream = dual_norm_fn(
                deferred["branch"],
                stream,
                deferred["post_w"],
                pre_qkv_w,
                tc.post_norm_eps,
                tc.rms_norm_eps,
                deferred["alpha"],
                deferred["beta"],
                post_gain_center=1.0,
                pre_gain_center=1.0,
                post_input_scale=True,
                out_dtype=torch.bfloat16,
            )

        w_q = _deinterleave_qk(weights[f"{p}.self_attn.q_proj.weight"], hd)
        w_k = _deinterleave_qk(weights[f"{p}.self_attn.k_proj.weight"], hd)
        w_v = weights[f"{p}.self_attn.v_proj.weight"]
        w_og = weights[f"{p}.self_attn.gate_proj.weight"]
        w_qkv_og = torch.cat([w_q, w_k, w_v, w_og], dim=0)
        qkv_og = linear_fn(attn_in, w_qkv_og)
        theta = float(tc.layer_rope_theta[i])

        sw = tc.sliding_window if tc.layer_types[i] == "sliding_attention" else None
        is_hopper = False
        use_triton_attn = False
        if use_cuda:
            from vllm.platforms import current_platform

            is_hopper = current_platform.is_device_capability(90)
            use_triton_attn = attn_backend == "TRITON_ATTN" or (
                attn_backend == "auto"
                and is_hopper
                and sw is not None
                and fa_version != 2
            )

        if use_cuda and not use_triton_attn:
            # Match `MuseSparkAttention._qk_norm_rope_kv_insert`: calling the
            # fused QK-norm + RoPE kernel without a KV cache skips the insert
            # while reproducing exact kernel rounding on FLASH_ATTN.
            cos_sin_cache = rope_tables[theta][2] if theta > 0 else None
            ops.fused_muse_spark_qknorm_rope_kv_insert(
                qkv_og,
                positions,
                num_heads,
                num_kv_heads,
                hd,
                tc.rms_norm_eps,
                cos_sin_cache=cos_sin_cache,
                rotary_dim=hd if theta > 0 else 0,
            )
            q, k, v, og = qkv_og.split([q_size, kv_size, kv_size, q_size], dim=-1)
            q = q.reshape(num_tokens, num_heads, hd)
            k = k.reshape(num_tokens, num_kv_heads, hd)
            v = v.reshape(num_tokens, num_kv_heads, hd)
            og = og.reshape(num_tokens, num_heads, hd)
        else:
            q, k, v, og = qkv_og.split([q_size, kv_size, kv_size, q_size], dim=-1)
            if use_cuda:
                from vllm.models.muse_spark.nvidia.ops.cute_dsl.qk_norm import (
                    qk_norm,
                    supports_qk_norm,
                )

                if supports_qk_norm(torch.bfloat16, hd):
                    q = qk_norm(q, hd, tc.rms_norm_eps).to(v.dtype)
                    k = qk_norm(k, hd, tc.rms_norm_eps).to(v.dtype)
                else:
                    q = (
                        rms_norm_fn(
                            q.reshape(-1, hd),
                            None,
                            tc.rms_norm_eps,
                            out_dtype=torch.float32,
                        )
                        .reshape(-1, q_size)
                        .to(v.dtype)
                    )
                    k = (
                        rms_norm_fn(
                            k.reshape(-1, hd),
                            None,
                            tc.rms_norm_eps,
                            out_dtype=torch.float32,
                        )
                        .reshape(-1, kv_size)
                        .to(v.dtype)
                    )
                if theta > 0:
                    _, _, cos_sin_cache = rope_tables[theta]
                    q_2d = q.contiguous()
                    k_2d = k.contiguous()
                    torch.ops._C.rotary_embedding(
                        positions, q_2d, k_2d, hd, cos_sin_cache, False
                    )
                    q = q_2d
                    k = k_2d
                q = q.reshape(num_tokens, num_heads, hd)
                k = k.reshape(num_tokens, num_kv_heads, hd)
                v = v.reshape(num_tokens, num_kv_heads, hd)
                og = og.reshape(num_tokens, num_heads, hd)
            else:
                q = _rms_norm_ref(
                    q.reshape(-1, hd), None, tc.rms_norm_eps, out_dtype=torch.bfloat16
                ).reshape(num_tokens, num_heads, hd)
                k = _rms_norm_ref(
                    k.reshape(-1, hd), None, tc.rms_norm_eps, out_dtype=torch.bfloat16
                ).reshape(num_tokens, num_kv_heads, hd)
                v = v.reshape(num_tokens, num_kv_heads, hd)
                og = og.reshape(num_tokens, num_heads, hd)
                if theta > 0:
                    cos, sin, _ = rope_tables[theta]
                    q = _apply_rope_non_neox_fp32(q, cos[positions], sin[positions])
                    k = _apply_rope_non_neox_fp32(k, cos[positions], sin[positions])

        if use_cuda:
            if use_triton_attn:
                from vllm.v1.attention.ops.triton_unified_attention import (
                    unified_attention,
                )

                block_size = 16
                blocks_per_seq = [(n + block_size - 1) // block_size for n in lens]
                total_blocks = sum(blocks_per_seq)
                max_blocks = max(blocks_per_seq)
                k_cache = torch.zeros(
                    (total_blocks, block_size, num_kv_heads, hd),
                    dtype=k.dtype,
                    device=device,
                )
                v_cache = torch.zeros_like(k_cache)
                block_table = torch.zeros(
                    (len(lens), max_blocks), dtype=torch.int32, device=device
                )
                blk_cursor = 0
                tok_cursor = 0
                for s_idx, (seq_len, n_blk) in enumerate(zip(lens, blocks_per_seq)):
                    k_cache[blk_cursor : blk_cursor + n_blk].view(-1, num_kv_heads, hd)[
                        :seq_len
                    ].copy_(k[tok_cursor : tok_cursor + seq_len])
                    v_cache[blk_cursor : blk_cursor + n_blk].view(-1, num_kv_heads, hd)[
                        :seq_len
                    ].copy_(v[tok_cursor : tok_cursor + seq_len])
                    block_table[s_idx, :n_blk] = torch.arange(
                        blk_cursor,
                        blk_cursor + n_blk,
                        dtype=torch.int32,
                        device=device,
                    )
                    blk_cursor += n_blk
                    tok_cursor += seq_len
                seqused_k = torch.tensor(lens, dtype=torch.int32, device=device)
                descale = torch.ones(
                    (len(lens), num_kv_heads), dtype=torch.float32, device=device
                )
                attn_out = torch.empty_like(q)
                unified_attention(
                    q=q,
                    k=k_cache,
                    v=v_cache,
                    out=attn_out,
                    cu_seqlens_q=cu_seqlens,
                    max_seqlen_q=max_len,
                    seqused_k=seqused_k,
                    max_seqlen_k=max_len,
                    softmax_scale=attn_scale,
                    causal=True,
                    window_size=(sw - 1, 0) if sw is not None else (-1, -1),
                    block_table=block_table,
                    softcap=0.0,
                    q_descale=None,
                    k_descale=descale,
                    v_descale=descale,
                    use_td=False,
                )
            else:
                from vllm.vllm_flash_attn import flash_attn_varlen_func

                ver = fa_version or (3 if is_hopper else 2)
                fa_max_q = max_len
                if envs.VLLM_BATCH_INVARIANT and ver == 3 and hd <= 64:
                    fa_max_q = max(
                        fa_max_q, max(2, 64 // (num_heads // num_kv_heads) + 1)
                    )
                attn_out = flash_attn_varlen_func(
                    q,
                    k,
                    v,
                    fa_max_q,
                    cu_seqlens,
                    max_len,
                    cu_seqlens_k=cu_seqlens,
                    softmax_scale=attn_scale,
                    causal=True,
                    window_size=(sw - 1, 0) if sw is not None else (-1, -1),
                    num_splits=1,
                    fa_version=ver,
                )
        else:
            attn_out = _sdpa_causal_swa_ref(q, k, v, lens, attn_scale, sw)

        # Per-head O-norm + sigmoid output gate (match MuseSparkAttention.forward).
        if use_cuda:
            from vllm.models.muse_spark.nvidia.model import (
                o_norm_sigmoid_gate,
                supports_o_norm_sigmoid_gate,
            )
            from vllm.third_party.flash_linear_attention.ops.fused_norm_gate import (
                rms_norm_gated,
            )

            attn_out = attn_out.reshape(-1, num_heads, hd)
            og_3d = og.reshape(-1, num_heads, hd)
            o_norm_backend_args = (
                {"backend": "cute"}
                if envs.VLLM_BATCH_INVARIANT
                and o_norm_sigmoid_gate is not None
                and "backend"
                in inspect.signature(supports_o_norm_sigmoid_gate).parameters
                and "backend" in inspect.signature(o_norm_sigmoid_gate).parameters
                else {}
            )
            if o_norm_sigmoid_gate is not None and supports_o_norm_sigmoid_gate(
                torch.bfloat16, hd, **o_norm_backend_args
            ):
                o_norm_sigmoid_gate(
                    attn_out,
                    og_3d,
                    tc.rms_norm_eps,
                    enable_pdl=True,
                    **o_norm_backend_args,
                )
            else:
                attn_out = rms_norm_gated(
                    attn_out, og_3d, None, None, "sigmoid", eps=tc.rms_norm_eps
                )
        else:
            attn_out = (
                _rms_norm_ref(
                    attn_out.reshape(-1, hd),
                    None,
                    tc.rms_norm_eps,
                    out_dtype=torch.float32,
                ).reshape(num_tokens, num_heads, hd)
                * torch.sigmoid(og.float())
            ).to(torch.bfloat16)
        attn_branch = linear_fn(
            attn_out.reshape(num_tokens, q_size),
            weights[f"{p}.self_attn.o_proj.weight"],
        )

        # Attention residual boundary: weightless post_attn_norm + gated add
        # + pre_ffn_norm.
        alpha_a, beta_a = _norm_preserving_coeffs(
            weights[f"{p}.post_attention_residual_gate.gate"],
            tc.residual_gate_temperature,
        )
        ffn_in, stream = dual_norm_fn(
            attn_branch,
            stream,
            None,
            weights[f"{p}.pre_feedforward_layernorm.weight"],
            tc.post_norm_eps,
            tc.rms_norm_eps,
            alpha_a,
            beta_a,
            post_gain_center=0.0,
            pre_gain_center=1.0,
            post_input_scale=False,
            out_dtype=torch.bfloat16,
        )

        # Router (fp32 weight with output_multiplier folded in, sigmoid + expert_bias).
        w_router = weights[f"{p}.mlp.gate.weight"].float() * tc.output_multiplier
        expert_bias = weights[f"{p}.mlp.gate.e_score_correction_bias"].float()
        router_logits = linear_fn(ffn_in.float(), w_router)
        if use_cuda:
            topk_weights, topk_ids = fused_muse_spark_routing(
                router_logits,
                expert_bias,
                tc.num_experts_per_tok,
                tc.routed_scaling_factor,
                router_output_multiplier=None,
                router_score_normalization="sigmoid",
                router_score_division_eps=1e-15,
            )
        else:
            scores = torch.sigmoid(router_logits)
            _, topk_ids = torch.topk(
                scores + expert_bias, tc.num_experts_per_tok, dim=-1
            )
            topk_weights = torch.gather(scores, dim=1, index=topk_ids)
            topk_weights = (
                topk_weights
                / (topk_weights.sum(dim=-1, keepdim=True) + 1e-15)
                * tc.routed_scaling_factor
            ).to(torch.float32)
            topk_ids = topk_ids.to(torch.int32)

        # Pooler -> pre_expert_norm -> MoE (+ post_expert_norm) -> unpooler.
        pooled = linear_fn(ffn_in, weights[f"{p}.mlp.pre_expert_proj.weight"])
        pooled = rms_norm_fn(
            pooled,
            weights[f"{p}.mlp.pre_expert_norm.weight"],
            tc.rms_norm_eps,
            gain_center=1.0,
            out_dtype=torch.bfloat16,
        )
        moe_out = _moe_forward_ref(
            pooled,
            weights[f"{p}.mlp.experts.gate_up_proj"],
            weights[f"{p}.mlp.experts.down_proj"],
            topk_weights,
            topk_ids,
            weights[f"{p}.mlp.experts.post_expert_norm.weight"],
            tc.post_norm_eps,
            use_cuda_bi_kernels=use_cuda,
        )
        ffn_branch = linear_fn(moe_out, weights[f"{p}.mlp.post_expert_proj.weight"])

        alpha_f, beta_f = _norm_preserving_coeffs(
            weights[f"{p}.post_feedforward_residual_gate.gate"],
            tc.residual_gate_temperature,
        )
        deferred = {
            "branch": ffn_branch,
            "post_w": weights[f"{p}.post_feedforward_layernorm.weight"],
            "alpha": alpha_f,
            "beta": beta_f,
        }

    # Final boundary: post_ffn_norm + gated add + model.norm (residual_id=-1
    # -> gain_center=0.0).
    assert deferred is not None
    final_hidden, _ = dual_norm_fn(
        deferred["branch"],
        stream,
        deferred["post_w"],
        weights["model.language_model.norm.weight"],
        tc.post_norm_eps,
        tc.rms_norm_eps,
        deferred["alpha"],
        deferred["beta"],
        post_gain_center=1.0,
        pre_gain_center=0.0,
        post_input_scale=True,
        out_dtype=torch.bfloat16,
    )

    # Row r predicts token r + 1.
    starts = [0, *torch.tensor(lens).cumsum(0).tolist()[:-1]]
    rows = [
        r
        for s, pr, n in zip(starts, prompts, lens)
        for r in range(s + len(pr) - 1, s + n - 1)
    ]
    row_idx = torch.tensor(rows, dtype=torch.long, device=device)
    logits = linear_fn(final_hidden[row_idx], weights["lm_head.weight"])
    if use_cuda:
        logits = ops.muse_spark_mul_tanh_soft_cap(
            logits.float(), tc.output_multiplier, tc.final_logit_softcapping
        )
    else:
        logits = tc.final_logit_softcapping * torch.tanh(
            logits.float() * tc.output_multiplier / tc.final_logit_softcapping
        )

    sampled = torch.tensor(
        [tok for comp in completions for tok in comp], dtype=torch.long, device=device
    )
    if use_cuda:
        logprobs = compute_token_logprobs(logits, sampled[:, None])[:, 0]
    else:
        logprobs = F.log_softmax(logits.float(), dim=-1).gather(1, sampled[:, None])[
            :, 0
        ]
    return list(logprobs.cpu().split([len(c) for c in completions]))


def _run_vllm_rollout(
    model_dir: Path,
    prompts: list[list[int]],
    *,
    backend: str,
    fa_version: int | None,
    max_tokens: int,
    batch_invariant: bool,
) -> list[tuple[list[int], torch.Tensor]]:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    os.environ["VLLM_BATCH_INVARIANT"] = "1" if batch_invariant else "0"
    envs.VLLM_BATCH_INVARIANT = batch_invariant
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    os.environ.pop("VLLM_ENABLE_V1_MULTIPROCESSING", None)

    attn_cfg: dict[str, Any] = {}
    if backend != "auto":
        attn_cfg["backend"] = backend
    if fa_version is not None:
        attn_cfg["flash_attn_version"] = fa_version

    llm = LLM(
        model=str(model_dir),
        dtype="bfloat16",
        language_model_only=True,
        skip_tokenizer_init=True,
        max_model_len=2048,
        max_num_seqs=16,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.45")),
        attention_config=attn_cfg,
    )
    try:
        from tests.v1.determinism.muse_spark_tiny import (
            assert_engine_bi_state,
            engine_bi_state,
        )

        state = llm.collective_rpc(engine_bi_state)[0]
        assert_engine_bi_state(
            state,
            expect_bi=batch_invariant,
            backend=None if backend == "auto" else backend,
            fa_version=fa_version,
            precision="bf16",
        )
        sp = [
            SamplingParams(
                temperature=0.0, max_tokens=max_tokens, ignore_eos=True, logprobs=0
            )
            for _ in prompts
        ]
        outs = llm.generate(
            [TokensPrompt(prompt_token_ids=p) for p in prompts], sp, use_tqdm=False
        )
        results: list[tuple[list[int], torch.Tensor]] = []
        for out in outs:
            gen = out.outputs[0]
            assert gen.logprobs is not None
            toks = [int(t) for t in gen.token_ids]
            lps = torch.tensor(
                [float(gen.logprobs[i][t].logprob) for i, t in enumerate(toks)],
                dtype=torch.float32,
            )
            results.append((toks, lps))
        return results
    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()


def _format_parity_report(
    tag: str,
    sampler: list[tuple[list[int], torch.Tensor]],
    trainer: list[torch.Tensor],
) -> tuple[bool, str]:
    total = 0
    differ_count = 0
    max_delta = 0.0
    first_detail = None
    for i, ((toks, lp_s), lp_t) in enumerate(zip(sampler, trainer)):
        total += len(toks)
        diff = (lp_s.view(torch.int32) != lp_t.view(torch.int32)).nonzero().flatten()
        if diff.numel():
            differ_count += int(diff.numel())
            d = (lp_s - lp_t).abs().max().item()
            max_delta = max(max_delta, d)
            if first_detail is None:
                j = int(diff[0].item())
                s_hex = struct.pack("f", lp_s[j].item()).hex()
                t_hex = struct.pack("f", lp_t[j].item()).hex()
                first_detail = (
                    f"prompt={i} step={j} tok={toks[j]} "
                    f"vllm={lp_s[j].item():.8f}(0x{s_hex}) "
                    f"trainer={lp_t[j].item():.8f}(0x{t_hex})"
                )
    ok = differ_count == 0
    line = (
        f"[muse-trainer-parity] {tag} result={'equal' if ok else 'differs'} "
        f"matched={total - differ_count}/{total} "
        f"max_abs_dlogprob={max_delta:.3e}"
        + (f" first=({first_detail})" if first_detail else "")
    )
    return ok, line


def _run_cpu_smoke() -> int:
    """Fast CPU self-check: verifies checkpoint generation, packed forward,
    finiteness, and batch invariance of the pure-PyTorch reference itself."""
    spec = TinyMuseSparkSpec(
        num_hidden_layers=4,
        hidden_size=256,
        moe_hidden_size=128,
        moe_intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_local_experts=8,
        num_experts_per_tok=2,
        sliding_window=32,
        vocab_size=256,
        max_position_embeddings=256,
    )
    rng = random.Random(12345)
    prompts = [
        [rng.randint(16, 200) for _ in range(20)],
        [rng.randint(16, 200) for _ in range(44)],  # > sliding_window=32
    ]
    completions = [
        [rng.randint(16, 200) for _ in range(6)],
        [rng.randint(16, 200) for _ in range(6)],
    ]
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = save_tiny_muse_spark_checkpoint(Path(tmp) / "tiny", spec=spec)
        batched = trainer_logprobs_muse_spark(
            model_dir, prompts, completions, device=torch.device("cpu")
        )
        alone = [
            trainer_logprobs_muse_spark(
                model_dir, [p], [c], device=torch.device("cpu")
            )[0]
            for p, c in zip(prompts, completions)
        ]
        for i, (lp_b, lp_a) in enumerate(zip(batched, alone)):
            assert lp_b.shape == (len(completions[i]),)
            assert all(math.isfinite(v) and v <= 0.0 for v in lp_b.tolist())
            max_d = (lp_b - lp_a).abs().max().item()
            print(
                f"[muse-trainer-cpu-smoke] prompt={i} len={len(prompts[i])} "
                f"finite=True max_abs_alone_vs_batched={max_d:.3e}"
            )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument(
        "--backend",
        choices=["auto", "FLASH_ATTN", "TRITON_ATTN"],
        default="FLASH_ATTN",
    )
    parser.add_argument("--fa-version", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument(
        "--dual-norm-backend",
        choices=["triton", "auto"],
        default="auto",
        help="Residual dual-norm kernel: 'auto' (FlashInfer CuTeDSL on SM100, "
        "Triton elsewhere; matches BI vLLM) or 'triton'.",
    )
    parser.add_argument(
        "--check-bi-off",
        action="store_true",
        help="Also run vLLM with VLLM_BATCH_INVARIANT=0 as a negative control.",
    )
    parser.add_argument(
        "--cpu-smoke",
        action="store_true",
        help="Run a fast CPU self-check of the trainer reference forward only.",
    )
    args = parser.parse_args()

    if args.cpu_smoke:
        return _run_cpu_smoke()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (or pass --cpu-smoke for CPU check).")

    fa_version = args.fa_version
    if (
        args.backend == "FLASH_ATTN"
        and fa_version is None
        and torch.cuda.get_device_capability()[0] == 9
    ):
        # On Hopper under BI, explicit FLASH_ATTN with FA3 is rejected for SWA
        # layers (#70717); default to FA2 so standalone CLI runs succeed.
        fa_version = 2

    rng = random.Random(args.seed)
    prompts = [
        [rng.randint(16, TINY_VOCAB_SIZE - 32) for _ in range(48)],
        [rng.randint(16, TINY_VOCAB_SIZE - 32) for _ in range(300)],
        [rng.randint(16, TINY_VOCAB_SIZE - 32) for _ in range(96)],
        [rng.randint(16, TINY_VOCAB_SIZE - 32) for _ in range(340)],
    ]

    with contextlib.ExitStack() as stack:
        if args.model_dir is None:
            tmp = stack.enter_context(tempfile.TemporaryDirectory())
            model_dir = save_tiny_muse_spark_checkpoint(Path(tmp) / "muse_tiny_bf16")
        else:
            model_dir = args.model_dir

        sampler_bi = _run_vllm_rollout(
            model_dir,
            prompts,
            backend=args.backend,
            fa_version=fa_version,
            max_tokens=args.max_tokens,
            batch_invariant=True,
        )
        trainer_bi = trainer_logprobs_muse_spark(
            model_dir,
            prompts,
            [toks for toks, _ in sampler_bi],
            device=torch.device("cuda"),
            attn_backend=args.backend,
            fa_version=fa_version,
            dual_norm_backend=args.dual_norm_backend,
        )
        ok_bi, line_bi = _format_parity_report(
            f"bi_on-{args.backend}", sampler_bi, trainer_bi
        )
        print(line_bi)

        if args.check_bi_off:
            sampler_off = _run_vllm_rollout(
                model_dir,
                prompts,
                backend=args.backend,
                fa_version=fa_version,
                max_tokens=args.max_tokens,
                batch_invariant=False,
            )
            trainer_off = trainer_logprobs_muse_spark(
                model_dir,
                prompts,
                [toks for toks, _ in sampler_off],
                device=torch.device("cuda"),
                attn_backend=args.backend,
                fa_version=fa_version,
                dual_norm_backend=args.dual_norm_backend,
            )
            ok_off, line_off = _format_parity_report(
                f"bi_off-{args.backend}", sampler_off, trainer_off
            )
            print(line_off)
            if ok_off:
                print(
                    "ERROR: BI-off control matched bitwise; check is not sensitive.",
                    file=sys.stderr,
                )
                return 2

    return 0 if ok_bi else 1


if __name__ == "__main__":
    raise SystemExit(main())
