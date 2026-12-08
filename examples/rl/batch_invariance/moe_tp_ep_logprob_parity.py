# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Trainer-side TP/EP-invariant logprob parity reference for Qwen3-MoE.

Runs a standalone TP=1 PyTorch trainer forward using the shared G=8 FP32 tree
reduction contract (dense row-parallel G=8 FP32 tree + two-level G=8 inner
I-tree and outer canonical ascending logical expert_id top-k MoE combine) and
compares every sampled token's float32 logprob bit-for-bit against multi-GPU
vLLM rollouts across `TP in {1, 2, 4}` and `EP in {off, on}` under
`VLLM_BATCH_INVARIANT=1` and `VLLM_TP_INVARIANT=1`.

Weights are streamed one transformer layer at a time onto the trainer device so
full `Qwen/Qwen3-30B-A3B` (~61 GiB BF16) scores on a single GPU in < 2 GiB VRAM.

Usage (multi-GPU, tiny Qwen3-MoE generated on the fly):
    VLLM_WORKER_MULTIPROC_METHOD=spawn \\
    python examples/rl/batch_invariance/moe_tp_ep_logprob_parity.py \\
        --check-bi-off

Usage (4x H100, real Qwen/Qwen3-30B-A3B):
    VLLM_WORKER_MULTIPROC_METHOD=spawn \\
    python examples/rl/batch_invariance/moe_tp_ep_logprob_parity.py \\
        --model Qwen/Qwen3-30B-A3B --gpu-memory-utilization 0.90 --check-bi-off

Usage (CPU smoke check, no GPU required):
    python examples/rl/batch_invariance/moe_tp_ep_logprob_parity.py --cpu-smoke
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vllm.model_executor.determinism.moe_tp_ep_invariant import (  # noqa: E402
    TP_INVARIANT_LEAVES,
    canonicalize_zero,
    finalize_tree_root,
    fixed_tree_all_reduce_fp32,
    tp_ep_invariant_moe_reference,
    tree_fold_fp32,
)
from vllm.transformers_utils.config import get_config  # noqa: E402

TINY_QWEN3_MOE_VOCAB_SIZE = 1024

_ROLLOUT_WORKER_SCRIPT = r"""
import contextlib
import json
import struct
import sys

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


def main() -> None:
    cfg = json.loads(sys.argv[1])
    attn_cfg = {"backend": cfg["backend"]}
    if cfg["fa_version"] is not None:
        attn_cfg["flash_attn_version"] = cfg["fa_version"]

    llm = LLM(
        model=cfg["model"],
        tensor_parallel_size=cfg["tp_size"],
        enable_expert_parallel=cfg["enable_ep"],
        dtype="bfloat16",
        max_model_len=cfg["max_model_len"],
        max_num_seqs=16,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_num_batched_tokens=max(cfg["max_model_len"], 2048),
        gpu_memory_utilization=cfg["gpu_memory_utilization"],
        skip_tokenizer_init=cfg["skip_tokenizer_init"],
        attention_config=attn_cfg,
    )
    try:
        sp = [
            SamplingParams(
                temperature=0.0,
                max_tokens=cfg["max_tokens"],
                ignore_eos=True,
                logprobs=0,
            )
            for _ in cfg["prompts"]
        ]
        outs = llm.generate(
            [TokensPrompt(prompt_token_ids=p) for p in cfg["prompts"]],
            sp,
            use_tqdm=False,
        )
        rows = []
        for out in outs:
            gen = out.outputs[0]
            assert gen.logprobs is not None
            toks = [int(t) for t in gen.token_ids]
            lps = [float(gen.logprobs[i][t].logprob) for i, t in enumerate(toks)]
            bits = [struct.unpack("<i", struct.pack("<f", v))[0] for v in lps]
            rows.append({"token_ids": toks, "logprob_bits": bits})
    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()

    with open(cfg["out_json"], "w") as f:
        json.dump(rows, f)


if __name__ == "__main__":
    main()
"""


def _is_nvidia_cuda_available() -> bool:
    return torch.cuda.is_available() and torch.version.cuda is not None


@contextlib.contextmanager
def _scoped_env(updates: dict[str, str]) -> Iterator[None]:
    """Temporarily set environment variables without shadowing `vllm.envs`."""
    saved = {k: os.environ.get(k) for k in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def save_tiny_qwen3_moe_parity_checkpoint(
    output_dir: Path,
    *,
    seed: int = 20261208,
    num_layers: int = 2,
    hidden_size: int = 512,
    num_attention_heads: int = 8,
    num_key_value_heads: int = 4,
    head_dim: int = 128,
    num_experts: int = 16,
    num_experts_per_tok: int = 4,
    moe_intermediate_size: int = 256,
    vocab_size: int = TINY_QWEN3_MOE_VOCAB_SIZE,
    sharded: bool = False,
) -> Path:
    """Write a deterministic BF16 `Qwen3MoeForCausalLM` checkpoint on disk.

    Default geometry matches `Qwen/Qwen3-30B-A3B`'s `head_dim=128` (keeping
    Hopper FA3 decode and packed trainer prefill on the same 128-key tile)
    while satisfying `o_proj K % 512 == 0` and `moe_intermediate_size % 256 == 0`
    for `TP in {1, 2, 4}`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "torch_dtype": "bfloat16",
        "hidden_size": hidden_size,
        "intermediate_size": hidden_size * 2,
        "moe_intermediate_size": moe_intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "num_experts": num_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "norm_topk_prob": True,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 1024,
        "vocab_size": vocab_size,
        "tie_word_embeddings": False,
    }
    (output_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _w(shape: tuple[int, ...], scale: float = 0.04) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(
            torch.bfloat16
        )

    q_dim = num_attention_heads * head_dim
    kv_dim = num_key_value_heads * head_dim
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _w((vocab_size, hidden_size), 0.1),
        "model.norm.weight": torch.ones((hidden_size,), dtype=torch.bfloat16),
        "lm_head.weight": _w((vocab_size, hidden_size), 0.08),
    }
    for layer in range(num_layers):
        p = f"model.layers.{layer}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(
            (hidden_size,), dtype=torch.bfloat16
        )
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(
            (hidden_size,), dtype=torch.bfloat16
        )
        tensors[f"{p}.self_attn.q_proj.weight"] = _w((q_dim, hidden_size))
        tensors[f"{p}.self_attn.k_proj.weight"] = _w((kv_dim, hidden_size))
        tensors[f"{p}.self_attn.v_proj.weight"] = _w((kv_dim, hidden_size))
        tensors[f"{p}.self_attn.o_proj.weight"] = _w((hidden_size, q_dim))
        tensors[f"{p}.self_attn.q_norm.weight"] = torch.ones(
            (head_dim,), dtype=torch.bfloat16
        )
        tensors[f"{p}.self_attn.k_norm.weight"] = torch.ones(
            (head_dim,), dtype=torch.bfloat16
        )
        tensors[f"{p}.mlp.gate.weight"] = _w((num_experts, hidden_size), 0.15)
        for e in range(num_experts):
            ep = f"{p}.mlp.experts.{e}"
            tensors[f"{ep}.gate_proj.weight"] = _w((moe_intermediate_size, hidden_size))
            tensors[f"{ep}.up_proj.weight"] = _w((moe_intermediate_size, hidden_size))
            tensors[f"{ep}.down_proj.weight"] = _w((hidden_size, moe_intermediate_size))

    if not sharded:
        save_file(tensors, str(output_dir / "model.safetensors"))
    else:
        keys = sorted(tensors)
        mid = len(keys) // 2
        shards = {
            "model-00001-of-00002.safetensors": keys[:mid],
            "model-00002-of-00002.safetensors": keys[mid:],
        }
        weight_map: dict[str, str] = {}
        for fname, shard_keys in shards.items():
            save_file({k: tensors[k] for k in shard_keys}, str(output_dir / fname))
            for k in shard_keys:
                weight_map[k] = fname
        (output_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2) + "\n"
        )
    return output_dir


def _resolve_model_dir(model: str | Path) -> Path:
    path = Path(model)
    if path.exists():
        return path
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            str(model),
            allow_patterns=["config.json", "*.safetensors", "*.safetensors.index.json"],
        )
    )


class SafetensorsStore:
    """Layer-streaming weight loader for single-file or sharded HF checkpoints."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.exists():
            index = json.loads(index_path.read_text())
            self._weight_map: dict[str, str] = dict(index["weight_map"])
        else:
            single = model_dir / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(
                    f"No model.safetensors or model.safetensors.index.json in "
                    f"{model_dir}"
                )
            with safe_open(single, framework="pt") as f:
                self._weight_map = {k: "model.safetensors" for k in list(f.keys())}

    def load_many(
        self, keys: Iterable[str], device: torch.device
    ) -> dict[str, torch.Tensor]:
        by_file: dict[str, list[str]] = {}
        for k in keys:
            by_file.setdefault(self._weight_map[k], []).append(k)
        out: dict[str, torch.Tensor] = {}
        for fname, fkeys in by_file.items():
            with safe_open(self.model_dir / fname, framework="pt") as f:
                for k in fkeys:
                    out[k] = f.get_tensor(k).to(device)
        return out

    def load_one(self, key: str, device: torch.device) -> torch.Tensor:
        return self.load_many((key,), device)[key]


def rms_norm_cpu_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    orig_dtype = x.dtype
    if residual is not None:
        new_residual = (x.float() + residual.float()).to(orig_dtype)
        norm_in = new_residual.float()
        inv_rms = torch.rsqrt(norm_in.pow(2).mean(dim=-1, keepdim=True) + eps)
        return ((norm_in * inv_rms).to(orig_dtype) * weight).to(
            orig_dtype
        ), new_residual
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return ((xf * inv_rms).to(orig_dtype) * weight).to(orig_dtype)


def apply_rope_neox_cpu(
    x: torch.Tensor, cos_sin_cache: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Match `RotaryEmbedding.forward_static` with `is_neox_style=True`."""
    cos, sin = cos_sin_cache.index_select(0, positions).chunk(2, dim=-1)
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)


def sdpa_causal_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lens: list[int],
    scale: float,
) -> torch.Tensor:
    """Packed causal attention reference in FP32."""
    rep = q.shape[1] // k.shape[1]
    outputs: list[torch.Tensor] = []
    offset = 0
    for seq_len in lens:
        qs = q[offset : offset + seq_len].float().transpose(0, 1)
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
        scores = scores.masked_fill((pos[:, None] < pos[None, :])[None], float("-inf"))
        out = torch.matmul(torch.softmax(scores, dim=-1), vs).transpose(0, 1)
        outputs.append(out.to(q.dtype))
        offset += seq_len
    return torch.cat(outputs, dim=0)


def row_parallel_g8_cpu_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    tp_size: int = 1,
    tp_group: Any = None,
    num_leaves: int = TP_INVARIANT_LEAVES,
) -> torch.Tensor:
    """Pure-PyTorch G=8 balanced FP32 tree matching dense row-parallel invariance."""
    local_leaves = num_leaves // tp_size
    if x.shape[-1] % local_leaves != 0:
        raise ValueError(
            f"local K={x.shape[-1]} must be divisible by local_leaves={local_leaves}"
        )
    leaf_k = x.shape[-1] // local_leaves
    partials = [
        torch.matmul(
            x[:, leaf * leaf_k : (leaf + 1) * leaf_k].float(),
            weight[:, leaf * leaf_k : (leaf + 1) * leaf_k].float().T,
        )
        for leaf in range(local_leaves)
    ]
    local_root = tree_fold_fp32(torch.stack(partials, dim=0), dim=0)
    if tp_group is not None and tp_size > 1:
        return fixed_tree_all_reduce_fp32(local_root, group=tp_group, out_dtype=x.dtype)
    return finalize_tree_root(local_root, x.dtype)


def _naive_bf16_moe_cpu(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Layout-dependent sequential BF16 MoE reference (negative control)."""
    num_tokens, hidden_size = x.shape
    out = torch.zeros((num_tokens, hidden_size), dtype=x.dtype, device=x.device)
    for slot in range(topk_ids.shape[1]):
        for tok in range(num_tokens):
            e = int(topk_ids[tok, slot].item())
            gate, up = F.linear(x[tok : tok + 1], w13[e]).chunk(2, dim=-1)
            act = (F.silu(gate.float()) * up.float()).to(x.dtype)
            down = F.linear(act, w2[e])
            out[tok] = (
                out[tok].float() + down[0].float() * topk_weights[tok, slot]
            ).to(x.dtype)
    return out


def get_rope_theta(cfg: Any) -> float:
    rope_params = getattr(cfg, "rope_parameters", None)
    if isinstance(rope_params, dict):
        rope_type = rope_params.get("rope_type", "default")
        if rope_type != "default":
            raise ValueError(
                "Trainer parity reference supports default RoPE only, "
                f"got {rope_type!r}"
            )
        partial = float(rope_params.get("partial_rotary_factor", 1.0))
        if partial != 1.0:
            raise ValueError(
                f"Trainer parity reference requires full RoPE, got "
                f"partial_rotary_factor={partial}"
            )
        if "rope_theta" in rope_params:
            return float(rope_params["rope_theta"])
    return float(getattr(cfg, "rope_theta", 10000.0))


@torch.inference_mode()
def trainer_logprobs_qwen3_moe(
    model: str | Path,
    prompts: list[list[int]],
    completions: list[list[int]],
    *,
    device: torch.device,
    attn_backend: str = "FLASH_ATTN",
    fa_version: int | None = None,
    use_tp_invariant_tree: bool = True,
) -> list[torch.Tensor]:
    """Score `completions` with one TP=1 packed PyTorch trainer forward.

    Streams one transformer layer at a time onto `device` so `Qwen3-30B-A3B`
    runs in < 2 GiB VRAM on a single GPU. On NVIDIA CUDA with
    `use_tp_invariant_tree=True`, calls the shared `G=8` contract
    (`tp_invariant.row_parallel_tp_invariant(..., 1)` +
    `moe_tp_ep_invariant.tp_ep_invariant_triton_moe(..., moe_tp_size=1)`) and
    vLLM's batch-invariant RMSNorm/RoPE/FlashAttention/logprob kernels so outputs
    are bit-identical to multi-GPU vLLM rollouts at `TP 1/2/4 x EP off/on`.
    """
    if not prompts or len(prompts) != len(completions):
        raise ValueError("prompts and completions must be non-empty and equal length")
    if any(len(p) == 0 for p in prompts) or any(len(c) == 0 for c in completions):
        raise ValueError("each prompt and completion must be non-empty")

    use_cuda = device.type == "cuda"
    if use_cuda:
        if not _is_nvidia_cuda_available():
            raise RuntimeError("CUDA trainer parity requires an NVIDIA CUDA device")
        if attn_backend != "FLASH_ATTN":
            raise ValueError(
                f"Unsupported CUDA attention backend {attn_backend!r}; "
                "use 'FLASH_ATTN' for bitwise parity"
            )

    model_dir = _resolve_model_dir(model)
    cfg = get_config(model_dir, trust_remote_code=False)
    if int(getattr(cfg, "shared_expert_intermediate_size", 0) or 0) > 0:
        raise ValueError("Trainer parity reference does not support shared experts")

    store = SafetensorsStore(model_dir)
    hidden_size = int(cfg.hidden_size)
    num_layers = int(cfg.num_hidden_layers)
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", None) or (hidden_size // num_heads))
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    num_experts = int(cfg.num_experts)
    top_k = int(cfg.num_experts_per_tok)
    norm_topk_prob = bool(getattr(cfg, "norm_topk_prob", True))
    rms_norm_eps = float(cfg.rms_norm_eps)
    decoder_sparse_step = int(getattr(cfg, "decoder_sparse_step", 1))
    mlp_only_layers = set(getattr(cfg, "mlp_only_layers", []) or [])
    qkv_bias = bool(getattr(cfg, "attention_bias", False))
    tie_word_embeddings = bool(getattr(cfg, "tie_word_embeddings", False))
    rope_theta = get_rope_theta(cfg)
    max_pos = int(getattr(cfg, "max_position_embeddings", 8192))
    attn_scale = head_dim**-0.5

    env_ctx: contextlib.AbstractContextManager[None] = (
        _scoped_env(
            {
                "VLLM_BATCH_INVARIANT": "1",
                "VLLM_TP_INVARIANT": "1" if use_tp_invariant_tree else "0",
            }
        )
        if use_cuda
        else contextlib.nullcontext()
    )

    with env_ctx:
        try:
            return _trainer_forward_impl(
                store=store,
                prompts=prompts,
                completions=completions,
                device=device,
                use_cuda=use_cuda,
                fa_version=fa_version,
                use_tp_invariant_tree=use_tp_invariant_tree,
                num_layers=num_layers,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                q_size=q_size,
                kv_size=kv_size,
                num_experts=num_experts,
                top_k=top_k,
                norm_topk_prob=norm_topk_prob,
                rms_norm_eps=rms_norm_eps,
                decoder_sparse_step=decoder_sparse_step,
                mlp_only_layers=mlp_only_layers,
                qkv_bias=qkv_bias,
                tie_word_embeddings=tie_word_embeddings,
                rope_theta=rope_theta,
                max_pos=max_pos,
                attn_scale=attn_scale,
            )
        finally:
            if use_cuda:
                torch.accelerator.empty_cache()


def _trainer_forward_impl(
    *,
    store: SafetensorsStore,
    prompts: list[list[int]],
    completions: list[list[int]],
    device: torch.device,
    use_cuda: bool,
    fa_version: int | None,
    use_tp_invariant_tree: bool,
    num_layers: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_size: int,
    kv_size: int,
    num_experts: int,
    top_k: int,
    norm_topk_prob: bool,
    rms_norm_eps: float,
    decoder_sparse_step: int,
    mlp_only_layers: set[int],
    qkv_bias: bool,
    tie_word_embeddings: bool,
    rope_theta: float,
    max_pos: int,
    attn_scale: float,
) -> list[torch.Tensor]:
    if use_cuda:
        from vllm.model_executor.determinism.batch_invariant import (
            init_batch_invariance,
            linear_batch_invariant,
            rms_norm_batch_invariant,
        )
        from vllm.model_executor.determinism.moe_tp_ep_invariant import (
            tp_ep_invariant_triton_moe,
        )
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            fused_topk,
        )
        from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
        from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        init_batch_invariance()
        resolved_fa_version = (
            fa_version
            if fa_version is not None
            else get_flash_attn_version(head_size=head_dim)
        )
        assert resolved_fa_version is not None

        if use_tp_invariant_tree:
            from vllm.model_executor.determinism.tp_invariant import (
                row_parallel_tp_invariant,
            )

            def row_linear_fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                return row_parallel_tp_invariant(x, w, 1)

        else:

            def row_linear_fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                return linear_batch_invariant(x, w)

        def col_linear_fn(
            x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None
        ) -> torch.Tensor:
            return linear_batch_invariant(x, w, bias)

        def rms_norm_fn(
            x: torch.Tensor,
            w: torch.Tensor,
            eps: float,
            residual: torch.Tensor | None = None,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            return rms_norm_batch_invariant(x, w, eps, residual=residual)

    else:

        def col_linear_fn(
            x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None
        ) -> torch.Tensor:
            out = torch.matmul(x.float(), w.float().T)
            if bias is not None:
                out = out + bias.float()
            return out.to(x.dtype)

        if use_tp_invariant_tree:

            def row_linear_fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                return row_parallel_g8_cpu_reference(x, w, tp_size=1)

        else:

            def row_linear_fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                return F.linear(x, w)

        def rms_norm_fn(
            x: torch.Tensor,
            w: torch.Tensor,
            eps: float,
            residual: torch.Tensor | None = None,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            return rms_norm_cpu_ref(x, w, eps, residual=residual)

    lens = [len(p) + len(c) for p, c in zip(prompts, completions, strict=True)]
    num_tokens = sum(lens)
    max_len = max(lens)
    flat_ids = torch.tensor(
        [tok for p, c in zip(prompts, completions, strict=True) for tok in p + c],
        dtype=torch.long,
        device=device,
    )
    positions = torch.cat(
        [torch.arange(n, dtype=torch.long, device=device) for n in lens]
    )
    cu_seqlens = torch.tensor([0, *lens], dtype=torch.int32, device=device).cumsum(
        0, dtype=torch.int32
    )

    # Match RotaryEmbeddingBase._compute_cos_sin_cache().to(bfloat16) on device.
    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    freqs = torch.einsum(
        "i,j -> ij", torch.arange(max_pos, dtype=torch.float32, device=device), inv_freq
    )
    cos_sin_cache = (
        torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(torch.bfloat16).contiguous()
    )

    embed_w = store.load_one("model.embed_tokens.weight", device)
    hidden_states = F.embedding(flat_ids, embed_w)
    if use_tp_invariant_tree:
        hidden_states = canonicalize_zero(hidden_states)
    if not tie_word_embeddings:
        del embed_w
    residual: torch.Tensor | None = None

    for i in range(num_layers):
        p = f"model.layers.{i}"
        is_moe_layer = (
            (i not in mlp_only_layers)
            and num_experts > 0
            and (i + 1) % decoder_sparse_step == 0
        )
        layer_keys = [
            f"{p}.input_layernorm.weight",
            f"{p}.post_attention_layernorm.weight",
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight",
            f"{p}.self_attn.o_proj.weight",
            f"{p}.self_attn.q_norm.weight",
            f"{p}.self_attn.k_norm.weight",
        ]
        if qkv_bias:
            layer_keys.extend(
                [
                    f"{p}.self_attn.q_proj.bias",
                    f"{p}.self_attn.k_proj.bias",
                    f"{p}.self_attn.v_proj.bias",
                ]
            )
        if is_moe_layer:
            layer_keys.append(f"{p}.mlp.gate.weight")
            for e in range(num_experts):
                ep = f"{p}.mlp.experts.{e}"
                layer_keys.extend(
                    [
                        f"{ep}.gate_proj.weight",
                        f"{ep}.up_proj.weight",
                        f"{ep}.down_proj.weight",
                    ]
                )
        else:
            layer_keys.extend(
                [
                    f"{p}.mlp.gate_proj.weight",
                    f"{p}.mlp.up_proj.weight",
                    f"{p}.mlp.down_proj.weight",
                ]
            )
        lw = store.load_many(layer_keys, device)

        if residual is None:
            residual = hidden_states
            normed = rms_norm_fn(
                hidden_states, lw[f"{p}.input_layernorm.weight"], rms_norm_eps
            )
            assert isinstance(normed, torch.Tensor)
            hidden_states = normed
        else:
            normed_pair = rms_norm_fn(
                hidden_states,
                lw[f"{p}.input_layernorm.weight"],
                rms_norm_eps,
                residual=residual,
            )
            assert isinstance(normed_pair, tuple)
            hidden_states, residual = normed_pair

        w_qkv = torch.cat(
            [
                lw.pop(f"{p}.self_attn.q_proj.weight"),
                lw.pop(f"{p}.self_attn.k_proj.weight"),
                lw.pop(f"{p}.self_attn.v_proj.weight"),
            ],
            dim=0,
        )
        b_qkv = (
            torch.cat(
                [
                    lw.pop(f"{p}.self_attn.q_proj.bias"),
                    lw.pop(f"{p}.self_attn.k_proj.bias"),
                    lw.pop(f"{p}.self_attn.v_proj.bias"),
                ],
                dim=0,
            )
            if qkv_bias
            else None
        )
        qkv = col_linear_fn(hidden_states, w_qkv, b_qkv)
        del w_qkv, b_qkv
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)

        q_normed = rms_norm_fn(
            q.view(num_tokens, num_heads, head_dim),
            lw.pop(f"{p}.self_attn.q_norm.weight"),
            rms_norm_eps,
        )
        k_normed = rms_norm_fn(
            k.view(num_tokens, num_kv_heads, head_dim),
            lw.pop(f"{p}.self_attn.k_norm.weight"),
            rms_norm_eps,
        )
        assert isinstance(q_normed, torch.Tensor) and isinstance(k_normed, torch.Tensor)
        q_2d = q_normed.reshape(num_tokens, q_size).contiguous()
        k_2d = k_normed.reshape(num_tokens, kv_size).contiguous()

        if use_cuda:
            torch.ops._C.rotary_embedding(
                positions, q_2d, k_2d, head_dim, cos_sin_cache, True
            )
            q_3d = q_2d.view(num_tokens, num_heads, head_dim)
            k_3d = k_2d.view(num_tokens, num_kv_heads, head_dim)
        else:
            q_3d = apply_rope_neox_cpu(
                q_2d.view(num_tokens, num_heads, head_dim), cos_sin_cache, positions
            )
            k_3d = apply_rope_neox_cpu(
                k_2d.view(num_tokens, num_kv_heads, head_dim), cos_sin_cache, positions
            )
        v_3d = v.reshape(num_tokens, num_kv_heads, head_dim).contiguous()

        if use_cuda:
            attn_out = flash_attn_varlen_func(
                q_3d,
                k_3d,
                v_3d,
                max_len,
                cu_seqlens,
                max_len,
                cu_seqlens_k=cu_seqlens,
                softmax_scale=attn_scale,
                causal=True,
                num_splits=1,
                fa_version=resolved_fa_version,
            )
        else:
            attn_out = sdpa_causal_ref(q_3d, k_3d, v_3d, lens, attn_scale)

        attn_branch = row_linear_fn(
            attn_out.reshape(num_tokens, q_size), lw.pop(f"{p}.self_attn.o_proj.weight")
        )
        post_pair = rms_norm_fn(
            attn_branch,
            lw.pop(f"{p}.post_attention_layernorm.weight"),
            rms_norm_eps,
            residual=residual,
        )
        assert isinstance(post_pair, tuple)
        ffn_in, residual = post_pair

        if is_moe_layer:
            router_logits = col_linear_fn(ffn_in, lw.pop(f"{p}.mlp.gate.weight"))
            w13 = torch.stack(
                [
                    torch.cat(
                        [
                            lw.pop(f"{p}.mlp.experts.{e}.gate_proj.weight"),
                            lw.pop(f"{p}.mlp.experts.{e}.up_proj.weight"),
                        ],
                        dim=0,
                    )
                    for e in range(num_experts)
                ],
                dim=0,
            ).contiguous()
            w2 = torch.stack(
                [
                    lw.pop(f"{p}.mlp.experts.{e}.down_proj.weight")
                    for e in range(num_experts)
                ],
                dim=0,
            ).contiguous()

            if use_cuda:
                topk_weights, topk_ids, _ = fused_topk(
                    ffn_in,
                    router_logits,
                    top_k,
                    renormalize=norm_topk_prob,
                    indices_type=torch.int32,
                )
                if use_tp_invariant_tree:
                    hidden_states = tp_ep_invariant_triton_moe(
                        ffn_in,
                        w13,
                        w2,
                        topk_weights,
                        topk_ids,
                        topk_ids,
                        activation=MoEActivation.SILU,
                        activation_config=None,
                        global_num_experts=num_experts,
                        expert_map=None,
                        moe_tp_size=1,
                        tp_group=None,
                        ep_group=None,
                        post_expert_norm=None,
                    )
                else:
                    from vllm.model_executor.layers.fused_moe.fused_moe import (
                        fused_experts,
                    )

                    hidden_states = fused_experts(
                        ffn_in, w13, w2, topk_weights, topk_ids
                    )
            else:
                probs = torch.softmax(router_logits.float(), dim=-1)
                topk_weights, topk_ids_i64 = torch.topk(probs, top_k, dim=-1)
                if norm_topk_prob:
                    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
                topk_ids = topk_ids_i64.to(torch.int32)
                if use_tp_invariant_tree:
                    hidden_states = tp_ep_invariant_moe_reference(
                        ffn_in,
                        w13,
                        w2,
                        topk_weights,
                        topk_ids,
                        expert_map=None,
                        moe_tp_size=1,
                        tp_group=None,
                        ep_group=None,
                    )
                else:
                    hidden_states = _naive_bf16_moe_cpu(
                        ffn_in, w13, w2, topk_weights, topk_ids
                    )
            del w13, w2
        else:
            w_gu = torch.cat(
                [
                    lw.pop(f"{p}.mlp.gate_proj.weight"),
                    lw.pop(f"{p}.mlp.up_proj.weight"),
                ],
                dim=0,
            )
            gate_up = col_linear_fn(ffn_in, w_gu)
            del w_gu
            if use_cuda:
                act = torch.empty(
                    (num_tokens, gate_up.shape[-1] // 2),
                    dtype=gate_up.dtype,
                    device=device,
                )
                torch.ops._C.silu_and_mul(act, gate_up)
            else:
                g, u = gate_up.chunk(2, dim=-1)
                act = (F.silu(g.float()) * u.float()).to(gate_up.dtype)
            hidden_states = row_linear_fn(act, lw.pop(f"{p}.mlp.down_proj.weight"))

        del lw

    assert residual is not None
    final_norm_w = store.load_one("model.norm.weight", device)
    final_pair = rms_norm_fn(
        hidden_states, final_norm_w, rms_norm_eps, residual=residual
    )
    assert isinstance(final_pair, tuple)
    final_hidden, _ = final_pair

    # Row r predicts token r + 1.
    starts = [0, *torch.tensor(lens).cumsum(0).tolist()[:-1]]
    rows = [
        r
        for s, pr, n in zip(starts, prompts, lens, strict=True)
        for r in range(s + len(pr) - 1, s + n - 1)
    ]
    row_idx = torch.tensor(rows, dtype=torch.long, device=device)
    lm_head_w = (
        embed_w if tie_word_embeddings else store.load_one("lm_head.weight", device)
    )
    logits = col_linear_fn(final_hidden[row_idx], lm_head_w)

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


def run_vllm_rollout_subprocess(
    model: str | Path,
    prompts: list[list[int]],
    *,
    tp_size: int,
    enable_ep: bool,
    batch_invariant: bool,
    tp_invariant: bool,
    backend: str = "FLASH_ATTN",
    fa_version: int | None = None,
    max_tokens: int = 16,
    max_model_len: int = 1024,
    gpu_memory_utilization: float = 0.5,
    skip_tokenizer_init: bool = True,
) -> list[tuple[list[int], torch.Tensor]]:
    """Run one multi-GPU vLLM rollout in a fresh spawned subprocess."""
    env = os.environ.copy()
    env["VLLM_BATCH_INVARIANT"] = "1" if batch_invariant else "0"
    env["VLLM_TP_INVARIANT"] = "1" if tp_invariant else "0"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    with tempfile.TemporaryDirectory() as tmp:
        worker_py = Path(tmp) / "rollout_worker.py"
        out_json = Path(tmp) / "rollout.json"
        worker_py.write_text(_ROLLOUT_WORKER_SCRIPT)
        payload = {
            "model": str(model),
            "tp_size": tp_size,
            "enable_ep": enable_ep,
            "backend": backend,
            "fa_version": fa_version,
            "prompts": prompts,
            "max_tokens": max_tokens,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "skip_tokenizer_init": skip_tokenizer_init,
            "out_json": str(out_json),
        }
        subprocess.run(
            [sys.executable, str(worker_py), json.dumps(payload)],
            env=env,
            check=True,
        )
        rows = json.loads(out_json.read_text())
    return [
        (
            list(r["token_ids"]),
            torch.tensor(r["logprob_bits"], dtype=torch.int32).view(torch.float32),
        )
        for r in rows
    ]


def format_parity_report(
    tag: str,
    sampler: list[tuple[list[int], torch.Tensor]],
    trainer: list[torch.Tensor],
) -> tuple[bool, str, dict[str, Any]]:
    """Compare float32 logprob bits between vLLM rollout and TP=1 trainer."""
    total = 0
    differ_count = 0
    max_delta = 0.0
    first_detail: str | None = None
    for i, ((toks, lp_s), lp_t) in enumerate(zip(sampler, trainer, strict=True)):
        total += len(toks)
        diff = (lp_s.view(torch.int32) != lp_t.view(torch.int32)).nonzero().flatten()
        if diff.numel():
            differ_count += int(diff.numel())
            d = (lp_s - lp_t).abs().max().item()
            max_delta = max(max_delta, d)
            if first_detail is None:
                j = int(diff[0].item())
                s_hex = struct.pack("<f", lp_s[j].item()).hex()
                t_hex = struct.pack("<f", lp_t[j].item()).hex()
                first_detail = (
                    f"prompt={i} step={j} tok={toks[j]} "
                    f"vllm={lp_s[j].item():.8f}(0x{s_hex}) "
                    f"trainer={lp_t[j].item():.8f}(0x{t_hex})"
                )
    ok = differ_count == 0
    line = (
        f"[moe-trainer-parity] {tag} result={'equal' if ok else 'differs'} "
        f"matched={total - differ_count}/{total} "
        f"max_abs_dlogprob={max_delta:.3e}"
        + (f" first=({first_detail})" if first_detail else "")
    )
    record = {
        "tag": tag,
        "bitwise_equal": ok,
        "matched": total - differ_count,
        "total": total,
        "max_abs_dlogprob": max_delta,
        "first_diff": first_detail,
    }
    return ok, line, record


def _parse_layouts(spec: str | None) -> list[tuple[int, bool]]:
    if spec is None:
        n_gpus = torch.accelerator.device_count()
        layouts: list[tuple[int, bool]] = [(1, False)]
        if n_gpus >= 2:
            layouts.extend([(2, False), (2, True)])
        if n_gpus >= 4:
            layouts.extend([(4, False), (4, True)])
        return layouts
    out: list[tuple[int, bool]] = []
    for item in spec.split(","):
        tp_s, ep_s = item.strip().split(":")
        out.append((int(tp_s), bool(int(ep_s))))
    return out


def run_cpu_smoke() -> int:
    """Fast CPU self-check of the trainer-side TP/EP-invariant reference."""
    rng = random.Random(20261208)
    prompts = [
        [rng.randint(8, 200) for _ in range(12)],
        [rng.randint(8, 200) for _ in range(16)],
    ]
    completions = [
        [rng.randint(8, 200) for _ in range(6)],
        [rng.randint(8, 200) for _ in range(6)],
    ]
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = save_tiny_qwen3_moe_parity_checkpoint(
            Path(tmp) / "tiny_qwen3_moe",
            num_layers=2,
            hidden_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=128,
            vocab_size=256,
            sharded=True,
        )
        batched = trainer_logprobs_qwen3_moe(
            model_dir,
            prompts,
            completions,
            device=torch.device("cpu"),
            use_tp_invariant_tree=True,
        )
        alone = [
            trainer_logprobs_qwen3_moe(
                model_dir,
                [p],
                [c],
                device=torch.device("cpu"),
                use_tp_invariant_tree=True,
            )[0]
            for p, c in zip(prompts, completions, strict=True)
        ]
        naive = trainer_logprobs_qwen3_moe(
            model_dir,
            prompts,
            completions,
            device=torch.device("cpu"),
            use_tp_invariant_tree=False,
        )
        any_naive_diff = False
        for i, (lp_b, lp_a, lp_n) in enumerate(zip(batched, alone, naive, strict=True)):
            assert lp_b.shape == (len(completions[i]),)
            assert all(math.isfinite(v) and v <= 0.0 for v in lp_b.tolist())
            max_ab = (lp_b - lp_a).abs().max().item()
            diff_n = int(
                (lp_b.view(torch.int32) != lp_n.view(torch.int32)).sum().item()
            )
            any_naive_diff = any_naive_diff or diff_n > 0
            print(
                f"[moe-trainer-cpu-smoke] prompt={i} len={len(prompts[i])} "
                f"finite=True max_abs_alone_vs_batched={max_ab:.3e} "
                f"naive_bf16_bit_diffs={diff_n}/{len(lp_b)}"
            )
        assert any_naive_diff, "Negative control unexpectedly matched G=8 FP32 tree"
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="HF model ID or local checkpoint dir (default: tiny Qwen3-MoE).",
    )
    parser.add_argument(
        "--layouts",
        type=str,
        default=None,
        help="Comma-separated tp:ep pairs (e.g. '1:0,2:0,2:1,4:0,4:1').",
    )
    parser.add_argument("--backend", choices=["FLASH_ATTN"], default="FLASH_ATTN")
    parser.add_argument("--fa-version", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument(
        "--check-bi-off",
        action="store_true",
        help="Also run BI=0, TP_INV=0 rollout at max TP as a negative control.",
    )
    parser.add_argument(
        "--cpu-smoke",
        action="store_true",
        help="Run a fast CPU self-check of the trainer reference forward only.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write structured JSON parity results.",
    )
    args = parser.parse_args()

    if args.cpu_smoke:
        return run_cpu_smoke()

    if not _is_nvidia_cuda_available():
        raise RuntimeError(
            "NVIDIA CUDA GPU required (or pass --cpu-smoke for CPU check)."
        )

    layouts = _parse_layouts(args.layouts)
    rng = random.Random(args.seed)
    prompts = [
        [1, 42, 17, 99, 256, 33, 88, 12],
        [1, 5, 19, 77, 128, 64, 3, 21],
        [rng.randint(16, TINY_QWEN3_MOE_VOCAB_SIZE - 32) for _ in range(32)],
    ]
    max_model_len = max(
        args.max_model_len, max(len(p) for p in prompts) + args.max_tokens
    )

    with contextlib.ExitStack() as stack:
        if args.model is None:
            tmp = stack.enter_context(tempfile.TemporaryDirectory())
            model_ref: str | Path = save_tiny_qwen3_moe_parity_checkpoint(
                Path(tmp) / "tiny_qwen3_moe_bf16"
            )
            skip_tok = True
            gpu_mem_util = (
                args.gpu_memory_utilization
                if args.gpu_memory_utilization is not None
                else 0.5
            )
        else:
            model_ref = args.model
            skip_tok = False
            gpu_mem_util = (
                args.gpu_memory_utilization
                if args.gpu_memory_utilization is not None
                else 0.90
            )

        # Run ALL rollout subprocesses (including BI-off negative control)
        # before initializing CUDA in this parent process so high-util runs
        # (e.g. 0.90 on 30B) never contend with parent CUDA memory.
        rollouts: dict[tuple[int, bool], list[tuple[list[int], torch.Tensor]]] = {}
        for tp_size, enable_ep in layouts:
            rollouts[(tp_size, enable_ep)] = run_vllm_rollout_subprocess(
                model_ref,
                prompts,
                tp_size=tp_size,
                enable_ep=enable_ep,
                batch_invariant=True,
                tp_invariant=True,
                backend=args.backend,
                fa_version=args.fa_version,
                max_tokens=args.max_tokens,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_mem_util,
                skip_tokenizer_init=skip_tok,
            )

        neg_rollout: list[tuple[list[int], torch.Tensor]] | None = None
        neg_tp = max(tp for tp, _ in layouts)
        if args.check_bi_off:
            neg_rollout = run_vllm_rollout_subprocess(
                model_ref,
                prompts,
                tp_size=neg_tp,
                enable_ep=False,
                batch_invariant=False,
                tp_invariant=False,
                backend=args.backend,
                fa_version=args.fa_version,
                max_tokens=args.max_tokens,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_mem_util,
                skip_tokenizer_init=skip_tok,
            )

        # Score the reference completions once with the TP=1 PyTorch trainer.
        ref_completions = [toks for toks, _ in rollouts[layouts[0]]]
        trainer_lps = trainer_logprobs_qwen3_moe(
            model_ref,
            prompts,
            ref_completions,
            device=torch.device("cuda:0"),
            attn_backend=args.backend,
            fa_version=args.fa_version,
            use_tp_invariant_tree=True,
        )

        all_ok = True
        records: list[dict[str, Any]] = []
        for tp_size, enable_ep in layouts:
            rollout = rollouts[(tp_size, enable_ep)]
            toks_match = [t for t, _ in rollout] == ref_completions
            ok, line, rec = format_parity_report(
                f"tp{tp_size}_ep{int(enable_ep)}_vs_trainer_tp1", rollout, trainer_lps
            )
            rec["tp_size"] = tp_size
            rec["enable_ep"] = enable_ep
            rec["tokens_match_ref"] = toks_match
            print(line + f" tokens_match_ref={toks_match}")
            records.append(rec)
            all_ok = all_ok and ok and toks_match

        neg_record: dict[str, Any] | None = None
        if neg_rollout is not None:
            neg_trainer = trainer_logprobs_qwen3_moe(
                model_ref,
                prompts,
                [toks for toks, _ in neg_rollout],
                device=torch.device("cuda:0"),
                attn_backend=args.backend,
                fa_version=args.fa_version,
                use_tp_invariant_tree=True,
            )
            neg_ok, neg_line, neg_record = format_parity_report(
                f"bi_off_tp{neg_tp}_negctl_vs_trainer_tp1", neg_rollout, neg_trainer
            )
            print(neg_line)
            if neg_ok:
                print(
                    "ERROR: BI-off negative control unexpectedly matched bitwise.",
                    file=sys.stderr,
                )
                all_ok = False

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(
                    {
                        "model": str(model_ref),
                        "backend": args.backend,
                        "all_bitwise_equal": all_ok,
                        "layouts": records,
                        "bi_off_negative_control": neg_record,
                    },
                    indent=2,
                )
                + "\n"
            )

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
