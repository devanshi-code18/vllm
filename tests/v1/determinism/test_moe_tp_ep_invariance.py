# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU distributed kernel and engine tests for TP/EP-invariant MoE inference.

Covers:
1. GPU kernel-level distributed test (runs standalone without #71774): executes
   `tp_ep_invariant_triton_moe` across TP=1/2/4 and EP off/on on CUDA (both
   standard MoE and Muse Spark post-expert-norm MoE) and asserts 0-bit diff.
2. Full `LLM` engine-level test across TP=1/2/4 and EP off/on comparing token
   IDs and per-step float32 logprob bits bitwise (requires dense
   RowParallelLinear TP invariance from #71774 in addition to MoE PR2), plus a
   BI-off / TP-invariant-off negative control. Supports both an on-the-fly tiny
   BF16 Qwen3-MoE checkpoint (0 downloads) and `VLLM_TEST_MOE_MODEL` (e.g.
   `Qwen/Qwen3-30B-A3B`).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file

import vllm.envs as envs
from vllm.model_executor.determinism.moe_tp_ep_invariant import (
    tp_ep_invariant_triton_moe,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.models.muse_spark.common.layers import MuseSparkRMSNormWithInputScale

pytestmark = [pytest.mark.distributed]


def _has_cuda_gpus(n: int) -> bool:
    return (
        torch.version.cuda is not None
        and torch.cuda.is_available()
        and torch.accelerator.device_count() >= n
    )


def _dense_row_parallel_tp_invariant_available() -> bool:
    """Whether dense RowParallelLinear TP invariance (#71774) is present."""
    import inspect

    from vllm.model_executor.layers import linear

    return "VLLM_TP_INVARIANT" in inspect.getsource(linear.RowParallelLinear)


def _save_tiny_qwen3_moe_checkpoint(output_dir: Path, seed: int = 20261207) -> Path:
    """Generate a deterministic 2-layer BF16 Qwen3MoeForCausalLM checkpoint.

    All dimensions satisfy both #71774 (`hidden_size=512`, `o_proj K=512`) and
    MoE TP/EP invariance (`moe_intermediate_size=256`, `num_experts=16`,
    `num_experts_per_tok=4`, `num_attention_heads=8`, `num_key_value_heads=4`).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    hidden = 512
    moe_inter = 256
    num_layers = 2
    num_experts = 16
    top_k = 4
    num_heads = 8
    num_kv_heads = 4
    head_dim = 64
    vocab = 1024

    cfg = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "torch_dtype": "bfloat16",
        "hidden_size": hidden,
        "intermediate_size": 1024,
        "moe_intermediate_size": moe_inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "norm_topk_prob": True,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 2048,
        "vocab_size": vocab,
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    (output_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    gen = torch.Generator().manual_seed(seed)

    def _w(shape: tuple[int, ...], scale: float) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.bfloat16).normal_(
            0.0, scale, generator=gen
        )

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _w((vocab, hidden), 0.1),
        "model.norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "lm_head.weight": _w((vocab, hidden), hidden**-0.5),
    }
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    for layer_idx in range(num_layers):
        p = f"model.layers.{layer_idx}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(
            (hidden,), dtype=torch.bfloat16
        )
        tensors[f"{p}.self_attn.q_proj.weight"] = _w((q_dim, hidden), hidden**-0.5)
        tensors[f"{p}.self_attn.k_proj.weight"] = _w((kv_dim, hidden), hidden**-0.5)
        tensors[f"{p}.self_attn.v_proj.weight"] = _w((kv_dim, hidden), hidden**-0.5)
        tensors[f"{p}.self_attn.o_proj.weight"] = _w((hidden, q_dim), q_dim**-0.5)
        tensors[f"{p}.self_attn.q_norm.weight"] = torch.ones(
            (head_dim,), dtype=torch.bfloat16
        )
        tensors[f"{p}.self_attn.k_norm.weight"] = torch.ones(
            (head_dim,), dtype=torch.bfloat16
        )
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(
            (hidden,), dtype=torch.bfloat16
        )
        tensors[f"{p}.mlp.gate.weight"] = _w((num_experts, hidden), hidden**-0.5)
        for e in range(num_experts):
            ep = f"{p}.mlp.experts.{e}"
            tensors[f"{ep}.gate_proj.weight"] = _w((moe_inter, hidden), hidden**-0.5)
            tensors[f"{ep}.up_proj.weight"] = _w((moe_inter, hidden), hidden**-0.5)
            tensors[f"{ep}.down_proj.weight"] = _w((hidden, moe_inter), moe_inter**-0.5)
    save_file(tensors, str(output_dir / "model.safetensors"))
    return output_dir


def _gpu_moe_inputs(
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    MuseSparkRMSNormWithInputScale,
]:
    rng = torch.Generator().manual_seed(1207)
    num_tokens, hidden, inter, num_experts, top_k = 19, 512, 256, 16, 4
    x = torch.randn((num_tokens, hidden), generator=rng, dtype=torch.bfloat16)
    w13 = (
        torch.randn(
            (num_experts, 2 * inter, hidden), generator=rng, dtype=torch.bfloat16
        )
        * 0.1
    )
    w2 = (
        torch.randn((num_experts, hidden, inter), generator=rng, dtype=torch.bfloat16)
        * 0.1
    )
    logits = torch.randn((num_tokens, num_experts), generator=rng)
    vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(vals, dim=-1).to(torch.float32)
    post_norm = MuseSparkRMSNormWithInputScale(
        hidden_size=hidden,
        eps=1e-8,
        has_weight=True,
        is_post_norm=True,
        zero_centered_gamma=True,
        post_norm_gain_center_type="one",
    )
    assert post_norm.weight is not None
    post_norm.weight.data = (
        torch.randn((hidden,), generator=rng, dtype=torch.bfloat16) * 0.05
    )
    return (
        x.to(device),
        w13.to(device),
        w2.to(device),
        topk_weights.to(device),
        topk_ids.to(device=device, dtype=torch.int32),
        post_norm.to(device),
    )


def _gpu_moe_kernel_worker(
    rank: int,
    world_size: int,
    enable_ep: bool,
    with_post_norm: bool,
    use_tp_invariant: bool,
    rendezvous: str,
    out_prefix: str,
) -> None:
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ["VLLM_TP_INVARIANT"] = "1" if use_tp_invariant else "0"
    envs.VLLM_BATCH_INVARIANT = True
    envs.VLLM_TP_INVARIANT = use_tp_invariant
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(minutes=2),
    )
    try:
        x, w13, w2, topk_weights, topk_ids, post_norm = _gpu_moe_inputs(device)
        num_experts = w13.shape[0]
        inter = w13.shape[1] // 2
        if enable_ep and world_size > 1:
            moe_tp_size = 1
            per_rank = num_experts // world_size
            expert_map = torch.full(
                (num_experts,), -1, dtype=torch.int32, device=device
            )
            start = rank * per_rank
            expert_map[start : start + per_rank] = torch.arange(
                per_rank, dtype=torch.int32, device=device
            )
            w13_local = w13[start : start + per_rank].contiguous()
            w2_local = w2[start : start + per_rank].contiguous()
            tp_group = None
            ep_group = dist.group.WORLD
        else:
            moe_tp_size = world_size
            expert_map = None
            i_local = inter // world_size
            lo = rank * i_local
            hi = lo + i_local
            w13_local = torch.cat(
                [w13[:, lo:hi, :], w13[:, inter + lo : inter + hi, :]], dim=1
            ).contiguous()
            w2_local = w2[:, :, lo:hi].contiguous()
            tp_group = dist.group.WORLD if world_size > 1 else None
            ep_group = None

        if use_tp_invariant:
            out = tp_ep_invariant_triton_moe(
                x,
                w13_local,
                w2_local,
                topk_weights,
                topk_ids,
                topk_ids,
                activation=MoEActivation.SILU,
                activation_config=None,
                global_num_experts=num_experts,
                expert_map=expert_map,
                moe_tp_size=moe_tp_size,
                tp_group=tp_group,
                ep_group=ep_group,
                post_expert_norm=post_norm if with_post_norm else None,
            )
        else:
            from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

            out = fused_experts(
                x,
                w13_local,
                w2_local,
                topk_weights,
                topk_ids,
                global_num_experts=num_experts,
                expert_map=expert_map,
            )
            if world_size > 1:
                dist.all_reduce(out, op=dist.ReduceOp.SUM, group=dist.group.WORLD)
        torch.save(out.cpu(), f"{out_prefix}.r{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("with_post_norm", [False, True])
def test_gpu_triton_moe_tp_ep_invariance_kernel(
    with_post_norm: bool, tmp_path: Path
) -> None:
    """Triton MoE two-level tree gives 0-bit diff across CUDA TP1/2/4 x EP off/on."""
    if not _has_cuda_gpus(2):
        pytest.skip("requires at least 2 CUDA GPUs")
    max_tp = 4 if _has_cuda_gpus(4) else 2
    layouts = [(1, False), (2, False), (2, True)]
    if max_tp >= 4:
        layouts.extend([(4, False), (4, True)])

    outputs: dict[tuple[int, bool], list[torch.Tensor]] = {}
    for world_size, enable_ep in layouts:
        tag = f"pn{int(with_post_norm)}_tp{world_size}_ep{int(enable_ep)}"
        prefix = tmp_path / f"gpu_moe_{tag}"
        rendezvous = (tmp_path / f"rdzv_gpu_moe_{tag}").as_uri()
        mp.spawn(
            _gpu_moe_kernel_worker,
            args=(
                world_size,
                enable_ep,
                with_post_norm,
                True,
                rendezvous,
                str(prefix),
            ),
            nprocs=world_size,
            join=True,
        )
        outputs[(world_size, enable_ep)] = [
            torch.load(f"{prefix}.r{r}.pt", weights_only=True)
            for r in range(world_size)
        ]

    ref = outputs[(1, False)][0]
    for rank_outs in outputs.values():
        for out in rank_outs:
            torch.testing.assert_close(
                out.view(torch.int16), ref.view(torch.int16), rtol=0, atol=0
            )


def test_gpu_standard_fused_moe_negative_control_drifts_across_tp(
    tmp_path: Path,
) -> None:
    """Negative control: standard fused_experts TP=2 drifts vs TP=1 on CUDA."""
    if not _has_cuda_gpus(2):
        pytest.skip("requires at least 2 CUDA GPUs")
    outs: dict[int, torch.Tensor] = {}
    for world_size in (1, 2):
        prefix = tmp_path / f"gpu_neg_tp{world_size}"
        rendezvous = (tmp_path / f"rdzv_gpu_neg_tp{world_size}").as_uri()
        mp.spawn(
            _gpu_moe_kernel_worker,
            args=(world_size, False, False, False, rendezvous, str(prefix)),
            nprocs=world_size,
            join=True,
        )
        outs[world_size] = torch.load(f"{prefix}.r0.pt", weights_only=True)
    assert not torch.equal(outs[1].view(torch.int16), outs[2].view(torch.int16)), (
        "Negative control failed: standard fused_experts TP=1 and TP=2 matched bitwise"
    )


_ENGINE_SUBPROCESS_SCRIPT = r"""
import json, os, struct, sys
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

cfg = json.loads(sys.argv[1])
prompts = [TokensPrompt(prompt_token_ids=p) for p in cfg["prompts"]]
llm = LLM(
    model=cfg["model"],
    tensor_parallel_size=cfg["tp_size"],
    enable_expert_parallel=cfg["enable_ep"],
    dtype="bfloat16",
    max_model_len=256,
    max_num_seqs=8,
    gpu_memory_utilization=cfg["gpu_memory_utilization"],
    enforce_eager=False,
    skip_tokenizer_init=cfg["skip_tokenizer_init"],
)
try:
    params = SamplingParams(
        temperature=0.0,
        max_tokens=cfg["max_tokens"],
        logprobs=1,
        ignore_eos=True,
    )
    outputs = llm.generate(prompts, params)
    rows = []
    for req_out in outputs:
        comp = req_out.outputs[0]
        tok_ids = list(comp.token_ids)
        lp_bits = []
        for tid, lp_dict in zip(tok_ids, comp.logprobs, strict=True):
            lp_val = lp_dict[tid].logprob
            lp_bits.append(struct.unpack("<i", struct.pack("<f", float(lp_val)))[0])
        rows.append({"token_ids": tok_ids, "logprob_bits": lp_bits})
finally:
    del llm
with open(cfg["out_json"], "w") as f:
    json.dump(rows, f)
"""


def _run_engine_layout(
    *,
    model: str,
    tp_size: int,
    enable_ep: bool,
    bi: bool,
    tp_inv: bool,
    prompts: list[list[int]],
    max_tokens: int,
    skip_tokenizer_init: bool,
    gpu_memory_utilization: float,
    out_json: Path,
) -> list[dict[str, Any]]:
    env = os.environ.copy()
    env["VLLM_BATCH_INVARIANT"] = "1" if bi else "0"
    env["VLLM_TP_INVARIANT"] = "1" if tp_inv else "0"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    payload = {
        "model": model,
        "tp_size": tp_size,
        "enable_ep": enable_ep,
        "prompts": prompts,
        "max_tokens": max_tokens,
        "skip_tokenizer_init": skip_tokenizer_init,
        "gpu_memory_utilization": gpu_memory_utilization,
        "out_json": str(out_json),
    }
    subprocess.run(
        [sys.executable, "-c", _ENGINE_SUBPROCESS_SCRIPT, json.dumps(payload)],
        env=env,
        check=True,
    )
    return json.loads(out_json.read_text())


def test_engine_moe_tp_ep_invariance_and_negative_control(tmp_path: Path) -> None:
    """Engine tokens + logprobs match across TP 1/2/4 x EP off/on; BI-off drifts."""
    if not _has_cuda_gpus(2):
        pytest.skip("requires at least 2 CUDA GPUs")
    if not _dense_row_parallel_tp_invariant_available():
        pytest.skip(
            "Requires dense RowParallelLinear TP invariance (#71774) alongside MoE PR2"
        )

    env_model = os.environ.get("VLLM_TEST_MOE_MODEL")
    if env_model:
        model = env_model
        skip_tok = False
        prompts = [[1, 42, 17, 99, 256, 33, 88, 12], [1, 5, 19, 77, 128, 64, 3, 21]]
    else:
        model = str(_save_tiny_qwen3_moe_checkpoint(tmp_path / "tiny_qwen3_moe"))
        skip_tok = True
        prompts = [[1, 42, 17, 99, 256, 33, 88, 12], [1, 5, 19, 77, 128, 64, 3, 21]]

    gpu_mem_util = float(
        os.environ.get("VLLM_TEST_GPU_MEM_UTIL", "0.90" if env_model else "0.5")
    )
    max_tokens = 16
    ref = _run_engine_layout(
        model=model,
        tp_size=1,
        enable_ep=False,
        bi=True,
        tp_inv=True,
        prompts=prompts,
        max_tokens=max_tokens,
        skip_tokenizer_init=skip_tok,
        gpu_memory_utilization=gpu_mem_util,
        out_json=tmp_path / "tp1_ep0_on.json",
    )

    layouts = [(2, False), (2, True)]
    if _has_cuda_gpus(4):
        layouts.extend([(4, False), (4, True)])

    for tp_size, enable_ep in layouts:
        got = _run_engine_layout(
            model=model,
            tp_size=tp_size,
            enable_ep=enable_ep,
            bi=True,
            tp_inv=True,
            prompts=prompts,
            max_tokens=max_tokens,
            skip_tokenizer_init=skip_tok,
            gpu_memory_utilization=gpu_mem_util,
            out_json=tmp_path / f"tp{tp_size}_ep{int(enable_ep)}_on.json",
        )
        assert got == ref, (
            f"TP={tp_size}, EP={enable_ep} differed bitwise from TP=1, EP=False"
        )

    # BI-off negative control: TP=2 must differ from TP=1 on logprob bits.
    neg_tp1 = _run_engine_layout(
        model=model,
        tp_size=1,
        enable_ep=False,
        bi=False,
        tp_inv=False,
        prompts=prompts,
        max_tokens=max_tokens,
        skip_tokenizer_init=skip_tok,
        gpu_memory_utilization=gpu_mem_util,
        out_json=tmp_path / "tp1_bioff.json",
    )
    neg_tp2 = _run_engine_layout(
        model=model,
        tp_size=2,
        enable_ep=False,
        bi=False,
        tp_inv=False,
        prompts=prompts,
        max_tokens=max_tokens,
        skip_tokenizer_init=skip_tok,
        gpu_memory_utilization=gpu_mem_util,
        out_json=tmp_path / "tp2_bioff.json",
    )
    assert neg_tp1 != neg_tp2, (
        "Negative control failed: BI-off TP=1 and TP=2 unexpectedly matched bitwise"
    )
