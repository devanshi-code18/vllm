# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Trainer-side TP/EP-invariant logprob parity tests (CPU gloo + multi-GPU)."""

from __future__ import annotations

import importlib.util
import os
import random
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from examples.rl.batch_invariance.moe_tp_ep_logprob_parity import (
    SafetensorsStore,
    apply_rope_neox_cpu,
    format_parity_report,
    get_rope_theta,
    rms_norm_cpu_ref,
    row_parallel_g8_cpu_reference,
    run_cpu_smoke,
    run_vllm_rollout_subprocess,
    save_tiny_qwen3_moe_parity_checkpoint,
    sdpa_causal_ref,
    trainer_logprobs_qwen3_moe,
)
from vllm.model_executor.determinism.moe_tp_ep_invariant import (
    canonicalize_zero,
    tp_ep_invariant_moe_reference,
)
from vllm.transformers_utils.config import get_config


def _has_cuda_gpus(n: int) -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.cuda is not None
        and torch.accelerator.device_count() >= n
    )


def _has_dense_tp_invariant() -> bool:
    return (
        importlib.util.find_spec("vllm.model_executor.determinism.tp_invariant")
        is not None
    )


@torch.inference_mode()
def _distributed_qwen3_moe_logprobs_cpu(
    model_dir: Path,
    prompts: list[list[int]],
    completions: list[list[int]],
    *,
    rank: int,
    world_size: int,
    enable_ep: bool,
    group: dist.ProcessGroup,
) -> list[torch.Tensor]:
    """Distributed Qwen3-MoE forward across gloo ranks using the G=8 contract.

    Shards QKV/attention heads and `o_proj` across TP ranks (`world_size`),
    shards MoE across either TP (`enable_ep=False`, `moe_tp_size=world_size`)
    or EP (`enable_ep=True`, `moe_tp_size=1`, `expert_map`), and shards
    `lm_head` across vocab dim. Every rank must match the TP=1 trainer bitwise.
    """
    cfg = get_config(model_dir, trust_remote_code=False)
    store = SafetensorsStore(model_dir)
    device = torch.device("cpu")

    hidden_size = int(cfg.hidden_size)
    num_layers = int(cfg.num_hidden_layers)
    total_heads = int(cfg.num_attention_heads)
    total_kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", None) or (hidden_size // total_heads))
    num_experts = int(cfg.num_experts)
    top_k = int(cfg.num_experts_per_tok)
    norm_topk_prob = bool(getattr(cfg, "norm_topk_prob", True))
    rms_norm_eps = float(cfg.rms_norm_eps)
    vocab_size = int(cfg.vocab_size)
    rope_theta = get_rope_theta(cfg)
    max_pos = int(getattr(cfg, "max_position_embeddings", 1024))

    assert total_heads % world_size == 0
    local_heads = total_heads // world_size
    if total_kv_heads >= world_size:
        assert total_kv_heads % world_size == 0
        local_kv_heads = total_kv_heads // world_size
        kv_rank_idx = rank
    else:
        assert world_size % total_kv_heads == 0
        local_kv_heads = 1
        kv_rank_idx = rank // (world_size // total_kv_heads)

    q_local = local_heads * head_dim
    kv_local = local_kv_heads * head_dim

    lens = [len(p) + len(c) for p, c in zip(prompts, completions, strict=True)]
    num_tokens = sum(lens)
    flat_ids = torch.tensor(
        [tok for p, c in zip(prompts, completions, strict=True) for tok in p + c],
        dtype=torch.long,
    )
    positions = torch.cat([torch.arange(n, dtype=torch.long) for n in lens])

    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    freqs = torch.einsum(
        "i,j -> ij", torch.arange(max_pos, dtype=torch.float32), inv_freq
    )
    cos_sin_cache = (
        torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(torch.bfloat16).contiguous()
    )

    v_per_rank = vocab_size // world_size
    v_start = rank * v_per_rank
    v_end = v_start + v_per_rank
    embed_w = store.load_one("model.embed_tokens.weight", device)[v_start:v_end]
    in_shard = (flat_ids >= v_start) & (flat_ids < v_end)
    emb_local = F.embedding((flat_ids - v_start).clamp(0, v_per_rank - 1), embed_w)
    emb_f32 = torch.where(
        in_shard.unsqueeze(-1), emb_local, torch.zeros_like(emb_local)
    ).float()
    dist.all_reduce(emb_f32, op=dist.ReduceOp.SUM, group=group)
    hidden_states = canonicalize_zero(emb_f32.to(torch.bfloat16))
    residual: torch.Tensor | None = None

    for i in range(num_layers):
        p = f"model.layers.{i}"
        keys = [
            f"{p}.input_layernorm.weight",
            f"{p}.post_attention_layernorm.weight",
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight",
            f"{p}.self_attn.o_proj.weight",
            f"{p}.self_attn.q_norm.weight",
            f"{p}.self_attn.k_norm.weight",
            f"{p}.mlp.gate.weight",
        ] + [
            f"{p}.mlp.experts.{e}.{proj}.weight"
            for e in range(num_experts)
            for proj in ("gate_proj", "up_proj", "down_proj")
        ]
        lw = store.load_many(keys, device)

        if residual is None:
            residual = hidden_states
            normed = rms_norm_cpu_ref(
                hidden_states, lw[f"{p}.input_layernorm.weight"], rms_norm_eps
            )
            assert isinstance(normed, torch.Tensor)
            hidden_states = normed
        else:
            pair = rms_norm_cpu_ref(
                hidden_states,
                lw[f"{p}.input_layernorm.weight"],
                rms_norm_eps,
                residual=residual,
            )
            assert isinstance(pair, tuple)
            hidden_states, residual = pair

        w_q = lw[f"{p}.self_attn.q_proj.weight"][rank * q_local : (rank + 1) * q_local]
        w_k = lw[f"{p}.self_attn.k_proj.weight"][
            kv_rank_idx * kv_local : (kv_rank_idx + 1) * kv_local
        ]
        w_v = lw[f"{p}.self_attn.v_proj.weight"][
            kv_rank_idx * kv_local : (kv_rank_idx + 1) * kv_local
        ]
        qkv = torch.matmul(
            hidden_states.float(), torch.cat([w_q, w_k, w_v], dim=0).float().T
        ).to(torch.bfloat16)
        q, k, v = qkv.split([q_local, kv_local, kv_local], dim=-1)

        q_n = rms_norm_cpu_ref(
            q.view(num_tokens, local_heads, head_dim),
            lw[f"{p}.self_attn.q_norm.weight"],
            rms_norm_eps,
        )
        k_n = rms_norm_cpu_ref(
            k.view(num_tokens, local_kv_heads, head_dim),
            lw[f"{p}.self_attn.k_norm.weight"],
            rms_norm_eps,
        )
        assert isinstance(q_n, torch.Tensor) and isinstance(k_n, torch.Tensor)
        attn_out = sdpa_causal_ref(
            apply_rope_neox_cpu(q_n, cos_sin_cache, positions),
            apply_rope_neox_cpu(k_n, cos_sin_cache, positions),
            v.view(num_tokens, local_kv_heads, head_dim),
            lens,
            head_dim**-0.5,
        )

        w_o = lw[f"{p}.self_attn.o_proj.weight"][
            :, rank * q_local : (rank + 1) * q_local
        ]
        attn_branch = row_parallel_g8_cpu_reference(
            attn_out.reshape(num_tokens, q_local),
            w_o,
            tp_size=world_size,
            tp_group=group,
        )
        post_pair = rms_norm_cpu_ref(
            attn_branch,
            lw[f"{p}.post_attention_layernorm.weight"],
            rms_norm_eps,
            residual=residual,
        )
        assert isinstance(post_pair, tuple)
        ffn_in, residual = post_pair

        router_logits = torch.matmul(
            ffn_in.float(), lw[f"{p}.mlp.gate.weight"].float().T
        ).to(torch.bfloat16)
        probs = torch.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_ids_i64 = torch.topk(probs, top_k, dim=-1)
        if norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        topk_ids = topk_ids_i64.to(torch.int32)

        w13_full = torch.stack(
            [
                torch.cat(
                    [
                        lw[f"{p}.mlp.experts.{e}.gate_proj.weight"],
                        lw[f"{p}.mlp.experts.{e}.up_proj.weight"],
                    ],
                    dim=0,
                )
                for e in range(num_experts)
            ],
            dim=0,
        )
        w2_full = torch.stack(
            [lw[f"{p}.mlp.experts.{e}.down_proj.weight"] for e in range(num_experts)],
            dim=0,
        )

        if enable_ep:
            e_per_rank = num_experts // world_size
            e_start = rank * e_per_rank
            e_end = e_start + e_per_rank
            expert_map = torch.full((num_experts,), -1, dtype=torch.int32)
            expert_map[e_start:e_end] = torch.arange(e_per_rank, dtype=torch.int32)
            hidden_states = tp_ep_invariant_moe_reference(
                ffn_in,
                w13_full[e_start:e_end].contiguous(),
                w2_full[e_start:e_end].contiguous(),
                topk_weights,
                topk_ids,
                expert_map=expert_map,
                moe_tp_size=1,
                tp_group=None,
                ep_group=group,
            )
        else:
            inter = w2_full.shape[-1]
            inter_local = inter // world_size
            i_start = rank * inter_local
            i_end = i_start + inter_local
            w13_local = torch.cat(
                [
                    w13_full[:, i_start:i_end, :],
                    w13_full[:, inter + i_start : inter + i_end, :],
                ],
                dim=1,
            ).contiguous()
            hidden_states = tp_ep_invariant_moe_reference(
                ffn_in,
                w13_local,
                w2_full[:, :, i_start:i_end].contiguous(),
                topk_weights,
                topk_ids,
                expert_map=None,
                moe_tp_size=world_size,
                tp_group=group,
                ep_group=None,
            )

    assert residual is not None
    final_pair = rms_norm_cpu_ref(
        hidden_states,
        store.load_one("model.norm.weight", device),
        rms_norm_eps,
        residual=residual,
    )
    assert isinstance(final_pair, tuple)
    final_hidden, _ = final_pair

    starts = [0, *torch.tensor(lens).cumsum(0).tolist()[:-1]]
    rows = [
        r
        for s, pr, n in zip(starts, prompts, lens, strict=True)
        for r in range(s + len(pr) - 1, s + n - 1)
    ]
    lm_w_local = store.load_one("lm_head.weight", device)[v_start:v_end]
    logits_local = torch.matmul(
        final_hidden[torch.tensor(rows, dtype=torch.long)].float(),
        lm_w_local.float().T,
    ).to(torch.bfloat16)
    gathered = [torch.empty_like(logits_local) for _ in range(world_size)]
    dist.all_gather(gathered, logits_local, group=group)
    logits = torch.cat(gathered, dim=-1)

    sampled = torch.tensor(
        [tok for comp in completions for tok in comp], dtype=torch.long
    )
    logprobs = F.log_softmax(logits.float(), dim=-1).gather(1, sampled[:, None])[:, 0]
    return list(logprobs.split([len(c) for c in completions]))


def _gloo_parity_worker(
    rank: int,
    world_size: int,
    init_method: str,
    model_dir_str: str,
    prompts: list[list[int]],
    completions: list[list[int]],
    ref_bits: list[list[int]],
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(minutes=2),
    )
    try:
        group = dist.group.WORLD
        assert group is not None
        model_dir = Path(model_dir_str)
        for enable_ep in (False, True):
            lps = _distributed_qwen3_moe_logprobs_cpu(
                model_dir,
                prompts,
                completions,
                rank=rank,
                world_size=world_size,
                enable_ep=enable_ep,
                group=group,
            )
            got_bits = [lp.view(torch.int32).tolist() for lp in lps]
            assert got_bits == ref_bits, (
                f"rank={rank} TP={world_size} EP={enable_ep} differed bitwise "
                f"from TP=1 trainer: got={got_bits} ref={ref_bits}"
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_test
def test_trainer_parity_cpu_smoke(tmp_path: Path) -> None:
    """CPU smoke: sharded == single-file bitwise, alone == batched, negctl drifts."""
    assert run_cpu_smoke() == 0

    prompts = [[1, 14, 27, 88, 33, 55, 19, 7], [2, 99, 45, 12, 67, 81, 3, 24]]
    completions = [[11, 22, 33, 44], [55, 66, 77, 88]]
    single_dir = save_tiny_qwen3_moe_parity_checkpoint(
        tmp_path / "single",
        num_layers=2,
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        vocab_size=256,
        sharded=False,
    )
    sharded_dir = save_tiny_qwen3_moe_parity_checkpoint(
        tmp_path / "sharded",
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
    lp_single = trainer_logprobs_qwen3_moe(
        single_dir, prompts, completions, device=torch.device("cpu")
    )
    lp_sharded = trainer_logprobs_qwen3_moe(
        sharded_dir, prompts, completions, device=torch.device("cpu")
    )
    for a, b in zip(lp_single, lp_sharded, strict=True):
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))


@pytest.mark.cpu_test
def test_trainer_matches_multi_rank_gloo_tp_ep_layouts_cpu(tmp_path: Path) -> None:
    """TP=1 trainer matches distributed gloo TP=2/4 x EP=off/on bit-for-bit on CPU."""
    rng = random.Random(20261208)
    prompts = [
        [rng.randint(8, 220) for _ in range(10)],
        [rng.randint(8, 220) for _ in range(14)],
    ]
    completions = [
        [rng.randint(8, 220) for _ in range(5)],
        [rng.randint(8, 220) for _ in range(5)],
    ]
    model_dir = save_tiny_qwen3_moe_parity_checkpoint(
        tmp_path / "gloo_qwen3_moe",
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
    trainer_lps = trainer_logprobs_qwen3_moe(
        model_dir,
        prompts,
        completions,
        device=torch.device("cpu"),
        use_tp_invariant_tree=True,
    )
    ref_bits = [lp.view(torch.int32).tolist() for lp in trainer_lps]

    naive_lps = trainer_logprobs_qwen3_moe(
        model_dir,
        prompts,
        completions,
        device=torch.device("cpu"),
        use_tp_invariant_tree=False,
    )
    assert [lp.view(torch.int32).tolist() for lp in naive_lps] != ref_bits

    for world_size in (2, 4):
        init_method = (tmp_path / f"rdzv_w{world_size}").as_uri()
        mp.spawn(
            _gloo_parity_worker,
            args=(
                world_size,
                init_method,
                str(model_dir),
                prompts,
                completions,
                ref_bits,
            ),
            nprocs=world_size,
            join=True,
        )


@pytest.mark.distributed
@pytest.mark.skipif(not _has_cuda_gpus(2), reason="Requires >= 2 NVIDIA CUDA GPUs")
def test_trainer_logprobs_match_vllm_rollouts_across_tp_ep(tmp_path: Path) -> None:
    """TP=1 PyTorch trainer matches vLLM rollouts at TP 1/2/4 x EP off/on bitwise.

    Requires dense `RowParallelLinear` TP invariance
    (`vllm.model_executor.determinism.tp_invariant`). Set
    `VLLM_TEST_MOE_MODEL=Qwen/Qwen3-30B-A3B` to validate the full 30B checkpoint.
    """
    if not _has_dense_tp_invariant():
        pytest.skip(
            "Requires dense RowParallelLinear TP invariance "
            "(vllm.model_executor.determinism.tp_invariant)"
        )

    env_model = os.environ.get("VLLM_TEST_MOE_MODEL")
    if env_model:
        model_ref: str | Path = env_model
        skip_tok = False
        default_mem = "0.90"
    else:
        model_ref = save_tiny_qwen3_moe_parity_checkpoint(
            tmp_path / "tiny_qwen3_moe_gpu"
        )
        skip_tok = True
        default_mem = "0.5"

    gpu_mem_util = float(os.environ.get("VLLM_TEST_GPU_MEM_UTIL", default_mem))
    prompts = [
        [1, 42, 17, 99, 256, 33, 88, 12],
        [1, 5, 19, 77, 128, 64, 3, 21],
    ]
    max_tokens = 16

    layouts: list[tuple[int, bool]] = [(1, False), (2, False), (2, True)]
    if _has_cuda_gpus(4):
        layouts.extend([(4, False), (4, True)])

    # Spawn all rollouts (including negative control) before parent touches CUDA.
    rollouts: dict[tuple[int, bool], list[tuple[list[int], torch.Tensor]]] = {}
    for tp_size, enable_ep in layouts:
        rollouts[(tp_size, enable_ep)] = run_vllm_rollout_subprocess(
            model_ref,
            prompts,
            tp_size=tp_size,
            enable_ep=enable_ep,
            batch_invariant=True,
            tp_invariant=True,
            backend="FLASH_ATTN",
            max_tokens=max_tokens,
            gpu_memory_utilization=gpu_mem_util,
            skip_tokenizer_init=skip_tok,
        )

    neg_tp = max(tp for tp, _ in layouts)
    neg_rollout = run_vllm_rollout_subprocess(
        model_ref,
        prompts,
        tp_size=neg_tp,
        enable_ep=False,
        batch_invariant=False,
        tp_invariant=False,
        backend="FLASH_ATTN",
        max_tokens=max_tokens,
        gpu_memory_utilization=gpu_mem_util,
        skip_tokenizer_init=skip_tok,
    )

    ref_completions = [toks for toks, _ in rollouts[(1, False)]]
    trainer_lps = trainer_logprobs_qwen3_moe(
        model_ref,
        prompts,
        ref_completions,
        device=torch.device("cuda:0"),
        attn_backend="FLASH_ATTN",
        use_tp_invariant_tree=True,
    )

    for tp_size, enable_ep in layouts:
        rollout = rollouts[(tp_size, enable_ep)]
        assert [t for t, _ in rollout] == ref_completions, (
            f"Token IDs differed at TP={tp_size}, EP={enable_ep}"
        )
        ok, line, _ = format_parity_report(
            f"tp{tp_size}_ep{int(enable_ep)}_vs_trainer_tp1", rollout, trainer_lps
        )
        print(line)
        assert ok, line

    neg_trainer = trainer_logprobs_qwen3_moe(
        model_ref,
        prompts,
        [toks for toks, _ in neg_rollout],
        device=torch.device("cuda:0"),
        attn_backend="FLASH_ATTN",
        use_tp_invariant_tree=True,
    )
    neg_ok, neg_line, _ = format_parity_report(
        f"bi_off_tp{neg_tp}_negctl_vs_trainer_tp1", neg_rollout, neg_trainer
    )
    print(neg_line)
    assert not neg_ok, "Negative control (BI=0, TP_INV=0) unexpectedly matched bitwise"
