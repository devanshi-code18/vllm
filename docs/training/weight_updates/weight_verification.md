# Per-Step Weight Verification

Layout-aware, GPU-native weight verification checks bit-for-bit that vLLM's
reloaded weights match the trainer's updated weights $\theta_t$ on every RL
step ($t \ge 1$), across tensor-parallel (TP), pipeline-parallel (PP), and
expert-parallel (EP) shards, fused projections (`qkv_proj`, `gate_up_proj`,
stacked MoE experts), padded MoE/vocab tensors, load-time dtype casts, and
pre-processed quantized checkpoints (FP8, NVFP4, MXFP4).

Compare with [Weight Checker](weight_checker.md):

| Feature | Weight Checker (`/weight_checker`) | Per-Step Weight Verification |
| --- | --- | --- |
| What it compares | Engine $\theta_0$ vs engine after reset and sync of $\theta_0$ | Trainer $\theta_t$ vs engine $\theta_t$ on every RL step $t \ge 1$ |
| Hash engine | CPU `hashlib.sha256` (~0.76 GiB/s) | Batched Triton GPU BLAKE3-256 (CPU fallback bit-identical) |
| Padded MoE/vocab weights | Reports spurious mismatches on uninitialized padding | Hashes only the traced `LoadPlan` box (0 padding bytes read) |
| Mismatch triage | Post-load runtime parameter name | Exact HuggingFace `(name, box)` shard before post-load processing |

## How it works

Under [Direct Weight Reload](direct_reload.md) (`VLLM_RELOAD_MODE=direct`),
every incoming update writes checkpoint tensors into their checkpoint-layout
views before `finish_reload()` reruns post-load weight processing (PWAL).

1. **Once on the first verified update** (after `start_weight_update`, before
   `update_weights`): each worker exports a `RankShardPlan` from its `LoadPlan`
   listing every `(hf_name, box, target_dtype)` slice that rank owns.
2. **Every verified RL step**:
   - The trainer hashes its outgoing slices with `WeightSyncVerifier` (on GPU,
     deduplicating identical DP replicas and slicing sharded `iter_local()`
     tensors in place without all-gathering).
   - Inside `finish_weight_update(expected_fingerprints=...)`, each worker
     hashes its pre-PWAL destination views in one batched GPU BLAKE3-256 call
     and compares a ~150-byte compact root digest in O(1) (~0.015 ms).
   - With `on_fingerprint_mismatch="raise"` (default), a mismatch aborts before
     PWAL, releases per-update transport buffers, and keeps the update marked
     incomplete. Fetching `get_last_weight_fingerprints(include_shards=True)`
     and running `WeightSyncVerifier.diagnose_mismatch(...)` pinpoints the exact
     corrupted `(name, box)` shard without re-hashing.

## Integration examples

### 1. Full-model sender engines (`inproc`, single-sender `nccl` / `ipc`)

When the sender rank streams all model parameters (single-rank trainers or FSDP
`iter_full()` on rank 0) through a verification-capable client
(`LLMWeightSyncClient` or `RayVLLMWeightSyncClient`; not
`HTTPVLLMWeightSyncClient`), wrap `(source, client)` with
`VerifiedWeightSyncCoordinator`:

```python
from vllm.distributed.weight_transfer import (
    LLMWeightSyncClient,
    ModuleSource,
    VerifiedWeightSyncCoordinator,
    WeightTransferTrainerFactory,
)

verified = VerifiedWeightSyncCoordinator(
    source=ModuleSource(trainer_model),
    client=LLMWeightSyncClient(llm),
    verify_every_n_steps=1,
    on_mismatch="raise",
    diagnose_on_mismatch=True,
)
trainer = WeightTransferTrainerFactory.trainer_init(
    init_info, client=verified.client, source=verified.source
)

# Inside the RL training loop (step t = 1, 2, ...):
trainer.send_weights()
```

For multi-rank trainers with split parameter ownership (`sharded_rdt`, PP/EP,
`nccl_m2n`), see section 4 below.

### 2. verl (`CheckpointEngine` / `VLLMWeightTransfer` per-step loop)

Export shard plans on the first step right after `start_weight_update()` (before
`update_weights()`), then wrap the outgoing weight stream on every step:

```python
from vllm.distributed.weight_transfer import (
    WeightSyncVerifier,
    serialize_param_metadata,
)

verifier = None

# Every step t = 1, 2, ...:
client.start_weight_update()
if verifier is None:
    plan_dicts = client.get_weight_shard_plans(serialize_param_metadata(metas))
    verifier = WeightSyncVerifier.from_plan_dicts(plan_dicts)

with verifier.step() as session:
    send_weights_to_rollout(session.wrap_weights(weight_iter))
    expected = session.expected_fingerprints(compact=True)
client.finish_weight_update(
    weight_version=str(step),
    expected_fingerprints=expected,
    on_fingerprint_mismatch="raise",
)
```

### 3. OpenRLHF (`RayVLLMWeightSyncClient`)

`RayVLLMWeightSyncClient` fans out `get_weight_shard_plans`,
`verify_weight_update`, and verified `finish_weight_update` over
`collective_rpc` across Ray actors (each actor must use a distinct
`data_parallel_index` so worker `rank_id`s are unique):

```python
from vllm.distributed.weight_transfer import (
    RayVLLMWeightSyncClient,
    WeightSyncVerifier,
    serialize_param_metadata,
)

client = RayVLLMWeightSyncClient(vllm_engines)
verifier = None

# Every step t = 1, 2, ...:
client.start_weight_update()
if verifier is None:
    plan_dicts = client.get_weight_shard_plans(serialize_param_metadata(metas))
    verifier = WeightSyncVerifier.from_plan_dicts(plan_dicts)

with verifier.step() as session:
    broadcast_actor_weights(session.wrap_weights(actor_weights))
    expected = session.expected_fingerprints(compact=True)
client.finish_weight_update(expected_fingerprints=expected)
```

### 4. TorchTitan / FSDP2 / EP sharded trainers (zero all-gather)

When trainer parameters are sharded across ranks (for example FSDP2 or EP
experts declared via `ParamMeta.placements`), each trainer rank hashes only its
local piece via `iter_local()`, and `gather_and_merge_partials()` exchanges
only 64-character hex digests over `torch.distributed.all_gather_object`:

```python
from vllm.distributed.weight_transfer import (
    WeightSyncVerifier,
    broadcast_shard_plans,
    gather_and_merge_partials,
    serialize_param_metadata,
)

verifier = None

# Every step t = 1, 2, ... (no tensor all-gather required):
if rank == 0:
    client.start_weight_update()
if verifier is None:
    raw_plans = (
        client.get_weight_shard_plans(serialize_param_metadata(source.metadata))
        if rank == 0
        else None
    )
    verifier = WeightSyncVerifier.from_plan_dicts(
        broadcast_shard_plans(raw_plans, src=0, group=trainer_pg)
    )

send_sharded_weights_to_rollout(source)
local_partials = verifier.fingerprint_source_local_partials(
    source, trainer_rank=rank
)
expected = gather_and_merge_partials(
    local_partials, verifier, group=trainer_pg, compact=True
)
if rank == 0:
    client.finish_weight_update(expected_fingerprints=expected)
```

See also the runnable end-to-end example in
`examples/rl/verified_weight_sync.py`.

## Performance

Measured on `Qwen/Qwen3-30B-A3B-FP8` (29.04 GiB, 37,491 per-expert shards,
0 fallbacks, direct reload + PWAL + storage-address check):

| Setup | Per-rank GiB / shards | Engine verify | vs CPU SHA-256 (`main`) | vs pinned CPU SHA-256 |
| --- | --- | --- | --- | --- |
| 1× B200 (TP=1, EP=1) | 29.03 / 37,491 | 59.93 ms (484.4 GiB/s) | 623.2× | 23.7× |
| 2× H100 (TP=2, EP=2) | 14.53 / 19,059 | 33.1–33.2 ms (438 GiB/s) | 545–547× | 75× |
| 4× H100 (TP=4, EP=4) | 7.28 / 9,843 | 16.9–17.2 ms (424–429 GiB/s) | 552–582× | 266–285× |

## Limitations

- Requires [Direct Weight Reload](direct_reload.md) (`VLLM_RELOAD_MODE=direct`
  or `auto` where supported). Configurations refused by `plan_loads()` —
  currently EPLB (`enable_eplb=True`) and online quantization — raise on
  planned verification; post-PWAL GPU `compute_weight_fingerprint()` (runtime
  scope) works regardless.
- Parameters that `LoadPlan` marks as fallbacks (such as loader-time arithmetic
  transforms) are reported explicitly in `fallbacks` rather than silently
  skipped, and compared in compact verification.
- Call `get_weight_shard_plans(metadata)` after `start_weight_update()` and
  before `update_weights()` so `plan_loads()` traces before live checkpoint
  weights are written.
- `HTTPVLLMWeightSyncClient` does not yet expose planned fingerprint endpoints;
  use `LLMWeightSyncClient` or `RayVLLMWeightSyncClient`.
