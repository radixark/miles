---
title: GPU-Delta Weight Transfer
description: Lossless XOR weight updates compressed on trainer GPUs and applied in place on SGLang rollout GPUs, shipped as the miles-gpu-delta plugin.
---

`miles-gpu-delta` (`packages/miles-gpu-delta`) is a custom weight transfer plugin for
Megatron training (disaggregated or `--colocate`) with SGLang rollout. Each update publishes a lossless XOR
delta from the previous version. Trainer owners compress the changed bytes on their GPUs
and write them to shared storage; every SGLang engine prepares the publication while it
keeps serving, then XORs it into its existing execution-layout buffers during a short
pause. Updates neither reload a checkpoint nor requantize weights. See
[GPU-accelerated weight teleportation](https://humansand.ai/blog/gpu-accelerated-weight-teleportation)
for the design and motivation.

This page covers the trainer side, recovery, engine weights export and metrics. The
[receiver contract](https://github.com/radixark/miles/blob/main/packages/miles-gpu-delta/miles_gpu_delta/receiver/README.md)
owns layout admission, control APIs, cache lifecycle, decoder scheduling and receipt
fields; the
[development guide](https://github.com/radixark/miles/blob/main/tests/manual/gpu_delta/README.md)
owns development variables, the manual checks, the E2E tests and the benchmark.

## Usage

Install the plugin distribution in the trainer and serving environment so Python
discovers its `sglang.srt.plugins` entry point (the CUDA 13 Miles image installs it
automatically along with the pinned `nvidia-libnvcomp-cu13==6.0.0.12` wheel; no C++/CUDA
extension is built):

```bash
python -m pip install -e packages/miles-gpu-delta
```

Enable GPU-delta via Miles's custom weight-transfer protocol mode:

```bash
--update-weight-transfer-mode custom \
--custom-weight-transfer-protocol-path miles_gpu_delta.trainer.protocol.UpdateWeightFromGpuDelta \
--update-weight-delta-encoding xor \
--update-weight-disk-dir /shared/miles/weight-updates \
--hf-checkpoint /models/immutable-hf-base
```

- `--hf-checkpoint` must be the immutable local safetensors checkpoint that the rollout
  engines load with a standard load format; dummy loading is rejected. Both sides trust
  this prior, so no model-sized baseline fingerprint is computed.
- `--update-weight-disk-dir` must be visible to every trainer and serving rank. For
  storage without cross-host visibility, set `--custom-update-weight-post-write-path`:
  every trainer rank runs it once each GPU-delta directory the trainer writes is complete
  and before any reader opens it (updates, replacement recovery, and engine weights
  exports after their `READY.json`). Its `rollout_engines` argument is empty for
  engine weights exports, which no connected rollout engine reads.
- Launch validation (`UpdateWeightFromGpuDelta.validate_args`, delegating to
  `miles_gpu_delta.utils.admission.validate_gpu_delta_args`) supports both disaggregated
  and `--colocate` runs, requires the direct Megatron exporter, `--pause-generation-mode retract`
  (default) or `in_place` and a static MTP draft, and rejects LoRA, PD,
  `--check-weight-update-equal` and trainer fault tolerance.
  Under `--colocate` / `--offload-rollout`, Miles preserves rollout weights across pauses:
  startup releases only KV cache and CUDA graphs (leaving loaded HF weights intact), and
  when `"weight"` is in `--offload-rollout-level` Miles enables SGLang's
  `enable_weights_cpu_backup=True` so weights survive offload/onload bit-identically
  (omitting `"weight"` via `--offload-rollout-level kv_cache` keeps weights resident on GPU
  without a host backup). Supported serving layouts
  and parallelism are part of the receiver contract.
- The dedicated eval fleet loads standard HF snapshots like every other transfer mode.

The codecs are `gap-zstd` (default), `gap`, `bitcomp-zstd`, `bitcomp`, `snappy-zstd`,
`lz4-zstd` and `lz4`. `*-zstd` wraps the inner codec with GPU Zstd on the trainer and CPU
Zstd on the receiver; `gap`, `bitcomp` and `lz4` skip both outer stages. Bitcomp always
uses the sparse algorithm with lossless U8 bytes and no quantization; LZ4 uses byte input
with bitshuffle disabled. `gap`, which Miles encodes and decodes on CUDA SMs, writes each
changed byte of a frame as its distance from the previous change in `gap_bytes`
little-endian byte planes (`1` through `256 B`, `2` through `64 KiB`, `3` through `4 MiB`,
derived from the manifest's `frame_bytes`), followed by the changed values (`gap_bytes + 1`
bytes per changed byte), and scatters directly into CUDA target layouts with zero decoded
HBM scratch (`gap-zstd` adds outer Zstd). None adds a weight-layout transform.
Scalars and vectors carry uncompressed XOR masks;
the `overwrite` encoding belongs to disk-delta. The trainer reads `GPU_DELTA_CODEC`,
`GPU_DELTA_INITIAL_SYNC_CODEC` and `GPU_DELTA_FRAME_BYTES` once at launch (see the
development guide); receivers take the codec and frame size from each authenticated
manifest. GPU-delta does not require Blackwell: only Snappy and LZ4 decoding use the
SM100/SM103 decompression engine, and model or backend kernels keep their own hardware
requirements.

`miles_gpu_delta.utils` owns canonical publication, encoding and the reusable CUDA apply,
codec, memory and host-staging primitives. The training protocol, receiver control
requests, engine activation, engine weights writer and metrics live in
`miles_gpu_delta.trainer`. The SGLang receiver hooks live in `miles_gpu_delta.receiver`
and register themselves automatically via SGLang's `sglang.srt.plugins` entry point
(`miles_gpu_delta.receiver.integration:register`).

## Startup delta and resume

Every trainer launch starts a fresh stream anchored at the immutable HF base (version 0).
Its first publication moves fresh receivers at the anchor to version 1. On resume from a
Megatron training checkpoint, the trainer loads the checkpoint weights and publishes an
anchor-relative delta against `--hf-checkpoint` for fresh engines; `connect()` marks any
existing engine at an unknown `(stream_id, version)` errored so rollout fault tolerance
replaces it with a fresh engine at the anchor.

Initial and learned publications both default to `gap-zstd`. Phase-specific codec
overrides follow the initial-sync call, not transfer-version arithmetic. Encoder setup is
lazy and cached before publication or export; receivers cache decoders by the manifest
codec (and gap byte width for `gap` / `gap-zstd`) during preparation. The canonical plan
and version-stream identity do not depend on the codec. The startup delta may be large: it
reuses the ordinary transport and publication directory and is not a full-checkpoint
bootstrap. For workloads with dense cumulative diffs against `--hf-checkpoint` (~30–100%
changed bytes, such as resumed runs far from the base checkpoint, late-stage replacement
recovery, or `--save-engine-weights-format gpu-delta` exports), `gap` expands inner bytes
up to `gap_bytes + 1`× (up to 4× at 1 MiB frames) before outer Zstd, so overriding
`GPU_DELTA_INITIAL_SYNC_CODEC=bitcomp-zstd` can be smaller and faster.

## Trainer pipeline

The trainer keeps old canonical weights in pinned CPU RAM and stages each new export
there asynchronously. `UpdateWeightFromGpuDelta` declares
`WeightUpdatePlacement(gather_pp=False, gather_ep=False, spread_across_replicas=True)` on
the standard direct Megatron iterator (`HfWeightIteratorDirect`): at expert TP 1, routed
experts stay on their EP/EDP owner; expert TP above 1 falls back to gathered experts; and
non-routed tensors are spread across data replicas by byte size, with TP shards gathered
only to each tensor's owning rank from the second pass onward.

Immutable owner geometry partitions scalar/vector masks and matrix batches once, before
learned updates. One CPU worker writes the raw scalar/vector XOR masks while the GPU
compresses matrices. Matrix batches follow baseline callback order: when a batch's
export D2H event completes, the encoder uploads its old bytes and computes the XOR and
change counts. An immediately ready batch reuses the current GPU tensors of the active
export bucket; queued batches upload their pinned current snapshots, so retained
exporter allocations stay bounded to one encoding batch.

The encoder compresses all independent inner-codec frames of a batch in one call while
later exports continue. Unchanged frames are omitted; incompressible changed frames keep
the selected codec. Compact, 16-byte-aligned inner-codec arenas stay in HBM across
batches. Wrapped codecs then compress all of an owner's inner arenas together with GPU
Zstd, in independent outer chunks of at most 1 MiB that preserve tensor boundaries. Both
paths pack once and return one aligned slab to pinned CPU RAM for hashing and file
writes. There is no intermediate inner-codec host slab, CPU compression or raw matrix
fallback.

`--update-weight-buffer-size` bounds each canonical input batch; a larger single tensor
stands alone. An owner's complete compact inner-codec payload must fit in HBM through
finalization, and host snapshots must fit in RAM; there is no out-of-memory fallback.
Each owner pins its committed target, the next target and the HF base;
`GPU_DELTA_KEEP_HF_BASE=0` (development guide) drops the HF base after the first commit,
and HF-relative publications (engine recovery and `--save-engine-weights-format gpu-delta`
exports) then read it from `--hf-checkpoint` (keep the default `1` when exporting frequently
if host RAM permits).
Inner frames default to 1 MiB (configurable via `GPU_DELTA_FRAME_BYTES` up to 4 MiB); the
receiver checks actual encoded and decoded lengths against its device limit.

## Publication format

`manifest.json` records the codec, explicit `frame_bytes`, publication identity, payload
files and authenticated sidecars. `catalog.json` holds immutable tensor names, dtypes,
shapes and canonical encodings; `metadata.safetensors` holds the named numeric tensor,
frame, outer-chunk and zero-gap columns that receivers use directly. Only changed tensors
contribute work, and the Triton apply kernels stay independent of model shapes. The
receiver contract defines the outer descriptor of unwrapped codecs.

The canonical plan digest binds the tensor definitions to the SHA-256 of the selected
HF shard names and contents. Each side verifies its own checkpoint, even when
payload hashing is disabled. The first reader caches the result in
`.miles-gpu-delta.sha256` beside the checkpoint; a read-only mount uses the local
user cache. File identity, size and timestamps invalidate stale entries after replacement
or in-place reconversion. Each engine must serve the same immutable checkpoint it
admits. SHA-256 also authenticates final owner files by default.

Miles derives the canonical plan from the immutable checkpoint inventory and export
format and never requests layout plans or tensor views from rollout; connection queries
establish only participant identity and version state. The global canonical inventory
must have complete, unique owner coverage: duplicate exports, including overlapping
PP/MTP names, are rejected rather than deduplicated.

## Activation and failures

One Miles coordinator exclusively owns the engine endpoints during an update and submits
one `update_weights_from_gpu_delta` request per engine. Engines prepare and activate
independently; each waits for its own original ranks before resuming, so independent
replicas may briefly serve different versions. Ordinary updates and recovery both use
this path, and requesters ask receivers to validate payload hashes exactly when the
publication records SHA-256 payloads (`payload_checksum_format`). The receiver's phases
are defined in its
[lifecycle contract](https://github.com/radixark/miles/blob/main/packages/miles-gpu-delta/miles_gpu_delta/receiver/README.md#ownership-and-lifecycle).

Rollout syncs pause each engine in `--pause-generation-mode`. `retract`, the default,
requeues running requests and flushes the engine's KV and prefix caches. `in_place`
skips the flush and keeps running requests, their KV and the prefix cache, so generation
continues on KV computed with older weights, as an in-place pause does in the other
transfer modes. Replacement recovery always uses the receiver's defaults, retract and
flush.

Every rank checks the publication's source stream and version before writing weights.
If preparation fails before apply dispatch, the tokenizer cancels the attempt, drains
every original rank, clears its host arena and verifies the same checkpoint and
committed version after reattachment. A transient storage error or prepare deadline
can then retry preparation once on the same engine. Permanent errors and exhausted
retries surface as failed updates to Miles, whose existing fault-tolerance policy
may replace that engine. An unverified cleanup or an uncertain apply disables
further updates on the affected engine.

After a transport failure, Miles reads the original ranks' committed state. If the
requested session finished, the receiver returns its original receipts and timings.
If all original ranks still report the exact source, Miles can resend once.
A partial apply, divergent ranks, or a changed incarnation goes to the existing
failure handler. Healthy peers retain their target version.

For an ordinary delta of N matrix bytes, the trainer transfers N export bytes D2H and N
previous-snapshot bytes H2D, plus current-snapshot H2D for batches that cannot reuse the
active export bucket; final encoded bytes return D2H. Small masks avoid matrix H2D
uploads. Recovery, when requested, additionally uploads the retained HF/current pair
without a second export D2H. Export, compression, publication and activation enclose
trainer blocking. Receiver preparation runs before the pause; inner decompression and
in-place mutation run within it. Do not sum nested phases or add trainer and receiver
times from different workloads.

## Recovery and engine weights export

Each trainer owner keeps an immutable copy of its canonical HF-base bytes besides the
rolling committed snapshot and the pending target. Owners compress HF-base to current
bytes only when a replacement engine or an engine weights export needs them, using the
initial-sync codec and the already captured target. Healthy updates without an export
perform no recovery compression. The result is cached for reuse at the same
`weight_version` and dropped when a commit moves to another version.

A fresh engine starts from the HF checkpoint; its next update supplies a base-relative
payload while existing engines receive the rolling delta, through the same endpoint and
captured participant identities. That payload is always a recovery publication
(`recovery_v*`) under `--update-weight-disk-dir`. Recovery keeps the receiver cache for
later updates.

`UpdateWeightFromGpuDelta` declares `supports_partial_target = True` and
`supports_sender_failover = False`. With `--use-fault-tolerance` and the `weight_update`
component, an unresolved activation error marks only its rollout cell failed, and the
trainer commits the target for healthy receivers and future replacements; without it, a
receiver error fails the update. Existing Miles fault tolerance replaces the failed cell
while healthy cells keep their progress, and the next update initializes the replacement
from the HF baseline without replaying the uncertain XOR. Losing the trainer's canonical
baseline requires a job or checkpoint restart, and live trainer failover is not
supported.

To export committed step weights alongside a checkpoint as an anchor-relative GPU-delta
publication, pass `--save-engine-weights-interval <N> --save-engine-weights-format gpu-delta`.
`GpuDeltaWeightsWriter` publishes the committed snapshot against `--hf-checkpoint` (owner
shards, `catalog.json`, `metadata.safetensors`, `manifest.json`, and `READY.json`) into
the checkpointer's `weights` directory once the update finishes, without running a second
export or touching the live rollout stream. Ship the completed directory together with
the unchanged HF base that both sides trust.

## Training metrics

Successful updates populate `perf/gpu_delta/*` on the protocol for the actor's step log
(`WeightUpdater.pop_metrics()`), publishing through the existing tracking backend
including W&B. Receiver summaries reuse the activation broadcast and producer summaries
reuse the existing owner gather, so no engine RPC, device synchronization or collective
is added. Distributions have `/min`, `/p50` and `/max`.

- `receiver_<field>` reduces receipt field `<field>` over every original rank's RESUMED
  receipt, and appears only when every rank reports it. Field meanings are only in the
  receiver's [receipt tables](https://github.com/radixark/miles/blob/main/packages/miles-gpu-delta/miles_gpu_delta/receiver/README.md#configuration-and-observations).
  The rank work totals `host_rank_outer_zstd_{encoded_bytes,decoded_bytes,tensors,frames}`,
  `host_rank_allocation_{calls,bytes}`, `host_rank_{arena,capacity,private_capacity}_bytes`
  and `host_rank_staging_copy_bytes` also add `/sum`.
- `creator_<field>` reduces `<field>` over the ranks that created an engine-host cache;
  its `/sum` totals are 0 when no rank created one in this update.
- Unprefixed cache capacities count once per engine-host cache, including reuse.

| Metric | Meaning |
|---|---|
| `receiver_ranks`, `receiver_engines`, `base_version`, `target_version` | Coverage (original ranks with RESUMED receipts, engines with server timings) and publication versions, independent of the rollout step |
| `receiver_scheduler_pause_s` | Each original process's completed pause from its RESUMED scheduler timestamps: reader fence, generation pause and any cache flush, application, its own engine's APPLIED wait and resume. Failed or open intervals are never reported |
| `receiver_reader_fence_s` | Pause start through reader-fence completion |
| `receiver_host_encoded_caches`, `host_encoded_cache_creators` | Engine-host caches in this update (not physical nodes) and the ranks that built one |
| `creator_host_encoded_cache_{read_hash_s,read_worker_sum_s,sha256_worker_sum_s,build_s,allocation_s}`, `creator_host_encoded_cache_{hash_bytes,hash_files,allocation_calls,allocation_bytes}/sum` | Creator reductions of the encoded-cache work fields; reusers' zero counters are excluded |
| `host_encoded_cache_capacity_{bytes,generation}`, `host_prepared_cache_{capacity_bytes,capacity_generation,arena_bytes}` | Engine-host cache reductions; byte fields add `/sum`, and independent engines may retain duplicate encoded bytes |
| `creator_host_prepared_cache_{layout_s,build_s,allocation_s}`, `creator_host_prepared_cache_allocation_{calls,bytes}/sum` | Creator reductions of the prepared-image work fields, once per engine-host |
| `host_input_capacity_bytes/sum` | Shared prepared pages once per engine-host plus DE rank-private capacity; excludes temporary native Zstd output slabs and is not total host RAM |
| `engine_coordinator_{prepare,apply,resume,activation}_s` | Server-side tokenizer phase spans of each engine's single update request, excluding optional resource clearing |
| `coordinator_activation_s` | Trainer-side await of all engine requests; no global phases are inferred from overlapping engine lifetimes |
| `activation_join_s` | This trainer's wait, after publication and any recovery compression, for the settled activation summary |
| `recovery_owner_encode_s`, `recovery_load_s` | This owner's HF-relative recovery compression during the update (zero when none); activation of replacement engines, present only when replacements exist |
| `producer_ranks`, `producer_prefix_{producer_wall_s,export_staging_wait_s,encoding_tail_wait_s,owner_seal_s}` | Owner count and per-owner prefixes that end at the existing pre-publication owner gather, before receiver activation: publication setup to sealed shard, the final export D2H fence, the encoding, finalization and write tail after export, and shard sealing |
| `payload_{tensor_count,canonical_bytes,changed_bytes,raw_tensor_count,raw_changed_tensors,raw_bytes,matrix_inner_arena_bytes,matrix_payload_bytes}` | Owner payload totals; see below |
| `trainer_logging_rank`, `trainer_logging_rank_blocked_s` | The logging trainer's rank and its interval from publication setup in `begin_sync`, after any baseline capture and codec selection, through the existing final trainer barrier. It excludes actor reconnect/cleanup and controller orchestration and is not an all-trainer maximum |

Payload totals count each owner file once, not receiver fanout, and reuse the existing
owner gather without another payload scan, collective or CUDA synchronization.
`perf/update_weights_wire_bytes` sums payload files across owners: compressed matrix
data, uncompressed scalar/vector XOR masks and alignment padding, excluding the JSON
manifest. `payload_matrix_inner_arena_bytes` is the aligned inner-codec size before
optional Zstd and is not additive with wire bytes. `perf/update_weights_density` is
changed over canonical bytes, and `perf/update_weights_gpu_delta_s` is the local
interval from that publication setup to the activation commit, before the final barrier.

All seconds use local monotonic clocks. Nested phases are not additive, and no metric
implies GPU-idle time or an RL throughput improvement.

## Limits

- Receiver admission, including its routed-expert-only quantization contract and
  primary recipe, the admitted model mappings (DeepSeek-V4.1 and Kimi-K3.1) and parallel
  layouts, and the excluded serving features (pipeline parallelism, CP
  decode-attention-TP caches, EPLB, redundant experts and elastic joins, among others)
  are listed in the
  [receiver contract](https://github.com/radixark/miles/blob/main/packages/miles-gpu-delta/miles_gpu_delta/receiver/README.md#admission-and-supported-layouts).
- The trainer's canonical plan and every receiver read one static-tensor policy,
  `static_policy` in `packages/miles-gpu-delta/miles_gpu_delta/utils/publication.py`,
  selected by the checkpoint's exact `config.json` `architectures[0]`. It decides which
  tensors never carry an update (bundled MTP drafts, computed rotary buffers and frozen
  modules); a checkpoint architecture without a policy row is rejected. Activation
  calibration never carries one either, under every policy: the plan omits each
  `.input_scale`, and receivers keep serving the checkpoint's NVFP4 activation scales.
- Frozen modules are tensors the trainer never exports, matched by the static-tensor
  policy. Receivers keep serving their checkpoint bytes, and an export that includes one
  fails the plan's inventory check; training them needs a converter and a policy change
  together.
- Shared publications last for the run; no automatic stale-file garbage collection is
  added.

## Related guides

- [Disaggregated RL Rollout](/advanced/disaggregated-rollout)
- [P2P Weight Transfer](/advanced/p2p-weight-transfer)
- [Fault Tolerance](/advanced/fault-tolerance)
