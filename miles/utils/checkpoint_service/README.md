# Checkpoint service

Commits every checkpoint step with a manifest, so a crashed or retried save never damages a
step that resume or an eval service may read. It is an installed checkpointer; miles itself
only provides the hooks (`--custom-checkpointer-path`, see `docs/user-guide/customization.md`).

## Enable it

```bash
--save /ckpt/run --save-interval 100 \
--custom-checkpointer-path miles.utils.checkpoint_service.plugin.create_checkpointer
```

Its own flags exist only when it is selected:

| Flag | Default | What it does |
|---|---|---|
| `--save-upload-uri s3://...` or `gs://...` | off | Upload every committed step from the driver (see below). |
| `--save-upload-max-lag-hours H` | off | Stop the run once the oldest step not yet uploaded is older than this. |
| `--save-upload-drain-timeout-s S` | 1800 | How long the last rollout waits for queued uploads. |
| `--save-upload-allow-user-credentials` | off | Allow SSO or long-term user credentials instead of a workload identity. |
| `--load-download-dir DIR` | – | Where a remote `--load` or `--lora-adapter-path` downloads its committed step. |
| `--load-download-range-concurrency N` | 32 | Concurrent byte-range GET streams shared across files for an S3 download. |

It reuses `--save-interval`, `--save-trigger-sentinel`, `--keep-recent-checkpoints`,
`--keep-checkpoint-every`, `--save-finalize-timeout-s`, `--save-engine-weights-interval` and
`--save-engine-weights-format`.

It refuses `--megatron-config` and `--save-retain-interval`, which
save outside a step's attempt directory, and `--custom-megatron-post-save-hook-path`, which
would see a step before it commits. A run with another checkpointer, the default in-place one
included, refuses a `--save` this service owns (`<save>/.miles-checkpointer`), since saving in
place there would write through the legacy view into committed attempts.

## Committed steps

Every save writes a fresh attempt directory, and the step exists only once its manifest does:

```text
/ckpt/run/
├── .miles-checkpointer                 # this service owns the directory
├── _manifests/
│   ├── step_000000099.json             # the commit record of step 99
│   └── step_000000199.json
├── step_000000099/
│   └── <run_uuid>-<suffix>/            # one save attempt: a complete checkpoint root
│       ├── latest_checkpointed_iteration.txt
│       ├── iter_0000099/
│       └── rollout/99/
├── step_000000199/
│   └── ...
├── latest_checkpointed_iteration.txt   # legacy view of the newest committed step
├── iter_0000099 -> step_000000099/<run_uuid>-<suffix>/iter_0000099
└── rollout/99   -> step_000000099/<run_uuid>-<suffix>/rollout/99
```

The manifest is written last, after every part of the step (rollout state, actor, critic under
`--critic-save`) is on disk, it lists every file with its size, and it is never replaced.
Attempts that never committed are removed after the next commit. The root tracker and the
`iter_*` / `rollout/N` symlinks are a legacy view for tools that read the older layout; resume
does not use them.

**Resume.** Pass the parent directory to `--load`. When it holds manifests, the service points
`--load` at the newest committed step, or the one `--ckpt-step` names, after checking that every
listed file is there with its recorded size. A `--load` without manifests loads as before. A
Kubernetes orchestrator resolves `--load` again at every start, so a hot restart of a run whose
`--load` names its `--save` resumes the newest commit; this works only for a single Megatron actor
without a critic, and other Kubernetes runs with `--load` are refused. A run refuses to start
when its `--save` already holds a committed step at or after its first rollout: save to a new
directory to branch from an older step.

**Async saves.** With `--async-save` (Megatron needs `--use-persistent-ckpt-worker`), FSDP and
torchtitan, an interval save is skipped while the previous one is still being written, so
training never waits for it. Sentinel, `--keep-checkpoint-every` milestone, last-rollout and
`--save-hf` saves, and engine weights export steps, are never skipped: they wait for the
previous save, at most `--save-finalize-timeout-s`, after which that save is lost (its trainer
cell is killed and the step is not committed). A lost save never stops training, except the last
one.

**Retention.** `--keep-recent-checkpoints` / `--keep-checkpoint-every` prune committed steps on
every part root, manifest first, on any backend and for critics. Pins (`step_NNNNNNNNN.keep`,
written for sentinel saves) and reader leases are kept. A remote pin (`_pins/step_N`) is written at upload,
or at the next remote prune for a step pinned later; deleting the local pin does not remove it, so
remove the remote pin by hand to let the step be pruned there. Real `iter_*` directories left by a run
from before manifests stay until removed by hand.

## Single-adapter LoRA training

Use the same save and upload flags as for full training. Keep the original frozen base and
matching LoRA rank and targets. To resume, pass the service root as `--lora-adapter-path`.
For example, add these flags to the original training command with the service enabled.

```bash
--lora-adapter-path s3://bucket/run --load-download-dir /ckpt/downloads
```

For a local resume, use `--lora-adapter-path /ckpt/run` without the download flags. A service
root selects the newest committed step or, on Megatron, the one named by `--ckpt-step`.
The selector applies to the adapter only. A direct adapter path keeps its usual behavior.
Some launchers also pass the adapter run as `--load`. When its latest
commit is an adapter without a model tracker, pass `--lora-adapter-path` explicitly
and keep the frozen weights in a separate `--ref-load` directory for raw Megatron.
Megatron Bridge and TorchTitan can initialize from `--hf-checkpoint`.
PPO requires a step that saved both the adapter and its critic. For a local Megatron
resume, point `--critic-load` at that run's `--critic-save` root. To fork a local PPO
run, choose fresh roots for both `--save` and `--critic-save`. The new run cleans up
both output directories using only its own manifests.
A remote adapter restores its own critic automatically. The frozen base can come from a
different step, even if its manifest also lists a critic. On a service adapter resume,
Megatron's `--finetune` applies to the frozen base only. The critic resumes at the adapter
step and the run restores that step's event history when available.

On Kubernetes or in a split deployment, pass a specific local `iter_N/adapter` directory.
These launches cannot select a service root consistently across restarts or processes.

The trainer reads `iter_N/adapter` and the rollout loader reads the same step's `rollout/N`.
The service requires the matching rollout executor snapshot. If that attempt disappears,
resume fails instead of taking the frozen base's data cursor. Before committing locally or
uploading, the service checks every shard and byte range required by the adapter's distributed
checkpoint index against the file list. An unreadable index in an older step blocks only that
step's upload. The local adapter link stays in place. The uploader stores its target as a plain
`iter_N/adapter/` directory, including the training state, distributed adapter weights,
optimizer state when saved, and the PEFT export when available. The frozen base stays
separate. Keep both local save roots distinct from the frozen base's service root,
including a base supplied by `--ref-load` or `--hf-checkpoint`. Cleanup also owns the
`step_NNNNNNNNN` directories under each save root. Keep frozen weights outside them.
For a remote frozen base, give `--save-upload-uri` a different prefix from
`--load` so adapter retention cannot prune the base. You can upload back to the adapter's
own prefix. Keep `--load` local when downloading an adapter. Adapter downloads use
`<load-download-dir>/adapters/<manifest-hash>/`, separate from the base model. Different
runs can share a cache without replacing each other's adapters at the same step. Cache repair
refuses to replace a directory containing files outside the download inventory. The remote
resume restrictions below also apply to adapters. Multi-LoRA uses the Tinker gateway for checkpointing.

## Engine weights for an eval service

With `--save-engine-weights-interval N` (a multiple of `--save-interval` and
`--update-weights-interval`), every Nth rollout and the last one (not a
`--debug-exit-after-rollout` one) also export the weights the rollout engines receive: the weight
update writes them into `<attempt>/weights/`, next to the config and tokenizer of
`--hf-checkpoint`. The default checkpointer exports the same way, into `iter_N/weights/`, and
marks a finished export with a `.complete` file instead of a manifest.

`--save-engine-weights-format hf` (the default) writes the tensors the update streams. They are
already in HF names and the checkpoint's quantized format, so `weights/` is an ordinary HF
checkpoint with a `model.safetensors.index.json` that any engine layout loads. Every trainer rank
converts the buckets during that update and writes its share (bucket `i` to rank
`i % world_size`) from host memory in the background, so the weight transfer must give every rank
every bucket; the trainers refuse to start otherwise. Any other format is an encoding the weight
transfer protocol writes itself (its `engine_weights_formats`), and the manifest records it under
`model.format`.

The step commits once the trainer parts and the export are both done. A failed export loses only
that part: the step commits with `"engine_weights": "failed"` and the error in its manifest. Engine
weights export remains unavailable for LoRA. For other runs, `--hf-checkpoint` must be a local directory.

An eval service:

1. finds steps in `<save>/_manifests/` whose `model.engine_weights` is `"saved"`;
2. takes a lease, then checks the manifest still exists, so retention keeps the step while it
   reads (renew by acquiring again):

   ```python
   from miles.utils.checkpoint_service.manifest import acquire_lease, read_manifest, record_eval_result

   acquire_lease(save, step, reader_id="eval-aime", ttl_s=6 * 3600)
   manifest = read_manifest(save, step)
   ```

3. serves `<save>/step_NNNNNNNNN/<attempt>/weights` as `model.format` says (`hf`: load it directly), adding
   `--quantization <manifest["model"]["quantization"]>` when the rollout engines quantize on load;
4. writes each result once with `record_eval_result(save, step, suite="aime", result={...})`,
   which refuses to replace it, then releases its lease.

## Upload to S3 or GCS

`--save-upload-uri` uploads every committed step from the driver in a background thread; only
the last rollout waits for the queue, at most `--save-upload-drain-timeout-s`. `--save` must be
a filesystem the driver can read.

```text
s3://bucket/prefix/
├── _manifests/step_000000099.json     # remote commit record: the local manifest + key and checksum per file
├── _manifests/step_000000019.pruned   # tombstone of a remotely pruned step; never uploaded again
├── _pins/step_000000040                # a pinned step (written before its manifest, or at a later prune); remote pruning keeps it
└── data/step_000000099/<attempt>/<2 hex>/<save|critic_save>/<file>
```

A remote step is committed once its manifest exists; it is written last and only once, and every
object it lists carries the store's full-object checksum (S3 CRC64NVME, GCS CRC32C). One step
uploads at a time and the newest waits; a newer commit replaces the waiting one unless it is a
milestone or pinned. Local retention keeps a step until it is uploaded, and
`--keep-recent-checkpoints` prunes the remote the same way, never its newest or a pinned step. A restarted
driver uploads the committed local steps that have no remote manifest, skipping files already
there.

Upload failures never stop training: requests retry with backoff behind a circuit breaker, and
access errors disable uploads and are probed again every 10 minutes. The `checkpoint_upload/*`
metrics report the lag, bytes pending, throughput, retries and errors. After success every exit
drains the uploads within the timeout or fails the run; after an error the unuploaded steps are
logged and a restart with the same `--save` uploads them. Another writer in the same URI stops
the run.

At startup the service checks the credentials, uploads, reads back and deletes a canary object,
and reads the bucket's lifecycle rules: an expiration rule over the prefix fails the run, a
missing `AbortIncompleteMultipartUpload` rule (S3) is a warning. It refuses SSO and long-term user
credentials, which expire during a long run, unless `--save-upload-allow-user-credentials`. The
S3 (`boto3[crt]`) and GCS (`google-cloud-storage`) SDKs are preinstalled in the official training
images; for standalone installs, add them with `pip install 'miles[checkpoint-upload]'`.

**Remote resume.** Pass the URI as `--load` with `--load-download-dir`: the service downloads the
newest committed step (or `--ckpt-step`), verifies every file's size and checksum, renames it into
place and resumes from it; when the newest step fails verification it resumes from the one
before, with an error in the log. Raise `--load-download-range-concurrency` (default 32, shared
across files) when cross-region or high-latency `s3://` links limit per-stream throughput. Not on
Kubernetes launches or split `--deploy-component` runs, which parse the arguments on more than one
machine: download once and pass the local directory.
