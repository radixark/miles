---
title: Disaggregated RL Rollout
description: Scale rollout independently across clusters and regions while miles preserves policy publication and version attribution.
---

Policy training and rollout inference have different resource and scaling
profiles. A trainer is a long-lived, tightly coupled cluster whose ranks step
together. Rollout is request-driven and bursty: long and agentic trajectories
finish at different times, demand changes over a run, and inference capacity
may be available in different clusters, regions, or compute providers.

Keeping both roles inside one job ties rollout capacity to the trainer's
placement, network, and lifecycle. Disaggregated RL rollout instead makes
inference an independent service. The trainer remains on its stable cluster,
while rollout replicas can scale with the live queue and draw on compute across
the globe without joining the trainer's Ray placement group or NCCL fabric.

For miles, this boundary brings:

- **Independent scaling.** Add or remove rollout capacity without resizing or
  restarting the trainer.
- **Flexible placement.** Run inference where GPUs are available, including
  other clusters, regions, and providers.
- **Separate failure domains.** Replace rollout replicas without making their
  process lifecycle part of the training job.
- **Better asynchronous utilization.** Keep a changing pool of rollout workers
  busy while training consumes completed trajectories.
- **Policy correctness.** Publish immutable policy versions, constrain requests
  by version, and record which version generated every returned trajectory.

The last property is what turns remote inference capacity into an RL rollout
service rather than an ordinary model-serving endpoint. miles must update the
policy without owning every engine and must preserve the behavior-policy
identity required for staleness control and off-policy training.

This page is about separating **RL training from rollout inference**. It is
different from [PD disaggregation](/advanced/pd-disaggregation), which separates
the prefill and decode phases inside an SGLang deployment.

## Topologies

| Topology | Engine lifecycle | What miles talks to | Policy updates |
|---|---|---|---|
| miles-managed rollout | Part of the miles job | A miles-managed router and engine handles | miles converts, transfers, pauses, updates, and resumes the engines |
| Attached SGLang engines | Owned by the deployment | Fixed engine addresses supplied with `--rollout-external-engine-addrs` | miles still addresses and controls each engine through its engine handle |
| External rollout service | Independent and dynamically scaled | One rollout endpoint and one control endpoint | miles publishes versions; the rollout service materializes and activates them across its replicas |

miles supports all three. The external rollout service extends the separation
from GPU placement to independent scaling, routing, and lifecycle.

`--rollout-external-engine-addrs` is the second row, not the third. It prevents
miles from launching SGLang, but miles still knows the individual engine addresses, checks
their configuration, registers them with its router, and calls their
weight-update lifecycle.

An external rollout service is a narrower interface. miles sends rollout
requests to one endpoint and publishes new policy versions without needing an
engine handle for every replica. The service behind that endpoint can be
implemented by any deployment or control-plane package that satisfies the
request and policy-version contracts below.

## Separate trainer and rollout GPUs

Disaggregated placement is the miles default. Give the trainer and rollout
engines separate GPU counts and do not pass `--colocate`:

```bash
--actor-num-nodes 1 \
--actor-num-gpus-per-node 8 \
--rollout-num-gpus 8 \
--rollout-num-gpus-per-engine 2
```

The trainer and engines remain resident on their own GPUs, so they can run at
the same time under `train_async.py`. In a colocated job the two roles share
GPUs and take turns; fully async rollout therefore requires the disaggregated
layout. See [Training Backends: Choosing the GPU layout](/user-guide/training-backend#3-choosing-the-gpu-layout)
for placement and offload behavior.

To attach SGLang engines launched outside the miles Ray job, provide their
addresses explicitly:

```bash
--rollout-external-engine-addrs 10.0.1.10:30000 10.0.1.11:30000
```

Setting the addresses is what makes the rollout external; miles discovers each
engine's topology from its `/server_info`. If the attached fleet runs PD
disaggregation, add `--rollout-external-router-pd`, because the router starts
before the engines are discovered.

The engines must be reachable from the miles job and must have server settings
compatible with the rollout configuration. Because miles retains individual
engine handles, attaching external engines does not hand off weight-update ownership:
miles still runs the selected weight-update lifecycle.

## Weight synchronization

Once training and rollout use different GPUs, updated weights have to cross the
boundary between them. `--update-weight-transfer-mode` selects the current
miles-managed path:

| Mode | Data path | Use when |
|---|---|---|
| `broadcast` | Gather and convert trainer weights, then broadcast each tensor separately to the SGLang ranks over NCCL | Trainer and rollout ranks have NCCL connectivity; this remains the default |
| `broadcast_packed` | Pack each weight bucket into one byte buffer and issue one NCCL broadcast | Non-colocated Megatron with SGLang mixed-dtype flattened-bucket support; trades contiguous bucket storage for fewer collectives |
| `p2p` | Convert and re-shard weights, then write them directly to rollout-rank memory over RDMA | miles-managed, in-cluster jobs with direct rank-to-rank connectivity; see [P2P Weight Transfer](/advanced/p2p-weight-transfer) |
| `disk-delta` | Publish changed canonical checkpoint bytes to shared storage, let rollout hosts materialize them locally, then reload | Trainer and rollout cannot share an NCCL fabric, or model-sized full-weight transfer dominates the update |

These are weight synchronization choices, not different rollout APIs. In the
broadcast and P2P modes, miles transfers tensors into known engine ranks directly.
P2P RDMA is an in-cluster transfer optimization; it is not the external rollout
service mechanism described later in this page. Disk-delta instead establishes
a versioned publication boundary that can also be consumed by an external
rollout system.

### Disk-delta publication and activation

Enable disk-delta on a non-colocated Megatron run with a publication directory
visible to the trainer and rollout hosts, plus a host-local checkpoint
directory for each rollout host:

```bash
--update-weight-transfer-mode disk-delta \
--update-weight-disk-dir /shared/miles/weight-updates \
--update-weight-local-checkpoint-dir /local-nvme/miles-rollout-checkpoint
```

The current lifecycle is:

1. On the first `update_weights()` call, miles captures a CPU snapshot from
   `--hf-checkpoint`. No delta version is published. Each rollout host also
   materializes the same base checkpoint in its local directory.
2. At the next update boundary, source trainer ranks gather Megatron tensors
   under their canonical Hugging Face names and compare their bytes with the
   previous snapshot.
3. miles publishes `weight_vNNNNNN/` with compressed changed bytes and an index
   containing the version, base version, delta encoding, and final-state
   checksums. Files are written atomically before the version is consumed.
4. Each rollout host pulls the version and patches its host-local checkpoint.
   Delta application verifies the checksum of the resulting tensor, not only
   the transferred delta.
5. miles pauses generation, reloads the materialized checkpoint into SGLang,
   advances the engine weight version, and resumes generation.

Pull and local materialization happen before the engine pause and can overlap
inference. Reloading the prepared weights is the activation boundary that
requires the pause.

The default delta encoding is XOR. It produces a compact byte-wise delta but
must be applied exactly once to the declared base version. `overwrite` stores
changed positions and their new values; it is larger but idempotent. Both
encodings are byte-oriented: the base and exported policy must agree on tensor
names, dtypes, shapes, and byte layout.

Each published tensor carries a checksum of its complete target state.
`xxh3-128` is the default; `blake3` and `adler32` are also accepted. A lineage,
layout, or checksum mismatch fails the update instead of activating a partially
updated policy.

On a POSIX shared filesystem, the published version becomes visible through
the normal filesystem contract. Object-store-backed mounts can use
`--custom-update-weight-post-write-path` on the miles side and
`--sglang-custom-pull-weights-pre-read-hook` on the SGLang side to make writes
visible before a rollout host reads them.

The maintained end-to-end coverage is
[`tests/e2e/megatron/test_qwen3_4B_disk_delta.py`](https://github.com/radixark/miles/blob/main/tests/e2e/megatron/test_qwen3_4B_disk_delta.py).
It exercises a Qwen3-4B Megatron trainer (TP2 on two GPUs) and two TP1 SGLang
rollout engines on the other two GPUs of a single 4-GPU node. The same storage contract supports separate hosts, but the
registered test does not reproduce a cross-cluster deployment.

Current `main` rejects disk-delta with `--colocate`, LoRA, or PD
disaggregation. It also requires `--hf-checkpoint` to be a local checkpoint
directory. The implementation is selected by the Megatron actor; it is not a
general FSDP weight-update path.

## External rollout service

An external rollout service gives miles a single URL:

```bash
--rollout-external-url https://rollout.example \
--update-weight-transfer-mode disk-delta \
--update-weight-disk-dir /shared/miles/weight-updates \
--fully-async
```

miles then launches no router and no engines. Control calls go to
`--rollout-external-url`, and miles discovers the inference base URL via
`GET /info` (`{"inference_url": ...}`, falling back to the same URL if `/info`
returns 404 or omits it). Rollout requests, including the session server's, go
to that inference URL. If the service needs an API
key, put it in the job's `MILES_ROLLOUT_EXTERNAL_API_KEY` environment variable;
miles sends it as `Authorization: Bearer <key>` on rollout requests and weight
calls. It is not a flag because flags are logged and saved with checkpoints.

The current integration publishes with `disk-delta`, runs
fully async rollout, and does not run eval during training or score the student
for top-k on-policy distillation (`--opd-log-prob-top-k`).

The boundary has two data paths, and miles holds no handle to any replica:

```mermaid
flowchart LR
    T[miles trainer] -->|publish version| S[(Version store)]
    I[miles inference controller] -->|announce version, wait until served| C[Control endpoint]
    W[miles rollout worker] -->|rollout request| G[Rollout endpoint]
    S -->|materialize and verify| E[Rollout replicas]
    C --> E
    G --> E
    E -->|trajectory and served version| W
```

| miles owns | The external rollout service owns |
|---|---|
| Training state and optimizer steps | Replica placement, scaling, and health |
| Conversion to canonical rollout-visible tensors | Materializing published versions on rollout hosts |
| Policy version numbering and publication | Verifying lineage and final-state checksums before activation |
| Announcing each version and waiting until it is served | Activating it on every replica taking traffic before acknowledging it |
| Recording the served version on returned samples | Routing, admission control, and reporting the version that served a request |

One open-source package implementing the rollout-service side is
[Stitch](https://github.com/modal-projects/stitch). It connects miles policy
publication and rollout requests to an independently managed rollout fleet.
The miles contract remains package-agnostic.

### Weight API

miles calls four endpoints on `--rollout-external-url`:

| Call | When | Reply |
|---|---|---|
| `GET /info` | Once at startup, to discover the inference base URL | `{"inference_url": ...}` (or 404 to reuse `--rollout-external-url`) |
| `POST /start {"version": S}` | Once, at the first weight sync of a run or a resume | `{"start_id": ...}` |
| `GET /status?start=S&start_id=...&head=S` | After `/start`, until a replica serves `S` | `{"serving": {"<version>": <replicas>}}` |
| `POST /versions {"version": N, "base_version": B, "start": S, "start_id": ...}` | After publishing each later version; `B` is the version miles saw served last, which `N` builds on | Once every replica taking traffic serves `N`: `{"seconds": ..., "engines": {...}}` |

`S` is the trainer's weight version when it starts or resumes. Before `/start`,
a resume deletes the versions published after `S`, so the service retires any
replica past `S`; every later call names this start, and the service
refuses a call from another one. miles sends rollout requests only once a
replica serves `S`, and counts on each later version only once `/versions`
returns. Requests therefore carry no version constraint: each response's
weight version is recorded on its sample, as with miles-managed engines.

miles sends a call again on no answer, 408, 429 or 5xx; any other 4xx stops the
run. The service answers 409 for a version it cannot take and 422 for a version
no replica could apply. A reply slower than the service's request limit may
come back as a 303 redirect to where it will appear; miles follows it.

The `/versions` reply's `engines` map carries each replica's sync stats under
`prepare` and `apply`, one entry per GPU. miles logs the wait as
`perf/update_weights_external_s` and, at the slowest GPU, the read time and
pinned host memory of `prepare` and the GPU time of `apply`:
`perf/update_weights_engine_prepare_read_s`,
`perf/update_weights_engine_prepare_staging_capacity` and
`perf/update_weights_engine_apply_gpu_s`.

### Publication and replica convergence

A policy version becomes eligible for rollout only after its complete artifact
is visible. The publication contract therefore needs:

1. an immutable version identifier and its base lineage;
2. atomic visibility of the completed version;
3. final-state checksums for every changed tensor;
4. a way for a new or restarted replica to materialize a valid base and catch
   up through later versions; and
5. an activation acknowledgement before a replica advertises the new version.

Disk-delta provides version and base identity, atomic file writes, and
final-state checksums. miles runs `--custom-update-weight-post-write-path`
after writing a version and after a resume deletes versions, so storage that
needs an explicit commit makes the change visible before miles announces it.
Disk-delta counts its directories from the launch, so `weight_v000001` holds
weight version 0. Replica catch-up, admission, and activation belong to the
external rollout service.

## Fully async rollout

Disaggregation and fully async rollout answer different questions:

- Disaggregation decides where training and rollout run and who owns the
  rollout engines.
- [Fully Async RL](/user-guide/fully-async) decides how generation, buffering,
  and optimizer steps overlap.

With miles-managed engines, fully async rollout keeps generation in flight
while the trainer consumes completed groups and takes optimizer steps. At each
configured update boundary, the current schedule still synchronizes the active
generation call before invoking the weight updater. Disk-delta host
materialization occurs before the subsequent engine pause.

An external rollout service allows policy publication and replica preparation
to proceed without draining the entire fleet. Only activation needs a short
engine-local pause. Different replicas may converge at different times, so
request constraints and served-version attribution become part of the RL data
contract rather than optional serving metadata.

miles already uses weight versions to measure fully async sample staleness. A
service integration must preserve that information so
`--max-weight-staleness` and custom data-buffer policies make decisions from
the policy that generated each sample.

## What to measure

End-to-end `update_weights` time is not enough for a disaggregated service. It
mixes phases with different effects on rollout availability:

| Measurement | What it isolates |
|---|---|
| Trainer encode and publish | Megatron-to-HF conversion, delta construction, compression, and publication |
| Publication size and changed-byte density | Storage and network demand per version |
| Replica materialization | Fetch, lineage verification, delta application, and runtime-layout preparation while serving |
| Activation pause | Time the engine cannot admit or advance generation while prepared weights become active |
| Version convergence | Time from completed publication until the required rollout capacity advertises the version |
| Request version lag | Difference between the requested, served, and newest published policy versions |

For current disk-delta runs, miles records
`perf/update_weights_density` and `perf/update_weights_wire_bytes` in addition
to the normal weight-update timing.

The open-source Stitch integration reports the following reference rollout-side
weight update timings:

| Model | Preparation (incl. weight delta apply) | Engine pause |
|---|---:|---:|
| GLM-4.7-Flash | 15.8 s | 0.75 s |
| Kimi K2.6 NVFP4 | 72.5 s | 2.82 s |

Preparation does not pause the engine: rollout generation continues while the
weight delta is applied and the next weights are prepared. This makes staged
weight updates a natural fit for fully async training, because only activation
requires a brief engine pause.

## Related guides

- [Fully Async RL](/user-guide/fully-async)
- [Training Backends](/user-guide/training-backend)
- [P2P Weight Transfer](/advanced/p2p-weight-transfer)
- [PD Disaggregation](/advanced/pd-disaggregation)
- [Stitch: open-source disaggregated rollout service](https://github.com/modal-projects/stitch)

## Acknowledgment

Thanks to [Nan Jiang](https://www.nanjiangwill.com/),
[Jason Mancuso](https://github.com/jvmncs), and the Modal team for
[Stitch](https://github.com/modal-projects/stitch) and for their support in
putting this guide together.
