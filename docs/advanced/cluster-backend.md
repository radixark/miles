---
title: Ray and Kubernetes Backend
description: Run the same training script on Ray, or let Kubernetes schedule every worker of the run.
---
Miles runs a job on one of two cluster backends. Ray is the default and needs no configuration.
Kubernetes installs the run as a helm release, so the cluster schedules every worker. The training
script is the same either way.

## Ray

Ray is the default backend, so `python scripts/run_*.py train` launches a run as is, with nothing to
configure. Nothing in the Kubernetes chapter below applies to it.

## Kubernetes

<Warning>

**Status.** Under active development: flags, chart values and failure semantics still change. Ray
also runs *inside* Kubernetes, and that is the well-trodden path — take this one only if you want
Miles to create the cluster's objects itself.

</Warning>

### Launch

Run everything from the repository root, with `kubectl` and `helm` on your PATH.

Install a workbench — the long-lived pod you launch from — once per namespace, from your
cluster's [`infra.yaml`](#for-cluster-administrator):

```bash
export MILES_NS="miles-$USER"
python -m miles.utils.external_utils.miles_workbench install -n "$MILES_NS" -f infra.yaml
```

It creates the namespace if missing, checks your rights, installs, and waits for Ready. Runs
launched from the pod inherit those values.

Launch from inside it:

```bash
python -m miles.utils.external_utils.miles_workbench exec -n "$MILES_NS" -- \
  bash -lc "cd /root/miles && python scripts/run_qwen3_4b.py train"
```

The recipe defaults to `/root/models`, `/root/datasets` and `/root/shared_data`; the example
[`infra.yaml`](#for-cluster-administrator) mounts all three from the shared volume. Fill them once
with `python scripts/run_qwen3_4b.py prepare`, or pass `--model-dir`, `--data-dir` and
`--output-dir` to point the recipe elsewhere.

### Colocate

Under `--colocate` the engines share the trainer's GPUs, and Kubernetes gives a GPU to one pod.
`--kubernetes-colocate-mode` picks how an engine reaches those GPUs.

| Mode | Where a colocated engine runs | Trainer pod | Status |
|---|---|---|---|
| `same-pod` (default) | a process of the trainer pod that holds the GPUs | any part of a node | maintained |
| `pairing` | a zero-GPU pod of its own, which a controller pins to the trainer's node | whole nodes only | unmaintained, may be removed |

Under `same-pod`, each trainer pod runs the engines on its GPUs as processes of its own container,
next to the trainer ranks:

- **Partial nodes work.** A trainer pod may hold any part of a node; trainer and engines see exactly
  the GPUs the device plugin gave that pod.
- **An engine fits in one trainer pod or spans whole ones.** For an engine wider than a trainer pod,
  pass `--num-gpus-per-node` equal to `--actor-num-gpus-per-node`; it then runs as a multi-node
  engine with one node per trainer pod. A layout that would split an engine unevenly across pods is
  refused at launch.
- **One pod, one fate.** If a trainer rank or an engine exits, its pod exits and the whole trainer
  cell is recreated with its engines. No other cell holds the training state, so the run fails and
  has to be relaunched from its checkpoint. The launch refuses more than one trainer cell and train
  fault tolerance: a colocated run cannot yet lose engines while it goes on.
- **Logs.** A trainer pod's log carries every process, each line prefixed with `[trainer/<rank>]` or
  `[<pool>/<cell>/<worker>]`.
- **Shared memory.** These pods mount a `/dev/shm` of their own in place of an `infra.devShm` host path;
  an `infra.devShm` emptyDir is already their own and is kept.

### Observability

**Built in**

- The launcher follows every pod's logs, prints status changes and warning events, and ends with
  the run's exit code.
- On a failure, collect the namespace's logs, describes and events into one directory — before
  cleaning up, and the whole namespace, because the explanation is usually the pod next to it:
  `python -m miles.utils.external_utils.miles_workbench collect-diagnosis -n "$MILES_NS" --output-dir ~/artifacts/miles`

**External**

- A run's pods are ordinary pods, so whatever the cluster already runs — a metrics stack, a log
  collector, the platform's own dashboards — sees them with no wiring from Miles.
- Prefer it at scale. The built-in following is meant for watching one run, not hundreds of pods.

### Clean up

```bash
python -m miles.utils.external_utils.miles_workbench stop -n "$MILES_NS" 260811-143000-042
python -m miles.utils.external_utils.miles_workbench uninstall -n "$MILES_NS"
```

`stop` removes the run and frees its GPUs; `uninstall` removes the workbench.

### Folder convention

A run is many pods on many machines, and they share nothing but the volumes `infra.yaml` mounts.

- Every path your script names — `/root/models`, `/root/datasets`, `infra.paths.runsRoot` — has to
  be under one of those mounts.
- To run your own branch, mount it at `/root/miles`, `/root/Megatron-LM` or `/sgl-workspace/sglang`;
  a copy anywhere else is not imported.

### For cluster administrator

Everything above assumes this was done once.

**Install LWS.** Miles deploys its worker pools as
[LeaderWorkerSets](https://github.com/kubernetes-sigs/lws). Install the CRDs and controller, and
grant users rights over them explicitly.

**Give each user a namespace.** The namespace is the real boundary, not the Role: anything that
may create workloads can name another ServiceAccount and read its token. Keep privileged accounts
out of it.

**Write one `infra.yaml`.** The same file drives every Miles chart:

```yaml
infra:
  image:
    repository: radixark/miles
    tag: dev
  volumes:
    - name: cluster-storage
      hostPath: {path: /cluster-storage, type: Directory}
      mounts:
        - {mountPath: /cluster-storage}
        - {mountPath: /root/miles, subPath: alice/miles}
        - {mountPath: /root/models, subPath: models}
        - {mountPath: /root/datasets, subPath: datasets}
        - {mountPath: /root/shared_data, subPath: alice/shared_data}
  paths:
    runsRoot: /cluster-storage/${NAMESPACE}/miles_data
```

The `hostPath` above stands for a cluster-wide shared filesystem (NFS, Lustre, a CSI mount) already
mounted at `/cluster-storage` on every node: a per-node directory would lose the orchestrator state
file and the shared checkpoints. Where Pod Security forbids `hostPath`, replace that key with an RWX
`persistentVolumeClaim` and keep the mounts.

Any path in `infra.yaml` — a `hostPath`, a `mountPath`, a `subPath`, `infra.paths.runsRoot` — may
name `${NAMESPACE}`, which the chart replaces with the namespace it is installed into.

Where a device plugin hands pods the node's RDMA devices, name its resource in `infra.rdmaResource`
(for example `rdma/hca_shared_devices_a`). Where the cluster exposes RDMA through Kubernetes
Dynamic Resource Allocation (for example GKE DRANET), set `infra.rdmaResourceClaimTemplate`
(for example `default-rdma`) instead. The two fields are mutually exclusive; every GPU pool pod,
GPU `commandJob`, and GPU workbench attaches whichever one is configured. Without it a pod has no
`/dev/infiniband`, and NCCL/Mooncake falls back to TCP.

Two additional optional `infra` knobs support clusters with host RDMA libraries or small CPU nodes:

- `volumes[].gpuOnly: true` and `infra.gpuCapabilities` (for example `["IPC_LOCK", "SYS_PTRACE"]`):
  mount GPU-node-only host paths (such as `/home/kubernetes/bin/gib`) and add Linux capabilities only
  on GPU pods so CPU pods do not fail on nodes that lack those host directories. `infra.paths.runsRoot`
  may not live on a `gpuOnly` volume.
- `infra.cpuImage`: optional lighter image (`repository`, `tag`, and optional `pullPolicy` /
  `pullSecrets`) used by CPU-only pods (`orchestrator`, `mooncake-master`, `colocate-pairing`,
  CPU `staticWorkers`, `uninstall`, CPU `commandJob`, and CPU-only `miles-workbench`). When left
  empty (`{}`), every pod uses `infra.image`. A custom `cpuImage` must include `python` with Miles'
  non-CUDA dependencies, `helm` and `kubectl` (for workbench and auto-uninstall), plus
  `mooncake_master` or `sglang_router` if those components are enabled.

`charts/miles-run/values.yaml` shows the full shape, and each chart's `values.schema.json` is the
authoritative field list.
