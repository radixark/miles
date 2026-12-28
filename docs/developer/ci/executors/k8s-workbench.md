---
title: k8s-workbench
description: The executor of stage-c-8-gpu-h200 - a GPU-less runner pod that stages sources and drives each job from a workbench release, on the cluster backend of the job's shard.
---
`_run-ci-k8s.yml` runs `stage-c-8-gpu-h200`. Every job runs in pods on one Kubernetes node; the job's [cluster backend](/developer/ci/00-stage#cluster-backend) decides only how its tests start their processes there. Its runner is a pod without GPUs or a container runtime: it stages the sources on the storage every pod mounts, installs a workbench running the CI image as the job's driver, and runs `execute_command` in it. The job's backend changes only what that driver holds. This page answers the [executor slots](/developer/ci/07-execution#executor-slots) for it.

## Planning unit

[`sharded`](/developer/ci/07-execution#planning-strategies).

## Allocation and queue

Its runner is a pod in the namespace the tests run in: it holds no GPU and starts no container, so one runner carrying the stage's `runs_on` label (set on the stage job in `pr-test.yml`, matching `tests/ci/hardware.py::CUDA_STAGES`, which `/rerun-test` reads) serves the whole node and takes one job at a time: a Ray job's driver and a Kubernetes job's run pods never hold that node's GPUs at once. `runs-on` matches label subsets, so that runner must not also carry the Hopper GPU-class or GPU-count labels.

Several runners may share a namespace and a node; Kubernetes gives each job's pods their GPUs. Each runner owns, and touches only:

- the releases labelled with its name: a job labels its driver and its runs with its runner's name and removes only releases that carry that name;
- its staged trees under `MILES_K8S_CI_SOURCE_ROOT` and its recipe `shared_data` directory, which its infra values mount into its pods;
- its directory of the node's `/dev/shm`, which its infra values (`infra.devShm.subPath`) give each pod that would otherwise mount the node's whole `/dev/shm`, and which the runner mounts at `MILES_K8S_CI_DEV_SHM`: a job clears it before installing its driver and again in its cleanup step, each time once the pods of the releases it removes are gone.

Models, datasets, and JIT caches stay shared on the team storage.

## Launch and time budget

A job first checks that the tested tree contains `MILES_K8S_MIN_TREE` in `_run-ci-k8s.yml` and fails, asking the PR to merge `main`, when it does not. That commit is the oldest tree that labels its runs with the runner's name and uses its own GPUs on a node that runners share; an older tree, which `/rerun-test` can check out from a PR head, would leave its runs to no cleanup or run its rollout on another job's GPUs. Bump it to the merge commit of any change that the Kubernetes runners or the jobs sharing their nodes rely on and that older trees lack; the workflow then needs no fallback for those trees. A bump also ends [release hotfixes](/developer/ci/04-release#3-apply-a-release-hotfix-if-needed) on every release branch cut before that commit.

The job copies the tested Miles tree and the resolved Megatron-LM and SGLang trees to fixed directories on the storage every pod mounts, adds the extensions the CI image built into its own SGLang and Megatron-LM trees (git ignores them), installs `charts/miles-workbench` from the tested checkout running the resolved CI image as its driver, and runs `execute_command` in it with `MILES_SCRIPT_CI_RUNNER` set to the runner's name.

The CI image is a moving tag such as `dev`, and a node that already holds an older image under that tag can start pods from it: under `IfNotPresent` in the infra values, or behind a registry mirror that caches the tag. So the job asks Docker Hub for the tag's current digest and installs the driver with `<tag>@<digest>`; the runs the driver installs inherit it through its infra values, so every pod of the job runs that image. When the digest cannot be resolved (no answer from Docker Hub, or a runner pod without what [Operations](#operations) lists), the job warns and keeps the bare tag.

`pr-test.yml` passes the stage's GPU count. Each job's plan runs its `run_suite.py` command with `--list-only`, which names the one backend its shard's tests run on ([Sharding](/developer/ci/00-stage#sharding)); the job installs the driver for that backend, and the same command selects the same tests in it.

| [`cluster_backend`](https://github.com/radixark/miles/blob/main/.github/workflows/_run-ci-k8s.yml) | Driver | Where the tests' processes run |
|---|---|---|
| `kubernetes` | no GPU | in the `miles-run` releases the tests install |
| `ray` | `num_gpus` GPUs, `MILES_SCRIPT_CLUSTER_BACKEND=ray` and `RAY_TMPDIR=/tmp` | in the driver, which starts the tests' Ray cluster as a host runner's job container does |

In a Ray job the driver is the whole Ray cluster: the tests' launcher runs `ray start --head` in it ([`RayCommandBackend`](https://github.com/radixark/miles/blob/main/miles/utils/external_utils/command_utils/ray_backend/backend.py)) and submits each test to that one-node cluster, so the namespace needs no Ray operator such as KubeRay. A multi-node Ray cluster, whose workers join the head with `ray start --address` and whose launcher sets `MILES_SCRIPT_EXTERNAL_RAY=1`, has no setup here: the driver is a one-replica StatefulSet, and no CUDA stage is wider than one node. Kubernetes runs that span nodes use the `kubernetes` backend instead.

The chart gives a workbench that holds GPUs what it gives a GPU pool pod of a run that hosts no engines: the `infra.devShm` mount, since NCCL needs more than the container's 64 MiB `/dev/shm`, and, when `infra.rdmaResource` is set, one of that resource, without which the pod sees no `/dev/infiniband` and Mooncake quietly falls back to TCP. The Ray driver also gets `RAY_TMPDIR=/tmp`, so Ray keeps its session in `/tmp/ray` as on a host runner, where tests read worker logs.

The driver is not a job container, so the job forwards the Actions variables the tests read and copies the step summary back from the staged tree. The driver's `TMPDIR` is in that tree too, because tests hand `tempfile` paths to run pods; the pods keep their own, since libraries name files there after process ids that repeat across pods. Its last step removes the driver, waits until the driver's pod is gone, removes every release that carries the launcher's CI label with this runner's name, so a cancelled job returns its GPUs, and once their pods are gone, since a terminating pod still writes there, clears the runner's `/dev/shm` directory; when any of that fails, it leaves the directory for the next job to clear. The wait matters because the launcher runs under `kubectl exec`: the pod's SIGTERM does not reach it, and it can still install a run while the pod terminates. `_run-ci-k8s.yml`'s `timeout_minutes` covers staging, driver start, GPU admission waiting, execution, and cleanup.

Pods use the packages baked into the CI image: the dependency reconciliation and the `radix_transfer_plugins` reinstall of the other CUDA stages do not run here. A `ci-megatron-bridge-pr` pin still takes effect, without a `pip install`: the job moves the pinned Bridge's `megatron/bridge` into the staged Megatron-LM tree. `megatron` is a namespace package, and that tree precedes the image's site-packages on the `PYTHONPATH` of the driver, its Ray workers, and every pod, so each of them imports the pinned Bridge. The package metadata still reports the image's Bridge version, so a version check does not show whether the pin took effect; the `Bridge commit:` line in the staging step's log does.

## Trust boundary

GitHub withholds repository secrets (`WANDB_API_KEY`, `NEON_DATABASE_URL`) on fork runs per [fork credentials](/developer/ci/07-execution#fork-credentials). The runner pod itself holds namespace-scoped `kubectl` and `helm` access, installs the PR's `charts/miles-workbench` running as `MILES_K8S_CI_SERVICE_ACCOUNT`, and writes staged trees under `MILES_K8S_CI_SOURCE_ROOT` as root.

## Single-file runs

`/rerun-test` routes a file homed on this executor's stage to the same workflow, with `cluster_backend: kubernetes` when the test supports it and `ray` otherwise, or the backend the command's `--cluster-backend` suffix names, and the resolver's `run_suite.py` command, which carries `run-on-ray` whenever the file runs on Ray; see [Manage CI from PR comments](/developer/ci/01-label#manage-ci-from-pr-comments).

## Operations

The node's default container runtime is `nvidia` and accepts `NVIDIA_VISIBLE_DEVICES` from unprivileged pods, since the charts set no `runtimeClassName`: the device plugin names a pod's GPUs in that variable, and under `--kubernetes-colocate-mode pairing` `charts/miles-run` sets it to `all` on a colocated inference pod, which holds no GPU and has to see its trainer's.

The runner pod supplies what is specific to the cluster: `git`, `kubectl`, `helm`, and `curl` on `PATH`, HTTPS access to `github.com` for the tree check and to `auth.docker.io` and `registry-1.docker.io` for the image pin, the user pods run as (root, so the next job can replace trees a pod wrote into), and

| Variable | Meaning |
|---|---|
| `MILES_K8S_CI_SOURCE_ROOT` | the runner's writable directory on the shared storage that receives `miles/`, `Megatron-LM/`, and `sglang/` |
| `MILES_K8S_CI_INFRA_VALUES` | Helm values file with the `infra` block of the namespace; its volumes mount the runner's three staged trees at `/root/miles`, `/root/Megatron-LM`, and `/sgl-workspace/sglang` in every pod, and the recipe directories `/root/models`, `/root/datasets`, and the runner's `/root/shared_data` from the shared storage, so the driver reads what run pods write there; its `infra.devShm` mounts the runner's directory of the node's `/dev/shm` |
| `MILES_K8S_CI_DEV_SHM` | the runner's mount of the directory its `infra.devShm` names |
| `MILES_K8S_CI_SERVICE_ACCOUNT` | existing ServiceAccount with the workbench role, which the driver runs as |
