---
title: runner-partition
description: The executor for Hopper CUDA stages - self-hosted runners that each own a fixed-width GPU partition.
---
`_run-ci.yml` runs a CUDA stage in a job container on a self-hosted runner that owns a fixed GPU partition. This page answers the [executor slots](/developer/ci/07-execution#executor-slots) for it.

## Planning unit

[`sharded`](/developer/ci/07-execution#planning-strategies).

## Allocation and queue

A job runs on a runner matching every label in the stage's `runs_on` (set on each sharded stage job in `pr-test.yml`, matching `tests/ci/hardware.py::CUDA_STAGES`, which `/rerun-test` reads). A test holds its stage's whole allocation for its run, so the stage's GPU count is the allocation. Runner placement assumes the live fleet actually carries the requested `runs_on` labels for each GPU class and count. The shard matrix has no `max-parallel` cap. When runner sets share GPUs, an accepted job can wait for another worker to release its device locks.

## Launch and time budget

The test command runs in the job container started from the resolved CI image. `_run-ci.yml`'s `timeout_minutes` covers GPU wait, setup, execution, and cleanup; within a shard, each file's timeout comes from its registration's `est_time`.

## Trust boundary

[Fork credentials](/developer/ci/07-execution#fork-credentials) applies. Before checkout, `_run-ci.yml` fails if `/var/run/docker.sock` is mounted inside the job container, requiring the runner host's `job-container-docker` hook (see `tests/ci/README.md`).

## Single-file runs

`/rerun-test` runs the file on its registered suite's runner through this executor; see [Manage CI from PR comments](/developer/ci/01-label#manage-ci-from-pr-comments).

## Operations

Host setup, caches, and the GPU partitioning convention are in `tests/ci/README.md`.

**NVSHMEM on RoCE-only runners.** When the job container sees HCAs and all of them have link layer `Ethernet` (RoCE), `_run-ci.yml` sets `NVSHMEM_HCA_LIST` to a NIC name that matches nothing before any test command runs. NVSHMEM then skips its IB transports at init, and DeepEP keeps its intra-node traffic on NVLink. Runners with an InfiniBand HCA keep NVSHMEM's RDMA transports. The override relies on every CUDA stage being single-node; a multi-node stage on RoCE runners must not inherit it.

GitHub attaches every job container to a runner-created bridge network (`container.options` cannot set `--network`). On RoCE hosts NVSHMEM's IBRC/IBGDA connection setup then uses a GID that belongs to the host's network namespace: `ibv_modify_qp` fails with `ENODEV`, and DeepEP low-latency waits until the job timeout. The `aliyun` runner tag ([`manage-gh-runners`](https://github.com/radixark/miles/tree/main/.claude/skills/manage-gh-runners)) adds GIDs owned by the container, which Mooncake selects; NVSHMEM still fails.
