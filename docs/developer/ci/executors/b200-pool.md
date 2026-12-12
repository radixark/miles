---
title: b200-pool
description: The executor for B200 stages - one job per test file, each allocated its declared GPU count from a shared host.
---
`_run-ci-b200.yml` runs the B200 stages. It plans one job per test file and lets the host allocate each job's GPUs. This page answers the [executor slots](/developer/ci/07-execution#executor-slots) for it.

## Planning unit

[`per-file`](/developer/ci/07-execution#planning-strategies). `_run-ci-b200.yml` plans all selected files at an exact commit and makes their jobs independently runnable; both B200 stages come from the same plan, with no barrier between the 4-GPU and 8-GPU stage. The planner splits large selections into sequential batches whose summed file-timeout plus setup/cleanup allowances stay at or below 23 hours, below the 24-hour `GITHUB_TOKEN` lifetime and 5-day self-hosted job limit. Files within each batch have no matrix parallelism cap.

## Allocation and queue

B200 jobs declare their minimum allocation with `register_cuda_ci(..., num_gpus=N)` for an integer N from 1 to 8; `tests/ci/b200_plan.py` (and `tests/ci/file_run.py` for `/rerun-test`) builds each job's B200 runner labels from `required_gpus` (`num_gpus`, or the home suite's GPU count when omitted, in `tests/ci/ci_register.py`). The B200 suite names select tests; they do not reserve a fixed partition. The host allocates any free GPU set, allowing `4+2+1+1`, `2+2+2+2`, or other fitting combinations. An 8-GPU job requires the whole host. Weekly uses the same scheduling rules.

The repository-wide `b200-oma` workflow queue keeps PRs and B200 file reruns in order. Host device locks remain necessary for old workflow revisions and hold through container cleanup.

## Launch and time budget

Each job runs through `_run-ci.yml`, as on [runner-partition](/developer/ci/executors/runner-partition). Jobs wait for GPUs after the runner accepts them, so their timeout includes admission waiting. Every job gets its batch's serial budget, covering even the last job to acquire GPUs; per-file execution timeouts remain unchanged.

## Trust boundary

[Fork credentials](/developer/ci/07-execution#fork-credentials) applies, together with `_run-ci.yml`'s `/var/run/docker.sock` refusal check (see [runner-partition](/developer/ci/executors/runner-partition#trust-boundary)).

## Single-file runs

A B200 file rerun joins the same `b200-oma` whole-host queue as PR, scheduled, and release CI; see [Manage CI from PR comments](/developer/ci/01-label#manage-ci-from-pr-comments).

## Operations

See `tests/ci/README.md` for deployment, cancellation, and orphan-container handling, and [runner-partition](/developer/ci/executors/runner-partition#operations) for `_run-ci.yml`'s RoCE NVSHMEM handling.
