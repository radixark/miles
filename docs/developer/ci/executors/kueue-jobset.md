---
title: kueue-jobset
description: The executor for TPU launchers - one JobSet per launcher on a GKE cluster, queued through Kueue.
---
`pr-test-tpu.yml` runs each launcher as a JobSet, rendered and submitted by the scripts under `.github/tpu-ci/`. This page answers the [executor slots](/developer/ci/07-execution#executor-slots) for it.

## Planning unit

[`per-launcher`](/developer/ci/07-execution#planning-strategies): each run is one launcher's recipe in a JobSet.

## Allocation and queue

JobSets run on sglang-torchtpu's GKE CI cluster and are queued through its Kueue PR-gate queue alongside sglang-torchtpu's PR jobs.

## Launch and time budget

The JobSet's pod runs the launcher inside the resolved image. [`.github/tpu-ci/README.md`](../../../../.github/tpu-ci/README.md) has each trigger's recipe.

## Trust boundary

Fork PRs cannot reach this executor: the cluster's credentials come from GitHub's OIDC token through Workload Identity Federation.

## Single-file runs

Not supported.

## Operations

[`.github/tpu-ci/README.md`](../../../../.github/tpu-ci/README.md) has the compile cache and the cluster side.
