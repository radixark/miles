---
title: TPU
description: How the TPU workflow smoke-tests the scripts/tpu launchers - what it runs, its image, triggers, nightly, and notifications.
---
`pr-test-tpu.yml` smoke-tests the TPU path. This page answers the [platform slots](/developer/ci/07-execution#platform-slots) for it.

## Test unit

[`launcher`](/developer/ci/07-execution#test-unit-strategies). `pr-test-tpu.yml` is outside the stage inventory: it runs whole `scripts/tpu` launchers rather than registered test files. Each run is one launcher's recipe: the sglang-torchtpu engine and the torchtitan trainer share one TPU v7x 2x2x1 host and sync weights over ICI.

## Environment

Image family `tpu`. The image is the rolling `radixark/miles:dev-tpu`, or `radixark/miles:pr-<number>-tpu` for a PR that changes the TPU image's inputs, chosen the way the CUDA suites choose theirs; see [Docker build](/developer/ci/02-docker-build). The pod checks out the commit under test over the image's `/root/miles`. [`.github/tpu-ci/README.md`](../../../../.github/tpu-ci/README.md) has each trigger's recipe and compile cache.

## Triggers and admission

A PR runs every launcher only while it carries `run-ci-tpu`, again on every push; `workflow_dispatch` takes a launcher list and any branch. The workflow runs only in `radixark/miles`, on every trigger: the cluster and the `dev-tpu` / `pr-<number>-tpu` images belong to that repository.

## Cadence coverage

The nightly runs every launcher on `main`. TPU is outside the policy cadences and the release gate.

## Gates

None.

## Stages and executors

No stages. Each launcher runs through the [kueue-jobset](/developer/ci/executors/kueue-jobset) executor.

## Secrets

The cluster's credentials come from GitHub's OIDC token through Workload Identity Federation.

## Results and notifications

Every nightly posts one card to the Miles CI Lark group: a red one naming its failed or timed-out rows (`lark_notify.py tpu-nightly-failure`), or a green one listing the passed rows (`lark_notify.py tpu-nightly-success`).
