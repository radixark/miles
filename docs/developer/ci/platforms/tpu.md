---
title: TPU
description: How the TPU workflow smoke-tests the scripts/tpu launchers - what it runs, its image, triggers, nightly, and notifications.
---
`pr-test-tpu.yml` smoke-tests the TPU path. This page answers the [platform slots](/developer/ci/07-execution#platform-slots) for it.

## Test unit

[`launcher`](/developer/ci/07-execution#test-unit-strategies). `pr-test-tpu.yml` is outside the stage inventory: it runs whole `scripts/tpu` launchers rather than registered test files. Each matrix row in `plan`'s timeout map runs one launcher recipe (optionally narrowed to a model or mode such as `+true_on_policy`, `+fp8` or `+ep`): the sglang-torchtpu engine and the torchtitan trainer share one TPU v7x 2x2x1 host and sync weights over ICI.

## Environment

Image family `tpu`; see [image selection](/developer/ci/02-docker-build#image-selection). `pr-test-tpu.yml` selects the rolling `dev-tpu` image, or builds `pr-<number>-tpu` when TPU rows are selected (i.e. `run-ci-tpu` on a PR) and the PR's TPU inputs differ from `HEAD^1` in `docker/image_inputs.py` (rebuilding on each such run, without tag overrides, label-based reuse, or `rebuild-ci-image`). On PRs, `smoke` checks out `pull_request.head.sha` (not the merge commit) over the image's `/root/miles`, while sglang-torchtpu and torchtitan stay baked in the image. [`.github/tpu-ci/README.md`](https://github.com/radixark/miles/blob/main/.github/tpu-ci/README.md) has each trigger's recipe and compile cache.

## Triggers and admission

A PR runs every matrix row only while it carries `run-ci-tpu`, again on every push (other labels do not cancel an in-flight TPU run); `workflow_dispatch` takes a comma-separated row list and any branch. The workflow runs only in `radixark/miles`, on every trigger: the cluster and the TPU images belong to that repository.

## Cadence coverage

The nightly runs every matrix row on `main`. TPU is outside the policy cadences and the release gate.

## Gates

No CPU gate. `smoke` requires `plan` to succeed (fork PRs carrying `run-ci-tpu` fail in `plan`), a non-empty matrix, and `image-build` not to fail when the PR changes TPU image inputs.

## Stages and executors

No stages. Each matrix row runs through the [kueue-jobset](/developer/ci/executors/kueue-jobset) executor.

## Secrets

Cluster credentials come from GitHub's OIDC token through Workload Identity Federation. `image-build` uses `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`, `notify-nightly` uses `LARK_WEBHOOK`, and pods read the optional namespace `hf-token` secret.

## Results and notifications

Every nightly posts one card to the Miles CI Lark group: a red one naming its failed or timed-out rows (`lark_notify.py tpu-nightly-failure`), or a green one listing the passed rows (`lark_notify.py tpu-nightly-success`).
