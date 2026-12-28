---
title: hosted-cpu
description: The executor for CPU stages - GitHub-hosted runners that plan and run a shard in one job.
---
`_run-cpu-ci.yml` runs CPU stages on GitHub-hosted runners. This page answers the [executor slots](/developer/ci/07-execution#executor-slots) for it.

## Planning unit

[`sharded`](/developer/ci/07-execution#planning-strategies), with planning and execution in one job. When `plan_already_resolved` is false, the job runs `--list-only --github-output` before freeing disk space, checking out dependencies, or installing packages, and skips empty shards without environment setup.

## Allocation and queue

GitHub-hosted `ubuntu-latest`; no self-hosted runner and no queue of its own.

## Launch and time budget

The shard runs directly on the hosted runner. The job frees preinstalled runner toolchains only when root free space is below 40 GB. The `run-cpu` job timeout in `_run-cpu-ci.yml` covers checkout, dependency setup, and the shard's `pytest` run.

## Trust boundary

No executor-specific rule; [fork credentials](/developer/ci/07-execution#fork-credentials) applies.

## Single-file runs

`/rerun-test` on a CPU registration uses bounded `pytest` in the hosted bare environment; see [Manage CI from PR comments](/developer/ci/01-label#manage-ci-from-pr-comments).

## Operations

None.
