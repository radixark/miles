---
title: spur
description: The executor for MI350 stages - jobs submitted from a login node to the Spur scheduler on two 8-GPU MI355X nodes.
---
`_run-ci-rocm.yml` runs a stage as a Spur job. This page answers the [executor slots](/developer/ci/07-execution#executor-slots) for it.

## Planning unit

[`sharded`](/developer/ci/07-execution#planning-strategies).

## Allocation and queue

Jobs are accepted by the Spur login-node runners matching `runs_on` (set on each sharded stage job in `pr-test-rocm.yml`, matching `tests/ci/rocm.py::ROCM_STAGES`, which single-file planners read). `num_gpus` sets each Spur job's allocation on Miles' two 8-GPU MI355X nodes. A 1-, 2-, or 4-GPU job sees only its allocated GPUs and can share a node; an 8-GPU job reserves the whole node. Login-node runner processes limit concurrency.

## Launch and time budget

The runner on the login node submits the job through the launcher under `.github/workflows/scripts/spur/`, and the test command runs inside the container Spur starts. `_run-ci-rocm.yml`'s `timeout_minutes` covers Slurm queueing, setup, execution, and cleanup (the run step caps below the job timeout so the cancel step still runs), and `launch.sh` enforces its own cluster `TIME_LIMIT`.

## Trust boundary

[Fork credentials](/developer/ci/07-execution#fork-credentials) applies to repository secrets, while `HF_TOKEN` and the Docker Hub login come from the login runner's `.env`. `_run-ci-rocm.yml`'s `withhold_runner_secrets` input unsets `HF_TOKEN`, `WANDB_API_KEY`, and `AMD_NEON_DATABASE_URL` before launch as a credential boundary for `/rerun-test` (whose launcher comes from `main`; see [Command Identity](/developer/ci/05-command-identity)); `changed-rocm-file` also passes it on fork PRs, though on `pull_request` runs `_run-ci-rocm.yml` checks out the launcher scripts from the PR merge commit.

## Single-file runs

`/rerun-test <file> --hw rocm` runs the file through this executor, one at a time in a repository-wide queue; [Manage CI from PR comments](/developer/ci/01-label#manage-ci-from-pr-comments) specifies the selector, image, credentials, and time budget.

## Operations

The launcher scripts are in `.github/workflows/scripts/spur/`.
