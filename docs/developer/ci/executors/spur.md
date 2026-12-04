---
title: spur
description: The executor for MI350 stages - jobs submitted from a login node to the Spur scheduler on two 8-GPU MI355X nodes.
---
`_run-ci-rocm.yml` runs a stage as a Spur job. This page answers the [executor slots](/developer/ci/07-execution#executor-slots) for it.

## Planning unit

[`sharded`](/developer/ci/07-execution#planning-strategies).

## Allocation and queue

Jobs are accepted by the `["linux-miles-mi35x-spur"]` runners (`tests/ci/rocm.py::ROCM_STAGES`). `num_gpus` sets each Spur job's allocation on Miles' two 8-GPU MI355X nodes. A 1-, 2-, or 4-GPU job sees only its allocated GPUs and can share a node; an 8-GPU job reserves the whole node. Login-node runner processes limit concurrency.

## Launch and time budget

The runner on the login node submits the job through the launcher under `.github/workflows/scripts/spur/`, and the test command runs inside the container Spur starts.

## Trust boundary

No executor-specific rule; [fork credentials](/developer/ci/07-execution#fork-credentials) applies.

## Single-file runs

`/rerun-test <file> --hw rocm` runs the file through this executor, one at a time in a repository-wide queue; [Manage CI from PR comments](/developer/ci/01-label#manage-ci-from-pr-comments) specifies the selector, image, credentials, and time budget.

## Operations

The launcher scripts are in `.github/workflows/scripts/spur/`.
