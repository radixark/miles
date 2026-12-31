---
title: ROCm
description: How the PR Test (ROCm) workflow tests AMD MI350 GPUs - registration, environment, admission, cadences, changed-file jobs, and secrets.
---
`pr-test-rocm.yml` (`PR Test (ROCm)`) runs the MI350 stages. This page answers the [platform slots](/developer/ci/07-execution#platform-slots) for it.

## Test unit

[`registered`](/developer/ci/07-execution#test-unit-strategies). Tests opt in through `register_rocm_ci`; CUDA registrations do not select ROCm tests. Hardware-specific layouts belong in separate `test_amd_<name>.py` files.

## Environment

Image family `rocm`; see [image selection](/developer/ci/02-docker-build#image-selection) and [ROCm PR images](/developer/ci/02-docker-build#rocm-pr-images).

ROCm installs the selected SGLang and Megatron-LM checkouts editable with `--no-deps` and prepares SGLang's pinned Rust toolchain.

## Triggers and admission

`pr-test-rocm.yml` runs only in `radixark/miles`, whose MI350 runners it uses: `resolve-ci-policy`, which every other job needs, requires that repository.

## Cadence coverage

- **No schedule for now.** `pr-test-rocm.yml` has no cron, so Spur's two runners stay with PRs. The external nightly below runs the nightly scope every day. The ROCm registrations labelled only `long` are `cadence="nightly"`, so the suites run them only on a PR or manual dispatch labelled `run-cadence-weekly`, or `run-cadence-nightly` plus either `run-ci-long` or `run-ci-all`, which runs the full weekly-sized scope. One file runs alone with `/rerun-test <file> --hw rocm`, or as a [changed-file job](#stages-and-executors) on a PR labelled `run-ci-amd` and `run-ci-long`. Restore the cron when Spur gains runners or the external nightly stops covering that scope.
- **External nightly.** SGLang's [ROCm 10 nightly](https://github.com/sgl-project/sglang/blob/main/.github/workflows/nightly-test-amd-miles-rocm10.yml) runs the same MI350 suites with `--cadence nightly`, still under their former `nightly-` names, which `run_suite.py` maps to them until that workflow moves, on its own MI35X runners and the newest Miles image.
- **Release.** ROCm is outside the `release-ci` gate.

## Gates

Every stage depends on both resolvers (`resolve-ci-policy` and `resolve-ci-image`). There are no CPU jobs and no CPU cross-stage gate, so [`bypass-fastfail`](/developer/ci/01-label#bypass-fastfail-opt-out-of-fast-fail) changes only within-stage behavior.

## Stages and executors

`pr-test-rocm.yml` runs the three MI350 stages of the [stage roster](/developer/ci/00-stage#stage-roster) through the [spur](/developer/ci/executors/spur) executor (`_run-ci-rocm.yml`).

**Changed-file jobs.** PRs with `run-ci-amd`, `run-ci-all`, or a `run-cadence-*` label also run eligible changed ROCm files not covered by the selected suites, using the [single-file plan](/developer/ci/01-label#manage-ci-from-pr-comments), which ignores the test's cadence. `long` and `ft-long` require explicit `run-ci-long` and `run-ci-ft-long` labels. The planner reports skips and, if more than four files are eligible, lists them without launching file jobs. They use the suite's resolved image and share the ROCm `/rerun-test` queue. Without a usable diff, only suite selection applies.

## Secrets

ROCm explicitly passes `AMD_WANDB_API_KEY` and `AMD_NEON_DATABASE_URL`. The workflow maps the former to `WANDB_API_KEY` for W&B, and Spur forwards both into the container.

## Results and notifications

ROCm stage runs apply the [metric-history gate](/developer/ci/03-metric-history-gate) in shadow mode (`enforce=False`: regressions and store errors do not fail the job). Only PRs and manual dispatches with a `run-cadence-*` label write the ROCm [metric baseline](/developer/ci/03-metric-history-gate#rollout).
