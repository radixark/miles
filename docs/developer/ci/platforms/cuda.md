---
title: CUDA and CPU
description: How the PR Test workflow tests CUDA GPUs and hosted CPU stages - registration, environment, admission, cadences, gates, and secrets.
---
`pr-test.yml` (`PR Test`) runs the CPU stages and every CUDA stage. This page answers the [platform slots](/developer/ci/07-execution#platform-slots) for it.

## Test unit

[`registered`](/developer/ci/07-execution#test-unit-strategies). CPU tests use `register_cpu_ci`, or the implicit registration of `tests/fast/`; CUDA tests use `register_cuda_ci` with `num_gpus` and `hardware`. [Labels](/developer/ci/01-label#registration-and-scan-scope) specifies both, and [generation dispatch](/developer/ci/00-stage#generation-dispatch) decides which CUDA stage runs a registration.

## Environment

Image family `cuda`; see [image selection](/developer/ci/02-docker-build#image-selection). Each CUDA stage declares its `image_arch` in `tests/ci/hardware.py::CUDA_STAGES`.

CUDA stages start from dependencies baked into `radixark/miles` and install `examples/multi_lora/requirements.txt` before `requirements.txt` through `tests/ci/reconcile_dependencies.py`. Installed CUDA 12/13 cuDNN versions are preserved with uv overrides; images without cuDNN use pip.

Before each install, a dry-run gate rejects replacement of installed GPU runtimes or packages with at least 100 MiB of recorded installed files, including same-version reinstalls — these packages must be updated in the image. The [k8s-workbench](/developer/ci/executors/k8s-workbench) executor skips this reconciliation and uses the packages baked into the image.

CUDA and CPU load the selected SGLang/Megatron-LM sources through `PYTHONPATH` and verify import paths. Hosted CPU stages also install `requirements.txt` and the fully pinned `tests/ci/requirements-ci-cpu.txt`.

## Triggers and admission

A PR event starts jobs only when the PR's base is the default branch or the PR carries a `run-ci*` label. Otherwise `resolve-ci-policy` is skipped, and because every other job needs it, the run starts nothing. A stacked PR therefore runs `PR Test` only while labeled; retargeting a PR to `main` is an `edited` event, which does not start a run. [Labels](/developer/ci/01-label#labels-opt-non-main-prs-into-ci) describes the opt-in label.

## Cadence coverage

`pr-test.yml` carries the nightly and weekly schedules that [policy resolution](/developer/ci/01-label#broad-ci-scopes) maps to cadences and cluster backends, and it is the workflow the release gate calls: `release-branch-cut.yml` calls `pr-test.yml` for CPU and CUDA coverage and passes the prune-exempt `release-vX.Y.Z-ci` image tag recorded in `release-lock.json`. Scheduled, manual, and called release runs retain their existing image preparation.

## Gates

`stage-a-cpu` requires only `resolve-ci-policy`; `stage-b-cpu` additionally waits for every `stage-a-cpu` shard to succeed and is skipped when `resolve-ci-policy` selects no `stage-b-cpu` tests (for example on an unlabeled PR). PR-image build checks (`docker-build-<image_arch>`) require the `stage-a-cpu` success/bypass gate and either selected CUDA tests or `rebuild-ci-image`; image resolution (`resolve-ci-image-<image_arch>`) requires a successful build and selected CUDA tests. Each CUDA stage requires `resolve-ci-image-<image_arch>`, so every CUDA stage depends on both resolvers and on `stage-a-cpu`.

`stage-b-cpu` does not gate that chain and is skipped if `stage-a-cpu` fails, including with `bypass-fastfail` or broad cadences. Resolved nightly, weekly, or release cadence and the `bypass-fastfail` PR label admit the chain after an actual `stage-a-cpu` failure and make each suite continue after a test failure. This fast-fail exception does not itself select GPU tests or bypass policy or Docker/image failure; cadence and labels determine selection. GPU tiers `b` and `c` describe cost/role and can run concurrently after these gates, subject to runner and GPU capacity.

## Stages and executors

| Stages | Executor |
|---|---|
| `stage-a-cpu`, `stage-b-cpu` | [hosted-cpu](/developer/ci/executors/hosted-cpu) |
| the H100 and H200 stages, except the one below | [runner-partition](/developer/ci/executors/runner-partition) |
| `stage-c-8-gpu-h200` | [k8s-workbench](/developer/ci/executors/k8s-workbench), on each test's [cluster backend](/developer/ci/00-stage#cluster-backend) |
| `stage-c-4-gpu-b200`, `stage-c-8-gpu-b200` | [b200-pool](/developer/ci/executors/b200-pool) |

The [stage roster](/developer/ci/00-stage#stage-roster) lists every stage. Each has one matching job in `pr-test.yml`, except the two B200 suites, which share `stage-c-b200` and plan per-file jobs through `_run-ci-b200.yml`.

## Secrets

Each reusable workflow receives only the repository secrets it uses. The CPU test step gets `HF_TOKEN`, the CUDA test step gets `WANDB_API_KEY` and `NEON_DATABASE_URL`, and PR image builds get Docker Hub credentials. See [fork credentials](/developer/ci/07-execution#fork-credentials) for exceptions.

## Results and notifications

CUDA stage runs apply the enforced [metric-history gate](/developer/ci/03-metric-history-gate) when `NEON_DATABASE_URL` is configured (skipped on forks); the baseline is keyed on the executing stage, as [generation dispatch](/developer/ci/00-stage#generation-dispatch) specifies, and on its [cluster backend](/developer/ci/00-stage#cluster-backend). Scheduled nightly and weekly `PR Test` runs on `main` retry once on first-attempt failure and post normal result cards through `ci-lark-notify.yml` unless `CI_STATUS_CARD=off`.
