---
title: Execution
description: The contract every CI platform and executor follows, the slots where they may differ, and how to add a platform.
---
Miles CI is one pipeline that several hardware platforms run. This page owns the part of the pipeline after selection: what a platform and an executor must do, and the fixed set of slots in which they are allowed to differ.

- A **platform** is one top-level PR workflow and the hardware backend it tests. It decides what is tested, in which environment, when, and for whom. Each has a page under [Platforms](#pages).
- An **executor** is one way of turning a selected stage into running jobs: how it plans jobs, gets machines, and launches. A platform uses one or more executors, and an executor can serve more than one platform. Each has a page under [Executors](#pages).

Rules that hold across platforms (or across [`registered`](#test-unit-strategies) platforms where noted) live in the phase documents below. A platform or executor page answers its slots and nothing else.

## Pipeline phases

| Phase | What it decides | Owner |
|---|---|---|
| Trigger and policy | cadence, label scope, fast-fail | [Labels](/developer/ci/01-label) |
| Registration | which files are tests, and what they declare | [Labels](/developer/ci/01-label#registration-and-scan-scope) |
| Stage selection | which stages run, sharding, generation dispatch | [Stage](/developer/ci/00-stage) |
| Image | which image a GPU job runs in, and when it is built | [Docker build](/developer/ci/02-docker-build) |
| Execution | planning, dependencies, launch, credentials | this page |
| Results | metric history and the regression gate | [Metric history & regression gate](/developer/ci/03-metric-history-gate) |
| Commands | PR-comment commands and who may run them | [Labels](/developer/ci/01-label#manage-ci-from-pr-comments), [Command Identity](/developer/ci/05-command-identity) |

## Execution contract

Reusable sharded GPU workflows (`_run-ci.yml`, `_run-ci-k8s.yml`, `_run-ci-rocm.yml`) own planning, checkout, environment setup, and test execution; callers supply `execute_command`, `ref`, `runs_on`, and `container_image` (plus `num_gpus` for ROCm and `_run-ci-k8s.yml`, whose callers that skip its planning also pass `cluster_backend`). Per-file workflows (`_run-ci-b200.yml`) instead take policy inputs and generate per-file commands and `runs_on`. Planning uses only Python's standard library and runs before GPU container startup or dependency installation.

### Cluster backends

An executor runs one or more [cluster backends](/developer/ci/00-stage#cluster-backend); `tests/ci/hardware.py` records which. An executor that runs only Ray runs it in the job's own container. An executor that runs both starts, for each job, the backend that job's plan names for its shard's tests, so the backend it starts and the tests it runs cannot disagree; a caller that skips the planning passes that backend as `cluster_backend`. Its page states, in **Launch and time budget**, what each backend changes.

### Planning strategies

An executor names one of these in its **Planning unit** slot.

- **`sharded`.** The suite job runs its exact `--list-only` command on `ubuntu-latest`, including cadence, labels, disabled tests, partition arguments, and (for CUDA) generation dispatch, and publishes `has_tests` (and, for CUDA, the shard's `cluster_backend`) via `--github-output`. For GPU executors, only a successful plan with `has_tests=true` allocates a GPU runner, which checks out the planned commit; empty suites and shards skip GPU execution. Hosted CPU runs planning and execution in one job and skips environment setup on empty shards. Planning errors fail the workflow. Shards are balanced as described under [Sharding](/developer/ci/00-stage#sharding).
- **`per-file`.** The executor plans one job per selected test file. Its page specifies batching and limits.
- **`per-launcher`.** The executor plans one job per matrix row (a launcher, optionally with model or mode flags) of a [`launcher`](#test-unit-strategies) platform.

Single-file callers (`/rerun-test`, ROCm's `changed-rocm-file`, and B200 batches) pass `plan_already_resolved: true` to skip hosted planning (the `plan` job on GPU workflows, or the `plan` step on [hosted-cpu](/developer/ci/executors/hosted-cpu)); `/rerun-test` uses its trusted resolver, which requires one enabled registration at the exact requested SHA.

### Dependency refs

On [`registered`](#test-unit-strategies) platforms (CUDA/CPU and ROCm), dependency refs resolve in this order: explicit dispatch input or PR-body directive, committed `release-lock.json`, then the moving `sglang-miles` / `miles-main` branch heads. A called release run therefore checks out its requested Miles `ref` and consumes the lockfile on that ref unless an explicit override exists.

During dependency setup, those platforms use the selected checkouts and install `radix_transfer_plugins` editable with `--no-deps` ([k8s-workbench](/developer/ci/executors/k8s-workbench) stages the selected checkouts but skips this reinstall and uses the packages baked into the CI image). How SGLang and Megatron-LM are loaded differs by platform and is answered in its **Environment** slot. `launcher` platforms such as [TPU](/developer/ci/platforms/tpu) bake their engine and trainer in the image and do not use this resolver.

### Fork credentials

On [`registered`](#test-unit-strategies) platforms, PR runs test the merge commit ([TPU](/developer/ci/platforms/tpu) `smoke` jobs instead test `pull_request.head.sha` and fail closed on forks). GitHub withholds repository secrets from fork `pull_request` runs; the execution jobs of fork-head single-file reruns also withhold repository credentials (see [command identity](/developer/ci/05-command-identity)), while executor-held credentials and cluster access live in each executor's **Trust boundary** slot.

## Platform slots

A platform page has exactly these sections, in this order.

| Slot | Question it answers | Contract it refines |
|---|---|---|
| Test unit | What is one test, and how does it enter CI? | [Test-unit strategies](#test-unit-strategies) |
| Environment | Which image family, how are SGLang and Megatron-LM loaded, which caches are needed? | [Docker build](/developer/ci/02-docker-build), [Dependency refs](#dependency-refs) |
| Triggers and admission | Which events start the workflow, in which repository, for which PRs? | [Workflow events](/developer/ci/01-label#workflow-events) |
| Cadence coverage | Which cadences run this platform, from which schedule, and is it part of the release gate? | [Cadence eligibility](/developer/ci/01-label#cadence-eligibility) |
| Gates | What must succeed before its jobs start? | [`bypass-fastfail`](/developer/ci/01-label#bypass-fastfail-opt-out-of-fast-fail) |
| Stages and executors | Which stages or launchers it runs, and through which executors? | [Stage roster](/developer/ci/00-stage#stage-roster) |
| Secrets | Which credentials its jobs receive, and how? | [Fork credentials](#fork-credentials) |
| Results and notifications | Which gates and notifications apply to its runs? | [Metric history & regression gate](/developer/ci/03-metric-history-gate) |

### Test-unit strategies

- **`registered`.** A test file declares itself with `register_<backend>_ci(...)` (or implicit registration under `tests/fast/`); stage runs execute through `tests/ci/run_suite.py` (CPU `/rerun-test` runs bounded `pytest`). Policy, registration, and stage-based execution apply; PR GPU stage selection, generation dispatch, and the metric gate apply to the backends that implement them (see each phase doc and platform page).
- **`launcher`.** The platform runs whole launch scripts (or parameterized launcher rows) instead of registered test files. It is outside the stage inventory: policy cadences, stage selection, and sharding do not apply, and the platform page lists what it runs and when.

A platform may use both, and moving from `launcher` to `registered` adds roster rows without changing the page structure.

## Executor slots

An executor page has exactly these sections, in this order.

| Slot | Question it answers | Contract it refines |
|---|---|---|
| Planning unit | Which [planning strategy](#planning-strategies), with which limits? | [Planning strategies](#planning-strategies) |
| Allocation and queue | How does a job get its machine and GPUs, and what orders competing jobs? | [Stage roster](/developer/ci/00-stage#stage-roster) |
| Launch and time budget | Where does the test command run, and what counts against its timeout? | [Execution contract](#execution-contract) |
| Trust boundary | Which runs may reach these machines, and with which credentials? | [Fork credentials](#fork-credentials) |
| Single-file runs | How does `/rerun-test` use this executor? | [Manage CI from PR comments](/developer/ci/01-label#manage-ci-from-pr-comments) |
| Operations | Where is the host or cluster runbook, and which quirks belong only to this executor? | — |

## Pages

| Platform | Workflow | Executors |
|---|---|---|
| [CUDA and CPU](/developer/ci/platforms/cuda) | `pr-test.yml` | [hosted-cpu](/developer/ci/executors/hosted-cpu), [runner-partition](/developer/ci/executors/runner-partition), [k8s-workbench](/developer/ci/executors/k8s-workbench), [b200-pool](/developer/ci/executors/b200-pool) |
| [ROCm](/developer/ci/platforms/rocm) | `pr-test-rocm.yml` | [spur](/developer/ci/executors/spur) |
| [TPU](/developer/ci/platforms/tpu) | `pr-test-tpu.yml` | [kueue-jobset](/developer/ci/executors/kueue-jobset) |

## Adding a platform

1. Choose the [test-unit strategy](#test-unit-strategies). A `registered` platform adds a `register_<backend>_ci` function and its stages; a `launcher` platform adds its launch scripts.
2. Add `platforms/<name>.md` with the eight platform slots, and bind the platform's top-level workflow to it (and to `00-stage.md` / `01-label.md` for a `registered` platform) with `# doc-dev:` lines.
3. For a `registered` platform, add one [roster](/developer/ci/00-stage#stage-roster) row per stage.
4. Add the image family to the [image-name table](/developer/ci/02-docker-build#image-selection) and its Dockerfile to [Dockerfiles](/developer/ci/02-docker-build#dockerfiles).
5. Reuse an executor when the way jobs get machines and launch is the same; link its page from **Stages and executors**. Add `executors/<name>.md` with the six executor slots only when that mechanism is new.
6. Add both pages to the `CI` group in `docs/docs.json`, and the platform to [Pages](#pages).

When a difference fits no slot, the contract is missing a slot or a named strategy. Add it here first, then answer it on the page; [CI Maintenance](https://github.com/radixark/miles/blob/main/.claude/rules/ci-maintenance.md) has the rules these pages follow.
