---
title: Stage
description: How CI stages are defined, how a test's suite maps to a stage, the stage roster, and how stages are selected and sharded.
---
A *stage* is one CI job in a Miles CI workflow. A *suite* is the `suite=` value a test declares in `register_*_ci(...)`. Stage names and suite names are the same set, mapped **1:1**: without a CUDA [generation dispatch](#generation-dispatch) override, a test runs in its home stage whose name equals its `suite`.

This page owns the stage inventory and stage selection. What happens before selection is in [Labels](/developer/ci/01-label), and how a selected stage becomes running jobs is in [Execution](/developer/ci/07-execution), which also links each platform's and executor's page.

## Suite → stage mapping

The canonical suite list is `CI_SUITES` in `tests/ci/run_suite.py`, grouped by registration backend. Cadence does not change this inventory: regular, nightly, weekly, and release runs use the same stages. Every suite has one matching job in its [platform's](/developer/ci/07-execution#pages) workflow (except the two B200 suites, which share `stage-c-b200` in `pr-test.yml` and plan per-file jobs through `_run-ci-b200.yml`). A test picks its home stage by `suite=`; the stage job runs `run_suite.py --suite <name>`, which collects the tests resolved to that stage (home tests unless dispatch sends them elsewhere, plus any redirected in by [generation dispatch](#generation-dispatch)).

The mapping is kept in sync by hand on both sides:
- A `suite=` with no matching job never runs.
- A stage job whose suite no test uses runs zero tests and exits 0 (intended during incremental migration).

Stage names follow `stage-<tier>-<gpus>-<hw>` (or `stage-<tier>-<hw>` for CPU, e.g. `stage-a-cpu`): `tier ∈ {a, b, c}` classifies cost/role, `gpus` is the stage capacity (an executor that allocates per test uses each test's `num_gpus` instead), and `hw` is the hardware class in the roster below. A stage name says nothing about the cluster backend; the run decides it, as [Cluster backend](#cluster-backend) specifies.

## Stage roster

Every stage, the platform whose workflow runs it, and the executor that launches it. Runner labels live in `tests/ci/hardware.py::CUDA_STAGES` and `tests/ci/rocm.py::ROCM_STAGES` (matched by the sharded jobs in `pr-test.yml` and `pr-test-rocm.yml`, with B200 per-file labels built from `required_gpus` in `tests/ci/b200_plan.py`); what a stage waits for is in its platform's **Gates** section.

| Stage / suite | Hardware | Platform | Executor | Shards |
|---|---|---|---|---|
| `stage-a-cpu` | GitHub-hosted CPU | [CUDA and CPU](/developer/ci/platforms/cuda) | [hosted-cpu](/developer/ci/executors/hosted-cpu) | 4 |
| `stage-b-cpu` | GitHub-hosted CPU | [CUDA and CPU](/developer/ci/platforms/cuda) | [hosted-cpu](/developer/ci/executors/hosted-cpu) | 4 |
| `stage-b-2-gpu-h200` | 2× H200 | [CUDA and CPU](/developer/ci/platforms/cuda) | [runner-partition](/developer/ci/executors/runner-partition) | 2 |
| `stage-c-2-gpu-h200` | 2× H200 | [CUDA and CPU](/developer/ci/platforms/cuda) | [runner-partition](/developer/ci/executors/runner-partition) | 4 |
| `stage-c-4-gpu-h200` | 4× H200 | [CUDA and CPU](/developer/ci/platforms/cuda) | [runner-partition](/developer/ci/executors/runner-partition) | 9 |
| `stage-c-8-gpu-h100` | 8× H100 | [CUDA and CPU](/developer/ci/platforms/cuda) | [runner-partition](/developer/ci/executors/runner-partition) | 2 regular / 3 otherwise |
| `stage-c-8-gpu-h200` | 8× H200, one Kubernetes node | [CUDA and CPU](/developer/ci/platforms/cuda) | [k8s-workbench](/developer/ci/executors/k8s-workbench) | 4 regular / 6 otherwise |
| `stage-c-8-gpu-b200` | B200 pool | [CUDA and CPU](/developer/ci/platforms/cuda) | [b200-pool](/developer/ci/executors/b200-pool) | one job per file |
| `stage-c-4-gpu-b200` | same B200 pool | [CUDA and CPU](/developer/ci/platforms/cuda) | [b200-pool](/developer/ci/executors/b200-pool) | one job per file |
| `stage-c-2-gpu-mi350` | 2× MI355X | [ROCm](/developer/ci/platforms/rocm) | [spur](/developer/ci/executors/spur) | 2 regular / 4 otherwise |
| `stage-c-4-gpu-mi350` | 4× MI355X | [ROCm](/developer/ci/platforms/rocm) | [spur](/developer/ci/executors/spur) | 4 regular / 6 otherwise |
| `stage-c-8-gpu-mi350` | 8× MI355X | [ROCm](/developer/ci/platforms/rocm) | [spur](/developer/ci/executors/spur) | 4 |

A platform whose [test unit](/developer/ci/07-execution#test-unit-strategies) is `launcher` has no stages and does not appear here.

## PR GPU stage selection

Before runner allocation, PR GPU stages are filtered by `runnable ∩ affected`: `runnable` reuses cadence/label selection, while `affected` maps changed registered tests to their suites. Known non-GPU paths affect none; unknown, missing, or malformed diffs affect all. `run-cadence-*`, `run-ci-all`, and `run-ci-image` add their runnable stages; `bypass-fastfail` does not. This path-based filter does not apply to CPU stages or scheduled/manual runs.

## Cluster backend

Three facts decide whether a CUDA stage runs a test on Ray or Kubernetes, each owned in one place:

| Fact | Owner |
|---|---|
| backends a stage can run | its executor, `tests/ci/hardware.py::CudaStage.executor`: [k8s-workbench](/developer/ci/executors/k8s-workbench) runs both; every other executor runs Ray |
| backends a test supports | `register_cuda_ci(cluster_backends=[...])`, every backend when omitted |
| the backends the run asks for | `tests/ci/ci_policy.py::resolve_policy`: each one a [`run-on-<backend>` label](/developer/ci/01-label#cluster-backend-labels) names, Kubernetes (`tests/ci/hardware.py::DEFAULT_CLUSTER_BACKEND`) when none does |

What follows from them:

- **Test backend.** A stage runs each test on every backend the run asks for that both its executor and the test can run, and when there is none, on one backend the two share (`tests/ci/hardware.py::CudaStage.run_backends`). A run that asks for both backends thus runs a test that supports both once on each. Every stage except `stage-c-8-gpu-h200` can run only Ray, so it runs Ray in every run.
- **No backend skip.** The request never leaves a test out, for any cadence: a Ray-only test runs on Ray in a run that asks for Kubernetes, and a Kubernetes-only test runs on Kubernetes in a run that asks for Ray. A test runs nowhere only when a [dispatch label](/developer/ci/01-label#dispatch-labels-which-gpu-generation-runs-the-selection) moves it to a stage it shares no backend with.
- **One backend per job.** A job runs one backend, so a stage whose tests run on two keeps them in separate shards, as [Sharding](#sharding) specifies.
- **Other entry points.** [PR GPU stage selection](#pr-gpu-stage-selection) does not depend on the backends the run asks for, which no longer change the tests a stage runs; `/rerun-test` has its own single-file backend rule and `--cluster-backend` selector in [Manage CI from PR comments](/developer/ci/01-label#manage-ci-from-pr-comments).
- **Metric history.** The two backends' numbers stay apart in the [metric history](/developer/ci/03-metric-history-gate): a test that runs on Kubernetes in `stage-c-8-gpu-h200` records under the suite `stage-c-8-gpu-h200-k8s`, the name that stage had before the backend left its name.

## Sharding

A stage with a `partition_id` matrix splits its tests across N shards; `run_suite.py` balances the shards by each test's `est_time`. Each shard is an independent job instance running the same `execute_command` with a different `--auto-partition-id`.

No shard mixes [cluster backends](#cluster-backend). When a stage's tests run on two, each backend gets one shard, each further shard goes to the backend whose shards are longest on average, and `est_time` balances each backend's tests across its own shards (`tests/ci/run_suite.py::backend_partition`). The shard's plan names its backend.

Shard sizing and concurrency policy live in [CI Maintenance](https://github.com/radixark/miles/blob/main/.claude/rules/ci-maintenance.md).

## Generation dispatch

`tests/ci/hardware.py::CUDA_STAGES` is the single source of truth for the CUDA taxonomy: each stage's GPU generation, GPU count, runner labels, and executor. `CI_SUITES` and the default `/rerun-test` runner map derive from it. B200 builds each job's runner labels from the registration's `required_gpus` (`num_gpus`, defaulting to the home suite's GPU count; `tests/ci/b200_plan.py`, `tests/ci/file_run.py`); a stage's `--suite` still names its generation.

A test normally runs at its home stage. A [dispatch label](/developer/ci/01-label) can send it to another generation instead, in which case the destination is the smallest stage on that generation with enough GPUs — a test declares its own GPU budget through `ray start --num-gpus` / `torchrun --nproc-per-node` rather than reading the devices it can see, so a wider stage simply leaves the surplus idle. Blackwell dispatch sends 2/4-GPU registrations to `stage-c-4-gpu-b200` and 8-GPU registrations to `stage-c-8-gpu-b200`.

Without a dispatch label nothing leaves its home stage, so scheduled and called runs are unaffected. Whatever stage actually executes a run is also the stage its performance baseline is keyed on, keeping the generations' numbers apart.

## Assumptions

- Suite-to-stage mappings are maintained manually across `run_suite.py`, each platform's workflow, and any external workflow its platform page names.
- `est_time` controls shard balancing, CPU [registration eligibility](/developer/ci/01-label#registration-and-scan-scope), and timeouts for per-file runs.
