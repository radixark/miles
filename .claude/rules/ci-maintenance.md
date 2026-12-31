---
paths:
  - ".github/workflows/**/*.yml"
  - "tests/ci/**/*.py"
  - "docs/developer/ci/**/*.md"
---

# CI Maintenance

## GPU shard runtime budget

When maintaining GPU CI scope or sharding, check regular-cadence `run-ci-image` and nightly selection in each affected stage. Exclude disabled registrations and preserve each cadence's eligibility filter. Apply `auto_partition`, sum the registered `est_time` values in each shard, and target a largest sum of at most two hours for regular-cadence `run-ci-image` and less than two hours for nightly. Do not add environment setup, cleanup, or queue time.

Use `run-ci-image` as the broad PR sizing baseline. It does not admit
`cadence="nightly"` or `cadence="weekly"` registrations; nightly has a larger
scope. Explicit extra labels and `run-ci-all` can exceed this baseline, and a `long` / `ft-long`
file can exceed the target alone.

Try shard counts in ascending multiples of the matching runner pool capacity and choose the first whose largest shard sum meets the budget. Do not set `max-parallel` on Hopper or ROCm shard matrices; let available runners control execution. Preserve hosted empty-shard planning and selected-test coverage. Adding shards cannot shorten an indivisible test file and adds setup cost for each nonempty shard; do not change test coverage merely to meet the runtime target.

## CPU stage runtime budget

CPU stages gate every PR and every CUDA stage, so they carry tighter budgets than GPU stages:

- **`stage-a-cpu` (unlabeled PR):** target at most 5 minutes of `Run tests` per shard (at most 7–8 minutes total wall time including setup), measured from CI run logs rather than summing implicit 1-second estimates.
- **`stage-b-cpu` (regular `run-ci-image` and nightly):** apply `auto_partition` and sum registered `est_time` values per shard, targeting at most 30 minutes per shard.

When a CPU stage exceeds its budget, resolve causes in order: first fix test bugs (real sleeps, unstubbed network timeouts, retry loops), next move heavy domain suites to `stage-b-cpu` with domain labels and calibrate `est_time`, and only expand shard count last because each extra nonempty shard adds runner setup and pytest collection overhead.

## CI documentation structure

`docs/developer/ci/` is split by pipeline phase, with one page per platform and per executor; `07-execution.md` defines the slots those pages answer.

- Phase documents (`00`-`03`, `05`, `07`) own cross-platform rules (or `registered`-platform rules where explicitly scoped) plus summary tables and links. Platform- or executor-specific behavior goes on its page under `platforms/` or `executors/`; existing backend-specific sections kept in `00-stage.md` (CUDA generation dispatch), `01-label.md` (CUDA dispatch labels, single-file runs), and `02-docker-build.md` (Dockerfile recipes, PR image builds) stay linked rather than duplicated.
- A platform or executor page has exactly the sections `07-execution.md` lists, in that order. A difference that fits no section means a slot or a named strategy is missing: add it to `07-execution.md` first, then answer it on the page.
- A mechanism or convention with one user stays on that user's page (slot strategy values in `07-execution.md` excepted). When a second platform or executor adopts it, move it to `07-execution.md` as a named strategy and make both pages reference it.
- Values that code owns (such as per-stage runner labels and defaults) are linked to their code owner instead of copied into prose. The canonical summary tables (`00-stage.md#stage-roster`, `02-docker-build.md#image-selection`) stay the single doc index and link their code owners.
