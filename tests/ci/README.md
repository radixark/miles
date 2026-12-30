# Doc about CI

## Configure GitHub secrets

https://github.com/radixark/miles/settings/secrets/actions

* `WANDB_API_KEY`: get from https://wandb.ai/authorize

## Setup new GitHub runners

### Step 0: Prepare `/data/miles_ci`

The miles CI workflow bind-mounts the `jit`, `dumps`, `models`, `datasets` and
`hf_cache` subdirectories of `/data/miles_ci` from the host into every job
container, never `/data/miles_ci` itself: the runners of a host share it, and a
job must not read another runner's work directory.
`models` also holds the `<model>_torch_dist` checkpoints that
`convert_checkpoint` writes by default, so a host converts each model once and
every later job on it reuses the result.
`jit` holds the Triton, Inductor, FlashInfer, CuTe and CUDA cache
roots configured by `_run-ci.yml`. Reuse and invalidation follow each library's
cache keys. DeepGEMM stays under `/tmp/deep_gemm` so its PID-based directories
cannot collide across job containers. TileLang stays
under `/tmp/tilelang_cache` in each job: its 0.1.14 cache key omits the headers
patched by our image. Remove unused host caches only while the host has no
running jobs; later jobs rebuild missing entries.
Every CI host must provide `/data/miles_ci` either as a real directory on its
biggest disk or as a symlink to wherever the big disk is.
[`setup-ci-host`](../../.claude/skills/setup-ci-host/) automates this:

```shell
cd /root/miles/.claude/skills/setup-ci-host
./setup-host.sh
```

The script probes mounts with `df`, picks the biggest non-system mount, and
ensures `/data/miles_ci` resolves there (real dir if `/data` is biggest;
symlink otherwise). Idempotent.

### Step 0.5: Install the job-start hook

`docker-compose.yml` runs `remove-foreign-checkouts.sh` before every job: a job
container mounts its runner's whole work directory, so the checkouts that other
repositories' jobs left there must go first.

```shell
sudo install -d /data/miles_ci/runner-hooks
sudo install -m 755 tests/ci/github_runner/remove-foreign-checkouts.sh /data/miles_ci/runner-hooks/
```

### Step 0.6: Install the job-container docker hook

`docker-compose.yml` puts `job-container-docker/docker` first in the runner's
`PATH`: it drops the host docker socket the runner would otherwise mount into
every job container.

```shell
sudo install -D -m 755 tests/ci/github_runner/job-container-docker/docker \
  /data/miles_ci/runner-hooks/job-container-docker/docker
```

### Step 1: Env

Write `.env` mimicking `.env.example`.
The token can be found at https://github.com/radixark/miles/settings/actions/runners/new?arch=x64&os=linux.

WARN: The `GITHUB_RUNNER_TOKEN` changes after a while.

> Steps 1-3 cover the `docker-compose` flow. For hosts that use the
> `gh-runner` image flow instead, see [`manage-gh-runners`](../../.claude/skills/manage-gh-runners/).

### Step 2: Prepare `/home/runner/externals`

```shell
docker run --rm -it --privileged --pid=host -v /:/host_root ubuntu /bin/bash -c 'rm -rf /host_root/home/runner/externals && mkdir -p /host_root/home/runner/externals && chmod -R 777 /host_root/home/runner/externals'
docker run -d --name temp-runner ghcr.io/actions/actions-runner:2.334.0 tail -f /dev/null
docker cp temp-runner:/home/runner/externals/. /home/runner/externals
docker rm -f temp-runner
ls -alh /home/runner/externals
```

### Step 3: Run

```shell
cd /root/miles/tests/ci/github_runner
docker compose up -d
```

The base `docker-compose.yml` defines a template `runner` service; the per-host
concrete runner services (e.g. `<host>-0`, `<host>-1`) live in
`docker-compose.override.yml`. The base service is set to `replicas: 1` so a
stray `docker compose up` without the override never silently spins up many
runners.

## GPU partitioning convention

GPU exposure to inner CI job containers happens in two layers:

* **Driver layer**: the workflow `.github/workflows/_run-ci.yml` keeps
  `--gpus all` in `container.options`, so every job's inner container sees
  every physical GPU on the host via `nvidia-smi -L`. Removing `--gpus all`
  would make `nvidia-container-runtime` default to `NVIDIA_VISIBLE_DEVICES=void`
  and produce a zero-GPU container, so this flag is intentional.

* **CUDA layer**: each runner container sets `CUDA_VISIBLE_DEVICES` in its
  compose `environment:` block. `_run-ci.yml`'s `container.options` includes
  a bare `--env CUDA_VISIBLE_DEVICES` flag that propagates that env into the
  inner job container. miles tests respect CVD (e.g. `miles/ray/train_actor.py`,
  `miles/backends/sglang_utils/sglang_engine.py`), so CUDA-level partitioning
  is sufficient.

Host conventions:

* **Fixed partitions**: each runner on a shared host pins a contiguous slice
  that no other runner on the host uses, and the slices cover the host, e.g.
  `0,1,2,3` + `4,5,6,7`, or `0,1,2,3` + `4,5` + `6,7` on an 8-GPU host. The
  runner's `<N>gpu` label equals its slice size. Compose hosts set CVD in
  `docker-compose.override.yml`; `gh-runner` hosts set it with
  [`manage-gh-runners`](../../.claude/skills/manage-gh-runners/).
* **Whole-host runners** leave CVD unset so jobs see every GPU. The bare
  `--env CUDA_VISIBLE_DEVICES` forwards the "unset" state, and CUDA defaults
  to seeing every visible device.
* **b200-oma** (20 logical runners on one 8-GPU host): for each count `n` from 1 to 8,
  `floor(8/n)` runners carry the corresponding `<n>gpu` label. These are admission slots, not fixed
  device partitions. Every CUDA registration declares `num_gpus`; the B200 plan
  creates one job per selected file with that budget. The job-start hook assigns
  any available GPU set and writes `CUDA_VISIBLE_DEVICES` through `GITHUB_ENV`
  before test steps run. Driver-level visibility remains host-wide.
  The repository-wide `b200-oma` workflow queue keeps one PR's finite job set
  ahead of the next PR; B200 file reruns use the same queue. Within a run, mixes
  such as `4+2+1+1` and noncontiguous free sets can execute concurrently.

* **Runner sets sharing GPUs**: a host may also serve a second runner set, for
  example for another repository, with the same labels and partitions. Runners
  pinned to overlapping devices take per-device locks at job start and hold
  them until `Runner.Worker` exits: on `gh-runner` hosts through
  `github_runner/gpu-job-lock.sh` (see
  [`manage-gh-runners`](../../.claude/skills/manage-gh-runners/)); on b200-oma
  the second set's names add a suffix (`b200-oma-<n>gpu-<i>-<suffix>`) and lease
  from the same `/data/miles_ci/b200-gpu-leases` pool. A `gh-runner` runner
  created before the lock does not take it: `remove` + `add` every runner on the
  host before adding the second set. Other compose hosts (fixed CVD in
  `docker-compose.override.yml`) take no lock and serve one runner set only.

This README does not track which runners live on which host. Query the live
registrations and labels with
`gh api --paginate repos/radixark/miles/actions/runners --jq '.runners[] | {name,status,labels:[.labels[].name]}'`,
and a host's partition with `docker exec <runner> printenv CUDA_VISIBLE_DEVICES`
(or `manage-runners.sh list` on a `gh-runner` host).

### Rolling out the B200 allocator

`github_runner/docker-compose.b200.yml` supplies enough slots for every supported
count so waiting large jobs cannot consume the smaller jobs' runner slots. Large plans run in sequential batches with at most 23 hours of summed
file-timeout and setup/cleanup budgets. Each job receives that batch budget so
GPU admission waiting cannot consume its own execution allowance. This stays
below the 24-hour GitHub token lifetime and 5-day self-hosted job limit. Within
a batch, the matrix has no `max-parallel` cap; device locks govern admission.
Each job keeps its GPU locks through `Runner.Worker` exit and container cleanup.
A shared host lock for smaller jobs and an exclusive one for whole-node jobs also
exclude old whole-node workflow revisions during rollout.

Allocation metadata in `/data/miles_ci/b200-gpu-leases` records each runner's
assigned devices. The hook checks daemon-owned job containers before reusing
cards: a surviving container after worker death retains its devices, even when
its file locks disappear. A container without a lease fails admission; a runner
with its own previous job container also fails. Inspect and clean up abandoned
containers before retrying; do not delete lease records to free GPUs.

Drain running jobs before replacing an existing hook or recreating runners.
Back up the host-local Compose override, hooks, and `.env`. From
`tests/ci/github_runner`, install the hooks and use a fresh repository runner
registration token in `.env`:

```shell
sudo install -d /data/miles_ci/runner-hooks
sudo install -m 755 remove-foreign-checkouts.sh /data/miles_ci/runner-hooks/
sudo install -m 755 b200-job-start.sh /data/miles_ci/runner-hooks/
sudo install -m 644 b200_job_lock.py /data/miles_ci/runner-hooks/
docker compose --env-file .env -f docker-compose.b200.yml config --quiet
docker compose --env-file .env -f docker-compose.b200.yml up -d
```

Use the same explicit `-f` configuration for later runner operations. Every
runner needs its own work directory and the hook. Job containers must retain
private PID and network namespaces: cleanup kills Ray processes and tests reuse
service ports. `_run-ci.yml` checks the exact CUDA-visible GPU count; `nvidia-smi`
alone cannot verify a CUDA allocation. The hook's `GITHUB_ENV` value overrides
the runner's default CVD for job steps and their child processes.

Validate mixed `4+2+1+1` execution, reuse of noncontiguous free cards, whole-node
exclusion, normal cancellation, and forced worker exit with a surviving CUDA
container. GitHub executes job-start hooks with `always()`, so cancelling a
waiting job can take the runner's five-minute cancellation grace period. A
waiting job creates no test container; its holder exits with the worker.

## /data/miles_ci path identity rule

`docker-compose.yml` mounts `/data/miles_ci:/data/miles_ci` — the SAME path on
both sides of the colon. This is mandatory: the runner process spawns sibling
job containers through the mounted `/var/run/docker.sock`, and the runner's
in-container `--work` path is forwarded verbatim to the host daemon. If the
host source and container target differ, the daemon resolves a host path the
runner never wrote to, and the sibling container mounts an unrelated (or
empty) tree.

Step 0's `setup-host.sh` guarantees `/data/miles_ci` exists on the host
(either as a real directory if `/data` is the big disk, or as a symlink to
wherever the big disk is). Either way, the bind mount works uniformly across
hosts.

The workflow `.github/workflows/_run-ci.yml`'s data mounts use literal host
paths (no parameterization). Tests hardcode the container-side targets
(`/root/models`, `/root/datasets`, `/root/.cache/huggingface`); the host side
is always `/data/miles_ci/...`.

## Restarting runners after compose changes

* **env-only changes** (e.g. adjusting `CUDA_VISIBLE_DEVICES`):
  recreate the container so it picks up the new compose env.

  ```shell
  docker compose down && docker compose up -d
  ```

  A bare `docker restart <container>` does NOT pick up compose env changes —
  it restarts the existing container with its original env.

* **label changes** (e.g. adding a new runner label): the entrypoint guards
  `config.sh` with `if [ ! -f /home/runner/.runner ]`, so a recreated
  container does NOT re-register. To force re-registration, delete
  `/home/runner/.runner` inside the container before recreate, OR run
  `config.sh --replace` manually.

## Debugging

Logs

```shell
# All containers
docker compose logs -f

# One container
docker logs -f <runner>
```

Exec

```shell
docker exec -it <runner> /bin/bash
```

Verify a runner's CUDA partition

```shell
docker exec <runner> printenv CUDA_VISIBLE_DEVICES   # e.g. 0,1,2,3
```

Quickly iterate

```shell
docker compose down -v && docker compose up -d && docker logs -f <runner>
```
