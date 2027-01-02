# Harbor in-process on cloud sandboxes

This example runs [Harbor](https://github.com/harbor-framework/harbor) trials
**inside the rollout worker**: the agent function builds a `TrialConfig` and
calls `Trial.run()` directly, with the task sandbox on a cloud
[sandbox provider](../../../docs/user-guide/sandbox-providers.md) the worker
reaches over the network. There is no agent server.

Compared with [`examples/swe-agent-harbor-docker`](../../swe-agent-harbor-docker/README.md):

| | agent server (`swe-agent-harbor-docker`) | in-process (this example) |
| --- | --- | --- |
| Where `Trial.run()` runs | a separate host with a Docker daemon | the rollout worker |
| Sandbox backends | `docker` (local), `daytona` via the server's env | any cloud sandbox provider the worker can reach |
| Moving parts | trainer → HTTP → agent server → Harbor | trainer → Harbor |
| Use it when | tasks must run on the local Docker daemon | sandboxes are cloud-hosted |

Everything on the trainer side is the same: TITO, the session server, GRPO, the
reward hook (`generate.py` from the agent-server example).

## 1. Install Harbor in the rollout environment

Harbor now runs where the rollout workers run, so it goes into the Miles
image / environment. Use the `harbor-miles-v0.20.0` branch of
`harbor-framework/harbor` — the terminus-2 truncation policy it carries is
required for TITO (see the agent function's header for the full list) —
with the extra for your backend:

```bash
# uv, not pip: the branch carries a uv-workspace dependency pip cannot resolve
uv pip install "harbor[e2b] @ git+https://github.com/harbor-framework/harbor@harbor-miles-v0.20.0"
# or harbor[daytona], harbor[modal], harbor[novita], ...
```

## 2. Provision the sandbox backend

Credentials and endpoints for every provider are in
[Sandbox Providers](../../../docs/user-guide/sandbox-providers.md). The launch
command below uses E2B:

```bash
mkdir -p ~/.config/e2b && echo e2b_... > ~/.config/e2b/api_key
```

The run fails at startup when the E2B API refuses this key or cannot be reached.

On an [AgentENV](https://github.com/kvcache-ai/AgentENV) deployment, launch
with `HARBOR_ENV_TYPE=agentenv` instead of `e2b` when task Dockerfiles `COPY`
or `ADD` files or have several `FROM`s: `e2b` cannot build those there, and
`agentenv` builds them with AgentENV's `aenv` CLI. It takes the same
`harbor[e2b]` install, E2B endpoint and key, and needs `aenv` 0.2.3 or later
on the `PATH` of every rollout worker:

```bash
curl -fsSL https://github.com/kvcache-ai/AgentENV/releases/latest/download/install-cli.sh | bash
```

The script installs into `/usr/local/bin` when it can write there and into
`~/.local/bin` otherwise. When the workers' `PATH` has neither, give the script
a directory it does have, as `| INSTALL_DIR=<dir> bash`. The launcher refuses
to start without a new enough `aenv` on its own `PATH`, and the run fails at
startup when the node running the rollout lacks one.

Task directories: `HARBOR_TASKS_DIR` must contain one Harbor task dir per
`metadata.instance_id` in the training data (same as the agent-server example);
put it on a filesystem every worker can read. The launcher checks every row
before it starts the run and lists those without one; during a run, such a row
only drops its own samples.

**Network.** In-sandbox agents (mini-swe-agent, claude-code) call the model
from inside the sandbox, so the sandbox platform must reach the Miles session
server. `--session-server-external-host` is the address the sandboxes reach it
on: the driver builds the URL the agent gets from it and keeps the session
servers on the head node. On a multi-node job see the network note in
[the agent-server example](../../swe-agent-harbor-docker/README.md). Two port
ranges must route from the sandbox network: one
session-server port per worker starting at `--session-server-port` (30000-30031
for `run.py`'s 32 workers) and the SGLang router's 31000. Host-process agents
(terminus-2) call the model from the worker over the cluster session URL and
need no sandbox egress, even when an external session-server address is
configured for in-sandbox agents.

## 3. Prepare data

Same as the agent-server example:

```bash
python examples/swe-agent-harbor-docker/download_and_process_data.py \
    --input /path/to/terminal-bench.jsonl \
    --output /path/to/tb2_train.jsonl \
    --agent-name mini-swe-agent \
    --prompt-key instruction
```

## 4. Launch

```bash
HARBOR_ENV_TYPE=e2b python examples/experimental/harbor/run.py \
    --num-nodes 1 --num-gpus-per-node 8 --skip-prepare \
    --megatron-path /root/Megatron-LM \
    --hf-checkpoint /path/to/GLM-4.7-Flash \
    --ref-load /path/to/GLM-4.7-Flash_torch_dist \
    --save-dir /path/to/checkpoints \
    --prompt-data /path/to/tb2_train.jsonl \
    --harbor-tasks-dir /path/to/harbor_tasks \
    --session-server-external-host <trainer-address-reachable-from-the-sandboxes> \
    --rollout-batch-size 4 --n-samples-per-prompt 8 --global-batch-size 32 \
    --num-rollout 200 --save-interval 10
```

`--hf-checkpoint` is a Hub id or the absolute path of a local directory. Without
`--skip-prepare`, the launcher downloads `--model-org`/`--model-name` into a
directory that does not hold the model yet, and then converts it. An interrupted
download resumes on the next launch.

Arguments for `train.py` that the launcher has no option for go in
`--extra-args`. They follow the launcher's own, so a flag repeated there takes
the value given there.

On a Ray cluster that is already running, launch with
`MILES_SCRIPT_EXTERNAL_RAY=1`. The launcher then submits to that cluster and
skips the cleanup that otherwise kills the SGLang and trainer processes an
earlier launch left on the machine.

`--save-dir` needs real headroom: a GLM-4.7-Flash torch_dist checkpoint with
optimizer state is several hundred GB, and the end-of-run save will fill
whatever is there.

`HARBOR_ENV_TYPE` has no default: the backend decides whose quota a run spends.
Backend-specific settings go in `HARBOR_ENV_KWARGS` as a JSON object (Harbor's
`EnvironmentConfig.kwargs`), e.g. `'{"auto_snapshot": true}'` for Daytona.

To run trials on an environment class of your own, for example one that
carries a fix Harbor has not merged, pass `--harbor-env-import-path` (or set
`HARBOR_ENV_IMPORT_PATH`) as `module.path:ClassName`, the form Harbor's own
`--env` takes for a class. `HARBOR_ENV_TYPE` stays set to the backend the
class runs on, so credentials, the `aenv` check and the lifetime defaults
still follow it. The module must be importable where the trials run: the
preflight imports the class in that process and stops the run if it cannot.

`HARBOR_OVERRIDE_CPUS`, `HARBOR_OVERRIDE_MEMORY_MB`, and
`HARBOR_OVERRIDE_STORAGE_MB` replace a task's declared resource values. They do
not change how Harbor enforces CPU or memory. Set
`HARBOR_CPU_ENFORCEMENT_POLICY` or `HARBOR_MEMORY_ENFORCEMENT_POLICY` to one of
Harbor's `auto`, `request`, `limit`, `guarantee`, or `ignore` modes when the
provider default is not the desired contract. For example, Modal CPU `auto` is
a hard request-and-limit pair; use `HARBOR_CPU_ENFORCEMENT_POLICY=request` to
keep the requested CPU guarantee while allowing burst capacity.

Every remaining knob — timeouts and their layering, failure semantics, the
full env-var reference — is documented in `harbor_agent_function.py`'s header,
next to the code that reads it.

## Validation

This README's command has been run end to end: 8×H200, real training mode with
the batch dials reduced, both trials scoring reward 1.0 and one GRPO step
completed. Which sandbox providers this path has been run on is the table in
[Sandbox Providers](../../../docs/user-guide/sandbox-providers.md).
