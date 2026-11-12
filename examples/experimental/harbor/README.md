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
(terminus-2, computer-1) call the model from the worker and need no sandbox egress.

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

Harbor's `computer-1` screenshot agent trains with Qwen3-VL when the launcher
passes `agentic_train_args(..., tito_model="qwen3_vl", session_images=True)`,
which selects `--use-session-server v2 --multimodal-token-space-processing`, and also passes
the `--sglang-enable-token-space-processor` that session images require, and the `--shared-media-dir` they write media to
(or `--inline-media` instead, where Miles, the engines and the trainer ranks share no filesystem).
Qwen3-VL clicks on a 0-999 grid while
computer-1's generic provider reads pixels, so set `HARBOR_CUA_COORDINATE_SPACE=normalized_0_999`,
which patches that provider to prompt for and rescale a 0-999 grid. Other computer-1 settings,
such as the desktop size, go in `HARBOR_AGENT_KWARGS`. computer-1 starts its own Xvfb, XFCE
and Chromium; to drive a desktop the task image already runs on `:1` instead, set
`HARBOR_CUA_DESKTOP=existing`, with `HARBOR_CUA_SETTLE_SEC`, `HARBOR_CUA_SCREENSHOT_SIZE`,
`HARBOR_CUA_CAPTURE_COMMAND` and `HARBOR_CUA_KEEP_SCREENSHOTS` as `harbor_agent_function.py`'s
header describes. The image needs `xdotool` on its PATH, and ImageMagick's `import` and `convert`
unless `HARBOR_CUA_CAPTURE_COMMAND` takes the screenshot.

On B300, also pass `--sglang-mm-feature-transport cuda_ipc`. SGLang picks it by default only on Hopper, and
without it every call's pixels are copied through host memory on the engine's tokenizer event loop, the loop
that also answers `/health`; under desktop load the Miles router can then stop routing to the engine. For the
same reason, run desktop trials in worker mode (section 5) so the harness's CPU load stays off the GPU host.

## 5. Optional: run the trials on a CPU box

Host-process harnesses (`computer-1`, `terminus-2`) and their verifiers use the rollout host's CPUs, one Python
process per trial. To move that work off the GPU box, run an agent worker on a CPU machine:

```bash
python -m miles.rollout.agentic.worker --host 0.0.0.0 --port 11100 --keep-env HARBOR_TASKS_DIR E2B_API_KEY_FILE
```

Then launch with `--agent-worker http://<cpu-box>:11100`, which passes `--custom-agent-function-mode worker` and
`--custom-agent-function-worker`.
Each trial still runs this example's agent function through the `subproc` path, now as a child of the worker. Its
reports and verdict come back to the rollout, and cancelling the rollout's call cancels the trial.

- **Environment.** Each call carries the sandbox providers' key-file and address vars, this example's `HARBOR_*` and
  `AGENT_*`, and the `WORKER_ENV` tuple of each module `HARBOR_AGENT_IMPORT_PATH` and `HARBOR_VERIFIER_IMPORT_PATH`
  name. A recipe whose agent or verifier reads its own vars, such as `LITE_*`, declares them there:
  `WORKER_ENV = ("LITE_*",)` beside its verifier class. Name the vars whose value differs on the worker host, such as
  the task dir and key file paths, in the worker's `--keep-env`.
- **Startup checks.** Neither the launcher nor the rollout host checks the key, the `aenv` CLI or the task dirs, since
  the trials use the worker host's. A setup that is wrong there shows up as aborted samples.
- **Imports.** The worker host needs this checkout and the agent and verifier modules on its `PYTHONPATH`. It needs no
  torch, sglang or ray. The rollout host needs harbor and the modules those two vars name as well: it imports them to
  read their `WORKER_ENV`, and a module that does not import there stops the rollout with an error naming it.
- **Network.** A host-process harness calls the session servers at `--session-server-external-host` from the worker
  host, so that host needs the route. An installed agent (mini-swe-agent, claude-code) still calls them from its
  sandbox, so the sandbox needs it, as without a worker.

## Validation

This README's command has been run end to end: 8×H200, real training mode with
the batch dials reduced, both trials scoring reward 1.0 and one GRPO step
completed. Which sandbox providers this path has been run on is the table in
[Sandbox Providers](../../../docs/user-guide/sandbox-providers.md).
