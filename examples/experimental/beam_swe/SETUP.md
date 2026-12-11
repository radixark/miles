# Set up the Beam SWE environment

For the frozen Mirror 53-training / 14-held-out split, see the
[Mirror training recipe](mirror/README.md), including its backend and data-access
requirements. The mypy Docker recipe below remains available.

This standalone server uses the same shared Docker mode as
[the OpenEnv example](../openenv/README.md#alternative-one-shared-env-server).
One long-lived OpenEnv process creates a container for each connected task
session. No GPU, model, Harbor server, or sandbox provider account is needed.

Pass `--openenv-env-url` to the Beam launcher to use this server. Miles makes
the model calls through its captured session and sends tool actions to OpenEnv.
The upstream TB2 server runs verification inside the task container, temporarily
staging trusted tests there. It does **not** provide the separate verifier
container isolation that an independent grading environment would provide.

For the dataset and training command, see the [recipe guide](README.md).

## Install on a Docker host

Use a Linux host with Python 3.12, Git, uv, and a running Docker daemon accessible
to your user. Run these commands from the Miles repository root. All paths below
are examples; choose writable directories with enough space for the task images.
The task containers must never receive the host Docker socket or credentials.

```bash
export MILES_ROOT="$PWD"
export SERVER_ROOT="$HOME/openenv-mypy"
export OPENENV_SRC="$SERVER_ROOT/OpenEnv"
mkdir -p "$SERVER_ROOT"

git clone https://github.com/huggingface/OpenEnv.git "$OPENENV_SRC"
git -C "$OPENENV_SRC" checkout --detach 6e5c73c0231dae82878c1a94c43e155527e26105
uv venv --python 3.12 "$SERVER_ROOT/.venv"
uv pip install --python "$SERVER_ROOT/.venv/bin/python" \
  "$OPENENV_SRC" 'docker==7.1.0'
export PYTHONPATH="$OPENENV_SRC/envs"

docker info >/dev/null
```

The source revision is pinned; the transitive Python dependencies are not locked
by these installation commands. The Docker mode does not need the optional
CAMEL toolkit used by the upstream local-execution mode.

## Prepare the 245 training and 8 held-out tasks

Assemble the source task directories using the
[dataset preparation instructions](README.md#1-prepare-the-2458-split).
Set `SOURCE_TASKS` to that complete source directory. This conversion prepares
all 253 selected tasks on the server; training and evaluation membership is
enforced by their separate prompt files. The four excluded tasks are not built.
It resets each image to its benchmark base commit and records local immutable
image IDs and source hashes. Existing output is rejected.

```bash
export SOURCE_TASKS=/data/mypy-all/tasks
"$SERVER_ROOT/.venv/bin/python" - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

root = Path(os.environ["SERVER_ROOT"])
source = Path(os.environ["SOURCE_TASKS"])
split = json.loads((Path(os.environ["MILES_ROOT"]) /
                    "examples/experimental/beam_swe/data/mypy-full-split.json").read_text())
tasks = root / "tasks"
tasks.mkdir(exist_ok=False)
manifest = []
selected = split["train"] + split["val"]
if len(split["train"]) != 245 or len(split["val"]) != 8 or len(set(selected)) != 253:
    raise ValueError("Expected disjoint 245/8 split")
if set(selected) & set(split["excluded"]):
    raise ValueError("Excluded task in selected split")
for task_id in selected:
    original = source / task_id
    target = tasks / task_id
    shutil.copytree(original, target)
    verifier = target / "tests/test.sh"
    commits = set(re.findall(r"git checkout ([a-f0-9]{40})\b", verifier.read_text()))
    if len(commits) > 1:
        raise ValueError(f"Ambiguous base commit for {task_id}: {commits}")
    base = next(iter(commits), "HEAD")
    dockerfile = target / "environment/Dockerfile"
    with dockerfile.open("a") as stream:
        stream.write(f"\nRUN cd /testbed && git reset --hard {base} && git clean -fd "
                     "&& git rev-parse HEAD > /opt/swe-base-commit "
                     "&& test ! -e /solution && test ! -e /submission\n")
    tag = "openenv-mypy:" + task_id.removeprefix("python__mypy-")
    subprocess.run(["docker", "build", "-t", tag, str(dockerfile.parent)], check=True)
    image = subprocess.check_output(
        ["docker", "image", "inspect", tag, "--format", "{{.Id}}"], text=True
    ).strip()
    config = target / "task.toml"
    config.write_text(config.read_text().replace(
        "[environment]", "[environment]\ndocker_image = " + json.dumps(image), 1
    ))
    verifier.rename(target / "tests/original-test.sh")
    verifier.write_text(
        'export PYTEST_ADDOPTS="-o addopts= -rA"\n'
        "export PYTEST_XDIST_AUTO_NUM_WORKERS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\n"
        "exec bash /tests/original-test.sh\n"
    )
    manifest.append({
        "task_id": task_id, "split": "train" if task_id in split["train"] else "val", "image": image, "base_commit": base,
        "source_files": {str(p.relative_to(original)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(original.rglob("*")) if p.is_file()},
    })
(root / "mypy-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"Prepared {len(manifest)} training/evaluation tasks in {tasks}")
PY
```

When a verifier does not name a base commit, preparation keeps the source
image's initial `HEAD`, matching the frozen task snapshot. The resolved commit
is recorded inside each image at `/opt/swe-base-commit`.

The pytest options preserve the `PASSED <node-id>` output required by SWE-Gym's
verifier parser. Images are referenced by local immutable IDs after building;
retain/export those images to reproduce their exact bytes on another host.
The source Dockerfiles' upstream image tags are not immutable build inputs.
A failed preparation leaves its output for inspection; use a fresh output
location for a retry.

## Start the server

Run in a dedicated terminal or a process supervisor. Start with two sessions;
increase concurrency only after measuring CPU, memory, disk, and cleanup behavior.
`MAX_CONCURRENT_ENVS` limits sessions, not per-container CPU or RAM.

```bash
export PYTHONPATH="$SERVER_ROOT/OpenEnv/envs"
export TB2_MODE=docker
export TB2_TASKS_DIR="$SERVER_ROOT/tasks"
export TB2_OUTPUT_DIR="$SERVER_ROOT/runs"
export MAX_CONCURRENT_ENVS=2
ulimit -n 65536

"$SERVER_ROOT/.venv/bin/python" -m tbench2_env.server.app \
  --host 127.0.0.1 --port 8003
```

Keep `TB2_MODE=docker` explicit on every restart; omitting it selects the
upstream local backend, which requires the optional CAMEL toolkit.
Set the soft file limit to 65,536; the host hard limit must allow it. A higher limit mitigates exhaustion, but does not fix
upstream socket or container leaks after unclean disconnects.

From another terminal on the host:

```bash
curl --fail http://127.0.0.1:8003/health
```

Expected: `{"status":"healthy"}`. For access from your workstation, forward the
port with `ssh -N -L 8003:127.0.0.1:8003 user@docker-host`. This server can execute
commands: keep it private. A remote training worker needs its own reachable,
protected route; its `localhost` is not the Docker host.

## Check a real mypy task

With the same environment variables as above:

```bash
"$SERVER_ROOT/.venv/bin/python" - <<'PY'
import asyncio
from tbench2_env.client import Tbench2Env
from tbench2_env.models import Tbench2Action

async def main():
    async with Tbench2Env(base_url="http://127.0.0.1:8003", message_timeout_s=2100) as env:
        result = await env.reset(task_id="python__mypy-10308")
        print(result.observation.instruction)
        result = await env.step(Tbench2Action(command="pwd; git rev-parse HEAD"))
        print(result.observation.output)
        result = await env.step(Tbench2Action(action_type="evaluate"))
        print("reward:", result.reward, "error:", result.observation.error)
        assert result.observation.success and result.reward == 0.0

asyncio.run(main())
PY
```

Check that an unchanged checkout scores **0** and that applying the reference
`solution/solution.diff` in a separate validation session scores **1**. Repeat
with two simultaneous sessions and verify that their containers are removed
after closing. This smoke test does not execute every verifier. Check cleanup
after interrupted sessions before using the server for long runs. Stop the
foreground server with Ctrl-C after clients close, and inspect Docker for
containers left by those sessions.

## Connect the training launcher

Install the same pinned OpenEnv checkout in the Python environment used by
Miles rollout workers, at the same path on each, and pass its `envs` directory
to the launcher as `--extra-python-paths "$OPENENV_SRC/envs"` so the job can
import `tbench2_env`. The launcher builds the job's `PYTHONPATH` itself, and
that replaces a value exported on the workers. The server URL must be reachable from those
workers, including WebSocket connections. Keep it on a trusted private network;
the server controls Docker and must not be exposed publicly.

After the smoke test, restart the server with `MAX_CONCURRENT_ENVS=64` to
match the training recipe. Use the single launch command in
[Train and evaluate](README.md#4-train-and-evaluate), after configuring the
worker connections below. For a new KubeRay allocation, set
`shutdownAfterJobFinishes=false` and verify controller TTL compatibility if the
allocation must remain available after the job finishes.

The adapter accepts only task IDs in the committed split. Deploy the matching
prepared tasks on the server: the client cannot independently verify their bytes.
Missing verifier output and transport failures discard the episode instead of
assigning reward zero. Completed tasks use the upstream `tests/test.sh` reward.
Grading runs in the agent's container, as described above.

## Private connections from every worker

The server listens on its Docker host at `127.0.0.1:8003`. Use one private reverse
SSH tunnel per Ray pod, exposing the server at that pod's `127.0.0.1:8004`.
A forward on the Ray head alone is insufficient. Run the following transport
pair on the **OpenEnv host**, once for each of the 12 pods, using distinct local
ports (for example, 20401–20412):

```bash
kubectl --context <context> -n <namespace> port-forward pod/<pod> 20401:2222
# In another terminal on the same OpenEnv host:
ssh -NT -p 20401 -i /path/to/dedicated-forwarding-key \
  -o IdentitiesOnly=yes -o BatchMode=yes -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
  -R 127.0.0.1:8004:127.0.0.1:8003 root@127.0.0.1
```

Each trusted worker needs sshd listening on loopback port 2222, password login
disabled and `AllowTcpForwarding remote`. Install only the dedicated public key
in its authorized-keys file, with these restrictions before the public key:

```text
restrict,port-forwarding,permitlisten="127.0.0.1:8004",command="/bin/false"
```

Keep the private key on the OpenEnv host. Verify/pin each SSH host key; do not
disable host-key checking. Supervise each transport pair and reconnect only a
failed pair. Transport health must never stop the trainer. Check `/health` from
inside **each** pod at port 8004, then run the reset/command/evaluate smoke test
from a rollout worker. Health alone does not demonstrate episode progress.
Task containers receive neither the forwarding key nor host credentials/socket.

## Interrupted sessions

The pinned OpenEnv version may retain an occupied session while a command runs
after the client disconnects. Check container cleanup and available session
capacity after interrupted episodes before increasing concurrency.

## Verification deadlines

The Miles OpenEnv agent allows 2,100 seconds for an environment response and
5,400 seconds for a complete episode. Model requests retain their 1,200-second
limit. The response deadline leaves time for verification and sandbox cleanup.

The Docker server reads each task's `[verifier].timeout_sec` from `task.toml`.
The Mirror preparer sets this to 1,800 seconds. A client deadline does not change
the server deadline. Other datasets retain their own per-task verifier budgets.
