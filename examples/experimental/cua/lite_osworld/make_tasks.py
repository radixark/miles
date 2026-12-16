"""Write Lite.OSWorld tasks as Harbor task dirs that set themselves up and score themselves inside their sandbox.

    python examples/experimental/cua/lite_osworld/make_tasks.py --tasks-dir <dir> --data-dir <dir> \\
        examples/experimental/cua/lite_osworld/train.libreoffice.txt examples/experimental/cua/lite_osworld/eval.libreoffice.txt

Each list holds one ``<split> <task_id>`` line per task. Run it where CUA-Lite (https://github.com/cua-lite/cua-lite,
at build_template.CUA_LITE) imports with its catalogs (``tasks.sh ensure``): each task's instruction comes from there.
The dirs run on the template build_template.py builds: the healthcheck runs the task's setup, ``tests/`` its
evaluator and ``solution/`` its oracle, each through /opt/lite-eval/run. Each list also becomes ``<name>.jsonl`` in
``--data-dir``, the rows the launcher's ``--prompt-data`` and ``--eval-prompt-data`` read.
"""

import argparse
import json
from pathlib import Path

ENV_ID = "lite.osworld"
AGENT_NAME = "computer-1"
RUN = "/opt/lite-eval/run"

_TASK_TOML = """schema_version = "1.1"

[task]
name = "lite-osworld/{task_id}"
description = "Lite.OSWorld task {task_id}, set up and scored inside its sandbox by CUA-Lite's own code"
authors = []
keywords = ["computer-use", "computer-1", "lite-osworld"]

[metadata]
split = "{split}"

[verifier]
timeout_sec = {verifier_timeout_sec}

[agent]
timeout_sec = {agent_timeout_sec}
user = "user"

[environment]
build_timeout_sec = 600.0
cpus = 2
memory_mb = 8192
storage_mb = 8192
gpus = 0
network_mode = "public"
mcp_servers = []

[environment.env]
PATH = "/opt/env/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

[environment.healthcheck]
command = "{run} setup {task_id}"
timeout_sec = {setup_timeout_sec}
start_period_sec = 0.0
interval_sec = 5.0
retries = 2
"""

# the sandbox comes from the prebuilt template; Harbor reads this only for the workdir
_DOCKERFILE = "FROM ghcr.io/cua-lite/lite.osworld:latest\nWORKDIR /home/user\n"


def read_task_list(path: Path) -> list[tuple[str, str]]:
    """The ``(split, task_id)`` pairs of a task list, refusing a malformed or repeated line."""
    pairs = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"{path}:{number}: expected '<split> <task_id>', got {line!r}")
        pairs.append((fields[0], fields[1]))
    if len({task_id for _, task_id in pairs}) != len(pairs):
        raise ValueError(f"{path} lists a task twice")
    return pairs


def _script(body: str) -> str:
    return f"#!/bin/bash\nexec {body}\n"


def write_task_dir(tasks_dir: Path, task_id: str, split: str, instruction: str, args: argparse.Namespace) -> dict:
    """Write one task dir and return the training row that names it."""
    task_dir = tasks_dir / task_id
    for sub in ("environment", "tests", "solution"):
        (task_dir / sub).mkdir(parents=True, exist_ok=True)
    (task_dir / "instruction.md").write_text(instruction)
    (task_dir / "task.toml").write_text(
        _TASK_TOML.format(
            task_id=task_id,
            split=split,
            run=RUN,
            agent_timeout_sec=args.agent_timeout_sec,
            verifier_timeout_sec=args.verifier_timeout_sec,
            setup_timeout_sec=args.setup_timeout_sec,
        )
    )
    (task_dir / "environment" / "Dockerfile").write_text(_DOCKERFILE)
    for path, body in (
        (task_dir / "tests" / "test.sh", f"{RUN} score {task_id}"),
        (task_dir / "solution" / "solve.sh", f"{RUN} oracle {task_id}"),
    ):
        path.write_text(_script(body))
        path.chmod(0o755)
    # Harbor gives computer-1 instruction.md; the prompt only names the task in the trainer's logs
    return {
        "prompt": [{"role": "user", "content": task_id}],
        "metadata": {
            "instance_id": task_id,
            "agent_name": AGENT_NAME,
            "split": split,
            "env_key": f"{ENV_ID}@{task_id}",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task_lists", nargs="+", type=Path)
    parser.add_argument("--tasks-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--agent-timeout-sec", type=float, default=1800.0)
    parser.add_argument("--verifier-timeout-sec", type=float, default=600.0)
    # the slowest setup measured took 69 s with 16 running at once
    parser.add_argument("--setup-timeout-sec", type=float, default=300.0)
    args = parser.parse_args()

    # CUA-Lite registers its tasks on import and is installed only where tasks are made
    import lite.gym.envs.lite.osworld.main  # noqa: F401
    from lite.gym.sandbox.register import lookup_task

    args.data_dir.mkdir(parents=True, exist_ok=True)
    for task_list in args.task_lists:
        rows = [
            write_task_dir(args.tasks_dir, task_id, split, lookup_task(ENV_ID, task_id).instruction, args)
            for split, task_id in read_task_list(task_list)
        ]
        out = args.data_dir / f"{task_list.stem}.jsonl"
        out.write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(f"{out}: {len(rows)} tasks")


if __name__ == "__main__":
    main()
