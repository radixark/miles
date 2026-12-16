"""A Lite.OSWorld task's setup, scoring and oracle, run inside its own desktop sandbox by CUA-Lite's own code.

    lite_task.py setup <task_id>    the Harbor task's environment healthcheck
    lite_task.py score <task_id>    its tests/test.sh; writes /logs/verifier/reward.txt
    lite_task.py oracle <task_id>   its solution/solve.sh

CUA-Lite reaches the desktop through `docker exec`, which the shim in /opt/lite-eval/bin runs locally.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import eval_file_cache
import lite.gym.envs.lite.osworld.main  # noqa: F401
import writer_focus_fix
from lite.gym.envs.lite.osworld.src.utils.dispatch import dispatch_action, dispatch_actions
from lite.gym.sandbox.exec_stdio.client import attach
from lite.gym.sandbox.register import lookup_task

ENV_ID = "lite.osworld"
CATALOGS = Path(lite.gym.envs.lite.osworld.main.__file__).parent / "data"
FINAL_ANSWER = Path("/logs/agent/final_answer.txt")
REWARD = Path("/logs/verifier/reward.txt")
STATE_DIR = Path(os.environ.get("LITE_EVAL_STATE_DIR", "/var/lib/lite-eval"))
INFEASIBLE_MARK = "[infeasible]"
KILL_APPS = "killall -9 -q chrome soffice.bin oosplash gimp gimp-2.10 vlc thunderbird code 2>/dev/null; true"
WAIT_APPS_GONE = (
    "for i in $(seq 1 20); do { pgrep chrome || pgrep thunderbird || pgrep soffice || pgrep gimp || "
    "pgrep vlc || pgrep code; } > /dev/null 2>&1 || break; sleep 0.5; done; true"
)


def final_actions(answer: str) -> list[dict]:
    if INFEASIBLE_MARK in answer.lower():
        return [{"name": "response", "arguments": {"text": answer}}]
    return []


def catalog_row(task_id: str) -> dict:
    for path in sorted(CATALOGS.glob("*.jsonl")):
        with path.open() as f:
            for line in f:
                if f'"{task_id}"' in line and (row := json.loads(line)).get("task_id") == task_id:
                    return row
    raise KeyError(f"{task_id} is in no catalog under {CATALOGS}")


async def setup(task, computer) -> None:
    await task.setup_fn(task, computer)
    # The template's disk loads lazily: a cold import of OSWorld's metrics takes ~45 s, so warm it during the episode.
    subprocess.Popen(
        [sys.executable, "-c", "import desktop_env.evaluators.metrics"],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


async def score(task, computer) -> float:
    answer = FINAL_ANSWER.read_text() if FINAL_ANSWER.exists() else ""
    return float(await task.evaluate_final_fn(task, computer, final_actions(answer)))


async def oracle(task, computer) -> None:
    """The catalog's oracle actions, applied the way CUA-Lite's oracle validator (devs/envs/lite.osworld/validate/oracle) applies them."""
    row = catalog_row(task.task_id)
    others = row["metadata"]["others"]
    actions = others.get("oracle_actions") or []
    if not actions:
        raise SystemExit(f"{row['task_id']} has no oracle actions")
    if others.get("oracle_after_postconfig"):
        await dispatch_actions(computer, copy.deepcopy(row["metadata"]["evaluator"]).get("postconfig", []))
    await computer.interface.run_command(KILL_APPS)
    await asyncio.sleep(2)
    await computer.interface.run_command(WAIT_APPS_GONE)
    for action in actions:
        await dispatch_action(computer, action)


def setup_markers(task_id: str) -> tuple[Path, Path]:
    return STATE_DIR / f"setup-{task_id}.started", STATE_DIR / f"setup-{task_id}.done"


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["setup", "score", "oracle"])
    parser.add_argument("task_id")
    args = parser.parse_args()
    started, done = setup_markers(args.task_id)
    if args.what == "setup":
        # Harbor re-runs a failed healthcheck; a desktop an earlier attempt half set up is not set up again.
        if done.exists():
            print(f"{args.task_id} is already set up")
            return
        if started.exists():
            raise SystemExit(f"an earlier setup of {args.task_id} did not finish; the desktop is not set up again")
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        started.touch()
    writer_focus_fix.install()
    eval_file_cache.install()
    task = lookup_task(ENV_ID, args.task_id)
    computer = await attach("local")
    try:
        if args.what == "setup":
            await setup(task, computer)
            done.touch()
        elif args.what == "oracle":
            await oracle(task, computer)
        else:
            reward = await score(task, computer)
            REWARD.parent.mkdir(parents=True, exist_ok=True)
            REWARD.write_text(f"{reward}\n")
            print(f"reward {reward}")
    finally:
        await computer.stop()


if __name__ == "__main__":
    asyncio.run(main())
