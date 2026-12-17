"""A Lite.OSWorld task's setup, scoring and oracle, run inside its own desktop sandbox by CUA-Lite's own code.

    task.py setup <task_id>    the Harbor task's environment healthcheck
    task.py score <task_id>    its tests/test.sh; writes /logs/verifier/reward.txt
    task.py oracle <task_id>   its solution/solve.sh
    task.py prefetch           fills the evaluator's file cache while the template builds

CUA-Lite reaches the desktop through `docker exec`, which the shim in /opt/lite-eval/bin runs locally.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import lite.gym.envs.lite.osworld.main  # noqa: F401
from lite.gym.envs.lite.osworld.src.eval import runner
from lite.gym.envs.lite.osworld.src.utils import setup as setup_utils
from lite.gym.envs.lite.osworld.src.utils.dispatch import dispatch_action, dispatch_actions
from lite.gym.sandbox.exec_stdio.client import attach
from lite.gym.sandbox.register import lookup_task

ENV_ID = "lite.osworld"
CATALOGS = Path(lite.gym.envs.lite.osworld.main.__file__).parent / "data"
FILE_CACHE = Path("/opt/lite-eval/eval_file_cache")
STATE_DIR = Path("/var/lib/lite-eval")
FINAL_ANSWER = Path("/logs/agent/final_answer.txt")
REWARD = Path("/logs/verifier/reward.txt")
INFEASIBLE_MARK = "[infeasible]"
KILL_APPS = "killall -9 -q chrome soffice.bin oosplash gimp gimp-2.10 vlc thunderbird code 2>/dev/null; true"
WAIT_APPS_GONE = (
    "for i in $(seq 1 20); do { pgrep chrome || pgrep thunderbird || pgrep soffice || pgrep gimp || "
    "pgrep vlc || pgrep code; } > /dev/null 2>&1 || break; sleep 0.5; done; true"
)
F6 = {"type": "key", "parameters": {"key": "F6"}}
ESCAPE_AND_SETTLE = [
    {"type": "key", "parameters": {"key": "Escape"}},
    {"type": "sleep", "parameters": {"seconds": 0.3}},
]

_download_url = runner._download_url
_dispatch_setup = setup_utils.dispatch_actions


def _cached_file(url: str) -> Path:
    """One copy of each evaluator download per sandbox, filled through CUA-Lite's own downloader and its retries."""
    cached = FILE_CACHE / hashlib.sha256(url.encode()).hexdigest()
    if cached.exists() and cached.stat().st_size > 0:
        return cached
    FILE_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=FILE_CACHE)
    try:
        os.replace(_download_url(url, tmp), cached)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return cached


def _download_from_cache(url: str, cache_dir: str, dest: str = "") -> str | None:
    # CUA-Lite fetches each gold file into a fresh temp dir per evaluation, and 64 at once draw HTTP 429 from Hugging Face
    if url:
        name = dest or f"{hashlib.md5(url.encode()).hexdigest()[:12]}_{os.path.basename(url)}"
        target = runner._cache_output_path(cache_dir, name, label="download dest" if dest else "download filename")
        if not (os.path.exists(target) and os.path.getsize(target) > 0):
            shutil.copyfile(_cached_file(url), target)
    return _download_url(url, cache_dir, dest)


async def _setup_then_refocus(computer, actions, cache_dir="/tmp"):
    # CUA-Lite 2af6926's Writer setups (and 21 Impress ones) end on F6, which takes focus out of the document
    await _dispatch_setup(computer, actions, cache_dir=cache_dir)
    if F6 in actions:
        await _dispatch_setup(computer, ESCAPE_AND_SETTLE, cache_dir=cache_dir)


def catalog_row(task_id: str) -> dict:
    for path in sorted(CATALOGS.glob("*.jsonl")):
        with path.open() as f:
            for line in f:
                if f'"{task_id}"' in line and (row := json.loads(line)).get("task_id") == task_id:
                    return row
    raise KeyError(f"{task_id} is in no catalog under {CATALOGS}")


async def setup(task, computer) -> None:
    await task.setup_fn(task, computer)
    # the template's disk loads lazily and a cold import of OSWorld's metrics takes ~45 s, so warm it during the episode
    subprocess.Popen(
        [sys.executable, "-c", "import desktop_env.evaluators.metrics"],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


async def score(task, computer) -> float:
    answer = FINAL_ANSWER.read_text() if FINAL_ANSWER.exists() else ""
    final_actions = [{"name": "response", "arguments": {"text": answer}}] if INFEASIBLE_MARK in answer.lower() else []
    return float(await task.evaluate_final_fn(task, computer, final_actions))


async def oracle(task, computer) -> None:
    """The catalog's oracle actions, applied as CUA-Lite's oracle validator (devs/envs/lite.osworld/validate/oracle) does."""
    row = catalog_row(task.task_id)
    others = row["metadata"]["others"]
    if not (actions := others.get("oracle_actions")):
        raise SystemExit(f"{row['task_id']} has no oracle actions")
    if others.get("oracle_after_postconfig"):
        await dispatch_actions(computer, copy.deepcopy(row["metadata"]["evaluator"]).get("postconfig", []))
    await computer.interface.run_command(KILL_APPS)
    await asyncio.sleep(2)
    await computer.interface.run_command(WAIT_APPS_GONE)
    for action in actions:
        await dispatch_action(computer, action)


def prefetch() -> None:
    urls = sorted(set(re.findall(r"https://huggingface\.co/[^\"'\s]+", (CATALOGS / "eval.jsonl").read_text())))
    cached = 0
    for url in urls:
        try:
            _cached_file(url)
            cached += 1
        except Exception as e:  # noqa: BLE001  # a file missed here is fetched by the evaluation that needs it
            print(f"failed {url}: {e}", flush=True)
        time.sleep(0.5)
    print(f"{cached} of {len(urls)} files in {FILE_CACHE}")


async def run(what: str, task_id: str) -> None:
    started, done = STATE_DIR / f"setup-{task_id}.started", STATE_DIR / f"setup-{task_id}.done"
    if what == "setup":
        # Harbor re-runs a failed healthcheck; a desktop an earlier attempt half set up is not set up again
        if done.exists():
            print(f"{task_id} is already set up")
            return
        if started.exists():
            raise SystemExit(f"an earlier setup of {task_id} did not finish; the desktop is not set up again")
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        started.touch()
    runner._download_url = _download_from_cache
    setup_utils.dispatch_actions = _setup_then_refocus
    task = lookup_task(ENV_ID, task_id)
    computer = await attach("local")
    try:
        if what == "setup":
            await setup(task, computer)
            done.touch()
        elif what == "oracle":
            await oracle(task, computer)
        else:
            reward = await score(task, computer)
            REWARD.parent.mkdir(parents=True, exist_ok=True)
            REWARD.write_text(f"{reward}\n")
            print(f"reward {reward}")
    finally:
        await computer.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["setup", "score", "oracle", "prefetch"])
    parser.add_argument("task_id", nargs="?")
    args = parser.parse_args()
    if args.what == "prefetch":
        return prefetch()
    if not args.task_id:
        parser.error(f"{args.what} needs a task_id")
    os.environ["PATH"] = f"/opt/lite-eval/bin:/opt/env/bin:{os.environ['PATH']}"
    asyncio.run(run(args.what, args.task_id))


if __name__ == "__main__":
    main()
