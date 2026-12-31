"""Golden-patch sweep: for each TB2 task, run the OFFICIAL solution/solve.sh in
its own per-episode sandbox (OPENENV_SANDBOX_BACKEND selects the provider) and
score with the standard evaluate action. Expected
mostly 1.0 — this validates the infra (env + scoring) per task, no LLM involved.

``--logs`` additionally captures solve.log and test-log tails for every task
that does not score 1.0, so a failure can be attributed on the spot
(upstream-broken solution vs residual env difference) without a rerun.

Output lines match eval_tbench2_via_api.py's format ("  [1|0|ERR] <task>
<detail>") so the two sweeps can share any downstream log parsing.
"""

import argparse
import asyncio
import base64
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

import tomllib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import openenv_agent_function as oaf

# The sandbox backend to replay through — resolved by the same registry the
# launcher uses, so a missing or unknown provider is an error here too.
import openenv_sandbox_common as sandbox_common

try:
    _backend = sandbox_common.load_backend(os.getenv("OPENENV_SANDBOX_BACKEND"))
except ValueError as e:
    sys.exit(str(e))

# a Daytona or E2B sandbox's max lifetime follows OPENENV_MAX_ROLLOUT_TIME_SECONDS, not this cap; keep this within it
CAP_S = float(os.getenv("GOLDEN_TASK_CAP_S", "1800"))

# base64 is shell-safe (A-Za-z0-9+/=), so each chunk rides an unquoted printf.
# 64KB per exec keeps every command far below message-size limits while the
# largest suite solution (make-doom-for-mips, ~432KB raw) still stages in a
# handful of execs.
_SOLUTION_CHUNK = 65536


def _solution_push_commands(task_id: str) -> list[str]:
    """Stage the LOCAL checkout's solution/ into the sandbox at /solution.

    The task image withholds verifier assets (solution/ never enters it), so
    the oracle's solution must be pushed at golden time — the same
    stage-at-use model the official harness's oracle runs use.
    """
    sol = Path(os.environ["OPENENV_TB2_TASKS_DIR"]) / task_id / "solution"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(sol, arcname=".")
    b64 = base64.b64encode(buf.getvalue()).decode()
    cmds = ["rm -f /tmp/solution.b64"]
    for i in range(0, len(b64), _SOLUTION_CHUNK):
        cmds.append(f"printf %s {b64[i:i + _SOLUTION_CHUNK]} >> /tmp/solution.b64")
    cmds.append("mkdir -p /solution && base64 -d /tmp/solution.b64 | tar xz -C /solution && rm -f /tmp/solution.b64")
    return cmds


async def golden_one(task_id: str, capture_logs: bool = False) -> tuple[str, float | None, dict]:
    classes = oaf.load_tbench2()
    action = classes["action"]
    t0 = time.monotonic()
    try:

        async def run() -> dict:
            async with _backend.episode_env(classes["env"], {"task_id": task_id}) as env:
                await env.reset(task_id=task_id)
                t = time.monotonic()
                # Official oracle convention (harbor OracleAgent): solution dir
                # staged at /solution, DEBIAN_FRONTEND=noninteractive, task.toml
                # [solution].env exported, cwd = task workdir.
                sol_env = "DEBIAN_FRONTEND=noninteractive"
                try:
                    cfg = tomllib.loads(
                        (Path(os.environ["OPENENV_TB2_TASKS_DIR"]) / task_id / "task.toml").read_text()
                    )
                    for k, v in (cfg.get("solution", {}).get("env", {}) or {}).items():
                        sol_env += f" {k}={v!r}"
                except Exception:
                    pass
                for cmd in _solution_push_commands(task_id):
                    await env.step(action(action_type="exec", command=cmd))
                res = await env.step(
                    action(
                        action_type="exec",
                        command=(f"{sol_env} bash /solution/solve.sh > /tmp/solve.log 2>&1; echo SOLVE_EXIT=$?"),
                    )
                )
                out = oaf._obs_field(res, "output")
                solve_exit = next(
                    (line.split("=", 1)[1] for line in out.splitlines()[::-1] if line.startswith("SOLVE_EXIT=")), "?"
                )
                solve_s = time.monotonic() - t
                t = time.monotonic()
                res = await env.step(action(action_type="evaluate"))
                m = {
                    "solve_exit": solve_exit,
                    "solve_s": round(solve_s, 1),
                    "eval_s": round(time.monotonic() - t, 1),
                }
                # Same no-verdict semantics as the agent loop's guard: a
                # server-side scoring failure or a non-canonical harness is
                # reported as ERR, not as a fake 0.0 that would misattribute
                # an infra problem to the task.
                raw_reward = getattr(
                    res, "reward", None
                )  # config-access-exempt: OpenEnv grading responses may omit reward when evaluation fails
                eval_error = oaf._obs_field(res, "error")
                harness = str(oaf._obs_info(res).get("harness", ""))
                if raw_reward is None or eval_error or harness != "tests/test.sh":
                    m["reward"] = None
                    m["error"] = f"no canonical verdict (error={eval_error!r}, harness={harness!r})"
                else:
                    m["reward"] = float(raw_reward)
                if capture_logs and (m["reward"] is None or m["reward"] < 1.0):
                    # The server's evaluate output carries the test.sh log
                    # tail; the on-disk copy lives under /logs/verifier only
                    # for the verify window.
                    m["test_log_tail"] = (oaf._obs_field(res, "output") or "")[-800:]
                    res = await env.step(action(action_type="exec", command="tail -c 1200 /tmp/solve.log 2>&1"))
                    m["solve_log_tail"] = oaf._obs_field(res, "output")
                return m

        m = await asyncio.wait_for(run(), timeout=CAP_S)
        m["total_s"] = round(time.monotonic() - t0, 1)
        return task_id, m["reward"], m
    except asyncio.TimeoutError:
        return task_id, None, {"error": f"timeout>{CAP_S:.0f}s"}
    except Exception as e:  # noqa: BLE001
        return task_id, None, {"error": f"{type(e).__name__}: {str(e)[:180]}"}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="comma-separated task_ids")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--out", default="")
    ap.add_argument("--logs", action="store_true", help="capture solve.log/test-log tails for tasks scoring <1.0")
    args = ap.parse_args()
    # Golden replay only exists on the per-episode sandbox mode; fail fast so
    # golden_one can read OPENENV_TB2_TASKS_DIR unconditionally.
    if not os.getenv("OPENENV_TB2_TASKS_DIR", "").strip():
        sys.exit(
            "scan_golden requires the per-episode sandbox mode: set OPENENV_TB2_TASKS_DIR "
            f"and OPENENV_SANDBOX_BACKEND ({sandbox_common.backend_names()}), "
            "plus that provider's credentials"
        )
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    print(f"golden sweep | {len(tasks)} tasks | concurrency={args.concurrency}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)

    async def run(t: str):
        async with sem:
            tid, reward, m = await golden_one(t, capture_logs=args.logs)
            tag = "ERR" if reward is None else f"{reward:.0f}"
            detail = m.get("error") or f"solve_exit={m['solve_exit']} solve={m['solve_s']}s eval={m['eval_s']}s"
            print(f"  [{tag}] {tid:40s} {detail}", flush=True)
            if args.logs and m.get("solve_log_tail") is not None:
                print(f"  --- {tid} solve.log tail ---\n{m['solve_log_tail'][-900:]}", flush=True)
            return tid, reward, m

    results = await asyncio.gather(*(run(t) for t in tasks))
    scored = [(t, r) for t, r, _ in results if r is not None]
    golden_pass = sum(1 for _, r in scored if r >= 1.0)
    errs = sum(1 for _, r, _ in results if r is None)
    print(f"\n=== golden pass {golden_pass}/{len(scored)} scored ({errs} errored) ===", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            for t, r, m in results:
                f.write(json.dumps({"task_id": t, "reward": r, "metrics": m}) + "\n")
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
