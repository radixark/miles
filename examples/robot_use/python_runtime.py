"""One persistent Python session per worker episode. Robot bindings stay in the interfaces."""

import os
from contextlib import contextmanager
from pathlib import Path

from pyrualean import episode_end, openai_runtime, play
from pyrualean.arms import ArmToolkit


@contextmanager
def workspace():
    """Keep policy files in a fresh subdirectory of the worker's episode directory."""
    root = Path.cwd()
    directory = root / "workspace"
    directory.mkdir()
    os.chdir(directory)
    try:
        yield root
    finally:
        os.chdir(root)


def run_python(settings, request, *, root, prompt, images, robot, episode_over):
    """Run Python cells with a shared namespace and a separate finish submission."""
    limit = settings["max_cells"]
    arm = ArmToolkit(robot, workspace=Path.cwd(), max_turns=limit, episode_end="finish")
    generation = openai_runtime.run_openai_agent(
        prompt,
        images,
        arm,
        model="default",
        base_url="local",
        api_key=None,
        transport=lambda _url, body, _timeout: (200, request(body["messages"][-1], tools=body["tools"])),
        retries=0,
        max_turns=limit,
        max_replies=settings["max_turns"],
        budget_s=settings["episode_timeout_s"],
        out_dir=root,
        episode_end="finish",
        thinking=settings["thinking"],
        nudges=play.EVAL_OPENAI_OPTIONS["nudges"],
        on_timeout=lambda: robot._stop_episode("timeout"),
        should_stop=episode_over,
    )
    if generation["status"] == "error":
        raise RuntimeError(generation["errors"])
    ended = episode_end.ended_by(
        evaluator_ended=episode_over(),
        call_budget=arm.turn_budget_exhausted,
        finish=arm.finish,
        status=generation["status"],
    )
    return arm, ended


def outcome(scene, arm, ended):
    """Only the environment can confirm a finish claim."""
    final = scene.conclude()
    verdict = episode_end.outcome(
        "finish", finish=arm.finish, solved_at_end=final, first_solved_step=scene.first_solved_step, ended=ended
    )
    return {
        "finish": verdict["finish_status"],
        "goal_at_end": final,
        "success": verdict["success"],
        "solved_within_budget": verdict["solved_within_budget"],
        "end_reason": ended,
        "native_actions": scene.steps,
        "invalid_calls": sum(not turn["ok"] for turn in arm.turns),
        "python_calls": sum(turn["tool"] == "python" for turn in arm.turns),
    }
