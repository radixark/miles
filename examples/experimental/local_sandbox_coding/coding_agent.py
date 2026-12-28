"""A coding agent whose sandbox is a process sandbox on the rollout host (``local_sandbox.py``).

One episode is one small Python task in a temp directory. The policy works on it through tool calls (bash,
read_file, write_file, edit_file, run_tests, submit) served by the miles session server; when it submits, stops
calling tools or runs out of turns, context or time, hidden unit tests grade the workspace and set the reward.
A reply cut at the per-turn token cap (finish reason "length") runs nothing: the model is told and replies again.

    --custom-agent-function-path coding_agent.run_agent    (with coding_generate.generate and .reward_func)

Prompt records come from ``make_tasks.py``: the task travels in ``metadata["coding_task"]``.

Under ``--custom-agent-function-mode subproc`` every episode imports this module in a process of its own, so it
imports nothing heavy; what needs the rest of miles is in ``coding_generate.py``.

Env vars (the sandbox's own are in ``local_sandbox.py``):
  CODING_AGENT_MAX_TURNS          model turns per episode (default: 30)
  CODING_AGENT_MAX_CUT_REPLIES    consecutive replies cut at the token cap that end the episode (default: 3)
  CODING_AGENT_EPISODE_TIMEOUT_S  wall-clock cap of one episode's turns (default: 1800)
"""

import json
import logging
import os
import time
from typing import Any

import httpx
from local_sandbox import ISOLATION_ENV, ISOLATION_MODES, Sandbox, probe_isolation, resolve_isolation

logger = logging.getLogger(__name__)

TASK_KEY = "coding_task"
VISIBLE_TEST_PATTERN = "test_*.py"
HIDDEN_TEST_PATTERN = "hidden_test_*.py"
NUDGE = "Reply with a tool call. When the tests pass, call submit."
CUT_NOTICE = (
    "Your reply was cut at its length limit ({tokens} tokens) before a complete tool call, so nothing was run. "
    "Reply again with less text before the tool call, and change a long file in several smaller calls."
)

_MAX_TOOL_OUTPUT_CHARS = 3000
_MAX_REPLIES_WITHOUT_TOOL_CALL = 2
_CONTEXT_RESERVE_TOKENS = 256


def _tool(name: str, description: str, **parameters: str) -> dict:
    properties = {key: {"type": "string", "description": text} for key, text in parameters.items()}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(parameters)},
        },
    }


_PATH = "Path relative to the project directory."
TOOLS = [
    _tool("bash", "Run a shell command in the project directory and return its output.", command="The command."),
    _tool("read_file", "Return the content of a file.", path=_PATH),
    _tool(
        "write_file",
        "Create or overwrite a file with the given content.",
        path=_PATH,
        content="The complete new file content.",
    ),
    _tool(
        "edit_file",
        "Replace one exact occurrence of old_text in a file with new_text.",
        path=_PATH,
        old_text="Text to replace; must occur exactly once.",
        new_text="Replacement text.",
    ),
    _tool("run_tests", "Run the project's tests and return the result."),
    _tool("submit", "Finish the task and hand in the current state of the project."),
]
_TOOL_PARAMETERS = {tool["function"]["name"]: tool["function"]["parameters"]["required"] for tool in TOOLS}


async def execute_tool(sandbox: Sandbox, name: str, raw_arguments: Any) -> tuple[str, bool]:
    """Run one tool call; return the text of its tool message and whether the call was well-formed."""
    try:
        if name not in _TOOL_PARAMETERS:
            raise ValueError(f"unknown tool {name!r}; available tools: {', '.join(_TOOL_PARAMETERS)}")
        args = _parse_arguments(name, raw_arguments)
    except (ValueError, TypeError) as exc:  # json.JSONDecodeError is a ValueError
        return f"error: {exc}", False
    try:
        return await _run_tool(sandbox, name, args), True
    except (ValueError, OSError) as exc:  # a path the sandbox refuses, a missing file
        return f"error: {exc}", True


def _parse_arguments(name: str, raw: Any) -> dict[str, str]:
    args = raw if isinstance(raw, dict) else json.loads(raw or "{}")
    wrong = [key for key in _TOOL_PARAMETERS[name] if not isinstance(args, dict) or not isinstance(args.get(key), str)]
    if wrong:
        raise ValueError(f"missing or non-string argument(s): {', '.join(wrong)}")
    return args


async def _run_tool(sandbox: Sandbox, name: str, args: dict[str, str]) -> str:
    match name:
        case "bash":
            result = await sandbox.run_shell(args["command"], timeout_s=sandbox.command_timeout_s)
            status = (
                f"timed out after {sandbox.command_timeout_s} s"
                if result.timed_out
                else f"exit code {result.exit_code}"
            )
            return f"{_clip(result.output)}\n[{status}]".lstrip("\n")
        case "read_file":
            return _clip(sandbox.read_text(args["path"]))
        case "write_file":
            sandbox.write_text(args["path"], args["content"])
            return f"wrote {len(args['content'])} characters to {args['path']}"
        case "edit_file":
            text = sandbox.read_text(args["path"])
            count = text.count(args["old_text"]) if args["old_text"] else 0
            if count != 1:
                return f"error: old_text occurs {count} times in {args['path']}; it must occur exactly once"
            sandbox.write_text(args["path"], text.replace(args["old_text"], args["new_text"], 1))
            return f"edited {args['path']}"
        case "run_tests":
            report = await sandbox.run_tests(sandbox.workspace, VISIBLE_TEST_PATTERN)
            status = "timed out" if report.timed_out else f"{report.passed} of {report.total} tests passed"
            return f"{_clip(report.output.strip())}\n[{status}]".lstrip("\n")
        case "submit":
            return "submitted"


def _clip(text: str) -> str:
    if len(text) <= _MAX_TOOL_OUTPUT_CHARS:
        return text
    half = _MAX_TOOL_OUTPUT_CHARS // 2
    return f"{text[:half]}\n... [{len(text) - 2 * half} characters omitted] ...\n{text[-half:]}"


async def grade(sandbox: Sandbox, task: dict) -> tuple[int, int]:
    """(passed, total) of the hidden tests against the task's source files as the episode left them.

    The tests run in a directory of their own: the visible tests the model may have edited, and any other file it
    wrote, are not copied there."""
    # nothing the episode left running may watch the staging of the hidden tests or touch the test process
    sandbox.end_commands()
    grade_dir = sandbox.make_dir()
    for rel in task["files"]:
        if rel in task["visible_tests"]:
            continue
        try:
            sandbox.write_text(rel, sandbox.read_text(rel), root=grade_dir)
        except (ValueError, OSError):
            pass  # the model removed the file or put something else in its place: the tests that need it fail
    for rel, content in task["hidden_tests"].items():
        sandbox.write_text(rel, content, root=grade_dir)
    report = await sandbox.run_tests(grade_dir, HIDDEN_TEST_PATTERN)
    total = task["hidden_total"]
    # any other count means the run was not the task's tests: it ended early, or the code under test changed it
    return (report.passed if report.total == total else 0), total


def compute_reward(passed: int, total: int, baseline: int) -> float:
    """1 when every hidden test passes, else 0.3 x the share of the initially failing tests that pass now."""
    if passed == total:
        return 1.0
    return round(0.3 * max(passed - baseline, 0) / (total - baseline), 4)


async def run_agent(base_url, prompt, request_kwargs, metadata, api_key=None, **kwargs) -> dict:
    """One episode: `prompt` is the record's messages, `metadata["coding_task"]` its task."""
    task = metadata[TASK_KEY]
    isolation, _ = await resolve_isolation()
    t_start = time.monotonic()
    sandbox = Sandbox(isolation)
    try:
        for rel, content in task["files"].items():
            sandbox.write_text(rel, content)
        outcome = await _run_turns(
            sandbox,
            base_url=base_url,
            messages=[dict(message) for message in prompt],
            request_kwargs=request_kwargs or {},
            max_seq_len=metadata.get("max_seq_len"),
            api_key=api_key,
        )
        t_grade = time.monotonic()
        passed, total = await grade(sandbox, task)
        t_end = time.monotonic()
    finally:
        sandbox.close()
    return {
        "reward": compute_reward(passed, total, task["baseline_passed"]),
        "solved": passed == total,
        "tests_passed": passed,
        "tests_total": total,
        "task_id": task["id"],
        "sandbox_isolation": isolation,
        **outcome,
        # total_tool_time becomes Sample.non_generation_time
        "agent_metrics": {
            "total_tool_time": sandbox.exec_time,
            "eval_time": t_end - t_grade,
            "total_time": t_end - t_start,
        },
    }


async def _run_turns(
    sandbox: Sandbox,
    *,
    base_url: str,
    messages: list[dict],
    request_kwargs: dict,
    max_seq_len: int | None,
    api_key: str | None,
) -> dict:
    """Query the policy and run its tool calls until the episode ends; return why it ended and its counts."""
    max_turns = int(os.environ.get("CODING_AGENT_MAX_TURNS", 30))
    episode_timeout_s = int(os.environ.get("CODING_AGENT_EPISODE_TIMEOUT_S", 1800))
    deadline = time.monotonic() + episode_timeout_s
    max_cut_replies = int(os.environ.get("CODING_AGENT_MAX_CUT_REPLIES", 3))
    counts = dict.fromkeys(("turns", "tool_calls", "malformed_tool_calls", "cut_replies", "cut_tool_calls"), 0)
    replies_without_tool_call = consecutive_cut_replies = 0
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    async with httpx.AsyncClient(timeout=episode_timeout_s, headers=headers) as client:
        while True:
            if counts["turns"] >= max_turns:
                return {"exit_status": "max_turns", **counts}
            if time.monotonic() > deadline:
                return {"exit_status": "episode_timeout", **counts}
            response = await client.post(
                f"{base_url}/v1/chat/completions",
                json={"model": "default", "messages": messages, "tools": TOOLS, **request_kwargs, "stream": False},
            )
            if response.status_code == 400:
                # the session refuses the turn (it does not fit the context): the episode ends with what it has
                logger.warning(f"chat request refused: {response.text[:300]}")
                return {"exit_status": "session_refused", **counts}
            response.raise_for_status()
            body = response.json()
            reply = body["choices"][0]["message"]
            counts["turns"] += 1
            messages.append(reply)
            calls = reply.get("tool_calls") or []
            if body["choices"][0]["finish_reason"] == "length":
                # The reply stopped at the token cap. A call the engine parsed out of it is whatever had arrived (a
                # file's first half), so none is run; and it is not a reply that chose to call no tool.
                counts["cut_replies"] += 1
                counts["cut_tool_calls"] += len(calls)
                consecutive_cut_replies += 1
                if consecutive_cut_replies >= max_cut_replies:
                    return {"exit_status": "reply_cut", **counts}
                notice = CUT_NOTICE.format(tokens=body["usage"]["completion_tokens"])
                # every call gets its tool message, as after a reply that was run
                new_messages = [{"role": "tool", "content": notice, "tool_call_id": call["id"]} for call in calls]
                new_messages = new_messages or [{"role": "user", "content": notice}]
            else:
                consecutive_cut_replies = 0
                new_messages = []
                for call in calls:
                    name = call["function"]["name"]
                    text, well_formed = await execute_tool(sandbox, name, call["function"].get("arguments"))
                    counts["tool_calls"] += 1
                    counts["malformed_tool_calls"] += not well_formed
                    new_messages.append({"role": "tool", "content": text, "tool_call_id": call["id"]})
                    if name == "submit":
                        return {"exit_status": "submitted", **counts}
                replies_without_tool_call = 0 if calls else replies_without_tool_call + 1
                if replies_without_tool_call >= _MAX_REPLIES_WITHOUT_TOOL_CALL:
                    return {"exit_status": "no_tool_call", **counts}
                new_messages = new_messages or [{"role": "user", "content": NUDGE}]
            messages += new_messages
            if max_seq_len and not _next_turn_fits(body["usage"], new_messages, request_kwargs, max_seq_len):
                return {"exit_status": "context_limit", **counts}


def _next_turn_fits(usage: dict, new_messages: list[dict], request_kwargs: dict, max_seq_len: int) -> bool:
    """Whether the next turn fits the training row: this turn's tokens, the messages appended since (2 characters
    per token, below what code and logs tokenize to) and a full reply."""
    estimate = sum(len(message["content"]) // 2 + 16 for message in new_messages)
    reply = request_kwargs.get("max_tokens") or 0
    return usage["total_tokens"] + estimate + reply + _CONTEXT_RESERVE_TOKENS <= max_seq_len


async def preflight(args) -> None:
    """Fail the run before its first rollout if this host cannot run an episode's sandbox; fix its isolation mode."""
    isolation, failures = await resolve_isolation()
    if why_not := await probe_isolation(isolation):
        raise RuntimeError(f"{ISOLATION_ENV}={isolation} does not work on this host: {why_not}")
    # every episode, in this process or in an agent process it starts, runs in the mode checked here
    os.environ[ISOLATION_ENV] = isolation
    sandbox = Sandbox(isolation)
    try:
        sandbox.write_text("one.py", "def one():\n    return 1\n")
        sandbox.write_text(
            "test_one.py",
            "import unittest\nfrom one import one\n\n\nclass T(unittest.TestCase):\n"
            "    def test_one(self):\n        self.assertEqual(one(), 1)\n",
        )
        result = await sandbox.run_shell("python3 -c 'print(6 * 7)'", timeout_s=30)
        if result.exit_code != 0 or result.output.strip() != "42":
            raise RuntimeError(f"bash and python3 do not run in the {isolation} sandbox: {result}")
        report = await sandbox.run_tests(sandbox.workspace, VISIBLE_TEST_PATTERN)
        if (report.passed, report.total) != (1, 1):
            raise RuntimeError(f"the test runner does not run in the {isolation} sandbox: {report}")
        prompt_data = args.prompt_data if args is not None else None
        exposed = prompt_data and (await sandbox.run(["head", "-c", "1", prompt_data], timeout_s=30)).exit_code == 0
    finally:
        sandbox.close()
    if exposed and sandbox.uid is not None:
        raise RuntimeError(
            f"the sandbox uid can read {prompt_data}, which holds the hidden tests of every task: chmod 600 it "
            "(make_tasks.py writes it that way), or keep it in a directory other users cannot enter"
        )
    line = f"coding sandbox isolation: {isolation} ({ISOLATION_MODES[isolation]})"
    if exposed:
        line += f"; commands can read the hidden tests of every task in {prompt_data}"
    if isolation == next(iter(ISOLATION_MODES)):
        logger.info(line)
    else:
        logger.warning(f"{line}; stronger modes that failed here: {failures}" if failures else line)
