"""Drive a shared OpenEnv server through Miles' captured model session."""

import asyncio
import json
import logging
import os
import random
import re
from contextlib import asynccontextmanager
from pathlib import Path

import httpx

from examples.experimental.beam_swe.rollout import agent
from examples.experimental.openenv import openenv_agent_function as openenv
from openai import AsyncOpenAI, BadRequestError

from miles.rollout.agentic.rollout_limits import rollout_semaphore
from miles.rollout.agentic.session import openai_session_url

logger = logging.getLogger(__name__)

_SYSTEM = (
    "Fix the described issue in the repository in the current working directory. "
    "Use the bash tool to inspect and edit files, then test your changes. "
    "Do not clone another checkout. Finish with a short summary."
)
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command in the task container.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    }
]


class ContractViolation(Exception):
    """The server graded an episode against this recipe's verifier contract; the task repeats it every time."""


def _frozen_split():
    split_path = os.getenv("BEAM_SWE_SPLIT_JSON")
    selection = json.loads(
        (Path(split_path) if split_path else Path(__file__).parents[1] / "data/mypy-full-split.json").read_text()
    )
    groups = []
    for name in ("train", "val", "excluded"):
        values = selection.get(name, [] if name == "excluded" else None)
        if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
            raise ValueError("Frozen split must contain task ID lists")
        groups.append(set(values))
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise ValueError("Frozen split memberships must be disjoint")
    return selection


def _validate_task(metadata):
    split = metadata.get("split")
    allowed = {"train"}
    if os.getenv("BEAM_SWE_ALLOW_HELDOUT_EVAL") == "1":
        allowed.add("heldout")
    if split not in allowed:
        raise ValueError("Task split is not enabled")
    selection = _frozen_split()
    task = metadata.get("instance_id")
    if task not in selection["train" if split == "train" else "val"]:
        raise ValueError("Task is not in the frozen split")
    return task


def _context_output_budget(error):
    """Extract remaining output capacity from SGLang's total-token rejection."""
    if error.status_code != 400 or not isinstance(error.body, (dict, list, str)):
        return None
    match = re.search(
        r"maximum context length of (\d+) tokens.*?total of (\d+) tokens: "
        r"(\d+) tokens from the input messages and (\d+) tokens for the completion",
        json.dumps(error.body).lower(),
    )
    if match is None:
        return None
    limit, total, prompt, requested = map(int, match.groups())
    available = limit - prompt - 1
    if requested <= 0 or total != prompt + requested or total <= limit or available <= 0:
        return None
    return min(requested, available)


def _input_context_exhausted(error):
    """Recognize numeric rejections where the input fills the model context."""
    if error.status_code != 400 or not isinstance(error.body, (dict, list, str)):
        return False
    message = json.dumps(error.body).lower()
    match = re.search(r"the input \((\d+) tokens\).*?context length \((\d+) tokens\)", message)
    if match is not None:
        prompt, limit = map(int, match.groups())
        return limit > 0 and prompt >= limit
    match = re.search(
        r"maximum context length of (\d+) tokens.*?total of (\d+) tokens: "
        r"(\d+) tokens from the input messages and (\d+) tokens for the completion",
        message,
    )
    if match is None:
        return False
    limit, total, prompt, requested = map(int, match.groups())
    return limit > 0 and prompt >= limit and total == prompt + requested


async def _complete(policy, messages, request_kwargs):
    """Correct one rejected output budget without truncating or replaying a response."""
    request = {"model": os.getenv("AGENT_MODEL_NAME", "model"), "messages": messages, "tools": _TOOLS}
    try:
        return await policy.chat.completions.create(**request, extra_body=request_kwargs)
    except BadRequestError as error:
        budget = _context_output_budget(error)
        if budget is None or any(key in request_kwargs for key in ("max_completion_tokens", "max_new_tokens")):
            raise
        # The server's measured remaining context overrides the requested output
        # budget only after a total-token rejection. Session defaults stay unchanged.
        corrected = {**request_kwargs, "max_tokens": budget}
        logger.info("Retrying rejected context budget with max_tokens=%d", budget)
    # Only the rejected request is corrected, once. A second failure propagates.
    return await policy.chat.completions.create(**request, extra_body=corrected)


@asynccontextmanager
async def _open_task(env_cls, url, message_timeout, task):
    """A full server can reject the socket on connect or on the first reset."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + openenv._CAPACITY_MAX_WAIT_S
    started = False
    while True:
        try:
            async with env_cls(base_url=url, message_timeout_s=message_timeout) as environment:
                reset = await environment.reset(task_id=task)
                if not reset.observation.success or reset.observation.task_id != task:
                    raise RuntimeError("OpenEnv did not reset the requested task")
                started = True
                yield environment, reset.observation.instruction
                return
        except Exception as error:
            # Reopening after a model turn would replay actions in a different sandbox.
            if started or not openenv._is_retryable_env_error(error):
                raise
            delay = random.uniform(*openenv._CAPACITY_BACKOFF_S)
            if loop.time() + delay >= deadline:
                raise
            await asyncio.sleep(delay)


async def _episode(policy, environment, action_cls, instruction, request_kwargs, max_turns):
    messages = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": instruction}]
    tool_count = 0
    end_reason = "max_turns"
    for _ in range(max_turns):
        try:
            completion = await _complete(policy, messages, request_kwargs)
        except BadRequestError as error:
            if not _input_context_exhausted(error):
                raise
            # Further generation cannot fit. Grade the existing patch without
            # truncating history or replacing the canonical verifier result.
            end_reason = "context_exhausted"
            break
        choice = completion.choices[0]
        message = choice.message
        messages.append(message.model_dump(exclude_none=True))
        if choice.finish_reason == "length":
            end_reason = "length"
            break
        if not message.tool_calls:
            end_reason = "complete"
            break
        for tool in message.tool_calls:
            try:
                if tool.function.name != "bash":
                    raise ValueError("Expected the bash tool")
                command = json.loads(tool.function.arguments)["command"]
                if not isinstance(command, str):
                    raise ValueError("Tool command must be text")
            except (ValueError, KeyError, TypeError):
                # A malformed model action is policy feedback, not a server failure.
                output = 'Invalid tool call. Use bash with a JSON object containing a string "command".'
            else:
                result = await environment.step(action_cls(action_type="exec", command=command))
                if result.observation.error:
                    raise RuntimeError("OpenEnv command transport failed")
                tool_count += 1
                output = result.observation.output or "(no output)"
            messages.append({"role": "tool", "tool_call_id": tool.id, "content": output[:20000]})
    result = await environment.step(action_cls(action_type="evaluate"))
    # no verdict: the scoring step itself failed, which another episode may not repeat
    if not result.observation.success or result.observation.error or result.reward is None:
        raise RuntimeError("Missing successful verifier execution")
    if result.observation.info.get("harness") != "tests/test.sh":
        raise ContractViolation("The server graded the task without its tests/test.sh")
    output = {"status": "completed", "reward": result.reward, "tool_calls": tool_count, "end_reason": end_reason}
    try:
        agent._reward(output)
    except ValueError as error:
        raise ContractViolation(str(error)) from None
    return output


async def _wait_for_openenv(url, timeout=120, retry_interval=2):
    """Wait for transport recovery before creating a scored sandbox episode."""
    async with asyncio.timeout(timeout), httpx.AsyncClient(timeout=5) as client:
        while True:
            try:
                response = await client.get(f"{url.rstrip('/')}/health")
                response.raise_for_status()
                return
            except httpx.HTTPError:
                await asyncio.sleep(retry_interval)


async def preflight(args):
    """Fail the run before its first rollout if no episode could start from this host."""
    del args
    from tbench2_env import Tbench2Action, Tbench2Env  # noqa: F401  # every episode imports them

    _frozen_split()
    url = os.environ["OPENENV_ENV_URL"]
    try:
        await _wait_for_openenv(url)
    except TimeoutError:
        raise RuntimeError(f"No healthy OpenEnv server at {url}") from None


async def run(base_url, prompt, request_kwargs=None, metadata=None, **kwargs):
    """Keep model calls in Miles; failed server episodes are excluded from training."""
    del prompt, kwargs
    task = _validate_task(metadata or {})
    url = os.environ["OPENENV_ENV_URL"]
    max_turns = int(os.getenv("OPENENV_MAX_TURNS", "30"))
    if max_turns < 1:
        raise ValueError("OPENENV_MAX_TURNS must be positive")
    message_timeout = int(os.getenv("OPENENV_MESSAGE_TIMEOUT_S", "2100"))
    if message_timeout < 1:
        raise ValueError("OPENENV_MESSAGE_TIMEOUT_S must be positive")
    # The environment client is needed only on rollout workers, not CPU-only launcher checks.
    from tbench2_env import Tbench2Action, Tbench2Env

    async with rollout_semaphore("beam-swe-openenv", int(os.getenv("BEAM_SWE_CONCURRENCY", "64"))):
        try:
            await _wait_for_openenv(url)
            async with (
                AsyncOpenAI(
                    base_url=openai_session_url(base_url), api_key="EMPTY", timeout=1200, max_retries=0
                ) as policy,
                asyncio.timeout(5400),
                _open_task(Tbench2Env, url, message_timeout, task) as (environment, instruction),
            ):
                return await _episode(policy, environment, Tbench2Action, instruction, request_kwargs or {}, max_turns)
        except ContractViolation as error:
            # Miles logs an exception of the agent function and goes on, so the status carries it to generate.
            return {"status": "contract_violation", "error": str(error)}
        except Exception as error:
            # Isolate an episode failure; never turn transport errors into a task reward.
            # Exception text can contain the disposable Miles session URL.
            logger.warning("OpenEnv episode failed before completion: %s", type(error).__name__)
            return {"status": "sandbox_failed", "error_type": type(error).__name__}
