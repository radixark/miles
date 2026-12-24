"""Multi-turn geo3k VLM rollout driven through the TITO session server.

Bridges `env_geo3k` onto OpenAI `/v1/chat/completions` for the token-space recipe
(`--multimodal-token-space-processing` with `--use-session-server`). Template rendering,
incremental media expansion, routing replay (R3), and `--max-seq-len` truncation stay in the
session server.
"""

from __future__ import annotations

import json
import logging
import time
from copy import copy
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import httpx
from examples.geo3k_vlm.multi_turn.base_env import DEFAULT_ENV_MODULE, build_env, load_env_module
from pydantic import Field

from miles.rollout.agentic.session import openai_session_url
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_hub import agentic_tool_call
from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.function_registry import load_function
from miles.utils.http_utils import _post, _rollout_client
from miles.utils.media_refs import materialize_media_ref
from miles.utils.retry_utils import NonRetryableError
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

_GEO3K_GROUND_TRUTH_KEY = "_geo3k_ground_truth"
_GEO3K_MAX_TURNS_KEY = "_geo3k_max_turns"
_GEO3K_ENV_PATH_KEY = "_geo3k_env_path"
_GEO3K_EPISODE_VALID_KEY = "_geo3k_episode_valid"
_GEO3K_CONTEXT_REFUSED_KEY = "_geo3k_context_refused"
_TRANSIENT_METADATA_KEYS = (
    _GEO3K_GROUND_TRUTH_KEY,
    _GEO3K_MAX_TURNS_KEY,
    _GEO3K_ENV_PATH_KEY,
    _GEO3K_EPISODE_VALID_KEY,
    _GEO3K_CONTEXT_REFUSED_KEY,
)

# exact phrase emitted by miles/rollout/session/request_args.py:assert_room_for_reply
_CONTEXT_LENGTH_REFUSAL_PHRASE = "maximum context length is"


class _Geo3kConfigError(NonRetryableError, ValueError):
    """Configuration or contract mismatch that would fail every rollout group if retried."""


class Geo3kAgentConfig(BaseConfig):
    max_turns: A[int, Field(ge=1), Arg()]
    rollout_interaction_env_path: A[str, Arg()] = DEFAULT_ENV_MODULE


async def _post_session_chat(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
) -> Any:
    """Send a single direct `/v1/chat/completions` attempt without retries or distributed-post replay.

    Bypasses `http_utils.post()`'s `--use-distributed-post` actor-to-local fallback: inside a TITO session,
    replaying a failed or disconnected chat POST can commit a second root in the session tree.
    """
    return await _post(_rollout_client(), url, payload, max_retries=1, headers=headers)


def _normalize_media_part(part: Any) -> Any:
    """Normalize supported HuggingFace multimodal parts (currently `image`) to OpenAI chat parts."""
    if not isinstance(part, dict) or part.get("type") != "image":
        return part
    source = part.get("image")
    if source is None:
        return part
    if isinstance(source, dict) and "url" in source:
        media_url = dict(source)
    else:
        url = source if isinstance(source, str) else materialize_media_ref(source, media_dir=None, inline=True)
        media_url = {"url": url}
    if part.get("detail") is not None:
        media_url.setdefault("detail", part["detail"])
    return {"type": "image_url", "image_url": media_url}


def _to_openai_message(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get("content")
    if not isinstance(content, list):
        return dict(message)
    return {**message, "content": [_normalize_media_part(part) for part in content]}


def _to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_to_openai_message(message) for message in messages]


def _extract_env_response_text(assistant_message: dict[str, Any]) -> str:
    """Extract text for `env.step()`, preferring structured `tool_calls` authoritatively when present."""
    content = assistant_message.get("content") or ""
    tool_calls = assistant_message.get("tool_calls") or []
    if not tool_calls:
        return content

    synthesized_calls = []
    for tool_call in tool_calls:
        tool_function = tool_call.get("function") or {}
        tool_name = tool_function.get("name")
        if not tool_name:
            continue
        raw_arguments = tool_function.get("arguments", {})
        if isinstance(raw_arguments, str):
            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError:
                arguments = raw_arguments
        else:
            arguments = raw_arguments
        payload = json.dumps({"name": tool_name, "arguments": arguments})
        synthesized_calls.append(f"<tool_call>{payload}</tool_call>")
    if not synthesized_calls:
        return content
    return "\n".join(synthesized_calls)


def _build_observation_messages(
    assistant_message: dict[str, Any],
    formatted_observation: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build OpenAI continuation message(s) matching the TITO `roles_after` contract.

    When SGLang's tool-call parser populated `assistant_message["tool_calls"]`, every pending
    `tool_call_id` must be answered with `role="tool"`; otherwise keep the formatted `role="user"` message.
    """
    openai_observation = _to_openai_message(formatted_observation)
    tool_calls = assistant_message.get("tool_calls") or []
    if not tool_calls:
        return [openai_observation]

    # env_geo3k executes the last tool call in the turn; attach the observation there and
    # answer earlier pending calls with an empty string so every tool_call_id is closed.
    last_index = len(tool_calls) - 1
    tool_messages: list[dict[str, Any]] = []
    for index, tool_call in enumerate(tool_calls):
        tool_message: dict[str, Any] = {
            "role": "tool",
            "content": openai_observation.get("content", "") if index == last_index else "",
        }
        if tool_call.get("id") is not None:
            tool_message["tool_call_id"] = tool_call["id"]
        tool_messages.append(tool_message)
    return tool_messages


def _is_context_length_refusal(response: httpx.Response) -> bool:
    """Return True when HTTP 400 is the session server's `--max-seq-len` context-length refusal."""
    return response.status_code == 400 and _CONTEXT_LENGTH_REFUSAL_PHRASE in response.text


async def run_agent(
    base_url: str,
    prompt: list[dict[str, Any]],
    request_kwargs: dict[str, Any],
    metadata: dict[str, Any],
    api_key: str | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Run one multi-turn geo3k episode against a Miles TITO session server.

    Args:
        `base_url`: Session-scoped base URL from `OpenAIEndpointTracer`.
        `prompt`: Initial chat messages from `Dataset` without `--apply-chat-template`.
        `request_kwargs`: Per-request sampling options filtered by `build_chat_request_kwargs`.
        `metadata`: Sample metadata carrying `_geo3k_ground_truth`, `_geo3k_max_turns`, and `_geo3k_env_path`.
        `api_key`: Optional bearer token when `--session-server-auth` is enabled.

    Returns:
        Picklable summary with `turns_completed`, `tool_calls_executed`, `last_tool_score`, `last_finish_reason`, and `agent_metrics`.
    """
    if not isinstance(prompt, list):
        raise ValueError(
            "geo3k session_rollout requires message-list prompts (omit --apply-chat-template so the "
            f"session server renders the chat template); got {type(prompt).__name__}."
        )

    max_turns = metadata.get(_GEO3K_MAX_TURNS_KEY)
    if max_turns is None or max_turns < 1:
        raise ValueError(f"max_turns must be a positive integer (pass --max-turns); got {max_turns!r}.")

    messages = _to_openai_messages(prompt)
    chat_url = f"{openai_session_url(base_url)}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    base_payload = {key: value for key, value in request_kwargs.items() if key not in ("messages", "stream")}
    if "tools" not in base_payload and metadata.get("tools"):
        base_payload["tools"] = metadata["tools"]
    base_payload.setdefault("model", "default")
    base_payload["stream"] = False

    env_module = load_env_module(metadata.get(_GEO3K_ENV_PATH_KEY))
    env = build_env(
        env_module,
        SimpleNamespace(label=metadata.get(_GEO3K_GROUND_TRUTH_KEY)),
        SimpleNamespace(max_turns=max_turns),
    )

    turns_completed = 0
    tool_calls_executed = 0
    last_tool_score: float | None = None
    last_finish_reason: str | None = None
    context_refused = False
    total_tool_time_s = 0.0

    try:
        env.reset()
        for turn_index in range(max_turns):
            payload = {**base_payload, "messages": messages}
            try:
                completion = await _post_session_chat(chat_url, payload, headers=headers)
            except httpx.HTTPStatusError as exc:
                # preserve committed earlier turns when --session-fit-max-seq-len refuses an overflowing later turn
                if turns_completed > 0 and _is_context_length_refusal(exc.response):
                    logger.info(
                        "Turn %d refused by session max_seq_len guard; keeping %d completed turn(s)",
                        turn_index + 1,
                        turns_completed,
                    )
                    context_refused = True
                    last_finish_reason = "length"
                    break
                raise

            choice = completion["choices"][0]
            assistant_message = choice["message"]
            finish_reason = choice["finish_reason"]
            last_finish_reason = finish_reason
            turns_completed += 1

            # keep assistant_message verbatim so TITO prefix verification matches server records
            messages.append(assistant_message)

            if finish_reason in ("length", "abort"):
                break

            response_text = _extract_env_response_text(assistant_message)
            step_start_s = time.monotonic()
            observation, episode_done, step_outcome = env.step(response_text)
            total_tool_time_s += time.monotonic() - step_start_s

            if step_outcome.get("tool_executed"):
                tool_calls_executed += 1
                if "score" in step_outcome:
                    last_tool_score = step_outcome["score"]

            # avoid appending an observation with no following turn to expand its media placeholders
            if episode_done or turn_index + 1 >= max_turns:
                break

            messages.extend(_build_observation_messages(assistant_message, env.format_observation(observation)))
    finally:
        try:
            env.close()
        except Exception:
            logger.warning("Failed to close geo3k interaction environment", exc_info=True)

    return {
        _GEO3K_EPISODE_VALID_KEY: last_finish_reason != "abort",
        _GEO3K_CONTEXT_REFUSED_KEY: context_refused,
        "turns_completed": turns_completed,
        "tool_calls_executed": tool_calls_executed,
        "last_tool_score": last_tool_score,
        "last_finish_reason": last_finish_reason,
        "agent_metrics": {"total_tool_time": total_tool_time_s},
    }


def _resolve_agent_function(input: GenerateFnInput) -> Any:
    agent_function_path = input.sample.agent_function_path or input.args.custom_agent_function_path
    if not agent_function_path:
        raise _Geo3kConfigError(
            "geo3k session_rollout requires --custom-agent-function-path (or Sample.agent_function_path) to be set."
        )
    try:
        agent_function = load_function(agent_function_path)
    except Exception as exc:
        raise _Geo3kConfigError(f"Failed to load custom agent function {agent_function_path!r}: {exc}") from exc
    if not callable(agent_function):
        raise _Geo3kConfigError(f"Custom agent function {agent_function_path!r} is not callable.")
    return agent_function


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    """Delegate geo3k rollouts to `agentic_tool_call.generate` with ground truth and turn limits attached."""
    agent_function = _resolve_agent_function(input)
    if agent_function is not run_agent:
        return await agentic_tool_call.generate(input)

    if input.args.apply_chat_template:
        raise _Geo3kConfigError(
            "geo3k session_rollout requires --apply-chat-template to be unset: the session server renders "
            "the chat template from message dicts."
        )
    agent_config = (input.sample.metadata or {}).get("agent_config")
    if agent_config is not None and not isinstance(agent_config, dict):
        raise _Geo3kConfigError(f"sample.metadata['agent_config'] must be a dict; got {type(agent_config).__name__}.")
    agent_config = agent_config or {}
    max_turns = agent_config.get("max_turns", input.args.max_turns)
    env_path = agent_config.get("rollout_interaction_env_path", input.args.rollout_interaction_env_path)
    if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
        raise _Geo3kConfigError(f"--max-turns must be a positive integer; got {max_turns!r}.")
    if not isinstance(input.sample.prompt, list):
        raise _Geo3kConfigError(
            "geo3k session_rollout requires message-list prompts (omit --apply-chat-template so the "
            f"session server renders the chat template); got {type(input.sample.prompt).__name__}."
        )
    try:
        env_module = load_env_module(env_path)
    except Exception as exc:
        raise _Geo3kConfigError(f"Failed to load rollout interaction env {env_path!r}: {exc}") from exc
    if not callable(
        getattr(env_module, "build_env", None)
    ):  # config-access-exempt: dynamically loaded env plugin module checked for build_env factory
        raise _Geo3kConfigError(f"Rollout interaction env {env_path!r} has no callable `build_env`.")

    # shallow-copy Sample so transient metadata never mutates caller-owned input.sample;
    # strip private handshake keys up front so caller metadata cannot forge episode completion
    base_metadata = {
        key: value for key, value in (input.sample.metadata or {}).items() if key not in _TRANSIENT_METADATA_KEYS
    }
    sample = copy(input.sample)
    sample.metadata = {
        **base_metadata,
        _GEO3K_GROUND_TRUTH_KEY: input.sample.label,
        _GEO3K_MAX_TURNS_KEY: max_turns,
        _GEO3K_ENV_PATH_KEY: env_path,
    }

    output = await agentic_tool_call.generate(replace(input, sample=sample))

    returned_samples = output.samples if isinstance(output.samples, list) else [output.samples]
    for returned_sample in returned_samples:
        episode_valid = bool(returned_sample.metadata.pop(_GEO3K_EPISODE_VALID_KEY, False))
        context_refused = bool(returned_sample.metadata.pop(_GEO3K_CONTEXT_REFUSED_KEY, False))
        for key in _TRANSIENT_METADATA_KEYS:
            returned_sample.metadata.pop(key, None)
        if returned_sample.status == Sample.Status.ABORTED:
            continue
        if not episode_valid:
            returned_sample.status = Sample.Status.ABORTED
        elif context_refused and returned_sample.status == Sample.Status.COMPLETED:
            returned_sample.status = Sample.Status.TRUNCATED
    return output


# Follow the tau2_generate.py hook split: `generate` reuses `agentic_tool_call.generate.add_arguments`
# verbatim so mixed-dataset runs registering both generators never hit partial flag overlap, while
# `run_agent` owns Geo3k's disjoint CLI flags (`--max-turns`, `--rollout-interaction-env-path`).
run_agent.config_class = Geo3kAgentConfig
generate.add_arguments = agentic_tool_call.generate.add_arguments
# delegates to agentic_tool_call.generate, which honors Sample.agent_function_path and Sample.max_seq_len
generate.reads_sample_agent_fields = True
