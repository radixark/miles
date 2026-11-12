"""In-process Harbor agent function for ``agentic_tool_call.generate``.

Runs one Harbor trial inside the rollout worker: build a ``TrialConfig`` from
the sample, ``Trial.run()`` it, and hand the verdict back as sample metadata.
Nothing sits between the worker and Harbor -- no agent server -- so this needs a
sandbox backend the worker can drive over the network (``HARBOR_ENV_TYPE`` =
``e2b`` for E2B Cloud or a self-hosted E2B-compatible endpoint, ``daytona``, ``modal``, ...).
The local ``docker`` backend needs a Docker daemon next to ``Trial.run()``;
for that, keep the agent server (``examples/swe-agent-harbor-docker``).

Which Harbor: the ``harbor-miles-*`` branch of harbor-framework/harbor (see
the README for the install line). Of what that branch adds on top of upstream,
this path uses:

  needed        terminus-2 ``response_length_exceeded_policy`` (upstream
                salvages a truncated reply as a full assistant turn, which the
                TITO session server rejects); ``MaxSeqLenExceededError`` /
                ``SingleTurnMaxSeqLenExceededError`` (mapped to
                ``SequenceLengthLimitExceeded`` below); the ``max_seq_len``
                check in ``Chat`` and mini-swe-agent's ``poll_steps``.
  useful        mini-swe-agent's output/trajectory caps and per-step timing
                (``agent_metrics``); claude-code's ``n_steps``.
  not used      ``agent_server/``, the dashboard, the docker egress-control
                and network-prune patches, the daytona create jitter, the
                critic agents, S3 upload, adapters.

Env vars (read on the rollout worker):
  HARBOR_TASKS_DIR       directory holding one Harbor task dir per
                         ``metadata.instance_id`` (required)
  HARBOR_ENV_TYPE        Harbor ``EnvironmentType`` value (required; no default
                         -- it decides whose quota a run spends)
  HARBOR_ENV_KWARGS      JSON object passed as ``EnvironmentConfig.kwargs``
                         (backend-specific, e.g. Daytona's auto_snapshot)
  E2B_API_KEY_FILE / DAYTONA_API_KEY_FILE / ...
                         the launcher forwards the provider key by file PATH;
                         the worker resolves it into the SDK's env var here
                         (raises if neither the var nor a usable file exists)
  HARBOR_TRIALS_DIR      where Harbor writes trial dirs (default /tmp/harbor_trials)
  AGENT_TIMEOUT          Harbor's per-trial agent timeout in seconds; the
                         wall-clock cap AGENT_TRIAL_TIMEOUT (default 7200) sits
                         above it and scores the trial 0 if Harbor never returns
  AGENT_MODEL_NAME       model name handed to the agent (default "model")
  AGENT_MAX_INPUT_TOKENS / AGENT_MAX_OUTPUT_TOKENS, HARBOR_MAX_SEQ_LEN,
  HARBOR_AGENT_MAX_ITERATIONS, HARBOR_RESPONSE_LENGTH_POLICY,
  HARBOR_TERMINUS_2_ENABLE_SUMMARIZE, HARBOR_TERMINUS_2_LINEAR_HISTORY,
  HARBOR_OVERRIDE_CPUS, HARBOR_OVERRIDE_MEMORY_MB,
  HARBOR_CPU_ENFORCEMENT_POLICY, HARBOR_MEMORY_ENFORCEMENT_POLICY,
  HARBOR_TIMEOUT_MULTIPLIER,
  HARBOR_VERIFIER_TIMEOUT_SEC, HARBOR_ENV_BUILD_TIMEOUT_MULTIPLIER,
  HARBOR_AGENT_ALLOWED_HOSTS
                         same meaning as on the agent server
  HARBOR_OVERRIDE_STORAGE_MB
                         per-sandbox disk, Harbor's ``override_storage_mb``
  HARBOR_AGENT_IMPORT_PATH
                         ``module:Class`` Harbor builds instead of the agent
                         registered under ``agent_name``
  HARBOR_AGENT_KWARGS    JSON object added to ``AgentConfig.kwargs``; a key the
                         binding sets is refused
  HARBOR_VERIFIER_IMPORT_PATH / HARBOR_VERIFIER_KWARGS
                         a Harbor verifier class, and its JSON kwargs, run in
                         place of the task's ``tests/``
  HARBOR_CUA_COORDINATE_SPACE
                         ``normalized_0_999`` makes Harbor's generic computer
                         provider prompt for, and rescale, clicks on a 0..999
                         grid; unset leaves Harbor as it is
  HARBOR_CUA_DESKTOP     ``existing`` makes computer-1 drive the desktop its
                         image already runs on ``:1``: no Xvfb, XFCE, VNC or
                         Chromium, liveness from the X socket, PNG screenshots,
                         and zoom and the browser actions refused; unset leaves
                         Harbor as it is. With it:
    HARBOR_CUA_SETTLE_SEC
                         seconds to wait after each screen-changing action
                         (default 2.0)
    HARBOR_CUA_SCREENSHOT_SIZE
                         ``WIDTHxHEIGHT`` the screenshot is resized to in the
                         sandbox (default: the desktop's own size)
    HARBOR_CUA_CAPTURE_COMMAND
                         shell command run in the sandbox as ``<command> <png>
                         [<width> <height>]`` to write the screenshot, the size
                         passed only with HARBOR_CUA_SCREENSHOT_SIZE (default:
                         ImageMagick's ``import`` and ``convert``)
    HARBOR_CUA_KEEP_SCREENSHOTS
                         most screenshots one request carries, the current
                         one included (default: Harbor's own trimming)

Failure semantics: a verdict is returned as-is. A trial the policy cannot have
failed is discarded with ``InfraAbort``: one that failed before its agent
started (``SandboxUnavailable``, ``AgentSetupFailed``), or one whose in-process
agent lost the model service (``ServerUnreachable``). Every other episode that ends
without a verdict scores 0 with a named ``exit_status`` (``TimeLimitExceeded``,
``SequenceLengthLimitExceeded``, ``AgentError``), matching the agent-server
path. Setup errors raise instead, which aborts only this sample: ``preflight``
has already checked, before the first rollout, the setup every trial on this
host shares, so an error here belongs to this sample, such as a row whose task
dir is missing.
"""

import asyncio
import importlib
import json
import logging
import math
import os
import re
import shlex
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any

from aenv_cli import preflight_aenv

from miles.rollout.agentic.agent_function import InfraAbort
from miles.rollout.agentic.credentials import PROVIDER_CREDENTIALS, resolve_provider, resolve_provider_api_key
from miles.rollout.agentic.session import openai_session_url
from miles.utils.retry_utils import NonRetryableError

logger = logging.getLogger(__name__)

_OWN_WORKER_ENV = ("HARBOR_*", "AGENT_*")
_MODULE_IMPORT_PATH_VARS = ("HARBOR_AGENT_IMPORT_PATH", "HARBOR_VERIFIER_IMPORT_PATH")

_DEFAULT_AGENT_TRIAL_TIMEOUT_S = 7200
_SAFE_INSTANCE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# Harbor exception class names -> the exit_status vocabulary the reward path reads.
_TIMEOUT_EXCEPTIONS = {"AgentTimeoutError", "VerifierTimeoutError", "EnvironmentStartTimeoutError"}
_OUTPUT_LIMIT_EXCEPTIONS = {"MaxSeqLenExceededError", "SingleTurnMaxSeqLenExceededError"}
_MODEL_SERVICE_EXCEPTIONS = {"APIConnectionError", "ServiceUnavailableError"}


def __getattr__(name: str) -> tuple[str, ...]:
    if name != "WORKER_ENV":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return (*_OWN_WORKER_ENV, *(p for var in _MODULE_IMPORT_PATH_VARS for p in _imported_worker_env(var)))


def _imported_worker_env(var: str) -> tuple[str, ...]:
    module_name = os.getenv(var, "").strip().partition(":")[0]
    if not module_name:
        return ()
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise NonRetryableError(
            f"{var} names {module_name}, which does not import in this process: {exc!r}. "
            "In worker mode the rollout host needs harbor and the agent and verifier modules too."
        ) from exc
    return tuple(getattr(module, "WORKER_ENV", ()))  # config-access-exempt: a recipe module may declare no env


def _trial_timeout_s() -> int:
    """The wall-clock cap run() puts on one trial; the longest a trial can live."""
    return int(os.environ.get("AGENT_TRIAL_TIMEOUT", _DEFAULT_AGENT_TRIAL_TIMEOUT_S))


def _env_flag(var: str) -> bool:
    return os.getenv(var, "false").lower() in ("1", "true", "t")


def _env_int(var: str) -> int | None:
    raw = os.getenv(var)
    return int(raw) if raw else None


def _allowed_hosts(var: str) -> list[str]:
    return [host for host in re.split(r"[,\s]+", os.getenv(var, "")) if host]


_NORMALIZED_GRID = 1000
_NEEDS_POINT = frozenset(
    {
        "click",
        "double_click",
        "triple_click",
        "right_click",
        "mouse_down",
        "mouse_up",
        "mouse_move",
        "drag",
        "type_text_at",
    }
)
_coordinate_space_applied = False


def _scalar_pair(action: dict[str, Any], x_key: str, y_key: str) -> tuple[Any, Any]:
    x, y = action.get(x_key), action.get(y_key)
    if isinstance(x, list) and len(x) == 2 and (y is None or y == x):
        return x[0], x[1]
    if isinstance(x, list) and len(x) == 1 and isinstance(y, list) and len(y) == 1:
        return x[0], y[0]
    return x, y


def _read_list_points(action, reply: str) -> None:
    from harbor.agents.computer_1.providers.generic import _coerce_int, _extract_json_object

    raw = json.loads(_extract_json_object(reply)[0])["action"]
    coordinate = raw.get("coordinate")
    if raw.get("x") is None and isinstance(coordinate, list) and len(coordinate) == 2:
        raw = {**raw, "x": coordinate[0], "y": coordinate[1]}
    for x_key, y_key in (("x", "y"), ("end_x", "end_y")):
        x, y = _scalar_pair(raw, x_key, y_key)
        setattr(action, x_key, _coerce_int(x))
        setattr(action, y_key, _coerce_int(y))


def _missing_point(action) -> str:
    if action.type in _NEEDS_POINT and None in (action.x, action.y):
        return '"x" and "y"'
    if action.type == "drag" and None in (action.end_x, action.end_y):
        return '"end_x" and "end_y"'
    return ""


def apply_coordinate_space() -> None:
    """Patch Harbor's generic computer provider for the coordinate space in ``HARBOR_CUA_COORDINATE_SPACE``."""
    global _coordinate_space_applied
    space = os.getenv("HARBOR_CUA_COORDINATE_SPACE", "").strip()
    if not space or _coordinate_space_applied:
        return
    if space != "normalized_0_999":
        raise ValueError(f"HARBOR_CUA_COORDINATE_SPACE={space!r}; the only supported value is normalized_0_999")
    from harbor.agents.computer_1.providers.base import ModelStep
    from harbor.agents.computer_1.providers.generic import GenericJsonProvider
    from harbor.agents.computer_1.runtime import CoordinateSpace

    from_agent = GenericJsonProvider.from_agent.__func__
    parse = GenericJsonProvider.parse

    def from_agent_on_grid(cls, agent):
        provider = from_agent(cls, agent)
        provider.desktop_width = provider.desktop_height = _NORMALIZED_GRID
        return provider

    def parse_on_grid(self, llm_response):
        step = parse(self, llm_response)
        if step.action is None:
            return step
        _read_list_points(step.action, llm_response.content)
        if missing := _missing_point(step.action):
            return ModelStep(
                needs_retry=True,
                feedback=f'ERROR: a {step.action.type!r} action needs integer {missing}, e.g. "x": 500, "y": 300',
                llm_response=llm_response,
            )
        step.action.source = CoordinateSpace.NORMALIZED_0_999.value
        return step

    GenericJsonProvider.from_agent = classmethod(from_agent_on_grid)
    GenericJsonProvider.parse = parse_on_grid
    _coordinate_space_applied = True


_BROWSER_ACTIONS = frozenset({"zoom", "navigate", "go_back", "go_forward"})
_BROWSER_PROMPT_LINES = (
    " zoom, navigate,",
    '\n    "url": <string, optional, used by navigate>,',
    '\n    "zoom_region": <[x0, y0, x1, y1] in desktop pixels, optional, used by zoom>,',
    '\n- For "zoom": provide "zoom_region" as [x0, y0, x1, y1] in desktop pixels.'
    "\n  The NEXT screenshot is cropped (no resize) to that region, then auto-resets."
    "\n  Use this to inspect a small UI area at native pixel density.",
    '\n- For "navigate": provide the destination URL in "url".',
)
_desktop_applied = False


def _screenshot_size() -> tuple[int, int] | None:
    raw = os.getenv("HARBOR_CUA_SCREENSHOT_SIZE", "").strip()
    if not raw:
        return None
    match = re.fullmatch(r"([1-9]\d*)x([1-9]\d*)", raw)
    if match is None:
        raise ValueError(f"HARBOR_CUA_SCREENSHOT_SIZE={raw!r}; expected WIDTHxHEIGHT")
    return int(match[1]), int(match[2])


def _images_in(prompt: Any) -> int:
    turns = [prompt] if isinstance(prompt, dict) else prompt if isinstance(prompt, list) else []
    return sum(
        isinstance(part, dict) and part.get("type") == "image_url"
        for turn in turns
        if isinstance(turn, dict) and isinstance(turn.get("content"), list)
        for part in turn["content"]
    )


def apply_existing_desktop() -> None:
    """Patch Harbor's computer-1 to drive the desktop its image runs when ``HARBOR_CUA_DESKTOP=existing``."""
    global _desktop_applied
    desktop = os.getenv("HARBOR_CUA_DESKTOP", "").strip()
    if not desktop or _desktop_applied:
        return
    if desktop != "existing":
        raise ValueError(f"HARBOR_CUA_DESKTOP={desktop!r}; the only supported value is existing")
    settle_sec = float(os.getenv("HARBOR_CUA_SETTLE_SEC", "2.0"))
    size = _screenshot_size()
    capture = os.getenv("HARBOR_CUA_CAPTURE_COMMAND", "").strip() or None
    keep = _env_int("HARBOR_CUA_KEEP_SCREENSHOTS")
    if keep is not None and keep < 1:
        raise ValueError("HARBOR_CUA_KEEP_SCREENSHOTS must be at least 1: the request needs the current screen")
    _patch_desktop_prompt()
    _patch_desktop_session(settle_sec=settle_sec, size=size, capture=capture)
    if keep is not None:
        _patch_screenshot_history(keep=keep)
    _desktop_applied = True


def _patch_desktop_prompt() -> None:
    from harbor.agents.computer_1.providers import generic

    template = (generic._TEMPLATES_DIR / "computer-1-json.txt").read_text()
    for line in _BROWSER_PROMPT_LINES:
        if template.count(line) != 1:
            raise ValueError(f"computer-1's prompt template no longer holds {line!r} exactly once")
        template = template.replace(line, "")
    from_agent = generic.GenericJsonProvider.from_agent.__func__

    def from_agent_on_desktop(cls, agent):
        provider = from_agent(cls, agent)
        provider._prompt_template = template
        provider.screenshot_format = "png"
        return provider

    generic.GenericJsonProvider.from_agent = classmethod(from_agent_on_desktop)


def _patch_desktop_session(*, settle_sec: float, size: tuple[int, int] | None, capture: str | None) -> None:
    from harbor.agents.computer_1 import runtime

    session = runtime.Computer1Session
    execute = session.execute
    unchanged_screen = frozenset({"wait", "sleep", *runtime.TERMINAL_ACTION_TYPES})

    async def start(self) -> None:
        if self._started:
            return
        dirs = " ".join(shlex.quote(d) for d in (runtime._RUNTIME_DIR, runtime._SCREENSHOT_DIR, str(self._agent_dir)))
        await self._exec(
            runtime._bash_inline(f"mkdir -p {dirs}"), timeout_sec=60, label="mkdir runtime dirs", retries=2
        )
        await self._wait_for_x11()
        self._started = True

    async def is_session_alive(self) -> bool:
        try:
            result = await self._raw_exec("test -S /tmp/.X11-unix/X1 && echo ok || echo down", timeout_sec=5)
        except Exception:
            return False
        return "ok" in (result.stdout or "")

    async def reset(self) -> None:
        raise RuntimeError("a desktop session has no browser to relaunch")

    async def no_recovery(self, action_type: str, exc: Exception) -> None:
        return None

    async def execute_and_settle(self, action) -> dict[str, Any]:
        if action.type in _BROWSER_ACTIONS:
            raise runtime.RuntimeRequestError(action.type, 400, f"{action.type!r} is not available on this desktop")
        result = await execute(self, action)
        if action.type not in unchanged_screen and settle_sec > 0:
            await asyncio.sleep(settle_sec)
        return result

    async def fetch_screenshot(self, env_path) -> str:
        target = str(env_path)
        if PurePosixPath(target).suffix.lower() != ".png":
            raise ValueError(f"a desktop session writes PNG screenshots, not {target!r}")
        png = shlex.quote(f"{runtime._SCREENSHOT_DIR}/latest.png")
        if capture:
            grab = f"{capture} {png}" + (f" {size[0]} {size[1]}" if size else "")
        else:
            resize = f" && convert {png} -resize {size[0]}x{size[1]}! {png}" if size else ""
            grab = f"import -window root {png}{resize}"
        script = (
            f"set -e; export DISPLAY={runtime._DEFAULT_DISPLAY}; "
            f"mkdir -p {shlex.quote(runtime._SCREENSHOT_DIR)} {shlex.quote(str(PurePosixPath(target).parent))}; "
            f"{grab}; cp {png} {shlex.quote(target)}"
        )
        await self._exec(
            runtime._bash_inline(script), timeout_sec=max(30, self._request_timeout_sec), label="screenshot"
        )
        return target

    session.start = start
    session.is_session_alive = is_session_alive
    session.reset = reset
    session._recover_chromium_if_needed = no_recovery
    session.execute = execute_and_settle
    session.fetch_screenshot = fetch_screenshot


def _patch_screenshot_history(*, keep: int) -> None:
    from harbor.agents.computer_1.computer_1 import Computer1

    query = Computer1._query_litellm
    fallback_history = Computer1._fallback_message_history

    def trim(agent, messages: list[Any], prompt_images: int) -> None:
        holder = SimpleNamespace(messages=messages)
        agent._compactor._trim_old_screenshots(holder, keep_last=max(0, keep - prompt_images))

    async def query_trimmed(self, chat, prompt, *args, **kwargs):
        trim(self, chat.messages, _images_in(prompt))
        return await query(self, chat, prompt, *args, **kwargs)

    def fallback_history_trimmed(self):
        history = fallback_history(self)
        trim(self, history, int(self._enable_images and self._latest_screenshot_path is not None))
        return history

    Computer1._query_litellm = query_trimmed
    Computer1._fallback_message_history = fallback_history_trimmed


def _env_json_object(var: str) -> dict[str, Any]:
    value = json.loads(os.getenv(var, "") or "{}")
    if not isinstance(value, dict):
        raise ValueError(f"{var} must be a JSON object, got {type(value).__name__}")
    return value


# --- harness bindings -------------------------------------------------------
#
# What Miles must know per harness to hand it the session URL: which env vars /
# kwargs carry the endpoint and key, and what the model is called on its wire.
# Everything else about running the harness is Harbor's.
#
# Ported from harbor-framework/harbor agent_server/trial_runner.py
# ``_agent_connection_config`` at harbor-miles-v0.20.0 (53a6e92a). That copy
# keeps serving the agent-server path and keeps evolving; when bumping the
# harbor pin, diff that function against this table. The tests assert WHY each
# line exists (terminus-2 must abort on truncation, opencode must not resolve
# the ``openai`` provider id, ...), so a re-sync knows which lines carry a
# constraint and which just follow the harness.


@dataclass(frozen=True)
class HarnessBinding:
    # (session_url, api_key, sampling_params, model, max_seq_len) -> AgentConfig.kwargs
    kwargs: Callable[[str, str, dict[str, Any], str, int | None], dict[str, Any]]
    # (session_url, api_key) -> AgentConfig.env
    env: Callable[[str, str], dict[str, str]]
    # the model name Harbor passes to the harness
    model_name: Callable[[str], str] = lambda model: model
    accepts_max_seq_len: bool = True


def _terminus_kwargs(
    session_url: str, api_key: str, sampling_params: dict[str, Any], model: str, max_seq_len: int | None
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "parser_name": "xml",
        "interleaved_thinking": True,
        "abort_on_response_length_exceeded": True,
        "llm_call_kwargs": dict(sampling_params),
        "api_base": session_url,
        # Terminus2 has no top-level api_key parameter: the key must ride
        # llm_kwargs (the LLM constructor extras, spread into every litellm
        # call) or litellm falls back to OPENAI_API_KEY in the process env.
        "llm_kwargs": {"api_key": api_key},
        "enable_summarize": _env_flag("HARBOR_TERMINUS_2_ENABLE_SUMMARIZE"),
        "trajectory_config": {"linear_history": _env_flag("HARBOR_TERMINUS_2_LINEAR_HISTORY")},
        # "abort" ends the trajectory when one reply is truncated at max_tokens;
        # upstream's "recover" re-sends the truncated reply as a fabricated
        # assistant turn, which desyncs the TITO session server.
        "response_length_exceeded_policy": os.getenv("HARBOR_RESPONSE_LENGTH_POLICY", "abort"),
    }
    if max_turns := _env_int("HARBOR_AGENT_MAX_ITERATIONS"):
        kwargs["max_turns"] = max_turns
        kwargs["suppress_max_turns_warning"] = True
    return kwargs


def _openai_env(session_url: str, api_key: str) -> dict[str, str]:
    return {"OPENAI_API_KEY": api_key, "OPENAI_API_BASE": session_url}


def _claude_code_kwargs(
    session_url: str, api_key: str, sampling_params: dict[str, Any], model: str, max_seq_len: int | None
) -> dict[str, Any]:
    # WebSearch / WebFetch are Anthropic server-side tools; the session server
    # translates client-side tools onto an OpenAI-compatible backend only.
    kwargs: dict[str, Any] = {"disallowed_tools": "WebSearch,WebFetch"}
    if max_turns := _env_int("HARBOR_AGENT_MAX_ITERATIONS"):
        kwargs["max_turns"] = max_turns
    return kwargs


def _claude_code_env(session_url: str, api_key: str) -> dict[str, str]:
    env = {
        "ANTHROPIC_API_KEY": api_key,
        # The Anthropic SDK appends /v1/messages itself, and the session
        # server's Anthropic route hangs off the session root -- so hand it
        # the root, not the /v1-suffixed URL the OpenAI-style clients get.
        "ANTHROPIC_BASE_URL": session_url.removesuffix("/v1"),
        # Claude Code's server-side Tool Search cannot be forwarded to the backend.
        "ENABLE_TOOL_SEARCH": "false",
    }
    if max_output_tokens := os.getenv("AGENT_MAX_OUTPUT_TOKENS"):
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = max_output_tokens
    return env


def _mini_swe_agent_env(session_url: str, api_key: str) -> dict[str, str]:
    return {**_openai_env(session_url, api_key), "MSWEA_COST_TRACKING": "ignore_errors"}


def _no_kwargs(
    session_url: str, api_key: str, sampling_params: dict[str, Any], model: str, max_seq_len: int | None
) -> dict[str, Any]:
    return {}


# OpenCode resolves the provider id "openai" through @ai-sdk/openai, which
# issues Responses API calls the session server's chat-completions backend
# rejects. Renaming just the provider id keeps the model id after the slash
# intact, so the request body still names the served model.
_OPENCODE_COMPAT_PROVIDER = "openai-compatible"


def _opencode_provider_model(model: str) -> tuple[str, str]:
    provider, sep, model_id = model.partition("/")
    if not sep:
        return _OPENCODE_COMPAT_PROVIDER, model
    if provider == "openai":
        return _OPENCODE_COMPAT_PROVIDER, model_id
    return provider, model_id


def _opencode_model_entry(sampling_params: dict[str, Any], max_seq_len: int | None) -> dict[str, Any]:
    """The OpenCode model entry, including its context/output limits.

    OpenCode only auto-compacts a session when it knows the model's context
    window; a model served from a custom provider resolves to 0 and never
    compacts, so a long trial degrades silently. Either key is omitted when
    unknown, so no limit is asserted that cannot be substantiated.
    """
    limit: dict[str, int] = {}
    if max_seq_len:
        limit["context"] = int(max_seq_len)
    if output := (sampling_params.get("max_tokens") or _env_int("AGENT_MAX_OUTPUT_TOKENS")):
        limit["output"] = int(output)
    return {"limit": limit} if limit else {}


def _opencode_kwargs(
    session_url: str, api_key: str, sampling_params: dict[str, Any], model: str, max_seq_len: int | None
) -> dict[str, Any]:
    provider, model_id = _opencode_provider_model(model)
    # Deliberately no max_turns: the OpenCode agent exposes no turn-cap flag,
    # so honouring HARBOR_AGENT_MAX_ITERATIONS would be a silent no-op.
    return {
        "opencode_config": {
            "provider": {
                provider: {
                    "npm": "@ai-sdk/openai-compatible",
                    "options": {"baseURL": session_url, "apiKey": api_key},
                    "models": {model_id: _opencode_model_entry(sampling_params, max_seq_len)},
                }
            }
        }
    }


def _opencode_env(session_url: str, api_key: str) -> dict[str, str]:
    # OpenCode reads OPENAI_BASE_URL when deciding whether to write
    # provider.options.baseURL; the generic OPENAI_API_BASE is not consulted.
    # Export both so either lookup resolves.
    return {"OPENAI_BASE_URL": session_url, "OPENAI_API_BASE": session_url, "OPENAI_API_KEY": api_key}


def _computer_1_kwargs(
    session_url: str, api_key: str, sampling_params: dict[str, Any], model: str, max_seq_len: int | None
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "api_base": session_url,
        "temperature": sampling_params.get("temperature"),
        "llm_kwargs": {**{k: v for k, v in sampling_params.items() if k != "temperature"}, "api_key": api_key},
        "provider": "litellm",
        "enable_images": True,
    }
    if max_turns := _env_int("HARBOR_AGENT_MAX_ITERATIONS"):
        kwargs["max_turns"] = max_turns
    return kwargs


def _no_env(session_url: str, api_key: str) -> dict[str, str]:
    return {}


HARNESS_BINDINGS: dict[str, HarnessBinding] = {
    "terminus-2": HarnessBinding(kwargs=_terminus_kwargs, env=_openai_env),
    "terminus-1": HarnessBinding(kwargs=_terminus_kwargs, env=_openai_env),
    "terminus": HarnessBinding(kwargs=_terminus_kwargs, env=_openai_env),
    "claude-code": HarnessBinding(kwargs=_claude_code_kwargs, env=_claude_code_env),
    "opencode": HarnessBinding(
        kwargs=_opencode_kwargs,
        env=_opencode_env,
        model_name=lambda model: "/".join(_opencode_provider_model(model)),
    ),
    "mini-swe-agent": HarnessBinding(kwargs=_no_kwargs, env=_mini_swe_agent_env),
    "computer-1": HarnessBinding(kwargs=_computer_1_kwargs, env=_no_env, accepts_max_seq_len=False),
}
# Any other installed agent that speaks OpenAI chat completions.
_DEFAULT_BINDING = HarnessBinding(kwargs=_no_kwargs, env=_openai_env)


# --- trial config ----------------------------------------------------------


def _tasks_dir() -> Path:
    if not (raw := os.getenv("HARBOR_TASKS_DIR", "").strip()):
        raise ValueError("set HARBOR_TASKS_DIR to the directory holding one Harbor task dir per instance_id")
    return Path(raw)


def _task_path(tasks_dir: Path, instance_id: str) -> Path:
    if not instance_id or not _SAFE_INSTANCE_ID.match(instance_id):
        raise ValueError(f"invalid instance_id {instance_id!r}")
    path = (tasks_dir / instance_id).resolve()
    if tasks_dir.resolve() not in path.parents:
        raise ValueError(f"instance_id {instance_id!r} escapes HARBOR_TASKS_DIR")
    if not path.is_dir():
        raise FileNotFoundError(f"no Harbor task dir for {instance_id!r} under {tasks_dir}")
    return path


def task_dir_errors(tasks_dir: Path, instance_ids: Iterable[str]) -> list[str]:
    """The error a trial would raise for each of ``instance_ids`` that has no usable task dir."""
    errors = []
    for instance_id in instance_ids:
        try:
            _task_path(tasks_dir, instance_id)
        except (ValueError, FileNotFoundError) as e:
            errors.append(str(e))
    return errors


def _harbor_env_type() -> str:
    return os.getenv("HARBOR_ENV_TYPE", "").strip().lower()


def _ensure_provider_key() -> None:
    """Resolve the key file the launcher forwarded (by PATH) into the env var the
    provider's SDK reads. Modal needs nothing here: its SDK reads the config file
    MODAL_CONFIG_PATH names."""
    spec = PROVIDER_CREDENTIALS.get(resolve_provider(_harbor_env_type()))
    if not spec or len(spec["key_env_vars"]) != 1:
        return
    key_env = spec["key_env_vars"][0]
    if not os.getenv(key_env, "").strip():
        os.environ[key_env] = resolve_provider_api_key(key_env, spec["file_env_var"], spec["default_path"])


def _environment_config():
    """``HARBOR_ENV_TYPE`` straight through to Harbor's ``EnvironmentType``: adding a
    backend is Harbor's job, not a branch here. Backend-specific settings ride in
    ``HARBOR_ENV_KWARGS`` (a JSON object) as ``EnvironmentConfig.kwargs``."""
    from harbor.models.environment_type import EnvironmentType
    from harbor.models.trial.config import EnvironmentConfig

    raw = _harbor_env_type()
    if not raw:
        raise ValueError("set HARBOR_ENV_TYPE to the Harbor environment type to run trials on (e.g. e2b, daytona)")
    env_type = EnvironmentType(raw)  # raises on an unknown backend instead of guessing
    kwargs = json.loads(os.getenv("HARBOR_ENV_KWARGS", "{}") or "{}")
    provider = resolve_provider(env_type.value)
    if provider == "daytona":
        # a killed worker never reaches Harbor's teardown, and Harbor's Daytona defaults (0) never reclaim;
        # the stop timer outlasts the trial cap because an in-sandbox agent looks idle to Daytona
        trial_min = math.ceil(_trial_timeout_s() / 60)
        kwargs.setdefault("auto_stop_interval_mins", trial_min + 30)
        kwargs.setdefault("auto_delete_interval_mins", 1440)
        if int(kwargs["auto_stop_interval_mins"]) <= trial_min:
            raise ValueError(
                f"auto_stop_interval_mins={kwargs['auto_stop_interval_mins']} would stop a Daytona sandbox "
                f"mid-trial: AGENT_TRIAL_TIMEOUT allows {trial_min} minutes"
            )
    elif provider == "e2b":
        # renewals keep a sandbox alive as long as Harbor runs; servers that read this end it soon after
        # the trial cap (the 30 minutes of slack is an estimate)
        trial_s = _trial_timeout_s()
        kwargs.setdefault("max_lifetime_secs", trial_s + 30 * 60)
        if int(kwargs["max_lifetime_secs"]) <= trial_s:
            raise ValueError(
                f"max_lifetime_secs={kwargs['max_lifetime_secs']} would end an E2B sandbox mid-trial: "
                f"AGENT_TRIAL_TIMEOUT allows {trial_s} seconds"
            )
    overrides = {}
    for field, var in (
        ("override_cpus", "HARBOR_OVERRIDE_CPUS"),
        ("override_memory_mb", "HARBOR_OVERRIDE_MEMORY_MB"),
        ("override_storage_mb", "HARBOR_OVERRIDE_STORAGE_MB"),
    ):
        value = _env_int(var)
        if value is not None and value <= 0:
            raise ValueError(f"{var} must be a positive integer")
        overrides[field] = value
    policies = {}
    for field, var in (
        ("cpu_enforcement_policy", "HARBOR_CPU_ENFORCEMENT_POLICY"),
        ("memory_enforcement_policy", "HARBOR_MEMORY_ENFORCEMENT_POLICY"),
    ):
        if value := os.getenv(var, "").strip():
            policies[field] = value
    return EnvironmentConfig(type=env_type, delete=True, kwargs=kwargs, **overrides, **policies)


def build_trial_config(metadata: dict[str, Any], session_url: str, request_kwargs: dict[str, Any]):
    from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig, VerifierConfig

    tasks_dir = _tasks_dir()
    agent_name = str(metadata.get("agent_name") or "mini-swe-agent")
    model = f"openai/{os.getenv('AGENT_MODEL_NAME', 'model')}"
    api_key = "dummy"
    binding = HARNESS_BINDINGS.get(agent_name, _DEFAULT_BINDING)

    raw_max_seq_len = metadata.get("max_seq_len") or _env_int("HARBOR_MAX_SEQ_LEN")
    max_seq_len = int(raw_max_seq_len) if raw_max_seq_len is not None else None
    agent_kwargs = binding.kwargs(session_url, api_key, request_kwargs, model, max_seq_len)
    agent_kwargs["model_info"] = {
        "max_input_tokens": int(os.getenv("AGENT_MAX_INPUT_TOKENS", "32768")),
        "max_output_tokens": int(os.getenv("AGENT_MAX_OUTPUT_TOKENS", "8192")),
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
    }
    if max_seq_len is not None and binding.accepts_max_seq_len:
        agent_kwargs["max_seq_len"] = max_seq_len
    extra_agent_kwargs = _env_json_object("HARBOR_AGENT_KWARGS")
    if clash := sorted(set(extra_agent_kwargs) & set(agent_kwargs)):
        raise ValueError(f"HARBOR_AGENT_KWARGS sets {clash}, which the {agent_name} binding owns")
    agent_kwargs.update(extra_agent_kwargs)
    import_path = os.getenv("HARBOR_AGENT_IMPORT_PATH", "").strip() or None

    extra: dict[str, Any] = {}
    verifier_timeout = os.getenv("HARBOR_VERIFIER_TIMEOUT_SEC")
    verifier_import_path = os.getenv("HARBOR_VERIFIER_IMPORT_PATH", "").strip() or None
    verifier_kwargs = _env_json_object("HARBOR_VERIFIER_KWARGS")
    if verifier_kwargs and verifier_import_path is None:
        raise ValueError("HARBOR_VERIFIER_KWARGS needs HARBOR_VERIFIER_IMPORT_PATH")
    if verifier_timeout or verifier_import_path:
        extra["verifier"] = VerifierConfig(
            override_timeout_sec=float(verifier_timeout) if verifier_timeout else None,
            import_path=verifier_import_path,
            kwargs=verifier_kwargs,
        )
    if build_mult := os.getenv("HARBOR_ENV_BUILD_TIMEOUT_MULTIPLIER"):
        extra["environment_build_timeout_multiplier"] = float(build_mult)

    agent_timeout = os.getenv("AGENT_TIMEOUT")
    return TrialConfig(
        task=TaskConfig(path=_task_path(tasks_dir, str(metadata.get("instance_id", "")))),
        agent=AgentConfig(
            name=None if import_path else agent_name,
            import_path=import_path,
            model_name=binding.model_name(model),
            override_timeout_sec=float(agent_timeout) if agent_timeout else None,
            env=binding.env(session_url, api_key),
            kwargs=agent_kwargs,
            extra_allowed_hosts=_allowed_hosts("HARBOR_AGENT_ALLOWED_HOSTS"),
        ),
        environment=_environment_config(),
        trials_dir=Path(os.getenv("HARBOR_TRIALS_DIR", "/tmp/harbor_trials")),
        timeout_multiplier=float(os.getenv("HARBOR_TIMEOUT_MULTIPLIER", "2.0")),
        **extra,
    )


# --- result mapping --------------------------------------------------------


def _timing_duration_sec(timing) -> float | None:
    started = getattr(
        timing, "started_at", None
    )  # config-access-exempt: unfinished Harbor trial phases may have no start timestamp
    finished = getattr(
        timing, "finished_at", None
    )  # config-access-exempt: unfinished Harbor trial phases may have no finish timestamp
    return (finished - started).total_seconds() if started and finished else None


def trial_result_to_metadata(result) -> dict[str, Any]:
    """Harbor ``TrialResult`` -> the dict merged into sample metadata."""
    exc = getattr(
        result, "exception_info", None
    )  # config-access-exempt: Harbor results without an exception omit exception details
    if exc is not None:
        exc_type = getattr(
            exc, "exception_type", ""
        )  # config-access-exempt: partial Harbor exception records may lack the exception type
        if exc_type in _TIMEOUT_EXCEPTIONS:
            exit_status = "TimeLimitExceeded"
        elif exc_type in _OUTPUT_LIMIT_EXCEPTIONS:
            exit_status = "SequenceLengthLimitExceeded"
        else:
            exit_status = "AgentError"
    elif (
        getattr(result, "verifier_result", None) is not None
    ):  # config-access-exempt: failed Harbor trials may not produce verifier results
        exit_status = "Submitted"
    else:
        exit_status = "AgentError"

    verifier = getattr(
        result, "verifier_result", None
    )  # config-access-exempt: failed Harbor trials may not produce verifier results
    rewards = (
        dict(getattr(verifier, "rewards", None) or {}) if verifier is not None else {}
    )  # config-access-exempt: Harbor verifier results may omit rewards before grading completes
    reward = float(rewards.get("reward", next(iter(rewards.values()), 0.0))) if rewards else 0.0

    metrics: dict[str, Any] = {}
    agent_result = getattr(
        result, "agent_result", None
    )  # config-access-exempt: Harbor trials failing before agent execution have no agent result
    if agent_result is not None:
        for field in ("n_input_tokens", "n_output_tokens", "cost_usd"):
            if (
                value := getattr(agent_result, field, None)
            ) is not None:  # config-access-exempt: Harbor agent implementations expose different optional token and cost metrics
                metrics[field] = value
        if (
            n_steps := getattr(agent_result, "n_steps", None)
        ) is not None:  # config-access-exempt: Harbor agent results do not all report a step count
            metrics["turns"] = n_steps
        if isinstance(
            agent_meta := getattr(agent_result, "metadata", None), dict
        ):  # config-access-exempt: Harbor agent-specific metadata is optional
            metrics.update(agent_meta)
    for key, timing in {
        "total_time": result,
        "env_setup_time": getattr(
            result, "environment_setup", None
        ),  # config-access-exempt: Harbor results may omit timings for phases that did not run
        "agent_setup_time": getattr(
            result, "agent_setup", None
        ),  # config-access-exempt: Harbor results may omit timings for phases that did not run
        "agent_run_time": getattr(
            result, "agent_execution", None
        ),  # config-access-exempt: Harbor results may omit timings for phases that did not run
        "eval_time": getattr(
            result, "verifier", None
        ),  # config-access-exempt: Harbor results may omit timings for phases that did not run
    }.items():
        if timing is not None and (duration := _timing_duration_sec(timing)) is not None:
            metrics[key] = duration

    return {"reward": reward, "exit_status": exit_status, "eval_report": rewards, "agent_metrics": metrics}


def _failed(exit_status: str) -> dict[str, Any]:
    return {"reward": 0.0, "exit_status": exit_status, "eval_report": {}, "agent_metrics": {}}


def _discard_cause(result) -> tuple[str, Any] | None:
    steps = (
        getattr(result, "step_results", None) or []
    )  # config-access-exempt: only multi-step Harbor trials record step results
    failures = [
        exc
        for exc in (
            getattr(result, "exception_info", None),
            *(getattr(step, "exception_info", None) for step in steps),
        )
        if exc is not None
    ]  # config-access-exempt: Harbor results without an exception omit exception details
    if not failures:
        return None
    if not _agent_started(result, steps):
        setup = getattr(
            result, "agent_setup", None
        )  # config-access-exempt: Harbor results may omit timings for phases that did not run
        return ("SandboxUnavailable" if setup is None else "AgentSetupFailed"), failures[0]
    lost = next((exc for exc in failures if exc.exception_type in _MODEL_SERVICE_EXCEPTIONS), None)
    return ("ServerUnreachable", lost) if lost is not None else None


def _agent_started(result, steps: list) -> bool:
    return getattr(result, "agent_execution", None) is not None or any(
        getattr(step, "agent_execution", None) is not None for step in steps
    )  # config-access-exempt: Harbor results may omit timings for phases that did not run


# --- entry -----------------------------------------------------------------


async def preflight(args) -> None:
    """Fail the run before its first rollout if no trial could start on this host."""
    # `aenv --version` and the E2B request block the event loop
    await asyncio.to_thread(_check_trial_setup)


def _check_trial_setup() -> None:
    import harbor.trial.trial  # noqa: F401  # every trial imports it

    env_type = _harbor_env_type()
    preflight_aenv(env_type)
    _trial_timeout_s()
    _ensure_provider_key()
    # every sample builds its trial config from the same environment, so a stand-in sample per harness checks it
    stand_in_metadata = {"instance_id": _stand_in_task_id(_tasks_dir())}
    for agent_name in HARNESS_BINDINGS:
        build_trial_config({**stand_in_metadata, "agent_name": agent_name}, "http://preflight.invalid/v1", {})
    if resolve_provider(env_type) == "e2b":
        _check_e2b_api()


def _check_e2b_api() -> None:
    from e2b import ConnectionConfig, Template  # installed only with harbor[e2b]

    try:
        Template.exists("miles-preflight")  # any name: only whether the API answers matters
    except Exception as e:  # a 401 from a wrong endpoint reads as a bad key, so name the endpoint
        raise RuntimeError(
            f"the E2B API at {ConnectionConfig().api_url} refused or did not answer a template lookup, "
            f"so no trial can start; check E2B_API_URL and the API key: {e}"
        ) from e


def _stand_in_task_id(tasks_dir: Path) -> str:
    if not tasks_dir.is_dir():
        raise FileNotFoundError(
            f"HARBOR_TASKS_DIR {tasks_dir} is not a directory on this host; "
            "put the task dirs on a filesystem every worker can read"
        )
    for entry in sorted(tasks_dir.iterdir()):
        if entry.is_dir() and _SAFE_INSTANCE_ID.match(entry.name):
            return entry.name
    raise FileNotFoundError(f"no Harbor task dir under HARBOR_TASKS_DIR {tasks_dir}")


async def run(
    base_url: str,
    prompt: Any,
    request_kwargs: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    **kwargs,
) -> dict[str, Any]:
    """Run one Harbor trial for the sample; return its verdict as metadata."""
    from harbor.trial.trial import Trial

    metadata = metadata or {}
    request_kwargs = request_kwargs or {}
    session_url = openai_session_url(base_url)
    instance_id = metadata.get("instance_id")
    trial_timeout_s = _trial_timeout_s()

    # not the policy's doing: raising drops the sample instead of scoring it 0
    _ensure_provider_key()
    apply_coordinate_space()
    apply_existing_desktop()
    config = build_trial_config(metadata, session_url, request_kwargs)

    try:
        trial = await Trial.create(config)
        # wait_for cancels the coroutine on expiry; Trial.run handles the
        # cancellation and stops its environment.
        result = await asyncio.wait_for(trial.run(), timeout=trial_timeout_s)
    except asyncio.TimeoutError:
        # The policy may be what is stalling, so this is a negative sample.
        logger.error(f"Harbor trial for {instance_id} exceeded {trial_timeout_s}s; scoring 0")
        return _failed("TimeLimitExceeded")
    except Exception as e:
        logger.error(f"Harbor trial for {instance_id} failed: {e}", exc_info=True)
        return _failed("AgentError")

    if (discard := _discard_cause(result)) is not None:
        cause, exc = discard
        raise InfraAbort(cause, f"Harbor trial for {instance_id}: {exc.exception_type}: {exc.exception_message}")

    out = trial_result_to_metadata(result)
    out["trial_dir"] = str(trial.paths.trial_dir)
    logger.info(f"Harbor trial {instance_id}: exit_status={out['exit_status']} reward={out['reward']}")
    return out
