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
  HARBOR_AGENT_TIMEOUT_SCALE / HARBOR_AGENT_TIMEOUT_MAX
                         when AGENT_TIMEOUT is unset, optional multiplier and
                         ceiling (seconds) applied to each task's ``task.toml``
                         ``[agent].timeout_sec``
  HARBOR_ACTIVE_TIMEOUT / HARBOR_ACTIVE_TIMEOUT_ROUTER_URL / HARBOR_MAX_PAUSE_ALLOWANCE_SEC
                         when enabled (via router URL or ``HARBOR_ACTIVE_TIMEOUT=1``
                         with ``SGLANG_ROUTER_URL``), freeze agent and trial timers
                         while colocated SGLang workers report ``/ready == 503``
                         (capped by ``HARBOR_MAX_PAUSE_ALLOWANCE_SEC``, default 14400)
  E2B_MAX_CONNECTIONS / E2B_START_MIN_GAP_SECS
                         optional E2B HTTP connection-pool cap and pure-async
                         minimum gap (seconds) between sandbox starts at high
                         concurrency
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

Failure semantics: a verdict is returned as-is; every episode that ends
without one scores 0 with a named ``exit_status`` (``TimeLimitExceeded``,
``SequenceLengthLimitExceeded``, ``AgentError``), matching the agent-server
path. Setup errors raise instead, which aborts only this sample: ``preflight``
has already checked, before the first rollout, the setup every trial on this
host shares, so an error here belongs to this sample, such as a row whose task
dir is missing.
"""

import asyncio
import contextlib
import functools
import json
import logging
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
import weakref
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tomllib
from aenv_cli import preflight_aenv

from miles.rollout.agentic.credentials import PROVIDER_CREDENTIALS, resolve_provider, resolve_provider_api_key
from miles.rollout.agentic.session import openai_session_url

logger = logging.getLogger(__name__)

_DEFAULT_AGENT_TRIAL_TIMEOUT_S = 7200
_DEFAULT_MAX_PAUSE_ALLOWANCE_S = 14400.0
_SAFE_INSTANCE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# Harbor exception class names -> the exit_status vocabulary the reward path reads.
_TIMEOUT_EXCEPTIONS = {"AgentTimeoutError", "VerifierTimeoutError", "EnvironmentStartTimeoutError"}
_OUTPUT_LIMIT_EXCEPTIONS = {"MaxSeqLenExceededError", "SingleTurnMaxSeqLenExceededError"}


def _trial_timeout_s(agent_timeout_sec: float | None = None) -> int:
    """The wall-clock cap run() puts on one trial; the longest a trial can live."""
    raw = os.environ.get("AGENT_TRIAL_TIMEOUT")
    if raw is not None and raw.strip():
        return int(raw)
    if agent_timeout_sec is not None:
        return max(_DEFAULT_AGENT_TRIAL_TIMEOUT_S, math.ceil(agent_timeout_sec) + 1800)
    return _DEFAULT_AGENT_TRIAL_TIMEOUT_S


def _env_flag(var: str) -> bool:
    return os.getenv(var, "false").lower() in ("1", "true", "t")


def _env_int(var: str) -> int | None:
    raw = os.getenv(var)
    return int(raw) if raw else None


def _env_positive_float(var: str) -> float | None:
    raw = (os.getenv(var) or "").strip()
    if not raw:
        return None
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{var} must be a positive number")
    return value


def _env_nonnegative_float(var: str, default: float) -> float:
    raw = (os.getenv(var) or "").strip()
    if not raw:
        return default
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{var} must be a non-negative number")
    return value


def _allowed_hosts(var: str) -> list[str]:
    return [host for host in re.split(r"[,\s]+", os.getenv(var, "")) if host]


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


def _resolve_agent_timeout_sec(task_path: Path) -> float | None:
    scale = _env_positive_float("HARBOR_AGENT_TIMEOUT_SCALE")
    cap = _env_positive_float("HARBOR_AGENT_TIMEOUT_MAX")
    if (explicit := _env_positive_float("AGENT_TIMEOUT")) is not None:
        return explicit
    if scale is None and cap is None:
        return None
    toml_path = task_path / "task.toml"
    if toml_path.is_file():
        with toml_path.open("rb") as handle:
            task_toml = tomllib.load(handle)
        agent_section = task_toml.get("agent")
        if isinstance(agent_section, dict) and agent_section.get("timeout_sec") is not None:
            scaled = float(agent_section["timeout_sec"]) * (scale if scale is not None else 1.0)
            return min(cap, scaled) if cap is not None else scaled
    return None


def _environment_config(*, agent_timeout_sec: float | None = None):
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
    trial_s = _trial_timeout_s(agent_timeout_sec)
    pause_s = math.ceil(_max_pause_allowance_sec()) if _active_timeout_router_url() is not None else 0
    max_wall_s = trial_s + pause_s
    if provider == "daytona":
        # a killed worker never reaches Harbor's teardown, and Harbor's Daytona defaults (0) never reclaim;
        # the stop timer outlasts the trial's wall-clock cap (including any colocated pause allowance)
        # because an in-sandbox agent looks idle to Daytona
        max_wall_min = math.ceil(max_wall_s / 60)
        kwargs.setdefault("auto_stop_interval_mins", max_wall_min + 30)
        kwargs.setdefault("auto_delete_interval_mins", 1440)
        if int(kwargs["auto_stop_interval_mins"]) <= max_wall_min:
            raise ValueError(
                f"auto_stop_interval_mins={kwargs['auto_stop_interval_mins']} would stop a Daytona sandbox "
                f"mid-trial: trial and pause allowance allow {max_wall_min} minutes"
            )
    elif provider == "e2b":
        # renewals keep a sandbox alive as long as Harbor runs; servers that read this end it soon after
        # the trial's wall-clock cap (including any colocated pause allowance, plus 30 minutes of slack)
        kwargs.setdefault("max_lifetime_secs", max_wall_s + 30 * 60)
        if int(kwargs["max_lifetime_secs"]) <= max_wall_s:
            raise ValueError(
                f"max_lifetime_secs={kwargs['max_lifetime_secs']} would end an E2B sandbox mid-trial: "
                f"trial and pause allowance allow {max_wall_s} seconds"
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


def build_trial_config(
    metadata: dict[str, Any],
    session_url: str,
    request_kwargs: dict[str, Any],
    *,
    api_key: str | None = None,
):
    from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig, VerifierConfig

    tasks_dir = _tasks_dir()
    agent_name = str(metadata.get("agent_name") or "mini-swe-agent")
    model = f"openai/{os.getenv('AGENT_MODEL_NAME', 'model')}"
    # A trial without session authentication must not inherit the worker's credentials.
    resolved_api_key = api_key or "dummy"
    binding = HARNESS_BINDINGS.get(agent_name, _DEFAULT_BINDING)

    raw_max_seq_len = metadata.get("max_seq_len") or _env_int("HARBOR_MAX_SEQ_LEN")
    max_seq_len = int(raw_max_seq_len) if raw_max_seq_len is not None else None
    agent_kwargs = binding.kwargs(session_url, resolved_api_key, request_kwargs, model, max_seq_len)
    agent_kwargs["model_info"] = {
        "max_input_tokens": int(os.getenv("AGENT_MAX_INPUT_TOKENS", "32768")),
        "max_output_tokens": int(os.getenv("AGENT_MAX_OUTPUT_TOKENS", "8192")),
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
    }
    if max_seq_len is not None:
        agent_kwargs["max_seq_len"] = max_seq_len

    extra: dict[str, Any] = {}
    if verifier_timeout := os.getenv("HARBOR_VERIFIER_TIMEOUT_SEC"):
        extra["verifier"] = VerifierConfig(override_timeout_sec=float(verifier_timeout))
    if build_mult := os.getenv("HARBOR_ENV_BUILD_TIMEOUT_MULTIPLIER"):
        extra["environment_build_timeout_multiplier"] = float(build_mult)

    task_path = _task_path(tasks_dir, str(metadata.get("instance_id", "")))
    agent_timeout_sec = _resolve_agent_timeout_sec(task_path)
    if agent_timeout_sec is not None:
        # AGENT_TIMEOUT and HARBOR_AGENT_TIMEOUT_SCALE/MAX already express the
        # resolved agent budget; keep timeout_multiplier for verifier/build only.
        extra["agent_timeout_multiplier"] = 1.0
    return TrialConfig(
        task=TaskConfig(path=task_path),
        agent=AgentConfig(
            name=agent_name,
            model_name=binding.model_name(model),
            override_timeout_sec=agent_timeout_sec,
            env=binding.env(session_url, resolved_api_key),
            kwargs=agent_kwargs,
            extra_allowed_hosts=_allowed_hosts("HARBOR_AGENT_ALLOWED_HOSTS"),
        ),
        environment=_environment_config(agent_timeout_sec=agent_timeout_sec),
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


# --- sandbox telemetry -----------------------------------------------------


def _load_report_sandbox() -> Callable[..., None] | None:
    """Lazy import: launchers (``launch_common``) and standalone Harbor runs have no trainer deps."""
    try:
        from miles.rollout.agentic.sandbox_reporter import report_sandbox
    except Exception:
        logger.debug("sandbox telemetry unavailable", exc_info=True)
        return None
    return report_sandbox


def _sandbox_key(config: Any) -> str:
    trial_name = getattr(
        config, "trial_name", None
    )  # config-access-exempt: offline TrialConfig doubles may omit Harbor's generated trial_name
    if isinstance(trial_name, str) and trial_name.strip():
        return trial_name.strip()
    return uuid.uuid4().hex


def _environment_sandbox_id(env: Any) -> str | None:
    """Best-effort provider sandbox id from a Harbor ``BaseEnvironment``."""
    if env is None:
        return None
    for attr in ("sandbox_id", "_sandbox_id"):
        value = getattr(
            env, attr, None
        )  # config-access-exempt: Harbor environment backends expose sandbox ids under backend-specific attributes
        if isinstance(value, str) and value:
            return value
    sandbox = getattr(
        env, "_sandbox", None
    )  # config-access-exempt: Harbor E2B, Daytona, Modal, and Novita environments hold their SDK sandbox handle on _sandbox
    if sandbox is not None:
        for attr in ("sandbox_id", "object_id", "id"):
            value = getattr(
                sandbox, attr, None
            )  # config-access-exempt: provider SDK sandbox handles name their identifier sandbox_id, object_id, or id
            if isinstance(value, str) and value:
                return value
    return None


def _trial_result_error(result: Any) -> str | None:
    """Error summary for a finished Harbor ``TrialResult``, or None when the sandbox ran cleanly."""
    exc = getattr(
        result, "exception_info", None
    )  # config-access-exempt: Harbor results without an exception omit exception details
    if exc is not None:
        exc_type = (
            getattr(
                exc, "exception_type", None
            )  # config-access-exempt: partial Harbor exception records may lack the exception type
            or "Exception"
        )
        # policy truncation, not a sandbox failure
        if exc_type in _OUTPUT_LIMIT_EXCEPTIONS:
            return None
        # Harbor includes raw provider stdout and stderr in exception messages.
        return exc_type
    if (
        getattr(result, "verifier_result", None) is None
    ):  # config-access-exempt: failed Harbor trials may not produce verifier results
        return "AgentError: trial finished without verifier result"
    return None


class _TrialSandboxReporter:
    """Best-effort ``report_sandbox`` lifecycle reporter for one Harbor trial."""

    def __init__(self, *, sandbox_key: str, task: str | None, provider: str | None):
        self._sandbox_key = sandbox_key
        self._task = task
        self._provider = provider
        self._sandbox_id: str | None = None
        self._last_status: str | None = None
        self._last_error: str | None = None
        self._report_fn = _load_report_sandbox()

    def _emit(self, *, status: str = "healthy", env: Any = None, error: str | None = None) -> None:
        if self._report_fn is None:
            return
        try:
            prev_sandbox_id = self._sandbox_id
            if env is not None and (sandbox_id := _environment_sandbox_id(env)) is not None:
                self._sandbox_id = sandbox_id
            # Trial.run records an env.start/exec exception again; skip the duplicate
            if (
                status == "error"
                and self._last_status == "error"
                and self._last_error == error
                and self._sandbox_id == prev_sandbox_id
            ):
                return
            self._report_fn(
                self._sandbox_key,
                task=self._task,
                provider=self._provider,
                sandbox_id=self._sandbox_id,
                status=status,
                error=error,
            )
        except Exception:
            logger.debug("sandbox telemetry report dropped", exc_info=True)
        else:
            self._last_status = status
            if error is not None:
                self._last_error = error

    def start(self) -> None:
        self._emit(status="healthy")

    def heartbeat(self, env: Any = None) -> None:
        self._emit(status="healthy", env=env)

    def error(self, message: str, *, env: Any = None) -> None:
        self._emit(status="error", env=env, error=message)

    def finish(self) -> None:
        self._emit(status="finished")

    def attach(self, trial: Any) -> None:
        """Wrap ``trial.agent_environment`` start/exec so sandbox_id and command heartbeats flow live."""
        if self._report_fn is None:
            return
        env = getattr(
            trial, "agent_environment", None
        )  # config-access-exempt: offline FakeTrial doubles may omit Harbor's agent_environment
        if env is None:
            return
        self._wrap_env_method(env, "start")
        self._wrap_env_method(env, "exec")

    def _wrap_env_method(self, env: Any, method_name: str) -> None:
        orig = getattr(
            env, method_name, None
        )  # config-access-exempt: optional wrapping of Harbor BaseEnvironment start and exec methods
        if not callable(orig):
            return

        @functools.wraps(orig)
        async def wrapped(*args, **kwargs):
            try:
                outcome = await orig(*args, **kwargs)
            except Exception as e:
                self.error(type(e).__name__, env=env)
                raise
            else:
                self.heartbeat(env=env)
                return outcome

        try:
            setattr(env, method_name, wrapped)
        except Exception:
            logger.debug("could not wrap %s.%s for sandbox telemetry", type(env).__name__, method_name, exc_info=True)


# --- E2B concurrency & colocated active-clock controls ---------------------


def _e2b_max_connections() -> int | None:
    value = _env_int("E2B_MAX_CONNECTIONS")
    if value is not None and value <= 0:
        raise ValueError("E2B_MAX_CONNECTIONS must be a positive integer")
    return value


def _e2b_start_min_gap_secs() -> float:
    return _env_nonnegative_float("E2B_START_MIN_GAP_SECS", 0.0)


def _configure_e2b_connection_pool() -> None:
    """Apply optional ``E2B_MAX_CONNECTIONS`` to E2B's HTTP/1.1 connection pools."""
    _e2b_start_min_gap_secs()
    max_conn = _e2b_max_connections()
    if max_conn is None:
        return
    import e2b.api as e2b_api
    import e2b.api.client_async as e2b_client_async

    idle_cap = min(512, max_conn)
    e2b_api.max_connections = max_conn
    e2b_api.pool_max_idle_per_host = idle_cap
    e2b_client_async.max_connections = max_conn
    e2b_client_async.pool_max_idle_per_host = idle_cap


class _E2BStartPacer:
    """Per-event-loop pure-async start pacer so sandbox bursts never block the threadpool."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._last_start_ts = 0.0

    async def wait_turn(self, min_gap_s: float) -> None:
        if min_gap_s <= 0:
            return
        async with self._lock:
            now = time.monotonic()
            wait_s = self._last_start_ts + min_gap_s - now
            if wait_s > 0:
                await asyncio.sleep(wait_s)
                now = time.monotonic()
            self._last_start_ts = now


# One pacer per running event loop so concurrent inline trials share one schedule without leaking locks across loops.
_E2B_PACERS_BY_LOOP: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _E2BStartPacer] = weakref.WeakKeyDictionary()


def _get_e2b_pacer() -> _E2BStartPacer:
    loop = asyncio.get_running_loop()
    pacer = _E2B_PACERS_BY_LOOP.get(loop)
    if pacer is None:
        pacer = _E2BStartPacer()
        _E2B_PACERS_BY_LOOP[loop] = pacer
    return pacer


def _attach_e2b_start_pacer(trial: Any, *, min_gap_s: float) -> None:
    if min_gap_s <= 0:
        return
    env = getattr(
        trial, "agent_environment", None
    )  # config-access-exempt: offline FakeTrial doubles may omit Harbor's agent_environment
    if env is None:
        return
    orig_start = getattr(env, "start", None)  # config-access-exempt: optional wrapping of Harbor BaseEnvironment.start
    if not callable(orig_start):
        return

    @functools.wraps(orig_start)
    async def paced_start(*args: Any, **kwargs: Any) -> Any:
        # Pace only; Harbor's E2BEnvironment._create_sandbox owns transient create
        # retries, while start() as a whole is non-idempotent after sandbox creation.
        await _get_e2b_pacer().wait_turn(min_gap_s)
        return await orig_start(*args, **kwargs)

    try:
        env.start = paced_start
    except Exception:
        logger.debug("could not wrap %s.start for E2B pacing", type(env).__name__, exc_info=True)


def _active_timeout_router_url() -> str | None:
    explicit_url = (os.getenv("HARBOR_ACTIVE_TIMEOUT_ROUTER_URL") or "").strip()
    if explicit_url:
        return explicit_url.rstrip("/")
    if _env_flag("HARBOR_ACTIVE_TIMEOUT"):
        fallback_url = (os.getenv("SGLANG_ROUTER_URL") or "").strip()
        if not fallback_url:
            raise ValueError("HARBOR_ACTIVE_TIMEOUT requires HARBOR_ACTIVE_TIMEOUT_ROUTER_URL or SGLANG_ROUTER_URL")
        return fallback_url.rstrip("/")
    return None


def _max_pause_allowance_sec() -> float:
    return _env_nonnegative_float("HARBOR_MAX_PAUSE_ALLOWANCE_SEC", _DEFAULT_MAX_PAUSE_ALLOWANCE_S)


class _EngineActiveClock:
    """Clock advancing unless colocated SGLang rollout workers report HTTP 503 on ``/ready``."""

    def __init__(self, router_url: str, *, poll_interval_s: float = 2.0) -> None:
        self._router_url = router_url.rstrip("/")
        self._poll_interval_s = poll_interval_s
        self._last_ts = time.monotonic()
        self._active_s = 0.0
        self._paused_s = 0.0
        self._is_awake = True
        self._worker_urls: list[str] = []
        self._workers_fetched_ts = 0.0
        self._warned_unreachable = False
        self._rot_idx = 0
        self._waiters = 0
        self._task: asyncio.Task[None] | None = None

    def _advance(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        dt = max(0.0, now - self._last_ts)
        self._last_ts = now
        if self._is_awake:
            self._active_s += dt
        else:
            self._paused_s += dt

    def snapshot(self) -> tuple[float, float]:
        self._advance()
        return self._active_s, self._paused_s

    def _fetch_worker_urls_sync(self) -> list[str]:
        with urllib.request.urlopen(f"{self._router_url}/workers", timeout=2.0) as resp:
            payload = json.loads(resp.read())
        workers = payload.get("workers", payload) if isinstance(payload, dict) else payload
        if not isinstance(workers, list):
            return []
        return [w["url"].rstrip("/") for w in workers if isinstance(w, dict) and w.get("url")]

    def ensure_workers_discovered_sync(self) -> None:
        if self._worker_urls:
            return
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                urls = self._fetch_worker_urls_sync()
            except Exception as exc:
                last_exc = exc
                urls = []
            if urls:
                self._worker_urls = urls
                self._workers_fetched_ts = time.monotonic()
                return
            if attempt < 2:
                time.sleep(0.2)
        if last_exc is not None:
            raise RuntimeError(
                f"HARBOR_ACTIVE_TIMEOUT could not query {self._router_url}/workers: {last_exc}"
            ) from last_exc
        raise RuntimeError(f"HARBOR_ACTIVE_TIMEOUT router {self._router_url}/workers returned no rollout workers")

    def _probe_engines_awake_sync(self) -> bool:
        now = time.monotonic()
        if not self._worker_urls or (now - self._workers_fetched_ts) >= 30.0:
            try:
                urls = self._fetch_worker_urls_sync()
            except Exception as exc:
                logger.warning(f"Failed refreshing SGLang workers from {self._router_url}/workers: {exc}")
                if not self._worker_urls:
                    return True
            else:
                if urls:
                    self._worker_urls = urls
                    self._workers_fetched_ts = now
                else:
                    logger.warning(f"SGLang router {self._router_url}/workers returned no rollout workers")
                    if not self._worker_urls:
                        return True

        count = len(self._worker_urls)
        start = self._rot_idx % count
        self._rot_idx += 1
        saw_paused_503 = False
        last_err: Exception | None = None
        for offset in range(count):
            url = self._worker_urls[(start + offset) % count]
            try:
                with urllib.request.urlopen(f"{url}/ready", timeout=1.5) as resp:
                    if resp.status == 200:
                        self._warned_unreachable = False
                        return True
            except urllib.error.HTTPError as exc:
                with contextlib.closing(exc):
                    if exc.code == 503:
                        saw_paused_503 = True
                    else:
                        last_err = exc
            except Exception as exc:
                last_err = exc
        if saw_paused_503:
            self._warned_unreachable = False
            return False
        # Connection errors, timeouts, or non-503 responses indicate dead or unreachable
        # workers rather than a colocated pause; keep timers advancing and re-query /workers.
        self._workers_fetched_ts = 0.0
        if not self._warned_unreachable:
            self._warned_unreachable = True
            logger.warning(
                f"All SGLang workers unreachable or unhealthy on /ready (last error: {last_err}); "
                "keeping active trial timers running"
            )
        return True

    async def _poll_loop(self) -> None:
        pause_started_ts: float | None = None
        while True:
            awake = await asyncio.to_thread(self._probe_engines_awake_sync)
            now = time.monotonic()
            self._advance(now)
            if awake != self._is_awake:
                self._is_awake = awake
                if not awake:
                    pause_started_ts = now
                    logger.info("Colocated SGLang engines paused (/ready == 503); freezing active trial timers")
                else:
                    paused_dur = (now - pause_started_ts) if pause_started_ts is not None else 0.0
                    pause_started_ts = None
                    logger.info(
                        f"Colocated SGLang engines resumed after {paused_dur:.1f}s pause; resuming active trial timers"
                    )
            await asyncio.sleep(self._poll_interval_s)

    def acquire(self) -> None:
        self._waiters += 1
        if self._task is None or self._task.done():
            self._last_ts = time.monotonic()
            self._task = asyncio.get_running_loop().create_task(self._poll_loop())

    def release(self) -> None:
        self._waiters = max(0, self._waiters - 1)
        if self._waiters == 0 and self._task is not None and not self._task.done():
            self._task.cancel()
            self._task = None


# Shared per-(event loop, router_url) so concurrent trials reuse a single readiness poller.
_ACTIVE_CLOCKS_BY_LOOP: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, _EngineActiveClock]] = (
    weakref.WeakKeyDictionary()
)


def _get_engine_active_clock(router_url: str) -> _EngineActiveClock:
    loop = asyncio.get_running_loop()
    by_url = _ACTIVE_CLOCKS_BY_LOOP.get(loop)
    if by_url is None:
        by_url = {}
        _ACTIVE_CLOCKS_BY_LOOP[loop] = by_url
    clock = by_url.get(router_url)
    if clock is None:
        clock = _EngineActiveClock(router_url)
        by_url[router_url] = clock
    return clock


async def _wait_for_active_seconds(
    coro: Any,
    active_timeout_sec: float | None,
    *,
    clock: _EngineActiveClock,
    max_pause_allowance_sec: float = _DEFAULT_MAX_PAUSE_ALLOWANCE_S,
) -> Any:
    """Await ``coro`` bounded by ``active_timeout_sec`` of engine-unpaused time plus ``max_pause_allowance_sec``."""
    if active_timeout_sec is None:
        return await coro
    clock.acquire()
    task = asyncio.create_task(coro)
    start_active, start_paused = clock.snapshot()
    start_wall = time.monotonic()
    try:
        while not task.done():
            cur_active, cur_paused = clock.snapshot()
            elapsed_active = cur_active - start_active
            elapsed_paused = cur_paused - start_paused
            elapsed_wall = time.monotonic() - start_wall
            remaining_s = min(
                active_timeout_sec - elapsed_active,
                (active_timeout_sec + max_pause_allowance_sec) - elapsed_wall,
            )
            if remaining_s <= 0:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                raise TimeoutError(
                    f"active={elapsed_active:.1f}s/{active_timeout_sec:.1f}s, "
                    f"engine_paused={elapsed_paused:.1f}s, wall={elapsed_wall:.1f}s"
                )
            done, _ = await asyncio.wait({task}, timeout=min(max(remaining_s, 0.05), 2.0))
            if done:
                return task.result()
        return task.result()
    except asyncio.CancelledError:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        raise
    finally:
        clock.release()


def _attach_active_timeout(
    trial: Any,
    clock: _EngineActiveClock,
    *,
    max_pause_allowance_sec: float = _DEFAULT_MAX_PAUSE_ALLOWANCE_S,
) -> None:
    """Wrap ``trial._run_agent_phase`` so Harbor's inner agent timeout also pauses while engines sleep."""
    orig_phase = getattr(
        trial, "_run_agent_phase", None
    )  # config-access-exempt: offline FakeTrial doubles may omit Harbor Trial._run_agent_phase
    if not callable(orig_phase):
        return
    agent_timeout_cls: type[BaseException] = TimeoutError
    for mod_name in (type(trial).__module__, "harbor.trial.trial"):
        if (mod := sys.modules.get(mod_name)) is not None and (
            candidate := getattr(
                mod, "AgentTimeoutError", None
            )  # config-access-exempt: offline FakeTrial modules may omit Harbor's AgentTimeoutError
        ) is not None:
            agent_timeout_cls = candidate
            break

    @functools.wraps(orig_phase)
    async def active_timeout_phase(*, timeout_sec: float | None = None, **phase_kwargs: Any) -> Any:
        if timeout_sec is None:
            return await orig_phase(timeout_sec=None, **phase_kwargs)
        try:
            return await _wait_for_active_seconds(
                orig_phase(timeout_sec=None, **phase_kwargs),
                timeout_sec,
                clock=clock,
                max_pause_allowance_sec=max_pause_allowance_sec,
            )
        except TimeoutError as exc:
            raise agent_timeout_cls(f"Agent execution timed out after {timeout_sec} active seconds ({exc})") from exc

    try:
        trial._run_agent_phase = active_timeout_phase
    except Exception:
        logger.debug("could not wrap %s._run_agent_phase for active timeout", type(trial).__name__, exc_info=True)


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
    _active_timeout_router_url()
    _max_pause_allowance_sec()
    _ensure_provider_key()
    # every sample builds its trial config from the same environment, so a stand-in sample per harness checks it
    stand_in_metadata = {"instance_id": _stand_in_task_id(_tasks_dir())}
    for agent_name in HARNESS_BINDINGS:
        build_trial_config({**stand_in_metadata, "agent_name": agent_name}, "http://preflight.invalid/v1", {})
    if resolve_provider(env_type) == "e2b":
        _configure_e2b_connection_pool()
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
    api_key: str | None = None,
    **kwargs,
) -> dict[str, Any]:
    """Run one Harbor trial for the sample; return its verdict as metadata."""
    from harbor.trial.trial import Trial

    metadata = metadata or {}
    request_kwargs = request_kwargs or {}
    session_url = openai_session_url(base_url)
    instance_id = metadata.get("instance_id")

    # not the policy's doing: raising drops the sample instead of scoring it 0
    _ensure_provider_key()
    config = build_trial_config(metadata, session_url, request_kwargs, api_key=api_key)
    provider = resolve_provider(config.environment.type.value)
    if provider == "e2b":
        _configure_e2b_connection_pool()
    e2b_min_gap_s = _e2b_start_min_gap_secs() if provider == "e2b" else 0.0
    active_router_url = _active_timeout_router_url()
    max_pause_allowance_s = _max_pause_allowance_sec()
    trial_timeout_s = _trial_timeout_s(config.agent.override_timeout_sec)
    active_clock: _EngineActiveClock | None = None
    if active_router_url is not None:
        active_clock = _get_engine_active_clock(active_router_url)
        await asyncio.to_thread(active_clock.ensure_workers_discovered_sync)

    reporter = _TrialSandboxReporter(
        sandbox_key=_sandbox_key(config),
        task=str(instance_id) if instance_id else None,
        provider=config.environment.type.value,
    )
    reporter.start()
    try:
        trial = await Trial.create(config)
        if e2b_min_gap_s > 0:
            _attach_e2b_start_pacer(trial, min_gap_s=e2b_min_gap_s)
        reporter.attach(trial)
        if active_clock is not None:
            _attach_active_timeout(trial, active_clock, max_pause_allowance_sec=max_pause_allowance_s)
            result = await _wait_for_active_seconds(
                trial.run(),
                trial_timeout_s,
                clock=active_clock,
                max_pause_allowance_sec=max_pause_allowance_s,
            )
        else:
            # wait_for cancels the coroutine on expiry; Trial.run handles the
            # cancellation and stops its environment.
            result = await asyncio.wait_for(trial.run(), timeout=trial_timeout_s)
    except asyncio.TimeoutError:
        # The policy may be what is stalling, so this is a negative sample.
        reporter.error(f"TimeoutError: trial exceeded {trial_timeout_s}s")
        logger.error(f"Harbor trial for {instance_id} exceeded {trial_timeout_s}s; scoring 0")
        return _failed("TimeLimitExceeded")
    except Exception as e:
        reporter.error(type(e).__name__)
        logger.error(f"Harbor trial for {instance_id} failed: {e}", exc_info=True)
        return _failed("AgentError")
    else:
        if result_error := _trial_result_error(result):
            reporter.error(result_error)
    finally:
        reporter.finish()

    out = trial_result_to_metadata(result)
    out["trial_dir"] = str(trial.paths.trial_dir)
    logger.info(f"Harbor trial {instance_id}: exit_status={out['exit_status']} reward={out['reward']}")
    return out
