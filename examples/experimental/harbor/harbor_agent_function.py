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
  HARBOR_ENV_TYPE        Harbor ``EnvironmentType`` value, or a provider in
                         ``PROVIDER_CREDENTIALS`` that declares ``harbor_import_path``
                         (e.g. ``ate-env``) (required; no default -- it decides
                         whose quota a run spends)
  HARBOR_ENV_IMPORT_PATH optional ``module:Class`` override for an external
                         Harbor ``BaseEnvironment`` plugin
  HARBOR_ENV_KWARGS      JSON object passed as ``EnvironmentConfig.kwargs``
                         (backend-specific, e.g. Daytona's auto_snapshot)
  HARBOR_ATE_ENV_WARM    opt-in (``1``/``true``): warm ``HARBOR_TASKS_DIR``
                         images via ``ate_env_harbor.warm`` once in ``preflight``
                         (paired with optional ``HARBOR_ATE_ENV_WARM_NODES``,
                         ``HARBOR_ATE_ENV_WARM_SELECTOR``, ``HARBOR_ATE_ENV_WARM_PARALLEL``)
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

Failure semantics: a verdict is returned as-is; agent/model failures without a
verdict score 0 with a named ``exit_status`` (``TimeLimitExceeded``,
``SequenceLengthLimitExceeded``, ``AgentError``), matching the agent-server
path. Infrastructure faults (lost/unavailable sandboxes, control-plane RPC or
transport errors) return ``exit_status="InfrastructureError"`` with
``reward=None`` so Miles's missing-reward filter drops and resamples the group
instead of training on a 0.0 reward. Setup errors raise instead, which aborts
only this sample: ``preflight`` has already checked, before the first rollout,
the setup every trial on this host shares, so an error here belongs to this
sample, such as a row whose task dir is missing.
"""

import asyncio
import functools
import importlib
import inspect
import json
import logging
import math
import os
import re
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aenv_cli import preflight_aenv

from miles.rollout.agentic.credentials import PROVIDER_CREDENTIALS, resolve_provider, resolve_provider_api_key
from miles.rollout.agentic.session import openai_session_url

logger = logging.getLogger(__name__)

_DEFAULT_AGENT_TRIAL_TIMEOUT_S = 7200
_DEFAULT_AGENT_MAX_INPUT_TOKENS = 32768
_SAFE_INSTANCE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# Harbor exception class names -> the exit_status vocabulary the reward path reads.
_TIMEOUT_EXCEPTIONS = {"AgentTimeoutError", "VerifierTimeoutError", "EnvironmentStartTimeoutError"}
_OUTPUT_LIMIT_EXCEPTIONS = {"MaxSeqLenExceededError", "SingleTurnMaxSeqLenExceededError"}
# Sandbox/provider/transport faults that are not the policy's doing: leave
# reward=None so Miles's apply_missing_reward_filter drops the group instead of
# scoring it 0.0.
_INFRASTRUCTURE_EXCEPTIONS = {
    "InfrastructureError",
    "SandboxUnavailableError",
    "SandboxLostError",
    "SandboxStartError",
    "SandboxProtocolError",
    "ProcessLostError",
    "PreflightError",
    "RpcError",
    "ConnectionError",
    "ConnectionResetError",
    "ConnectionRefusedError",
    "BrokenPipeError",
}


def _is_infrastructure_exception(exc: BaseException) -> bool:
    return any(cls.__name__ in _INFRASTRUCTURE_EXCEPTIONS for cls in type(exc).__mro__)


def _trial_timeout_s() -> int:
    """The wall-clock cap run() puts on one trial; the longest a trial can live."""
    return int(os.environ.get("AGENT_TRIAL_TIMEOUT", _DEFAULT_AGENT_TRIAL_TIMEOUT_S))


def _env_flag(var: str) -> bool:
    return os.getenv(var, "false").lower() in ("1", "true", "t")


def _env_int(var: str) -> int | None:
    raw = os.getenv(var)
    return int(raw) if raw else None


def _agent_max_input_tokens() -> int:
    value = _env_int("AGENT_MAX_INPUT_TOKENS")
    if value is None:
        return _DEFAULT_AGENT_MAX_INPUT_TOKENS
    if value <= 0:
        raise ValueError("AGENT_MAX_INPUT_TOKENS must be a positive integer")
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
    # runs inside the rollout worker rather than the sandbox
    runs_on_host: bool = False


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


def _mini_swe_agent_kwargs(
    session_url: str, api_key: str, sampling_params: dict[str, Any], model: str, max_seq_len: int | None
) -> dict[str, Any]:
    # mini-swe-agent v3 reads model.context_window every turn and fails on models
    # absent from LiteLLM's registry; v2 ignores the key
    context_window = max_seq_len or _agent_max_input_tokens()
    return {"config": {"model": {"context_window": context_window}}}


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
    "terminus-2": HarnessBinding(kwargs=_terminus_kwargs, env=_openai_env, runs_on_host=True),
    "terminus-1": HarnessBinding(kwargs=_terminus_kwargs, env=_openai_env, runs_on_host=True),
    "terminus": HarnessBinding(kwargs=_terminus_kwargs, env=_openai_env, runs_on_host=True),
    "claude-code": HarnessBinding(kwargs=_claude_code_kwargs, env=_claude_code_env),
    "opencode": HarnessBinding(
        kwargs=_opencode_kwargs,
        env=_opencode_env,
        model_name=lambda model: "/".join(_opencode_provider_model(model)),
    ),
    "mini-swe-agent": HarnessBinding(kwargs=_mini_swe_agent_kwargs, env=_mini_swe_agent_env),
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


def _harbor_import_path(raw_env_type: str) -> str | None:
    """External Harbor ``module:Class`` path from env override or provider registry."""
    if override := os.getenv("HARBOR_ENV_IMPORT_PATH", "").strip():
        return override
    spec = PROVIDER_CREDENTIALS.get(resolve_provider(raw_env_type))
    return spec.get("harbor_import_path") if spec else None


def _load_import_path(import_path: str) -> Any:
    module_name, sep, attr = import_path.partition(":")
    if not sep or not module_name.strip() or not attr.strip():
        raise ValueError(f"invalid HARBOR_ENV_IMPORT_PATH {import_path!r}: expected 'module:Class'")
    module = importlib.import_module(module_name.strip())
    return getattr(
        module, attr.strip()
    )  # config-access-exempt: Harbor external environment import_path resolves a user/provider-configured class name


def _ensure_provider_key() -> None:
    """Resolve the key file the launcher forwarded (by PATH) into the env var the
    provider's SDK reads. Modal needs nothing here: its SDK reads the config file
    MODAL_CONFIG_PATH names. Providers with ``sdk_reads_key_file`` read their
    ``file_env_var`` natively, so we validate the credential without copying its
    value into ``key_env_vars`` (which would conflict on SDKs that forbid setting both)."""
    spec = PROVIDER_CREDENTIALS.get(resolve_provider(_harbor_env_type()))
    if not spec or len(spec["key_env_vars"]) != 1:
        return
    key_env = spec["key_env_vars"][0]
    if os.getenv(key_env, "").strip():
        return
    if spec.get("sdk_reads_key_file"):
        # Validate that a non-empty token file is readable, then hand only the
        # file PATH to the SDK instead of duplicating the secret into key_env.
        resolve_provider_api_key(key_env, spec["file_env_var"], spec["default_path"])
        if not os.getenv(spec["file_env_var"], "").strip():
            os.environ[spec["file_env_var"]] = str(Path(spec["default_path"]).expanduser())
        return
    os.environ[key_env] = resolve_provider_api_key(key_env, spec["file_env_var"], spec["default_path"])


def _environment_config():
    """``HARBOR_ENV_TYPE`` straight through to Harbor's ``EnvironmentType`` (or an
    external ``import_path`` plugin declared in ``PROVIDER_CREDENTIALS`` /
    ``HARBOR_ENV_IMPORT_PATH``): adding a backend is Harbor's or the plugin's job,
    not a branch here. Backend-specific settings ride in ``HARBOR_ENV_KWARGS``
    (a JSON object) as ``EnvironmentConfig.kwargs``."""
    from harbor.models.environment_type import EnvironmentType
    from harbor.models.trial.config import EnvironmentConfig

    raw = _harbor_env_type()
    if not raw:
        raise ValueError("set HARBOR_ENV_TYPE to the Harbor environment type to run trials on (e.g. e2b, daytona)")
    import_path = _harbor_import_path(raw)
    env_type = None if import_path else EnvironmentType(raw)  # raises on an unknown backend instead of guessing
    kwargs = json.loads(os.getenv("HARBOR_ENV_KWARGS", "{}") or "{}")
    provider = resolve_provider(raw if import_path else env_type.value)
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
    if import_path:
        return EnvironmentConfig(import_path=import_path, delete=True, kwargs=kwargs, **overrides, **policies)
    return EnvironmentConfig(type=env_type, delete=True, kwargs=kwargs, **overrides, **policies)


def build_trial_config(
    metadata: dict[str, Any],
    session_url: str,
    request_kwargs: dict[str, Any],
    *,
    api_key: str | None = None,
    cluster_session_url: str | None = None,
):
    from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig, VerifierConfig

    tasks_dir = _tasks_dir()
    agent_name = str(metadata.get("agent_name") or "mini-swe-agent")
    model = f"openai/{os.getenv('AGENT_MODEL_NAME', 'model')}"
    # A trial without session authentication must not inherit the worker's credentials.
    resolved_api_key = api_key or "dummy"
    binding = HARNESS_BINDINGS.get(agent_name, _DEFAULT_BINDING)
    # another node's external address may be unreachable from inside the cluster
    agent_session_url = cluster_session_url if binding.runs_on_host and cluster_session_url else session_url

    raw_max_seq_len = metadata.get("max_seq_len") or _env_int("HARBOR_MAX_SEQ_LEN")
    max_seq_len = int(raw_max_seq_len) if raw_max_seq_len is not None else None
    agent_kwargs = binding.kwargs(agent_session_url, resolved_api_key, request_kwargs, model, max_seq_len)
    agent_kwargs["model_info"] = {
        "max_input_tokens": _agent_max_input_tokens(),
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

    agent_timeout = os.getenv("AGENT_TIMEOUT")
    return TrialConfig(
        task=TaskConfig(path=_task_path(tasks_dir, str(metadata.get("instance_id", "")))),
        agent=AgentConfig(
            name=agent_name,
            model_name=binding.model_name(model),
            override_timeout_sec=float(agent_timeout) if agent_timeout else None,
            env=binding.env(agent_session_url, resolved_api_key),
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
        elif exc_type in _INFRASTRUCTURE_EXCEPTIONS:
            exit_status = "InfrastructureError"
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
    if exit_status == "InfrastructureError":
        reward: float | None = None
    else:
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


def _failed(exit_status: str, *, reward: float | None = 0.0) -> dict[str, Any]:
    return {"reward": reward, "exit_status": exit_status, "eval_report": {}, "agent_metrics": {}}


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
    for attr in ("sandbox_id", "_sandbox_id", "env_id", "_env_id"):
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
    tasks_dir = _tasks_dir()
    stand_in_metadata = {"instance_id": _stand_in_task_id(tasks_dir)}
    last_cfg = None
    for agent_name in HARNESS_BINDINGS:
        last_cfg = build_trial_config(
            {**stand_in_metadata, "agent_name": agent_name}, "http://preflight.invalid/v1", {}
        )
    if resolve_provider(env_type) == "e2b":
        _check_e2b_api()
    if import_path := _harbor_import_path(env_type):
        env_kwargs = dict(
            getattr(last_cfg.environment, "kwargs", None) or {}
        )  # config-access-exempt: external plugins pass their kwargs to preflight
        _check_external_provider_preflight(import_path, env_kwargs)
        if resolve_provider(env_type) == "ate-env" and _env_flag("HARBOR_ATE_ENV_WARM"):
            _warm_ate_env_dataset(tasks_dir, env_kwargs)


def _check_external_provider_preflight(import_path: str, env_kwargs: dict[str, Any]) -> None:
    """Invoke ``preflight`` on an external Harbor provider class when it defines one."""
    env_cls = _load_import_path(import_path)
    hook = getattr(
        env_cls, "preflight", None
    )  # config-access-exempt: Harbor BaseEnvironment.preflight is optional on third-party plugins
    if not callable(hook):
        return
    try:
        sig = inspect.signature(hook)
        if any(
            p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.VAR_POSITIONAL,
            )
            for p in sig.parameters.values()
        ):
            hook(env_kwargs)
        else:
            hook()
    except SystemExit as e:
        raise RuntimeError(str(e) or f"{import_path} preflight failed") from e


def _warm_ate_env_dataset(tasks_dir: Path, env_kwargs: dict[str, Any]) -> None:
    """Opt-in once-per-run image & golden-snapshot warming for ``ate-env``."""
    from ate_env_harbor.warm import main as warm_main

    argv = [str(tasks_dir)]
    if api_url := env_kwargs.get("api_url"):
        argv += ["--api", str(api_url)]
    if atespace := env_kwargs.get("atespace"):
        argv += ["--atespace", str(atespace)]
    if template := env_kwargs.get("template"):
        argv += ["--template", str(template)]
    if prefix := env_kwargs.get("template_prefix"):
        argv += ["--template-prefix", str(prefix)]
    selector = os.getenv("HARBOR_ATE_ENV_WARM_SELECTOR", "").strip()
    if not selector and (ws := env_kwargs.get("worker_selector")):
        selector = ",".join(f"{k}={v}" for k, v in ws.items()) if isinstance(ws, dict) else str(ws)
    if selector:
        argv += ["--selector", selector]
    if nodes := _env_int("HARBOR_ATE_ENV_WARM_NODES"):
        argv += ["--nodes", str(nodes)]
    if parallel := _env_int("HARBOR_ATE_ENV_WARM_PARALLEL"):
        argv += ["--parallel", str(parallel)]
    rc = warm_main(argv)
    if rc:
        raise RuntimeError(f"ate_env_harbor.warm failed with exit code {rc} for {tasks_dir}")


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
    cluster_base_url: str | None = None,
    **kwargs,
) -> dict[str, Any]:
    """Run one Harbor trial for the sample; return its verdict as metadata."""
    from harbor.trial.trial import Trial

    metadata = metadata or {}
    request_kwargs = request_kwargs or {}
    session_url = openai_session_url(base_url)
    cluster_session_url = openai_session_url(cluster_base_url) if cluster_base_url else None
    instance_id = metadata.get("instance_id")
    trial_timeout_s = _trial_timeout_s()

    # not the policy's doing: raising drops the sample instead of scoring it 0
    _ensure_provider_key()
    config = build_trial_config(
        metadata,
        session_url,
        request_kwargs,
        api_key=api_key,
        cluster_session_url=cluster_session_url,
    )

    env_type = getattr(
        config.environment, "type", None
    )  # config-access-exempt: external import_path environments omit EnvironmentConfig.type
    reporter = _TrialSandboxReporter(
        sandbox_key=_sandbox_key(config),
        task=str(instance_id) if instance_id else None,
        provider=env_type.value if env_type is not None else _harbor_env_type(),
    )
    reporter.start()
    try:
        trial = await Trial.create(config)
        reporter.attach(trial)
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
        if _is_infrastructure_exception(e):
            logger.error(
                f"Harbor trial for {instance_id} hit infrastructure error; dropping sample: {e}", exc_info=True
            )
            return _failed("InfrastructureError", reward=None)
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
