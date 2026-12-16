"""In-process agent function that trains Harbor's ``computer-1`` screenshot agent.

It builds on ``examples/experimental/harbor/harbor_agent_function.py``, which
must be on ``PYTHONPATH`` beside this file (the launcher puts both there): the
task dir, sandbox backend, timeouts, result mapping and failure semantics are
that module's, and its header documents their env vars. This module adds what
``computer-1`` needs on top:

  - the binding: computer-1 calls the model from the rollout worker through
    litellm, at the session URL, with Miles's sampling params on every call,
    screenshots enabled, and no ``max_seq_len`` (Harbor 0.28 refuses an
    option an agent does not declare);
  - the opt-in patches in ``computer_1_patches.py`` (0..999 click grid,
    driving a desktop the image already runs).

Env vars (read on the rollout worker), besides the Harbor example's:
  HARBOR_AGENT_IMPORT_PATH
                         ``module:Class`` Harbor builds instead of computer-1
  HARBOR_AGENT_KWARGS    JSON object added to ``AgentConfig.kwargs``, such as
                         ``desktop_width``; a key the binding sets is refused
  HARBOR_VERIFIER_IMPORT_PATH / HARBOR_VERIFIER_KWARGS
                         a Harbor verifier class, and its JSON kwargs, run in
                         place of the task's ``tests/``
  HARBOR_CUA_*           see ``computer_1_patches.py``
"""

import asyncio
import json
import logging
import os
from typing import Any

import harbor_agent_function as haf
from computer_1_patches import apply_coordinate_space, apply_existing_desktop

from miles.rollout.agentic.agent_function import InfraAbort
from miles.rollout.agentic.session import openai_session_url

logger = logging.getLogger(__name__)

AGENT_NAME = "computer-1"


def __getattr__(name: str) -> tuple[str, ...]:
    # computed per access, as the Harbor example's is: it imports the modules the import-path vars name
    if name != "WORKER_ENV":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return haf.WORKER_ENV


def _env_json_object(var: str) -> dict[str, Any]:
    value = json.loads(os.getenv(var, "") or "{}")
    if not isinstance(value, dict):
        raise ValueError(f"{var} must be a JSON object, got {type(value).__name__}")
    return value


def _computer_1_kwargs(session_url: str, api_key: str, sampling_params: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "api_base": session_url,
        "temperature": sampling_params.get("temperature"),
        "llm_kwargs": {**{k: v for k, v in sampling_params.items() if k != "temperature"}, "api_key": api_key},
        "provider": "litellm",
        "enable_images": True,
    }
    if max_turns := haf._env_int("HARBOR_AGENT_MAX_ITERATIONS"):
        kwargs["max_turns"] = max_turns
    return kwargs


def _agent_config(base, session_url: str, request_kwargs: dict[str, Any]):
    from harbor.models.trial.config import AgentConfig

    # the session ignores the key; the Harbor example hands every harness the same placeholder
    api_key = "dummy"
    kwargs = {
        **_computer_1_kwargs(session_url, api_key, request_kwargs),
        "model_info": base.agent.kwargs["model_info"],
    }
    extra = _env_json_object("HARBOR_AGENT_KWARGS")
    if clash := sorted(set(extra) & set(kwargs)):
        raise ValueError(f"HARBOR_AGENT_KWARGS sets {clash}, which the {AGENT_NAME} binding owns")
    import_path = os.getenv("HARBOR_AGENT_IMPORT_PATH", "").strip() or None
    return AgentConfig(
        name=None if import_path else AGENT_NAME,
        import_path=import_path,
        model_name=base.agent.model_name,
        override_timeout_sec=base.agent.override_timeout_sec,
        # Harbor 0.28 resolves computer-1's key from OPENAI_API_KEY, the agent env's before the worker's own
        env={"OPENAI_API_KEY": api_key},
        kwargs={**kwargs, **extra},
        extra_allowed_hosts=base.agent.extra_allowed_hosts,
    )


def _verifier_config():
    """The verifier class from ``HARBOR_VERIFIER_IMPORT_PATH``, or None to keep the Harbor example's."""
    from harbor.models.trial.config import VerifierConfig

    import_path = os.getenv("HARBOR_VERIFIER_IMPORT_PATH", "").strip() or None
    kwargs = _env_json_object("HARBOR_VERIFIER_KWARGS")
    if import_path is None:
        if kwargs:
            raise ValueError("HARBOR_VERIFIER_KWARGS needs HARBOR_VERIFIER_IMPORT_PATH")
        return None
    timeout = os.getenv("HARBOR_VERIFIER_TIMEOUT_SEC")
    return VerifierConfig(
        override_timeout_sec=float(timeout) if timeout else None, import_path=import_path, kwargs=kwargs
    )


def build_trial_config(metadata: dict[str, Any], session_url: str, request_kwargs: dict[str, Any]):
    """The Harbor example's trial config for this sample, with computer-1's agent and the verifier swapped in."""
    agent_name = str(metadata.get("agent_name") or AGENT_NAME)
    if agent_name != AGENT_NAME:
        raise ValueError(
            f"agent_name {agent_name!r}: this agent function runs {AGENT_NAME} only; "
            "use examples/experimental/harbor for other harnesses"
        )
    base = haf.build_trial_config({**metadata, "agent_name": AGENT_NAME}, session_url, request_kwargs)
    update = {"agent": _agent_config(base, session_url, request_kwargs)}
    if (verifier := _verifier_config()) is not None:
        update["verifier"] = verifier
    return base.model_copy(update=update)


async def preflight(args) -> None:
    """The Harbor example's startup checks, then computer-1's: its patches' settings and a stand-in trial config."""
    await haf.preflight(args)
    await asyncio.to_thread(_check_computer_1_setup)


def _check_computer_1_setup() -> None:
    import harbor.agents.computer_1.computer_1  # noqa: F401  # every trial imports it

    apply_coordinate_space()
    apply_existing_desktop()
    build_trial_config({"instance_id": haf._stand_in_task_id(haf._tasks_dir())}, "http://preflight.invalid/v1", {})


async def run(
    base_url: str,
    prompt: Any,
    request_kwargs: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    **kwargs,
) -> dict[str, Any]:
    """Run one computer-1 trial for the sample; return its verdict as metadata."""
    from harbor.trial.trial import Trial

    metadata = metadata or {}
    instance_id = metadata.get("instance_id")
    trial_timeout_s = haf._trial_timeout_s()

    # not the policy's doing: raising drops the sample instead of scoring it 0
    haf._ensure_provider_key()
    apply_coordinate_space()
    apply_existing_desktop()
    config = build_trial_config(metadata, openai_session_url(base_url), request_kwargs or {})

    # the Harbor example's run() from here on, which cannot take another config builder
    try:
        trial = await Trial.create(config)
        result = await asyncio.wait_for(trial.run(), timeout=trial_timeout_s)
    except asyncio.TimeoutError:
        logger.error(f"computer-1 trial for {instance_id} exceeded {trial_timeout_s}s; scoring 0")
        return haf._failed("TimeLimitExceeded")
    except Exception as e:
        logger.error(f"computer-1 trial for {instance_id} failed: {e}", exc_info=True)
        return haf._failed("AgentError")

    if (discard := haf._discard_cause(result)) is not None:
        cause, exc = discard
        raise InfraAbort(cause, f"computer-1 trial for {instance_id}: {exc.exception_type}: {exc.exception_message}")

    out = haf.trial_result_to_metadata(result)
    out["trial_dir"] = str(trial.paths.trial_dir)
    logger.info(f"computer-1 trial {instance_id}: exit_status={out['exit_status']} reward={out['reward']}")
    return out
