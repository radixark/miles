"""Harbor's computer-1 as a Miles agent function: one trial per sample, on the desktop its task image runs.

It builds on ``examples/experimental/harbor/harbor_agent_function.py``, which must be on ``PYTHONPATH`` beside this
file: the task dir, sandbox backend, timeouts, result mapping and failure semantics are that module's, and its
header documents their env vars. On top, computer-1 calls the model from the rollout worker through litellm at the
session URL, with Miles's sampling on every call and screenshots on, and ``computer_1_patches`` fits it to Qwen and
to the image's desktop.

Env vars (read on the rollout worker); the defaults are the Lite.OSWorld template's:
  HARBOR_CUA_CAPTURE_COMMAND   command run in the sandbox as ``<command> <png>`` to write the screenshot
                               (default /opt/lite-eval/bin/capture)
  HARBOR_CUA_DESKTOP_SIZE      ``WIDTHxHEIGHT`` of the desktop (default 1920x1080)
  HARBOR_CUA_SETTLE_SEC        seconds to wait after each action that changes the screen (default 2.0)
  HARBOR_CUA_KEEP_SCREENSHOTS  most screenshots one request carries, the current one included (default 2)
"""

import asyncio
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

import computer_1_patches
import harbor_agent_function as haf

from miles.rollout.agentic.agent_function import InfraAbort
from miles.rollout.agentic.session import openai_session_url

logger = logging.getLogger(__name__)

AGENT_NAME = "computer-1"
# the session server ignores the key; the Harbor example hands every harness this placeholder
_API_KEY = "dummy"


def __getattr__(name: str) -> tuple[str, ...]:
    # computed per access, as the Harbor example's is
    if name != "WORKER_ENV":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return haf.WORKER_ENV


@dataclass(frozen=True)
class Settings:
    capture_command: str
    desktop_size: tuple[int, int]
    settle_sec: float
    keep_screenshots: int

    @classmethod
    def from_env(cls) -> "Settings":
        size = os.getenv("HARBOR_CUA_DESKTOP_SIZE", "1920x1080").strip()
        if (match := re.fullmatch(r"([1-9]\d*)x([1-9]\d*)", size)) is None:
            raise ValueError(f"HARBOR_CUA_DESKTOP_SIZE={size!r}; expected WIDTHxHEIGHT")
        keep = int(os.getenv("HARBOR_CUA_KEEP_SCREENSHOTS", "2"))
        if keep < 1:
            raise ValueError("HARBOR_CUA_KEEP_SCREENSHOTS must be at least 1: the request needs the current screen")
        return cls(
            capture_command=os.getenv("HARBOR_CUA_CAPTURE_COMMAND", "").strip() or "/opt/lite-eval/bin/capture",
            desktop_size=(int(match[1]), int(match[2])),
            settle_sec=float(os.getenv("HARBOR_CUA_SETTLE_SEC", "2.0")),
            keep_screenshots=keep,
        )

    def apply_patches(self) -> None:
        computer_1_patches.apply(
            settle_sec=self.settle_sec, capture_command=self.capture_command, keep_screenshots=self.keep_screenshots
        )


def _agent_kwargs(session_url: str, sampling_params: dict[str, Any], settings: Settings) -> dict[str, Any]:
    width, height = settings.desktop_size
    kwargs: dict[str, Any] = {
        "api_base": session_url,
        "temperature": sampling_params.get("temperature"),
        "llm_kwargs": {**{k: v for k, v in sampling_params.items() if k != "temperature"}, "api_key": _API_KEY},
        "provider": "litellm",
        "enable_images": True,
        "desktop_width": width,
        "desktop_height": height,
        "window_width": width,
        "window_height": height,
    }
    if max_turns := haf._env_int("HARBOR_AGENT_MAX_ITERATIONS"):
        kwargs["max_turns"] = max_turns
    return kwargs


def build_trial_config(metadata: dict[str, Any], session_url: str, request_kwargs: dict[str, Any], settings: Settings):
    """The Harbor example's trial config for this sample, with computer-1 as its agent."""
    from harbor.models.trial.config import AgentConfig

    if (agent_name := metadata.get("agent_name") or AGENT_NAME) != AGENT_NAME:
        raise ValueError(f"agent_name {agent_name!r}: this agent function runs {AGENT_NAME} only")
    base = haf.build_trial_config({**metadata, "agent_name": AGENT_NAME}, session_url, request_kwargs)
    agent = AgentConfig(
        name=AGENT_NAME,
        model_name=base.agent.model_name,
        override_timeout_sec=base.agent.override_timeout_sec,
        # Harbor 0.28 resolves computer-1's key from OPENAI_API_KEY, the agent env's before the worker's own
        env={"OPENAI_API_KEY": _API_KEY},
        # no max_seq_len: Harbor refuses an option computer-1 does not declare
        kwargs={**_agent_kwargs(session_url, request_kwargs, settings), "model_info": base.agent.kwargs["model_info"]},
        extra_allowed_hosts=base.agent.extra_allowed_hosts,
    )
    return base.model_copy(update={"agent": agent})


async def preflight(args) -> None:
    """The Harbor example's startup checks, then computer-1's settings and a stand-in trial config."""
    await haf.preflight(args)
    await asyncio.to_thread(_check_computer_1_setup)


def _check_computer_1_setup() -> None:
    settings = Settings.from_env()
    settings.apply_patches()
    stand_in = {"instance_id": haf._stand_in_task_id(haf._tasks_dir())}
    build_trial_config(stand_in, "http://preflight.invalid/v1", {}, settings)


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
    settings = Settings.from_env()
    settings.apply_patches()
    config = build_trial_config(metadata, openai_session_url(base_url), request_kwargs or {}, settings)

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
