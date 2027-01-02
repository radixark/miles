"""Daytona-sandbox variant of the OpenEnv tbench2 agent function.

A drop-in alternative to ``openenv_agent_function.run`` for
``--custom-agent-function-path``: instead of sharing one env server
(OPENENV_ENV_URL), every episode gets its OWN Daytona cloud sandbox — built
from the task's OFFICIAL image plus an env server layer, deleted when the
episode ends. Full per-task image fidelity with zero shared infrastructure
(no Docker host, no long-lived env server) and zero cross-episode state
leakage.

The agent loop and training wrapper live in ``openenv_agent_function``
(sibling module) and are reused unchanged; this module only supplies its own
``run_episode`` — how an env comes into being (see the episode-wiring note
there). The image recipe lives in ``tb2_sandbox_recipe`` and its Daytona
materialization in ``tb2_sandbox_daytona``; the recipe bakes the installed
``tbench2_env`` package -- OpenEnv's Terminal-Bench-2 environment package --
into the image, so this variant needs the pinned tbench2_env install from
the README (canonical test.sh scoring and verifier-asset withholding built
into the server).

Env vars (the agent-loop ones in ``openenv_agent_function`` apply too):
  OPENENV_TB2_TASKS_DIR        path to a terminal-bench-2 checkout: build the
                     sandbox image declaratively per episode. Daytona finds
                     the image an unchanged definition already built, so only
                     the first episode of a task builds; there are no image
                     names to manage.
  DAYTONA_API_KEY              the Daytona API key, authenticating every
                     image build and sandbox create/delete. Read from the
                     worker's own node-local environment; nothing forwards
                     it. Supply it via platform-injected pod env, or by
                     exporting it in the shell that starts ray on a single
                     host.
  DAYTONA_API_KEY_FILE         fallback when DAYTONA_API_KEY is unset: path
                     of a file holding the key (default
                     ~/.config/daytona/api_key). Launchers forward this path
                     instead of the key itself, because ray runtime_env is
                     logged in plaintext. Point it at a file every node can
                     read: a dotfile, K8s Secret mount, or shared-FS path.
  OPENENV_DAYTONA_CREATE_CONCURRENCY  max in-flight sandbox creates (default 4).
  OPENENV_DAYTONA_CREATE_MAX_RETRIES  how many throttled creates to retry (default 8).

Everything describing ONE sandbox — the create and ready deadlines, and the
idle / lifetime backstop — is documented and read in ``tb2_sandbox_daytona``,
and the per-exec timeout inside it (TB2_COMMAND_TIMEOUT_S) in
``tb2_sandbox_recipe``, next to the code each one steers.
"""

import logging
from functools import partial
from pathlib import Path
from typing import Any

import openenv_sandbox_common as common
import tb2_sandbox_daytona

logger = logging.getLogger(__name__)


# Each episode materializes the per-task image declaratively from its
# definition, read off the local TB2 checkout (OPENENV_TB2_TASKS_DIR); repeats
# find the image an identical definition already built.
#
# The sandbox's env server is the tbench2_env baked by the recipe, installed
# per the README (at or after the huggingface/OpenEnv#1025 merge): canonical
# tests/test.sh scoring built into `evaluate`, task WORKDIR resolved
# server-side, verifier assets withheld. The launcher preflight rejects an
# older install outright, and the shared agent loop's harness-marker guard
# backstops it per episode.
#
# Creates are capped per rollout and retried with jittered backoff when Daytona
# throttles (OPENENV_DAYTONA_CREATE_* knobs). A create that finds no free
# capacity is not refused: Daytona queues it, up to the create deadline in
# tb2_sandbox_daytona.
def _is_throttle_error(exc: BaseException) -> bool:
    """True when Daytona refused a request only because too many came at once.

    The SDK types every HTTP 429, so no message is matched: a failed build's
    message carries its log, where a digest holding "429" would read as
    throttling. LimitExceededError is the 429 that waiting does not clear —
    creates over the organization's concurrent-sandbox limit wait in Daytona's
    queue, and this one says a limit is exhausted, that queue's own included.
    """
    # In-function import, deliberately: this is the classes' only use site, it
    # only runs on the failure path (where daytona is already in sys.modules,
    # having just raised `exc`), and offline tests must not require the SDK.
    try:
        from daytona.v2 import LimitExceededError, RateLimitError
    except ImportError:  # pragma: no cover - only without the daytona SDK
        return False
    return isinstance(exc, RateLimitError) and not isinstance(exc, LimitExceededError)


def _start_sandbox(task_id: str, tasks_dir: str) -> tuple[Any, str]:
    daytona = tb2_sandbox_daytona.make_daytona()
    sandbox, url = tb2_sandbox_daytona.create_task_sandbox(daytona, Path(tasks_dir) / task_id)
    return partial(tb2_sandbox_daytona.delete_sandbox, daytona, sandbox), url


BACKEND = common.SandboxBackend(
    provider="Daytona",
    start_sandbox=_start_sandbox,
    is_throttle=_is_throttle_error,
    logger=logger,
    **common.backend_knobs("DAYTONA"),
)

# Module-level entry points: `--custom-agent-function-path` resolves a module
# attribute, and the sibling tools reach run_episode the same way.
run_episode = BACKEND.run_episode
run = BACKEND.run
