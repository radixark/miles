"""The CUA-side launcher wiring: the Harbor example's, with computer-1's agent function and session images.

Separate from the launcher so it imports without the trainer's heavy dependencies.
"""

import os
import sys
from pathlib import Path

CUA_EXAMPLE_DIR = Path(__file__).resolve().parent
HARBOR_EXAMPLE_DIR = CUA_EXAMPLE_DIR.parent / "harbor"
# the Harbor example's modules import each other by bare name, as its own launcher runs them
if str(HARBOR_EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(HARBOR_EXAMPLE_DIR))

import launch_common  # noqa: E402

METADATA_KEY = launch_common.METADATA_KEY
preflight_task_dirs = launch_common.preflight_task_dirs

# what the agent function and its patches read on the worker, beyond what the Harbor example forwards
CUA_ENV_VARS = (
    "HARBOR_AGENT_IMPORT_PATH",
    "HARBOR_AGENT_KWARGS",
    "HARBOR_VERIFIER_IMPORT_PATH",
    "HARBOR_VERIFIER_KWARGS",
    "HARBOR_CUA_COORDINATE_SPACE",
    "HARBOR_CUA_DESKTOP",
    "HARBOR_CUA_SETTLE_SEC",
    "HARBOR_CUA_SCREENSHOT_SIZE",
    "HARBOR_CUA_CAPTURE_COMMAND",
    "HARBOR_CUA_KEEP_SCREENSHOTS",
)


def cua_pythonpath_dirs() -> list[str]:
    """This example's directory, then every directory the Harbor example's launchers put on the workers' PYTHONPATH."""
    return [str(CUA_EXAMPLE_DIR), *launch_common.agentic_pythonpath_dirs()]


def _swap(args: str, old: str, new: str) -> str:
    if args.count(old) != 1:
        raise ValueError(f"the Harbor example's agentic wiring no longer holds {old!r} exactly once")
    return args.replace(old, new)


def cua_train_args(
    *,
    tito_model: str,
    session_server_workers: int,
    shared_media_dir: str = "",
    session_server_port: int = 30000,
    session_server_external_host: str = "",
    agent_worker: str = "",
) -> str:
    """The Harbor example's agentic wiring, running computer-1 with its screenshots carried as session images.

    Session images need the tree session server with token-space media and the engines' token-space processor.
    The media go through ``shared_media_dir`` when every engine and trainer rank reads that directory, and
    inline in the session otherwise.
    """
    args = launch_common.agentic_train_args(
        tito_model=tito_model,
        session_server_workers=session_server_workers,
        session_server_port=session_server_port,
        session_server_external_host=session_server_external_host,
        agent_worker=agent_worker,
    )
    args = _swap(
        args,
        "--custom-agent-function-path harbor_agent_function.run ",
        "--custom-agent-function-path cua_agent_function.run ",
    )
    args = _swap(args, "--use-session-server ", "--use-session-server v2 --multimodal-token-space-processing ")
    media_args = f"--shared-media-dir {shared_media_dir} " if shared_media_dir else "--inline-media "
    return f"{args}--sglang-enable-token-space-processor {media_args}"


def cua_env_vars(args, *, agent_worker: bool = False) -> dict[str, str]:
    """The Harbor example's worker environment, preflighted on the launcher, plus computer-1's settings when set."""
    env = launch_common.harbor_env_vars(args, agent_worker=agent_worker)
    for var in CUA_ENV_VARS:
        if value := os.environ.get(var, "").strip():
            env[var] = value
    return env
