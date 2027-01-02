"""Daytona materialization of the per-task Terminal-Bench-2 sandbox recipe.

The recipe itself — the shell layers that turn a task's official image into a
combined task+env-server image — lives in ``tb2_sandbox_recipe`` (sibling module)
and is provider-agnostic. This module is everything Daytona-specific about
turning that recipe into a running cloud sandbox, on Daytona's v2 API
(``daytona.v2``, SDK 2.20 or newer):

  ``ensure_task_image(...)``  build the task's image, or find the one an
      identical definition already built. Daytona identifies an unnamed image
      by its definition, so editing the recipe re-bakes, repeats cost one
      lookup, and there are no names to manage; an image no sandbox was
      created from for seven days is deleted by Daytona.
  ``create_task_sandbox(...)``  per-episode: create a sandbox from that image,
      start ``server_cmd()``, wait for /health, return ``(sandbox,
      base_url)``. Sandboxes carry ownership labels (task / launcher / run id)
      and an idle timeout armed as a dead-man's switch: a keepalive thread
      resets it while the creating process lives, so a hard-killed caller's
      orphans are deleted instead of billing forever. A lifetime past the
      episode cap ends the ones that switch cannot catch.

There is deliberately no bake step here: the image definition IS the cache
key, so the first create for a task warms exactly what later creates hit.
"""

import os
import threading
import time
from pathlib import Path

import tb2_sandbox_recipe as recipe
from tb2_sandbox_recipe import (
    COMMAND_TIMEOUT_S,
    resolve_docker_image,
    sandbox_labels,
    server_cmd,
    server_layer_commands,
    task_env_resources,
    wait_server_ready,
)
from miles.rollout.agentic.credentials import resolve_provider_api_key


# Every knob describing ONE Daytona sandbox lives here, next to the create
# that uses it; the backend module keeps only the fan-out knobs. Read at import:
# a rollout worker is a fresh process per run.
_READY_TIMEOUT_S = float(os.getenv("OPENENV_DAYTONA_READY_TIMEOUT_S", "300"))

_ENV_SERVER_PORT = 8000


def build_task_image(task_dir: Path, docker_image: str | None = None):
    """Daytona-declarative expression of the recipe (same layers as a
    Dockerfile expression would use)."""
    from daytona.v2 import ImageBuilder

    task_dir = Path(task_dir)
    base = resolve_docker_image(task_dir, docker_image)
    return (
        ImageBuilder.from_registry(base).run_commands(*server_layer_commands(task_dir))
        # Daytona runs the image's ENTRYPOINT/CMD at boot. A sleep replaces
        # whatever the task image declares, so what runs next to the task is
        # the recipe's decision; server_cmd() is started per sandbox.
        .entrypoint("sleep", "infinity")
    )


def ensure_task_image(daytona, task_dir: Path, *, timeout_s: float) -> str:
    """The id of the task's image, built if this definition has none yet.

    Needs no lock across a rollout's episodes: concurrent submissions of one
    definition resolve to one image and one build. *timeout_s* bounds this
    caller's wait and the time the build may queue for a builder; a build that
    is already running carries on past it, for the next episode to find.
    """
    image = daytona.images.build(build_task_image(task_dir), create_timeout_seconds=int(timeout_s))
    image = daytona.images.get(image.id, wait="ready", timeout=timeout_s)
    if image.status != "ready":
        raise RuntimeError(f"{task_dir.name}: Daytona image {image.id} is {image.status}: {image.error}")
    return image.id


def task_resources(task_dir: Path):
    """A fixed-size sandbox from ``task.toml [environment]``.

    One core per CPU, although Daytona counts a core as two vCPUs: the official
    solution of crack-7z-hash takes 10 minutes on a core, and on half of one it
    had not finished after 45.

    Each limit equals its request. Left out, the limits default to far more
    than any task declares (16 cores, 128 GiB), and the agent would see and
    use that machine instead of the task's.
    """
    from daytona.v2 import Resources

    cpus, memory_mb, storage_mb = task_env_resources(task_dir)
    return Resources(
        cpu=cpus,
        cpu_max=cpus,
        memory_mib=memory_mb,
        memory_max_mib=memory_mb,
        disk_mib=storage_mb,
        disk_max_mib=storage_mb,
    )


# Keepalive cadence: 6 beats per 30-minute idle window, and up to 3
# consecutive failed beats (15 minutes of API blips) tolerated before the
# thread concludes the sandbox is gone and exits.
_KEEPALIVE_INTERVAL_S = 300.0
_KEEPALIVE_MAX_CONSECUTIVE_FAILURES = 3


def _start_keepalive(sandbox, task_id: str) -> None:
    """Reset the sandbox's idle timer for as long as THIS process lives.

    An episode's I/O is a WebSocket through Daytona's preview proxy, which
    counts as activity only while the client sends data — so without a
    heartbeat a healthy episode in a long generation or a long command could
    be deleted mid-run (see recipe.start_keepalive for the dead-man's-switch
    lifetime contract)."""
    recipe.start_keepalive(
        sandbox.reset_idle_timer,
        f"tb2-sandbox-keepalive-{task_id}",
        interval_s=_KEEPALIVE_INTERVAL_S,
        max_consecutive_failures=_KEEPALIVE_MAX_CONSECUTIVE_FAILURES,
    )


# How much longer than Daytona's own create deadline to wait for its answer, so
# that a create that missed it fails with Daytona's reason, not a bare timeout.
_CREATE_ANSWER_MARGIN_S = 15


def _create_sandbox(daytona, image_id: str, *, start_timeout_s: int, **options):
    """A started sandbox, or an error that leaves none behind.

    A create that finds no free capacity is accepted and queued, by default
    for up to a day: started after its episode gave up, the sandbox would run
    for nobody. So Daytona gets the caller's deadline too, and whatever a
    failed create left is deleted.
    """
    from daytona.v2 import SandboxCreateConnectionError, SandboxCreateRequestTimeoutError, SandboxTerminalStateError

    options["create_timeout_seconds"] = start_timeout_s
    options["wait_seconds"] = start_timeout_s + _CREATE_ANSWER_MARGIN_S
    try:
        try:
            sandbox = daytona.create(image_id, **options)
        except (SandboxCreateConnectionError, SandboxCreateRequestTimeoutError) as e:
            # The answer was lost, so a sandbox may exist that nobody holds.
            # The same key returns that one rather than creating a second. If
            # this answer is lost too, the idle timeout reclaims the sandbox.
            sandbox = daytona.create(image_id, idempotency_key=e.idempotency_key, **options)
    except SandboxTerminalStateError as e:  # QueueTimeoutError (never placed) included
        _delete_after_failure(daytona, e.sandbox_id)
        raise
    if sandbox.state != "started":
        _delete_after_failure(daytona, sandbox.id)
        raise TimeoutError(f"Daytona sandbox {sandbox.id} is {sandbox.state} after {start_timeout_s}s")
    return sandbox


def create_task_sandbox(
    daytona,
    task_dir: Path,
    *,
    command_timeout_s: int = COMMAND_TIMEOUT_S,
    create_timeout_s: float = 1800.0,
    ready_timeout_s: float = _READY_TIMEOUT_S,
    # Deliberately an argument rather than an env knob, unlike the E2B/Modal
    # TTLs: the keepalive cadence above is written against it. Retuning it
    # means rethinking the heartbeat, not turning a dial.
    idle_timeout_s: int = 1800,
):
    """Create ONE per-episode sandbox for *task_dir* from its image.

    Returns ``(sandbox, base_url)``. Caller must ``delete_sandbox(daytona,
    sandbox)`` when the episode ends. *create_timeout_s* covers the image (the
    first create for a task pays its build) and the sandbox's start, time in
    Daytona's capacity queue included.

    Orphan TTL: a caller that dies without reaching its delete (SIGKILL, OOM,
    node loss) leaks the sandbox. The keepalive thread (see
    ``_start_keepalive``) stops with it, and Daytona deletes the sandbox
    *idle_timeout_s* after the last beat. A sandbox whose delete failed while
    the process lives on is deleted at ``recipe.max_lifetime_s()`` instead,
    which also replaces Daytona's default lifetime of five minutes.
    """
    task_dir = Path(task_dir)
    lifetime_s = recipe.max_lifetime_s()
    deadline = time.monotonic() + create_timeout_s
    image_id = ensure_task_image(daytona, task_dir, timeout_s=create_timeout_s)
    sandbox = _create_sandbox(
        daytona,
        image_id,
        start_timeout_s=max(1, int(deadline - time.monotonic())),
        resources=task_resources(task_dir),
        labels=sandbox_labels(task_dir),
        lifecycle_policy={
            "idle_expiry_seconds": idle_timeout_s,
            "on_idle_timeout": "delete",
            "timeout_seconds": lifetime_s,
            "on_timeout": "delete",
        },
    )
    try:
        sandbox.process.start(server_cmd(command_timeout_s, default_task_id=task_dir.name), name="openenv-server")
        # The URL is its own credential, so the env client needs no auth header.
        url = sandbox.ports.signed_preview_link(_ENV_SERVER_PORT, expires_in_seconds=lifetime_s).url
        wait_server_ready(url, timeout_s=ready_timeout_s)
        _start_keepalive(sandbox, task_dir.name)
        return sandbox, url
    except Exception:
        _delete_after_failure(daytona, sandbox)
        raise


_DELETE_ATTEMPTS = 3


def delete_sandbox(daytona, sandbox) -> None:
    """Delete a sandbox created here, given as a handle or an id.

    Tried again on any failure: the SDK sends a delete once, deleting twice is
    harmless, and until its lifetime ends a leftover takes up one of the
    organization's concurrent sandboxes.
    """
    for attempt in range(1, _DELETE_ATTEMPTS + 1):
        try:
            daytona.delete(sandbox)
            return
        except Exception:
            if attempt == _DELETE_ATTEMPTS:
                raise
            time.sleep(2**attempt)


def _delete_after_failure(daytona, sandbox) -> None:
    try:
        delete_sandbox(daytona, sandbox)
    except Exception:
        pass  # cleanup must not mask the real failure; the lifecycle policy reclaims it


_DEFAULT_API_KEY_FILE = "~/.config/daytona/api_key"


def resolve_api_key() -> str:
    """The Daytona API key: DAYTONA_API_KEY, else the key file (see
    recipe.resolve_provider_api_key for the file-indirection rationale)."""
    return resolve_provider_api_key("DAYTONA_API_KEY", "DAYTONA_API_KEY_FILE", _DEFAULT_API_KEY_FILE)


_client_lock = threading.Lock()
_client = None


def make_daytona():
    """The process's Daytona v2 client: key from resolve_api_key(). Public:
    callers driving create_task_sandbox() need a client configured this way.

    Built once and shared: a client owns a connection pool and an event-loop
    thread, and this runs once per sandbox-create attempt, retries included, so
    a client per call turns a spell of API failures into a socket leak.
    """
    global _client
    with _client_lock:
        if _client is None:
            from daytona import Daytona, DaytonaConfig

            _client = Daytona(DaytonaConfig(api_key=resolve_api_key())).v2
        return _client
