"""The HUD runtime provider this example runs on: one Daytona sandbox per episode.

A HUD provider is a callable that places one task: an async context manager
yielding the address of the environment's control channel. The provider that
came with ``hud`` calls Daytona's v0 API, and HUD dropped it in 0.6.24 for
projects to keep their own. This one uses the v2 API (``daytona.v2``, SDK 2.20
or newer) and does only what the recipe needs:

- The image is built from the env package's ``Dockerfile.hud``. Daytona
  identifies an unnamed image by its content, so an edited package gets a new
  image and an unchanged one finds the image it already has.
- Daytona starts the image's CMD at boot, and a HUD package's CMD serves the
  control channel, so nothing has to be started here.
- HUD dials plain TCP, so the channel is reached through a local port
  forwarded over Daytona's SSH gateway.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DOCKERFILE = "Dockerfile.hud"
_CONTROL_PORT = 8765  # where a HUD package's CMD serves

# Time in Daytona's queues counts: with no free capacity it accepts a build or
# a create and lets it wait, for up to a day unless told otherwise.
_BUILD_TIMEOUT_S = 1800
_START_TIMEOUT_S = 600

# What a sandbox may live past the episode's own timeout: room for teardown.
_LIFETIME_SLACK_S = 600


class DaytonaRuntime:
    """Boots an env package in a fresh sandbox per episode, deleted on exit.

    A caller that dies without reaching that delete leaves the sandbox to its
    lifetime: the episode timeout plus some slack, counted from the create.
    """

    def __init__(self, env_dir: str | Path, *, episode_timeout_s: int) -> None:
        self._env_dir = Path(env_dir).expanduser()
        if not (self._env_dir / _DOCKERFILE).is_file():
            raise FileNotFoundError(f"{self._env_dir} is not a HUD env package: it has no {_DOCKERFILE}")
        self._lifetime_s = episode_timeout_s + _LIFETIME_SLACK_S
        self._image_id: str | None = None
        self._image_lock = asyncio.Lock()

    @asynccontextmanager
    async def __call__(self, task: Any):
        # In-function: none of these is part of the training image, and the
        # offline tests import this module without them.
        import asyncssh  # noqa: PLC0415
        from daytona import AsyncDaytona  # noqa: PLC0415
        from hud.eval import Runtime  # noqa: PLC0415

        async with AsyncDaytona() as root:
            client = root.v2
            image_id = await self._resolve_image(client)
            # A task of its own, so that an episode cancelled mid-create still
            # learns which sandbox to delete.
            creating = asyncio.create_task(self._create(client, image_id))
            try:
                sandbox = await asyncio.shield(creating)
                await sandbox.wait(until="started", timeout=_START_TIMEOUT_S)
                await sandbox.refresh_data()  # a create's answer does not name the SSH gateway
                token = await sandbox.create_access_token(operations=["ssh"], ports=[], ttl_seconds=300)
                async with asyncssh.connect(
                    sandbox.ssh_gateway_host,
                    port=sandbox.ssh_gateway_port,
                    username=f"{sandbox.id}#{token.access_token}",
                    known_hosts=None,
                    keepalive_interval=30,  # a long generation leaves the channel silent for minutes
                ) as tunnel:
                    listener = await tunnel.forward_local_port("127.0.0.1", 0, "127.0.0.1", _CONTROL_PORT)
                    # HUD retries its handshake until the CMD serves, so there is no readiness wait here.
                    yield Runtime(
                        f"tcp://127.0.0.1:{listener.get_port()}",
                        params={"provider": "daytona", "instance_id": sandbox.id},
                    )
            finally:
                await self._discard(client, creating)

    async def _resolve_image(self, client: Any) -> str:
        """The id of the package's image, built if this content has none yet.

        Resolved once per process: each build call uploads the package again.
        """
        async with self._image_lock:
            if self._image_id is None:
                image = await client.images.build_from_context(
                    self._env_dir, dockerfile=_DOCKERFILE, create_timeout_seconds=_BUILD_TIMEOUT_S
                )
                image = await client.images.get(image.id, wait="ready", timeout=_BUILD_TIMEOUT_S)
                if image.status != "ready":
                    raise RuntimeError(f"{self._env_dir}: Daytona image {image.id} is {image.status}: {image.error}")
                self._image_id = image.id
            return self._image_id

    async def _create(self, client: Any, image_id: str) -> Any:
        from daytona.v2 import (  # noqa: PLC0415
            DISABLED,
            SandboxCreateConnectionError,
            SandboxCreateRequestTimeoutError,
        )

        options = {
            "create_timeout_seconds": _START_TIMEOUT_S,
            "lifecycle_policy": {
                "timeout_seconds": self._lifetime_s,
                "on_timeout": "delete",
                # The lifetime is the backstop. An idle timeout inherited from
                # the project could end an episode during a long generation.
                "idle_expiry_seconds": DISABLED,
            },
        }
        try:
            return await client.create(image_id, **options)
        except (SandboxCreateConnectionError, SandboxCreateRequestTimeoutError) as e:
            # The answer was lost, so a sandbox may exist that nobody holds.
            # The same key returns that one rather than creating a second.
            return await client.create(image_id, idempotency_key=e.idempotency_key, **options)

    async def _discard(self, client: Any, creating: asyncio.Task) -> None:
        """Delete whatever *creating* made, a sandbox still in Daytona's queue included."""
        from daytona.v2 import DaytonaError, SandboxTerminalStateError  # noqa: PLC0415

        try:
            sandbox_id = (await creating).id
        except SandboxTerminalStateError as e:
            sandbox_id = e.sandbox_id
        except DaytonaError:
            return  # refused; or its answer was lost twice, and the lifetime ends what it made
        try:
            await client.delete(sandbox_id)
        except DaytonaError:
            logger.warning(
                "failed to delete Daytona sandbox %s; it ends %ds after its create",
                sandbox_id,
                self._lifetime_s,
                exc_info=True,
            )
