"""RPC servers must keep idle HTTP/1.1 sockets open past the shared client's keep-alive expiry."""

from __future__ import annotations

import asyncio
import contextlib
import socket
import threading
import time
from collections.abc import Iterator
from typing import Any

import httpcore
import httpx
import pytest
import uvicorn

from miles.utils.http_utils import GeneralHttpClientProvider
from miles.utils.workers.rpc.client.handle import RpcWorkerHandle
from miles.utils.workers.rpc.server.app import create_rpc_app
from miles.utils.workers.serving.utils import RPC_SERVER_TIMEOUT_KEEP_ALIVE_SECONDS
from miles.utils.workers.worker_handle import WorkerUnreachableError

_SHORT_SERVER_KEEP_ALIVE_SECONDS = 0.1
_PICK_TO_WRITE_STALL_SECONDS = 0.25
_SERVER_STARTUP_TIMEOUT_SECONDS = 10.0


class _EchoWorker:
    def echo(self, value: int) -> int:
        return value


class _StallingStream(httpcore.AsyncNetworkStream):
    def __init__(self, inner: httpcore.AsyncNetworkStream, *, controller: _WriteStallController) -> None:
        self._inner = inner
        self._controller = controller

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return await self._inner.read(max_bytes, timeout=timeout)

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        await self._controller.maybe_stall()
        await self._inner.write(buffer, timeout=timeout)

    async def aclose(self) -> None:
        await self._inner.aclose()

    async def start_tls(self, *args: Any, **kwargs: Any) -> httpcore.AsyncNetworkStream:
        return await self._inner.start_tls(*args, **kwargs)

    def get_extra_info(self, info: str) -> Any:
        return self._inner.get_extra_info(info)


class _WriteStallController:
    def __init__(self, *, stall_seconds: float) -> None:
        self._stall_seconds = stall_seconds
        self._armed = False

    def arm_once(self) -> None:
        self._armed = True

    async def maybe_stall(self) -> None:
        if self._armed:
            self._armed = False
            await asyncio.sleep(self._stall_seconds)


class _StallingBackend(httpcore.AsyncNetworkBackend):
    def __init__(self, *, controller: _WriteStallController) -> None:
        self._inner = httpcore.AnyIOBackend()
        self._controller = controller
        self.connections_opened = 0

    async def connect_tcp(self, *args: Any, **kwargs: Any) -> httpcore.AsyncNetworkStream:
        self.connections_opened += 1
        stream = await self._inner.connect_tcp(*args, **kwargs)
        return _StallingStream(stream, controller=self._controller)

    async def connect_unix_socket(self, *args: Any, **kwargs: Any) -> httpcore.AsyncNetworkStream:
        return await self._inner.connect_unix_socket(*args, **kwargs)

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


@contextlib.contextmanager
def _running_rpc_server(*, timeout_keep_alive: float) -> Iterator[str]:
    app = create_rpc_app(_EchoWorker())
    with socket.create_server(("127.0.0.1", 0)) as server_socket:
        port = server_socket.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, timeout_keep_alive=timeout_keep_alive, log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [server_socket]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + _SERVER_STARTUP_TIMEOUT_SECONDS
            while not server.started:
                assert thread.is_alive(), "uvicorn server thread exited before startup completed"
                assert time.monotonic() < deadline, "uvicorn server did not start within startup timeout"
                time.sleep(0.01)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=_SERVER_STARTUP_TIMEOUT_SECONDS)


def _client_with_write_stall(controller: _WriteStallController) -> tuple[httpx.AsyncClient, _StallingBackend]:
    backend = _StallingBackend(controller=controller)
    transport = httpx.AsyncHTTPTransport(limits=GeneralHttpClientProvider._LIMITS)
    transport._pool._network_backend = backend
    client = httpx.AsyncClient(
        timeout=GeneralHttpClientProvider._TIMEOUT,
        limits=GeneralHttpClientProvider._LIMITS,
        transport=transport,
    )
    return client, backend


class TestRpcServerKeepAlive:
    def test_rpc_server_keep_alive_exceeds_shared_http_client_expiry(self) -> None:
        """Server idle timeout must stay strictly above the shared client's expiry so the client closes first."""
        assert RPC_SERVER_TIMEOUT_KEEP_ALIVE_SECONDS > GeneralHttpClientProvider._LIMITS.keepalive_expiry

    async def test_short_server_keep_alive_races_pooled_rpc_submit_into_unreachable(self) -> None:
        """When the server closes an idle socket before a pooled submit writes, RpcCall.submit fails without retry."""
        controller = _WriteStallController(stall_seconds=_PICK_TO_WRITE_STALL_SECONDS)
        with _running_rpc_server(timeout_keep_alive=_SHORT_SERVER_KEEP_ALIVE_SECONDS) as server_url:
            http_client, backend = _client_with_write_stall(controller)
            async with http_client:
                handle = RpcWorkerHandle(_EchoWorker, server_url=server_url, http_client=http_client)
                assert await handle.echo(value=1) == 1

                controller.arm_once()
                with pytest.raises(WorkerUnreachableError) as exc_info:
                    await handle.echo(value=2)

                assert backend.connections_opened == 1
                assert isinstance(
                    exc_info.value.__cause__,
                    (httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError),
                )

    async def test_configured_rpc_server_keep_alive_survives_pick_to_write_stall(self) -> None:
        """With the configured keep-alive window, the pooled socket stays open across the same stall."""
        controller = _WriteStallController(stall_seconds=_PICK_TO_WRITE_STALL_SECONDS)
        with _running_rpc_server(timeout_keep_alive=RPC_SERVER_TIMEOUT_KEEP_ALIVE_SECONDS) as server_url:
            http_client, backend = _client_with_write_stall(controller)
            async with http_client:
                handle = RpcWorkerHandle(_EchoWorker, server_url=server_url, http_client=http_client)
                assert await handle.echo(value=1) == 1

                controller.arm_once()
                assert await handle.echo(value=2) == 2
                assert backend.connections_opened == 1
