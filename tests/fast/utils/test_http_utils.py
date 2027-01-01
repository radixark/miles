"""Tests for wait_for_server_ready in http_utils.

wait_for_server_ready() polls a TCP port in a loop until the server is
accepting connections.  Each iteration:
  1. Check if the process is still alive (if a process handle was given).
  2. Try ``socket.create_connection((host, port))``.
  3. If it connects → server is ready, return.
  4. If OSError (connection refused) → sleep 0.5s, retry.
  5. If ``time.time()`` exceeds the deadline → raise RuntimeError.

TestWaitForServerReady uses real sockets/threads to verify end-to-end
behaviour (port already open, delayed open, timeout, dead process).

TestWaitForServerReadySimulatedDelays uses mocks to test long startup
delays (5s / 10s / 20s) without actually waiting.  The trick:
  - Mock ``time.time()``  → returns a fake clock that we control.
  - Mock ``time.sleep()`` → doesn't really wait, just advances the fake clock.
  - Mock ``socket.create_connection()`` → raises OSError for the first N
    calls (simulating "port not ready"), then returns a fake socket
    (simulating "port ready").
This lets us simulate 20 seconds of polling in <1ms of real time.
"""

import asyncio
import gc
import inspect
import json
import multiprocessing
import pickle
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest.mock import patch

import httpx
import orjson
import pytest
import ray
from aiohttp import web
from tests.fast.import_isolation_utils import run_with_blocked_imports
from tests.fast.utils.fake_ray_ids import fake_ray_node_id

from miles.utils import http_utils
from miles.utils.args.component_rollout import InferenceRuntimeMutState
from miles.utils.http_utils import (
    MILES_PREFER_IPV6_ENV,
    NO_RETRY_HEADER,
    GeneralHttpClientProvider,
    resolve_ip,
    wait_for_server_ready,
    wait_tcp_ready_async,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
async def test_post_does_not_retry_permanent_client_errors(status, streaming):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(status, stream=_ResponseStream(b"invalid request"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(httpx.HTTPStatusError, match=rf"{status}.*invalid request"):
            await http_utils._post(
                client, "http://engine/generate", {}, response_decoder=_decode_json if streaming else None
            )
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_post_does_not_retry_when_no_retry_header_is_set(streaming):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(
            502,
            headers={NO_RETRY_HEADER: "false"},
            stream=_ResponseStream(b"backend lost"),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(httpx.HTTPStatusError, match=r"502.*backend lost"):
            await http_utils._post(
                client, "http://session/v1/chat/completions", {}, response_decoder=_decode_json if streaming else None
            )
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("status", [408, 429, 503])
async def test_post_still_retries_transient_responses(status, streaming, monkeypatch):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(status if len(calls) == 1 else 200, stream=_ResponseStream(b'{"ok": true}'))

    async def no_wait(_):
        pass

    monkeypatch.setattr(http_utils.asyncio, "sleep", no_wait)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        assert await http_utils._post(
            client, "http://engine/generate", {}, response_decoder=_decode_json if streaming else None
        ) == {"ok": True}
    assert len(calls) == 2


class _ResponseStream(httpx.AsyncByteStream):
    def __init__(self, body: bytes):
        self.body = body

    async def __aiter__(self):
        yield self.body


async def _decode_json(response):
    await response.aread()
    return response.json()


def _listen_after_delay(host: str, port: int, delay: float, stop_event: threading.Event):
    """Open a TCP listener after *delay* seconds, keep it open until *stop_event* is set."""
    time.sleep(delay)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(1)
    stop_event.wait()
    srv.close()


def _addrinfo_of(records: dict[int, list[str]]):
    def _getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        ips = records.get(family)
        if not ips:
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return [(family, socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in ips]

    return _getaddrinfo


def _refuse_lookup(*_args, **_kwargs):
    raise AssertionError("a name lookup ran for a host that needs none")


class TestResolveIp:
    def test_an_ipv4_literal_passes_through_without_a_lookup(self, monkeypatch):
        """A literal already is what a socket address parser wants, so resolving it would only add a failure mode."""
        monkeypatch.setattr(socket, "getaddrinfo", _refuse_lookup)

        assert resolve_ip("10.0.0.7") == "10.0.0.7"

    def test_a_wildcard_literal_passes_through(self, monkeypatch):
        """Kubernetes binds every command worker on the wildcard, which no lookup could produce."""
        monkeypatch.setattr(socket, "getaddrinfo", _refuse_lookup)

        assert resolve_ip("0.0.0.0") == "0.0.0.0"
        assert resolve_ip("::") == "[::]"

    def test_an_ipv6_literal_keeps_its_brackets(self, monkeypatch):
        """A socket address parser needs the brackets to tell the address from the port."""
        monkeypatch.setattr(socket, "getaddrinfo", _refuse_lookup)

        assert resolve_ip("[fd00::7]") == "[fd00::7]"
        assert resolve_ip("fd00::7") == "[fd00::7]"

    def test_a_hostname_resolves_to_its_first_non_loopback_address(self, monkeypatch):
        """Ray hands out the hostname a slurm node was started with, and the router cannot bind on a name."""
        monkeypatch.delenv(MILES_PREFER_IPV6_ENV, raising=False)
        monkeypatch.setattr(socket, "getaddrinfo", _addrinfo_of({socket.AF_INET: ["127.0.1.1", "10.0.0.7"]}))

        assert resolve_ip("node1234") == "10.0.0.7"

    def test_ipv4_is_the_only_family_by_default(self, monkeypatch):
        """A dual-stack name binds the v4 address unless the deployment asks for v6."""
        monkeypatch.delenv(MILES_PREFER_IPV6_ENV, raising=False)
        monkeypatch.setattr(
            socket, "getaddrinfo", _addrinfo_of({socket.AF_INET: ["10.0.0.7"], socket.AF_INET6: ["fd00::7"]})
        )

        assert resolve_ip("node1234") == "10.0.0.7"

    def test_ipv6_is_preferred_when_the_environment_asks_for_it(self, monkeypatch):
        """MILES_PREFER_IPV6 picks the v6 address of a dual-stack name."""
        monkeypatch.setenv(MILES_PREFER_IPV6_ENV, "1")
        monkeypatch.setattr(
            socket, "getaddrinfo", _addrinfo_of({socket.AF_INET: ["10.0.0.7"], socket.AF_INET6: ["fd00::7"]})
        )

        assert resolve_ip("node1234") == "[fd00::7]"

    def test_a_v6_only_request_never_falls_back_to_v4(self, monkeypatch):
        """A deployment that asked for v6 has a v4 that does not route, so a silent v4 bind would be unreachable."""
        monkeypatch.setenv(MILES_PREFER_IPV6_ENV, "1")
        monkeypatch.setattr(socket, "getaddrinfo", _addrinfo_of({socket.AF_INET: ["10.0.0.7"]}))

        with pytest.raises(socket.gaierror):
            resolve_ip("node1234")

    def test_a_name_that_only_reaches_loopback_fails_loudly(self, monkeypatch):
        """Binding on loopback would start a router nothing else can reach, so the launch must fail instead."""
        monkeypatch.delenv(MILES_PREFER_IPV6_ENV, raising=False)
        monkeypatch.setattr(socket, "getaddrinfo", _addrinfo_of({socket.AF_INET: ["127.0.1.1"]}))

        with pytest.raises(RuntimeError, match="node1234"):
            resolve_ip("node1234")

    def test_an_unknown_name_fails_loudly(self, monkeypatch):
        """An unresolvable name has no address to bind, so the lookup error propagates as is."""
        monkeypatch.setattr(socket, "getaddrinfo", _addrinfo_of({}))

        with pytest.raises(socket.gaierror):
            resolve_ip("node1234")


# ---------------------------------------------------------------------------
# Real-network tests (use actual sockets and threads)
# ---------------------------------------------------------------------------


class TestWaitForServerReady:
    def test_returns_when_port_is_already_open(self):
        """Server is already listening → should return immediately."""
        port = _find_free_port()
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(1)
        try:
            wait_for_server_ready("127.0.0.1", port, timeout=2)
        finally:
            srv.close()

    def test_waits_until_port_opens(self):
        """Server starts listening after 1s → should wait and then return."""
        port = _find_free_port()
        stop = threading.Event()
        t = threading.Thread(target=_listen_after_delay, args=("127.0.0.1", port, 1.0, stop))
        t.daemon = True
        t.start()
        try:
            start = time.time()
            wait_for_server_ready("127.0.0.1", port, timeout=10)
            elapsed = time.time() - start
            assert elapsed >= 0.8, f"Should have waited ~1s, waited {elapsed:.2f}s"
        finally:
            stop.set()

    def test_raises_on_timeout(self):
        """No server on the port → should raise after timeout."""
        port = _find_free_port()
        with pytest.raises(RuntimeError, match="not ready after"):
            wait_for_server_ready("127.0.0.1", port, timeout=1)

    def test_raises_when_process_dies(self):
        """Process exits before port is ready → should raise immediately."""
        port = _find_free_port()

        def _die_immediately():
            pass

        proc = multiprocessing.Process(target=_die_immediately)
        proc.start()
        proc.join()  # ensure it's dead before we call wait

        with pytest.raises(RuntimeError, match="process died"):
            wait_for_server_ready("127.0.0.1", port, process=proc, timeout=5)

    def test_raises_when_subprocess_dies(self) -> None:
        """Subprocess exits before port is ready and raises immediately."""
        process: subprocess.Popen[bytes] = subprocess.Popen([sys.executable, "-c", "raise SystemExit(2)"])
        process.wait(timeout=5)

        with pytest.raises(RuntimeError, match="process died"):
            wait_for_server_ready("127.0.0.1", 0, process=process, timeout=5)

    def test_waits_for_a_live_subprocess_to_open_its_port(self) -> None:
        """A still-running subprocess counts as alive, so a port opened later is awaited."""
        port = _find_free_port()
        stop = threading.Event()
        process: subprocess.Popen[bytes] = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        listener = threading.Thread(target=_listen_after_delay, args=("127.0.0.1", port, 1.0, stop))
        listener.daemon = True
        listener.start()

        try:
            wait_for_server_ready("127.0.0.1", port, process=process, timeout=10)
            assert process.poll() is None
        finally:
            stop.set()
            process.kill()
            process.wait(timeout=5)

    def test_raises_when_subprocess_exits_while_waiting_for_port(self) -> None:
        """A subprocess alive at the first poll but exiting later fails as a dead process."""
        port = _find_free_port()
        process: subprocess.Popen[bytes] = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1)"])

        try:
            assert process.poll() is None
            with pytest.raises(RuntimeError, match="process died"):
                wait_for_server_ready("127.0.0.1", port, process=process, timeout=30)
        finally:
            process.kill()
            process.wait(timeout=5)


# ---------------------------------------------------------------------------
# Simulated-delay tests (mock time + socket so tests run instantly)
#
# How it works:
#   wait_for_server_ready() calls time.time() / time.sleep() / socket.create_connection()
#   in a loop.  We replace all three:
#
#   - fake_time_fn():  returns a counter we control (starts at 0.0)
#   - fake_sleep(d):   advances the counter by d (no real waiting)
#   - fake_connect():  raises OSError for the first N calls, then succeeds
#
#   This makes the loop run through all its iterations at full speed while
#   the function "thinks" real time is passing.  A 20s simulated delay
#   finishes in <1ms of wall-clock time.
# ---------------------------------------------------------------------------


class _FakeSocket:
    """Minimal stand-in for a connected socket (used as context manager)."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class TestWaitForServerReadySimulatedDelays:
    @pytest.mark.parametrize("simulated_delay_s", [5, 10, 20])
    def test_succeeds_after_simulated_delay(self, simulated_delay_s):
        """Port becomes available after simulated_delay_s seconds.

        wait_for_server_ready polls every 0.5s, so it should take
        (simulated_delay_s / 0.5) failed attempts before succeeding.
        """
        poll_interval = 0.5  # matches the sleep(0.5) inside wait_for_server_ready
        polls_until_ready = int(simulated_delay_s / poll_interval)
        call_count = 0
        fake_time = [0.0]

        def fake_time_fn():
            return fake_time[0]

        def fake_sleep(duration):
            # Don't really sleep — just advance the fake clock.
            fake_time[0] += duration

        def fake_connect(addr, timeout=None):
            nonlocal call_count
            call_count += 1
            if call_count <= polls_until_ready:
                # Simulate "port not listening yet"
                raise OSError("Connection refused")
            # Simulate "port is now accepting connections"
            return _FakeSocket()

        with (
            patch("miles.utils.http_utils.time.time", side_effect=fake_time_fn),
            patch("miles.utils.http_utils.time.sleep", side_effect=fake_sleep),
            patch("miles.utils.http_utils.socket.create_connection", side_effect=fake_connect),
        ):
            wait_for_server_ready("127.0.0.1", 9999, timeout=simulated_delay_s + 10)

        # Should have polled exactly polls_until_ready times (fail) + 1 (success)
        assert call_count == polls_until_ready + 1

    @pytest.mark.parametrize("timeout", [5, 10, 20])
    def test_timeout_after_simulated_duration(self, timeout):
        """Port never opens → should raise after exactly *timeout* simulated seconds."""
        fake_time = [0.0]

        def fake_time_fn():
            return fake_time[0]

        def fake_sleep(duration):
            fake_time[0] += duration

        def fake_connect(addr, timeout=None):
            # Always fail — server never starts
            raise OSError("Connection refused")

        with (
            patch("miles.utils.http_utils.time.time", side_effect=fake_time_fn),
            patch("miles.utils.http_utils.time.sleep", side_effect=fake_sleep),
            patch("miles.utils.http_utils.socket.create_connection", side_effect=fake_connect),
        ):
            with pytest.raises(RuntimeError, match=f"not ready after {timeout}s"):
                wait_for_server_ready("127.0.0.1", 9999, timeout=timeout)

        # The fake clock should have advanced past the timeout
        assert fake_time[0] >= timeout


class _FakeWriter:
    """Minimal stand-in for the writer half of an opened connection."""

    def __init__(self) -> None:
        self.closed: bool = False
        self.wait_closed_awaited: bool = False

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        self.wait_closed_awaited = True


class TestWaitTcpReadyAsync:
    async def test_retries_the_timeout_exception_exported_by_asyncio(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Python 3.10's distinct asyncio timeout must be treated as a refused attempt."""

        class LegacyAsyncioTimeout(Exception):
            pass

        attempts = 0
        writer = _FakeWriter()

        async def fake_wait_for(awaitable: Any, *, timeout: float) -> tuple[object, _FakeWriter]:
            nonlocal attempts
            awaitable.close()
            attempts += 1
            if attempts == 1:
                raise LegacyAsyncioTimeout
            return object(), writer

        monkeypatch.setattr(http_utils.asyncio, "TimeoutError", LegacyAsyncioTimeout)
        monkeypatch.setattr(http_utils.asyncio, "wait_for", fake_wait_for)
        monkeypatch.setattr(http_utils, "_CONNECT_RETRY_INTERVAL_SECONDS", 0)

        await wait_tcp_ready_async("127.0.0.1", 23456, timeout=30)

        assert attempts == 2
        assert writer.wait_closed_awaited

    async def test_a_successful_probe_waits_until_its_writer_is_closed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A successful probe returns only after its connection writer finishes closing."""
        writer = _FakeWriter()

        async def fake_open_connection(host: str, port: int) -> tuple[object, _FakeWriter]:
            return object(), writer

        monkeypatch.setattr(http_utils.asyncio, "open_connection", fake_open_connection)

        await wait_tcp_ready_async("127.0.0.1", 23456, timeout=30)

        assert writer.closed
        assert writer.wait_closed_awaited

    async def test_keeps_retrying_until_the_port_accepts(self, monkeypatch):
        """Readiness depends on the endpoint alone, retrying while it refuses connections."""
        attempts: list[tuple[str, int]] = []
        writer = _FakeWriter()

        async def fake_open_connection(host, port):
            attempts.append((host, port))
            if len(attempts) < 3:
                raise OSError("Connection refused")
            return object(), writer

        monkeypatch.setattr(http_utils, "_CONNECT_RETRY_INTERVAL_SECONDS", 0)
        monkeypatch.setattr(http_utils.asyncio, "open_connection", fake_open_connection)

        await wait_tcp_ready_async("[2001:db8::7]", 23456, timeout=30)

        assert attempts == [("2001:db8::7", 23456)] * 3
        assert writer.closed

    async def test_gives_up_when_the_deadline_passes(self, monkeypatch):
        """A port that never opens fails with a timeout instead of blocking forever."""

        async def fake_open_connection(host, port):
            raise OSError("Connection refused")

        monkeypatch.setattr(http_utils, "_CONNECT_RETRY_INTERVAL_SECONDS", 0)
        monkeypatch.setattr(http_utils.asyncio, "open_connection", fake_open_connection)

        with pytest.raises(RuntimeError, match="Server at 127.0.0.1:23456 not ready after 0.05s"):
            await wait_tcp_ready_async("127.0.0.1", 23456, timeout=0.05)

    async def test_a_connection_that_never_answers_is_one_refused_attempt(self, monkeypatch):
        """A syn that hangs must not hold the whole budget; each attempt has its own small timeout."""
        attempts: list[tuple[str, int]] = []

        async def fake_open_connection(host, port):
            attempts.append((host, port))
            await asyncio.sleep(10)

        monkeypatch.setattr(http_utils, "_CONNECT_ATTEMPT_TIMEOUT_SECONDS", 0.01)
        monkeypatch.setattr(http_utils, "_CONNECT_RETRY_INTERVAL_SECONDS", 0)
        monkeypatch.setattr(http_utils.asyncio, "open_connection", fake_open_connection)

        with pytest.raises(RuntimeError, match="not ready"):
            await wait_tcp_ready_async("127.0.0.1", 23456, timeout=0.05)

        assert len(attempts) > 1

    async def test_it_returns_once_the_port_accepts(self):
        """The async probe must still answer the question the blocking one answered."""

        async def _close_immediately(reader, writer) -> None:
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_server(_close_immediately, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]

        try:
            await asyncio.wait_for(wait_tcp_ready_async("127.0.0.1", port, timeout=5), timeout=5)
        finally:
            server.close()
            await asyncio.wait_for(server.wait_closed(), timeout=5)

    async def test_a_closed_port_leaves_the_event_loop_free(self):
        """The blocking probe froze the whole startup loop for up to two minutes per router."""
        ticks = 0

        async def _tick() -> None:
            nonlocal ticks
            for _ in range(5):
                await asyncio.sleep(0.02)
                ticks += 1

        ticker = asyncio.create_task(_tick())
        with pytest.raises(RuntimeError, match="not ready after"):
            await wait_tcp_ready_async("127.0.0.1", _find_free_port(), timeout=1.2)
        await asyncio.wait_for(ticker, timeout=1)

        assert ticks == 5

    async def test_it_gives_up_when_the_deadline_passes(self):
        """A port that never opens must fail the caller rather than be awaited forever."""
        port = _find_free_port()

        with pytest.raises(RuntimeError, match=f"Server at 127.0.0.1:{port} not ready after 0.2s"):
            await wait_tcp_ready_async("127.0.0.1", port, timeout=0.2)

    async def test_a_bracketed_ipv6_host_is_unwrapped_before_connecting(self):
        """Addresses come in wrapped for urls, and the socket layer rejects the brackets."""
        connected: list[str] = []

        async def _fake_open_connection(host: str, port: int):
            connected.append(host)
            raise ConnectionRefusedError

        with patch("miles.utils.http_utils.asyncio.open_connection", side_effect=_fake_open_connection):
            with pytest.raises(RuntimeError):
                await wait_tcp_ready_async("[::1]", 23456, timeout=0.01)

        assert connected == ["::1"]


class TestGeneralHttpClientProvider:
    """The provider hands out one httpx client per event loop."""

    async def test_the_same_loop_gets_the_same_client(self):
        """Two calls on one loop must share one connection pool."""
        assert GeneralHttpClientProvider.client() is GeneralHttpClientProvider.client()

    async def test_a_different_loop_gets_a_different_client(self):
        """A client's connections belong to the loop that opened them; reusing it elsewhere fails."""
        mine = GeneralHttpClientProvider.client()
        others: list[object] = []

        async def _on_the_other_loop():
            return GeneralHttpClientProvider.client()

        thread = threading.Thread(target=lambda: others.append(asyncio.run(_on_the_other_loop())))
        thread.start()
        thread.join(timeout=10)

        assert others and others[0] is not mine

    def test_calling_it_off_loop_fails_loudly(self):
        """Building the client outside a loop would bind it to whichever loop ran next."""
        with pytest.raises(RuntimeError):
            GeneralHttpClientProvider.client()

    async def test_the_client_has_no_read_timeout_but_finite_connect_write_and_pool_deadlines(self):
        """A weight-update request blocks until the collective forms, but a stuck peer, a full send
        buffer or an exhausted pool must never block a control-path caller forever."""
        timeout = GeneralHttpClientProvider.client().timeout

        assert timeout.read is None
        assert timeout.connect == 10.0
        assert timeout.write == 60.0
        assert timeout.pool == 60.0

    async def test_the_pool_is_configured_without_a_connection_cap(self):
        """A capped pool queues the last requests behind the collective waiting for them."""
        assert GeneralHttpClientProvider._LIMITS.max_connections is None
        assert GeneralHttpClientProvider._LIMITS.max_keepalive_connections is None

    async def test_more_requests_than_httpxs_default_cap_reach_the_server_at_once(self):
        """101 engines must all arrive before the caller joins the collective, and httpx caps
        connections at 100 by default."""
        num_requests = 101
        arrived = _ArrivalGate()
        server = _BlockingHttpServer(arrived)

        try:
            client = GeneralHttpClientProvider.client()
            requests = [asyncio.create_task(client.get(server.url)) for _ in range(num_requests)]

            deadline = time.monotonic() + 60
            while arrived.count < num_requests:
                assert time.monotonic() < deadline, (
                    f"only {arrived.count}/{num_requests} requests reached the server; the rest are "
                    "queued behind the connection cap"
                )
                await asyncio.sleep(0.01)

            arrived.release()
            assert [response.status_code for response in await asyncio.gather(*requests)] == [200] * num_requests
        finally:
            arrived.release()
            server.close()


class TestGeneralHttpClientTimeoutPolicy:
    """Only the read deadline of the shared client may be unbounded."""

    async def test_read_is_the_only_deadline_left_unbounded(self):
        """A peer that stops draining the socket must not be able to block a caller forever."""
        timeout = GeneralHttpClientProvider.client().timeout

        assert [name for name, seconds in timeout.as_dict().items() if seconds is None] == ["read"]

    async def test_the_bounded_deadlines_are_positive_and_small_enough_to_fire(self):
        """A zero deadline fails every request and an astronomical one is no deadline at all."""
        deadlines = GeneralHttpClientProvider.client().timeout.as_dict()

        for name in ("connect", "write", "pool"):
            assert deadlines[name] is not None and 0 < deadlines[name] <= 300, name

    async def test_the_bounded_deadlines_track_the_class_constants(self):
        """Retuning a timeout constant must move the client's deadline instead of silently desyncing."""
        timeout = GeneralHttpClientProvider.client().timeout

        assert timeout.connect == GeneralHttpClientProvider._CONNECT_TIMEOUT
        assert timeout.write == GeneralHttpClientProvider._WRITE_TIMEOUT
        assert timeout.pool == GeneralHttpClientProvider._POOL_TIMEOUT

    async def test_every_request_carries_the_bounded_deadlines_down_to_the_transport(self):
        """Deadlines bound a stuck peer only if httpx hands them to the transport on each request."""
        recorded = _RecordingTransport()
        timeout = GeneralHttpClientProvider.client().timeout

        async with httpx.AsyncClient(timeout=timeout, transport=recorded) as client:
            await client.post("http://weight-update.invalid/update_weights", json={})

        assert recorded.deadlines == timeout.as_dict()
        assert recorded.deadlines["write"] is not None
        assert recorded.deadlines["pool"] is not None

    async def test_a_client_built_on_another_loop_keeps_the_same_deadlines(self):
        """Every event loop gets a fresh client, and each one must carry the same timeout policy."""
        mine = GeneralHttpClientProvider.client().timeout.as_dict()
        theirs: list[dict[str, float | None]] = []

        async def _on_the_other_loop() -> dict[str, float | None]:
            return GeneralHttpClientProvider.client().timeout.as_dict()

        thread = threading.Thread(target=lambda: theirs.append(asyncio.run(_on_the_other_loop())))
        thread.start()
        thread.join(timeout=10)

        assert theirs == [mine]


class _ArrivalGate:
    def __init__(self):
        self.count = 0
        self._lock = threading.Lock()
        self._released = threading.Event()

    def wait_for_release(self) -> None:
        with self._lock:
            self.count += 1
        self._released.wait(timeout=60)

    def release(self) -> None:
        self._released.set()


class _BlockingHttpServer:
    def __init__(self, gate: _ArrivalGate):
        handler = self._make_handler(gate)
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/health_generate"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    @staticmethod
    def _make_handler(gate: _ArrivalGate):
        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                gate.wait_for_release()
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, format, *args):
                pass

        return _Handler


class _RecordingTransport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.deadlines: dict[str, float | None] | None = None

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.deadlines = request.extensions["timeout"]
        return httpx.Response(200)


class TestDistributedPostActors:
    def test_the_poster_actor_is_constructed_with_keyword_arguments(self, monkeypatch):
        """A positional handoff silently binds to the wrong parameter once the actor grows another one."""
        recorded: list[tuple[tuple, dict]] = []

        class _FakeActorClass:
            def options(self, **_options):
                return self

            def remote(self, *call_args, **call_kwargs):
                recorded.append((call_args, call_kwargs))
                return object()

        monkeypatch.setattr(ray, "nodes", lambda: [{"NodeID": fake_ray_node_id(0), "Alive": True}])
        monkeypatch.setattr(ray, "remote", lambda _cls: _FakeActorClass())
        monkeypatch.setattr(http_utils, "_post_actors", [])
        monkeypatch.setattr(http_utils, "_client_concurrency", 7)

        http_utils._init_ray_distributed_post(SimpleNamespace(num_gpus_per_node=2))

        assert recorded == [((), {"concurrency": 8})] * 2


class _PosterActorInit(NamedTuple):
    actor_class: type
    calls: list[tuple[tuple, dict]]


class _RecordingRemoteActorClass:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple, dict]] = []

    def options(self, **_options: Any) -> "_RecordingRemoteActorClass":
        return self

    def remote(self, *call_args: Any, **call_kwargs: Any) -> object:
        self.calls.append((call_args, call_kwargs))
        return object()


def _run_init_ray_distributed_post(
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_gpus_per_node: int = 1,
    client_concurrency: int = 7,
    nodes: list[dict] | None = None,
) -> _PosterActorInit:
    captured: dict[str, type] = {}
    remote_actor_class = _RecordingRemoteActorClass()

    def _fake_remote(cls: type) -> _RecordingRemoteActorClass:
        captured["actor_class"] = cls
        return remote_actor_class

    monkeypatch.setattr(ray, "nodes", lambda: nodes or [{"NodeID": fake_ray_node_id(0), "Alive": True}])
    monkeypatch.setattr(ray, "remote", _fake_remote)
    monkeypatch.setattr(http_utils, "_post_actors", [])
    monkeypatch.setattr(http_utils, "_client_concurrency", client_concurrency)

    http_utils._init_ray_distributed_post(SimpleNamespace(num_gpus_per_node=num_gpus_per_node))

    return _PosterActorInit(actor_class=captured["actor_class"], calls=remote_actor_class.calls)


@pytest.mark.asyncio
async def test_distributed_post_decodes_stream_in_poster_actor(monkeypatch):
    actor = _run_init_ray_distributed_post(monkeypatch).actor_class(concurrency=1)
    await actor._client.aclose()
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, stream=_ResponseStream(b'{"ok": true}'))

    def refuse_local_fallback():
        pytest.fail("distributed decoding unexpectedly fell back to the local client")

    monkeypatch.setattr(http_utils, "_distributed_post_enabled", True)
    monkeypatch.setattr(http_utils, "_post_actors", [SimpleNamespace(do_post=SimpleNamespace(remote=actor.do_post))])
    monkeypatch.setattr(http_utils, "_rollout_client", refuse_local_fallback)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        actor._client = client
        assert await http_utils.post(
            "http://engine/generate",
            {"prompt": "hello"},
            headers={"Authorization": "Bearer test-key"},
            response_decoder=_decode_json,
            response_timeout=1,
        ) == {"ok": True}
    assert len(requests) == 1
    assert requests[0].headers["Authorization"] == "Bearer test-key"
    assert requests[0].content == b'{"prompt":"hello"}'


@pytest.mark.asyncio
async def test_distributed_post_propagates_no_retry_status_error_without_local_fallback(monkeypatch):
    actor = _run_init_ray_distributed_post(monkeypatch).actor_class(concurrency=1)
    await actor._client.aclose()
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(502, headers={NO_RETRY_HEADER: "false"}, stream=_ResponseStream(b"backend lost"))

    async def remote_do_post(*args, **kwargs):
        try:
            return await actor.do_post(*args, **kwargs)
        except Exception as exc:
            # Round-trip through Ray's exception serializer just like an out-of-process poster actor.
            task_error = ray.exceptions.RayTaskError("do_post", str(exc), exc)
            raise ray.exceptions.RayTaskError.from_bytes(task_error.to_bytes()).as_instanceof_cause() from None

    def refuse_local_fallback():
        pytest.fail("no-retry status error unexpectedly fell back to the local client")

    monkeypatch.setattr(http_utils, "_distributed_post_enabled", True)
    monkeypatch.setattr(http_utils, "_post_actors", [SimpleNamespace(do_post=SimpleNamespace(remote=remote_do_post))])
    monkeypatch.setattr(http_utils, "_rollout_client", refuse_local_fallback)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        actor._client = client
        with pytest.raises(httpx.HTTPStatusError, match=r"502.*backend lost") as exc_info:
            await http_utils.post("http://session/v1/chat/completions", {"messages": []})
    assert exc_info.value.response.status_code == 502
    assert exc_info.value.response.headers.get(NO_RETRY_HEADER) == "false"
    assert exc_info.value.response.text == "backend lost"
    assert len(requests) == 1


class TestPosterActorKeywordOnlyConstruction:
    def test_the_poster_actor_refuses_a_positional_concurrency(self, monkeypatch):
        """Constructing the poster actor positionally must fail so a later parameter cannot silently steal the slot."""
        actor_class = _run_init_ray_distributed_post(monkeypatch).actor_class

        with pytest.raises(TypeError):
            actor_class(7)

    def test_every_poster_actor_constructor_parameter_is_keyword_only(self, monkeypatch):
        """No poster actor constructor parameter may be positionally bindable."""
        actor_class = _run_init_ray_distributed_post(monkeypatch).actor_class

        parameters = list(inspect.signature(actor_class.__init__).parameters.values())[1:]

        assert [parameter.kind for parameter in parameters] == [inspect.Parameter.KEYWORD_ONLY] * len(parameters)
        assert parameters

    def test_the_recorded_poster_keywords_bind_to_the_actor_constructor(self, monkeypatch):
        """The keywords the call site sends must name real poster actor constructor parameters."""
        init = _run_init_ray_distributed_post(monkeypatch)
        signature = inspect.signature(init.actor_class.__init__)

        for call_args, call_kwargs in init.calls:
            assert call_args == ()
            signature.bind(object(), *call_args, **call_kwargs)

    def test_the_poster_actor_is_constructed_by_keyword_on_every_node_slot(self, monkeypatch):
        """Every actor created across nodes and per-node slots receives its concurrency by keyword."""
        init = _run_init_ray_distributed_post(
            monkeypatch,
            num_gpus_per_node=2,
            client_concurrency=10,
            nodes=[{"NodeID": fake_ray_node_id(0), "Alive": True}, {"NodeID": fake_ray_node_id(1), "Alive": True}],
        )

        assert init.calls == [((), {"concurrency": 6})] * 4


class TestInitHttpClientConcurrency:
    def _args(self, *, engine_count: int = 0, eval_engine_count: int = 0, eval_uses_snapshots: bool = True):
        return SimpleNamespace(
            inference_runtime_mut_state=InferenceRuntimeMutState(
                engine_count=engine_count, eval_engine_count=eval_engine_count
            ),
            eval_uses_snapshots=eval_uses_snapshots,
            check_weight_update_replay_dir=None,
            sglang_server_concurrency=512,
            use_distributed_post=False,
        )

    def _init(self, monkeypatch, args):
        monkeypatch.setattr(http_utils, "_http_clients", {})
        monkeypatch.setattr(http_utils, "_client_concurrency", 0)
        http_utils.init_http_client(args)

        async def _create_client() -> http_utils._AiohttpRolloutClient | None:
            if http_utils._client_concurrency == 0:
                return None
            client = http_utils._rollout_client()
            await client.aclose()
            return client

        return http_utils._client_concurrency, asyncio.run(_create_client())

    def test_external_snapshot_eval_without_in_job_gpus_gets_one_engine_of_connections(self, monkeypatch):
        concurrency, client = self._init(monkeypatch, self._args())
        assert client is not None
        assert concurrency == 512

    def test_train_only_eval_fleet_sizes_the_pool_from_the_fleet(self, monkeypatch):
        args = self._args(eval_engine_count=4 // 2)
        concurrency, client = self._init(monkeypatch, args)
        assert client is not None
        assert concurrency == 512 * 4 // 2

    def test_in_job_gpu_sizing_is_unchanged(self, monkeypatch):
        args = self._args(engine_count=8 // 2, eval_uses_snapshots=False)
        concurrency, _ = self._init(monkeypatch, args)
        assert concurrency == 512 * 8 // 2

    def test_no_client_without_gpus_or_snapshot_eval(self, monkeypatch):
        _, client = self._init(monkeypatch, self._args(eval_uses_snapshots=False))
        assert client is None


def test_http_utilities_import_without_router_logging_initialization() -> None:
    """General HTTP helpers remain available without importing the router logging dependency graph."""
    run_with_blocked_imports(
        blocked_prefixes=("miles.utils.logging_utils",),
        script="""
from miles.utils.http_utils import wrap_ipv6
assert wrap_ipv6("::1") == "[::1]"
assert wrap_ipv6("127.0.0.1") == "127.0.0.1"
""",
    )


class TestDecodeResponseJson:
    def test_uses_orjson_only_at_or_above_threshold(self, monkeypatch: pytest.MonkeyPatch) -> None:
        orjson_calls: list[int] = []
        real_loads = orjson.loads

        def spy_loads(content):
            orjson_calls.append(len(content))
            return real_loads(content)

        monkeypatch.setattr(http_utils.orjson, "loads", spy_loads)

        small_payload = {"ok": True, "text": "hi"}
        small_resp = httpx.Response(200, content=json.dumps(small_payload).encode("utf-8"))
        assert len(small_resp.content) < http_utils._LARGE_JSON_DECODE_THRESHOLD_BYTES
        assert http_utils._decode_response_json(small_resp) == small_payload
        assert orjson_calls == []

        large_payload = {"text": "x" * (http_utils._LARGE_JSON_DECODE_THRESHOLD_BYTES + 1024)}
        large_resp = httpx.Response(200, content=json.dumps(large_payload).encode("utf-8"))
        assert len(large_resp.content) >= http_utils._LARGE_JSON_DECODE_THRESHOLD_BYTES
        assert http_utils._decode_response_json(large_resp) == large_payload
        assert orjson_calls == [len(large_resp.content)]

    @pytest.mark.parametrize("size", [16, http_utils._LARGE_JSON_DECODE_THRESHOLD_BYTES + 64])
    def test_invalid_json_falls_back_to_response_text_identically_across_sizes(self, size: int) -> None:
        body = b"not-json-" + b"a" * size
        resp = httpx.Response(200, content=body)
        assert http_utils._decode_response_json(resp) == resp.text

    @pytest.mark.parametrize("size", [16, http_utils._LARGE_JSON_DECODE_THRESHOLD_BYTES + 64])
    def test_invalid_utf8_raises_unicode_decode_error_identically_across_sizes(self, size: int) -> None:
        # Both small and large paths must raise UnicodeDecodeError so _post retries them identically.
        bad_utf8 = b'{"s": "' + b"\xff" * size + b'"}'
        resp = httpx.Response(200, content=bad_utf8)
        with pytest.raises(UnicodeDecodeError):
            http_utils._decode_response_json(resp)

    def test_non_strict_large_json_with_utf8_bom_falls_back_to_stdlib_json(self) -> None:
        payload = {"text": "y" * http_utils._LARGE_JSON_DECODE_THRESHOLD_BYTES}
        bom_bytes = b"\xef\xbb\xbf" + json.dumps(payload).encode("utf-8")
        resp = httpx.Response(200, content=bom_bytes)
        assert http_utils._decode_response_json(resp) == payload

    @pytest.mark.asyncio
    @pytest.mark.parametrize("size", [16, http_utils._LARGE_JSON_DECODE_THRESHOLD_BYTES + 64])
    @pytest.mark.parametrize("split_logprobs", [False, True])
    async def test_post_retries_transient_non_utf8_reply_regardless_of_size(
        self, size: int, split_logprobs: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = []
        valid_payload = {"text": "z" * size}

        def respond(request):
            assert gc.isenabled()
            calls.append(request)
            if len(calls) == 1:
                return httpx.Response(200, content=b'{"s": "' + b"\xff" * size + b'"}')
            return httpx.Response(200, content=json.dumps(valid_payload).encode("utf-8"))

        async def no_wait(_):
            assert gc.isenabled()

        monkeypatch.setattr(http_utils.asyncio, "sleep", no_wait)
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            result = await http_utils._post(client, "http://engine/generate", {}, split_logprobs=split_logprobs)
            assert result == valid_payload
        assert len(calls) == 2


class TestGenerateLogprobs:
    @pytest.mark.parametrize("bom", [False, True])
    @pytest.mark.parametrize("distributed", [False, True])
    async def test_only_opted_in_posts_split_rows(self, bom, distributed, monkeypatch):
        rows = [[-0.125, 42, None], [-1.25, 7, "text"]] * 2048
        payload = {"text": "ok", "meta_info": {"output_token_logprobs": rows, "completion_tokens": len(rows)}}
        body = (b"\xef\xbb\xbf" if bom else b"") + orjson.dumps(payload)
        assert len(body) >= http_utils._LARGE_JSON_DECODE_THRESHOLD_BYTES

        async def respond(request):
            assert gc.isenabled()
            await asyncio.sleep(0)
            assert gc.isenabled()
            return httpx.Response(200, content=body)

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            assert await http_utils._post(client, "http://engine/generate", {}, max_retries=1) == payload
            monkeypatch.setattr(http_utils, "_distributed_post_enabled", distributed)
            if distributed:
                actor = _run_init_ray_distributed_post(monkeypatch).actor_class(concurrency=1)
                await actor._client.aclose()
                actor._client = client
                remote = SimpleNamespace(do_post=SimpleNamespace(remote=actor.do_post))
                monkeypatch.setattr(http_utils, "_post_actors", [remote])
                monkeypatch.setattr(http_utils, "_rollout_client", lambda: pytest.fail("unexpected local fallback"))
            else:
                monkeypatch.setattr(http_utils, "_rollout_client", lambda: client)
            result = await http_utils.post("http://engine/generate", {}, max_retries=1, split_logprobs=True)
        assert gc.isenabled()
        meta = result["meta_info"]
        assert isinstance(meta["output_token_logprobs"], http_utils._FlatTokenLogprobs)
        assert len(meta["output_token_logprobs"]) == meta["completion_tokens"] == len(rows)
        assert http_utils.split_output_token_logprobs(meta) == ([row[1] for row in rows], [row[0] for row in rows])

    @pytest.mark.parametrize("enabled", [True, False])
    def test_restore_gc_after_decode_and_split(self, enabled, monkeypatch):
        original = gc.isenabled()
        decode = http_utils._decode_response_json
        split = http_utils.split_output_token_logprobs

        def check_paused(response):
            assert not gc.isenabled()
            return decode(response)

        def check_split_paused(meta):
            assert not gc.isenabled()
            return split(meta)

        monkeypatch.setattr(http_utils, "_decode_response_json", check_paused)
        monkeypatch.setattr(http_utils, "split_output_token_logprobs", check_split_paused)
        padding = b" " * http_utils._LARGE_JSON_DECODE_THRESHOLD_BYTES

        def decode_body(body):
            return http_utils._decode_generate_response(httpx.Response(200, content=body + padding))

        try:
            (gc.enable if enabled else gc.disable)()
            output = decode_body(b'{"meta_info":{"output_token_logprobs":[[-0.5,23,null]]}}')
            assert split(output["meta_info"]) == ([23], [-0.5])
            assert gc.isenabled() is enabled
            assert decode_body(b"bad json") == "bad json" + padding.decode()
            assert gc.isenabled() is enabled
            with pytest.raises(UnicodeDecodeError):
                decode_body(b'{"text":"\xff"}')
            assert gc.isenabled() is enabled
            with pytest.raises(http_utils.ResponseDecodeError, match="output_token_logprobs"):
                decode_body(b'{"meta_info":{"output_token_logprobs":[[]]}}')
            assert gc.isenabled() is enabled
        finally:
            (gc.enable if original else gc.disable)()

    def test_split_discards_transient_rows_before_gc_resumes(self):
        response = httpx.Response(
            200, content=orjson.dumps({"meta_info": {"output_token_logprobs": [[-0.25, 42, None]] * 8192}})
        )

        def collections(decode):
            count = 0

            def on_gc(phase, info):
                nonlocal count
                count += phase == "start"

            gc.collect(0)
            gc.callbacks.append(on_gc)
            try:
                for _ in range(8):
                    http_utils.split_output_token_logprobs(decode(response)["meta_info"])
            finally:
                gc.callbacks.remove(on_gc)
            return count

        baseline = collections(http_utils._decode_response_json)
        optimized = collections(http_utils._decode_generate_response)
        assert baseline >= 4
        assert optimized <= baseline // 4


class TestAiohttpRolloutClient:
    """Tests for _AiohttpRolloutClient preserving Miles's httpx error, streaming, and concurrency contracts."""

    @staticmethod
    async def _start_server(app: web.Application) -> tuple[web.AppRunner, str]:
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0, backlog=512)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        return runner, f"http://127.0.0.1:{port}"

    def test_rejects_non_positive_max_connections(self) -> None:
        with pytest.raises(ValueError, match="max_connections"):
            http_utils._AiohttpRolloutClient(max_connections=0)
        with pytest.raises(ValueError, match="max_connections"):
            http_utils._AiohttpRolloutClient(max_connections=-4)

    async def test_closed_client_rejects_requests_and_aclose_is_idempotent(self) -> None:
        client = http_utils._AiohttpRolloutClient(max_connections=4)
        assert not client.is_closed
        await client.aclose()
        assert client.is_closed
        await client.aclose()
        with pytest.raises(RuntimeError, match="closed"):
            await client.post("http://127.0.0.1:1/generate", json={})

    async def test_post_get_delete_json_and_text_fallback(self) -> None:
        seen_headers: list[str | None] = []

        async def handle_json(request: web.Request) -> web.Response:
            seen_headers.append(request.headers.get("X-Test"))
            data = await request.json()
            return web.json_response({"echo": data})

        async def handle_text(_request: web.Request) -> web.Response:
            return web.Response(text="plain ok")

        async def handle_workers(_request: web.Request) -> web.Response:
            return web.json_response({"workers": ["http://w0:30000"]})

        async def handle_delete(_request: web.Request) -> web.Response:
            return web.json_response({"deleted": True})

        app = web.Application()
        app.router.add_post("/generate", handle_json)
        app.router.add_post("/text", handle_text)
        app.router.add_get("/workers", handle_workers)
        app.router.add_delete("/sessions/1", handle_delete)
        runner, base_url = await self._start_server(app)
        try:
            async with http_utils._AiohttpRolloutClient(max_connections=8) as client:
                assert await http_utils._post(
                    client, f"{base_url}/generate", {"prompt": "hi"}, headers={"X-Test": "abc"}
                ) == {"echo": {"prompt": "hi"}}
                assert seen_headers == ["abc"]
                assert await http_utils._post(client, f"{base_url}/text", {}) == "plain ok"
                assert await http_utils._post(client, f"{base_url}/sessions/1", {}, action="delete") == {
                    "deleted": True
                }
                resp = await client.get(f"{base_url}/workers")
                resp.raise_for_status()
                assert resp.json() == {"workers": ["http://w0:30000"]}
        finally:
            await runner.cleanup()

    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("status", [400, 422])
    async def test_permanent_4xx_and_no_retry_header_raise_picklable_httpx_status_error(
        self, status: int, streaming: bool
    ) -> None:
        calls = 0

        async def handle_err(_request: web.Request) -> web.Response:
            nonlocal calls
            calls += 1
            return web.Response(status=status, text="bad payload")

        async def handle_no_retry(_request: web.Request) -> web.Response:
            nonlocal calls
            calls += 1
            return web.Response(status=502, headers={NO_RETRY_HEADER: "false"}, text="backend lost")

        app = web.Application()
        app.router.add_post("/err", handle_err)
        app.router.add_post("/noretry", handle_no_retry)
        runner, base_url = await self._start_server(app)
        try:
            async with http_utils._AiohttpRolloutClient(max_connections=4) as client:
                with pytest.raises(httpx.HTTPStatusError, match=rf"{status}.*bad payload") as exc_info:
                    await http_utils._post(
                        client, f"{base_url}/err", {}, response_decoder=_decode_json if streaming else None
                    )
                assert calls == 1
                roundtripped = pickle.loads(pickle.dumps(exc_info.value))
                assert roundtripped.response.status_code == status
                assert roundtripped.response.text == "bad payload"

                calls = 0
                with pytest.raises(httpx.HTTPStatusError, match=r"502.*backend lost") as exc_info2:
                    await http_utils._post(
                        client, f"{base_url}/noretry", {}, response_decoder=_decode_json if streaming else None
                    )
                assert calls == 1
                assert exc_info2.value.response.headers.get(NO_RETRY_HEADER) == "false"
        finally:
            await runner.cleanup()

    async def test_transient_503_retries_and_streaming_aiter_bytes_decodes(self, monkeypatch) -> None:
        attempts = 0

        async def handle_flaky(_request: web.Request) -> web.StreamResponse:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return web.Response(status=503, text="busy")
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(_request)
            await resp.write(b'{"chunk": 1}\n')
            await resp.write(b'{"chunk": 2}\n')
            await resp.write_eof()
            return resp

        async def decode_lines(response) -> list[dict[str, int]]:
            buf = b""
            async for chunk in response.aiter_bytes():
                buf += chunk
            return [json.loads(line) for line in buf.splitlines() if line]

        async def no_wait(_: float) -> None:
            pass

        monkeypatch.setattr(http_utils.asyncio, "sleep", no_wait)
        app = web.Application()
        app.router.add_post("/stream", handle_flaky)
        runner, base_url = await self._start_server(app)
        try:
            async with http_utils._AiohttpRolloutClient(max_connections=4) as client:
                out = await http_utils._post(client, f"{base_url}/stream", {}, response_decoder=decode_lines)
                assert out == [{"chunk": 1}, {"chunk": 2}]
                assert attempts == 2
        finally:
            await runner.cleanup()

    async def test_transport_errors_map_to_httpx_transport_error(self) -> None:
        closed_port = _find_free_port()
        async with http_utils._AiohttpRolloutClient(max_connections=2) as client:
            with pytest.raises(httpx.ConnectError):
                await http_utils._post(client, f"http://127.0.0.1:{closed_port}/generate", {}, max_retries=1)

    async def test_single_host_concurrency_honors_max_connections_without_per_host_cap(self) -> None:
        """All rollout requests target one router host; limit_per_host must not throttle below max_connections."""
        num_requests = 160
        arrived = 0
        all_arrived = asyncio.Event()

        async def handle_barrier(_request: web.Request) -> web.Response:
            nonlocal arrived
            arrived += 1
            if arrived == num_requests:
                all_arrived.set()
            await asyncio.wait_for(all_arrived.wait(), timeout=15)
            return web.json_response({"ok": True})

        app = web.Application()
        app.router.add_post("/generate", handle_barrier)
        runner, base_url = await self._start_server(app)
        try:
            async with http_utils._AiohttpRolloutClient(max_connections=num_requests) as client:
                results = await asyncio.gather(
                    *[http_utils._post(client, f"{base_url}/generate", {"i": i}) for i in range(num_requests)]
                )
            assert len(results) == num_requests
            assert all(r == {"ok": True} for r in results)
        finally:
            await runner.cleanup()

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_warm_connection_waits_for_other_origin_at_global_limit(self, streaming: bool) -> None:
        """A cached connection to A cannot bypass the single slot held by a request to B."""
        busy = asyncio.Event()
        release = asyncio.Event()
        started = asyncio.Event()

        async def handle_a(request: web.Request) -> web.Response:
            return web.json_response({"origin": "a"})

        async def handle_b(request: web.Request) -> web.StreamResponse:
            response = web.StreamResponse()
            await response.prepare(request)
            await response.write(b'{"origin":')
            busy.set()
            await release.wait()
            await response.write(b'"b"}')
            return response

        app_a, app_b = web.Application(), web.Application()
        app_a.router.add_post("/", handle_a)
        app_b.router.add_post("/", handle_b)
        runner_a, url_a = await self._start_server(app_a)
        runner_b, url_b = await self._start_server(app_b)
        try:
            async with asyncio.timeout(5), http_utils._AiohttpRolloutClient(max_connections=1) as client:
                await client.post(url_a, json={})
                session = client._ensure_session()

                async def reuse_a():
                    started.set()
                    return await http_utils._post(
                        client, url_a, {}, max_retries=1, response_decoder=None if streaming else _decode_json
                    )

                async with asyncio.TaskGroup() as tasks:
                    first = tasks.create_task(
                        http_utils._post(
                            client, url_b, {}, max_retries=1, response_decoder=_decode_json if streaming else None
                        )
                    )
                    await busy.wait()
                    # Observe dispatch after the second task runs to its first suspension, without a timing race.
                    with patch.object(session, "request", wraps=session.request) as send:
                        second = tasks.create_task(reuse_a())
                        await started.wait()
                        send.assert_not_called()
                    release.set()
                assert first.result() == {"origin": "b"}
                assert second.result() == {"origin": "a"}
        finally:
            release.set()
            await runner_a.cleanup()
            await runner_b.cleanup()

    async def test_cancelled_stream_releases_slot(self) -> None:
        decoding = asyncio.Event()

        async def handle(request: web.Request) -> web.Response:
            return web.json_response({"ok": True})

        async def stall(response):
            decoding.set()
            await asyncio.Future()

        app = web.Application()
        app.router.add_post("/", handle)
        runner, url = await self._start_server(app)
        try:
            async with asyncio.timeout(5), http_utils._AiohttpRolloutClient(max_connections=1) as client:
                task = asyncio.create_task(http_utils._post(client, url, {}, max_retries=1, response_decoder=stall))
                try:
                    await decoding.wait()
                finally:
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                assert await http_utils._post(client, url, {}, max_retries=1) == {"ok": True}
        finally:
            await runner.cleanup()

    async def test_json_serialization_matches_httpx_compact_utf8_and_rejects_nan(self) -> None:
        """Matches httpx's compact non-ASCII JSON encoding and allow_nan=False contract."""
        received_bodies: list[bytes] = []

        async def handle_echo(request: web.Request) -> web.Response:
            received_bodies.append(await request.read())
            return web.json_response({"ok": True})

        app = web.Application()
        app.router.add_post("/echo", handle_echo)
        runner, base_url = await self._start_server(app)
        try:
            async with http_utils._AiohttpRolloutClient(max_connections=8) as client:
                payload = {"tokens": [1, 2, 3], "text": "你好"}
                resp = await client.post(f"{base_url}/echo", json=payload)
                assert resp.is_success
                assert received_bodies == [b'{"tokens":[1,2,3],"text":"\xe4\xbd\xa0\xe5\xa5\xbd"}']
                with pytest.raises(ValueError):
                    await client.post(f"{base_url}/echo", json={"bad": float("nan")})
        finally:
            await runner.cleanup()

    @staticmethod
    async def _start_raw_tcp_server(response_bytes: bytes):
        calls = 0
        received_headers: list[bytes] = []

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            nonlocal calls
            calls += 1
            header_block = await reader.readuntil(b"\r\n\r\n")
            received_headers.append(header_block)
            content_length = 0
            for line in header_block.split(b"\r\n")[1:]:
                if line.lower().startswith(b"content-length:"):
                    content_length = int(line.split(b":", 1)[1].strip())
            if content_length:
                await reader.readexactly(content_length)
            writer.write(response_bytes)
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        return server, port, lambda: calls, received_headers

    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("header_encoding", ["utf-8", "latin-1"])
    async def test_non_ascii_response_header_preserves_no_retry_and_pickle_roundtrip(
        self, streaming: bool, header_encoding: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Non-ASCII response headers must not trigger UnicodeEncodeError before x-should-retry or during pickle."""

        async def no_wait(_: float) -> None:
            pass

        monkeypatch.setattr(http_utils.asyncio, "sleep", no_wait)
        raw_label = "café".encode(header_encoding)
        raw_resp = (
            b"HTTP/1.1 502 Bad Gateway\r\n"
            b"x-should-retry: false\r\n" + b"X-Label: " + raw_label + b"\r\n"
            b"Content-Length: 12\r\n"
            b"Connection: close\r\n\r\n"
            b"backend lost"
        )
        server, port, get_calls, _ = await self._start_raw_tcp_server(raw_resp)
        try:
            async with http_utils._AiohttpRolloutClient(max_connections=4) as client:
                with pytest.raises(httpx.HTTPStatusError, match=r"502.*backend lost") as exc_info:
                    await http_utils._post(
                        client,
                        f"http://127.0.0.1:{port}/generate",
                        {},
                        max_retries=2,
                        response_decoder=_decode_json if streaming else None,
                    )
            assert get_calls() == 1
            assert exc_info.value.response.headers.get(NO_RETRY_HEADER) == "false"
            assert (b"X-Label", raw_label) in exc_info.value.response.headers.raw

            roundtripped = pickle.loads(pickle.dumps(exc_info.value))
            assert roundtripped.response.status_code == 502
            assert roundtripped.response.headers.get(NO_RETRY_HEADER) == "false"
            assert (b"X-Label", raw_label) in roundtripped.response.headers.raw
            assert roundtripped.response.text == "backend lost"

            task_error = ray.exceptions.RayTaskError("do_post", str(exc_info.value), exc_info.value)
            ray_roundtripped = ray.exceptions.RayTaskError.from_bytes(task_error.to_bytes()).as_instanceof_cause()
            assert isinstance(ray_roundtripped, httpx.HTTPStatusError)
            assert ray_roundtripped.response.status_code == 502
            assert ray_roundtripped.response.headers.get(NO_RETRY_HEADER) == "false"
            assert (b"X-Label", raw_label) in ray_roundtripped.response.headers.raw
        finally:
            server.close()
            await server.wait_closed()

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_env_proxy_routing_with_empty_no_proxy_and_bypass_with_no_proxy(
        self, streaming: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Honors HTTP_PROXY (with empty NO_PROXY and Basic auth) and NO_PROXY bypass for regular and streaming POSTs."""
        proxy_body = b'{"via":"proxy"}'
        proxy_resp = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(proxy_body)}\r\n".encode()
            + b"Connection: close\r\n\r\n"
            + proxy_body
        )
        proxy_srv, proxy_port, get_proxy_calls, proxy_reqs = await self._start_raw_tcp_server(proxy_resp)

        direct_calls = 0

        async def handle_direct(_request: web.Request) -> web.Response:
            nonlocal direct_calls
            direct_calls += 1
            return web.json_response({"via": "direct"})

        app = web.Application()
        app.router.add_post("/generate", handle_direct)
        runner, direct_base_url = await self._start_server(app)

        try:
            # Case 1: HTTP_PROXY set, NO_PROXY empty -> even a loopback/unresolvable URL routes through the proxy.
            for key in ("http_proxy", "HTTP_PROXY"):
                monkeypatch.setenv(key, f"http://alice:secret@127.0.0.1:{proxy_port}")
            for key in ("no_proxy", "NO_PROXY"):
                monkeypatch.setenv(key, "")

            async with http_utils._AiohttpRolloutClient(max_connections=4) as client:
                proxied = await http_utils._post(
                    client,
                    "http://unreachable-backend.invalid:9999/generate",
                    {"prompt": "hi"},
                    max_retries=1,
                    response_decoder=_decode_json if streaming else None,
                )
                assert proxied == {"via": "proxy"}
                assert get_proxy_calls() == 1
                assert b"Proxy-Authorization: Basic " in proxy_reqs[0]

                proxied_loopback = await http_utils._post(
                    client,
                    f"{direct_base_url}/generate",
                    {"prompt": "hi"},
                    max_retries=1,
                    response_decoder=_decode_json if streaming else None,
                )
                assert proxied_loopback == {"via": "proxy"}
                assert get_proxy_calls() == 2
                assert direct_calls == 0

            # Case 2: NO_PROXY="127.0.0.1" -> loopback bypasses a dead proxy while other hosts still use HTTP_PROXY.
            for key in ("http_proxy", "HTTP_PROXY"):
                monkeypatch.setenv(key, f"http://127.0.0.1:{proxy_port}")
            for key in ("no_proxy", "NO_PROXY"):
                monkeypatch.setenv(key, "127.0.0.1")

            async with http_utils._AiohttpRolloutClient(max_connections=4) as client:
                direct = await http_utils._post(
                    client,
                    f"{direct_base_url}/generate",
                    {"prompt": "hi"},
                    max_retries=1,
                    response_decoder=_decode_json if streaming else None,
                )
                assert direct == {"via": "direct"}
                assert direct_calls == 1
                assert get_proxy_calls() == 2

                proxied_other = await http_utils._post(
                    client,
                    "http://unreachable-backend.invalid:9999/generate",
                    {"prompt": "hi"},
                    max_retries=1,
                    response_decoder=_decode_json if streaming else None,
                )
                assert proxied_other == {"via": "proxy"}
                assert get_proxy_calls() == 3
        finally:
            await runner.cleanup()
            proxy_srv.close()
            await proxy_srv.wait_closed()

    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("header_len", [8200, 65536])
    async def test_large_response_header_above_8kb_preserves_no_retry(
        self, streaming: bool, header_len: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Responses with >8,190-byte headers (100 KiB per-line/field cap, no stricter than httpx) preserve x-should-retry."""

        async def no_wait(_: float) -> None:
            pass

        monkeypatch.setattr(http_utils.asyncio, "sleep", no_wait)
        raw_resp = (
            b"HTTP/1.1 502 Bad Gateway\r\n"
            b"x-should-retry: false\r\n" + b"X-Large: " + (b"x" * header_len) + b"\r\n"
            b"Content-Length: 12\r\n"
            b"Connection: close\r\n\r\n"
            b"backend lost"
        )
        server, port, get_calls, _ = await self._start_raw_tcp_server(raw_resp)
        try:
            async with http_utils._AiohttpRolloutClient(max_connections=4) as client:
                with pytest.raises(httpx.HTTPStatusError, match=r"502.*backend lost") as exc_info:
                    await http_utils._post(
                        client,
                        f"http://127.0.0.1:{port}/generate",
                        {},
                        max_retries=2,
                        response_decoder=_decode_json if streaming else None,
                    )
            assert get_calls() == 1
            assert exc_info.value.response.headers.get(NO_RETRY_HEADER) == "false"
            assert len(exc_info.value.response.headers["X-Large"]) == header_len
        finally:
            server.close()
            await server.wait_closed()

    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("header_count", [129, 513])
    async def test_many_headers_never_replay_post(self, streaming: bool, header_count: int, monkeypatch) -> None:
        async def no_wait(_: float) -> None:
            pass

        monkeypatch.setattr(http_utils.asyncio, "sleep", no_wait)
        fields = b"".join(f"X-Tag-{i}: 1\r\n".encode() for i in range(header_count - 3))
        response = (
            b"HTTP/1.1 502 Bad Gateway\r\n"
            + fields
            + b"Content-Length: 12\r\nConnection: close\r\nx-should-retry: false\r\n\r\nbackend lost"
        )
        server, port, calls, _ = await self._start_raw_tcp_server(response)
        try:
            async with http_utils._AiohttpRolloutClient(max_connections=1) as client:
                with pytest.raises(httpx.HTTPError) as error:
                    await http_utils._post(
                        client,
                        f"http://127.0.0.1:{port}/generate",
                        {},
                        max_retries=2,
                        response_decoder=_decode_json if streaming else None,
                    )
            assert calls() == 1
            if header_count > 512 and "max_headers" in inspect.signature(http_utils.aiohttp.ClientSession).parameters:
                assert isinstance(error.value, httpx.RemoteProtocolError)
                # The distributed path must still recognize the permanent decode failure after Ray serialization.
                task_error = ray.exceptions.RayTaskError("do_post", str(error.value), error.value)
                cause = ray.exceptions.RayTaskError.from_bytes(task_error.to_bytes()).as_instanceof_cause()
                assert isinstance(cause, http_utils.ResponseDecodeError)
                assert not cause.retryable
            else:
                assert isinstance(error.value, httpx.HTTPStatusError)
                assert error.value.response.status_code == 502
                assert error.value.response.headers[NO_RETRY_HEADER] == "false"
                assert error.value.response.text == "backend lost"
        finally:
            server.close()
            await server.wait_closed()

    async def test_premature_server_disconnect_maps_to_remote_protocol_error(self) -> None:
        async def handle_eof(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await reader.readuntil(b"\r\n\r\n")
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_server(handle_eof, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            async with http_utils._AiohttpRolloutClient(max_connections=2) as client:
                with pytest.raises(httpx.RemoteProtocolError):
                    await http_utils._post(client, f"http://127.0.0.1:{port}/generate", {}, max_retries=1)
        finally:
            server.close()
            await server.wait_closed()

    async def test_close_rollout_clients_closes_each_client_on_its_owning_loop_and_clears_cache(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Same-loop clients await directly, foreign running loops close via run_coroutine_threadsafe, closed loops drop."""
        from miles.utils.async_utils import AsyncLoopThread

        monkeypatch.setattr(http_utils, "_http_clients", {})
        monkeypatch.setattr(http_utils, "_client_concurrency", 4)

        current_loop = asyncio.get_running_loop()
        local_client = http_utils._rollout_client()
        local_client._ensure_session()

        bg = AsyncLoopThread()
        closed_on_loops: list[asyncio.AbstractEventLoop] = []

        async def _create_bg_client() -> http_utils._AiohttpRolloutClient:
            client = http_utils._rollout_client()
            client._ensure_session()
            orig_aclose = client.aclose

            async def _tracked_aclose() -> None:
                closed_on_loops.append(asyncio.get_running_loop())
                await orig_aclose()

            client.aclose = _tracked_aclose  # type: ignore[method-assign]
            return client

        closed_loop = asyncio.new_event_loop()
        closed_loop.close()
        closed_loop_aclose_called = False

        class _ClosedLoopClient:
            async def aclose(self) -> None:
                nonlocal closed_loop_aclose_called
                closed_loop_aclose_called = True

        try:
            bg_client = await asyncio.wrap_future(bg.submit(_create_bg_client()))
            http_utils._http_clients[closed_loop] = _ClosedLoopClient()  # type: ignore[assignment]
            assert set(http_utils._http_clients) == {current_loop, bg.loop, closed_loop}

            await http_utils.close_rollout_clients()

            assert http_utils._http_clients == {}
            assert local_client.is_closed
            assert bg_client.is_closed
            assert closed_on_loops == [bg.loop]
            assert not closed_loop_aclose_called
        finally:
            bg.loop.call_soon_threadsafe(bg.loop.stop)
            bg._thread.join(timeout=5.0)
            bg.loop.close()

    @pytest.mark.parametrize("foreign_first", [False, True], ids=["local-failure", "foreign-failure"])
    async def test_close_rollout_clients_continues_after_failure(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, foreign_first: bool
    ) -> None:
        from miles.utils.async_utils import AsyncLoopThread

        attempts = []

        async def fail_close() -> None:
            attempts.append(asyncio.get_running_loop())
            raise OSError("simulated close failure")

        async def close_next() -> None:
            attempts.append(asyncio.get_running_loop())

        local = asyncio.get_running_loop()
        bg = AsyncLoopThread()
        try:
            await asyncio.wrap_future(bg.submit(asyncio.sleep(0)))
            first, second = (bg.loop, local) if foreign_first else (local, bg.loop)
            clients = {first: SimpleNamespace(aclose=fail_close), second: SimpleNamespace(aclose=close_next)}
            monkeypatch.setattr(http_utils, "_http_clients", clients)

            await http_utils.close_rollout_clients()

            assert attempts == [first, second]
            assert not clients
            assert "Failed to close rollout HTTP client" in caplog.text
            assert "simulated close failure" in caplog.text
        finally:
            bg.loop.call_soon_threadsafe(bg.loop.stop)
            bg._thread.join(timeout=5.0)
            bg.loop.close()

    async def test_post_large_json_uses_orjson_and_preserves_fallbacks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """_AiohttpResponse integrates with _decode_response_json across orjson, BOM, text, and invalid-UTF-8 paths."""
        threshold = http_utils._LARGE_JSON_DECODE_THRESHOLD_BYTES
        small_payload = {"ok": True}
        large_payload = {"text": "x" * (threshold + 1024)}
        large_bytes = json.dumps(large_payload).encode("utf-8")
        bom_payload = {"text": "y" * threshold}
        bom_bytes = b"\xef\xbb\xbf" + json.dumps(bom_payload).encode("utf-8")
        bad_json_bytes = b"not-json-" + b"a" * threshold
        bad_utf8_bytes = b'{"s": "' + b"\xff" * threshold + b'"}'
        bad_utf8_calls = 0

        async def handle_small(_request: web.Request) -> web.Response:
            return web.json_response(small_payload)

        async def handle_large(_request: web.Request) -> web.Response:
            return web.Response(body=large_bytes, content_type="application/json")

        async def handle_bom(_request: web.Request) -> web.Response:
            return web.Response(body=bom_bytes, content_type="application/json")

        async def handle_bad_json(_request: web.Request) -> web.Response:
            return web.Response(body=bad_json_bytes, content_type="text/plain")

        async def handle_bad_utf8(_request: web.Request) -> web.Response:
            nonlocal bad_utf8_calls
            bad_utf8_calls += 1
            if bad_utf8_calls == 1:
                return web.Response(body=bad_utf8_bytes, content_type="application/json")
            return web.Response(body=large_bytes, content_type="application/json")

        orjson_calls: list[int] = []
        real_loads = orjson.loads

        def spy_loads(content: bytes) -> Any:
            orjson_calls.append(len(content))
            return real_loads(content)

        async def no_wait(_delay: float) -> None:
            pass

        monkeypatch.setattr(http_utils.orjson, "loads", spy_loads)
        monkeypatch.setattr(http_utils.asyncio, "sleep", no_wait)

        app = web.Application()
        app.router.add_post("/small", handle_small)
        app.router.add_post("/large", handle_large)
        app.router.add_post("/bom", handle_bom)
        app.router.add_post("/bad-json", handle_bad_json)
        app.router.add_post("/bad-utf8", handle_bad_utf8)
        runner, base_url = await self._start_server(app)
        try:
            async with http_utils._AiohttpRolloutClient(max_connections=8) as client:
                assert await http_utils._post(client, f"{base_url}/small", {}) == small_payload
                assert orjson_calls == []

                assert await http_utils._post(client, f"{base_url}/large", {}) == large_payload
                assert orjson_calls == [len(large_bytes)]

                assert await http_utils._post(client, f"{base_url}/bom", {}) == bom_payload
                assert await http_utils._post(client, f"{base_url}/bad-json", {}) == bad_json_bytes.decode("utf-8")
                assert await http_utils._post(client, f"{base_url}/bad-utf8", {}) == large_payload
                assert bad_utf8_calls == 2
        finally:
            await runner.cleanup()
