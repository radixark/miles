from __future__ import annotations

import signal
import threading
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from miles.utils.http_utils import GeneralHttpClientProvider
from miles.utils.test_utils.fault_injector.actions.process import StopProcessAction
from miles.utils.test_utils.fault_injector.controller import FaultHookCommand, FaultHookOperation, _FaultHookController
from miles.utils.test_utils.fault_injector.models import FaultHookRequest, FaultHookStatus
from miles.utils.workers.serving import serve_actor as serve_actor_module
from miles.utils.workers.serving.serve_actor import ServeActor, serve_until_stopped
from miles.utils.workers.serving.utils import IPV6_WILDCARD_HOST, RPC_SERVER_TIMEOUT_KEEP_ALIVE_SECONDS


class DemoWorker:
    def __init__(self, *, tag: str) -> None:
        self.tag = tag

    def echo(self, *, value: int) -> int:
        return value


def _build_worker(tag: str = "demo"):
    return lambda: DemoWorker(tag=tag)


class _FakeServerSocket:
    def __init__(self, address: tuple[str, int]) -> None:
        self.address = address
        self.closed = False

    def getsockname(self) -> tuple[str, int]:
        return self.address

    def __enter__(self) -> _FakeServerSocket:
        return self

    def __exit__(self, *args: Any) -> None:
        self.closed = True


def _patch_serving(monkeypatch, *, run: Callable[..., None]) -> dict[str, Any]:
    served: dict[str, Any] = {}

    def create_server_socket(*, port: int) -> _FakeServerSocket:
        served["created_port"] = port
        return _FakeServerSocket((IPV6_WILDCARD_HOST, port))

    monkeypatch.setattr(serve_actor_module, "create_server_socket", create_server_socket)
    monkeypatch.setattr(
        serve_actor_module.uvicorn,
        "Config",
        lambda app, **kwargs: served.update(app=app, config_kwargs=kwargs) or "config",
    )
    monkeypatch.setattr(serve_actor_module.uvicorn, "Server", lambda config: SimpleNamespace(run=run))
    return served


@pytest.fixture
def started_threads(monkeypatch) -> list[dict[str, Any]]:
    started: list[dict[str, Any]] = []

    class _FakeThread:
        def __init__(self, *, target, kwargs, name, daemon) -> None:
            started.append(dict(target=target, kwargs=kwargs, name=name, daemon=daemon))

        def start(self) -> None:
            pass

    monkeypatch.setattr(serve_actor_module.threading, "Thread", _FakeThread)
    return started


class TestTheWorkerLivesInTheActor:
    def test_the_worker_is_built_when_the_actor_is_constructed(self):
        """RDT and the rest of the ray ecosystem need the worker inside the actor process, not beside it."""
        actor = ServeActor(build_worker=_build_worker(tag="built-here"))

        assert isinstance(actor._worker, DemoWorker) and actor._worker.tag == "built-here"

    def test_the_recipe_is_evaluated_exactly_once(self):
        """A second evaluation would build a second worker and serve one while the other holds the gpu."""
        calls: list[int] = []

        ServeActor(build_worker=lambda: calls.append(1) or DemoWorker(tag="x"))

        assert calls == [1]


class TestStartingTheServer:
    def test_the_server_runs_in_a_background_thread(self, started_threads):
        """The actor must stay answerable: the launcher still probes ports and kills it through ray."""
        actor = ServeActor(build_worker=_build_worker())

        actor.start_rpc_server(port=12345)

        assert len(started_threads) == 1
        assert started_threads[0]["daemon"] is True
        assert started_threads[0]["kwargs"]["port"] == 12345

    def test_the_app_serves_the_actor_s_own_worker(self, started_threads):
        """Serving a different object would answer calls that never reach the worker holding the gpu."""
        actor = ServeActor(build_worker=_build_worker())

        actor.start_rpc_server(port=12345)

        assert started_threads[0]["kwargs"]["app"].routes

    def test_the_server_can_only_be_started_once(self, started_threads):
        """Two servers on one worker would each bind a port and answer with a different boot uuid."""
        actor = ServeActor(build_worker=_build_worker())
        actor.start_rpc_server(port=12345)

        with pytest.raises(AssertionError):
            actor.start_rpc_server(port=12346)

    def test_the_server_thread_is_named_for_the_stacks_it_appears_in(self, started_threads):
        """A hung train step is read off thread names, and 'Thread-7' says nothing."""
        actor = ServeActor(build_worker=_build_worker())

        actor.start_rpc_server(port=12345)

        assert "rpc" in started_threads[0]["name"]


class TestTheActorDiesWithItsServer:
    def test_a_server_that_returns_takes_the_process_with_it(self, monkeypatch):
        """A live actor whose server stopped is a worker nobody can call and nothing reports as dead."""
        exits: list[int] = []
        _patch_serving(monkeypatch, run=lambda *, sockets: None)
        monkeypatch.setattr(serve_actor_module.os, "_exit", lambda code: exits.append(code))

        serve_until_stopped(app=object(), port=12345)

        assert exits == [1]

    def test_a_server_that_crashes_takes_the_process_with_it(self, monkeypatch):
        """Binding an already taken port raises rather than returns, and must end the same way."""
        exits: list[int] = []

        def _explode(*, sockets: list[Any]) -> None:
            raise OSError("address already in use")

        _patch_serving(monkeypatch, run=_explode)
        monkeypatch.setattr(serve_actor_module.os, "_exit", lambda code: exits.append(code))

        serve_until_stopped(app=object(), port=12345)

        assert exits == [1]

    def test_the_server_is_handed_the_socket_bound_on_the_wildcard(self, monkeypatch):
        """The driver reaches the worker by the node ip the launcher advertised, never by loopback."""
        handed: list[Any] = []
        served = _patch_serving(monkeypatch, run=lambda *, sockets: handed.extend(sockets))
        monkeypatch.setattr(serve_actor_module.os, "_exit", lambda code: None)
        app = object()

        serve_until_stopped(app=app, port=12345)

        assert served["created_port"] == 12345
        assert served["app"] is app
        assert handed[0].address == (IPV6_WILDCARD_HOST, 12345)
        assert handed[0].closed is True

    def test_the_server_keep_alive_exceeds_the_shared_http_client_expiry(self, monkeypatch):
        """A server closing idle sockets at the client's 5s expiry races pooled RPC submits into ReadError."""
        served = _patch_serving(monkeypatch, run=lambda *, sockets: None)
        monkeypatch.setattr(serve_actor_module.os, "_exit", lambda code: None)

        serve_until_stopped(app=object(), port=12345)

        timeout_keep_alive = served["config_kwargs"]["timeout_keep_alive"]
        assert timeout_keep_alive == RPC_SERVER_TIMEOUT_KEEP_ALIVE_SECONDS
        assert timeout_keep_alive > GeneralHttpClientProvider._LIMITS.keepalive_expiry


class TestFaultInjection:
    def test_the_actor_forwards_an_injected_fault_to_the_process(self, monkeypatch):
        """Fault injection targets the process the worker runs in, which is now the actor itself."""
        injected: list[tuple[int, signal.Signals]] = []
        monkeypatch.setattr(serve_actor_module, "fault_hook_controller", _FaultHookController())
        monkeypatch.setattr(serve_actor_module.os, "kill", lambda pid, signum: injected.append((pid, signum)))
        actor = ServeActor(build_worker=_build_worker())
        command = FaultHookCommand(
            operation=FaultHookOperation.SET, request=FaultHookRequest(request_id="test", action=StopProcessAction())
        )

        record = actor.control_fault_hook(command)

        assert injected == [(serve_actor_module.os.getpid(), signal.SIGSTOP)]
        assert record.request == command.request
        assert record.status == FaultHookStatus.FIRED


class TestTheRealThreadStarts:
    def test_start_rpc_server_really_spawns_a_thread(self, monkeypatch):
        """The fake thread of the other tests must not be the only proof that the server ever starts."""
        monkeypatch.setattr(serve_actor_module, "serve_until_stopped", lambda **kwargs: None)
        actor = ServeActor(build_worker=_build_worker())

        actor.start_rpc_server(port=12345)
        actor._server_thread.join(timeout=10.0)

        assert isinstance(actor._server_thread, threading.Thread) and not actor._server_thread.is_alive()
