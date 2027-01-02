"""Offline tests: no GPU, no network, no Daytona, no live model.

daytona_runtime.py's side of an episode: the image it builds, the deadlines it
hands to Daytona, the tunnel to the control channel, and that no way out of an
episode leaves a sandbox behind. The SDKs are faked at the calls the runtime
makes; the last test checks those calls against the installed Daytona SDK.
"""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
from examples.experimental.hud.daytona_runtime import DaytonaRuntime


class _DaytonaError(Exception):
    pass


class _TerminalStateError(_DaytonaError):
    def __init__(self, sandbox_id: str) -> None:
        super().__init__(f"sandbox {sandbox_id} is error: queue_timed_out")
        self.sandbox_id = sandbox_id


class _LostAnswerError(_DaytonaError):
    def __init__(self, idempotency_key: str) -> None:
        super().__init__("connection lost before the server answered")
        self.idempotency_key = idempotency_key


class _Sandbox:
    id = "sbx_1"
    ssh_gateway_host = None  # unknown until refresh_data(), as after a real create
    ssh_gateway_port = None

    def __init__(self, wait_error: Exception | None = None) -> None:
        self._wait_error = wait_error

    async def wait(self, *, until: str, timeout: float) -> None:
        if self._wait_error is not None:
            raise self._wait_error

    async def refresh_data(self) -> None:
        self.ssh_gateway_host, self.ssh_gateway_port = "ssh.test", 2222

    async def create_access_token(self, *, operations, ports, ttl_seconds) -> SimpleNamespace:
        assert (operations, ports) == (["ssh"], []), "the tunnel's token must open nothing else"
        return SimpleNamespace(access_token="tok")


class _Client:
    """The async v2 client: each entry of *answers* is one create()'s result or error."""

    def __init__(self, *answers, image_status: str = "ready") -> None:
        self.answers = list(answers)
        self.image_status = image_status
        self.answer_create = asyncio.Event()
        self.answer_create.set()
        self.create_called = asyncio.Event()
        self.creates = []
        self.deleted = []
        self.builds = []
        self.images = SimpleNamespace(build_from_context=self._build, get=self._get)

    async def _build(self, context, *, dockerfile, create_timeout_seconds):
        self.builds.append((context, dockerfile))
        await asyncio.sleep(0)
        return SimpleNamespace(id="img_1")

    async def _get(self, image_id, *, wait, timeout):
        return SimpleNamespace(id=image_id, status=self.image_status, error="exit code: 1")

    async def create(self, image, **kwargs):
        self.creates.append((image, kwargs))
        self.create_called.set()
        await self.answer_create.wait()
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def delete(self, sandbox_id) -> None:
        self.deleted.append(sandbox_id)


@pytest.fixture
def fake_sdks(monkeypatch):
    """Fake `daytona`, `asyncssh` and `hud.eval`; returns what the runtime passed them."""
    seen = SimpleNamespace(client=None, ssh=[], forwards=[])

    class _AsyncDaytona:
        async def __aenter__(self):
            return SimpleNamespace(v2=seen.client)

        async def __aexit__(self, *exc):
            return None

    class _Tunnel:
        async def forward_local_port(self, listen_host, listen_port, host, port):
            seen.forwards.append((listen_host, listen_port, host, port))
            return SimpleNamespace(get_port=lambda: 41000)

    @asynccontextmanager
    async def connect(host, **kwargs):
        seen.ssh.append((host, kwargs["port"], kwargs["username"]))
        yield _Tunnel()

    root, v2, ssh, hud_eval = (ModuleType(n) for n in ("daytona", "daytona.v2", "asyncssh", "hud.eval"))
    root.AsyncDaytona = _AsyncDaytona
    v2.DISABLED = -1
    v2.DaytonaError = _DaytonaError
    v2.SandboxTerminalStateError = _TerminalStateError
    v2.SandboxCreateConnectionError = v2.SandboxCreateRequestTimeoutError = _LostAnswerError
    ssh.connect = connect
    hud_eval.Runtime = lambda url, params: SimpleNamespace(url=url, params=params)
    for module in (root, v2, ssh, hud_eval, ModuleType("hud")):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return seen


@pytest.fixture
def runtime(tmp_path: Path) -> DaytonaRuntime:
    (tmp_path / "Dockerfile.hud").write_text("FROM scratch\n")
    return DaytonaRuntime(tmp_path, episode_timeout_s=1800)


class TestEpisode:
    async def test_yields_the_tunnelled_control_channel_and_deletes_on_exit(self, fake_sdks, runtime) -> None:
        client = fake_sdks.client = _Client(_Sandbox())
        async with runtime(task=None) as address:
            assert address.url == "tcp://127.0.0.1:41000"
            assert address.params == {"provider": "daytona", "instance_id": "sbx_1"}
            assert client.deleted == []
        assert fake_sdks.ssh == [("ssh.test", 2222, "sbx_1#tok")]
        assert fake_sdks.forwards == [("127.0.0.1", 0, "127.0.0.1", 8765)]
        assert client.deleted == ["sbx_1"]

    async def test_create_is_bounded_in_the_queue_and_in_its_lifetime(self, fake_sdks, runtime) -> None:
        """Daytona's defaults are a day in the queue and a five-minute life."""
        client = fake_sdks.client = _Client(_Sandbox())
        async with runtime(task=None):
            pass
        ((image, kwargs),) = client.creates
        assert image == "img_1"
        assert kwargs["create_timeout_seconds"] == 600
        assert kwargs["lifecycle_policy"] == {
            "timeout_seconds": 2400,
            "on_timeout": "delete",
            "idle_expiry_seconds": -1,
        }


class TestImage:
    async def test_concurrent_episodes_upload_the_package_once(self, fake_sdks, runtime) -> None:
        client = fake_sdks.client = _Client(*(_Sandbox() for _ in range(4)))

        async def episode() -> None:
            async with runtime(task=None):
                pass

        await asyncio.gather(*(episode() for _ in range(4)))
        assert [dockerfile for _, dockerfile in client.builds] == ["Dockerfile.hud"]
        assert len(client.creates) == len(client.deleted) == 4

    async def test_failed_build_is_reported_and_not_remembered(self, fake_sdks, runtime) -> None:
        client = fake_sdks.client = _Client(_Sandbox(), image_status="failed")
        with pytest.raises(RuntimeError, match="img_1 is failed: exit code: 1"):
            async with runtime(task=None):
                pass
        client.image_status = "ready"
        async with runtime(task=None):
            pass
        assert len(client.builds) == 2

    def test_a_directory_without_a_dockerfile_fails_before_any_episode(self, tmp_path: Path) -> None:
        """Inside an episode the same mistake would only write that episode off."""
        with pytest.raises(FileNotFoundError, match="no Dockerfile.hud"):
            DaytonaRuntime(tmp_path, episode_timeout_s=1800)


class TestNoSandboxIsLeftBehind:
    async def test_episode_cancelled_mid_create_deletes_what_the_create_made(self, fake_sdks, runtime) -> None:
        """HUD cancels an episode at its timeout, which can fall inside a create
        that waits for capacity; the sandbox would then belong to nobody."""
        client = fake_sdks.client = _Client(_Sandbox())
        client.answer_create.clear()

        async def episode() -> None:
            async with runtime(task=None):
                raise AssertionError("the create never answered")

        running = asyncio.create_task(episode())
        await client.create_called.wait()
        running.cancel()
        await asyncio.sleep(0)
        assert client.deleted == []  # not known yet
        client.answer_create.set()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert client.deleted == ["sbx_1"]

    @pytest.mark.parametrize(
        "answer", [_Sandbox(wait_error=_TerminalStateError("sbx_1")), _TerminalStateError("sbx_1")]
    )
    async def test_create_that_never_started_is_deleted(self, fake_sdks, runtime, answer) -> None:
        client = fake_sdks.client = _Client(answer)
        with pytest.raises(_TerminalStateError, match="queue_timed_out"):
            async with runtime(task=None):
                pass
        assert client.deleted == ["sbx_1"]
        assert len(client.creates) == 1

    async def test_lost_create_answer_is_replayed_with_its_key(self, fake_sdks, runtime) -> None:
        client = fake_sdks.client = _Client(_LostAnswerError("key-1"), _Sandbox())
        async with runtime(task=None):
            pass
        (_, first), (_, second) = client.creates
        assert second == {**first, "idempotency_key": "key-1"}
        assert client.deleted == ["sbx_1"]

    async def test_refused_create_has_nothing_to_delete(self, fake_sdks, runtime) -> None:
        client = fake_sdks.client = _Client(_DaytonaError("limit exceeded"))
        with pytest.raises(_DaytonaError, match="limit exceeded"):
            async with runtime(task=None):
                pass
        assert client.deleted == []
        assert len(client.creates) == 1


async def test_calls_match_the_installed_sdk(fake_sdks, runtime, monkeypatch) -> None:
    """The fakes accept what this file says the SDK accepts; where the SDK is
    installed, make the same calls against its real signatures."""
    for name in ("daytona", "daytona.v2"):
        monkeypatch.delitem(sys.modules, name)
    v2 = pytest.importorskip("daytona.v2")
    import daytona

    async with daytona.AsyncDaytona(daytona.DaytonaConfig(api_key="dtn_test")) as root:
        client = mock.create_autospec(root.v2)
    sandbox = mock.create_autospec(
        v2.AsyncSandbox, instance=True, id="sbx_1", ssh_gateway_host="h", ssh_gateway_port=1
    )
    sandbox.create_access_token.return_value = SimpleNamespace(access_token="tok")
    client.images.get.return_value = SimpleNamespace(id="img_1", status="ready", error=None)
    client.create.side_effect = [v2.SandboxCreateRequestTimeoutError("key-1"), sandbox]
    monkeypatch.setattr(daytona.AsyncDaytona, "v2", client)
    monkeypatch.setenv("DAYTONA_API_KEY", "dtn_test")

    async with runtime(task=None) as address:
        assert address.params["instance_id"] == "sbx_1"
    client.delete.assert_awaited_once_with("sbx_1")
