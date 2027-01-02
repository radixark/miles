"""Tests for the Daytona sandbox half: ownership labels, the image definition,
sandbox sizing, the create path's deadlines and cleanup, key supply, and the
orphan-TTL keepalive lifecycle.

Runs on every PR (stage-a-cpu, by the tests/fast/ convention); locally:

    pytest tests/fast/examples/experimental/openenv -q
"""

import sys
import threading
import time
import types
from pathlib import Path
from unittest import mock

import openenv_agent_function
import pytest
import tb2_sandbox_daytona as sandbox

# --- ownership labels --------------------------------------------------------


def test_sandbox_labels_default_to_unix_user(monkeypatch):
    monkeypatch.delenv("OPENENV_LAUNCHER", raising=False)
    monkeypatch.delenv("OPENENV_RUN_ID", raising=False)
    labels = sandbox.sandbox_labels(Path("/opt/tb2-tasks/regex-chess"))
    assert labels["openenv-tbench2-task"] == "regex-chess"
    assert labels["openenv-launcher"]  # some non-empty identity, never absent
    assert "openenv-run-id" not in labels  # omitted when unset, not ""


def test_sandbox_labels_explicit_launcher_and_run_id(monkeypatch):
    monkeypatch.setenv("OPENENV_LAUNCHER", "tao-lin")
    monkeypatch.setenv("OPENENV_RUN_ID", "tb2-grpo-0717")
    labels = sandbox.sandbox_labels(Path("/opt/tb2-tasks/regex-chess"))
    assert labels["openenv-launcher"] == "tao-lin"
    assert labels["openenv-run-id"] == "tb2-grpo-0717"


# --- fake daytona SDK --------------------------------------------------------


class _FakeImageBuilder:
    """Records the definition: base image, ordered commands, entrypoint."""

    def __init__(self, base):
        self.base = base
        self.commands = []
        self.entrypoint_args = None

    @classmethod
    def from_registry(cls, ref):
        return cls(ref)

    def run_commands(self, *commands):
        self.commands += commands
        return self

    def entrypoint(self, *args):
        self.entrypoint_args = args
        return self


class _SandboxTerminalStateError(Exception):
    def __init__(self, sandbox_id):
        super().__init__(f"create of sandbox {sandbox_id} timed out in the queue (queue_timed_out)")
        self.sandbox_id = sandbox_id


class _QueueTimeoutError(_SandboxTerminalStateError):
    pass


class _SandboxCreateConnectionError(Exception):
    def __init__(self, idempotency_key):
        super().__init__("connection lost before the server answered")
        self.idempotency_key = idempotency_key


class _SandboxCreateRequestTimeoutError(_SandboxCreateConnectionError):
    pass


class _FakeSandbox:
    def __init__(self, state="started"):
        self.id = "sbx_1"
        self.state = state
        self.started = []
        self.links = []
        self.process = types.SimpleNamespace(start=lambda cmd, **kw: self.started.append((cmd, kw)))
        self.ports = types.SimpleNamespace(signed_preview_link=self._link)

    def _link(self, port, *, expires_in_seconds):
        self.links.append((port, expires_in_seconds))
        return types.SimpleNamespace(url=f"https://{port}-signed.preview.test")


class _FakeClient:
    """The v2 client: each entry of *answers* is one create()'s result or error."""

    def __init__(self, *answers, image_status="ready", image_error=None):
        self.answers = list(answers)
        self.creates = []
        self.deleted = []
        self.builds = []
        self.waits = []
        self._image = types.SimpleNamespace(id="img_1", status=image_status, error=image_error)
        self.images = types.SimpleNamespace(build=self._build, get=self._get)

    def _build(self, builder, *, create_timeout_seconds):
        self.builds.append((builder, create_timeout_seconds))
        return types.SimpleNamespace(id="img_1", status="pending", error=None)

    def _get(self, image_id, *, wait, timeout):
        self.waits.append((image_id, wait, timeout))
        return self._image

    def create(self, image, **kwargs):
        self.creates.append((image, kwargs))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def delete(self, target):
        self.deleted.append(target)


@pytest.fixture
def fake_daytona(monkeypatch):
    """Install a fake `daytona.v2` and a stub recipe; return the root module."""
    v2 = types.ModuleType("daytona.v2")
    v2.ImageBuilder = _FakeImageBuilder
    v2.Resources = lambda **kw: kw
    v2.SandboxTerminalStateError = _SandboxTerminalStateError
    v2.SandboxCreateConnectionError = _SandboxCreateConnectionError
    v2.SandboxCreateRequestTimeoutError = _SandboxCreateRequestTimeoutError
    root = types.ModuleType("daytona")
    root.v2 = v2
    monkeypatch.setitem(sys.modules, "daytona", root)
    monkeypatch.setitem(sys.modules, "daytona.v2", v2)
    _stub_recipe(monkeypatch)
    return root


def _stub_recipe(monkeypatch):
    """Everything the create path takes from the recipe, without a task checkout."""
    commands = ["apt-get install -y curl", "mkdir -p /opt/tb2-tasks"]
    monkeypatch.setattr(sandbox, "resolve_docker_image", lambda task_dir, override: "ghcr.io/laude/task:1.0")
    monkeypatch.setattr(sandbox, "server_layer_commands", lambda task_dir: commands)
    monkeypatch.setattr(sandbox, "task_env_resources", lambda task_dir: (1, 2048, 10240))
    monkeypatch.setattr(sandbox, "sandbox_labels", lambda task_dir: {"openenv-tbench2-task": task_dir.name})
    monkeypatch.setattr(sandbox, "server_cmd", lambda timeout, default_task_id="": f"serve {default_task_id}")
    monkeypatch.setattr(sandbox, "wait_server_ready", lambda url, timeout_s: None)
    monkeypatch.setattr(sandbox, "_start_keepalive", lambda sb, task_id: None)
    monkeypatch.setattr(sandbox.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(openenv_agent_function, "MAX_ROLLOUT_TIME_S", 3600.0)


def test_make_daytona_reuses_one_client(monkeypatch, fake_daytona):
    """One client per call is a socket leak: a client owns a connection pool and
    a thread, and this runs once per create attempt, retries included."""
    monkeypatch.setattr(sandbox, "_client", None)
    monkeypatch.setenv("DAYTONA_API_KEY", "dtn_test")
    built = []

    class _Daytona:
        def __init__(self, config):
            built.append(config)
            self.v2 = object()

    fake_daytona.Daytona = _Daytona
    fake_daytona.DaytonaConfig = lambda **kw: kw

    clients = [sandbox.make_daytona() for _ in range(5)]
    assert built == [{"api_key": "dtn_test"}], "make_daytona built a client per call"
    assert all(c is clients[0] for c in clients)


# --- image -------------------------------------------------------------------


def test_image_is_the_recipe_with_a_sleep_entrypoint(fake_daytona):
    """Daytona runs the image's own ENTRYPOINT/CMD at boot, so the definition
    must replace the task image's: it could take the env server's port, or
    change the task's files before the agent sees them."""
    builder = sandbox.build_task_image(Path("/tasks/regex-chess"))
    assert builder.base == "ghcr.io/laude/task:1.0"
    assert builder.commands == ["apt-get install -y curl", "mkdir -p /opt/tb2-tasks"]
    assert builder.entrypoint_args == ("sleep", "infinity")


def test_failed_image_build_names_the_image_and_its_error(fake_daytona):
    """get(wait="ready") returns a failed image rather than raising, and a
    create from it would only say that the image is not ready."""
    client = _FakeClient(image_status="failed", image_error="exit code: 100")
    with pytest.raises(RuntimeError, match="regex-chess: Daytona image img_1 is failed: exit code: 100"):
        sandbox.create_task_sandbox(client, Path("/tasks/regex-chess"))
    assert client.creates == []


# --- sandbox sizing ----------------------------------------------------------


def test_resources_give_the_task_a_fixed_size(fake_daytona, monkeypatch, tmp_path):
    """Limits equal requests: left out, a 1-CPU task would see 32 vCPUs."""
    monkeypatch.setattr(sandbox, "task_env_resources", sandbox.recipe.task_env_resources)
    (tmp_path / "task.toml").write_text("[environment]\ncpus = 4\nmemory_mb = 8192\nstorage_mb = 20480\n")
    assert sandbox.task_resources(tmp_path) == {
        "cpu": 4,
        "cpu_max": 4,
        "memory_mib": 8192,
        "memory_max_mib": 8192,
        "disk_mib": 20480,
        "disk_max_mib": 20480,
    }


# --- create path -------------------------------------------------------------


def test_create_passes_the_deadlines_and_ownership_contract(fake_daytona, monkeypatch):
    created = _FakeSandbox()
    client = _FakeClient(created)
    beating = []
    monkeypatch.setattr(sandbox, "_start_keepalive", lambda sb, task_id: beating.append((sb, task_id)))

    handle, url = sandbox.create_task_sandbox(client, Path("/tasks/regex-chess"), create_timeout_s=600)

    assert handle is created and url == "https://8000-signed.preview.test"
    ((image, kwargs),) = client.creates
    assert image == "img_1"
    assert kwargs["labels"] == {"openenv-tbench2-task": "regex-chess"}
    # A create over capacity queues for a day by default; it must not outlive
    # this caller, and Daytona's own answer must arrive before the wait ends.
    assert 590 <= kwargs["create_timeout_seconds"] <= 600
    assert kwargs["wait_seconds"] == kwargs["create_timeout_seconds"] + 15
    # Orphans go 30 minutes after the last beat; everything goes 30 minutes
    # past the episode cap (Daytona's own default would be five minutes).
    assert beating == [(created, "regex-chess")]
    assert kwargs["lifecycle_policy"] == {
        "idle_expiry_seconds": 1800,
        "on_idle_timeout": "delete",
        "timeout_seconds": 5400,
        "on_timeout": "delete",
    }
    assert "idempotency_key" not in kwargs  # a new key per create: a reused one replays an old failure
    assert created.started == [("serve regex-chess", {"name": "openenv-server"})]
    assert created.links == [(8000, 5400)]
    assert client.deleted == []


def test_image_build_and_start_share_one_budget(fake_daytona, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(sandbox.time, "monotonic", lambda: now[0])
    client = _FakeClient(_FakeSandbox())
    get = client.images.get

    def slow_get(*args, **kwargs):
        now[0] += 400
        return get(*args, **kwargs)

    client.images.get = slow_get
    sandbox.create_task_sandbox(client, Path("/tasks/t"), create_timeout_s=600)

    assert client.builds[0][1] == 600 and client.waits == [("img_1", "ready", 600)]
    assert client.creates[0][1]["create_timeout_seconds"] == 200


def test_create_that_did_not_start_is_deleted(fake_daytona):
    """create() returns the handle even when its wait ran out. Left alone, the
    sandbox would start later and run for nobody."""
    client = _FakeClient(_FakeSandbox(state="creating"))
    with pytest.raises(TimeoutError, match="sbx_1 is creating"):
        sandbox.create_task_sandbox(client, Path("/tasks/t"))
    assert client.deleted == ["sbx_1"]


def test_queue_timeout_is_raised_once_its_record_is_deleted(fake_daytona):
    client = _FakeClient(_QueueTimeoutError("sbx_q"))
    with pytest.raises(_QueueTimeoutError, match="queue_timed_out"):
        sandbox.create_task_sandbox(client, Path("/tasks/t"))
    assert client.deleted == ["sbx_q"]
    assert len(client.creates) == 1  # the wait was the retry


@pytest.mark.parametrize("error", [_SandboxCreateConnectionError, _SandboxCreateRequestTimeoutError])
def test_lost_create_answer_is_replayed_with_its_key(fake_daytona, error):
    """The first request may have made a sandbox nobody holds; only the same
    key returns that one instead of creating a second."""
    created = _FakeSandbox()
    client = _FakeClient(error("key-1"), created)
    handle, _ = sandbox.create_task_sandbox(client, Path("/tasks/t"))
    assert handle is created
    (_, first), (_, second) = client.creates
    assert second == {**first, "idempotency_key": "key-1"}


def test_create_deletes_on_partial_failure(fake_daytona, monkeypatch):
    """A sandbox whose server never becomes ready must not leak until a timeout."""

    def never_ready(url, timeout_s):
        raise TimeoutError("server not ready")

    monkeypatch.setattr(sandbox, "wait_server_ready", never_ready)
    created = _FakeSandbox()
    client = _FakeClient(created)
    with pytest.raises(TimeoutError, match="server not ready"):
        sandbox.create_task_sandbox(client, Path("/tasks/t"), ready_timeout_s=0.01)
    assert client.deleted == [created]


def test_delete_is_tried_again_then_reported(monkeypatch):
    """The SDK sends a delete once, and the keepalive would hold a sandbox whose
    delete was lost until its lifetime ends."""
    monkeypatch.setattr(sandbox.time, "sleep", lambda seconds: None)
    client = mock.Mock()
    client.delete.side_effect = [ConnectionError("reset"), ConnectionError("reset"), None]
    sandbox.delete_sandbox(client, "sbx_1")
    assert client.delete.call_args_list == [mock.call("sbx_1")] * 3

    client.delete.side_effect = ConnectionError("still down")
    with pytest.raises(ConnectionError, match="still down"):
        sandbox.delete_sandbox(client, "sbx_1")


def test_create_path_matches_the_installed_sdk(monkeypatch):
    """The fakes above accept what this file says the SDK accepts. Where the SDK
    is installed, run the same path against its real signatures and types."""
    v2 = pytest.importorskip("daytona.v2")
    from daytona import Daytona, DaytonaConfig

    _stub_recipe(monkeypatch)
    created = mock.create_autospec(v2.Sandbox, instance=True, id="sbx_1", state="started")
    created.process = mock.create_autospec(v2.ProcessService, instance=True)
    created.ports = mock.create_autospec(v2.PortsService, instance=True)
    created.ports.signed_preview_link.return_value = types.SimpleNamespace(url="https://signed.test")
    with Daytona(DaytonaConfig(api_key="dtn_test")) as root:
        client = mock.create_autospec(root.v2)
    client.images.get.return_value = types.SimpleNamespace(id="img_1", status="ready", error=None)
    client.create.side_effect = [v2.SandboxCreateRequestTimeoutError("key-1"), created]

    assert sandbox.create_task_sandbox(client, Path("/tasks/t")) == (created, "https://signed.test")
    sandbox.delete_sandbox(client, created)

    (builder,), _ = client.images.build.call_args
    assert builder.to_dockerfile().splitlines() == [
        "FROM ghcr.io/laude/task:1.0",
        "RUN apt-get install -y curl",
        "RUN mkdir -p /opt/tb2-tasks",
        'ENTRYPOINT ["sleep", "infinity"]',
    ]
    client.create.side_effect = v2.QueueTimeoutError("sbx_q", "error", operation="create", reason="queue_timed_out")
    with pytest.raises(v2.QueueTimeoutError, match="queue_timed_out"):
        sandbox.create_task_sandbox(client, Path("/tasks/t"))
    client.delete.assert_called_with("sbx_q")


# --- key supply --------------------------------------------------------------


def test_resolve_api_key_env_value_wins(monkeypatch, tmp_path: Path):
    key_file = tmp_path / "api_key"
    key_file.write_text("dtn_from_file\n")
    monkeypatch.setenv("DAYTONA_API_KEY", "dtn_from_env")
    monkeypatch.setenv("DAYTONA_API_KEY_FILE", str(key_file))
    assert sandbox.resolve_api_key() == "dtn_from_env"


def test_resolve_api_key_falls_back_to_file(monkeypatch, tmp_path: Path):
    # The launcher forwards only this path (never the value, which would be
    # echoed into driver logs via ray runtime_env); workers must read it here.
    key_file = tmp_path / "api_key"
    key_file.write_text("dtn_from_file\n")
    monkeypatch.delenv("DAYTONA_API_KEY", raising=False)
    monkeypatch.setenv("DAYTONA_API_KEY_FILE", str(key_file))
    assert sandbox.resolve_api_key() == "dtn_from_file"  # whitespace stripped


def test_resolve_api_key_default_path_under_home(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("DAYTONA_API_KEY", raising=False)
    monkeypatch.delenv("DAYTONA_API_KEY_FILE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = tmp_path / ".config" / "daytona"
    cfg.mkdir(parents=True)
    (cfg / "api_key").write_text("dtn_default\n")
    assert sandbox.resolve_api_key() == "dtn_default"


def test_resolve_api_key_errors_when_absent(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("DAYTONA_API_KEY", raising=False)
    monkeypatch.setenv("DAYTONA_API_KEY_FILE", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="missing or empty"):
        sandbox.resolve_api_key()


# --- keepalive ---------------------------------------------------------------


def test_keepalive_beats_then_exits_on_persistent_failure(monkeypatch):
    monkeypatch.setattr(sandbox, "_KEEPALIVE_INTERVAL_S", 0.02)

    class Stub:
        def __init__(self):
            self.beats = 0
            self.dead = False

        def reset_idle_timer(self):
            if self.dead:
                raise RuntimeError("sandbox deleted")
            self.beats += 1

    stub = Stub()
    sandbox._start_keepalive(stub, "regex-chess")
    deadline = time.time() + 2.0
    while stub.beats < 3 and time.time() < deadline:
        time.sleep(0.01)
    assert stub.beats >= 3  # beats while the sandbox is alive

    stub.dead = True  # episode over, sandbox deleted -> thread must exit
    deadline = time.time() + 2.0
    while time.time() < deadline:
        if not any("keepalive" in t.name for t in threading.enumerate()):
            break
        time.sleep(0.01)
    assert not any("keepalive" in t.name for t in threading.enumerate())
