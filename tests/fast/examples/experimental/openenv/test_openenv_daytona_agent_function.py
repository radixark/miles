"""Offline unit tests for the Daytona-sandbox agent function (no network, no GPU).

Runs on every PR (stage-a-cpu, by the tests/fast/ convention); locally:

    pytest tests/fast/examples/experimental/openenv -q

Covers only what is Daytona's own. Episode dispatch, create throttling, backoff
budgets and the cancel-mid-create reaper belong to the shared SandboxBackend and are
proven once in test_openenv_sandbox_common.py; what remains here is which of
this SDK's errors count as throttling, and that the start hook wires the
materialization (client, per-task dir, delete-on-close) correctly.
"""

import sys
import types
from pathlib import Path

import openenv_daytona_agent_function as odaf
import pytest


# --- start hook -------------------------------------------------------------


def test_start_hook_creates_per_task_and_closes_by_deleting(monkeypatch):
    """The sandbox is per-task (tasks_dir/task_id) and close_fn must DELETE it,
    through the materializer's own delete: a leftover sandbox takes up one of
    the organization's concurrent sandboxes."""
    deleted = []
    created = {}
    client = object()

    def fake_create(daytona, task_dir, **kwargs):
        created.update(daytona=daytona, task_dir=task_dir, kwargs=kwargs)
        return "sandbox-handle", "https://preview.daytona/8000"

    monkeypatch.setattr(odaf.tb2_sandbox_daytona, "make_daytona", lambda: client)
    monkeypatch.setattr(odaf.tb2_sandbox_daytona, "create_task_sandbox", fake_create)
    monkeypatch.setattr(odaf.tb2_sandbox_daytona, "delete_sandbox", lambda *args: deleted.append(args))

    close_fn, url = odaf._start_sandbox("regex-chess", "/tasks")

    assert url == "https://preview.daytona/8000"
    assert created["task_dir"] == Path("/tasks/regex-chess")
    assert created["daytona"] is client
    # The backend passes only what identifies the sandbox; every deadline is
    # the materialization's own default, so the two cannot drift apart.
    assert created["kwargs"] == {}
    close_fn()
    assert deleted == [(client, "sandbox-handle")]


# --- throttle classification ------------------------------------------------


@pytest.fixture
def fake_v2(monkeypatch):
    v2 = types.ModuleType("daytona.v2")
    v2.RateLimitError = type("RateLimitError", (Exception,), {})
    v2.LimitExceededError = type("LimitExceededError", (v2.RateLimitError,), {})
    monkeypatch.setitem(sys.modules, "daytona", types.ModuleType("daytona"))
    monkeypatch.setitem(sys.modules, "daytona.v2", v2)
    return v2


def test_is_throttle_error_retries_throttling_but_not_an_exhausted_limit(fake_v2):
    """Waiting clears a throttle. An exhausted organization limit is the 429
    Daytona returns when its own queue cannot take the create either."""
    assert odaf._is_throttle_error(fake_v2.RateLimitError("slow down"))
    assert not odaf._is_throttle_error(fake_v2.LimitExceededError("limit exceeded: too many requests, HTTP 429"))


def test_is_throttle_error_reads_the_type_not_the_message(fake_v2):
    """A failed build's message carries its log, where 429 can be any digits;
    retrying a build that cannot succeed would hold a create slot each time."""
    assert not odaf._is_throttle_error(RuntimeError("image img_1 is failed: ... sha256:b71429f0 ... exit code: 1"))


def test_is_throttle_error_typed_daytona_classes():
    """The same decisions on the installed SDK's own classes."""
    v2 = pytest.importorskip("daytona.v2")
    assert odaf._is_throttle_error(v2.RateLimitError("slow down", status_code=429, code="RATE_LIMITED"))
    assert odaf._is_throttle_error(v2.OverloadedError("queue is full", status_code=429, code="OVERLOADED"))
    assert not odaf._is_throttle_error(v2.LimitExceededError("max_queued_vms", status_code=429))
    assert not odaf._is_throttle_error(v2.QueueTimeoutError("sbx_1", "error", operation="create"))


def test_is_throttle_error_without_the_sdk_installed(monkeypatch):
    """Classification runs on the failure path: it must not replace the error it
    was asked about with an ImportError."""
    monkeypatch.setitem(sys.modules, "daytona.v2", None)
    assert not odaf._is_throttle_error(RuntimeError("image build failed"))
