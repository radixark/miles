"""Put the example's modules on sys.path, and each test's sandboxes under its own tmp_path."""

import asyncio
import os
import shutil
import sys
import tempfile

import pytest

from . import EXAMPLE_DIR

if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

import local_sandbox  # noqa: E402


@pytest.fixture(autouse=True)
def sandbox_env(monkeypatch):
    # not tmp_path: pytest keeps it private to its user, and a sandbox uid has to reach the episode directories
    work_root = tempfile.mkdtemp(prefix="coding-sandbox-test-")
    os.chmod(work_root, 0o755)
    monkeypatch.setenv("CODING_SANDBOX_WORK_ROOT", work_root)
    monkeypatch.setenv("CODING_SANDBOX_COMMAND_TIMEOUT_S", "1")
    monkeypatch.delenv(local_sandbox.ISOLATION_ENV, raising=False)
    yield
    leftover = [
        episode for episodes in os.listdir(work_root) for episode in os.listdir(os.path.join(work_root, episodes))
    ]
    shutil.rmtree(work_root)
    assert not leftover, f"sandbox directories left behind: {leftover}"


@pytest.fixture(params=list(local_sandbox.ISOLATION_MODES))
def isolation(request, sandbox_env, monkeypatch) -> str:
    """Each isolation mode this host can run; `none` runs everywhere."""
    if why_not := asyncio.run(local_sandbox.probe_isolation(request.param)):
        pytest.skip(f"isolation mode {request.param} does not work here: {why_not}")
    monkeypatch.setenv(local_sandbox.ISOLATION_ENV, request.param)
    return request.param
