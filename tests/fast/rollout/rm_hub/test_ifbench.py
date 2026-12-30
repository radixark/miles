import importlib.util
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def commands(monkeypatch):
    """Record the commands passed to subprocess.run instead of executing them."""
    recorded = []

    def fake_run(cmd, **kwargs):
        recorded.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    return recorded


@pytest.fixture
def ifbench(commands, monkeypatch):
    """A private copy of the module, whose import clones IFBench and edits sys.path and PYTHONPATH."""
    monkeypatch.setitem(sys.modules, "evaluation_lib", SimpleNamespace(InputExample=object))
    monkeypatch.setattr(sys, "path", list(sys.path))
    # Not delenv: with the variable unset it records nothing to restore, and the module's write would leak.
    monkeypatch.setenv("PYTHONPATH", "")

    spec = importlib.util.find_spec("miles.rollout.rm_hub.ifbench")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    commands.clear()
    return module


def test_dependencies_are_installed_from_the_shipped_requirements(ifbench, commands, tmp_path):
    ifbench._ensure_ifbench_dependencies(tmp_path)

    assert len(commands) == 1
    *install, requirements = commands[0]
    assert install == [sys.executable, "-m", "pip", "install", "-r"]
    assert Path(requirements).is_file()
    assert (tmp_path / ".deps_installed").exists()


def test_missing_requirements_file_is_reported(ifbench, commands, monkeypatch, caplog, tmp_path):
    missing = tmp_path / "requirements_ifbench.txt"
    monkeypatch.setattr(ifbench, "_LOCAL_IFBENCH_REQUIREMENTS", missing)

    with caplog.at_level(logging.DEBUG, logger=ifbench.logger.name):
        ifbench._ensure_ifbench_dependencies(tmp_path)

    assert commands == []
    assert not (tmp_path / ".deps_installed").exists()
    assert [r.levelno for r in caplog.records if str(missing) in r.getMessage()] == [logging.WARNING]
