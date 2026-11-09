"""Offline tests for the launcher: its extra arguments, its cleanup, and its model download."""

import importlib.util
import subprocess
from types import ModuleType

import pytest
from tests.fast.utils.command_recorder import record_commands

from miles.utils.external_utils.command_utils.base_backend import BaseCommandBackend

from . import EXAMPLE_DIR


@pytest.fixture
def launcher() -> ModuleType:
    spec = importlib.util.spec_from_file_location("harbor_in_process_launcher", EXAMPLE_DIR / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _train_args(launcher, monkeypatch, **overrides) -> str:
    captured = {}
    monkeypatch.setattr(BaseCommandBackend, "execute_train", lambda _self, **kwargs: captured.update(kwargs))
    monkeypatch.setattr(launcher, "preflight_task_dirs", lambda *_args: None)
    monkeypatch.setattr(launcher, "harbor_env_vars", lambda _args, **_kwargs: {})
    launcher.execute(launcher.ScriptArgs(**overrides))
    return captured["train_args"]


def test_extra_args_follow_the_launchers_own(launcher, monkeypatch):
    """train.py keeps the last value of a repeated flag, so the caller's value wins only from the end."""
    launchers_own = _train_args(launcher, monkeypatch, save_dir="/ckpt/a/")

    train_args = _train_args(launcher, monkeypatch, save_dir="/ckpt/a/", extra_args="--save /ckpt/b/ --num-rollout 2")

    assert train_args.split() == [*launchers_own.split(), "--save", "/ckpt/b/", "--num-rollout", "2"]


def test_cleanup_is_skipped_only_on_a_ray_cluster_it_did_not_start(launcher, monkeypatch):
    """Its match on "sglang" would take that cluster's own daemons with it."""
    commands = []
    monkeypatch.setattr(launcher.subprocess, "run", lambda command, **_kwargs: commands.append(command))
    monkeypatch.setattr(launcher.time, "sleep", lambda _seconds: None)

    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    launcher.cleanup()
    assert commands == []

    monkeypatch.delenv("MILES_SCRIPT_EXTERNAL_RAY")
    launcher.cleanup()
    assert commands, "cleanup no longer kills what an earlier launch left"


def _prepare_commands(launcher, monkeypatch, *, hf_checkpoint: str) -> list[str]:
    commands = record_commands(monkeypatch)
    monkeypatch.setattr(
        BaseCommandBackend,
        "convert_checkpoint",
        lambda _self, **kwargs: commands.append(f"convert {kwargs['hf_checkpoint']}"),
    )
    launcher.prepare(launcher.ScriptArgs(hf_checkpoint=hf_checkpoint))
    return commands


def test_prepare_downloads_a_model_missing_from_its_directory(launcher, monkeypatch, tmp_path):
    model_dir = str(tmp_path / "GLM-4.7-Flash")

    commands = _prepare_commands(launcher, monkeypatch, hf_checkpoint=model_dir)

    assert commands == [f"hf download zai-org/GLM-4.7-Flash --local-dir {model_dir}", f"convert {model_dir}"]


def test_prepare_resumes_a_download_that_failed(launcher, monkeypatch, tmp_path):
    """config.json arrives early in a download, so its presence must not pass for the whole model."""
    model_dir = tmp_path / "GLM-4.7-Flash"

    def fail_after_config_json(_self, cmd, **_kwargs):
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        raise subprocess.CalledProcessError(returncode=1, cmd=cmd)

    monkeypatch.setattr(BaseCommandBackend, "exec_command_cpu", fail_after_config_json)
    with pytest.raises(subprocess.CalledProcessError):
        launcher.prepare(launcher.ScriptArgs(hf_checkpoint=str(model_dir)))

    commands = _prepare_commands(launcher, monkeypatch, hf_checkpoint=str(model_dir))

    assert commands == [f"hf download zai-org/GLM-4.7-Flash --local-dir {model_dir}", f"convert {model_dir}"]


def test_prepare_leaves_a_model_that_is_there_alone(launcher, monkeypatch, tmp_path):
    """Not even a lock file beside it: the model may sit on a volume the launcher cannot write."""
    model_dir = tmp_path / "GLM-4.7-Flash"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")

    assert _prepare_commands(launcher, monkeypatch, hf_checkpoint=str(model_dir)) == [f"convert {model_dir}"]
    assert [path.name for path in tmp_path.iterdir()] == [model_dir.name], "prepare wrote beside the model"


def test_prepare_does_not_download_for_a_hub_id(launcher, monkeypatch):
    hub_id = "zai-org/GLM-4.7-Flash"

    assert _prepare_commands(launcher, monkeypatch, hf_checkpoint=hub_id) == [f"convert {hub_id}"]
