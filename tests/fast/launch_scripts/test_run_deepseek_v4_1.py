import pytest

from tests.fast.launch_scripts.py_harness import (
    REPO_ROOT,
    call_entrypoint,
    freeze_environment,
    import_launch_script,
    install_command_recorder,
)


def test_flash_1214_uses_the_prepared_checkpoint_for_both_hf_loads(monkeypatch, tmp_path):
    freeze_environment(monkeypatch)
    recording = install_command_recorder(monkeypatch)
    launcher = import_launch_script(REPO_ROOT / "scripts/run_deepseek_v4_1.py")
    args = {
        "model_name": "DeepSeek-V4.1-Flash-1214",
        "model_dir": str(tmp_path),
        "load_from_hf": True,
    }
    for overrides, expected in [
        ({}, tmp_path / "DeepSeek-V4.1-Flash-1214-bf16"),
        ({"hf_checkpoint": "custom-bf16"}, "custom-bf16"),
    ]:
        call_entrypoint(launcher, "train", args | overrides, sandbox=tmp_path)
        command = recording.commands[-1]
        assert f"--hf-checkpoint {expected} " in command
        assert f"--ref-load {expected} " in command


def test_default_release_still_requires_a_prepared_checkpoint(monkeypatch, tmp_path):
    freeze_environment(monkeypatch)
    install_command_recorder(monkeypatch)
    launcher = import_launch_script(REPO_ROOT / "scripts/run_deepseek_v4_1.py")
    with pytest.raises(ValueError, match="--hf-checkpoint"):
        call_entrypoint(launcher, "train", {}, sandbox=tmp_path)
