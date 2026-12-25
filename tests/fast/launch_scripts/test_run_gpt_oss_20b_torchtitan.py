import pytest

from tests.fast.launch_scripts.py_harness import (
    REPO_ROOT,
    call_entrypoint,
    freeze_environment,
    import_launch_script,
    install_command_recorder,
)


@pytest.mark.parametrize("entrypoint", ["sglang", "train"])
def test_true_on_policy_rejected_before_launch_or_download(monkeypatch, tmp_path, entrypoint):
    freeze_environment(monkeypatch)
    recording = install_command_recorder(monkeypatch)
    module = import_launch_script(REPO_ROOT / "scripts/tpu/run_gpt_oss_20b_torchtitan.py")

    with pytest.raises(ValueError, match="--true-on-policy.*TP 1.*EP 4"):
        call_entrypoint(module, entrypoint, {"true_on_policy": True}, sandbox=tmp_path)
    assert recording.commands == []
