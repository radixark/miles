import shlex
from pathlib import Path

import pytest
from tests.fast.launch_scripts.py_harness import (
    REPO_ROOT,
    call_entrypoint,
    freeze_environment,
    import_launch_script,
    install_command_recorder,
)

_DENSE = "scripts/tpu/run_qwen3_4b_torchtitan.py"


def _sglang_tokens(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **overrides) -> list[str]:
    freeze_environment(monkeypatch)
    recording = install_command_recorder(monkeypatch)
    call_entrypoint(import_launch_script(REPO_ROOT / _DENSE), "sglang", overrides, sandbox=tmp_path)
    (command,) = recording.commands
    return shlex.split(command)


def _flag(tokens: list[str], flag: str) -> str:
    return tokens[tokens.index(flag) + 1]


class TestRunningRequests:
    @pytest.mark.parametrize(
        ("recipe", "samples_per_step"), [("two_step", "32"), ("smoke", "32"), ("bench", "128"), ("full", "128")]
    )
    def test_the_cap_is_the_recipes_samples_per_rollout_step(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, recipe: str, samples_per_step: str
    ) -> None:
        """Every sample of a step decodes at once; the compile bucket matches, so no step hits a second bucket."""
        tokens = _sglang_tokens(monkeypatch, tmp_path, recipe=recipe)
        assert _flag(tokens, "--max-running-requests") == samples_per_step
        assert _flag(tokens, "--torch-compile-max-bs") == samples_per_step

    @pytest.mark.parametrize(
        ("extra_args", "samples_per_step"),
        [
            ("--rollout-batch-size 64", "512"),
            ("--n-samples-per-prompt=16", "256"),
            ("--rollout-batch-size 2 --n-samples-per-prompt 4 --rollout-batch-size 8", "32"),
        ],
    )
    def test_extra_args_batch_overrides_size_the_cap(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, extra_args: str, samples_per_step: str
    ) -> None:
        """train.py's argparse takes the last value of a flag; the cap follows the same batch the trainer sends."""
        tokens = _sglang_tokens(monkeypatch, tmp_path, recipe="full", extra_args=extra_args)
        assert _flag(tokens, "--max-running-requests") == samples_per_step
        assert _flag(tokens, "--torch-compile-max-bs") == samples_per_step

    def test_the_sglang_command_logs_its_cap(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _sglang_tokens(monkeypatch, tmp_path, recipe="smoke")
        assert (
            "sglang: engine running-request cap 32 (samples per rollout step; recipe smoke" in capsys.readouterr().out
        )

    def test_a_caller_can_size_the_cap(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        tokens = _sglang_tokens(monkeypatch, tmp_path, recipe="smoke", engine_max_running_requests=512)
        assert _flag(tokens, "--max-running-requests") == "512"
        assert _flag(tokens, "--torch-compile-max-bs") == "512"

    def test_a_negative_cap_is_refused(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="--engine-max-running-requests -1 must be 0 or positive"):
            _sglang_tokens(monkeypatch, tmp_path, engine_max_running_requests=-1)

    def test_the_train_command_logs_its_samples_per_step(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The train side prints the count the sglang command's cap should cover, so a mismatch shows in the logs."""
        freeze_environment(monkeypatch)
        install_command_recorder(monkeypatch)
        overrides = {"recipe": "smoke", "extra_args": "--rollout-batch-size 16"}
        call_entrypoint(import_launch_script(REPO_ROOT / _DENSE), "train", overrides, sandbox=tmp_path)
        assert "train: 64 samples per rollout step (recipe smoke)" in capsys.readouterr().out
