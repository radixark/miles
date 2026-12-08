"""Unit tests for the Qwen3.5 TPU launcher rows (including Qwen3.5-0.8B)."""

import os

import pytest
from tests.fast.launch_scripts.py_harness import freeze_environment, import_launch_script, install_command_recorder
from tests.fast.launch_scripts.sh_harness import REPO_ROOT


def test_qwen35_0_8b_tpu_launcher_row_and_scoped_foreach(monkeypatch: pytest.MonkeyPatch):
    # serve_sglang mutates os.environ via os.environ.update(_slice_env(...)); isolate it for the test.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    freeze_environment(monkeypatch)
    recording = install_command_recorder(monkeypatch)
    launcher = import_launch_script(REPO_ROOT / "scripts/tpu/run_qwen3_5_torchtitan.py")

    args_bf16 = launcher.Qwen35ScriptArgs(model_name="Qwen3.5-0.8B")
    assert args_bf16.model.titan_model_name == "qwen3_5"
    assert args_bf16.model.titan_model_flavor == "0.8B"

    launcher.serve_sglang(args_bf16, args_bf16.model)
    sglang_bf16_cmd = recording.commands[-1]
    assert "Qwen3.5-0.8B" in sglang_bf16_cmd
    assert "SGLANG_FP8_IGNORED_LAYERS" not in sglang_bf16_cmd

    launcher.execute_train(args_bf16, args_bf16.model, launcher_file="run_qwen3_5_torchtitan.py")
    train_bf16_cmd = recording.commands[-1]
    assert "--titan-model-name qwen3_5 " in train_bf16_cmd
    assert "--titan-model-flavor 0.8B " in train_bf16_cmd
    assert "--titan-fsdp-gather-once " in train_bf16_cmd
    assert "--titan-adamw-foreach " in train_bf16_cmd
    assert "--optimizer-cpu-offload" not in train_bf16_cmd

    # On the launcher's TP4 engine, 0.8B's 16 GDN value heads yield 8 rows/rank (% 16 != 0), so FP8 excludes GDN gates.
    args_fp8 = launcher.Qwen35ScriptArgs(model_name="Qwen3.5-0.8B", rollout_fp8=True, train_fp8=True)
    launcher.serve_sglang(args_fp8, args_fp8.model)
    assert "SGLANG_FP8_IGNORED_LAYERS=in_proj_ba,in_proj_b,in_proj_a" in recording.commands[-1]
    launcher.execute_train(args_fp8, args_fp8.model, launcher_file="run_qwen3_5_torchtitan.py")
    assert "--titan-fp8-filter-fqns in_proj_a in_proj_b " in recording.commands[-1]

    # Other Qwen3.5 rows keep TorchTitan's default fused AdamW (no --titan-adamw-foreach).
    for other_model in ("Qwen3.5-4B", "Qwen3.5-27B", "Qwen3.6-35B-A3B", "Qwen3.8-27B"):
        other = launcher.Qwen35ScriptArgs(model_name=other_model)
        launcher.execute_train(other, other.model, launcher_file="run_qwen3_5_torchtitan.py")
        assert "--titan-adamw-foreach" not in recording.commands[-1]
