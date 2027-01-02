import shlex

import pytest
from examples.geo3k_vlm.multi_turn import run_geo3k_qwen4_multi_turn as launcher
from tests.fast.utils.command_recorder import record_commands


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"num_nodes": 2}, "one node"),
        ({"num_gpus_per_node": 4}, "one node"),
        ({"num_rollout": 0}, "--num-rollout"),
        ({"max_turns": 0}, "--max-turns"),
        ({"rollout_batch_size": 0}, "--rollout-batch-size"),
        ({"n_samples_per_prompt": 1}, "--n-samples-per-prompt"),
        ({"rollout_batch_size": 3}, "divisible by 8"),
    ],
)
def test_invalid_recipe(overrides, error):
    with pytest.raises(ValueError, match=error):
        launcher.ScriptArgs(**overrides)


def test_prepare_reuses_converted_checkpoint(monkeypatch, tmp_path):
    commands = record_commands(monkeypatch)
    args = launcher.ScriptArgs(model_dir=str(tmp_path))
    launcher.prepare(args)
    checkpoint = tmp_path / f"{launcher.MODEL_NAME}_torch_dist"
    # The backend writes a real lock and conversion stamp even when commands are recorded.
    assert checkpoint.with_suffix(".lock").exists()
    assert any("convert_hf_to_torch_dist.py" in command for command in commands)
    (checkpoint / "latest_checkpointed_iteration.txt").write_text("release")
    commands.clear()
    launcher.prepare(args)
    assert not any("convert_hf_to_torch_dist.py" in command for command in commands)


def test_dry_run_uses_cli_overrides_without_starting_workers(monkeypatch, capsys):
    commands = record_commands(monkeypatch)
    launcher.main(dry_run=True, num_rollout=2, rollout_batch_size=2, n_samples_per_prompt=4, max_turns=1)
    assert not commands
    argv = shlex.split(capsys.readouterr().out.splitlines()[-1])
    assert argv[argv.index("--num-rollout") + 1] == "2"
    assert argv[argv.index("--rollout-batch-size") + 1] == "2"
    assert argv[argv.index("--max-turns") + 1] == "1"
