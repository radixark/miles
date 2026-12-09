import pytest

from tests.fast.launch_scripts.py_harness import REPO_ROOT, import_launch_script


def _values(**overrides):
    module = import_launch_script(REPO_ROOT / "scripts/run_beam_lora.py")
    tokens = module._train_args(module.ScriptArgs(run_id="test", **overrides))
    return {
        tokens[i][2:]: tokens[i + 1]
        for i in range(len(tokens) - 1)
        if tokens[i].startswith("--") and not tokens[i + 1].startswith("--")
    }


def test_lora_resume_loads_the_latest_adapter(tmp_path):
    """LoRA saves iter_*/adapter without Megatron's latest_checkpointed_iteration.txt."""
    for it in (19, 39, 100):
        (tmp_path / f"iter_{it:07d}" / "adapter").mkdir(parents=True)
    values = _values(resume=True, output_dir=str(tmp_path))
    assert values["lora-adapter-path"] == str(tmp_path / "iter_0000100" / "adapter")
    assert values["load"] == values["hf-checkpoint"]


def test_lora_resume_requires_an_adapter_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="adapter checkpoint"):
        _values(resume=True, output_dir=str(tmp_path))


def test_a_new_lora_run_refuses_an_output_dir_with_adapters(tmp_path):
    """A later --resume would load the other run's adapter whenever it is numbered higher."""
    (tmp_path / "iter_0000100" / "adapter").mkdir(parents=True)
    with pytest.raises(ValueError, match="holds adapter checkpoints"):
        _values(output_dir=str(tmp_path))
