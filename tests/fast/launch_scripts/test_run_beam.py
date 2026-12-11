import sys

import pytest
from tests.ci.ci_register import register_cpu_ci
from tests.fast.launch_scripts.model_args_harness import expand_model_args
from tests.fast.launch_scripts.py_harness import (
    REPO_ROOT,
    call_entrypoint,
    freeze_environment,
    import_launch_script,
    install_command_recorder,
)

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=[])

BeamConfig = pytest.importorskip("sglang.srt.configs.beam").BeamConfig


@pytest.mark.parametrize(
    "script, overrides",
    [
        ("scripts/run_beam.py", {}),
        ("scripts/run_beam.py", {"colocate": True}),
        ("scripts/run_beam.py", {"use_rollout_routing_replay": True}),
        ("scripts/run_beam_lora.py", {}),
    ],
    ids=["full", "colocate", "routing-replay", "lora"],
)
def test_recipe_passes_argument_validation(monkeypatch, tmp_path, script, overrides):
    """A flag main or SGLang renamed or removed would otherwise only fail on the cluster."""
    from miles.utils.arguments import parse_args
    from miles.utils.lora import arguments as lora_arguments

    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    monkeypatch.setattr("megatron.training.arguments.get_device_arch_version", lambda: 9)
    # Megatron-Bridge resolves the LoRA targets, and CPU CI cannot import it (no Transformer Engine)
    targets = ["model.layers.*.self_attn.q_proj"]
    monkeypatch.setattr(lora_arguments, "_resolve_lora_targets", lambda args, config: targets)
    monkeypatch.setattr(
        "miles.backends.megatron_utils.lora.target_modules.check_fused_lora_selection", lambda *a, **k: None
    )
    recipe = import_launch_script(REPO_ROOT / script)
    script_args = recipe.ScriptArgs(
        run_id="test", model_dir=str(tmp_path), output_dir=str(tmp_path / "out"), **overrides
    )
    BeamConfig().save_pretrained(script_args.hf_checkpoint)
    colocate = {"colocate": script_args.colocate} if script.endswith("run_beam.py") else {}
    tokens = recipe._train_args(script_args, **colocate)
    monkeypatch.setattr(sys, "argv", ["train.py", *expand_model_args("beam"), *tokens])
    args = parse_args()
    assert args.max_seq_len == recipe.CONTEXT_LENGTH
    assert args.use_routing_replay == script_args.use_rollout_routing_replay


def test_a_new_run_refuses_an_output_dir_with_a_checkpoint(monkeypatch, tmp_path):
    """Until the new run's first save, --resume would load the checkpoint already there."""
    freeze_environment(monkeypatch)
    recording = install_command_recorder(monkeypatch)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("100")
    recipe = import_launch_script(REPO_ROOT / "scripts/run_beam.py")
    with pytest.raises(ValueError, match="holds a checkpoint"):
        call_entrypoint(recipe, "train", {"run_id": "test", "output_dir": str(tmp_path)}, sandbox=tmp_path)
    assert not recording.commands, "the launcher issued commands before refusing"
