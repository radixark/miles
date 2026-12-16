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


@pytest.fixture
def recipe():
    return import_launch_script(REPO_ROOT / "scripts/run_beam.py")


@pytest.mark.parametrize(
    "overrides, expected_replay",
    [
        ({}, False),
        ({"colocate": True}, False),
        ({"use_rollout_routing_replay": True}, True),
        ({"train_mode": "lora"}, True),
        ({"train_mode": "lora", "use_rollout_routing_replay": False}, False),
    ],
    ids=["full", "colocate", "routing-replay", "lora", "lora-no-replay"],
)
def test_recipe_passes_argument_validation(monkeypatch, tmp_path, recipe, overrides, expected_replay):
    """A flag main or SGLang renamed or removed would otherwise only fail on the cluster."""
    BeamConfig = pytest.importorskip("sglang.srt.configs.beam").BeamConfig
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
    script_args = recipe.ScriptArgs(
        run_id="test", model_dir=str(tmp_path), output_dir=str(tmp_path / "out"), **overrides
    )
    BeamConfig().save_pretrained(script_args.hf_checkpoint)
    monkeypatch.setattr(sys, "argv", ["train.py", *expand_model_args("beam"), *recipe._train_args(script_args)])
    args = parse_args()
    assert args.max_seq_len == recipe.CONTEXT_LENGTH
    assert args.use_routing_replay == expected_replay
    lora = script_args.train_mode == "lora"
    assert (args.lora_rank > 0) == lora
    assert args.raw_megatron.base_args["expert_tensor_parallel_size"] == (1 if lora else 8)
    assert args.stream_optimizer_state_to_disk == (not lora)


def test_lora_resume_loads_the_latest_adapter_on_the_frozen_base(recipe, tmp_path):
    for it in (19, 39, 100):
        (tmp_path / f"iter_{it:07d}" / "adapter").mkdir(parents=True)
    args = recipe.ScriptArgs(train_mode="lora", resume=True, output_dir=str(tmp_path))
    tokens = recipe._train_args(args)
    assert tokens[tokens.index("--load") + 1] == args.hf_checkpoint
    assert tokens[tokens.index("--lora-adapter-path") + 1] == str(tmp_path / "iter_0000100" / "adapter")


@pytest.mark.parametrize("train_mode", ["full", "lora"])
@pytest.mark.parametrize("resume", [False, True])
def test_refuses_mismatched_checkpoint_state_before_submission(monkeypatch, tmp_path, recipe, train_mode, resume):
    """Fresh runs must not pick up old state, and resumes must not restart from scratch."""
    freeze_environment(monkeypatch)
    recording = install_command_recorder(monkeypatch)
    if not resume:
        if train_mode == "lora":
            (tmp_path / "iter_0000100" / "adapter").mkdir(parents=True)
        else:
            (tmp_path / "latest_checkpointed_iteration.txt").write_text("100")
    overrides = {"train_mode": train_mode, "resume": resume, "output_dir": str(tmp_path)}
    with pytest.raises(ValueError, match="Resume requires" if resume else "holds .*checkpoint"):
        call_entrypoint(recipe, "train", overrides, sandbox=tmp_path)
    assert not recording.commands, "the launcher issued commands before refusing"


def test_colocation_requires_full_training(recipe):
    with pytest.raises(ValueError, match="--colocate requires --train-mode full"):
        recipe.ScriptArgs(train_mode="lora", colocate=True)
