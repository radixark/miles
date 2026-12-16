import sys

import pytest
from tests.ci.ci_register import register_cpu_ci
from tests.fast.launch_scripts.model_args_harness import expand_model_args
from tests.fast.launch_scripts.py_harness import REPO_ROOT, import_launch_script

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=[])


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
def test_recipe_passes_argument_validation(monkeypatch, tmp_path, overrides, expected_replay):
    """A flag main or SGLang renamed or removed would otherwise only fail on the cluster."""
    BeamConfig = pytest.importorskip("sglang.srt.configs.beam").BeamConfig
    from miles.backends.megatron_utils.lora import target_modules
    from miles.utils.arguments import parse_args

    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    monkeypatch.setattr("megatron.training.arguments.get_device_arch_version", lambda: 9)
    # The default Beam targets are already HF paths. CPU CI cannot import Megatron-Bridge.
    monkeypatch.setattr(target_modules, "normalize_lora_targets_to_hf", lambda checkpoint, targets, **kwargs: targets)
    monkeypatch.setattr(target_modules, "check_fused_lora_selection", lambda *args, **kwargs: None)
    recipe = import_launch_script(REPO_ROOT / "scripts/run_beam.py")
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
