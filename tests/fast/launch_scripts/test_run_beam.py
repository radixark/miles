import sys

import pytest
from tests.ci.ci_register import register_cpu_ci
from tests.fast.launch_scripts.model_args_harness import expand_model_args
from tests.fast.launch_scripts.py_harness import REPO_ROOT, import_launch_script

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=[])

BeamConfig = pytest.importorskip("sglang.srt.configs.beam").BeamConfig


@pytest.mark.parametrize(
    "script, overrides, world_size",
    [
        ("scripts/run_beam.py", {}, 64),
        ("scripts/run_beam.py", {"colocate": True}, 64),
        ("scripts/run_beam.py", {"use_rollout_routing_replay": True}, 64),
        ("scripts/run_beam_lora.py", {}, 16),
    ],
    ids=["full", "colocate", "routing-replay", "lora"],
)
def test_recipe_survives_argument_validation(monkeypatch, tmp_path, script, overrides, world_size):
    """A flag main renamed or removed would otherwise only fail on the cluster."""
    from miles.backends.megatron_utils.arguments import parse_args, set_default_megatron_args, validate_args
    from miles.utils.arguments import get_miles_extra_args_provider, miles_validate_args

    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    monkeypatch.setattr("megatron.training.arguments.get_device_arch_version", lambda: 9)
    BeamConfig().save_pretrained(tmp_path)
    recipe = import_launch_script(REPO_ROOT / script)
    script_args = recipe.ScriptArgs(run_id="test", model_dir=str(tmp_path), **overrides)
    colocate = {"colocate": script_args.colocate} if script.endswith("run_beam.py") else {}
    tokens = recipe._train_args(script_args, **colocate)
    monkeypatch.setattr(sys, "argv", ["train.py", *expand_model_args("beam"), *tokens])
    args = parse_args(extra_args_provider=get_miles_extra_args_provider())
    args.rank, args.world_size, args.compress_ratios = 0, world_size, None
    args = set_default_megatron_args(args)
    miles_validate_args(args)
    validate_args(args)
    assert args.max_seq_len == recipe.CONTEXT_LENGTH == args.seq_length
    assert args.use_routing_replay == script_args.use_rollout_routing_replay
