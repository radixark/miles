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
    return import_launch_script(REPO_ROOT / "examples/experimental/beam_swe/run_beam_swe.py")


def _values(recipe, **overrides):
    tokens = recipe._train_args(recipe.ScriptArgs(run_id="test", **overrides))
    return {
        tokens[i][2:]: tokens[i + 1]
        for i in range(len(tokens) - 1)
        if tokens[i].startswith("--") and not tokens[i + 1].startswith("--")
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"lora": True},
        {"skip_evaluation": True, "eval_before_train": False},
        {"eval_before_train": False, "checkpoint_interval": 0, "save_debug_data": False},
        {"context_parallel_size": 2},
        {"use_rollout_routing_replay": True},
    ],
    ids=["full", "lora", "no-eval", "storage-minimal", "cp2", "routing-replay"],
)
def test_recipe_passes_argument_validation(monkeypatch, tmp_path, recipe, overrides):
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
    monkeypatch.setattr(sys, "argv", ["train_async.py", *expand_model_args("beam"), *recipe._train_args(script_args)])
    args = parse_args()
    assert args.max_seq_len == script_args.context_length
    # SWE keeps replay opt-in and optimizer state on the GPUs in both modes.
    assert args.use_routing_replay == overrides.get("use_rollout_routing_replay", False)
    assert not args.stream_optimizer_state_to_disk
    assert args.custom_generate_function_path.config.swe_eval_max_retries == 2


def test_lora_changes_only_the_topology_the_schedule_and_the_adapter(recipe):
    full, lora = _values(recipe), _values(recipe, lora=True)
    changed = {key: lora.get(key) for key in full.keys() | lora.keys() if full.get(key) != lora.get(key)}
    assert changed == {
        "actor-num-nodes": "2",
        "rollout-num-gpus-per-engine": "16",
        "expert-model-parallel-size": "16",
        "expert-tensor-parallel-size": "1",
        "lr": "0.0001",
        "min-lr": "1e-05",
        "lr-decay-style": "cosine",
        "lr-warmup-iters": "10",
        "lr-decay-iters": "400",
        "lora-rank": "16",
        "lora-alpha": "32",
        "lora-dropout": "0.0",
    }


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"lora": True, "num_nodes": 12}, "LoRA requires six nodes"),
        ({"lora": True, "resume": True}, "LoRA resume is not supported"),
        ({"lora": True, "context_parallel_size": 2}, "LoRA topology requires context parallel size one"),
        ({"num_nodes": 10, "trainer_nodes": 8}, "8 or 16 trainer nodes and 4 or 8 inference nodes"),
        ({"n_samples_per_prompt": 5}, "four or eight trajectories"),
        ({"num_rollout": 501}, "1–500 rollout batches"),
        ({"global_batch_size": 32}, "one global batch per rollout"),
        ({"sandbox_concurrency": 4}, "at least one trajectory group"),
        ({"skip_evaluation": True}, "Initial evaluation requires"),
        ({"skip_evaluation": True, "eval_before_train": False, "eval_prompt_data": "x.jsonl"}, "evaluation data"),
        ({"split_json": "/records/split.json"}, "explicit evaluation data"),
        ({"split_json": "/records/split.json", "eval_prompt_data": "x.jsonl"}, "explicit training data"),
        ({"context_parallel_size": 2, "attention_backend": "unfused"}, "requires flash"),
        ({"response_length": 70000}, "smaller than context length"),
    ],
)
def test_unsupported_configurations_are_refused(recipe, overrides, message):
    with pytest.raises(ValueError, match=message):
        recipe.ScriptArgs(**overrides)


def test_resume_loads_and_saves_under_the_checkpoint_dir(recipe, tmp_path):
    fresh = _values(recipe, model_dir="/models", output_dir=str(tmp_path))
    resumed = _values(recipe, model_dir="/models", output_dir=str(tmp_path), resume=True)
    assert fresh["load"] == fresh["hf-checkpoint"] == "/models/Beam-1.0-501B-A23B"
    assert resumed["load"] == fresh["save"] == resumed["save"] == str(tmp_path / "checkpoints")


def test_resume_refuses_an_output_dir_without_a_checkpoint(monkeypatch, tmp_path, recipe):
    """Without the tracker Miles would load the HF checkpoint again and start at rollout 0."""
    freeze_environment(monkeypatch)
    recording = install_command_recorder(monkeypatch)
    with pytest.raises(ValueError, match="existing Miles checkpoint"):
        call_entrypoint(recipe, "train", {"resume": True, "output_dir": str(tmp_path)}, sandbox=tmp_path)
    assert not recording.commands, "the launcher issued commands before refusing"


@pytest.mark.parametrize("lora", [False, True], ids=["tracker", "adapter"])
def test_a_new_run_refuses_an_output_dir_with_a_checkpoint(monkeypatch, tmp_path, recipe, lora):
    """Until the new run's first save, --resume would load the checkpoint already there."""
    freeze_environment(monkeypatch)
    recording = install_command_recorder(monkeypatch)
    checkpoints = tmp_path / "checkpoints"
    if lora:
        (checkpoints / "iter_0000005" / "adapter").mkdir(parents=True)
    else:
        checkpoints.mkdir()
        (checkpoints / "latest_checkpointed_iteration.txt").write_text("200")
    with pytest.raises(ValueError, match="use a new output-dir" if lora else "pass --resume"):
        call_entrypoint(recipe, "train", {"output_dir": str(tmp_path), "lora": lora}, sandbox=tmp_path)
    assert not recording.commands, "the launcher issued commands before refusing"
