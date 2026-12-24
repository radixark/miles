import json
import subprocess

import pytest

from tests.fast.launch_scripts.py_harness import (
    REPO_ROOT,
    call_entrypoint,
    freeze_environment,
    import_launch_script,
    install_command_recorder,
)

_SCRIPT = REPO_ROOT / "scripts/run_glm_loop_754b_lora.py"
_BF16 = "/root/models/GLM-5.4-BF16"
_FP8 = "/root/models/GLM-5.4-FP8"
_TITAN = {"train_backend": "torchtitan"}
_W8A16 = {**_TITAN, "engine_base": "fp8", "train_base": "fp8"}
_TRAINERS = [_TITAN, {}, {"megatron_to_hf_mode": "bridge"}]


def _commands(monkeypatch, tmp_path, entrypoint, overrides):
    freeze_environment(monkeypatch, hardware="H200")
    recording = install_command_recorder(monkeypatch)
    call_entrypoint(import_launch_script(_SCRIPT), entrypoint, overrides, sandbox=tmp_path)
    return recording.commands


@pytest.mark.parametrize("trainer", _TRAINERS)
def test_the_engines_and_the_trainer_load_the_bf16_release_by_default(monkeypatch, tmp_path, trainer):
    train = _commands(monkeypatch, tmp_path, "train", trainer)[-1]

    assert f"--hf-checkpoint {_BF16} " in train
    assert "GLM-5.4-FP8" not in train
    assert "--titan-train-hf-checkpoint" not in train
    for flag in ("--rollout-num-gpus-per-engine", "--sglang-attn-dp-size", "--sglang-ep-size"):
        assert f"{flag} 32 " in train


def test_fp8_engines_leave_a_bf16_trainer_the_cast_of_their_checkpoint(monkeypatch, tmp_path):
    titan = _commands(monkeypatch, tmp_path, "train", {**_TITAN, "engine_base": "fp8"})[-1]
    megatron = _commands(monkeypatch, tmp_path, "train", {"engine_base": "fp8"})[-1]

    assert f"--hf-checkpoint {_FP8} --titan-train-hf-checkpoint {_FP8}-bf16 " in titan
    assert f"--hf-checkpoint {_FP8} --ref-load {_FP8}-bf16 " in megatron
    for flag in ("--rollout-num-gpus-per-engine", "--sglang-attn-dp-size", "--sglang-ep-size"):
        assert f"{flag} 16 " in megatron


def test_the_torchtitan_trainer_splits_the_sequence_over_two_gpus(monkeypatch, tmp_path):
    train = _commands(monkeypatch, tmp_path, "train", _TITAN)[-1]

    assert "--context-parallel-size 2 " in train


def test_the_fp8_train_base_gives_the_trainer_the_engines_checkpoint(monkeypatch, tmp_path):
    train = _commands(monkeypatch, tmp_path, "train", _W8A16)[-1]

    assert f"--hf-checkpoint {_FP8} " in train
    assert "--titan-train-hf-checkpoint" not in train
    # the trainer cannot export an FP8 base, so the sync must stay adapter-only
    assert "--lora-base-cpu-backup " in train


@pytest.mark.parametrize("trainer", _TRAINERS)
def test_prepare_converts_nothing_for_bf16_rollout(monkeypatch, tmp_path, trainer):
    commands = "\n".join(_commands(monkeypatch, tmp_path, "prepare", {"model_dir": str(tmp_path), **trainer}))

    assert "hf download" in commands
    assert "convert_hf_to_fp8.py" not in commands and "fp8_cast_bf16.py" not in commands


def test_prepare_casts_the_fp8_checkpoint_only_for_a_bf16_trainer(monkeypatch, tmp_path):
    # a finished conversion leaves a marker beside its output, so each case has its own writable model directory
    cases = {"cast": {"engine_base": "fp8"}, "w8a16": _W8A16}
    cast, w8a16 = (
        "\n".join(_commands(monkeypatch, tmp_path, "prepare", {"model_dir": str(tmp_path / name), **overrides}))
        for name, overrides in cases.items()
    )

    assert "fp8_cast_bf16.py" in cast
    assert "convert_hf_to_fp8.py" in w8a16 and "fp8_cast_bf16.py" not in w8a16


def test_prepare_converts_the_fp8_checkpoint_from_the_bf16_release_before_the_cast(monkeypatch, tmp_path):
    fp8, release = tmp_path / "GLM-5.4-FP8", tmp_path / "GLM-5.4-BF16"
    commands = _commands(monkeypatch, tmp_path, "prepare", {"model_dir": str(tmp_path), "engine_base": "fp8"})

    (convert,) = [i for i, command in enumerate(commands) if "convert_hf_to_fp8.py" in command]
    (cast,) = [i for i, command in enumerate(commands) if "fp8_cast_bf16.py" in command]
    assert convert < cast
    assert f"--model-dir {release} --save-dir {fp8} --block-size 128 128 " in commands[convert]
    assert f"--input-fp8-hf-path {fp8} --output-bf16-hf-path {fp8}-bf16 " in commands[cast]

    # the engines must not take the fp32 scales for power-of-two ones, nor quantize the vision tower
    fp8.mkdir(exist_ok=True)
    written = {"quant_method": "fp8", "scale_fmt": "ue8m0", "modules_to_not_convert": ["lm_head"]}
    (fp8 / "config.json").write_text(json.dumps({"quantization_config": written}))
    (edit,) = [command for command in commands[convert:cast] if "config.json" in command]
    subprocess.run(edit, shell=True, check=True)
    assert json.loads((fp8 / "config.json").read_text())["quantization_config"] == {
        "quant_method": "fp8",
        "modules_to_not_convert": ["lm_head", "visual"],
    }


def test_prepare_does_not_overwrite_a_downloaded_checkpoint(monkeypatch, tmp_path):
    downloaded = tmp_path / "GLM-5.4-FP8" / "config.json"
    downloaded.parent.mkdir()
    downloaded.write_text("{}")

    with pytest.raises(AssertionError, match="is not a finished conversion"):
        _commands(monkeypatch, tmp_path, "prepare", {"model_dir": str(tmp_path), "engine_base": "fp8"})
    assert downloaded.exists()


def test_fp8_rollout_is_refused_for_a_bf16_only_model(monkeypatch, tmp_path):
    with pytest.raises(AssertionError, match="needs an FP8 checkpoint"):
        _commands(
            monkeypatch,
            tmp_path,
            "train",
            {"engine_base": "fp8", "model_name": "GLM-5.4-15layer-16experts-bf16"},
        )


@pytest.mark.parametrize(
    "model_name, layers",
    [("GLM-5.4", 106), ("GLM-5.4-15layer-16experts-bf16", 19)],
)
def test_the_megatron_backend_builds_miles_spec_from_the_bf16_checkpoint(monkeypatch, tmp_path, model_name, layers):
    train = _commands(monkeypatch, tmp_path, "train", {"model_name": model_name})[-1]

    assert "--spec miles_plugins.models.glm_loop.glm_loop get_glm_loop_spec " in train
    # one Megatron layer per effective slot: the loop layers run twice
    assert f"--num-layers {layers} " in train
    checkpoint = _BF16 if model_name == "GLM-5.4" else f"/root/models/{model_name}"
    assert f"--hf-checkpoint {checkpoint} --ref-load {checkpoint} " in train
    assert "--titan" not in train and "--train-backend torchtitan" not in train


def test_the_fp8_train_base_is_refused_on_megatron(monkeypatch, tmp_path):
    with pytest.raises(AssertionError, match="needs --train-backend torchtitan"):
        _commands(monkeypatch, tmp_path, "train", {**_W8A16, "train_backend": "megatron"})


def test_the_megatron_backend_takes_miles_spec_with_the_allgather_cp_layout(monkeypatch, tmp_path):
    train = _commands(monkeypatch, tmp_path, "train", {})[-1]

    assert "--megatron-to-hf-mode" not in train
    assert "--allgather-cp " in train


@pytest.mark.parametrize(
    "model_name, layers",
    [("GLM-5.4", 106), ("GLM-5.4-15layer-16experts-bf16", 19)],
)
def test_the_bridge_builds_from_the_engines_checkpoint(monkeypatch, tmp_path, model_name, layers):
    overrides = {"megatron_to_hf_mode": "bridge", "model_name": model_name}
    train = _commands(monkeypatch, tmp_path, "train", overrides)[-1]

    checkpoint = _BF16 if model_name == "GLM-5.4" else f"/root/models/{model_name}"
    assert f"--hf-checkpoint {checkpoint} --megatron-to-hf-mode bridge " in train
    assert "--ref-load" not in train
    # miles checks the effective-slot count against the engines' config; the bridge builds the physical layers
    assert f"--num-layers {layers} " in train
    assert "--allgather-cp" not in train
    assert "--recompute-method uniform " in train
    assert "--target-modules model.language_model.layers.*.self_attn.q_a_proj," in train


def test_the_bridge_is_refused_on_torchtitan(monkeypatch, tmp_path):
    with pytest.raises(AssertionError, match="needs --train-backend megatron"):
        _commands(monkeypatch, tmp_path, "train", {**_TITAN, "megatron_to_hf_mode": "bridge"})


def test_the_fp8_train_base_is_refused_beside_a_bf16_engine_base(monkeypatch, tmp_path):
    with pytest.raises(AssertionError, match="needs --engine-base fp8"):
        _commands(monkeypatch, tmp_path, "train", {**_W8A16, "engine_base": "bf16"})


def test_megatron_takes_the_rope_base_of_the_checkpoint(monkeypatch, tmp_path):
    train = _commands(monkeypatch, tmp_path, "train", {})[-1]

    assert "--rotary-base 8000000 " in train


def test_score_centering_replaces_the_policy_loss(monkeypatch, tmp_path):
    grpo = _commands(monkeypatch, tmp_path, "train", {})[-1]
    centered = _commands(monkeypatch, tmp_path, "train", {"loss_type": "score_centering"})[-1]

    assert "--loss-type" not in grpo and "--rollout-top-logprobs-num" not in grpo
    assert "--loss-type score_centering --score-centering-is tis --rollout-top-logprobs-num 128 " in centered
    # the centering term needs the rollout's untruncated distribution
    assert "--rollout-top-p 1.0 --rollout-top-k -1 " in centered


def test_routed_expert_adapters_are_an_opt_in_of_torchtitan(monkeypatch, tmp_path):
    default = _commands(monkeypatch, tmp_path, "train", _TITAN)[-1]
    routed = _commands(monkeypatch, tmp_path, "train", {**_TITAN, "lora_routed_experts": True})[-1]

    assert ".mlp.experts." not in default
    assert ".mlp.experts.gate_up_proj,model.language_model.layers.*.mlp.experts.down_proj " in routed
    with pytest.raises(AssertionError, match="needs --train-backend torchtitan"):
        _commands(monkeypatch, tmp_path, "train", {"lora_routed_experts": True})
