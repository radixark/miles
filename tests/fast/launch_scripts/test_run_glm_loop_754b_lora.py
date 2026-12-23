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
_FP8 = "/root/models/GLM-5.4"


def _commands(monkeypatch, tmp_path, entrypoint, overrides):
    freeze_environment(monkeypatch, hardware="H200")
    recording = install_command_recorder(monkeypatch)
    call_entrypoint(import_launch_script(_SCRIPT), entrypoint, overrides, sandbox=tmp_path)
    return recording.commands


def test_the_bf16_train_base_gives_the_trainer_the_cast_checkpoint(monkeypatch, tmp_path):
    train = _commands(monkeypatch, tmp_path, "train", {})[-1]

    assert f"--hf-checkpoint {_FP8} " in train
    assert f"--titan-train-hf-checkpoint {_FP8}-bf16 " in train


def test_the_torchtitan_trainer_splits_the_sequence_over_two_gpus(monkeypatch, tmp_path):
    train = _commands(monkeypatch, tmp_path, "train", {})[-1]

    assert "--context-parallel-size 2 " in train


def test_the_fp8_train_base_gives_the_trainer_the_engines_checkpoint(monkeypatch, tmp_path):
    train = _commands(monkeypatch, tmp_path, "train", {"train_base": "fp8"})[-1]

    assert f"--hf-checkpoint {_FP8} " in train
    assert "--titan-train-hf-checkpoint" not in train
    # the trainer cannot export an FP8 base, so the sync must stay adapter-only
    assert "--lora-base-cpu-backup " in train


def test_prepare_casts_to_bf16_only_for_the_bf16_train_base(monkeypatch, tmp_path):
    # the cast takes a lock file beside its output, so the model directory must be writable
    models = {"model_dir": str(tmp_path)}
    bf16 = "\n".join(_commands(monkeypatch, tmp_path, "prepare", models))
    fp8 = "\n".join(_commands(monkeypatch, tmp_path, "prepare", {**models, "train_base": "fp8"}))

    assert "fp8_cast_bf16.py" in bf16
    assert "fp8_cast_bf16.py" not in fp8


def test_prepare_completes_the_cast_with_the_files_the_engines_read(monkeypatch, tmp_path):
    source, cast = tmp_path / "GLM-5.4", tmp_path / "GLM-5.4-bf16"
    source.mkdir()
    cast.mkdir()
    served = {"chat_template.jinja", "generation_config.json", "processor_config.json"}
    for name in served | {"config.json", "model.safetensors.index.json", "model-00001.safetensors"}:
        (source / name).write_text("source")
    (cast / "config.json").write_text("cast")

    commands = _commands(monkeypatch, tmp_path, "prepare", {"model_dir": str(tmp_path)})
    (copy,) = [command for command in commands if str(cast) in command and "-exec cp" in command]
    subprocess.run(copy, shell=True, check=True)

    assert {path.name for path in cast.iterdir()} == served | {"config.json"}
    assert (cast / "config.json").read_text() == "cast"


def test_prepare_makes_the_fp8_checkpoint_from_the_bf16_release_before_the_cast(monkeypatch, tmp_path):
    fp8, release = tmp_path / "GLM-5.4", tmp_path / "release"
    commands = _commands(monkeypatch, tmp_path, "prepare", {"model_dir": str(tmp_path), "bf16_source": str(release)})

    (convert,) = [i for i, command in enumerate(commands) if "convert_hf_to_fp8.py" in command]
    (cast,) = [i for i, command in enumerate(commands) if "fp8_cast_bf16.py" in command]
    assert convert < cast
    assert f"--model-dir {release} --save-dir {fp8} --block-size 128 128 " in commands[convert]
    assert f"--input-fp8-hf-path {fp8} " in commands[cast]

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
    downloaded = tmp_path / "GLM-5.4" / "config.json"
    downloaded.parent.mkdir()
    downloaded.write_text("{}")

    with pytest.raises(AssertionError, match="is not a finished conversion"):
        _commands(monkeypatch, tmp_path, "prepare", {"model_dir": str(tmp_path), "bf16_source": "/release"})
    assert downloaded.exists()


def test_the_fp8_train_base_is_refused_for_a_bf16_checkpoint(monkeypatch, tmp_path):
    with pytest.raises(AssertionError, match="needs an FP8 checkpoint"):
        _commands(
            monkeypatch,
            tmp_path,
            "train",
            {"train_base": "fp8", "model_name": "GLM-5.4-15layer-16experts-bf16"},
        )


@pytest.mark.parametrize(
    "model_name, layers",
    [("GLM-5.4", 106), ("GLM-5.4-15layer-16experts-bf16", 19)],
)
def test_the_megatron_backend_builds_miles_spec_from_the_bf16_checkpoint(monkeypatch, tmp_path, model_name, layers):
    train = _commands(monkeypatch, tmp_path, "train", {"train_backend": "megatron", "model_name": model_name})[-1]

    assert "--spec miles_plugins.models.glm_loop.glm_loop get_glm_loop_spec " in train
    # one Megatron layer per effective slot: the loop layers run twice
    assert f"--num-layers {layers} " in train
    train_checkpoint = f"/root/models/{model_name}" + ("" if model_name.endswith("-bf16") else "-bf16")
    assert f"--ref-load {train_checkpoint} " in train
    assert "--titan" not in train and "--train-backend torchtitan" not in train


def test_the_fp8_train_base_is_refused_on_megatron(monkeypatch, tmp_path):
    with pytest.raises(AssertionError, match="needs --train-backend torchtitan"):
        _commands(monkeypatch, tmp_path, "train", {"train_base": "fp8", "train_backend": "megatron"})


def test_the_megatron_backend_takes_miles_spec_with_the_allgather_cp_layout(monkeypatch, tmp_path):
    train = _commands(monkeypatch, tmp_path, "train", {"train_backend": "megatron"})[-1]

    assert "--megatron-to-hf-mode" not in train
    assert "--allgather-cp " in train


@pytest.mark.parametrize(
    "model_name, layers",
    [("GLM-5.4", 106), ("GLM-5.4-15layer-16experts-bf16", 19)],
)
def test_the_bridge_builds_from_the_engines_checkpoint(monkeypatch, tmp_path, model_name, layers):
    overrides = {"train_backend": "megatron", "megatron_to_hf_mode": "bridge", "model_name": model_name}
    train = _commands(monkeypatch, tmp_path, "train", overrides)[-1]

    assert f"--hf-checkpoint /root/models/{model_name} --megatron-to-hf-mode bridge " in train
    assert "--ref-load" not in train
    # miles checks the effective-slot count against the engines' config; the bridge builds the physical layers
    assert f"--num-layers {layers} " in train
    assert "--allgather-cp" not in train
    assert "--recompute-method uniform " in train
    assert "--target-modules model.language_model.layers.*.self_attn.q_a_proj," in train


def test_the_bridge_is_refused_on_torchtitan(monkeypatch, tmp_path):
    with pytest.raises(AssertionError, match="needs --train-backend megatron"):
        _commands(monkeypatch, tmp_path, "train", {"megatron_to_hf_mode": "bridge"})


@pytest.mark.parametrize("backend", ["torchtitan", "raw", "bridge"])
def test_the_bf16_engine_base_serves_the_cast_from_one_engine_over_every_gpu(monkeypatch, tmp_path, backend):
    trainer = {} if backend == "torchtitan" else {"train_backend": "megatron", "megatron_to_hf_mode": backend}
    train = _commands(monkeypatch, tmp_path, "train", {"engine_base": "bf16", **trainer})[-1]

    assert f"--hf-checkpoint {_FP8}-bf16 " in train
    assert f"{_FP8} " not in train
    for flag in ("--rollout-num-gpus-per-engine", "--sglang-attn-dp-size", "--sglang-ep-size"):
        assert f"{flag} 32 " in train
    assert "fp8_cast_bf16.py" in "\n".join(
        _commands(monkeypatch, tmp_path, "prepare", {"engine_base": "bf16", "model_dir": str(tmp_path), **trainer})
    )


def test_the_fp8_train_base_is_refused_beside_a_bf16_engine_base(monkeypatch, tmp_path):
    with pytest.raises(AssertionError, match="needs --engine-base fp8"):
        _commands(monkeypatch, tmp_path, "train", {"train_base": "fp8", "engine_base": "bf16"})


def test_megatron_takes_the_rope_base_of_the_checkpoint(monkeypatch, tmp_path):
    train = _commands(monkeypatch, tmp_path, "train", {"train_backend": "megatron"})[-1]

    assert "--rotary-base 8000000 " in train


def test_score_centering_replaces_the_policy_loss(monkeypatch, tmp_path):
    grpo = _commands(monkeypatch, tmp_path, "train", {})[-1]
    centered = _commands(monkeypatch, tmp_path, "train", {"loss_type": "score_centering"})[-1]

    assert "--loss-type" not in grpo and "--rollout-top-logprobs-num" not in grpo
    assert "--loss-type score_centering --score-centering-is tis --rollout-top-logprobs-num 128 " in centered
    # the centering term needs the rollout's untruncated distribution
    assert "--rollout-top-p 1.0 --rollout-top-k -1 " in centered


def test_routed_expert_adapters_are_an_opt_in_of_torchtitan(monkeypatch, tmp_path):
    default = _commands(monkeypatch, tmp_path, "train", {})[-1]
    routed = _commands(monkeypatch, tmp_path, "train", {"lora_routed_experts": True})[-1]

    assert ".mlp.experts." not in default
    assert ".mlp.experts.gate_up_proj,model.language_model.layers.*.mlp.experts.down_proj " in routed
    with pytest.raises(AssertionError, match="needs --train-backend torchtitan"):
        _commands(monkeypatch, tmp_path, "train", {"lora_routed_experts": True, "train_backend": "megatron"})
