"""Pruned TPU launcher commands, layer selection and CPU FP8 dequantization."""

import json
from types import SimpleNamespace
from typing import get_args

import pytest
import torch
from safetensors.torch import load_file, save_file
from scripts.tpu.pruned_checkpoints import CHECKPOINTS, checkpoint
from scripts.tpu.run_pruned_torchtitan import Policy, PrunedArgs, _prepare
from scripts.tpu.torchtitan_launch import execute_train, serve_sglang
from tools.fp8_cast_bf16 import cast_fp8_to_bf16_cpu


class _FakeBackend:
    def __init__(self) -> None:
        self.commands: list[str] = []
        self.train_args = ""

    def exec_command_cpu(self, cmd: str) -> None:
        self.commands.append(cmd)

    def hf_download_dataset(self, *args, **kwargs) -> None:
        pass

    def execute_train(self, *, train_args: str, **kwargs) -> None:
        self.train_args = train_args


@pytest.mark.parametrize("name", get_args(Policy))
def test_pruned_policy_uses_one_snapshot_for_rollout_and_training(name, monkeypatch):
    backend = _FakeBackend()
    monkeypatch.setattr(PrunedArgs, "create_backend", lambda self: backend)
    args = PrunedArgs(model_name=name, recipe="two_step")
    _prepare(args)
    serve_sglang(args, args.model)
    execute_train(args, args.model, launcher_file=__file__)
    commands = backend.commands
    assert any(f"hf download pb09204048/{name}-2layer-TPU --revision {checkpoint(name)[1]}" in cmd for cmd in commands)
    path = f"{args.model_dir}/{args.model.name}"
    assert f"--model-path {path} " in commands[-1]
    train = backend.train_args
    assert f"--hf-checkpoint {path} " in train
    assert "--num-rollout 2 " in train
    assert "--advantage-estimator grpo " in train
    assert "--rm-type deterministic_random " in train
    assert "--update-weight-transfer-mode ici " in train

    qwen = name.startswith("Qwen")
    assert ("--expert-model-parallel-size 4 " in train) == (name != "Qwen3.5-35B-A3B")
    assert any("tools.fp8_cast_bf16" in cmd for cmd in commands) == (not qwen)


@pytest.fixture
def pruned_builder():
    # CPU runners without the optional TorchTitan package still exercise downloads, conversion and launch arguments.
    pytest.importorskip("torchtitan")
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.models.pruned import build_model_config

    return build_model_config, ParallelismConfig()


@pytest.mark.parametrize("name", get_args(Policy))
def test_pruned_layer_kinds(name, pruned_builder):
    build_model_config, parallelism = pruned_builder
    args = PrunedArgs(model_name=name)
    qwen = name.startswith("Qwen")
    if name != "Qwen3.5-35B-A3B":
        parallelism.expert_parallel_degree = 4
    hf = SimpleNamespace(
        model_type="qwen3_5_moe" if qwen else "deepseek_v3",
        miles_source_layer_ids=CHECKPOINTS[name]["layers"],
        get_text_config=lambda: SimpleNamespace(num_hidden_layers=2),
    )
    model = build_model_config(
        args.model.titan_model_flavor,
        hf_config=hf,
        parallelism=parallelism,
        seq_len=8192,
        attn_backend="flex",
    )
    first, second = model.layers
    if qwen:
        assert type(first.attention) is not type(second.attention)
    else:
        assert type(first.feed_forward) is not type(second.feed_forward)


def test_deepseek_block_scales_can_live_in_another_shard(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    config = {
        "model_type": "deepseek_v3",
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
    }
    (src / "config.json").write_text(json.dumps(config))
    for name in ("tokenizer_config.json", "tokenizer.json", "generation_config.json"):
        (src / name).write_text("{}")
    key = "model.layers.1.mlp.experts.0.up_proj.weight"
    a, b = "a.safetensors", "b.safetensors"
    weight = torch.ones(129, 2).to(torch.float8_e4m3fn)
    save_file({key: weight}, src / a)
    save_file({f"{key}_scale_inv": torch.tensor([[2.0], [3.0]])}, src / b)
    index = "model.safetensors.index.json"
    (src / index).write_text(json.dumps({"weight_map": {key: a, f"{key}_scale_inv": b}}))
    cast_fp8_to_bf16_cpu(src, dst, strip_quant_config=True, strip_auto_map=True)
    cast_fp8_to_bf16_cpu(src, dst, strip_quant_config=True, strip_auto_map=True)
    result = load_file(dst / a)[key]
    assert result.dtype == torch.bfloat16
    assert torch.all(result[:128] == 2) and torch.all(result[128:] == 3)
    assert json.loads((dst / index).read_text())["weight_map"] == {key: a}
    assert "quantization_config" not in json.loads((dst / "config.json").read_text())


@pytest.mark.parametrize("ids", [[], [3, 0], [0, 0], [0, -1], [0, 100], [0], [0, True]])
def test_reject_invalid_source_layers(ids, pruned_builder):
    build_model_config, parallelism = pruned_builder
    hf = SimpleNamespace(
        model_type="deepseek_v3",
        miles_source_layer_ids=ids,
        get_text_config=lambda: SimpleNamespace(num_hidden_layers=2),
    )
    with pytest.raises(ValueError, match="Invalid source layer IDs"):
        build_model_config("671B", hf_config=hf, parallelism=parallelism, seq_len=8192, attn_backend="flex")
