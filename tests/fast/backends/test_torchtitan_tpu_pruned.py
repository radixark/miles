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
    repo, revision = checkpoint(name)
    download = next(cmd for cmd in commands if cmd.startswith(f"hf download {repo} --revision {revision} "))
    single_file = name in ("Qwen3.5-35B-A3B", "Qwen3.5-397B-A17B")
    assert ("--exclude model.safetensors.index.json" in download) == single_file
    assert args.model.name.endswith("-single") == single_file
    if name == "Qwen3.5-397B-A17B":
        assert repo == "pb09204048/Qwen3.5-397B-A17B-4layer-128experts-TPU"
    else:
        assert repo == f"pb09204048/{name}-4layer-TPU"
    path = f"{args.model_dir}/{args.model.name}"
    if single_file:
        assert f"--local-dir {path} " in download
    assert f"--model-path {path} " in commands[-1]
    train = backend.train_args
    assert f"--hf-checkpoint {path} " in train
    assert "--num-rollout 2 " in train
    assert "--advantage-estimator grpo " in train
    assert "--rm-type deterministic_random " in train
    assert "--update-weight-transfer-mode ici " in train
    assert "--expert-model-parallel-size 4 " in train

    qwen = name.startswith("Qwen")
    expected_titan_model = "qwen3_5" if qwen else "deepseek_v3"
    assert f"--titan-model-name {expected_titan_model} " in train
    assert any("tools.fp8_cast_bf16" in cmd for cmd in commands) == (not qwen)


@pytest.fixture
def model_sizer():
    # CPU runners without the optional TorchTitan package still exercise downloads, conversion and launch arguments.
    import miles.backends.torchtitan_utils  # noqa: F401  Install torch 2.14 shims before importing TorchTitan.

    pytest.importorskip("torchtitan")
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models import deepseek_v3, qwen3_5

    from miles.backends.torchtitan_utils.config import _size_model_to_hf_config

    return _size_model_to_hf_config, {"qwen3_5": qwen3_5, "deepseek_v3": deepseek_v3}, ParallelismConfig


@pytest.mark.parametrize("name", get_args(Policy))
def test_pruned_prefix_layers_and_experts(name, model_sizer):
    size_model, packages, parallelism_cls = model_sizer
    args = PrunedArgs(model_name=name)
    qwen = name.startswith("Qwen")
    parallelism = parallelism_cls(expert_parallel_degree=4)
    text_kwargs = {"num_hidden_layers": len(CHECKPOINTS[name]["layers"])}
    if "experts" in CHECKPOINTS[name]:
        text_kwargs["num_experts" if qwen else "n_routed_experts"] = CHECKPOINTS[name]["experts"]
    hf = SimpleNamespace(
        model_type="qwen3_5_moe" if qwen else "deepseek_v3",
        get_text_config=lambda: SimpleNamespace(**text_kwargs),
    )
    model = packages[args.model.titan_model_name].build_model_config(
        args.model.titan_model_flavor,
        parallelism=parallelism,
        seq_len=8192,
        attn_backend="flex",
    )
    size_model(model, hf_config=hf, parallelism=parallelism)
    assert len(model.layers) == 4
    if qwen:
        assert len({type(layer.attention) for layer in model.layers[:3]}) == 1
        assert type(model.layers[3].attention) is not type(model.layers[0].attention)
    else:
        assert len({type(layer.feed_forward) for layer in model.layers[:3]}) == 1
        assert type(model.layers[3].feed_forward) is not type(model.layers[0].feed_forward)
    if "experts" in CHECKPOINTS[name]:
        expected = CHECKPOINTS[name]["experts"]
        moe = model.layers[3].feed_forward
        assert (
            moe.num_experts
            == moe.router.num_experts
            == moe.router.gate.out_features
            == moe.routed_experts.w13.group_size
            == moe.routed_experts.w2.group_size
            == moe.routed_experts.token_dispatcher.num_experts
            == expected
        )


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


@pytest.mark.parametrize("n_layers", [0, -1, 100, True])
def test_reject_invalid_num_hidden_layers(n_layers, model_sizer):
    size_model, packages, parallelism_cls = model_sizer
    parallelism = parallelism_cls(expert_parallel_degree=4)
    model = packages["deepseek_v3"].build_model_config(
        "671B", parallelism=parallelism, seq_len=8192, attn_backend="flex"
    )
    hf = SimpleNamespace(model_type="deepseek_v3", get_text_config=lambda: SimpleNamespace(num_hidden_layers=n_layers))
    with pytest.raises(ValueError, match="Invalid num_hidden_layers"):
        size_model(model, hf_config=hf, parallelism=parallelism)


@pytest.mark.parametrize("n_experts", [0, 8, 513, True])
def test_reject_invalid_expert_count(n_experts, model_sizer):
    size_model, packages, parallelism_cls = model_sizer
    parallelism = parallelism_cls(expert_parallel_degree=4)
    model = packages["qwen3_5"].build_model_config(
        "397B-A17B", parallelism=parallelism, seq_len=8192, attn_backend="flex"
    )
    hf = SimpleNamespace(
        model_type="qwen3_5_moe",
        get_text_config=lambda: SimpleNamespace(num_hidden_layers=4, num_experts=n_experts),
    )
    with pytest.raises(ValueError, match="Invalid expert count"):
        size_model(model, hf_config=hf, parallelism=parallelism)


def test_reject_qwen35_prefix_with_cp(model_sizer):
    size_model, packages, parallelism_cls = model_sizer
    parallelism = parallelism_cls(context_parallel_degree=2, expert_parallel_degree=4)
    model = packages["qwen3_5"].build_model_config(
        "35B-A3B", parallelism=parallelism, seq_len=8192, attn_backend="flex"
    )
    hf = SimpleNamespace(model_type="qwen3_5_moe", get_text_config=lambda: SimpleNamespace(num_hidden_layers=4))
    with pytest.raises(ValueError, match="context parallel degree 1"):
        size_model(model, hf_config=hf, parallelism=parallelism)


def test_reject_deepseek_group_incompatible_experts(model_sizer):
    size_model, packages, parallelism_cls = model_sizer
    parallelism = parallelism_cls(expert_parallel_degree=4)
    model = packages["deepseek_v3"].build_model_config(
        "671B", parallelism=parallelism, seq_len=8192, attn_backend="flex"
    )
    hf = SimpleNamespace(
        model_type="deepseek_v3",
        get_text_config=lambda: SimpleNamespace(num_hidden_layers=4, n_routed_experts=12),
    )
    with pytest.raises(ValueError, match="num_expert_groups"):
        size_model(model, hf_config=hf, parallelism=parallelism)
