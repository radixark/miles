import json
import os
from dataclasses import replace
from types import SimpleNamespace
from typing import get_args
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import load_file, save_file
from scripts.tpu.prepare_deepseek_bf16 import prepare
from scripts.tpu.pruned_checkpoints import CHECKPOINTS, checkpoint
from scripts.tpu.run_pruned_torchtitan import Policy, PrunedArgs, _prepare
from scripts.tpu.torchtitan_launch import execute_train, serve_sglang

_NO_TRAINER_EP = {"gemma-4-31B-it", "gemma-4-26B-A4B-it", "Qwen4-35B-A3B"}


@pytest.mark.parametrize("recipe,steps", [("two_step", 2), ("smoke", 3)])
@pytest.mark.parametrize("name", get_args(Policy))
def test_pruned_policy_uses_one_snapshot_for_rollout_and_training(name, recipe, steps, monkeypatch):
    backend = MagicMock()
    monkeypatch.setattr(PrunedArgs, "create_backend", lambda self: backend)
    args = PrunedArgs(model_name=name, recipe=recipe)
    _prepare(args)
    serve_sglang(args, args.model)
    execute_train(args, args.model, launcher_file=__file__)
    commands = [call.args[0] for call in backend.exec_command_cpu.call_args_list]
    repo, revision = checkpoint(name)
    download = next(cmd for cmd in commands if cmd.startswith(f"hf download {repo} --revision {revision} "))
    single_file = name in ("Qwen3.5-35B-A3B", "Qwen3.5-397B-A17B")
    assert ("--exclude model.safetensors.index.json" in download) == single_file
    assert args.model.name.endswith("-single") == single_file
    if name == "Qwen3.5-397B-A17B":
        assert repo == "pb09204048/Qwen3.5-397B-A17B-4layer-128experts-TPU"
    elif name in ("DeepSeek-R1-0528", "DeepSeek-V3.1"):
        assert repo == f"pb09204048/{name}-4layer-BF16-TPU"
    elif name.startswith("Qwen3.5-"):
        assert repo == f"pb09204048/{name}-4layer-TPU"
    else:
        assert repo == f"pb09204048/{name}-{len(CHECKPOINTS[name]['layers'])}layer-TPU"
    path = f"{args.model_dir}/{args.model.name}"
    if single_file:
        assert f"--local-dir {path} " in download
    assert f"--model-path {path} " in commands[-1]
    assert "--tp-size 4 --base-gpu-id 4 " in commands[-1]
    assert "SGLANG_TPU_SHARED_SLICE=4,8,localhost:30108 " in commands[-1]
    train = backend.execute_train.call_args.kwargs["train_args"]
    assert f"--hf-checkpoint {path} " in train
    assert f"--num-rollout {steps} " in train
    if name.startswith("Qwen3.5-"):
        assert "--titan-model-name qwen3_5 " in train
    elif name in ("DeepSeek-R1-0528", "DeepSeek-V3.1"):
        assert "--titan-model-name deepseek_v3 " in train
    assert "--advantage-estimator grpo " in train
    assert "--rm-type deterministic_random " in train
    assert "--update-weight-transfer-mode ici " in train

    assert "--rollout-external-engine-discovery-timeout" not in train
    assert ("--expert-model-parallel-size 4 " in train) == (name not in _NO_TRAINER_EP)
    assert any("prepare_deepseek_bf16" in cmd for cmd in commands) == name.startswith(("DeepSeek-V4", "Kimi-", "GLM-"))
    assert ("--enable-return-routed-experts" in commands[-1].split()) == (name != "gemma-4-31B-it")
    assert ("--use-rollout-routing-replay" in train.split()) == (name != "gemma-4-31B-it")
    assert ("--sglang-ep-size 4 " in train) == (name != "gemma-4-31B-it")
    assert ("--ep-size 4 " in commands[-1]) == (name != "gemma-4-31B-it")
    assert commands[-1].split().count("--kv-cache-dtype") == 1
    dtype = "fp8_e4m3" if name == "GLM-5.3-Flash" else "bfloat16"
    assert f"--kv-cache-dtype {dtype} " in commands[-1]
    if name == "Kimi-K3":
        assert any("--kimi-experts 128" in cmd for cmd in commands)
        assert path.endswith("-128e")
        assert "SGLANG_TPU_K3_LIVE_KDA=1" in commands[-1]
        assert "SGLANG_TPU_ENABLE_K3_ATTN_RES_KERNEL=0" in commands[-1]
        assert "SGLANG_K3_SHARDED_MOE=0" in commands[-1]
    if name == "GLM-5.3-Flash":
        assert "--xla_tpu_buffer_assignment_enable_fast_merge_fallback=false" in commands[-1]
        assert "--attention-backend pallas_tpu_mla_sparse" in commands[-1]
    if name.startswith("Qwen4"):
        assert "--context-length 2048 " in commands[-1]
        assert "--seq-length 2048 " in train


@pytest.mark.parametrize("name", get_args(Policy))
def test_two_hosts_share_one_slice_but_use_local_devices(monkeypatch, name):
    backend = MagicMock()
    monkeypatch.setattr(PrunedArgs, "create_backend", lambda self: backend)
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setenv("TPU_WORKER_HOSTNAMES", "worker0,worker1")
    args = PrunedArgs(
        model_name=name,
        recipe="smoke",
        prepared_checkpoint="expanded",
        trainer_host="192.0.2.1",
        engine_host="192.0.2.2",
        slice_port_base=32000,
    )
    serve_sglang(args, args.model)
    server = backend.exec_command_cpu.call_args.args[0]
    assert "SGLANG_TPU_SHARED_SLICE=8,16,192.0.2.1:32016 " in server
    assert "--tp-size 8 --base-gpu-id 0 " in server
    assert "TPU_WORKER_HOSTNAMES" not in os.environ
    execute_train(args, args.model, launcher_file=__file__)
    call = backend.execute_train.call_args.kwargs
    assert call["num_gpus_per_node"] == 8
    env = call["extra_env_vars"]
    assert env["MILES_TPU_SHARED_SLICE"] == "0,16,192.0.2.1:32016"
    addresses = [f"192.0.2.{host}:{port}" for host in (1, 2) for port in range(32000, 32008)]
    assert (
        env["TORCH_TPU_SLICEBUILDER_ADDRESSES"]
        == os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"]
        == ",".join(addresses)
    )
    assert env["TORCH_TPU_TOPOLOGY"] == os.environ["TORCH_TPU_TOPOLOGY"] == "2,2,2,2"
    assert env["TORCH_TPU_DEVICES_PER_HOST"] == os.environ["TORCH_TPU_DEVICES_PER_HOST"] == "8"
    train = call["train_args"]
    assert "--rollout-external-engine-addrs http://192.0.2.2:30000 " in train
    assert "--rollout-num-gpus-per-engine 8 " in train
    assert "--num-rollout 3 " in train
    assert ("--ep-size 8 " in server) == (name != "gemma-4-31B-it")
    assert ("--sglang-ep-size 8 " in train) == (name != "gemma-4-31B-it")
    assert ("--enable-return-routed-experts" in server.split()) == (name != "gemma-4-31B-it")
    assert ("--use-rollout-routing-replay" in train.split()) == (name != "gemma-4-31B-it")
    assert ("--expert-model-parallel-size 8 " in train) == (name not in _NO_TRAINER_EP)
    assert "--rollout-external-engine-discovery-timeout 1800 " in train


@pytest.mark.parametrize(
    "trainer,engine",
    [
        (None, "192.0.2.2"),
        ("192.0.2.1", None),
        ("192.0.2.1", "192.0.2.1"),
        ("192.0.2.1", "127.0.0.1"),
        ("192.0.2.1", "192.0.2.2:30000"),
    ],
)
def test_reject_invalid_two_host_layout(trainer, engine):
    with pytest.raises(ValueError):
        PrunedArgs(trainer_host=trainer, engine_host=engine)


@pytest.mark.parametrize("mode", ["opd", "true_on_policy"])
def test_two_hosts_exclude_single_host_modes(mode):
    with pytest.raises(ValueError, match="Two hosts"):
        PrunedArgs(trainer_host="192.0.2.1", engine_host="192.0.2.2", **{mode: True})


def test_prepared_checkpoint_is_shared_without_downloading_or_converting(monkeypatch):
    backend = MagicMock()
    monkeypatch.setattr(PrunedArgs, "create_backend", lambda self: backend)
    args = PrunedArgs(model_name="Kimi-K3", prepared_checkpoint="Kimi-K3-5layer-128e")
    _prepare(args)
    serve_sglang(args, args.model)
    execute_train(args, args.model, launcher_file=__file__)
    path = f"{args.model_dir}/Kimi-K3-5layer-128e"
    commands = [call.args[0] for call in backend.exec_command_cpu.call_args_list]
    assert all("hf download" not in cmd and "prepare_deepseek_bf16" not in cmd for cmd in commands)
    assert any(f"test -s {path}/model.safetensors.index.json" in cmd for cmd in commands)
    assert f"--model-path {path} " in commands[-1]
    assert f"--hf-checkpoint {path} " in backend.execute_train.call_args.kwargs["train_args"]


@pytest.mark.parametrize("name", ["", "../other", "/mnt/path", "two words", "bad;echo"])
def test_prepared_checkpoint_must_be_a_directory_name(name):
    with pytest.raises(ValueError, match="prepared-checkpoint"):
        PrunedArgs(prepared_checkpoint=name)


def test_all_pruned_checkpoints_have_a_launcher():
    assert set(get_args(Policy)) == CHECKPOINTS.keys()


def test_glm_rejects_an_incompatible_kv_cache():
    with pytest.raises(ValueError, match="--kv-cache-dtype fp8_e4m3"):
        PrunedArgs(model_name="GLM-5.3-Flash", kv_cache_dtype="bfloat16")


def _fake_qwen_hf(name: str):
    dims = {
        "Qwen3.5-35B-A3B": dict(
            hidden_size=2048,
            num_attention_heads=16,
            linear_num_value_heads=32,
            moe_intermediate_size=512,
            shared_expert_intermediate_size=512,
            num_experts=256,
            num_experts_per_tok=8,
        ),
        "Qwen3.5-122B-A10B": dict(
            hidden_size=3072,
            num_attention_heads=32,
            linear_num_value_heads=64,
            moe_intermediate_size=1024,
            shared_expert_intermediate_size=1024,
            num_experts=256,
            num_experts_per_tok=8,
        ),
        "Qwen3.5-397B-A17B": dict(
            hidden_size=4096,
            num_attention_heads=32,
            linear_num_value_heads=64,
            moe_intermediate_size=1024,
            shared_expert_intermediate_size=1024,
            num_experts=128,
            num_experts_per_tok=10,
        ),
    }[name]
    text = SimpleNamespace(
        vocab_size=248320,
        num_hidden_layers=len(CHECKPOINTS[name]["layers"]),
        head_dim=256,
        num_key_value_heads=2,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        full_attention_interval=4,
        max_position_embeddings=262144,
        rope_parameters={"mrope_section": [11, 11, 10], "rope_theta": 10_000_000, "partial_rotary_factor": 0.25},
        **dims,
    )
    vision = SimpleNamespace(
        hidden_size=1152,
        intermediate_size=4304,
        depth=27,
        num_heads=16,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=dims["hidden_size"],
        num_position_embeddings=2304,
    )
    return SimpleNamespace(vision_config=vision, get_text_config=lambda: text)


def _fake_deepseek_hf(name: str, **overrides):
    cfg = dict(
        hidden_size=7168,
        vocab_size=129280,
        num_hidden_layers=len(CHECKPOINTS[name]["layers"]),
        first_k_dense_replace=3,
        num_attention_heads=128,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        intermediate_size=18432,
        moe_intermediate_size=2048,
        n_routed_experts=256,
        n_shared_experts=1,
        num_experts_per_tok=8,
        scoring_func="sigmoid",
        n_group=8,
        topk_group=4,
        routed_scaling_factor=2.5,
        norm_topk_prob=True,
        rms_norm_eps=1e-6,
        max_position_embeddings=163840,
        rope_parameters={"rope_type": "yarn", "factor": 40.0, "mscale": 1.0, "rope_theta": 10000},
    )
    cfg.update(overrides)
    text = SimpleNamespace(**cfg)
    return SimpleNamespace(get_text_config=lambda: text)


@pytest.fixture
def titan_models():
    # CPU runners without the optional TorchTitan package still exercise downloads, conversion and launch arguments.
    import miles.backends.torchtitan_utils  # noqa: F401  Install torch 2.14 shims before importing TorchTitan.

    pytest.importorskip("torchtitan")
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models import deepseek_v3, qwen3_5

    return {"qwen3_5": qwen3_5, "deepseek_v3": deepseek_v3}, ParallelismConfig


@pytest.fixture
def pruned_builder(titan_models):
    from miles.backends.torchtitan_utils.models.pruned import build_model_config

    _, parallelism_cls = titan_models
    return build_model_config, parallelism_cls()


@pytest.fixture
def packed_v4_builder(pruned_builder, monkeypatch):
    from miles import platforms
    from miles.backends.torchtitan_utils.models.deepseek_v4_flash import PackedV4Attention

    monkeypatch.setattr(
        platforms.current_platform, "titan_passthrough_attention_types", lambda: (PackedV4Attention.Config,)
    )
    return pruned_builder


@pytest.mark.parametrize(
    "name", [name for name in get_args(Policy) if name.startswith(("Qwen3.5-", "DeepSeek-V3", "DeepSeek-R1"))]
)
def test_pruned_prefix_layers_and_experts(name, titan_models):
    packages, parallelism_cls = titan_models
    args = PrunedArgs(model_name=name)
    qwen = name.startswith("Qwen")
    parallelism = parallelism_cls(expert_parallel_degree=4)
    hf = _fake_qwen_hf(name) if qwen else _fake_deepseek_hf(name)
    model = packages[args.model.titan_model_name].build_model_config(
        args.model.titan_model_flavor,
        hf_config=hf,
        parallelism=parallelism,
        seq_len=8192,
        attn_backend="flex",
    )
    assert len(model.layers) == 4
    if qwen:
        assert model.vision_encoder is not None
        assert len({type(layer.attention) for layer in model.layers[:3]}) == 1
        assert type(model.layers[3].attention) is not type(model.layers[0].attention)
    else:
        assert len({type(layer.feed_forward) for layer in model.layers[:3]}) == 1
        assert type(model.layers[3].feed_forward) is not type(model.layers[0].feed_forward)
        assert model.layers[0].attention.rope.theta == 10000.0
        assert model.layers[0].attention.rope.scaling == "yarn"
        assert model.layers[0].attention.rope.rope_factor == 40.0
    if "experts" in CHECKPOINTS[name]:
        expected = CHECKPOINTS[name]["experts"]
        moe = model.layers[3].feed_forward
        assert (
            moe.num_experts
            == moe.router.num_experts
            == moe.router.aux_loss.num_experts
            == moe.router.gate.out_features
            == moe.routed_experts.w13.group_size
            == moe.routed_experts.w2.group_size
            == moe.routed_experts.token_dispatcher.num_experts
            == expected
        )


@pytest.mark.parametrize("n_layers", [0, -1, True])
def test_reject_invalid_num_hidden_layers(n_layers, titan_models):
    packages, parallelism_cls = titan_models
    hf = _fake_deepseek_hf("DeepSeek-V3.1", num_hidden_layers=n_layers)
    with pytest.raises(ValueError, match="Invalid num_hidden_layers"):
        packages["deepseek_v3"].build_model_config(
            "671B",
            hf_config=hf,
            parallelism=parallelism_cls(expert_parallel_degree=4),
            seq_len=8192,
            attn_backend="flex",
        )


def test_reject_deepseek_group_incompatible_experts(titan_models):
    packages, parallelism_cls = titan_models
    hf = _fake_deepseek_hf("DeepSeek-V3.1", n_routed_experts=12)
    with pytest.raises(ValueError, match="num_expert_groups"):
        packages["deepseek_v3"].build_model_config(
            "671B",
            hf_config=hf,
            parallelism=parallelism_cls(expert_parallel_degree=4),
            seq_len=8192,
            attn_backend="flex",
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
    save_file({key: weight, "model.layers.8.norm.weight": torch.ones(2)}, src / a)
    save_file({f"{key}_scale_inv": torch.tensor([[2.0], [3.0]])}, src / b)
    index = "model.safetensors.index.json"
    (src / index).write_text(json.dumps({"weight_map": {key: a, f"{key}_scale_inv": b}}))
    prepare(src, dst)
    prepare(src, dst)
    result = load_file(dst / a)[key]
    assert result.dtype == torch.bfloat16
    assert torch.all(result[:128] == 2) and torch.all(result[128:] == 3)
    assert json.loads((dst / index).read_text())["weight_map"] == {key: a}
    assert "quantization_config" not in json.loads((dst / "config.json").read_text())


@pytest.mark.parametrize("family", ["kimi_k3", "deepseek_v4"])
def test_unpack_experts_and_trim_kda_padding(family, tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    key = "layers.1.ffn.experts.0.w1.weight"
    config = {"model_type": family}
    if family == "kimi_k3":
        config["text_config"] = {
            "quantization_config": {"format": "mxfp4-pack-quantized"},
            "linear_attn_config": {"num_heads": 3},
            "num_experts": 2,
            "num_experts_per_token": 1,
        }
        data = {
            key + "_packed": torch.full((1, 16), 34, dtype=torch.uint8),
            key + "_scale": torch.tensor([[128]], dtype=torch.uint8),
            "layers.0.self_attn.A_log": torch.arange(4),
            "layers.1.block_sparse_moe.gate.weight": torch.arange(6).reshape(2, 3),
            "layers.1.block_sparse_moe.gate.e_score_correction_bias": torch.arange(2),
            key.replace(".0.", ".1.") + "_packed": torch.ones((1, 16), dtype=torch.uint8),
        }
    else:
        config["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [128, 128]}
        data = {
            key: torch.full((1, 16), 34, dtype=torch.int8),
            key.replace("weight", "scale"): torch.tensor([[128]], dtype=torch.uint8).view(torch.float8_e8m0fnu),
        }
    (src / "config.json").write_text(json.dumps(config))
    save_file(data, src / "a.safetensors")
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "a.safetensors" for k in data}}))
    prepare(src, dst, kimi_experts=1 if family == "kimi_k3" else None)
    result = load_file(dst / "a.safetensors")
    torch.testing.assert_close(result[key], torch.full((1, 32), 2, dtype=torch.bfloat16))
    if family == "kimi_k3":
        torch.testing.assert_close(result["layers.0.self_attn.A_log"], torch.arange(3))
        assert key.replace(".0.", ".1.") not in result
        assert json.loads((dst / "config.json").read_text())["text_config"]["num_experts"] == 1
        torch.testing.assert_close(result["layers.1.block_sparse_moe.gate.weight"], torch.arange(3)[None])
        assert result["layers.1.block_sparse_moe.gate.e_score_correction_bias"].shape == (1,)
        with pytest.raises(ValueError, match="cover top-k"):
            prepare(src, dst, kimi_experts=0)
        prepare(src, dst, kimi_experts=1)
        with pytest.raises(ValueError, match="Cached Kimi expert count"):
            prepare(src, dst, kimi_experts=2)


def test_indexed_attention_never_selects_another_document_or_an_unfinished_pool():
    from miles.kernels.tpu.sparse_attention import pool_ends, pool_mask

    positions = torch.tensor([0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0])
    ends = pool_ends(positions, 4)
    assert ends.tolist() == [-1, 6, 10, -1]
    scores = torch.tensor([99.0, 2.0, 1.0, 100.0]).expand(positions.numel(), -1)
    mask = pool_mask(positions, ends, scores, width=4, topk=1)
    for row, pos in enumerate(positions.tolist()):
        start = row - pos
        visible = list(range(start, row + 1))
        if pos >= 7:
            visible = visible[:4] + visible[8:]
        assert mask[row].nonzero().flatten().tolist() == visible


def test_full_v4_uses_native_layers_without_a_selection(tmp_path, packed_v4_builder):
    from miles.backends.torchtitan_utils.models import deepseek_v4_flash
    from miles.utils.hf_utils.config import load_hf_config

    _, parallelism = packed_v4_builder
    checkpoint = {
        "model_type": "deepseek_v4",
        "num_hidden_layers": 43,
        "num_hash_layers": 3,
        "num_nextn_predict_layers": 1,
        "compress_ratios": [0, 0] + [4, 128] * 20 + [4, 0],
    }
    (tmp_path / "config.json").write_text(json.dumps(checkpoint))
    hf = load_hf_config(str(tmp_path))
    text = hf.get_text_config()
    model = deepseek_v4_flash.build_model_config(
        "DeepSeek-V4-Flash", hf_config=hf, parallelism=parallelism, seq_len=3072
    )
    assert len(model.layers) == model.n_layers == 43
    assert all(layer.feed_forward.router.n_hash_layers == 3 for layer in model.layers)
    assert [layer.feed_forward.router.layer_id for layer in model.layers] == list(range(43))
    assert all(
        isinstance(layer.attention.inner_attention, deepseek_v4_flash.PackedV4Attention.Config)
        for layer in model.layers
    )
    text.num_experts_per_tok = 4
    with pytest.raises(ValueError, match="attention or routing"):
        deepseek_v4_flash.build_model_config("DeepSeek-V4-Flash", hf_config=hf, parallelism=parallelism, seq_len=3072)
    text.num_experts_per_tok = 6
    text.num_hidden_layers = 6
    with pytest.raises(ValueError, match="full DeepSeek"):
        deepseek_v4_flash.build_model_config("DeepSeek-V4-Flash", hf_config=hf, parallelism=parallelism, seq_len=3072)


def test_contiguous_v4_keeps_all_three_hash_routers(packed_v4_builder):
    build, parallelism = packed_v4_builder
    text = SimpleNamespace(
        num_hidden_layers=6,
        hc_mult=4,
        swiglu_limit=10.0,
        index_topk=512,
        sliding_window=128,
        num_experts_per_tok=6,
        mlp_layer_types=["hash_moe"] * 3 + ["moe"] * 3,
        layer_types=["sliding_attention"] * 2 + ["compressed_sparse_attention", "heavily_compressed_attention"] * 2,
    )
    hf = SimpleNamespace(model_type="deepseek_v4", miles_source_layer_ids=list(range(6)), get_text_config=lambda: text)
    config = build("DeepSeek-V4-Flash", hf_config=hf, parallelism=parallelism, seq_len=3072, attn_backend="flex")
    assert config.compress_ratios == (1, 1, 4, 128, 4, 128)
    assert all(layer.feed_forward.router.n_hash_layers == 3 for layer in config.layers)
    text.mlp_layer_types[2] = "moe"
    with pytest.raises(ValueError, match="routing|routers"):
        build("DeepSeek-V4-Flash", hf_config=hf, parallelism=parallelism, seq_len=3072, attn_backend="flex")


def test_v4_router_compressor_and_sink_gradients(packed_v4_builder, monkeypatch):
    from miles import platforms

    build, parallelism = packed_v4_builder
    text = SimpleNamespace(
        num_hidden_layers=4,
        hc_mult=4,
        swiglu_limit=10.0,
        index_topk=512,
        sliding_window=128,
        num_experts_per_tok=6,
        mlp_layer_types=["hash_moe", "hash_moe", "moe", "moe"],
        layer_types=[
            "sliding_attention",
            "compressed_sparse_attention",
            "heavily_compressed_attention",
            "compressed_sparse_attention",
        ],
    )
    hf = SimpleNamespace(model_type="deepseek_v4", miles_source_layer_ids=[0, 2, 3, 4], get_text_config=lambda: text)
    with monkeypatch.context() as unsupported:
        unsupported.setattr(platforms, "current_platform", platforms.Platform())
        with pytest.raises(ValueError, match="Packed DeepSeek V4 Flash attention is unsupported"):
            build("DeepSeek-V4-Flash", hf_config=hf, parallelism=parallelism, seq_len=3072, attn_backend="flex")
    config = build("DeepSeek-V4-Flash", hf_config=hf, parallelism=parallelism, seq_len=3072, attn_backend="flex")
    assert config.compress_ratios == (1, 4, 128, 4)
    for layer in config.layers:
        for experts in (layer.feed_forward.routed_experts, layer.feed_forward.shared_experts):
            assert experts.activation_fn.swiglu_limit == text.swiglu_limit
    for spec in (config.layers[0].hc_attn_pre, config.layers[0].hc_ffn_pre):
        pre = spec.build()
        with torch.no_grad():
            pre.hc_fn.zero_()
            pre.hc_base.zero_()
            pre.hc_base[11::4] = -100
            pre.hc_scale.fill_(1)
        _, _, matrix = pre(torch.ones(1, 4, spec.dim))
        torch.testing.assert_close(matrix, torch.full_like(matrix, 0.25))
        assert torch.isfinite(torch.autograd.grad(matrix[0, 3, 3], pre.hc_base)[0]).all()
    assert [layer.feed_forward.load_balance_coeff is None for layer in config.layers] == [True, True, False, False]
    inner = config.layers[1].attention.inner_attention
    metadata = inner.build_attention_metadata(torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]))
    q = torch.randn(8, 2, 4, requires_grad=True)
    kv = torch.randn(8, 4, requires_grad=True)
    compressed = torch.randn(2, 4, requires_grad=True)
    sink = torch.randn(2, requires_grad=True)
    output = inner.build()(
        q, kv, compressed, q.detach(), compressed.detach(), torch.ones(8, 2), sink, attention_metadata=metadata
    )
    output[-1].sum().backward()
    assert kv.grad[:4].count_nonzero() == 0 and compressed.grad[0].count_nonzero() == 0
    for t in (q, kv, compressed, sink):
        assert torch.isfinite(t.grad).all() and t.grad.count_nonzero() > 0


@pytest.mark.parametrize(
    "ids,boundary,kda,mla",
    [
        ([0, 1, 3, 12], 3, [1, 2, 4], [3]),
        ([0, 1, 2, 3, 12], 4, [1, 2, 3, 5], [4]),
        ([0, 1, 2, 3, 7, 11, 12, 15], 6, [1, 2, 3, 7], [4, 5, 6, 8]),
    ],
)
def test_kimi_preserves_attention_residual_boundary(pruned_builder, ids, boundary, kda, mla):
    build, parallelism = pruned_builder
    text = SimpleNamespace(
        num_hidden_layers=len(ids),
        attn_res_block_size=boundary,
        num_experts=128,
        num_experts_per_token=16,
        linear_attn_config={"kda_layers": kda, "full_attn_layers": mla},
    )
    hf = SimpleNamespace(model_type="kimi_k3", miles_source_layer_ids=ids, get_text_config=lambda: text)
    model = build("Kimi-K3", hf_config=hf, parallelism=parallelism, seq_len=3072, attn_backend="flex")
    assert [layer.layer_id for layer in model.layers] == list(range(len(ids)))
    assert all(layer.attn_res_block_size == boundary for layer in model.layers)
    for layer in model.layers[1:]:
        moe = layer.feed_forward
        assert moe.router.top_k == 16
        assert moe.num_experts == moe.router.gate.out_features == moe.routed_experts.w13.group_size == 128
        assert moe.routed_experts.token_dispatcher.num_experts == 128
    text.num_experts_per_token = 8
    with pytest.raises(ValueError, match="routing top-k"):
        build("Kimi-K3", hf_config=hf, parallelism=parallelism, seq_len=3072, attn_backend="flex")
    text.num_experts_per_token = 16
    text.attn_res_block_size = boundary + 1
    with pytest.raises(ValueError, match="residual boundary"):
        build("Kimi-K3", hf_config=hf, parallelism=parallelism, seq_len=3072, attn_backend="flex")


@pytest.mark.parametrize("replicated", [False, True])
def test_text_decoder_includes_data_replicas_in_fsdp(monkeypatch, replicated, pruned_builder):
    from miles.backends.torchtitan_utils.models import text

    context = SimpleNamespace(dp_replicate_enabled=replicated, get_mesh=lambda names: names)
    seen = []
    training = SimpleNamespace(
        mixed_precision_param="bfloat16", mixed_precision_reduce="float32", enable_cpu_offload=False
    )
    parallelism = SimpleNamespace(fsdp_reshard_after_forward="default")
    monkeypatch.setattr(text, "apply_fsdp_to_decoder", lambda model, mesh, **kwargs: seen.append(mesh))
    text.TextDecoder._apply_fsdp(None, parallelism_context=context, training=training, parallelism=parallelism)
    assert seen == [["dp_replicate", "dp_shard"] if replicated else "dp_shard"]


@pytest.mark.parametrize(
    "family,model_type,depth,moe",
    [("gemma4", "gemma4", 30, True), ("gemma4", "gemma4", 60, False), ("qwen4", "qwen4_moe", 40, True)],
)
def test_full_text_model_from_hf_config(tmp_path, pruned_builder, family, model_type, depth, moe):
    from miles.backends.torchtitan_utils.config import build_model_config

    _, parallelism = pruned_builder
    if family == "gemma4":
        period = ["sliding_attention"] * 5 + ["full_attention"]
        text = dict(
            enable_moe_block=moe, num_kv_shared_layers=0, hidden_size_per_layer_input=0, tie_word_embeddings=True
        )
    else:
        pytest.importorskip("sglang.kernels.ops.quantization.fp4_fake_quant")
        period = ["linear_attention"] * 3 + ["full_attention"]
        text = dict(ple_layer_ids=[2], hc_count=4, tie_word_embeddings=False, eos_token_id=1)
    text.update(num_hidden_layers=depth, layer_types=period * (depth // len(period)))
    checkpoint = {"model_type": model_type, "text_config": text}
    (tmp_path / "config.json").write_text(json.dumps(checkpoint))
    args = SimpleNamespace(
        backend=SimpleNamespace(titan_model_name=family, titan_model_flavor=family, seq_length=2048)
    )
    config = build_model_config(args, parallelism=parallelism, hf_assets_path=str(tmp_path))
    assert len(config.layers) == depth
    assert config.max_context_length == 2048


@pytest.mark.parametrize(
    "layers,seq_len",
    [(["full_attention"], 32), (["full_attention", "unknown"], 32), (["full_attention"] * 2, 65)],
)
def test_text_decoder_rejects_invalid_metadata(pruned_builder, layers, seq_len):
    from miles.backends.torchtitan_utils.models.text import validate_text_config

    text = SimpleNamespace(num_hidden_layers=2, layer_types=layers, max_position_embeddings=64)
    with pytest.raises(ValueError):
        validate_text_config(text, seq_len, {"full_attention"})


def _text_decoder_config(tmp_path, text, model_type, family, ids, pruned_builder):
    from miles.backends.torchtitan_utils.config import build_model_config
    from miles.utils.hf_utils.config import load_hf_config

    build_pruned, parallelism = pruned_builder
    checkpoint = {"model_type": model_type, "text_config": text.to_dict()}
    (tmp_path / "config.json").write_text(json.dumps(checkpoint))
    args = SimpleNamespace(backend=SimpleNamespace(titan_model_name=family, titan_model_flavor=family, seq_length=32))
    config = build_model_config(args, parallelism=parallelism, hf_assets_path=str(tmp_path))

    hf = load_hf_config(str(tmp_path))
    hf.miles_source_layer_ids = ids
    selected = build_pruned(family, hf_config=hf, parallelism=parallelism, seq_len=32, attn_backend="flex")
    assert type(config) is type(selected)
    assert len(config.layers) == len(selected.layers) == len(ids)
    return config


@pytest.mark.parametrize("moe", [False, True])
@pytest.mark.parametrize("tiled", [False, True])
def test_gemma_packed_decoder_matches_independent_documents(moe, tiled, pruned_builder, tmp_path, monkeypatch):
    from miles.backends.torchtitan_utils.tiled_lm_head import install_tiled_lm_head
    from miles.platforms import current_platform

    monkeypatch.setattr(current_platform, "tile_gemma_attention", tiled)
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    text = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        hidden_size_per_layer_input=0,
        head_dim=16,
        global_head_dim=32,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        enable_moe_block=moe,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=64,
    )
    config = _text_decoder_config(tmp_path, text, "gemma4", "gemma4", [0, 5], pruned_builder)
    assert config.text._attn_implementation == ("miles_tpu_packed" if tiled else "eager")
    model = config.build().bfloat16()
    count, flops = model.config.get_nparams_and_flops(model, 32)
    assert count == sum(p.numel() for p in model.parameters()) and flops > 0
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.1)
    tokens = torch.randint(0, 256, (16,))
    positions = torch.arange(8).repeat(2)
    logits = model(tokens, positions)
    separate = model(tokens[8:], positions[8:])
    torch.testing.assert_close(logits[8:], separate, rtol=0.03, atol=0.005)
    logits[-1].sum().backward()
    assert model.lm_head.weight is model.tok_embeddings.weight
    assert model.tok_embeddings.weight.grad.count_nonzero() > 0
    for block in model.layers.values():
        assert "layer_scalar" in dict(block.named_buffers())
        assert not block.layer_scalar.requires_grad
    if moe:
        assert model.layers["0"].experts.down_proj.grad.count_nonzero() > 0
        router = model.layers["0"].router
        for weight in (router.proj.weight, router.scale, router.per_expert_scale):
            assert weight.grad is not None and torch.isfinite(weight.grad).all()

    model.zero_grad(set_to_none=True)
    head = install_tiled_lm_head(model)
    scores, _ = head(model(tokens, positions), tokens.roll(-1), 1.0, 7, False)
    expected = logits.detach().log_softmax(-1).gather(1, tokens.roll(-1)[:, None]).squeeze(1)
    torch.testing.assert_close(scores, expected, atol=1e-5, rtol=1e-5)
    scores.sum().backward()
    assert head.weight is model.tok_embeddings.weight
    assert head.weight.grad.count_nonzero() > 0


def test_qwen4_train_through_ple_gdn_and_indexed_attention(pruned_builder, tmp_path):
    pytest.importorskip("sglang.kernels.ops.quantization.fp4_fake_quant")
    from miles.backends.torchtitan_utils.models.qwen4 import hf

    text = hf.Qwen4ExpTextConfig(
        hidden_size=64,
        vocab_size=512,
        bos_token_id=0,
        eos_token_id=1,
        num_hidden_layers=3,
        head_dim=32,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts_per_tok=2,
        num_experts=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        indexer_budget=8,
        indexer_compress_ratio=4,
        indexer_head_dim=32,
        indexer_kv_heads=1,
        indexer_n_heads=2,
        ngram_vocab_size_base=256,
        ple_embed_dim=64,
        heads_per_ngram=2,
        split_ngram_parts=2,
        layer_types=["linear_attention", "linear_attention", "full_attention"],
        ple_layer_ids=[2],
        hc_count=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 3, 3],
        },
    )
    with pytest.raises(ValueError, match="Expected untied Qwen4"):
        _text_decoder_config(
            tmp_path, replace(text, tie_word_embeddings=True), "qwen4_moe", "qwen4", [0, 1, 3], pruned_builder
        )
    config = _text_decoder_config(tmp_path, text, "qwen4_moe", "qwen4", [0, 1, 3], pruned_builder)
    assert config.root == str(tmp_path)
    model = config.build().bfloat16()
    assert not model.enable_weight_tying and model.lm_head.weight is not model.tok_embeddings.weight
    with pytest.raises(ValueError, match="Qwen4 requires untied"):
        replace(model.config, enable_weight_tying=True).build()
    count, flops = model.config.get_nparams_and_flops(model, 32)
    assert count == sum(p.numel() for p in model.parameters()) and flops > 0
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.05)
    # The first document ends mid-pool. The second is longer than the indexer budget.
    tokens = torch.randint(0, 512, (19,))
    positions = torch.tensor([*range(5), *range(14)])
    rows = torch.randn(1, len(tokens), 64, dtype=torch.bfloat16, requires_grad=True)
    indexer = model.layers["2"].self_attn.indexer
    index_grad_modes = []
    indexer.index_qk_proj.register_forward_pre_hook(lambda *_: index_grad_modes.append(torch.is_grad_enabled()))
    model(tokens, positions, rows)[-1].sum().backward()
    assert index_grad_modes == [False]
    assert all(p.grad is None for p in indexer.parameters())
    assert rows.grad[:, :5].count_nonzero() == 0 and rows.grad[:, 5:].count_nonzero() > 0
    # With every token in budget the causal mask is sufficient, even across a document reset.
    with torch.no_grad():
        short = model(tokens[:8], positions[:8], rows[:, :8])
        assert index_grad_modes == [False]
        attention = model.layers["2"].self_attn
        budget = attention.config.indexer_budget
        attention.config.indexer_budget = 0
        try:
            torch.testing.assert_close(model(tokens[:8], positions[:8], rows[:, :8]), short, rtol=0, atol=0)
            assert index_grad_modes == [False, False]
        finally:
            attention.config.indexer_budget = budget
    for weight in (
        model.layers["0"].linear_attn.in_proj_qkv.weight,
        model.layers["1"].ple.key_proj.weight,
        model.layers["1"].ple.value_proj.weight,
        model.layers["1"].ple.conv1d.weight,
        model.layers["2"].self_attn.q_proj.weight,
        model.layers["2"].self_attn.k_proj.weight,
        model.layers["2"].self_attn.v_proj.weight,
    ):
        assert torch.isfinite(weight.grad).all() and weight.grad.count_nonzero() > 0


def test_titan_v4_fused_weights_stay_together_before_sglang_remaps_keys():
    from miles.backends.torchtitan_utils.hf_weight_iterator import TitanHfWeightIterator
    from miles.backends.training_utils.weight_update.hf_weight_iterator.bucketing import assemble_atomic_update_groups

    iterator = SimpleNamespace(
        placement=SimpleNamespace(gather_pp=True), model_name="DeepSeek-V4-Flash", _q_lora_rank=1024
    )
    groups = TitanHfWeightIterator._hf_atomic_update_groups(iterator)
    pairs = [
        ("wq_a", "wkv"),
        ("compressor.wkv", "compressor.wgate"),
        ("indexer.compressor.wkv", "indexer.compressor.wgate"),
    ]
    # Send the right members first, interleaved across two compressed layers.
    names = [[f"layers.{i}.attn.{part}.weight" for part in pair] for i in (1, 3) for pair in pairs]
    units = [[(pair[j], torch.zeros(1))] for j in (1, 0) for pair in names]
    buckets = list(assemble_atomic_update_groups(units, groups))
    assert [[name for name, _ in bucket] for bucket in buckets] == names
    with pytest.raises(AssertionError, match="Incomplete atomic update"):
        list(assemble_atomic_update_groups(units[:-1], groups))


@pytest.mark.parametrize("normalize", [False, True])
def test_text_router_preserves_finite_weights_for_unlikely_replayed_experts(monkeypatch, normalize, pruned_builder):
    from miles.backends.torchtitan_utils.models.text import TextRouter

    router = TextRouter()
    ids = torch.tensor([[1, 2]])
    monkeypatch.setattr(router, "_select_experts", lambda scores: ids)
    logits = torch.tensor([[160.0, 0.0, 0.0, 0.0]], requires_grad=True)
    scores, weights, chosen = router.route(logits, normalize=normalize)
    assert torch.equal(chosen, ids)
    assert scores.gather(-1, ids).count_nonzero() == 0
    torch.testing.assert_close(weights, torch.full_like(weights, 0.5 if normalize else 0.0))
    grad = torch.autograd.grad(weights[0, 0], logits)[0]
    expected = torch.tensor([[0.0, 0.25, -0.25, 0.0]]) if normalize else torch.zeros_like(logits)
    torch.testing.assert_close(grad, expected)


@pytest.mark.parametrize("family", ["gemma4", "qwen4"])
def test_text_router_replays_ids_and_recomputes_weights(family, monkeypatch, pruned_builder):
    from miles.backends.torchtitan_utils.routing_replay import install, router_top_k, routing_replay_manager

    if family == "gemma4":
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRouter

        from miles.backends.torchtitan_utils.models.gemma4 import GemmaRouter

        cfg = SimpleNamespace(hidden_size=8, num_experts=4, top_k_experts=2, rms_norm_eps=1e-6)
        router, reference = GemmaRouter(cfg), Gemma4TextRouter(cfg)
    else:
        pytest.importorskip("sglang.kernels.ops.quantization.fp4_fake_quant")
        from miles.backends.torchtitan_utils.models.qwen4 import Qwen4Router, hf

        cfg = SimpleNamespace(hidden_size=8, num_experts=4, num_experts_per_tok=2, norm_topk_prob=True)
        router, reference = Qwen4Router(cfg), hf.Qwen4ExpTextTopKRouter(cfg)
    torch.manual_seed(4)
    with torch.no_grad():
        for param in router.parameters():
            param.normal_()
    reference.load_state_dict(router.state_dict())
    x = torch.randn(3, 8, requires_grad=True)
    torch.testing.assert_close(router(x), reference(x))

    part = torch.nn.Sequential(torch.nn.Identity(), router)
    replay = routing_replay_manager
    monkeypatch.setattr(replay, "enabled", True)
    monkeypatch.setattr(replay, "replays", [])
    monkeypatch.setattr(replay, "current", None)
    assert install([part]) == 1
    assert router_top_k([part]) == 2
    assert replay.replays[0].stream_idx == 1
    # Force the bottom two experts so a new top-k decision would fail the check.
    raw = reference(x)[0]
    scores = raw if family == "gemma4" else raw.softmax(-1)
    ids = scores.argsort(dim=-1)[:, :2].flip(-1)
    monkeypatch.setattr(replay, "get_replay_indices", lambda rows, k: ids)
    _, weights, chosen = part(x)
    torch.testing.assert_close(chosen, ids)
    expected = scores.gather(-1, ids)
    expected = expected / expected.sum(-1, keepdim=True)
    if family == "gemma4":
        expected = expected * reference.per_expert_scale[ids]
    torch.testing.assert_close(weights, expected)
    torch.testing.assert_close(
        torch.autograd.grad(weights[:, 0].sum(), x), torch.autograd.grad(expected[:, 0].sum(), x)
    )


@pytest.mark.parametrize("window", [None, 1024])
@pytest.mark.parametrize("recompute", [False, True])
def test_gemma_tiled_attention(window, recompute, monkeypatch, pruned_builder):
    from miles.backends.torchtitan_utils.models import gemma4
    from miles.backends.torchtitan_utils.models.gemma4 import _packed_attention, eager_attention_forward, packed_mask

    model = SimpleNamespace(sliding_window=window, num_key_value_groups=2, training=True)
    start = 63
    positions = torch.cat((torch.arange(start), torch.arange(1030)))
    ids = torch.arange(positions.numel()) - positions
    generator = torch.Generator().manual_seed(12)
    q, k, v = [torch.randn(1, h, ids.numel(), 8, generator=generator, requires_grad=True) for h in (2, 1, 1)]
    mask = packed_mask(positions, q.dtype, window)
    # Check document, causal and window boundaries independently of the shared mask helper.
    edge = start + 1024
    assert torch.isneginf(mask[0, 0, start, start - 1])
    assert torch.isneginf(mask[0, 0, start, start + 1])
    assert mask[0, 0, edge, start + 1] == 0
    assert torch.isneginf(mask[0, 0, edge, start]) == (window is not None)
    expected, _ = eager_attention_forward(model, q, k, v, mask, scaling=1.0)
    if recompute:
        monkeypatch.setattr(gemma4, "_RECOMPUTE_TOKENS", 1024)
    saved = []

    def record(tensor):
        saved.append(tensor.shape)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        actual, _ = _packed_attention(model, q, k, v, ids, scaling=1.0, dropout=0.0)
    if recompute:
        # Q/K/V and one-dimensional metadata may survive, but no masks or attention scores.
        assert saved and all(len(shape) <= 1 or shape[-1] == q.size(-1) for shape in saved)

    torch.testing.assert_close(actual, expected)
    dy = torch.randn(expected.shape, generator=generator)
    grads = [torch.autograd.grad(y, (q, k, v), dy) for y in (actual, expected)]
    torch.testing.assert_close(*grads)
