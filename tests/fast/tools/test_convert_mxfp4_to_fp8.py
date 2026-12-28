import json

import pytest
import torch
from safetensors.torch import load_file, save_file
from tools.convert_mxfp4_to_fp8 import FP4_TABLE, _resolve_fp8_block_size, cast_e2m1fn_to_e4m3fn, main


def _pack_e2m1(codes: torch.Tensor) -> torch.Tensor:
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8).view(torch.int8)


def _dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    raw = packed.view(torch.uint8)
    values = torch.stack([FP4_TABLE[(raw & 0x0F).long()], FP4_TABLE[(raw >> 4).long()]], dim=-1).reshape(
        packed.size(0), packed.size(1) * 2
    )
    return values * scale.float().repeat_interleave(32, dim=-1)


def _dequant_fp8_block(weight: torch.Tensor, scale: torch.Tensor, block_size: int) -> torch.Tensor:
    return weight.float() * scale.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)


@pytest.mark.parametrize("fp8_block_size", [128, 32])
def test_cast_e2m1fn_to_e4m3fn_is_exact(fp8_block_size):
    torch.manual_seed(0)
    out_dim, in_dim = 256, 256
    codes = torch.randint(0, 16, (out_dim, in_dim))
    exponents = torch.randint(122, 132, (out_dim, in_dim // 32), dtype=torch.uint8)
    scale = torch.exp2(exponents.float() - 127)
    packed = _pack_e2m1(codes)

    weight, tile_scale = cast_e2m1fn_to_e4m3fn(packed, scale, fp8_block_size=fp8_block_size)
    assert weight.dtype == torch.float8_e4m3fn
    assert tile_scale.dtype == torch.float32
    assert tile_scale.shape == (out_dim // fp8_block_size, in_dim // fp8_block_size)
    assert torch.equal(torch.exp2(torch.log2(tile_scale).round()), tile_scale)
    assert torch.equal(_dequant_fp8_block(weight, tile_scale, fp8_block_size), _dequant_mxfp4(packed, scale))


@pytest.mark.parametrize(
    "config, expected_block",
    [
        (
            {
                "expert_dtype": "mxfp4",
                "quantization_config": {"weight_block_size": [128, 128], "expert_dtype": "mxfp4"},
            },
            128,
        ),
        (
            {
                "expert_dtype": "mxfp4",
                "quantization_config": {"weight_block_size": [32, 32], "expert_dtype": "mxfp4"},
                "text_config": {
                    "expert_dtype": "mxfp4",
                    "quantization_config": {"weight_block_size": [32, 32], "expert_dtype": "mxfp4"},
                },
            },
            32,
        ),
        (
            {
                "text_config": {
                    "expert_dtype": "mxfp4",
                    "quantization_config": {"weight_block_size": [32, 32], "expert_dtype": "mxfp4"},
                },
            },
            32,
        ),
    ],
)
def test_convert_end_to_end_block_sizes_and_text_config(tmp_path, config, expected_block):
    torch.manual_seed(0)
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()

    out_dim, in_dim = 128, 128
    codes = torch.randint(0, 16, (out_dim, in_dim))
    exponents = torch.randint(122, 132, (out_dim, in_dim // 32), dtype=torch.uint8)
    scale = torch.exp2(exponents.float() - 127)
    packed = _pack_e2m1(codes)
    dense = torch.randn(32, 32).bfloat16()

    shard = "model-00001-of-00001.safetensors"
    tensors = {
        "layers.0.ffn.experts.0.w1.weight": packed,
        "layers.0.ffn.experts.0.w1.scale": scale,
        "layers.0.attn.wq_a.weight": dense,
    }
    save_file(tensors, str(src / shard))
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(tensors, shard)}))
    (src / "config.json").write_text(json.dumps(config))

    main(str(src), str(dst), device="cpu")

    out_config = json.loads((dst / "config.json").read_text())
    assert "expert_dtype" not in out_config
    if isinstance(out_config.get("quantization_config"), dict):
        assert "expert_dtype" not in out_config["quantization_config"]
    if isinstance(out_config.get("text_config"), dict):
        assert "expert_dtype" not in out_config["text_config"]
        if isinstance(out_config["text_config"].get("quantization_config"), dict):
            assert "expert_dtype" not in out_config["text_config"]["quantization_config"]

    out_tensors = load_file(str(dst / shard))
    w = out_tensors["layers.0.ffn.experts.0.w1.weight"]
    s = out_tensors["layers.0.ffn.experts.0.w1.scale"]
    assert w.dtype == torch.float8_e4m3fn
    assert s.dtype == torch.float32
    assert s.shape == (out_dim // expected_block, in_dim // expected_block)
    assert torch.equal(_dequant_fp8_block(w, s, expected_block), _dequant_mxfp4(packed, scale))
    assert torch.equal(out_tensors["layers.0.attn.wq_a.weight"], dense)


def test_non_square_block_size_fails():
    with pytest.raises(AssertionError, match="expected square weight_block_size"):
        _resolve_fp8_block_size({"quantization_config": {"weight_block_size": [64, 128]}})


def test_non_expert_shard_copied_without_loading(tmp_path, monkeypatch):
    import tools.convert_mxfp4_to_fp8 as mod

    torch.manual_seed(0)
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()

    out_dim, in_dim = 128, 128
    codes = torch.randint(0, 16, (out_dim, in_dim))
    exponents = torch.randint(122, 132, (out_dim, in_dim // 32), dtype=torch.uint8)
    scale = torch.exp2(exponents.float() - 127)
    packed = _pack_e2m1(codes)
    engram = torch.randn(16, 16).bfloat16()

    expert_shard = "model-00001-of-00002.safetensors"
    engram_shard = "model-00002-of-00002.safetensors"
    save_file(
        {"layers.0.ffn.experts.0.w1.weight": packed, "layers.0.ffn.experts.0.w1.scale": scale}, str(src / expert_shard)
    )
    save_file({"layers.14.engram.embed.weight": engram}, str(src / engram_shard))
    (src / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "layers.0.ffn.experts.0.w1.weight": expert_shard,
                    "layers.0.ffn.experts.0.w1.scale": expert_shard,
                    "layers.14.engram.embed.weight": engram_shard,
                }
            }
        )
    )
    (src / "config.json").write_text(json.dumps({"quantization_config": {"weight_block_size": [32, 32]}}))

    loaded_paths = []
    orig_load_file = mod.load_file

    def tracked_load_file(path, device="cpu"):
        loaded_paths.append(path)
        return orig_load_file(path, device=device)

    monkeypatch.setattr(mod, "load_file", tracked_load_file)
    mod.main(str(src), str(dst), device="cpu")

    assert all(engram_shard not in p for p in loaded_paths)
    assert torch.equal(load_file(str(dst / engram_shard))["layers.14.engram.embed.weight"], engram)
