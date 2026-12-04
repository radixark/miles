import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from miles.backends.megatron_utils.megatron_config import MegatronArgsNamespace
from miles.backends.megatron_utils.megatron_to_hf import convert_to_hf, convert_to_hf_names
from miles.backends.megatron_utils.megatron_to_hf.glm5_next import convert_glm5_next_to_hf


def _backend_args() -> MegatronArgsNamespace:
    return MegatronArgsNamespace(
        hidden_size=4,
        num_attention_heads=2,
        num_query_groups=2,
        kv_channels=None,
        vocab_size=32,
    )


def _write_sharded_checkpoint(root: Path, shards: dict[str, dict[str, torch.Tensor]]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    for shard_name, tensors in shards.items():
        save_file(tensors, str(root / shard_name))
        for key in tensors:
            weight_map[key] = shard_name
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    return root


def test_exported_names_are_the_checkpoint_names():
    """The text stack sits under model.language_model., as in GLM-5.3-Flash's checkpoint; the head does not."""
    args = _backend_args()
    weight = torch.zeros(4, 4)
    expected = {
        "module.module.decoder.layers.0.self_attention.kda.q_proj.weight": [
            "model.language_model.layers.0.self_attn.q_proj.weight"
        ],
        "module.module.output_layer.weight": ["lm_head.weight"],
    }
    for name, hf_names in expected.items():
        assert [hf_name for hf_name, _ in convert_glm5_next_to_hf(args, name, weight)] == hf_names, name


def test_fp32_projections_match_sharded_serving_checkpoint_dtype(tmp_path: Path):
    """FP32-trained projections cast to the sharded serving checkpoint dtype without mutating source tensors."""
    checkpoint = _write_sharded_checkpoint(
        tmp_path,
        {
            "model-00001-of-00002.safetensors": {
                "model.language_model.layers.0.hc_attn_fn": torch.zeros(4, 4, dtype=torch.bfloat16),
                "model.language_model.layers.0.hc_ffn_fn": torch.zeros(4, 4, dtype=torch.float16),
                "model.language_model.layers.0.hc_attn_base": torch.zeros(4, dtype=torch.float32),
            },
            "model-00002-of-00002.safetensors": {
                "model.language_model.layers.0.self_attn.indexer.index_kpool_compress_ape": torch.zeros(
                    4, 4, dtype=torch.bfloat16
                ),
            },
        },
    )
    args = SimpleNamespace(backend=_backend_args(), hf_checkpoint=str(checkpoint))
    cases = [
        (
            "module.module.decoder.layers.0.self_attention_hyper_connection.mapping_proj.weight",
            "model.language_model.layers.0.hc_attn_fn",
            (4, 4),
            torch.bfloat16,
        ),
        (
            "module.module.decoder.layers.0.mlp_hyper_connection.mapping_proj.weight",
            "model.language_model.layers.0.hc_ffn_fn",
            (4, 4),
            torch.float16,
        ),
        (
            "module.module.decoder.layers.0.self_attention.index_kpool_compress_ape",
            "model.language_model.layers.0.self_attn.indexer.index_kpool_compress_ape",
            (4, 4),
            torch.bfloat16,
        ),
        (
            "module.module.decoder.layers.0.self_attention_hyper_connection.bias",
            "model.language_model.layers.0.hc_attn_base",
            (4,),
            torch.float32,
        ),
    ]
    for megatron_name, expected_hf_name, shape, expected_dtype in cases:
        source = torch.ones(*shape, dtype=torch.float32)
        [(hf_name, exported)] = convert_to_hf(args, "glm5_next", megatron_name, source)
        assert hf_name == expected_hf_name
        assert exported.dtype == expected_dtype
        assert source.dtype == torch.float32


def test_fp32_projections_match_single_file_serving_checkpoint_dtype(tmp_path: Path):
    """Single-file safetensors checkpoints without an index cast projections to the stored dtype."""
    save_file(
        {"model.language_model.layers.0.hc_attn_fn": torch.zeros(4, 4, dtype=torch.bfloat16)},
        str(tmp_path / "model.safetensors"),
    )
    source = torch.ones(4, 4, dtype=torch.float32)
    [(hf_name, exported)] = convert_glm5_next_to_hf(
        _backend_args(),
        "module.module.decoder.layers.0.self_attention_hyper_connection.mapping_proj.weight",
        source,
        hf_checkpoint=tmp_path,
    )
    assert hf_name == "model.language_model.layers.0.hc_attn_fn"
    assert exported.dtype == torch.bfloat16
    assert source.dtype == torch.float32


def test_omitted_hf_checkpoint_leaves_fp32_projections_unchanged():
    """Callers without hf_checkpoint (direct or offline namespaces) preserve FP32 without touching disk."""
    source = torch.ones(4, 4, dtype=torch.float32)
    name = "module.module.decoder.layers.0.self_attention_hyper_connection.mapping_proj.weight"
    [(hf_name, exported)] = convert_to_hf(SimpleNamespace(backend=_backend_args()), "glm5_next", name, source)
    assert hf_name == "model.language_model.layers.0.hc_attn_fn"
    assert exported.dtype == torch.float32


def test_convert_to_hf_names_does_not_read_checkpoint_from_disk():
    """Name discovery on meta tensors must never touch hf_checkpoint, even if it is a Hub ID or missing path."""
    args = SimpleNamespace(backend=_backend_args(), hf_checkpoint="zai-org/nonexistent-hub-id")
    meta_param = torch.empty(4, 4, dtype=torch.float32, device="meta")
    name = "module.module.decoder.layers.0.self_attention_hyper_connection.mapping_proj.weight"
    assert convert_to_hf_names(args, "glm5_next", name, meta_param) == ["model.language_model.layers.0.hc_attn_fn"]


@pytest.mark.parametrize("bad_checkpoint", ["empty_dir", "missing_dir", "org/model-id"])
def test_invalid_hf_checkpoint_raises_instead_of_silently_skipping_cast(tmp_path: Path, bad_checkpoint: str):
    """A provided hf_checkpoint lacking safetensors metadata must raise FileNotFoundError."""
    if bad_checkpoint == "empty_dir":
        location = tmp_path / "empty"
        location.mkdir()
    elif bad_checkpoint == "missing_dir":
        location = tmp_path / "does-not-exist"
    else:
        location = bad_checkpoint

    source = torch.ones(4, 4, dtype=torch.float32)
    with pytest.raises(FileNotFoundError):
        convert_glm5_next_to_hf(
            _backend_args(),
            "module.module.decoder.layers.0.self_attention_hyper_connection.mapping_proj.weight",
            source,
            hf_checkpoint=location,
        )


def test_unsupported_projection_storage_dtype_raises_value_error(tmp_path: Path):
    """Non-floating storage dtypes for GLM projections are rejected explicitly."""
    save_file(
        {"model.language_model.layers.0.hc_attn_fn": torch.zeros(4, 4, dtype=torch.int32)},
        str(tmp_path / "model.safetensors"),
    )
    with pytest.raises(ValueError, match="Unsupported GLM projection storage dtype"):
        convert_glm5_next_to_hf(
            _backend_args(),
            "module.module.decoder.layers.0.self_attention_hyper_connection.mapping_proj.weight",
            torch.ones(4, 4, dtype=torch.float32),
            hf_checkpoint=tmp_path,
        )
