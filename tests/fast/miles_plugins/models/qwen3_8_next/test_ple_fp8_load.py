import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from miles_plugins.models.qwen3_8_next.ops import ple


def _make_config(hf_checkpoint: Path, *, num_shards: int = 2, rows_per_shard: int = 8, embed_dim: int = 16):
    # heads = (ngram_size - 1) * heads_per_ngram = (3 - 1) * 2 = 4
    # embedding_dim = ple_embed_dim // heads -> ple_embed_dim = embed_dim * 4
    return SimpleNamespace(
        qwen3_8_next_ngram_size=3,
        qwen3_8_next_heads_per_ngram=2,
        qwen3_8_next_ple_embed_dim=embed_dim * 4,
        qwen3_8_next_split_ngram_parts=num_shards,
        qwen3_8_next_eos_token_id=0,
        qwen3_8_next_ngram_rows_per_shard=rows_per_shard,
        qwen3_8_next_hf_checkpoint=str(hf_checkpoint),
    )


def _write_fake_ple_ckpt(ckpt_dir: Path, shards: list[torch.Tensor], weight_scale: torch.Tensor | None = None) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    prefix = "model.language_model.layers.1.ple.ple_embedding"
    tensors: dict[str, torch.Tensor] = {
        f"{prefix}.layer_multipliers": torch.tensor([1, 3, 7], dtype=torch.int64),
        f"{prefix}.ngram_heads_vocab_sizes": torch.tensor([4, 4, 4, 4], dtype=torch.int64),
        f"{prefix}.ngram_heads_offsets": torch.tensor([0, 4, 8, 12], dtype=torch.int64),
    }
    for i, shard in enumerate(shards):
        tensors[f"{prefix}.ngram_embedding.shard_{i}.weight"] = shard
    if weight_scale is not None:
        tensors[f"{prefix}.ngram_embedding.weight_scale"] = weight_scale

    shard_file = "model-00001-of-00001.safetensors"
    save_file(tensors, str(ckpt_dir / shard_file))
    index = {"metadata": {}, "weight_map": {k: shard_file for k in tensors}}
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")


def test_load_from_hf_bf16_shards(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "bf16_ckpt"
    s0 = torch.randn((8, 16), dtype=torch.bfloat16)
    s1 = torch.randn((8, 16), dtype=torch.bfloat16)
    _write_fake_ple_ckpt(ckpt_dir, [s0, s1])

    embed = ple.Qwen38NextFrozenNGramEmbedding(_make_config(ckpt_dir), layer_number=2)
    embed.load_from_hf(str(ckpt_dir))

    assert embed._loaded
    assert torch.equal(embed.table, torch.cat([s0, s1], dim=0))


def test_load_from_hf_fp8_shards_with_weight_scale(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "fp8_ckpt"
    s0 = torch.randn((8, 16), dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    s1 = torch.randn((8, 16), dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    scale = torch.tensor([0.25], dtype=torch.float32)
    _write_fake_ple_ckpt(ckpt_dir, [s0, s1], weight_scale=scale)

    embed = ple.Qwen38NextFrozenNGramEmbedding(_make_config(ckpt_dir), layer_number=2)
    embed.load_from_hf(str(ckpt_dir))

    expected = torch.cat([s0, s1], dim=0).to(torch.bfloat16) * scale.to(torch.bfloat16)
    assert embed._loaded
    assert torch.equal(embed.table, expected)


def test_load_from_hf_fp8_missing_weight_scale_raises(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "fp8_missing_scale"
    s0 = torch.randn((8, 16), dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    s1 = torch.randn((8, 16), dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    _write_fake_ple_ckpt(ckpt_dir, [s0, s1], weight_scale=None)

    embed = ple.Qwen38NextFrozenNGramEmbedding(_make_config(ckpt_dir), layer_number=2)
    with pytest.raises(RuntimeError, match="weight_scale is missing"):
        embed.load_from_hf(str(ckpt_dir))
