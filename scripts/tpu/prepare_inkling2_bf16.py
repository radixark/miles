"""Build an eight-layer, 64-expert text policy from the local Inkling-2-Small release."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from sglang.srt.configs.inkling2 import Inkling2MMConfig
from torchtitan.config.parallelism import ParallelismConfig

from miles.backends.torchtitan_utils.models import inkling2
from miles_plugins.models.inkling2.quantization import dequantize_nvfp4

TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"]


def slice_config(source: Path, *, narrow=False):
    original = json.loads((source / "config.json").read_text())
    text = original["text_config"]
    if (
        original["model_type"] != "inkling2"
        or text.get("loop_config") is not None
        or text["num_hidden_layers"] < 8
        or text["n_routed_experts"] < 64
    ):
        raise ValueError("Expected an Inkling2 checkpoint with at least eight layers and 64 experts")
    text.update(
        num_hidden_layers=8, local_layer_ids=[i for i in text["local_layer_ids"] if i < 8], n_routed_experts=64
    )
    if narrow:
        text.update(
            num_attention_heads=8,
            num_key_value_heads=4,
            swa_num_attention_heads=8,
            swa_num_key_value_heads=4,
            hidden_size=512,
            intermediate_size=256,
        )
    cfg = Inkling2MMConfig(text_config=text, dtype="bfloat16", eos_token_id=original["eos_token_id"])
    cfg.architectures = ["Inkling2ForConditionalGeneration"]
    cfg.text_config.architectures = cfg.architectures
    return cfg


def write_assets(source, output, cfg, state):
    output.mkdir(parents=True, exist_ok=False)
    for name in TOKENIZER_FILES:
        shutil.copyfile(source / name, output / name)
    (output / "config.json").write_text(json.dumps(cfg.to_dict()))
    index = {}
    # Bound the working set of an individual safetensors writer to one projection or the dense weights.
    dense = {k: v for k, v in state.items() if ".experts." not in k}
    shards = [dense] + [{k: v} for k, v in state.items() if k not in dense]
    for i, tensors in enumerate(shards, 1):
        shard = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        save_file(tensors, output / shard, metadata={"format": "pt"})
        index.update(dict.fromkeys(tensors, shard))
    metadata = {"total_size": sum(w.nbytes for w in state.values())}
    (output / "model.safetensors.index.json").write_text(json.dumps({"metadata": metadata, "weight_map": index}))


def prepare(source: Path, output: Path):
    cfg = slice_config(source)
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    spec = inkling2.build_model_config(
        "small", hf_config=cfg, parallelism=ParallelismConfig(), seq_len=2048, attn_backend="flex"
    )
    with torch.device("meta"):
        expected = inkling2.Inkling2Weights(spec, None).to_hf(spec.build().state_dict())

    def read(name):
        with safe_open(source / index[name], framework="pt") as shard:
            if ".mlp." in name and not name.endswith("_outer_scale_denominator"):
                return shard.get_slice(name)[: cfg.text_config.n_routed_experts]
            return shard.get_tensor(name)

    state = {}
    for name, target in expected.items():
        value = read(name)
        # The first eight layers use NVFP4. Decode one expert at a time, retaining interleaved gate/up rows.
        if ".experts." in name and value.dtype == torch.uint8:
            scales, amax, denominator = (
                read(name + suffix) for suffix in ("_scale", "_amax", "_outer_scale_denominator")
            )
            decoded = torch.empty_like(target, device="cpu", dtype=torch.bfloat16)
            for i in range(len(decoded)):
                decoded[i] = dequantize_nvfp4(value[i], scales[i], amax[i], denominator)
            value = decoded
        if value.shape != target.shape or value.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"Unexpected Inkling2 source tensor {name} {value.shape} {value.dtype}")
        state[name] = value
    write_assets(source, output, cfg, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
