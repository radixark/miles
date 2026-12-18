"""Materialize one BF16 policy for both TPU processes from a pinned DeepSeek V3/R1 FP8 subset."""

import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tools.convert_mimo_v2_to_bf16 import FP8_BLOCK, dequant_fp8_block


def prepare(src: Path, dst: Path) -> None:
    # Both prepare and train run this step. Only expose a directory once the entire snapshot is complete.
    if dst.is_dir():
        return
    config = json.loads((src / "config.json").read_text())
    quant = config.pop("quantization_config")
    if (
        config["model_type"] != "deepseek_v3"
        or quant["quant_method"] != "fp8"
        or quant["weight_block_size"] != [FP8_BLOCK, FP8_BLOCK]
    ):
        raise ValueError("Expected a DeepSeek V3 checkpoint with 128x128 block FP8")
    # Use the installed Transformers implementation for the dequantized checkpoint.
    config.pop("auto_map", None)
    index_name = "model.safetensors.index.json"
    source = json.loads((src / index_name).read_text())["weight_map"]
    weights = {key: name for key, name in source.items() if not key.endswith(".weight_scale_inv")}
    total = 0
    with TemporaryDirectory(dir=dst.parent) as tmp:
        out = Path(tmp)
        for name in sorted(set(weights.values())):
            shard = {}
            with safe_open(src / name, framework="pt") as tensors:
                for key in tensors.keys():
                    if key not in weights:
                        continue
                    tensor = tensors.get_tensor(key)
                    if tensor.dtype == torch.float8_e4m3fn:
                        # Scale blocks and weights need not share a shard after depth pruning.
                        scale = f"{key}_scale_inv"
                        with safe_open(src / source[scale], framework="pt") as scales:
                            tensor = dequant_fp8_block(tensor, scales.get_tensor(scale))
                    total += tensor.nbytes
                    shard[key] = tensor
                save_file(shard, out / name, metadata={"format": "pt"})
        for name in ("tokenizer_config.json", "tokenizer.json", "generation_config.json"):
            shutil.copyfile(src / name, out / name)
        (out / "config.json").write_text(json.dumps(config))
        (out / index_name).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weights}))
        out.rename(dst)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
