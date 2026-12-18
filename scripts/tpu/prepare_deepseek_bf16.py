"""Materialize a common BF16 checkpoint for the TPU trainer and rollout engine."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tools.convert_mimo_v2_to_bf16 import FP8_BLOCK, dequant_fp8_block, dequant_mxfp4


def _unquantize_config(config):
    family = config["model_type"]
    if family == "kimi_k3":
        quant = config["text_config"].pop("quantization_config")
        if quant["format"] != "mxfp4-pack-quantized":
            raise ValueError("Expected Kimi K3 MXFP4 expert weights")
    else:
        quant = config.pop("quantization_config")
        if (
            family not in {"deepseek_v3", "deepseek_v4", "glm5_next"}
            or quant["quant_method"] != "fp8"
            or quant["weight_block_size"] != [FP8_BLOCK, FP8_BLOCK]
        ):
            raise ValueError("Expected a supported 128x128 block FP8 checkpoint")
        config.pop("auto_map", None)
    return family


def _convert(key, tensor, config, load):
    family = config["model_type"]
    if tensor.dtype == torch.float8_e4m3fn:
        scale = key.removesuffix("weight") + "scale" if family == "deepseek_v4" else key + "_scale_inv"
        return dequant_fp8_block(tensor, load(scale))
    if family == "deepseek_v4" and tensor.dtype == torch.int8 and ".experts." in key:
        # DeepSeek stores two E2M1 values per byte, with one E8M0 exponent per 32 values.
        scale = load(key.removesuffix("weight") + "scale")
        return dequant_mxfp4(tensor, scale.view(torch.uint8))
    if family == "kimi_k3":
        if key.endswith(".weight_packed"):
            return dequant_mxfp4(tensor, load(key.removesuffix("_packed") + "_scale"))
        if key.endswith(".self_attn.A_log"):
            # Only the quantized format pads the 96 KDA heads to 128.
            heads = config["text_config"]["linear_attn_config"]["num_heads"]
            return tensor[:heads].clone()
    return tensor


def prepare(src: Path, dst: Path, *, kimi_experts: int | None = None) -> None:
    config = json.loads((src / "config.json").read_text())
    family = _unquantize_config(config)
    if kimi_experts is not None:
        if family != "kimi_k3":
            raise ValueError("Expert selection is only supported for Kimi K3")
        text = config["text_config"]
        if not text["num_experts_per_token"] <= kimi_experts <= text["num_experts"]:
            raise ValueError("Kimi expert count must cover top-k and fit the source bank")
        text["num_experts"] = kimi_experts
    if dst.is_dir():
        if family == "kimi_k3":
            cached = json.loads((dst / "config.json").read_text())
            if cached["text_config"]["num_experts"] != config["text_config"]["num_experts"]:
                raise ValueError("Cached Kimi expert count differs from the requested bank")
        return
    index_name = "model.safetensors.index.json"
    source = json.loads((src / index_name).read_text())["weight_map"]

    def load(key):
        # A scale may be stored in a different shard from its weight.
        with safe_open(src / source[key], framework="pt") as tensors:
            return tensors.get_tensor(key)

    weights = {}
    total = 0
    with TemporaryDirectory(dir=dst.parent) as tmp:
        out = Path(tmp)
        for name in sorted(set(source.values())):
            shard = {}
            with safe_open(src / name, framework="pt") as tensors:
                for key in tensors.keys():
                    if source.get(key) != name:
                        continue
                    if key.endswith((".weight_scale_inv", ".weight_scale")) or (
                        family == "deepseek_v4" and key.endswith(".scale")
                    ):
                        continue
                    if kimi_experts is not None and ".experts." in key:
                        # Preserve IDs and skip the unselected experts before dequantization.
                        expert = int(key.split(".experts.")[1].split(".")[0])
                        if expert >= kimi_experts:
                            continue
                    tensor = _convert(key, tensors.get_tensor(key), config, load)
                    if kimi_experts is not None and key.endswith(
                        (".block_sparse_moe.gate.weight", ".block_sparse_moe.gate.e_score_correction_bias")
                    ):
                        tensor = tensor[:kimi_experts].clone()
                    target = key.removesuffix("_packed")
                    if target in weights:
                        raise ValueError(f"Duplicate output tensor {target}")
                    total += tensor.nbytes
                    weights[target] = name
                    shard[target] = tensor
                if shard:
                    save_file(shard, out / name, metadata={"format": "pt"})
            del shard
        for path in src.iterdir():
            if path.is_file() and path.name not in {"config.json", index_name} and path.suffix != ".safetensors":
                shutil.copyfile(path, out / path.name)
        (out / "config.json").write_text(json.dumps(config))
        (out / index_name).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weights}))
        out.rename(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--kimi-experts", type=int)
    args = parser.parse_args()
    prepare(args.src, args.dst, kimi_experts=args.kimi_experts)
