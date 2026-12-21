# Adapt from https://github.com/alibaba/Pai-Megatron-Patch/blob/2b201af08336dea0403df7c6b497c964cf5a2e75/toolkits/model_checkpoints_convertor/deepseek/fp8_cast_bf16.py
import json
import os
import shutil
from argparse import ArgumentParser
from glob import glob
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tqdm import tqdm

FP8_BLOCK = 128


def dequant_fp8_block(weight: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    rows, cols = weight.shape
    scale = scale_inv.float().repeat_interleave(FP8_BLOCK, dim=0)[:rows].repeat_interleave(FP8_BLOCK, dim=1)
    return (weight.float() * scale[:, :cols]).to(torch.bfloat16)


def weight_dequant(x: torch.Tensor, s: torch.Tensor, block_size: int = FP8_BLOCK) -> torch.Tensor:
    import triton
    import triton.language as tl

    @triton.jit
    def weight_dequant_kernel(x_ptr, s_ptr, y_ptr, M, N, BLOCK_SIZE: tl.constexpr):
        pid_m = tl.program_id(axis=0)
        pid_n = tl.program_id(axis=1)
        n = tl.cdiv(N, BLOCK_SIZE)
        offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        offs = offs_m[:, None] * N + offs_n[None, :]
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
        s = tl.load(s_ptr + pid_m * n + pid_n)
        y = x * s
        tl.store(y_ptr + offs, y, mask=mask)

    assert x.is_contiguous() and s.is_contiguous()
    assert x.dim() == 2 and s.dim() == 2
    M, N = x.size()
    y = torch.empty_like(x, dtype=torch.get_default_dtype())

    def grid(meta):
        return (triton.cdiv(M, meta["BLOCK_SIZE"]), triton.cdiv(N, meta["BLOCK_SIZE"]))

    weight_dequant_kernel[grid](x, s, y, M, N, BLOCK_SIZE=block_size)
    return y


def cast_fp8_to_bf16_cpu(
    fp8_path: str | Path,
    bf16_path: str | Path,
    *,
    strip_quant_config: bool = False,
    strip_auto_map: bool = False,
) -> None:
    """Dequantize a 128x128 block-FP8 checkpoint to BF16 on CPU, exposing `bf16_path` atomically."""
    src, dst = Path(fp8_path), Path(bf16_path)
    if dst.is_dir():
        return
    config = json.loads((src / "config.json").read_text())
    quant = config.pop("quantization_config") if strip_quant_config else config["quantization_config"]
    if quant["quant_method"] != "fp8" or quant["weight_block_size"] != [FP8_BLOCK, FP8_BLOCK]:
        raise ValueError(f"Expected 128x128 block FP8 quantization_config, got {quant!r}")
    if strip_auto_map:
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
                        # Scale blocks and weights need not share a shard after pruning.
                        scale_key = f"{key}_scale_inv"
                        with safe_open(src / source[scale_key], framework="pt") as scales:
                            tensor = dequant_fp8_block(tensor, scales.get_tensor(scale_key))
                    total += tensor.nbytes
                    shard[key] = tensor
            save_file(shard, out / name, metadata={"format": "pt"})
        for path in src.iterdir():
            if path.name.startswith(".") or path.suffix == ".safetensors":
                continue
            if path.name in ("config.json", index_name):
                continue
            if path.is_file():
                shutil.copyfile(path, out / path.name)
        (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (out / index_name).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weights}, indent=2))
        out.rename(dst)


def main(fp8_path, bf16_path):
    from param_name_remap import get_param_name_remap

    torch.set_default_dtype(torch.bfloat16)
    os.makedirs(bf16_path, exist_ok=True)
    os.system("cp -rf " + fp8_path + "/config.json " + bf16_path)
    os.system("cp -rf " + fp8_path + "/*.py " + bf16_path)
    os.system("cp -rf " + fp8_path + "/tokenizer* " + bf16_path)
    os.system("cp -rf " + fp8_path + "/chat_template* " + bf16_path)
    model_index_file = os.path.join(fp8_path, "model.safetensors.index.json")
    with open(model_index_file) as f:
        model_index = json.load(f)
    weight_map_raw = model_index["weight_map"]

    remap = get_param_name_remap(os.path.join(fp8_path, "config.json"), weight_map_raw)
    weight_map_renamed = {}
    raw_name_by_renamed = {}
    for raw_name, file_name in weight_map_raw.items():
        renamed_name = remap(raw_name)
        assert renamed_name not in raw_name_by_renamed, (
            f"Remapped tensor name collision: {renamed_name} from "
            f"{raw_name} and {raw_name_by_renamed[renamed_name]}"
        )
        weight_map_renamed[renamed_name] = file_name
        raw_name_by_renamed[renamed_name] = raw_name

    # Cache for loaded safetensor files
    loaded_files = {}
    fp8_weight_names = []

    # Helper function to get tensor from the correct file
    def get_tensor(tensor_name):
        raw_tensor_name = raw_name_by_renamed[tensor_name]
        file_name = weight_map_raw[raw_tensor_name]
        if file_name not in loaded_files:
            file_path = os.path.join(fp8_path, file_name)
            loaded_files[file_name] = load_file(file_path, device="cuda")

        return loaded_files[file_name][raw_tensor_name]

    safetensor_files = list(glob(os.path.join(fp8_path, "*.safetensors")))
    safetensor_files.sort()
    for safetensor_file in tqdm(safetensor_files):
        print(f"Handling file: {safetensor_file}")
        file_name = os.path.basename(safetensor_file)
        current_state_dict = load_file(safetensor_file, device="cuda")
        loaded_files[file_name] = current_state_dict

        new_state_dict = {}
        for weight_name_raw, weight in current_state_dict.items():
            weight_name = remap(weight_name_raw)

            if weight_name.endswith("_scale_inv"):
                continue
            elif weight.element_size() == 1:  # FP8 weight
                scale_inv_name = f"{weight_name}_scale_inv"
                try:
                    # Get scale_inv from the correct file
                    scale_inv = get_tensor(scale_inv_name)
                except KeyError:
                    print(f"Warning: Missing scale_inv tensor for {weight_name}, skipping conversion")
                    new_state_dict[weight_name] = weight
                else:
                    fp8_weight_names.append(weight_name)
                    new_state_dict[weight_name] = weight_dequant(weight, scale_inv.float())
            else:
                new_state_dict[weight_name] = weight

        new_safetensor_file = os.path.join(bf16_path, file_name)
        save_file(new_state_dict, new_safetensor_file)

        # Memory management: keep only the 2 most recently used files
        if len(loaded_files) > 2:
            oldest_file = next(iter(loaded_files))
            del loaded_files[oldest_file]
            torch.cuda.empty_cache()

    # Update model index
    new_model_index_file = os.path.join(bf16_path, "model.safetensors.index.json")
    for weight_name in fp8_weight_names:
        scale_inv_name = f"{weight_name}_scale_inv"
        if scale_inv_name in weight_map_renamed:
            weight_map_renamed.pop(scale_inv_name)
    with open(new_model_index_file, "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map_renamed}, f, indent=2)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--input-fp8-hf-path", type=str, required=True)
    parser.add_argument("--output-bf16-hf-path", type=str, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--strip-quant-config", action="store_true")
    parser.add_argument("--strip-auto-map", action="store_true")
    args = parser.parse_args()
    if args.device == "cpu":
        cast_fp8_to_bf16_cpu(
            args.input_fp8_hf_path,
            args.output_bf16_hf_path,
            strip_quant_config=args.strip_quant_config,
            strip_auto_map=args.strip_auto_map,
        )
    else:
        main(args.input_fp8_hf_path, args.output_bf16_hf_path)
