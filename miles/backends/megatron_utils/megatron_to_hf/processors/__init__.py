import torch

from miles.utils.mxfp4 import MXFP4_GROUP_SIZE, dequantize_mxfp4_rows, is_mxfp4_compressed_target

from .padding_remover import remove_padding
from .quantizer_compressed_tensors import quantize_params_compressed_tensors
from .quantizer_fp8 import is_kept_in_high_precision, quantize_params_fp8
from .quantizer_inkling2 import quantize_params_inkling2
from .quantizer_mxfp4 import is_routed_expert_param, quantize_expert_slab_params_mxfp4, quantize_params_mxfp4
from .quantizer_mxfp8 import quantize_params_mxfp8, quantize_routed_expert_params_mxfp8
from .quantizer_nvfp4 import quantize_params_nvfp4

__all__ = [
    "remove_padding",
    "quantize_param",
    "quantize_params_fp8",
    "quantize_params_inkling2",
    "quantize_params_mxfp4",
    "quantize_params_mxfp8",
    "quantize_params_nvfp4",
    "quantize_params_compressed_tensors",
]


def _is_packed_mxfp4_expert(name: str, param) -> bool:
    return (
        isinstance(param, torch.Tensor)
        and name.endswith(".weight")
        and param.dtype == torch.uint8
        and ".experts." in name
    )


def quantize_params(args, megatron_name, converted_named_params, quantization_config, packed_weight_basenames=None):
    # Trainers using frozen packed MXFP4 experts (uint8) must dequantize any tensor not passed through
    # directly as compressed-tensors MXFP4 (e.g. BF16 rollout, FP8/NVFP4 re-quantization, or an expert
    # left unquantized in the target checkpoint's packed_weight_basenames).
    is_mxfp4_compressed_target_cfg = is_mxfp4_compressed_target(quantization_config)

    def _passthrough_mxfp4(name: str) -> bool:
        return (
            is_mxfp4_compressed_target_cfg
            and packed_weight_basenames is not None
            and name.removesuffix(".weight") in packed_weight_basenames
        )

    if any(
        _is_packed_mxfp4_expert(name, param) and not _passthrough_mxfp4(name) for name, param in converted_named_params
    ):
        converted_named_params = [
            (
                (name, dequantize_mxfp4_rows(param, MXFP4_GROUP_SIZE))
                if _is_packed_mxfp4_expert(name, param) and not _passthrough_mxfp4(name)
                else (name, param)
            )
            for name, param in converted_named_params
        ]
    if quantization_config is None:
        return converted_named_params
    elif quantization_config["quant_method"] == "fp8":
        routed_expert_format = getattr(
            args, "rollout_routed_expert_format", None
        )  # config-access-exempt: offline checkpoint converters pass namespaces without rollout fields
        if (
            routed_expert_format is not None
            and is_routed_expert_param(megatron_name)
            and not any(is_kept_in_high_precision(name, quantization_config) for name, _ in converted_named_params)
        ):
            if routed_expert_format == "mxfp4":
                return quantize_params_mxfp4(converted_named_params)
            return quantize_routed_expert_params_mxfp8(converted_named_params)
        return quantize_params_fp8(args, megatron_name, converted_named_params, quantization_config)
    elif quantization_config["quant_method"] == "mxfp8":
        return quantize_params_mxfp8(args, megatron_name, converted_named_params, quantization_config)
    elif quantization_config["quant_method"] == "mxfp4":
        return quantize_expert_slab_params_mxfp4(megatron_name, converted_named_params)
    elif (
        quantization_config["quant_method"] == "modelopt"
        and quantization_config.get("quant_algo") == "MIXED_PRECISION"
    ):
        return _quantize_params_modelopt_mixed(args, megatron_name, converted_named_params, quantization_config)
    elif quantization_config.get("quant_algo") == "NVFP4" or quantization_config["quant_method"] == "nvfp4":
        return quantize_params_nvfp4(args, megatron_name, converted_named_params, quantization_config)
    elif quantization_config["quant_method"] == "inkling2":
        return quantize_params_inkling2(converted_named_params, quantization_config)
    elif quantization_config["quant_method"] == "compressed-tensors":
        assert (
            packed_weight_basenames is not None
        ), "compressed-tensors quantization needs the checkpoint's packed weight names"
        return quantize_params_compressed_tensors(converted_named_params, quantization_config, packed_weight_basenames)


def _quantize_params_modelopt_mixed(args, megatron_name, converted_named_params, quantization_config):
    """Each module in ``quantized_layers`` takes its own quant_algo; every other weight stays unquantized."""

    def quant_algo(name: str) -> str | None:
        module = name.removesuffix(".weight")
        if ".mlp.experts." in module:
            module = module.split(".experts.", 1)[0] + ".experts"
        return (quantization_config["quantized_layers"].get(module) or {}).get("quant_algo")

    algos = {quant_algo(name) for name, _ in converted_named_params}
    if algos <= {None}:
        return converted_named_params
    if algos == {"NVFP4"} and is_routed_expert_param(megatron_name):
        return quantize_params_nvfp4(args, megatron_name, converted_named_params, {"quant_algo": "NVFP4"})
    if algos == {"FP8"} and not is_routed_expert_param(megatron_name):
        return [named for name, weight in converted_named_params for named in _quantize_fp8_per_tensor(name, weight)]
    raise NotImplementedError(f"ModelOpt {algos} is not supported for {megatron_name}")


def _quantize_fp8_per_tensor(name: str, weight: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
    """The weight and its scale. The engine keeps its input_scale, which comes from calibration, not from weights."""
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    scale = weight.abs().amax().float().clamp(min=1e-12) / fp8_max
    quantized = (weight.float() / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return [(name, quantized), (name.replace(".weight", ".weight_scale"), scale)]
