from miles.backends.megatron_utils.megatron_to_hf.muse_glimmer import convert_muse_glimmer_to_hf

from . import deepseekv4, glm5_next, inkling
from .deepseekv3 import convert_deepseekv3_to_hf
from .deepseekv4 import convert_deepseekv4_to_hf, hyper_connection_alpha_group
from .deepseekv4_1 import convert_deepseekv4_1_to_hf
from .ergo import convert_ergo_to_hf
from .glm4 import convert_glm4_to_hf
from .glm4moe import convert_glm4moe_to_hf
from .glm5_next import convert_glm5_next_to_hf
from .inkling import convert_inkling_to_hf, inkling_piece_group
from .inkling2 import convert_inkling2_to_hf
from .kimi_k3 import convert_kimi_k3_to_hf
from .kimi_vl import convert_kimi_k25_to_hf, convert_kimivl_to_hf
from .llama import convert_llama_to_hf
from .mimo import convert_mimo_to_hf
from .minimax_m3 import convert_minimax_m3_to_hf
from .muse_spark import convert_muse_spark_1x_to_hf
from .processors import quantize_params, remove_padding
from .qwen2 import convert_qwen2_to_hf
from .qwen3_5 import convert_qwen3_5_to_hf
from .qwen3_8_next import convert_qwen3_8_next_to_hf
from .qwen3_next import convert_qwen3_next_to_hf
from .qwen3moe import convert_qwen3moe_to_hf


# TODO unify w/ `convert_to_hf`
def postprocess_hf_param(args, megatron_param_name, hf_param_name, param):
    param = remove_padding(megatron_param_name, param, args.backend.vocab_size)
    # TODO support quant
    return param


# TODO optimize code details
def convert_to_hf(args, model_name, name, param, quantization_config=None, packed_weight_basenames=None):
    param = remove_padding(name, param, args.backend.vocab_size)

    converted_named_tensors = _convert_to_hf_core(args, model_name, name, param)

    return quantize_params(args, name, converted_named_tensors, quantization_config, packed_weight_basenames)


# TODO optimize code details
def converter_model_name(args, hf_config) -> str:
    """The model name the converters dispatch on."""
    return type(hf_config).__name__.lower() if args.model_name is None else args.model_name


def convert_to_hf_names(args, model_name, name, param) -> list[str]:
    """HF weight names the converter gives a Megatron param; ``param`` may be a meta tensor of its global shape."""
    return [hf_name for hf_name, _ in _convert_to_hf_core(args, model_name, name, param)]


def conversion_piece_group(name: str) -> str | None:
    """The HF tensor a Megatron param is one piece of, for converters that build one tensor from several params
    (Inkling's gate and shared experts, the hyper-connection alphas); None for any other param."""
    return inkling_piece_group(name) or hyper_connection_alpha_group(name)


def pending_conversion_pieces() -> list:
    """Groups a converter holds pieces of without having built their tensor yet."""
    return [*inkling._ACC._buckets, *deepseekv4._PENDING_ALPHAS, *glm5_next._hc_scale_buffers]


def _convert_to_hf_core(args, model_name, name, param):
    model_name = model_name.lower()
    if model_name in {"museglimmerconfig", "muse_glimmer"}:
        converted_named_tensors = convert_muse_glimmer_to_hf(args.backend, name, param)
    elif model_name in {"musesparkconfig", "muse_spark"}:
        converted_named_tensors = convert_muse_spark_1x_to_hf(args, name, param)
    elif "glm5_next" in model_name or "glm5next" in model_name:
        converted_named_tensors = convert_glm5_next_to_hf(args.backend, name, param)
    elif (
        "glm4moelite" in model_name
        or "deepseekv3" in model_name
        or "glmmoedsa" in model_name
        or "glm_moe_dsa" in model_name
    ):
        converted_named_tensors = convert_deepseekv3_to_hf(args.backend, name, param)
    elif "glm4moe" in model_name:
        converted_named_tensors = convert_glm4moe_to_hf(args.backend, name, param)
    elif "glm4" in model_name:
        converted_named_tensors = convert_glm4_to_hf(args.backend, name, param)
    elif "qwen3moe" in model_name:
        converted_named_tensors = convert_qwen3moe_to_hf(args.backend, name, param)
    elif "qwen3next" in model_name:
        converted_named_tensors = convert_qwen3_next_to_hf(args, name, param)
    elif any(alias in model_name for alias in ("qwen3_8_next", "qwen4_exp", "qwen4_moe", "qwen4moe", "qwen3.8_next")):
        converted_named_tensors = convert_qwen3_8_next_to_hf(args, name, param)
    elif "qwen3_5" in model_name or "qwen3_6" in model_name:
        converted_named_tensors = convert_qwen3_5_to_hf(args, name, param)
    elif "qwen2" in model_name or "qwen3" in model_name:
        converted_named_tensors = convert_qwen2_to_hf(args.backend, name, param)
    elif "deepseekv41" in model_name:
        converted_named_tensors = convert_deepseekv4_1_to_hf(args, name, param)
    elif "deepseekv4" in model_name:
        converted_named_tensors = convert_deepseekv4_to_hf(args, name, param)
    elif "inkling2" in model_name:
        converted_named_tensors = convert_inkling2_to_hf(args, name, param)
    elif "inkling" in model_name:
        converted_named_tensors = convert_inkling_to_hf(args, name, param)
    elif "llama" in model_name:
        converted_named_tensors = convert_llama_to_hf(args.backend, name, param)
    elif "minimax_m3" in model_name:
        converted_named_tensors = convert_minimax_m3_to_hf(args.backend, name, param)
    elif "mimo" in model_name:
        converted_named_tensors = convert_mimo_to_hf(args.backend, name, param)
    elif "kimi_k3" in model_name:
        converted_named_tensors = convert_kimi_k3_to_hf(args, name, param)
    elif "ergo" in model_name:
        converted_named_tensors = convert_ergo_to_hf(args, name, param)
    elif "kimivl" in model_name:
        converted_named_tensors = convert_kimivl_to_hf(args.backend, name, param)
    elif "kimi_k25" in model_name or "kimik25" in model_name:
        converted_named_tensors = convert_kimi_k25_to_hf(args.backend, name, param)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return converted_named_tensors


def convert_lora_to_hf(args, model_name, name, param):
    """Convert Megatron LoRA parameter to HuggingFace PEFT format.

    .. deprecated::
        This function uses hardcoded string replacements that do NOT correctly
        handle fused layers (e.g. linear_qkv -> q/k/v_proj, linear_fc1 ->
        gate/up_proj). Use ``AutoBridge.export_adapter_weights`` instead, which
        properly splits fused adapter weights and handles TP gathering.

    Megatron format: module.module.decoder.layers.0.self_attention.linear_qkv.adapter.linear_in.weight
    HF PEFT format:  base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight
    """
    import warnings

    warnings.warn(
        "convert_lora_to_hf uses incorrect hardcoded name mapping for fused layers. "
        "Use AutoBridge.export_adapter_weights instead.",
        DeprecationWarning,
        stacklevel=2,
    )

    # Determine lora_A vs lora_B
    if ".linear_in." in name or ".lora_A." in name:
        lora_suffix = "lora_A.weight"
    elif ".linear_out." in name or ".lora_B." in name:
        lora_suffix = "lora_B.weight"
    else:
        return [(name, param)]

    # Convert Megatron naming to HF PEFT naming
    hf_name = name
    hf_name = hf_name.replace("module.module.", "base_model.model.")
    hf_name = hf_name.replace(".decoder.layers.", ".model.layers.")
    hf_name = hf_name.replace(".self_attention.linear_qkv", ".self_attn.q_proj")
    hf_name = hf_name.replace(".self_attention.linear_proj", ".self_attn.o_proj")
    hf_name = hf_name.replace(".mlp.linear_fc1", ".mlp.gate_proj")
    hf_name = hf_name.replace(".mlp.linear_fc2", ".mlp.down_proj")

    hf_name = hf_name.replace(".adapter.linear_in.weight", f".{lora_suffix}")
    hf_name = hf_name.replace(".adapter.linear_out.weight", f".{lora_suffix}")
    hf_name = hf_name.replace(".lora_A.weight", f".{lora_suffix}")
    hf_name = hf_name.replace(".lora_B.weight", f".{lora_suffix}")

    return [(hf_name, param)]
