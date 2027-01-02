"""Megatron -> HF weight conversion for Qwen3.8-Flash-Next (Qwen4Exp).

Inverse of the HF -> mcore names in ``Qwen38NextBridge``; everything Qwen3.5-shaped
delegates to ``convert_qwen3_5_to_hf``.
"""

import re

import torch

from miles.backends.megatron_utils.megatron_to_hf.qwen3_5 import convert_qwen3_5_to_hf
from miles.utils.args.runtime import TrainerConfig

# mcore suffix (under decoder.layers.N.) -> HF suffix (under the HF layer prefix)
_HC_SUFFIX_MAPPING = {
    "self_attention_hyper_connection.hc_norm_weight": "attn_hyper_connection.hc_norm.weight",
    "self_attention_hyper_connection.input_mix_weight_down": "attn_hyper_connection.input_mix_weight_down.weight",
    "self_attention_hyper_connection.input_mix_weight_up": "attn_hyper_connection.input_mix_weight_up.weight",
    "self_attention_hyper_connection.block_inject_weight": "attn_hyper_connection.block_inject_weight.weight",
    "mlp_hyper_connection.hc_norm_weight": "mlp_hyper_connection.hc_norm.weight",
    "mlp_hyper_connection.input_mix_weight_down": "mlp_hyper_connection.input_mix_weight_down.weight",
    "mlp_hyper_connection.input_mix_weight_up": "mlp_hyper_connection.input_mix_weight_up.weight",
    "mlp_hyper_connection.block_inject_weight": "mlp_hyper_connection.block_inject_weight.weight",
    # the frozen n-gram table is not a parameter, so it never goes through weight sync
    "self_attention_hyper_connection.ple.key_proj.weight": "ple.key_proj.weight",
    "self_attention_hyper_connection.ple.value_proj.weight": "ple.value_proj.weight",
    "self_attention_hyper_connection.ple.conv1d_weight": "ple.conv1d.weight",
    "self_attention_hyper_connection.ple.norm_conv": "ple.norm_conv.weight",
    "self_attention_hyper_connection.ple.norm_key": "ple.norm_key.weight",
    "self_attention_hyper_connection.ple.norm_query": "ple.norm_query.weight",
    "self_attention.indexer.index_qk_proj.weight": "self_attn.indexer.index_qk_proj.weight",
    "self_attention.indexer.q_layernorm": "self_attn.indexer.q_layernorm.weight",
    "self_attention.indexer.k_layernorm": "self_attn.indexer.k_layernorm.weight",
}

# the final mixer's hc_norm stands in for decoder.final_layernorm
_HEAD_CONTRACTION_MAPPING = {
    "module.module.decoder.hc_head_contraction.hc_norm_weight": "model.language_model.hyper_connection_mixer.hc_norm.weight",
    "module.module.decoder.hc_head_contraction.input_mix_weight_down": "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
    "module.module.decoder.hc_head_contraction.input_mix_weight_up": "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
}

_MTP_DIRECT_MAPPING = {
    "enorm.weight": "mtp.pre_fc_norm_embedding.weight",
    "hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
    "e_proj.weight": "mtp.fc_embedding.weight",
    "h_proj.weight": "mtp.fc_hidden.weight",
    "hc_head_contraction.hc_norm_weight": "mtp.hyper_connection_mixer.hc_norm.weight",
    "hc_head_contraction.input_mix_weight_down": "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
    "hc_head_contraction.input_mix_weight_up": "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
}

# Qwen3.8-Next runs the replicated GDN, which holds these in HF's own layout rather than the
# head-sharded layer's group-major rows, so they skip the Qwen3.5 permutation
_HF_LAYOUT_GDN = ("self_attention.linear_attn.in_proj_qkv.weight", "self_attention.linear_attn.conv1d.weight")

_LAYER_PATTERN = re.compile(r"module\.module\.decoder\.layers\.(\d+)\.(.+)")
_MTP_LAYER_PATTERN = re.compile(r"(?:module\.module\.)?mtp\.layers\.(\d+)\.(.+)")


def convert_qwen3_8_next_to_hf(args: TrainerConfig, name: str, param: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
    mtp_match = _MTP_LAYER_PATTERN.match(name)
    if mtp_match:
        layer_idx, rest = mtp_match.groups()
        direct_hf = _MTP_DIRECT_MAPPING.get(rest)
        if direct_hf is not None:
            return [(direct_hf, param)]
        for inner in ("mtp_model_layer.", "transformer_layer."):
            if rest.startswith(inner):
                sub = rest[len(inner) :]
                hf_suffix = _HC_SUFFIX_MAPPING.get(sub)
                if hf_suffix is not None:
                    return [(f"mtp.layers.{layer_idx}.{hf_suffix}", param)]
                proxy_name = f"module.module.decoder.layers.{layer_idx}.{sub}"
                pairs = convert_qwen3_5_to_hf(args, proxy_name, param)
                return [
                    (
                        hf_name.replace(
                            f"model.language_model.layers.{layer_idx}.",
                            f"mtp.layers.{layer_idx}.",
                        ),
                        tensor,
                    )
                    for hf_name, tensor in pairs
                ]
        raise ValueError(f"Unknown Qwen3.8-Next MTP parameter name: {name}")

    if name in _HEAD_CONTRACTION_MAPPING:
        return [(_HEAD_CONTRACTION_MAPPING[name], param)]

    match = _LAYER_PATTERN.match(name)
    if match:
        layer_idx, rest = match.groups()
        hf_suffix = _HC_SUFFIX_MAPPING.get(rest)
        if hf_suffix is not None:
            return [(f"model.language_model.layers.{layer_idx}.{hf_suffix}", param)]
        if rest in _HF_LAYOUT_GDN:
            hf_rest = rest[len("self_attention.") :]
            return [(f"model.language_model.layers.{layer_idx}.{hf_rest}", param)]

    return convert_qwen3_5_to_hf(args, name, param)
