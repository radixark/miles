"""Convert gathered Glimmer MCore weights to the original multimodal checkpoint namespace."""

import re

import torch

from miles.backends.megatron_utils.misc_utils import strip_param_name_prefix
from miles_plugins.models.muse_glimmer.weight_mapping import GlimmerQKVG

_TEXT = "model.language_model"
_LAYER_NAMES = {
    "input_layernorm": "input_layernorm",
    "self_attention.post_layernorm": "post_attention_layernorm",
    "pre_mlp_layernorm": "pre_feedforward_layernorm",
    "mlp.post_layernorm": "post_feedforward_layernorm",
    "self_attention.linear_proj": "self_attn.o_proj",
    "mlp.linear_fc2": "mlp.down_proj",
}


def convert_muse_glimmer_to_hf(config, name: str, param: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
    name = strip_param_name_prefix(name)
    if name.startswith(("vision_tower.", "vision_adapter.", "vision_projection.")):
        return [(f"model.{name}", param)]
    if name == "embedding.word_embeddings.weight":
        return [(f"{_TEXT}.embed_tokens.weight", param)]
    if name == "output_layer.weight":
        return [("lm_head.weight", param)]
    if name == "decoder.final_norm.weight":
        return [(f"{_TEXT}.norm.weight", param)]

    match = re.fullmatch(r"decoder\.layers\.(\d+)\.(.+)\.weight", name)
    if match:
        index, module = match.groups()
        prefix = f"{_TEXT}.layers.{index}"
        if module in _LAYER_NAMES:
            return [(f"{prefix}.{_LAYER_NAMES[module]}.weight", param)]
        if module == "self_attention.linear_qkv":
            layout = GlimmerQKVG(config.num_attention_heads, config.num_query_groups, config.kv_channels)
            return [
                (f"{prefix}.self_attn.{leaf}_proj.weight", part)
                for leaf, part in zip(layout.rows, layout.split_weight(param), strict=True)
            ]
        if module == "mlp.linear_fc1":
            gate, up = param.split(config.ffn_hidden_size, dim=0)
            return [(f"{prefix}.mlp.gate_proj.weight", gate), (f"{prefix}.mlp.up_proj.weight", up)]
    raise ValueError(f"Unknown Muse Glimmer parameter: {name}")
