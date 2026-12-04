"""Megatron -> HF weight-update conversion for GLM-5.3-Flash, the inverse of `miles_plugins/mbridge/glm5_next.py`.

DSA indexer names are mapped here, not in `convert_deepseekv3_to_hf`, so its rope-interleave half-swap never runs
(`qk_rope_head_dim == 0`). The three `alpha_*` of one mHC site arrive on the same rank and are buffered until they
can be emitted as one `hc_*_scale` tensor. Names are the checkpoint's: the text stack under `model.language_model.`.
"""

import re
from functools import lru_cache
from pathlib import Path

import torch

from .deepseekv3 import convert_deepseekv3_to_hf

_KDA_SUFFIX_MAPPING = {
    f"self_attention.kda.{weight_name}": f"self_attn.{weight_name}"
    for weight_name in [
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "b_proj.weight",
        "f_a_proj.weight",
        "f_b_proj.weight",
        "g_a_proj.weight",
        "g_b_proj.weight",
        "A_log",
        "dt_bias",
        "o_norm.weight",
        "o_proj.weight",
    ]
}

_INDEXER_SUFFIX_MAPPING = {
    "self_attention.wq_b.weight": "self_attn.indexer.wq_b.weight",
    "self_attention.wk.weight": "self_attn.indexer.wk.weight",
    "self_attention.weights_proj.weight": "self_attn.indexer.weights_proj.weight",
    "self_attention.k_norm.weight": "self_attn.indexer.k_norm.weight",
    "self_attention.k_norm.bias": "self_attn.indexer.k_norm.bias",
    "self_attention.index_kpool_compress_gate": "self_attn.indexer.index_kpool_compress_gate",
    "self_attention.index_kpool_compress_ape": "self_attn.indexer.index_kpool_compress_ape",
}

_HC_SUFFIX_MAPPING = {
    "self_attention_hyper_connection.mapping_proj.weight": "hc_attn_fn",
    "self_attention_hyper_connection.bias": "hc_attn_base",
    "mlp_hyper_connection.mapping_proj.weight": "hc_ffn_fn",
    "mlp_hyper_connection.bias": "hc_ffn_base",
}

_HC_ALPHA_ORDER = ("alpha_pre", "alpha_post", "alpha_res")
_HC_SITE_TO_SCALE = {
    "self_attention_hyper_connection": "hc_attn_scale",
    "mlp_hyper_connection": "hc_ffn_scale",
}

_LAYER_PATTERN = re.compile(r"module\.module\.decoder\.layers\.(\d+)\.(.+)")
_HC_ALPHA_PATTERN = re.compile(
    r"(self_attention_hyper_connection|mlp_hyper_connection)\.(alpha_pre|alpha_post|alpha_res)$"
)

_hc_scale_buffers: dict[tuple[str, str], dict[str, torch.Tensor]] = {}


def _convert_hc_scale(layer_idx: str, site: str, alpha_name: str, param: torch.Tensor):
    buffer = _hc_scale_buffers.setdefault((layer_idx, site), {})
    buffer[alpha_name] = param
    if len(buffer) < len(_HC_ALPHA_ORDER):
        return []
    _hc_scale_buffers.pop((layer_idx, site))
    scale = torch.cat([buffer[name].reshape(1) for name in _HC_ALPHA_ORDER])
    return [(f"model.layers.{layer_idx}.{_HC_SITE_TO_SCALE[site]}", scale)]


# Megatron keeps these projections in FP32 for training; the serving checkpoint
# determines their serialized dtype independently of training precision.
_TRAINING_FP32_PROJECTIONS = frozenset(
    {
        "hc_attn_fn",
        "hc_ffn_fn",
        "self_attn.indexer.index_kpool_compress_ape",
    }
)
_TRAINING_FP32_PROJECTION_SUFFIXES = tuple(f".{suffix}" for suffix in _TRAINING_FP32_PROJECTIONS)
_FLOATING_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
}


@lru_cache(maxsize=4)
def _hf_weight_map(checkpoint: Path) -> dict[str, str]:
    from miles.utils.hf_utils.weight_mapping import get_checkpoint_weight_map

    return get_checkpoint_weight_map(checkpoint)


@lru_cache(maxsize=64)
def _shard_dtypes(shard: Path) -> dict[str, str]:
    from safetensors import safe_open

    with safe_open(shard, framework="pt", device="cpu") as weights:
        return {name: weights.get_slice(name).get_dtype() for name in weights.keys()}


def _as_serving_projection(location: str | Path | None, name: str, tensor: torch.Tensor) -> torch.Tensor:
    if not location or tensor.is_meta:
        return tensor
    checkpoint = Path(location)
    shard_name = _hf_weight_map(checkpoint)[name]
    dtype = _shard_dtypes(checkpoint / shard_name)[name]
    if dtype not in _FLOATING_DTYPES:
        raise ValueError(f"Unsupported GLM projection storage dtype {dtype} for {name}")
    return tensor.to(dtype=_FLOATING_DTYPES[dtype])


def convert_glm5_next_to_hf(args, name, param, *, hf_checkpoint=None):
    converted = [
        (hf_name.replace("model.", "model.language_model.", 1) if hf_name.startswith("model.") else hf_name, tensor)
        for hf_name, tensor in _convert_text_stack(args, name, param)
    ]
    if not hf_checkpoint:
        return converted
    return [
        (
            hf_name,
            (
                _as_serving_projection(hf_checkpoint, hf_name, tensor)
                if hf_name.endswith(_TRAINING_FP32_PROJECTION_SUFFIXES)
                else tensor
            ),
        )
        for hf_name, tensor in converted
    ]


def _convert_text_stack(args, name, param):
    match = _LAYER_PATTERN.match(name)
    if match:
        layer_idx, rest = match.groups()

        hf_suffix = _KDA_SUFFIX_MAPPING.get(rest) or _INDEXER_SUFFIX_MAPPING.get(rest) or _HC_SUFFIX_MAPPING.get(rest)
        if hf_suffix is not None:
            return [(f"model.layers.{layer_idx}.{hf_suffix}", param)]

        if rest == "self_attention.kda.conv1d.weight":
            q_conv, k_conv, v_conv = param.chunk(3, dim=0)
            return [
                (f"model.layers.{layer_idx}.self_attn.q_conv1d.weight", q_conv),
                (f"model.layers.{layer_idx}.self_attn.k_conv1d.weight", k_conv),
                (f"model.layers.{layer_idx}.self_attn.v_conv1d.weight", v_conv),
            ]

        alpha_match = _HC_ALPHA_PATTERN.match(rest)
        if alpha_match:
            site, alpha_name = alpha_match.groups()
            return _convert_hc_scale(layer_idx, site, alpha_name, param)

    return convert_deepseekv3_to_hf(args, name, param)
