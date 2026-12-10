"""Ergo checkpoint <-> Megatron names and layouts, shared by the HF loader (mbridge) and the weight sync."""

import re
from dataclasses import dataclass

import torch

from miles.utils.mxfp4 import MXFP4_GROUP_SIZE, quantize_mxfp4

GLOBAL_NAMES = {
    "embedding.word_embeddings.weight": "tok_embeddings.weight",
    "decoder.final_layernorm.weight": "norm.weight",
    "output_layer.weight": "output.weight",
}
# Megatron `decoder.layers.{i}.<key>` <-> checkpoint `layers.{i}.<value>`, one tensor each
LAYER_NAMES = {
    "input_layernorm.weight": "attention_norm.weight",
    "self_attention.linear_qkv.weight": "attention.wqkv.weight",
    "self_attention.linear_proj.weight": "attention.wo.weight",
    "self_attention.q_layernorm.weight": "attention.q_norm.weight",
    "self_attention.k_layernorm.weight": "attention.k_norm.weight",
    "post_self_attn_layernorm.weight": "post_attention_norm.weight",
    "post_attention_residual.scale": "post_attention_residual.scale",
    "pre_mlp_layernorm.weight": "ffn_norm.weight",
    "post_mlp_layernorm.weight": "post_ffn_norm.weight",
    "post_ffn_residual.scale": "post_ffn_residual.scale",
    "mlp.linear_fc1.weight": "feed_forward.up.weight",
    "mlp.linear_fc2.weight": "feed_forward.down.weight",
    "mlp.router.weight": "feed_forward.gate_kernel",
    "mlp.router.expert_bias": "feed_forward.router_bias",
    "mlp.expert_output_norm.weight": "feed_forward.expert_output_norm.scale",
    "mlp.shared_experts.linear_fc1.weight": "feed_forward.shared_up_proj",
    "mlp.shared_experts.linear_fc2.weight": "feed_forward.shared_down_proj",
    "mlp.shared_expert_output_norm.weight": "feed_forward.shared_expert_output_norm.scale",
}
# stored [in, out] in the checkpoint
_TRANSPOSED = {"mlp.router.weight", "mlp.shared_experts.linear_fc1.weight", "mlp.shared_experts.linear_fc2.weight"}
# Routed experts are stacked [experts, in, out] in the checkpoint. A Megatron expert maps to the slab
# `<stack>[e:e+1]`, a name the rollout engine's loader takes and the HF loader reads without the whole stack.
_EXPERT_STACKS = {"linear_fc1": "feed_forward.up_proj", "linear_fc2": "feed_forward.down_proj"}
_LAYER_PATTERN = re.compile(r"decoder\.layers\.(\d+)\.(.+)")
_EXPERT_PATTERN = re.compile(r"mlp\.experts\.(linear_fc[12])\.weight(\d+)")
_SLAB_PATTERN = re.compile(r"(.+)\[(\d+):(\d+)\]")


@dataclass(frozen=True)
class ErgoShapes:
    num_attention_heads: int
    num_query_groups: int
    head_dim: int
    hidden_size: int


def hf_name(megatron_name: str) -> str:
    """Checkpoint name of a Megatron parameter name, given without the `module.` wrapper prefixes."""
    if megatron_name in GLOBAL_NAMES:
        return GLOBAL_NAMES[megatron_name]
    layer_idx, rest = _split_layer_name(megatron_name)
    if (expert := _EXPERT_PATTERN.fullmatch(rest)) is not None:
        projection, expert_idx = expert.group(1), int(expert.group(2))
        return f"layers.{layer_idx}.{_EXPERT_STACKS[projection]}[{expert_idx}:{expert_idx + 1}]"
    return f"layers.{layer_idx}.{LAYER_NAMES[rest]}"


def split_slab_name(name: str) -> tuple[str, slice | None]:
    """`<stack>[first:end]` -> (`<stack>`, slice(first, end)); any other name -> (name, None)."""
    slab = _SLAB_PATTERN.fullmatch(name)
    if slab is None:
        return name, None
    return slab.group(1), slice(int(slab.group(2)), int(slab.group(3)))


def expert_slab_to_mxfp4(hf_name: str, tensor: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
    """An [experts, in, out] expert slab in the MXFP4 release's layout: packed E2M1 [experts, out, in / 2] and UE8M0
    scales [experts, out, in / 32] under `<stack>_scale[first:end]`, both uint8."""
    stack, slab = split_slab_name(hf_name)
    if slab is None:
        raise ValueError(f"Not an Ergo expert slab: {hf_name}")
    packed, scale = quantize_mxfp4(tensor.transpose(1, 2).contiguous(), MXFP4_GROUP_SIZE)
    return [(hf_name, packed), (f"{stack}_scale[{slab.start}:{slab.stop}]", scale)]


def to_hf(megatron_name: str, tensor: torch.Tensor, shapes: ErgoShapes) -> torch.Tensor:
    """The checkpoint layout of a full (TP- and EP-gathered) Megatron tensor."""
    if megatron_name in GLOBAL_NAMES:
        return tensor
    _, rest = _split_layer_name(megatron_name)
    if rest == "self_attention.linear_qkv.weight":
        q, k, v = tensor.reshape(shapes.num_query_groups, -1, tensor.shape[-1]).split(
            _qkv_rows_per_group(shapes), dim=1
        )
        return torch.cat([part.reshape(-1, tensor.shape[-1]) for part in (q, k, v)])
    if rest in _TRANSPOSED:
        return tensor.t().contiguous()
    if _EXPERT_PATTERN.fullmatch(rest) is not None:
        return tensor.t().unsqueeze(0).contiguous()
    if rest == "mlp.expert_output_norm.weight":
        return tensor.view(-1, shapes.hidden_size)
    return tensor


def to_megatron(megatron_name: str, tensor: torch.Tensor, shapes: ErgoShapes) -> torch.Tensor:
    """Inverse of `to_hf`."""
    if megatron_name in GLOBAL_NAMES:
        return tensor
    _, rest = _split_layer_name(megatron_name)
    if rest == "self_attention.linear_qkv.weight":
        q_rows = shapes.num_attention_heads * shapes.head_dim
        kv_rows = shapes.num_query_groups * shapes.head_dim
        parts = tensor.split([q_rows, kv_rows, kv_rows])
        grouped = [part.reshape(shapes.num_query_groups, -1, tensor.shape[-1]) for part in parts]
        return torch.cat(grouped, dim=1).view(-1, tensor.shape[-1])
    if rest in _TRANSPOSED:
        return tensor.t().contiguous()
    if _EXPERT_PATTERN.fullmatch(rest) is not None:
        (expert,) = tensor
        return expert.t().contiguous()
    if rest == "mlp.expert_output_norm.weight":
        return tensor.reshape(-1)
    return tensor


def _split_layer_name(megatron_name: str) -> tuple[str, str]:
    match = _LAYER_PATTERN.fullmatch(megatron_name)
    if match is None:
        raise ValueError(f"Unknown Ergo parameter name: {megatron_name}")
    return match.group(1), match.group(2)


def _qkv_rows_per_group(shapes: ErgoShapes) -> list[int]:
    """Megatron interleaves linear_qkv by KV group: [q heads of the group | k | v] per group."""
    q_heads_per_group = shapes.num_attention_heads // shapes.num_query_groups
    return [q_heads_per_group * shapes.head_dim, shapes.head_dim, shapes.head_dim]
