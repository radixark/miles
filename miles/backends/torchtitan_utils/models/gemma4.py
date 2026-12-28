"""Gemma 4 dense and MoE text decoders using Transformers blocks."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.module import Module
from torchtitan.models.base.state_dict_adapter import StateDictAdapter
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4RMSNorm,
    Gemma4TextConfig,
    Gemma4TextDecoderLayer,
    Gemma4TextExperts,
    Gemma4TextRotaryEmbedding,
    Gemma4TextRouter,
    eager_attention_forward,
)

from miles.backends.torchtitan_utils.models.text import (
    GroupedExperts,
    TextDecoder,
    TextRouter,
    packed_mask,
    packed_mask_block,
    validate_text_config,
)
from miles.platforms import current_platform

_RECOMPUTE_TOKENS = 16384


def _attention_tile(module, q, k, v, row_ids, col_ids, row_pos, col_pos, scaling):
    # Build the quadratic mask inside the checkpoint so backward retains only 1D metadata.
    mask = packed_mask_block(row_ids, col_ids, row_pos, col_pos, q.dtype, module.sliding_window)
    out, _ = eager_attention_forward(module, q, k, v, mask, scaling=scaling)
    return out


def _packed_attention(module, q, k, v, segments, *, scaling, dropout, **kwargs):
    if dropout or q.shape[0] != 1:
        raise ValueError("Packed Gemma attention needs one token stream and zero dropout")
    # Preserve HF's BF16 score rounding before softmax, especially with Gemma's unit scale.
    window = module.sliding_window
    tile = 1024
    t = torch.arange(q.size(2), device=q.device)
    outputs = []
    for i in range(0, q.size(2), tile):
        rows = slice(i, i + tile)
        cols = slice(max(0, i - window) if window else 0, i + tile)
        args = (
            module,
            q[:, :, rows],
            k[:, :, cols],
            v[:, :, cols],
            segments[rows],
            segments[cols],
            t[rows],
            t[cols],
            scaling,
        )
        if torch.is_grad_enabled() and q.size(2) > _RECOMPUTE_TOKENS:
            # Both the 16-head and 32-head variants would retain all tiles' softmax outputs.
            out = checkpoint(_attention_tile, *args, use_reentrant=False)
        else:
            out = _attention_tile(*args)
        outputs.append(out)
    return torch.cat(outputs, dim=1), None


class GemmaWeights(StateDictAdapter):
    prefix = "model.language_model."

    def to_hf(self, state_dict, *, to_quantized_layout=False):
        # The checkpoint stores the tied table only once. SGLang also consumes it under this name.
        return {
            self.prefix + name.replace("tok_embeddings.", "embed_tokens."): tensor
            for name, tensor in state_dict.items()
            if name != "lm_head.weight"
        }

    def from_hf(self, hf_state_dict, *, is_quantized_layout=False):
        weights = {
            name.removeprefix(self.prefix).replace("embed_tokens.", "tok_embeddings."): tensor
            for name, tensor in hf_state_dict.items()
            if name.startswith(self.prefix)
        }
        if "tok_embeddings.weight" in weights:
            weights["lm_head.weight"] = weights["tok_embeddings.weight"]
        return weights


class GemmaRouter(TextRouter, Gemma4TextRouter):
    def __init__(self, config):
        super().__init__(config)
        self.top_k = config.top_k_experts

    def forward(self, hidden_states):
        logits = self.proj(self.norm(hidden_states) * self.scale * self.scalar_root_size)
        scores, weights, indices = self.route(logits, normalize=True)
        return scores, weights * self.per_expert_scale[indices], indices


class GemmaExperts(GroupedExperts, Gemma4TextExperts):
    def __init__(self, config):
        super().__init__(config)
        self.active_experts = config.top_k_experts


class GemmaBlock(Gemma4TextDecoderLayer, Module):
    def __init__(self, config, index):
        super().__init__(config, index)
        # No layer reads shared KV in these checkpoints. Keep rematerialized forwards side-effect free.
        self.self_attn.store_full_length_kv = False
        if config.enable_moe_block:
            self.router = GemmaRouter(config)
            self.experts = GemmaExperts(config)

    @property
    def feed_forward(self):
        return self.mlp


class GemmaDecoder(TextDecoder):
    state_dict_adapter_cls = GemmaWeights
    _skip_lm_head = False

    @property
    def lm_head_softcap(self):
        return self.config.text.final_logit_softcapping

    @dataclass(kw_only=True, slots=True)
    class Config(TextDecoder.Config):
        text: Gemma4TextConfig
        enable_weight_tying: bool = True

    def __init__(self, config):
        super().__init__()
        self.config = config
        text = config.text
        self.enable_weight_tying = config.enable_weight_tying
        self.tok_embeddings = nn.Embedding(text.vocab_size, text.hidden_size)
        self.layers = nn.ModuleDict({str(i): GemmaBlock(text, i) for i in range(len(config.layers))})
        self.norm = Gemma4RMSNorm(text.hidden_size, eps=text.rms_norm_eps)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        self.lm_head.weight = self.tok_embeddings.weight
        self.rope = Gemma4TextRotaryEmbedding(text)

    def init_weights(self, *, buffer_device=None):
        # TrainingEngine.to_empty discards non-persistent RoPE tables. Checkpoint loading restores the rest.
        self.lm_head.weight = self.tok_embeddings.weight
        self.rope = Gemma4TextRotaryEmbedding(self.config.text).to(buffer_device)
        for block in self.layers.values():
            block.layer_scalar = block.layer_scalar.to(buffer_device)

    def preprocess_inputs(self, input_dict, **kwargs):
        return input_dict["input"], input_dict["labels"], {"positions": input_dict["positions"]}, {}

    def forward(self, tokens, positions):
        cfg = self.config.text
        x = self.tok_embeddings(tokens)[None] * math.sqrt(cfg.hidden_size)
        segments = None
        if cfg._attn_implementation == "miles_tpu_packed":
            segments = torch.arange(tokens.numel(), device=tokens.device, dtype=torch.int32) - positions.int()
        for block, kind in zip(self.layers.values(), cfg.layer_types, strict=True):
            window = block.self_attn.sliding_window
            x = block(
                x,
                position_embeddings=self.rope(x, positions[None], kind),
                attention_mask=segments if segments is not None else packed_mask(positions, x.dtype, window),
                shared_kv_states={},
            )
        hidden = self.norm(x)[0]
        if self._skip_lm_head:
            return hidden
        logits = self.lm_head(hidden).float()
        cap = self.lm_head_softcap
        return torch.tanh(logits / cap) * cap if cap else logits


def build_model_config(
    flavor: str, *, parallelism: ParallelismConfig, seq_len: int, attn_backend: str = "flex", hf_config
):
    text = hf_config.get_text_config()
    if not text.tie_word_embeddings or text.num_kv_shared_layers or text.hidden_size_per_layer_input:
        raise ValueError("Expected tied Gemma 4 without shared KV or per-layer embeddings")
    validate_text_config(text, seq_len, {"sliding_attention", "full_attention"})
    text._attn_implementation = "eager"
    if current_platform.tile_gemma_attention and not text.attention_dropout:
        ALL_ATTENTION_FUNCTIONS.register("miles_tpu_packed", _packed_attention)
        text._attn_implementation = "miles_tpu_packed"
    return GemmaDecoder.Config(
        text=text, layers=[Module.Config() for _ in text.layer_types], max_context_length=seq_len
    )
