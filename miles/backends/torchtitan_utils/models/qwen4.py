"""Qwen4 text policy with packed GDN, QSA, and checkpoint-backed per-layer embeddings."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv
from torch import nn
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.module import Module
from torchtitan.models.base.state_dict_adapter import StateDictAdapter
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

from miles.backends.torchtitan_utils.models.text import (
    GroupedExperts,
    TextDecoder,
    TextRouter,
    packed_mask,
    validate_text_config,
)
from miles.kernels.tpu.gated_delta_rule import allow_scan_in_selective_checkpoint, packed_gated_delta_net
from miles.kernels.tpu.sparse_attention import pool_ends, pool_mask

_PREFIX = "model.language_model."
_TABLE = _PREFIX + "layers.1.ple.ple_embedding."


class Qwen4Weights(StateDictAdapter):
    def to_hf(self, state_dict, *, to_quantized_layout=False):
        return {
            k if k == "lm_head.weight" else _PREFIX + k.replace("tok_embeddings.", "embed_tokens."): v
            for k, v in state_dict.items()
        }

    def from_hf(self, hf_state_dict, *, is_quantized_layout=False):
        return {
            k.removeprefix(_PREFIX).replace("embed_tokens.", "tok_embeddings."): v
            for k, v in hf_state_dict.items()
            if k == "lm_head.weight" or (k.startswith(_PREFIX) and not k.startswith(_TABLE))
        }


class FrozenNgrams:
    """Read only rows touched by the current packed batch from the 128 frozen BF16 shards."""

    def __init__(self, text, root):
        root = Path(root)
        layout = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

        def read(name):
            key = _TABLE + name
            with safe_open(root / layout[key], framework="pt", device="cpu") as tensors:
                return tensors.get_tensor(key)

        # Use HF's hash and EOS handling. Avoid allocating a second 41 GB table during construction.
        with torch.device("meta"):
            self.hasher = hf.Qwen4ExpTextNGramEmbedding(text, text.ple_embed_dim, 1)
        self.hasher.layer_multipliers = read("layer_multipliers")
        self.hasher.ngram_heads_vocab_sizes = read("ngram_heads_vocab_sizes")
        self.hasher.ngram_heads_offsets = read("ngram_heads_offsets")
        parts = [read(f"ngram_embedding.shard_{i}.weight") for i in range(text.split_ngram_parts)]
        if sum(len(p) for p in parts) != self.hasher.ngram_embedding.num_embeddings:
            raise ValueError("Incomplete Qwen4 n-gram table")
        self.hasher.ngram_embedding = ShardLookup(parts)

    def __call__(self, tokens, positions):
        # Each document must start with an empty n-gram history, even when the previous one ended by length.
        starts = (positions.cpu() == 0).nonzero().flatten().tolist()
        ends = starts[1:] + [len(tokens)]
        ids = tokens.cpu()
        return torch.cat([self.hasher(ids[None, a:b], None) for a, b in zip(starts, ends, strict=True)], 1).to(
            tokens.device
        )


class ShardLookup(nn.Module):
    def __init__(self, parts):
        super().__init__()
        self.parts = parts
        self.weight = parts[0]

    def forward(self, ids):
        # Sorted unique IDs make the concatenation independent of the order of tokens in the batch.
        keys, inverse = ids.unique(sorted=True, return_inverse=True)
        offset = 0
        rows = []
        for part in self.parts:
            local = keys[(keys >= offset) & (keys < offset + len(part))] - offset
            rows.append(part[local])
            offset += len(part)
        return torch.cat(rows)[inverse]


class PackedGDN(hf.Qwen4ExpTextGatedDeltaNet):
    def forward(self, hidden_states, *, segments, **kwargs):
        x = hidden_states[0]
        widths = (self.key_dim, self.key_dim, self.value_dim)
        q, k, v = self.in_proj_qkv(x).split(widths, -1)
        y = packed_gated_delta_net(
            q,
            k,
            v,
            self.in_proj_a(x),
            self.in_proj_b(x),
            self.conv1d.weight.split(widths),
            self.A_log,
            self.dt_bias,
            key_head_dim=self.head_k_dim,
            value_head_dim=self.head_v_dim,
            segment_ids=segments,
        )
        z = self.in_proj_z(x).reshape(-1, self.head_v_dim)
        return self.out_proj(self.norm(y.reshape_as(z), z).view(1, x.size(0), -1))


class PackedQSA(hf.Qwen4ExpTextQSAIndexer):
    # Match Megatron's QSA selection. Only the attention over selected tokens carries a gradient.
    @torch.no_grad()
    def forward(self, x, embeddings, mask, past_key_values):
        cos, sin = embeddings
        width = self.compress_ratio
        positions = (mask[0, 0] == 0).sum(1, dtype=torch.int32) - 1
        ends = pool_ends(positions, width)
        rows = (ends[:, None] - width + 1 + torch.arange(width, device=x.device)).clamp_min(0)
        q, k = self.index_qk_proj(x).split([self.index_n_heads * self.index_head_dim, self.index_head_dim], -1)
        q = self.q_layernorm(q.view(1, x.size(1), self.index_n_heads, -1))
        q = hf.apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
        k = self.k_layernorm(k[:, rows].float().mean(2).to(x.dtype))
        first = rows[:, 0]
        k = hf.apply_rotary_pos_emb(k.unsqueeze(1), cos=cos[:, first], sin=sin[:, first])
        scores = (q[0].float() @ k[0, 0].float().T).relu().sum(1) / math.sqrt(self.index_head_dim)
        keep = pool_mask(positions, ends, scores, width=width, topk=self.block_topk)
        return torch.zeros_like(mask).masked_fill(~keep, -torch.inf)


def _kv_round_trip(x):
    # SGLang rounds both post-RoPE K and V to E2M1 before storing them. Use an identity
    # derivative through the grid so training can still update the projection weights.
    return fake_quant_compressed_kv(x.detach()) + (x - x.detach())


class Qwen4Attention(hf.Qwen4ExpTextAttention):
    def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        q, gate = self.q_proj(hidden_states).unflatten(-1, (-1, 2 * self.head_dim)).chunk(2, -1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(shape).transpose(1, 2)
        q, k = hf.apply_rotary_pos_emb(q, k, *position_embeddings)
        # When the whole sequence fits the index budget no legal key can be pruned.
        selected = attention_mask
        if q.size(2) > self.config.indexer_budget or past_key_values is not None:
            selected = self.indexer(hidden_states, position_embeddings, attention_mask, past_key_values)
        output, _ = hf.eager_attention_forward(
            self, q, _kv_round_trip(k), _kv_round_trip(v), selected, scaling=self.scaling
        )
        return self.o_proj(output.flatten(-2) * gate.flatten(-2).sigmoid()), None


class PackedPLE(hf.Qwen4ExpTextPLELayer):
    def forward(self, x, rows, past_key_values, conv_mask=None):
        embeddings, positions = rows
        key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
        query = self.norm_query(x).unflatten(-1, (self.hc_count, self.hidden_size))
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = (gate.abs().clamp_min(1e-6).sqrt() * gate.sign()).sigmoid()
        value = (gate * self.value_proj(embeddings).unsqueeze(-2)).flatten(-2)
        normalized = self.norm_conv(value)
        weight = self.conv1d.weight[:, 0]
        conv = normalized * weight[:, -1]
        for i in range(1, weight.size(-1)):
            shift = i * self.conv1d.dilation[0]
            delayed = nn.functional.pad(normalized, (0, 0, shift, 0))[:, : x.size(1)]
            conv = conv + delayed * (positions >= shift)[:, None] * weight[:, -1 - i]
        return value + nn.functional.silu(conv)


class Qwen4Router(TextRouter, hf.Qwen4ExpTextTopKRouter):
    def forward(self, hidden_states):
        logits = nn.functional.linear(hidden_states.reshape(-1, self.hidden_dim), self.weight)
        _, weights, indices = self.route(logits, normalize=self.norm_topk_prob)
        return logits, weights.to(logits.dtype), indices


class Qwen4Experts(GroupedExperts, hf.Qwen4ExpTextExperts):
    def __init__(self, config):
        super().__init__(config)
        self.active_experts = config.num_experts_per_tok


class Qwen4Block(hf.Qwen4ExpTextDecoderLayer, Module):
    def __init__(self, config, index):
        super().__init__(config, index)
        self.mlp.gate = Qwen4Router(config)
        self.mlp.experts = Qwen4Experts(config)
        if self.ple is not None:
            self.ple = PackedPLE(config, index, 0)
            del self.ple.ple_embedding
        if self.layer_type == "linear_attention":
            self.linear_attn = PackedGDN(config, index)
        else:
            self.self_attn = Qwen4Attention(config, index)
            self.self_attn.indexer = PackedQSA(config, index)

    @property
    def feed_forward(self):
        return self.mlp


class Qwen4Decoder(TextDecoder):
    state_dict_adapter_cls = Qwen4Weights

    @dataclass(kw_only=True, slots=True)
    class Config(TextDecoder.Config):
        text: hf.Qwen4ExpTextConfig
        root: str
        enable_weight_tying: bool = False

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.enable_weight_tying = config.enable_weight_tying
        if self.enable_weight_tying:
            raise ValueError("Qwen4 requires untied token embeddings and lm_head")
        text = config.text
        self.tok_embeddings = nn.Embedding(text.vocab_size, text.hidden_size)
        self.layers = nn.ModuleDict({str(i): Qwen4Block(text, i) for i in range(len(config.layers))})
        self.hyper_connection_mixer = hf.Qwen4ExpTextGatedResidual(text, use_combine=False)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        self.norm = nn.Identity()
        self.rope = hf.Qwen4ExpTextRotaryEmbedding(text)

    def init_weights(self, *, buffer_device=None):
        self.rope = hf.Qwen4ExpTextRotaryEmbedding(self.config.text).to(buffer_device)
        allow_scan_in_selective_checkpoint()
        self.ngrams = FrozenNgrams(self.config.text, self.config.root)

    def preprocess_inputs(self, input_dict, **kwargs):
        tokens, positions = input_dict["input"], input_dict["positions"]
        return tokens, input_dict["labels"], {"positions": positions, "rows": self.ngrams(tokens, positions)}, {}

    def forward(self, tokens, positions, rows):
        x = self.tok_embeddings(tokens)[None].repeat(1, 1, self.config.text.hc_count)
        embeddings = self.rope(x, positions[None])
        mask = packed_mask(positions, x.dtype, None)
        segments = torch.arange(tokens.numel(), dtype=torch.int32, device=tokens.device) - positions.int()
        for layer in self.layers.values():
            x = layer(
                x,
                position_embeddings=embeddings,
                attention_mask=mask,
                segments=segments,
                ple_input_ids=(rows, positions) if layer.ple is not None else None,
            )
        return self.lm_head(self.hyper_connection_mixer(x)[0]).float()


def build_model_config(
    flavor: str, *, parallelism: ParallelismConfig, seq_len: int, attn_backend: str = "flex", hf_config
):
    text = hf_config.get_text_config()
    validate_text_config(text, seq_len, {"linear_attention", "indexed_attention"})
    if text.ple_layer_ids != [2] or text.num_hidden_layers < 2 or text.hc_count != 4 or text.tie_word_embeddings:
        raise ValueError("Expected untied Qwen4 with one PLE on the second layer and four residual streams")
    text._attn_implementation = "eager"
    return Qwen4Decoder.Config(
        text=text,
        root=hf_config._name_or_path,
        layers=[Module.Config() for _ in text.layer_types],
        max_context_length=seq_len,
    )
