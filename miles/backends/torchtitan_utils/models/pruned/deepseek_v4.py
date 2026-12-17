"""DeepSeek V4 Flash with the native compressor, mHC and hash router on TPU."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torchtitan.models import deepseek_v4
from torchtitan.models.deepseek_v4.attention import DSV4InnerAttention

from miles.kernels.tpu.sparse_attention import latent_attention, select_pools


class PackedDocuments(NamedTuple):
    positions: torch.Tensor
    cu_seq_q: torch.Tensor


class PackedV4Attention(DSV4InnerAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(DSV4InnerAttention.Config):
        def build_attention_metadata(self, positions, **kwargs):
            # The compressor accepts empty documents. Pad with repeated end offsets to keep static shapes.
            positions = positions.int()
            tokens = torch.arange(positions.numel(), dtype=torch.int32, device=positions.device)
            starts = torch.where(positions == 0, tokens, tokens.numel()).sort().values
            return PackedDocuments(positions, torch.nn.functional.pad(starts, (0, 1), value=tokens.numel()))

    def forward(self, q, kv, *args, attention_metadata, **kwargs):
        positions = attention_metadata.positions
        tokens = torch.arange(q.size(0), device=q.device, dtype=torch.int32)
        starts = tokens - positions
        distance = tokens[:, None] - tokens
        visible = (starts[:, None] == starts) & (distance >= 0) & (distance < self.window_size)
        ratio = self.compress_ratio
        if ratio > 1:
            compressed = args[0]
            # Titan packs only complete groups, in document order, then pads the unused slots.
            ends = torch.where((positions + 1) % ratio == 0, tokens, tokens.numel()).sort().values
            ends = ends[: compressed.size(0)]
            eligible = (ends[None] >= starts[:, None]) & (ends[None] <= tokens[:, None])
            if ratio == 4:
                iq, ik, weights = args[1:4]
                scores = ((iq @ ik.T).float().relu() * weights.float().unsqueeze(-1)).sum(1)
                eligible = select_pools(scores, eligible, self.index_topk)
            visible = torch.cat((visible, eligible), dim=1)
            kv = torch.cat((kv, compressed))
        return latent_attention(q, kv, visible, self.softmax_scale, sink=args[-1])


def v4_config(text, ids, parallelism, seq_len):
    config = deepseek_v4.build_model_config(
        "deepseek_v4_flash", parallelism=parallelism, seq_len=seq_len, indexer_loss_coeff=0.0
    )
    hash_limit = config.layers[0].feed_forward.router.n_hash_layers
    if (
        ids not in ([0, 2, 3, 4], list(range(6)), list(range(8)))
        or text.mlp_layer_types != ["hash_moe" if i < hash_limit else "moe" for i in ids]
        or text.hc_mult != config.hc_mult
    ):
        raise ValueError("Expected V4 Flash mHC and the selected hash and learned routers")
    config.layers = [config.layers[i] for i in ids]
    config.compress_ratios = tuple(config.compress_ratios[i] for i in ids)
    kinds = {1: "sliding_attention", 4: "compressed_sparse_attention", 128: "heavily_compressed_attention"}
    if [kinds[ratio] for ratio in config.compress_ratios] != text.layer_types:
        raise ValueError("V4 compression schedule differs from the selected source layers")
    config.n_layers = len(ids)
    for i, layer in enumerate(config.layers):
        router = layer.feed_forward.router
        router.layer_id = i
        router.n_hash_layers = text.mlp_layer_types.count("hash_moe")
        if i < router.n_hash_layers:
            # Hash routers have a token-to-expert table instead of a load-balancing bias.
            layer.feed_forward.load_balance_coeff = None
        inner = layer.attention.inner_attention
        layer.attention.inner_attention = PackedV4Attention.Config(
            window_size=inner.window_size,
            compress_ratio=inner.compress_ratio,
            softmax_scale=inner.softmax_scale,
            index_topk=inner.index_topk,
        )
    return config
