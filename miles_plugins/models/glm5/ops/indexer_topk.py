"""DSA index-sharing rules and the blocked indexer top-k, free of Megatron so every GLM-5 backend can share them."""

import torch

from miles.kernels.attention.dsa import get_dsa_topk_fn, indexer_logits
from miles.utils.replay_base import indexer_replay_manager


def is_skip_topk_layer(layer_number: int, skip_topk_offset: int, topk_freq: int) -> bool:
    """Whether the (1-indexed) Megatron ``layer_number`` reuses a previous layer's top-k.

    Mirrors ``glm-train-prod``'s ``_get_skip_topk_flags``: a layer *computes* its
    own top-k when ``max(layer_number - offset, 0) % freq == 0``; otherwise it is a
    skip layer that reuses the most recent computing layer's indices.
    """
    return (max(layer_number - skip_topk_offset, 0) % topk_freq) != 0


def source_compute_layer(layer_number: int, skip_topk_offset: int, topk_freq: int) -> int:
    """The computing layer whose ``topk_indices`` a skip layer reuses."""
    layer = layer_number
    while is_skip_topk_layer(layer, skip_topk_offset, topk_freq):
        layer -= 1
    return layer


def select_topk_blocked(index_query, index_key, head_weights, starts, ends, index_topk, topk_backend):
    """Run the indexer top-k over each query's key rows ``[starts, ends)`` in query blocks: [tokens, index_topk]."""
    seq_len = index_query.shape[0]
    # replay records one topk tensor per layer-forward; don't split it
    block_size = seq_len if indexer_replay_manager.enabled else 8192
    topk_fn = indexer_replay_manager.get_topk_fn(get_dsa_topk_fn(topk_backend), return_probs=False)
    topk_indices = []
    for start in range(0, seq_len, block_size):
        end = min(start + block_size, seq_len)
        starts_block = starts[start:end].to(torch.int32)
        ends_block = ends[start:end].to(torch.int32)
        logits = indexer_logits(
            index_query[start:end],
            index_key,
            head_weights[start:end],
            starts_block,
            ends_block,
            clean_logits=topk_backend != "canonical",
        )
        topk_indices.append(topk_fn(logits, index_topk, starts_block, ends_block))
    return torch.cat(topk_indices, dim=0)
