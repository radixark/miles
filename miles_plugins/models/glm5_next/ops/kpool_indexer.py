import os

import torch

from miles.kernels.attention.dsa.kpool import append_tail_and_pad, pool_topk_to_token_fn, select_expand_tail
from miles.utils.replay_base import indexer_replay_manager

# Queries scored per indexer call. One call holds the fp32 scores of its queries against every pool,
# [queries, tokens / kpool]: for the whole stream at once that is tokens^2 / kpool * 4 bytes, 1 TiB for one
# 1M-token sequence at kpool 4. Each query is scored and selected on its own, so the selection does not depend
# on the chunk.
INDEXER_QUERY_CHUNK = int(os.environ.get("MILES_GLM53_INDEXER_QUERY_CHUNK", "8192"))


def kpool_select_topk(
    index_q: torch.Tensor,
    pooled_k: torch.Tensor,
    head_weights: torch.Tensor,
    cu_seqlens: torch.Tensor,
    pool_cu_seqlens: torch.Tensor,
    index_topk: int,
    kpool: int,
    query_token_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    num_tokens = index_q.shape[0]
    device = index_q.device
    token_ids = torch.arange(num_tokens, device=device) if query_token_ids is None else query_token_ids
    seq_indices = torch.searchsorted(cu_seqlens, token_ids, right=True) - 1
    seq_token_base = cu_seqlens[seq_indices].to(torch.int32)
    pool_base = pool_cu_seqlens[seq_indices].to(torch.int32)
    local_positions = (token_ids - seq_token_base).to(torch.int32)
    eligible_pools = torch.div(local_positions + 1, kpool, rounding_mode="floor")

    pool_end = (pool_base + eligible_pools).to(torch.int32)

    def pool_logits_of(rows: slice) -> torch.Tensor:
        if pooled_k.shape[0] == 0:
            return torch.full((rows.stop - rows.start, 1), float("-inf"), dtype=torch.float32, device=device)
        # tilelang is GPU-only; importing it here keeps this module importable on CPU,
        # where tests/fast pins the per-sequence pool invariants.
        from miles.kernels.attention.dsa import indexer_logits

        with torch.no_grad():
            return indexer_logits(index_q[rows], pooled_k, head_weights[rows], pool_base[rows], pool_end[rows])

    if indexer_replay_manager.enabled:
        # Replay owns one top-k call per layer forward, so its scores are computed in one piece.
        topk_fn = indexer_replay_manager.get_topk_fn(
            pool_topk_to_token_fn(seq_token_base, pool_base, local_positions, kpool),
            return_probs=False,
        )
        tokens = topk_fn(pool_logits_of(slice(0, num_tokens)), index_topk)
        shortcut = (local_positions + 1) <= index_topk
        tokens = append_tail_and_pad(tokens, seq_token_base, local_positions, shortcut, kpool)
    else:
        chunk = max(1, INDEXER_QUERY_CHUNK)
        parts = []
        for start in range(0, max(num_tokens, 1), chunk):
            rows = slice(start, min(start + chunk, num_tokens))
            parts.append(
                select_expand_tail(
                    pool_logits_of(rows),
                    seq_token_base[rows],
                    pool_base[rows],
                    local_positions[rows],
                    index_topk,
                    kpool,
                )
            )
        tokens = parts[0] if len(parts) == 1 else torch.cat(parts)
    return tokens.unsqueeze(1)
