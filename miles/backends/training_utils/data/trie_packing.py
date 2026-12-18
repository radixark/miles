"""Shared-prefix (trie) packing for training micro-batches.

GRPO rollout sequences can share long system prompts. Packing a micro-batch's samples into one prefix trie
stores and trains each shared token once: a token attends to its ancestors and itself, which one masked attention
call computes over the row in place (``TriePackedLayout.subtree_ends``).
Samples merge wherever their tokens agree, responses included, and each reads its rows back along its own
path through the trie, so its per-token values stay its own.

With rollout routing replay, samples share a token only where their rollouts also routed it alike.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from miles.utils.compressed_trie import TriePackedSequences
from miles.utils.trie_packing import build_trie


def trie_packing_keys(tokens: Sequence[torch.Tensor], *, routed_experts: Sequence[torch.Tensor]) -> list[list[int]]:
    """Each sample's packing key per token, which ``pack_trie_bins`` merges samples on in place of their tokens:
    samples share a token only where their keys agree.

    A token's key is its id together with the routing the rollout recorded for it: a shared token replays one
    routing, but the rollout can route it differently for two samples (prefilled on different engines, or decoded
    in different batches).

    ``tokens[i]`` holds sample ``i``'s token ids (lengths vary by sample), ``routed_experts[i]`` the experts the
    rollout routed each of them but the last to, ``[len(tokens[i]) - 1, layers, top_k]``.
    """
    packing_keys = []
    for sample, experts in zip(tokens, routed_experts, strict=True):
        rows = [row.tobytes() for row in experts.flatten(1).numpy()] + [b""]
        packing_keys.append(
            [
                int.from_bytes(hashlib.blake2b(token.to_bytes(16, "little") + row, digest_size=8).digest(), "little")
                for token, row in zip(sample.tolist(), rows, strict=True)
            ]
        )
    return packing_keys


@dataclass(frozen=True)
class TriePackedLayout:
    """A ``TriePackedSequences`` tensorized as one model-ready row: the trie's tokens flattened depth-first, plus what
    attention and the loss need to treat each sample as if it were alone.

    Entry ``p`` of ``tokens``, ``positions`` and ``subtree_ends`` is token ``p``'s id, logical position, and the end
    of its subtree: depth-first order puts a token's descendants right after it, up to ``subtree_ends[p]``. Attention
    reads the row in place: key ``p`` is visible to query ``q`` iff ``p <= q < subtree_ends[p]``. The positions alone
    fix the tree: a token's parent is the token before it if its position is one more, else the latest earlier token
    one position back. Trailing padding is a sequence of its own, at positions 0, 1, ....
    A sample is one rollout (miles' ``Sample``: a prompt and its response), packed as one sequence of the trie. Samples
    are named by their index in the pool handed to ``pack_trie_bins``, and the per-sample fields run in that order: in
    a row holding the whole pool, entry ``i`` is sample ``i``, as in standard packing. ``sample_paths[i]`` is sample
    ``sample_indices[i]``'s path through the trie: its tokens' indices in ``tokens``, position by position.
    """

    tokens: torch.Tensor
    positions: torch.Tensor
    subtree_ends: torch.Tensor
    sample_indices: tuple[int, ...]
    sample_paths: tuple[torch.Tensor, ...]

    @property
    def num_tokens(self) -> int:
        return self.tokens.numel()


def _subtree_ends(starts: list[int], lengths: list[int], ancestors: list[list[int]]) -> torch.Tensor:
    """Each token's ``TriePackedLayout.subtree_ends`` entry, from the segments' row starts, lengths and ancestor
    chains."""
    ends = [start + length for start, length in zip(starts, lengths, strict=True)]
    segment_subtree_ends = list(ends)
    for segment, chain in enumerate(ancestors):
        for ancestor in chain:
            segment_subtree_ends[ancestor] = max(segment_subtree_ends[ancestor], ends[segment])
    return torch.repeat_interleave(
        torch.tensor(segment_subtree_ends, dtype=torch.int32), torch.tensor(lengths, dtype=torch.long)
    )


def build_trie_layout(packed: TriePackedSequences, *, pad_multiple: int = 1) -> TriePackedLayout:
    """Lay out one packed trie for a micro-batch, padded to a multiple of ``pad_multiple`` tokens."""
    segments = packed.trie.segments
    lengths = [segment.length for segment in segments]
    start_positions = [segment.start_depth for segment in segments]
    physical_starts = [0] * len(segments)
    for index in range(1, len(segments)):
        physical_starts[index] = physical_starts[index - 1] + lengths[index - 1]
    ancestors: list[list[int]] = []
    for segment in segments:
        ancestors.append(
            [] if segment.parent_index is None else ancestors[segment.parent_index] + [segment.parent_index]
        )
    segment_token_indices = [
        torch.arange(start, start + length) for start, length in zip(physical_starts, lengths, strict=True)
    ]
    # a sample's path: its last segment's ancestors' tokens, then the first of that segment's own
    sample_paths = tuple(
        torch.cat([segment_token_indices[segment] for segment in [*ancestors[last], last]])[:length]
        for last, length in zip(packed.last_segment_indices, packed.lengths, strict=True)
    )

    unpadded_width = packed.trie.num_tokens
    padding = (-unpadded_width) % pad_multiple
    if padding:
        lengths = lengths + [padding]
        start_positions = start_positions + [0]
        physical_starts = physical_starts + [unpadded_width]
        ancestors = ancestors + [[]]
    token_ids = [token for segment in segments for token in segment.token_ids]
    tokens = torch.tensor(token_ids + [0] * padding, dtype=torch.long)
    positions = torch.cat(
        [torch.arange(start, start + length) for start, length in zip(start_positions, lengths, strict=True)]
    )
    return TriePackedLayout(
        tokens=tokens,
        positions=positions,
        subtree_ends=_subtree_ends(physical_starts, lengths, ancestors),
        sample_indices=tuple(packed.tags),
        sample_paths=sample_paths,
    )


def pack_trie_row(
    tokens: Sequence[Sequence[int]],
    response_lengths: Sequence[int],
    *,
    pad_multiple: int,
    packing_keys: Sequence[Sequence[int]] | None = None,
) -> TriePackedLayout:
    """The samples packed into one trie, laid out as one row, in their order: sample ``i``'s path is
    ``sample_paths[i]``."""
    # a response's first token is predicted from the last prompt token's row
    if any(len(sample) - response < 1 for sample, response in zip(tokens, response_lengths, strict=True)):
        raise ValueError("trie packing needs at least one prompt token per sample")
    packed = build_trie(tokens, packing_keys)
    return build_trie_layout(packed, pad_multiple=pad_multiple)


def trie_logits_to_keep(layout: TriePackedLayout, response_lengths: Sequence[int]) -> torch.Tensor:
    """The rows of a trie row (``pack_trie_row``) that predict each response's tokens, responses back to back.

    Row ``i`` of a sample predicts its token ``i + 1``, so a response of ``R`` tokens ending a sample of ``T``
    tokens is predicted by the sample's rows at positions ``T - R - 1 .. T - 2``. A row several samples share
    appears once for each, so each sample's loss reads its own copy.
    """
    rows = [path[-response - 1 : -1] for path, response in zip(layout.sample_paths, response_lengths, strict=True)]
    return torch.cat(rows) if rows else torch.empty(0, dtype=torch.long)


def trie_replay_rows(layout: TriePackedLayout, rows: Sequence[torch.Tensor]) -> torch.Tensor:
    """A trie row's per-token replay rows, from each sample's per-token rows in micro-batch (pool) order.

    ``rows[i]`` holds one row per token of sample ``i`` (``-1`` rows where the rollout recorded none, as for
    its final token). A token takes the row of a sample that holds it, at the token's logical
    position; padding tokens take ``-1`` rows. A token several samples share replays that one sample's
    rollout routing, which is each sharing sample's own when the row was packed on ``trie_packing_keys``.
    """
    missing = rows[0].new_full((1, *rows[0].shape[1:]), -1)
    offsets = torch.tensor([0] + [sample_rows.size(0) for sample_rows in rows]).cumsum(0)
    flat = torch.cat([*rows, missing])
    index = torch.full((layout.num_tokens,), flat.size(0) - 1)
    for sample, path in zip(layout.sample_indices, layout.sample_paths, strict=True):
        index[path] = offsets[sample] + torch.arange(path.numel())
    return flat.index_select(0, index.to(flat.device))
