"""Pack token sequences into prefix tries for scheduling and model input layout."""

import dataclasses
from collections.abc import Sequence

from miles.utils.compressed_trie import CompressedTrie, TriePackedSequences
from miles.utils.token_trie_builder import TokenTrieBuilder


def _pack_trie_bins_on_packing_keys(
    token_seqs: Sequence[Sequence[int]], max_bin_width: int | None, packing_keys: Sequence[Sequence[int]]
) -> list[TriePackedSequences]:
    """``pack_trie_bins`` on each sample's packing keys, with the token ids put back in the tries it returns."""
    token_ids = {}
    for sample, sample_packing_keys in zip(token_seqs, packing_keys, strict=True):
        token_ids.update(zip(sample_packing_keys, sample, strict=True))
    tries = pack_trie_bins(packing_keys, max_bin_width)
    return [
        dataclasses.replace(
            packed,
            trie=CompressedTrie(
                segments=tuple(
                    dataclasses.replace(segment, token_ids=tuple(token_ids[key] for key in segment.token_ids))
                    for segment in packed.trie.segments
                )
            ),
        )
        for packed in tries
    ]


def _find_best_fit_bin(
    bin_builders: Sequence[TokenTrieBuilder],
    token_seq: tuple[int, ...],
    max_bin_width: int,
) -> int | None:
    """The bin with the least room left after adding ``token_seq``, or ``None`` if it fits in none."""
    best: tuple[int, int] | None = None
    for bin_index, builder in enumerate(bin_builders):
        remaining = max_bin_width - builder.size - builder.insertion_cost(token_seq)
        if remaining < 0:
            continue
        candidate = (remaining, bin_index)
        if best is None or candidate < best:
            best = candidate
    return None if best is None else best[1]


def pack_trie_bins(
    token_seqs: Sequence[Sequence[int]],
    max_bin_width: int | None,
    packing_keys: Sequence[Sequence[int]] | None = None,
) -> list[TriePackedSequences]:
    """Best-fit samples into tries of at most ``max_bin_width`` tokens before padding; ``None`` sets no bound, so
    every sample goes in one trie.

    A sample longer than ``max_bin_width`` gets a trie of its own, as it trains alone under standard packing: no
    other sample fits beside it.
    """
    if packing_keys is not None:
        return _pack_trie_bins_on_packing_keys(token_seqs, max_bin_width, packing_keys)
    if max_bin_width is not None and max_bin_width <= 0:
        raise ValueError(f"max_bin_width must be positive, got {max_bin_width}")
    token_seqs = [tuple(token_seq) for token_seq in token_seqs]
    if not all(token_seqs):
        raise ValueError("samples must contain at least one token")

    # TODO: choosing the bins is a combinatorial optimization problem, and better strategies than this greedy one
    # likely exist. A sample costs less in a bin that already holds its prefix, so its size depends on the bin,
    # unlike in classic bin packing; best-fit's tightest fit can even pass over the bin that shares the most.
    bin_builders: list[TokenTrieBuilder] = []
    # Best-fit decreasing: place the long samples while the bins are still empty
    # and let short ones fill the gaps. Sorting on raw length rather than
    # insertion cost is deliberate, since that cost depends on what a bin
    # already holds, which is what this loop is still deciding.
    for sample_index in sorted(range(len(token_seqs)), key=lambda index: len(token_seqs[index]), reverse=True):
        token_seq = token_seqs[sample_index]
        if max_bin_width is None:  # no bound: the one trie
            bin_index = 0 if bin_builders else None
        else:
            bin_index = _find_best_fit_bin(bin_builders, token_seq, max_bin_width)
        if bin_index is None:
            bin_index = len(bin_builders)
            bin_builders.append(TokenTrieBuilder())
        bin_builders[bin_index].add(token_seq, tag=sample_index)
    return [builder.flatten() for builder in bin_builders]


def build_trie(
    tokens: Sequence[Sequence[int]], packing_keys: Sequence[Sequence[int]] | None = None
) -> TriePackedSequences:
    (packed,) = pack_trie_bins(tokens, None, packing_keys)
    return packed
