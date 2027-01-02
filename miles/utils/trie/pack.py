"""Pack token sequences into prefix tries for scheduling and model input layout."""

import dataclasses
from collections.abc import Sequence

from miles.utils.trie.builder import TokenTrieBuilder
from miles.utils.trie.compressed import CompressedTrie, TriePackedSequences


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
    *,
    sharing_bins: Sequence[int] | None = None,
) -> int | None:
    """The fitting bin adding the fewest tokens, breaking ties by least room left."""
    best: tuple[int, int, int] | None = None
    seq_len = len(token_seq)
    sharing_set = set(sharing_bins) if sharing_bins else ()
    for bin_index, builder in enumerate(bin_builders):
        cost = builder.insertion_cost(token_seq) if bin_index in sharing_set else seq_len
        remaining = max_bin_width - builder.size - cost
        if remaining < 0:
            continue
        candidate = (cost, remaining, bin_index)
        if best is None or candidate < best:
            best = candidate
    return None if best is None else best[2]


def _pack_trie_builders(
    token_seqs: Sequence[Sequence[int]],
    max_bin_width: int | None,
) -> list[TokenTrieBuilder]:
    if max_bin_width is not None and max_bin_width <= 0:
        raise ValueError(f"max_bin_width must be positive, got {max_bin_width}")
    seqs = [tuple(token_seq) for token_seq in token_seqs]
    if not all(seqs):
        raise ValueError("samples must contain at least one token")

    if max_bin_width is None:
        builder = TokenTrieBuilder()
        for sample_index, token_seq in enumerate(seqs):
            builder.add(token_seq, tag=sample_index)
        return [builder] if seqs else []

    global_trie = TokenTrieBuilder()
    for sample_index, token_seq in enumerate(seqs):
        global_trie.add(token_seq, tag=sample_index)

    bin_builders: list[TokenTrieBuilder] = []
    bins_by_first_token: dict[int, list[int]] = {}
    for sample_index in global_trie.prefix_order():
        token_seq = seqs[sample_index]
        first_token = token_seq[0]
        bin_index = _find_best_fit_bin(
            bin_builders,
            token_seq,
            max_bin_width,
            sharing_bins=bins_by_first_token.get(first_token),
        )
        if bin_index is None:
            bin_index = len(bin_builders)
            bin_builders.append(TokenTrieBuilder())
        bin_builders[bin_index].add(token_seq, tag=sample_index)
        key_bins = bins_by_first_token.setdefault(first_token, [])
        if bin_index not in key_bins:
            key_bins.append(bin_index)
    return bin_builders


def pack_trie_schedule(
    token_seqs: Sequence[Sequence[int]],
    max_bin_width: int | None,
) -> list[tuple[list[int], int]]:
    """Pack samples into bins and return ``(dfs_tags, num_tokens)`` per bin without materializing segments."""
    return [(builder.dfs_tags(), builder.size) for builder in _pack_trie_builders(token_seqs, max_bin_width)]


def trie_token_count(token_seqs: Sequence[Sequence[int]]) -> int:
    """Distinct token count of ``token_seqs`` stored as one trie, without materializing segments."""
    builder = TokenTrieBuilder()
    for sample_index, token_seq in enumerate(token_seqs):
        builder.add(tuple(token_seq), tag=sample_index)
    return builder.size


def pack_trie_bins(
    token_seqs: Sequence[Sequence[int]],
    max_bin_width: int | None,
    packing_keys: Sequence[Sequence[int]] | None = None,
) -> list[TriePackedSequences]:
    """Pack samples into tries of at most ``max_bin_width`` tokens before padding; ``None`` sets no bound, so
    every sample goes in one trie.

    A sample longer than ``max_bin_width`` gets a trie of its own, as it trains alone under standard packing: no
    other sample fits beside it.
    """
    if packing_keys is not None:
        return _pack_trie_bins_on_packing_keys(token_seqs, max_bin_width, packing_keys)
    return [builder.flatten() for builder in _pack_trie_builders(token_seqs, max_bin_width)]


def build_trie(
    tokens: Sequence[Sequence[int]], packing_keys: Sequence[Sequence[int]] | None = None
) -> TriePackedSequences:
    (packed,) = pack_trie_bins(tokens, None, packing_keys)
    return packed
