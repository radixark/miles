"""A prefix trie must lay out every sequence exactly, storing each shared prefix once."""

from __future__ import annotations

import random
from collections import Counter

import pytest

from miles.utils.trie.builder import TokenTrieBuilder, _common_prefix_end
from miles.utils.trie.compressed import CompressedTrieSegment, TriePackedSequences
from miles.utils.trie.pack import pack_trie_bins, pack_trie_schedule, trie_token_count


def _read_back(packed: TriePackedSequences) -> list[tuple[int, ...]]:
    """Each sequence's tokens, rebuilt from the segment holding its last token and its length.

    The trie stores only those two per sequence, on the claim that they locate the whole sequence through the
    segments' parents. Every assertion about the layout below runs through this, so that claim is under test
    rather than assumed.
    """
    sequences = []
    for segment_index, length in zip(packed.last_segment_indices, packed.lengths, strict=True):
        segment = packed.trie.segments[segment_index]
        tokens = segment.token_ids[: length - segment.start_depth]
        while segment.parent_index is not None:
            segment = packed.trie.segments[segment.parent_index]
            tokens = segment.token_ids + tokens
        sequences.append(tokens)
    return sequences


def _ends_by_tag(packed: TriePackedSequences) -> list[tuple[int, int]]:
    """Each sequence's (last segment, length), in the order the sequences were added."""
    ends = dict(zip(packed.tags, zip(packed.last_segment_indices, packed.lengths, strict=True), strict=True))
    return [ends[tag] for tag in range(len(ends))]


def _pack_one(token_seqs: tuple[tuple[int, ...], ...]) -> TriePackedSequences:
    builder = TokenTrieBuilder()
    for index, token_seq in enumerate(token_seqs):
        builder.add(token_seq, tag=index)
    return builder.flatten()


def _assert_layout_matches_token_seqs(token_seqs: tuple[tuple[int, ...], ...]) -> None:
    """Every sequence reads back from its last segment and length, the trie holds each distinct prefix once, and
    its segments are maximal: none has exactly one child."""
    packed = _pack_one(token_seqs)
    for tag, sequence in zip(packed.tags, _read_back(packed), strict=True):
        assert sequence == token_seqs[tag]
    prefixes = {token_seq[:end] for token_seq in token_seqs for end in range(1, len(token_seq) + 1)}
    assert packed.trie.num_tokens == len(prefixes)
    children = Counter(segment.parent_index for segment in packed.trie.segments)
    assert all(children[index] != 1 for index in range(len(packed.trie.segments)))


def test_arbitrary_depth_trie_layout():
    token_seqs = ((1, 2, 3, 4), (1, 2, 3, 5), (1, 2, 6))

    packed = _pack_one(token_seqs)

    assert packed.trie.segments == (
        CompressedTrieSegment(None, (1, 2), 0),
        CompressedTrieSegment(0, (3,), 2),
        CompressedTrieSegment(1, (4,), 3),
        CompressedTrieSegment(1, (5,), 3),
        CompressedTrieSegment(0, (6,), 2),
    )
    assert _ends_by_tag(packed) == [(2, 4), (3, 4), (4, 3)]


def test_branching_mid_run_splits_the_shared_prefix():
    # The second sequence diverges inside the first sequence's run, so the run has
    # to be broken in two rather than the shared tokens re-emitted.
    token_seqs = ((1, 2, 3, 4, 5), (1, 2, 8, 9))

    packed = _pack_one(token_seqs)

    assert packed.trie.segments == (
        CompressedTrieSegment(None, (1, 2), 0),
        CompressedTrieSegment(0, (3, 4, 5), 2),
        CompressedTrieSegment(0, (8, 9), 2),
    )
    assert _ends_by_tag(packed) == [(1, 5), (2, 4)]
    _assert_layout_matches_token_seqs(token_seqs)


def test_duplicate_and_prefix_sequences_add_no_tokens():
    token_seqs = ((1, 2, 3), (1, 2, 3), (1, 2))

    packed = _pack_one(token_seqs)

    assert packed.trie.segments == (CompressedTrieSegment(None, (1, 2, 3), 0),)
    assert _ends_by_tag(packed) == [(0, 3), (0, 3), (0, 2)]
    _assert_layout_matches_token_seqs(token_seqs)


def test_a_sequence_ending_inside_another_leaves_its_run_whole():
    # A run is cut only where sequences fork, whichever of the two arrives first.
    for token_seqs in (((1, 2), (1, 2, 3)), ((1, 2, 3), (1, 2))):
        packed = _pack_one(token_seqs)

        assert packed.trie.segments == (CompressedTrieSegment(None, (1, 2, 3), 0),)
        _assert_layout_matches_token_seqs(token_seqs)


def test_a_fork_splits_the_sequences_ending_in_the_run_it_cuts():
    # (1, 2) ends inside the run (1, 2, 3); a later fork cuts that run before (1, 4) or right after (1, 2, 4) its end.
    for fork, expected in (
        (
            (1, 4),
            (
                CompressedTrieSegment(None, (1,), 0),
                CompressedTrieSegment(0, (2, 3), 1),
                CompressedTrieSegment(0, (4,), 1),
            ),
        ),
        (
            (1, 2, 4),
            (
                CompressedTrieSegment(None, (1, 2), 0),
                CompressedTrieSegment(0, (3,), 2),
                CompressedTrieSegment(0, (4,), 2),
            ),
        ),
    ):
        token_seqs = ((1, 2, 3), (1, 2), fork)
        packed = _pack_one(token_seqs)

        assert packed.trie.segments == expected
        _assert_layout_matches_token_seqs(token_seqs)


def test_insertion_cost_counts_only_the_tokens_a_sequence_adds():
    # Bin packing budgets on these numbers, so they have to stay exact.
    builder = TokenTrieBuilder()
    builder.add((1, 2, 3, 4), tag=0)

    assert builder.insertion_cost((1, 2, 9, 9)) == 2
    assert builder.insertion_cost((1, 2, 3, 4)) == 0
    assert builder.insertion_cost((1, 2)) == 0
    assert builder.insertion_cost((1, 2, 3, 4, 5, 6, 7)) == 3
    assert builder.insertion_cost((8, 9)) == 2
    assert builder.size == 4

    builder.add((1, 2, 9, 9), tag=1)
    assert builder.size == 6
    assert builder.flatten().trie.num_tokens == 6


def test_unrelated_sequences_form_independent_roots():
    token_seqs = ((1, 2, 3), (4, 5), (1, 2, 6))

    packed = _pack_one(token_seqs)

    assert packed.trie.segments == (
        CompressedTrieSegment(None, (1, 2), 0),
        CompressedTrieSegment(0, (3,), 2),
        CompressedTrieSegment(0, (6,), 2),
        CompressedTrieSegment(None, (4, 5), 0),
    )
    assert _ends_by_tag(packed) == [(1, 3), (3, 2), (2, 3)]
    _assert_layout_matches_token_seqs(token_seqs)


@pytest.mark.parametrize("seed", range(20))
def test_randomized_layout_matches_independent_sequences(seed):
    rng = random.Random(seed)
    next_token = 1
    token_seqs: list[tuple[int, ...]] = []
    for _ in range(12):
        if token_seqs and rng.random() < 0.8:
            source = rng.choice(token_seqs)
            token_seq = list(source[: rng.randrange(len(source) + 1)])
        else:
            token_seq = []
        extension_length = rng.randint(1, 8)
        token_seq.extend(range(next_token, next_token + extension_length))
        next_token += extension_length
        token_seqs.append(tuple(token_seq))
    token_seqs.extend((token_seqs[0], token_seqs[1][:-1] or token_seqs[1]))

    _assert_layout_matches_token_seqs(tuple(token_seqs))


def test_sequences_come_back_in_tag_order_whatever_order_they_were_added_in():
    builder = TokenTrieBuilder()
    for tag, token_seq in ((2, (1, 2, 8)), (0, (1, 2, 3, 4, 5)), (1, (1, 2, 3, 6, 7))):
        builder.add(token_seq, tag=tag)
    packed = builder.flatten()
    assert packed.tags == (0, 1, 2)
    assert _read_back(packed) == [(1, 2, 3, 4, 5), (1, 2, 3, 6, 7), (1, 2, 8)]


def test_common_prefix_end_finds_the_first_difference():
    rng = random.Random(2)
    for _ in range(500):
        seq_a = tuple(rng.randrange(2) for _ in range(rng.randint(1, 40)))
        seq_b = tuple(token if rng.random() < 0.95 else 1 - token for token in seq_a)
        start = rng.randint(0, len(seq_a) - 1)
        end = rng.randint(start, len(seq_a))

        expected = next((position for position in range(start, end) if seq_a[position] != seq_b[position]), end)

        assert _common_prefix_end(seq_a, seq_b, start, end) == expected


@pytest.mark.parametrize("diff_pos", [0, 17, 4095, 4096, 4097, 8192, 10000])
def test_common_prefix_end_handles_multi_chunk_sequences(diff_pos):
    base = tuple(range(10000))
    other = base if diff_pos == 10000 else base[:diff_pos] + (-1,) + base[diff_pos + 1 :]
    assert _common_prefix_end(base, other, 0, len(base)) == diff_pos
    assert _common_prefix_end(base, other, min(diff_pos, 100), len(base)) == diff_pos


def test_pack_trie_bins_keeps_interleaved_grpo_prompts_together():
    """Equal-length prompts whose response lengths interleave must stay grouped rather than
    filling the first bin with one sample from each prompt."""
    rng = random.Random(7)
    seqs = []
    for _ in range(16):
        prompt = [rng.randrange(1, 50000) for _ in range(512)]
        for _ in range(8):
            seqs.append(prompt + [rng.randrange(1, 50000) for _ in range(rng.randrange(128, 384))])

    bins = pack_trie_bins(seqs, max_bin_width=8192)
    distinct_tokens = sum(packed.trie.num_tokens for packed in bins)
    raw_tokens = sum(len(seq) for seq in seqs)

    assert len(bins) <= 6
    assert distinct_tokens < int(raw_tokens * 0.55)


def test_pack_trie_bins_prefers_sharing_bin_over_tighter_unshared_bin():
    """When two bins both fit a sample, pick the one that adds fewer tokens rather than the tighter non-sharing one."""
    # Bin 0 gets unshared B (90); Bin 1 gets A1 (40 shared + 40 tail = 80; 90 + 80 > 160 so separate bin).
    # Sample A2 (40 shared + 25 tail = 65) fits in both: Bin 0 has rem=5 (cost=65), Bin 1 has rem=55 (cost=25).
    prompt_a = list(range(1, 41))
    sample_a1 = prompt_a + list(range(100, 140))  # len 80
    sample_b = list(range(500, 590))  # len 90
    sample_a2 = prompt_a + list(range(200, 225))  # len 65, shares 40 with A

    bins = pack_trie_bins([sample_a1, sample_b, sample_a2], max_bin_width=160)

    assert len(bins) == 2
    assert sorted(packed.tags for packed in bins) == [(0, 2), (1,)]


def test_prefix_order_does_not_regress_ffd_on_short_shared_header():
    """An incidental short header shared across bimodal lengths must not pull short samples ahead of long ones."""
    rng = random.Random(33)
    header = list(range(1, 16))
    seqs = [header + [rng.randrange(1, 10)] + [rng.randrange(100, 50000) for _ in range(210)] for _ in range(6)] + [
        header + [rng.randrange(1, 10)] + [rng.randrange(100, 50000) for _ in range(100)] for _ in range(12)
    ]

    bins = pack_trie_bins(seqs, max_bin_width=340)
    assert len(bins) == 8


def test_pack_trie_schedule_matches_pack_trie_bins():
    rng = random.Random(11)
    seqs = []
    for _ in range(6):
        prompt = [rng.randrange(1, 1000) for _ in range(64)]
        for _ in range(4):
            seqs.append(prompt + [rng.randrange(1, 1000) for _ in range(rng.randrange(16, 48))])

    packed = pack_trie_bins(seqs, max_bin_width=512)
    scheduled = pack_trie_schedule(seqs, max_bin_width=512)

    assert len(scheduled) == len(packed)
    for (dfs_tags, num_tokens), bin_packed in zip(scheduled, packed, strict=True):
        assert tuple(sorted(dfs_tags)) == bin_packed.tags
        assert num_tokens == bin_packed.trie.num_tokens
        assert trie_token_count([seqs[i] for i in dfs_tags]) == num_tokens
