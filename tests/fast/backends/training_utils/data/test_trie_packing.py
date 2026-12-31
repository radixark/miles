"""Trie packing's bins: each sample lands in exactly one, within the bin width unless it exceeds it alone."""

import random

import pytest

from miles.backends.training_utils.data.trie_packing import pack_trie_bins


def _samples(seed: int) -> list[list[int]]:
    """GRPO-shaped samples: a shared system prompt, per-group prompts, then responses.

    Includes identical prompts, a sample that leaves its group's prompt early,
    and a later call that extends an earlier one, which are the cases a trie
    must keep apart or merge correctly.
    """
    rng = random.Random(seed)
    system = [rng.randrange(1, 50) for _ in range(23)]
    tokens = []
    for _ in range(3):
        prompt = system + [rng.randrange(1, 50) for _ in range(rng.randrange(5, 15))]
        for sample in range(4):
            own = prompt if sample else prompt[: len(system) + 2]
            if sample == 3:
                own = own + [rng.randrange(1, 50) for _ in range(4)]
            # a small alphabet, so responses often start alike and share their first tokens
            response = [rng.randrange(1, 4) for _ in range(rng.randrange(3, 9))]
            tokens.append(own + response)
    return tokens


def test_a_sample_longer_than_the_bin_trains_alone():
    """As under standard packing, a sample over the bin width gets a trie of its own."""
    tokens = _samples(6)
    width = max(len(sample) for sample in tokens) + 10
    oversized = tokens[0][:20] + list(range(1, 2 * width))
    bins = pack_trie_bins(tokens + [oversized], width)
    (alone,) = [packed for packed in bins if len(tokens) in packed.tags]
    assert alone.tags == (len(tokens),)
    assert alone.trie.num_tokens == len(oversized)
    rest = [packed for packed in bins if packed is not alone]
    assert all(packed.trie.num_tokens <= width for packed in rest)
    assert sorted(i for packed in rest for i in packed.tags) == list(range(len(tokens)))


def test_no_bound_packs_every_sample_into_one_trie():
    """With no width, every sample shares one trie, an oversized one included, and each token is stored once."""
    tokens = _samples(6)
    tokens.append(tokens[0][:20] + list(range(1, 200)))
    (packed,) = pack_trie_bins(tokens, None)
    assert packed.tags == tuple(range(len(tokens)))
    assert packed.trie.num_tokens == len({tuple(sample[: end + 1]) for sample in tokens for end in range(len(sample))})


def test_empty_samples_are_rejected():
    with pytest.raises(ValueError, match="at least one token"):
        pack_trie_bins([[1, 2], []], 8)
