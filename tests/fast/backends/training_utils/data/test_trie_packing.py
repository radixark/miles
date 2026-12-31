"""Trie packing must train every sample exactly as if it were packed alone."""

import random

import pytest
import torch
from tests.fast.backends.training_utils.reference_trie_attention import reference_attention, reference_trie_attention

from miles.backends.training_utils.data.trie.layout import build_trie_layout, trie_replay_rows
from miles.backends.training_utils.data.trie.media import MediaItem, trie_media_inputs, trie_packing_keys
from miles.utils.trie.builder import TokenTrieBuilder
from miles.utils.trie.pack import pack_trie_bins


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


def _layouts(tokens, width=10_000, pad_multiple=1):
    return [build_trie_layout(trie, pad_multiple=pad_multiple) for trie in pack_trie_bins(tokens, width)]


def _sample_paths(layout) -> dict[int, torch.Tensor]:
    """Each sample's path through the trie, by sample."""
    return dict(zip(layout.sample_indices, layout.sample_paths, strict=True))


def test_shared_tokens_are_stored_once():
    """The point of the layout: the 3 groups' common prompt is not repeated per sample."""
    tokens = _samples(0)
    (layout,) = _layouts(tokens)
    assert layout.num_tokens < sum(len(sample) for sample in tokens) // 2


def test_each_sample_reads_back_along_its_path():
    """A sample's path holds its tokens at their logical positions, in every bin."""
    tokens = _samples(1)
    layouts = _layouts(tokens, width=60, pad_multiple=8)
    assert len(layouts) > 1
    for layout in layouts:
        for sample, path in _sample_paths(layout).items():
            assert layout.tokens[path].tolist() == tokens[sample]
            assert layout.positions[path].tolist() == list(range(len(tokens[sample])))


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


def test_identical_samples_share_every_token():
    """Two rollouts with the same tokens are stored once, and each reads all of it back."""
    tokens = [[5, 6, 7, 8, 9], [5, 6, 7, 8, 9]]
    (layout,) = _layouts(tokens)
    assert layout.num_tokens == 5
    paths = _sample_paths(layout)
    assert torch.equal(paths[0], paths[1])


def test_a_sample_ending_inside_another_shares_its_segment():
    """A sample the other continues ends inside the other's segment, and reads back only its own tokens."""
    tokens = [[5, 6, 7], [5, 6, 7, 8, 9]]
    (layout,) = _layouts(tokens)
    assert layout.num_tokens == 5
    paths = _sample_paths(layout)
    assert paths[0].tolist() == [0, 1, 2]
    assert paths[1].tolist() == [0, 1, 2, 3, 4]


def test_unrelated_samples_get_roots_of_their_own():
    """Samples with no first token in common share nothing."""
    tokens = [[1, 2, 3, 4], [1, 2, 3, 5], [6, 7, 8, 9], [6, 7, 8, 10], [1, 2, 11], [6, 12]]
    (layout,) = _layouts(tokens)
    # roots (1, 2) and (6,), under which (3)->(4)|(5) and (11), and (7, 8)->(9)|(10) and (12)
    assert int((layout.positions == 0).sum()) == 2
    assert layout.num_tokens == (2 + 1 + 1 + 1 + 1) + (1 + 2 + 1 + 1 + 1)
    for sample, path in _sample_paths(layout).items():
        assert layout.tokens[path].tolist() == tokens[sample]


def test_replay_rows_take_each_token_from_a_sample_that_holds_it():
    """A token replays the row of a sample that holds it, at the token's logical position; padding replays none."""
    tokens = _samples(7)
    rows = [
        torch.tensor([[1000 * sample + position] for position in range(len(sample_tokens))])
        for sample, sample_tokens in enumerate(tokens)
    ]
    for layout in _layouts(tokens, width=60, pad_multiple=8):
        holders = {}
        for sample, path in _sample_paths(layout).items():
            for token_index in path.tolist():
                holders.setdefault(token_index, set()).add(sample)
        for token_index, row in enumerate(trie_replay_rows(layout, rows)[:, 0].tolist()):
            sample, position = divmod(row, 1000)
            if token_index in holders:
                assert sample in holders[token_index] and position == layout.positions[token_index]
            else:
                assert row == -1


def test_packing_keys_share_a_token_only_where_the_recorded_routing_agrees():
    """Samples whose rollouts routed a shared token apart part there; each still reads back its own tokens."""
    tokens = [torch.tensor([5, 6, 7, 8, 9])] * 3
    agree = torch.tensor([[[1, 2]], [[3, 4]], [[5, 6]], [[7, 8]]])  # [T - 1, layers, top_k]
    apart = agree.clone()
    apart[2, 0, 1] = 9
    packing_keys = trie_packing_keys(tokens, routed_experts=[agree, agree, apart])
    (trie,) = pack_trie_bins([sample.tolist() for sample in tokens], 100, packing_keys=packing_keys)
    layout = build_trie_layout(trie)
    assert layout.num_tokens == 5 + 3  # the third sample shares only the two tokens before the one routed apart
    for sample, path in _sample_paths(layout).items():
        assert layout.tokens[path].tolist() == tokens[sample].tolist()


def test_rows_packed_routing_aware_replay_each_sample_its_own_routing():
    """Packed on routing-aware packing keys, every token a sample reads replays the sample's own recorded
    routing, even where rollouts routed a shared prompt token or response opening apart."""
    tokens = _samples(7)
    rows = []
    for sample, ids in enumerate(tokens):
        # a function of the prefix, as when samples hit one radix-cache entry, except where some samples part
        route = [[hash(tuple(ids[: position + 1])) % 1000] for position in range(len(ids) - 1)]
        if sample % 3 == 1:
            route[20][0] += 1000  # inside the system prompt every sample shares
        if sample % 4 == 2:
            route[-2][0] += 2000  # inside a response
        rows.append(torch.tensor(route))
    packing_keys = trie_packing_keys([torch.tensor(ids) for ids in tokens], routed_experts=rows)
    padded = [torch.cat([sample_rows, sample_rows.new_full((1, 1), -1)]) for sample_rows in rows]
    for trie in pack_trie_bins(tokens, 60, packing_keys=packing_keys):
        layout = build_trie_layout(trie, pad_multiple=8)
        replayed = trie_replay_rows(layout, padded)
        for sample, path in _sample_paths(layout).items():
            assert layout.tokens[path].tolist() == tokens[sample]
            assert torch.equal(replayed[path[:-1]], rows[sample])


def test_packing_keys_part_placeholders_of_different_images_with_or_without_routing():
    """Placeholders of different images part, with the routing in the keys or not."""
    tokens = [torch.tensor([3, 99, 99, 4])] * 2
    routed_experts = [torch.zeros(3, 1, 2, dtype=torch.long)] * 2
    rows = {"pixel_values": (0, 2), "image_grid_thw": (0, 1)}
    media = [
        [
            MediaItem.from_rows(
                99,
                ((1, 3),),
                rows,
                {"pixel_values": torch.full((2, 3), float(sample)), "image_grid_thw": torch.tensor([[1, 1, 2]])},
            )
        ]
        for sample in range(2)
    ]
    for packing_keys in (
        trie_packing_keys(tokens, media=media),
        trie_packing_keys(tokens, media=media, routed_experts=routed_experts),
    ):
        assert packing_keys[0][0] == packing_keys[1][0] and packing_keys[0][1] != packing_keys[1][1]
        (packed,) = pack_trie_bins([sample.tolist() for sample in tokens], 100, packing_keys=packing_keys)
        assert sorted(token for segment in packed.trie.segments for token in segment.token_ids) == sorted(
            [3, 99, 99, 4, 99, 99, 4]
        )


_VIDEO = 98


def _video_inputs() -> dict[str, torch.Tensor]:
    """The processor tensors of a sample whose one video has two frames."""
    return {"pixel_values_videos": torch.arange(12.0).reshape(4, 3), "video_grid_thw": torch.tensor([[2, 1, 2]])}


def _video_item() -> MediaItem:
    """The video, two placeholders per frame, at positions 1-2 and 4-5 of its sample."""
    rows = {"pixel_values_videos": (0, 4), "video_grid_thw": (0, 1)}
    return MediaItem.from_rows(_VIDEO, ((1, 3), (4, 6)), rows, _video_inputs())


def _assert_each_item_is_fed_whole(layout, media) -> None:
    inputs = trie_media_inputs(layout, media, [_video_inputs() for _ in media])
    held = int((layout.tokens == _VIDEO).sum())
    assert inputs["pixel_values_videos"].size(0) == held and held % 4 == 0


def test_a_video_whose_frames_are_parted_by_different_text_is_not_shared():
    """Samples sharing the start of a video share all of it or none: the trie row holds each item as one run."""
    tokens = [[7, _VIDEO, _VIDEO, 8, _VIDEO, _VIDEO, 9], [7, _VIDEO, _VIDEO, 6, _VIDEO, _VIDEO, 9]]
    media = [[_video_item()], [_video_item()]]
    packing_keys = trie_packing_keys([torch.tensor(sample) for sample in tokens], media=media)
    (trie,) = pack_trie_bins(tokens, 100, packing_keys)
    layout = build_trie_layout(trie)
    assert int((layout.tokens == 7).sum()) == 1 and int((layout.tokens == _VIDEO).sum()) == 8
    _assert_each_item_is_fed_whole(layout, media)


def test_a_video_routed_apart_inside_it_is_not_shared():
    """Under rollout routing replay too: routing that differs at one frame parts the samples before the video."""
    tokens = [torch.tensor([7, _VIDEO, _VIDEO, 8, _VIDEO, _VIDEO, 9])] * 2
    apart = torch.zeros(6, 1, 1, dtype=torch.long)
    apart[4, 0, 0] = 1
    media = [[_video_item()], [_video_item()]]
    packing_keys = trie_packing_keys(tokens, media=media, routed_experts=[torch.zeros_like(apart), apart])
    (trie,) = pack_trie_bins([sample.tolist() for sample in tokens], 100, packing_keys)
    layout = build_trie_layout(trie)
    assert int((layout.tokens == 7).sum()) == 1 and int((layout.tokens == _VIDEO).sum()) == 8
    _assert_each_item_is_fed_whole(layout, media)

    alike = trie_packing_keys(tokens, media=media, routed_experts=[torch.zeros_like(apart)] * 2)
    (shared,) = pack_trie_bins([sample.tolist() for sample in tokens], 100, alike)
    assert int((build_trie_layout(shared).tokens == _VIDEO).sum()) == 4


def test_a_sample_ending_inside_a_segment_gives_its_rows_only_to_its_own_tokens():
    """The segment's tokens past the shorter sample's end replay the longer sample's rows, in either order."""
    for first, second in (((1, 2), (1, 2, 3)), ((1, 2, 3), (1, 2))):
        builder = TokenTrieBuilder()
        builder.add(first, tag=0)
        builder.add(second, tag=1)
        rows = [torch.full((len(first), 1), 0), torch.full((len(second), 1), 1)]
        replayed = trie_replay_rows(build_trie_layout(builder.flatten()), rows)
        assert replayed[2, 0] == (1 if len(first) < len(second) else 0)


def _unpacked_attention(query, key, value, layout, window_left):
    """Per-sample causal attention over physical tensors gathered into each sample."""
    outputs = {}
    for sample, path in _sample_paths(layout).items():
        positions = torch.arange(len(path))
        visible = positions[None, :] <= positions[:, None]
        if window_left is not None:
            visible &= positions[:, None] - positions[None, :] <= window_left
        out = reference_attention(*(tensor.index_select(0, path) for tensor in (query, key, value)), visible)
        outputs[sample] = (path, out)
    return outputs


@pytest.mark.parametrize("window_left", [None, 5])
def test_trie_attention_matches_unpacked_attention(window_left):
    """Outputs and gradients match packing each sample alone, with every token a sample reads, shared ones
    included, counted once for each sample that reads it."""
    torch.manual_seed(0)
    tokens = _samples(5)
    (layout,) = _layouts(tokens, pad_multiple=8)
    shape = (layout.num_tokens, 4, 8)
    query = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    key = torch.randn(shape[0], 2, 8, dtype=torch.float64, requires_grad=True)
    value = torch.randn(shape[0], 2, 8, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(shape, dtype=torch.float64)

    packed = reference_trie_attention(query, key, value, layout, window_left=window_left)
    alone = _unpacked_attention(query, key, value, layout, window_left)

    packed_loss, alone_loss = 0, 0
    for path, out in alone.values():
        assert torch.allclose(packed[path], out)
        packed_loss = packed_loss + (packed[path] * weight[path]).sum()
        alone_loss = alone_loss + (out * weight[path]).sum()
    packed_grads = torch.autograd.grad(packed_loss, (query, key, value))
    alone_grads = torch.autograd.grad(alone_loss, (query, key, value))
    for packed_grad, alone_grad in zip(packed_grads, alone_grads, strict=True):
        assert torch.allclose(packed_grad, alone_grad)


def test_the_in_place_mask_admits_exactly_each_samples_causal_pairs():
    """Key p is visible to query q iff p <= q < subtree_ends[p]: exactly the (query, key) pairs of tokens one
    sample holds, the key no later in it, on GRPO-shaped samples with padding, which is a sequence of its own."""
    (layout,) = _layouts(_samples(5), pad_multiple=8)
    sequences = [path.tolist() for path in layout.sample_paths]
    held = {token_index for sequence in sequences for token_index in sequence}
    padding = [token_index for token_index in range(layout.num_tokens) if token_index not in held]
    assert padding == list(range(len(held), layout.num_tokens)) and padding
    causal = {
        (query, key)
        for sequence in [*sequences, padding]
        for offset, query in enumerate(sequence)
        for key in sequence[: offset + 1]
    }
    subtree_ends = layout.subtree_ends.tolist()
    in_place = {(query, key) for key in range(layout.num_tokens) for query in range(key, subtree_ends[key])}
    assert in_place == causal
