"""Trie attention on CPU, with flash-attn replaced by plain-PyTorch stand-ins: each token must attend over its
ancestors and itself as the trie reference does, and calls it cannot serve over a trie row must be refused.
``tests/fast-gpu/test_fsdp_trie_packing.py`` runs the real kernels.
"""

import collections
import itertools
import random
import sys
from types import SimpleNamespace

import pytest
import torch
from tests.ci.ci_register import register_cpu_ci
from tests.fast.backends.fsdp_utils.reference_flash_attn import (
    TILE,
    BlockSparseTensorsTorch,
    flash_attn_varlen_func,
    use_reference_flash_attn_4,
)
from tests.fast.backends.training_utils.reference_trie_attention import reference_trie_attention, trie_visible

from miles.backends.fsdp_utils.adaptations.trie import attention as trie_attention
from miles.backends.fsdp_utils.adaptations.trie.attention import (
    TrieAttentionArgs,
    trie_attention_forward,
    validate_trie_model,
)
from miles.backends.fsdp_utils.adaptations.trie.gather import gather_rows, trie_chains
from miles.backends.training_utils.data.trie.layout import build_trie_layout
from miles.utils.trie.pack import pack_trie_bins

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=[])


@pytest.fixture
def reference_flash_attn(monkeypatch):
    monkeypatch.setitem(sys.modules, "flash_attn", SimpleNamespace(flash_attn_varlen_func=flash_attn_varlen_func))
    use_reference_flash_attn_4(monkeypatch)
    # a multiple short enough that these rows' window gathers drop ancestors
    monkeypatch.setattr(trie_attention, "SLIDING_WINDOW_START_MULTIPLE", 2)


def _trie_row():
    """Three samples sharing a 4-token prefix, two of them one more, and two sharing a root of their own, in one
    padded row of 4-token tiles."""
    tokens = [[1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 8, 9], [1, 2, 3, 4, 8, 10, 11], [12, 13, 14], [12, 13, 15]]
    (trie,) = pack_trie_bins(tokens, max_bin_width=64)
    layout = build_trie_layout(trie, pad_multiple=8)
    return layout, TrieAttentionArgs(layout, torch.device("cpu"))


def _random_samples(seed: int) -> list[list[int]]:
    """Token sequences of random trie shape: prompts sharing a system prompt of random length (possibly none), and
    groups of samples per prompt with responses of random length, some ending inside their prompt and some identical
    to an earlier sample. A small vocabulary makes responses share openings by chance."""
    rng = random.Random(seed)
    vocabulary = rng.choice([3, 50])
    system = [rng.randrange(1, vocabulary) for _ in range(rng.randrange(0, 40))]
    samples: list[list[int]] = []
    for _ in range(rng.randint(1, 4)):
        prompt = system + [rng.randrange(1, vocabulary) for _ in range(rng.randint(1, 30))]
        for _ in range(rng.randint(1, 6)):
            draw = rng.random()
            if draw < 0.1 and samples:
                samples.append(list(rng.choice(samples)))
            elif draw < 0.2:
                samples.append(prompt[: rng.randint(1, len(prompt))])
            else:
                samples.append(prompt + [rng.randrange(1, vocabulary) for _ in range(rng.randint(1, 40))])
    return samples


# Rows of unusual shape: one token, one sample, identical samples, a chain forking at every token, many roots, and
# samples sharing nothing, longer than several tiles, and a GRPO step of 2 prompts with 8 responses each, about 2,000
# tokens.
EDGE_SAMPLES = {
    "one_token": [[5]],
    "one_sample": [[1, 2, 3, 4, 5]],
    "identical": [[1, 2, 3, 4] for _ in range(4)],
    "fork_at_every_token": [list(range(1, depth + 1)) + [100 + depth] for depth in range(1, 13)],
    "many_roots": [[root] for root in range(1, 20)],
    "no_sharing": [list(range(1000 * sample, 1000 * sample + 70)) for sample in range(1, 4)],
    "grpo_large": [
        [1] * 300 + [2 + prompt] * 200 + [10 + prompt, 20 + sample] + [30 + sample] * (100 + 13 * sample)
        for prompt in range(2)
        for sample in range(8)
    ],
}
ROW_CASES = [*EDGE_SAMPLES, *range(24)]


def random_trie_layout(case: str | int, pad_multiple: int | None = None):
    """The trie row of ``EDGE_SAMPLES[case]`` or of ``_random_samples(case)``, padded to a multiple drawn from the
    case unless given."""
    samples = EDGE_SAMPLES[case] if isinstance(case, str) else _random_samples(case)
    (trie,) = pack_trie_bins(samples, max_bin_width=10**9)
    if pad_multiple is None:
        pad_multiple = random.Random(str(case)).choice([1, 8, 128])
    return build_trie_layout(trie, pad_multiple=pad_multiple)


@pytest.mark.parametrize("value_head_dim", [8, 4], ids=["equal_head_dims", "narrower_values"])
@pytest.mark.parametrize("window", [None, 3], ids=["full", "sliding"])
def test_each_token_attends_over_its_ancestors_and_itself(reference_flash_attn, window, value_head_dim):
    """Outputs and gradients; narrower values (MLA) are padded for flash-attn, and the output cropped back."""
    window_left = None if window is None else window - 1
    layout, trie = _trie_row()
    if window is not None:
        all_keys = trie_chains(layout.positions).key_index.numel()
        assert trie.window(window_left).key_index.numel() < all_keys, "no window gather dropped an ancestor"
    torch.manual_seed(0)
    q, k = (torch.randn(1, heads, layout.num_tokens, 8, requires_grad=True) for heads in (4, 2))
    v = torch.randn(1, 2, layout.num_tokens, value_head_dim, requires_grad=True)
    weight = torch.randn(layout.num_tokens, 4, value_head_dim)

    got, _ = trie_attention_forward(None, q, k, v, None, sliding_window=window, miles_trie_attn_args=trie)
    got_grads = torch.autograd.grad((got[0] * weight).sum(), (q, k, v))
    if window is None:
        row = trie.aligned(q.size(-1))
        for tiles in (row.forward_tiles, row.backward_tiles):
            full, partial = int(tiles.full_block_cnt.sum()), int(tiles.mask_block_cnt.sum())
            assert (
                partial and full + partial < tiles.mask_block_idx[0, 0].numel()
            ), "no tile listed in part, or none skipped"
        assert int(row.backward_tiles.full_block_cnt.sum()), "no tile listed in full"

    want = reference_trie_attention(
        *(tensor[0].transpose(0, 1) for tensor in (q, k, v)), layout, window_left=window_left
    )
    want_grads = torch.autograd.grad((want * weight).sum(), (q, k, v))
    torch.testing.assert_close(got[0], want)
    for got_grad, want_grad in zip(got_grads, want_grads, strict=True):
        torch.testing.assert_close(got_grad, want_grad)


def _chain_pairs(chains, window_left: int | None) -> collections.Counter:
    """The (query, key) row pairs flash_attn_varlen_func attends over the chains: each chain's queries over its
    keys, the causal diagonal aligned bottom-right, at most ``window_left`` keys back."""
    pairs = collections.Counter()
    query_bounds, key_bounds = chains.cu_seqlens_q.tolist(), chains.cu_seqlens_k.tolist()
    for chain in range(len(query_bounds) - 1):
        keys = chains.key_index[key_bounds[chain] : key_bounds[chain + 1]].tolist()
        ancestor_count = len(keys) - (query_bounds[chain + 1] - query_bounds[chain])
        for offset, query in enumerate(range(query_bounds[chain], query_bounds[chain + 1])):
            diagonal = ancestor_count + offset
            first = 0 if window_left is None else max(0, diagonal - window_left)
            pairs.update((query, key) for key in keys[first : diagonal + 1])
    return pairs


@pytest.mark.parametrize(("window_left", "start_multiple"), [(None, 1), (0, 1), (3, 1), (6, 8), (40, 4), (5, 128)])
@pytest.mark.parametrize("case", ROW_CASES)
def test_chains_cover_the_row_and_attend_over_exactly_the_keys_the_trie_mask_shows(case, window_left, start_multiple):
    """On rows of random shape: the chains are the row's longest runs of consecutive positions, in row order. Each
    gathers the ancestors its window reaches, extended back by less than ``start_multiple`` to start on a multiple of
    it, at consecutive positions, then its own tokens. Over the chains, flash_attn_varlen_func attends exactly the
    (query, key) pairs the trie mask shows within the window, each once."""
    layout = random_trie_layout(case)
    chains = trie_chains(layout.positions, window_left, start_multiple)
    positions = layout.positions.tolist()
    bounds, key_bounds = chains.cu_seqlens_q.tolist(), chains.cu_seqlens_k.tolist()
    assert bounds[0] == 0 and bounds[-1] == layout.num_tokens
    assert all(start < end for start, end in itertools.pairwise(bounds))
    for chain, (start, end) in enumerate(itertools.pairwise(bounds)):
        first = positions[start]
        assert positions[start:end] == list(range(first, first + end - start)), "a chain skips a position"
        assert start == 0 or first != positions[start - 1] + 1, "a chain continues the one before it"
        keys = chains.key_index[key_bounds[chain] : key_bounds[chain + 1]].tolist()
        assert keys[len(keys) - (end - start) :] == list(range(start, end))
        key_positions = [positions[key] for key in keys]
        assert key_positions == list(range(key_positions[0], key_positions[0] + len(keys)))
        assert key_positions[0] % start_multiple == 0
        reach = first if window_left is None else min(first, window_left)
        assert first - key_positions[0] - reach in range(start_multiple)
    assert chains.max_seqlen_q == max(end - start for start, end in itertools.pairwise(bounds))
    assert chains.max_seqlen_k == max(end - start for start, end in itertools.pairwise(key_bounds))
    visible = trie_visible(layout, window_left)
    assert _chain_pairs(chains, window_left) == collections.Counter(map(tuple, visible.nonzero().tolist()))


def _tile_classes(visible: torch.Tensor, query_tile: int, key_tile: int) -> torch.Tensor:
    """Each (query tile, key tile) of a row under its dense mask: 2 if the tile shows every pair, 1 if it shows some,
    0 if none; a tile at the row's end counts only the pairs inside the row."""
    num_tokens = visible.size(0)
    rows, columns = -(-num_tokens // query_tile), -(-num_tokens // key_tile)
    padded = torch.zeros(rows * query_tile, columns * key_tile, dtype=torch.bool)
    inside = torch.zeros_like(padded)
    padded[:num_tokens, :num_tokens] = visible
    inside[:num_tokens, :num_tokens] = True
    shape = (rows, query_tile, columns, key_tile)
    some = padded.view(shape).any(dim=3).any(dim=1)
    every = (padded | ~inside).view(shape).all(dim=3).all(dim=1)
    return torch.where(every, 2, some.long())


def _listed_tiles(counts: torch.Tensor, indices: torch.Tensor, columns: int) -> torch.Tensor:
    """The tiles a block-sparse list names, as a boolean matrix, after checking each row names its tiles once,
    ascending, in the int32 ``[1, 1, rows(, columns)]`` layout FA4 reads."""
    assert counts.dtype == indices.dtype == torch.int32 and indices.is_contiguous()
    assert counts.shape == (1, 1, counts.size(-1)) and indices.shape == (1, 1, counts.size(-1), columns)
    tiles = torch.zeros(counts.size(-1), columns, dtype=torch.bool)
    for row in range(counts.size(-1)):
        named = indices[0, 0, row, : counts[0, 0, row]]
        assert bool((named.diff() > 0).all()), f"row {row} names its tiles out of order or twice"
        tiles[row, named.long()] = True
    return tiles


@pytest.mark.parametrize(("query_tile", "key_tile"), [(4, 4), (4, 8), (8, 4), (16, 16), (128, 128), (128, 64)])
@pytest.mark.parametrize("case", ROW_CASES)
def test_tile_lists_name_exactly_the_tiles_the_mask_shows(monkeypatch, case, query_tile, key_tile):
    """FA4 computes a tile listed in full without the mask, masks one listed in part and skips the rest, so on rows
    of random shape the forward lists must name exactly the tiles the trie mask shows whole and those it shows in
    part. The backward lists, per key tile, must be their transpose."""
    monkeypatch.setitem(
        sys.modules, "flash_attn.cute.block_sparsity", SimpleNamespace(BlockSparseTensorsTorch=BlockSparseTensorsTorch)
    )
    monkeypatch.setattr(trie_attention, "_QUERY_TILE", query_tile)
    layout = random_trie_layout(case)
    forward, backward = trie_attention._tile_lists(layout.subtree_ends, key_tile)
    classes = _tile_classes(trie_visible(layout), query_tile, key_tile)
    rows, columns = classes.shape
    assert forward.block_size == backward.block_size == (query_tile, key_tile)
    full = _listed_tiles(forward.full_block_cnt, forward.full_block_idx, columns)
    partial = _listed_tiles(forward.mask_block_cnt, forward.mask_block_idx, columns)
    assert torch.equal(full, classes == 2)
    assert torch.equal(partial, classes == 1)
    assert torch.equal(_listed_tiles(backward.full_block_cnt, backward.full_block_idx, rows), full.T)
    assert torch.equal(_listed_tiles(backward.mask_block_cnt, backward.mask_block_idx, rows), partial.T)


@pytest.mark.parametrize("tile", [4, 6, 80])
@pytest.mark.parametrize("case", ROW_CASES)
def test_full_attentions_row_starts_each_chain_on_its_tile_and_masks_as_the_trie_row(monkeypatch, case, tile):
    """Full attention runs over the row with each chain moved to start at a row offset congruent to its first position
    modulo the forward key tile, as its sample starts in standard packing (AlignedRow). The rows keep their order and
    see each other exactly as in the trie row, a pad row is a key no other query sees, and the padding is at most a
    tile per chain."""
    monkeypatch.setitem(
        sys.modules, "flash_attn.cute.block_sparsity", SimpleNamespace(BlockSparseTensorsTorch=BlockSparseTensorsTorch)
    )
    monkeypatch.setattr(trie_attention, "_QUERY_TILE", TILE)
    monkeypatch.setattr(trie_attention, "_KEY_TILES", {8: TILE})
    monkeypatch.setattr(trie_attention, "_FORWARD_KEY_TILES", {8: tile})
    layout = random_trie_layout(case)
    row = TrieAttentionArgs(layout, torch.device("cpu")).aligned(8)

    positions = layout.positions
    starts = [0, *((positions[1:] != positions[:-1] + 1).nonzero().squeeze(1) + 1).tolist()]
    assert [int(row.index[start]) % tile for start in starts] == [int(positions[start]) % tile for start in starts]
    assert bool((row.index.diff() > 0).all()), "rows out of order"
    aligned_rows = torch.arange(row.num_tokens)
    ends = row.subtree_ends[: row.num_tokens]
    visible = (aligned_rows[None, :] <= aligned_rows[:, None]) & (aligned_rows[:, None] < ends[None, :])
    assert torch.equal(visible[row.index][:, row.index], trie_visible(layout))
    pad = torch.ones(row.num_tokens, dtype=torch.bool)
    pad[row.index] = False
    assert torch.equal(visible[:, pad], torch.eye(row.num_tokens, dtype=torch.bool)[:, pad]), "a query sees a pad key"
    assert row.num_tokens - layout.num_tokens <= (tile - 1) * len(starts)


@pytest.mark.parametrize("window", [None, 1, 4, 33], ids=["full", "window1", "window4", "window33"])
@pytest.mark.parametrize("case", [*EDGE_SAMPLES, *range(10)])
def test_attention_matches_the_trie_reference_on_random_rows(reference_flash_attn, monkeypatch, case, window):
    """Outputs and gradients in fp64 on rows of random shape, with grouped-query heads, a softmax scale, and tiles of
    8 queries by 4 keys."""
    monkeypatch.setattr(trie_attention, "_QUERY_TILE", 8)
    layout = random_trie_layout(case)
    trie = TrieAttentionArgs(layout, torch.device("cpu"))
    generator = torch.Generator().manual_seed(7)
    q = torch.randn(1, 4, layout.num_tokens, 16, dtype=torch.float64, generator=generator, requires_grad=True)
    k, v = (torch.randn(1, 2, layout.num_tokens, 16, dtype=torch.float64, generator=generator) for _ in range(2))
    k.requires_grad_()
    v.requires_grad_()
    weight = torch.randn(layout.num_tokens, 4, 16, dtype=torch.float64, generator=generator)

    got, _ = trie_attention_forward(None, q, k, v, None, scaling=0.3, sliding_window=window, miles_trie_attn_args=trie)
    got_grads = torch.autograd.grad((got[0] * weight).sum(), (q, k, v))
    want = reference_trie_attention(
        *(tensor[0].transpose(0, 1) for tensor in (q, k, v)),
        layout,
        window_left=None if window is None else window - 1,
        softmax_scale=0.3,
    )
    want_grads = torch.autograd.grad((want * weight).sum(), (q, k, v))
    torch.testing.assert_close(got[0], want)
    for got_grad, want_grad in zip(got_grads, want_grads, strict=True):
        torch.testing.assert_close(got_grad, want_grad)


def test_gather_rows_gathers_like_index_select_and_sums_each_rows_copies_in_fp32():
    """The forward is index_select; the backward adds each source row's copies in fp32 and rounds once, which in
    fp64 is index_add_ exactly."""
    generator = torch.Generator().manual_seed(0)
    rows = torch.randint(0, 50, (400,), generator=generator)
    source = torch.randn(50, 3, dtype=torch.float64, generator=generator, requires_grad=True)
    grad = torch.randn(400, 3, dtype=torch.float64, generator=generator)
    gathered = gather_rows(source, rows)
    assert torch.equal(gathered, source.index_select(0, rows))
    gathered.backward(grad)
    assert torch.equal(source.grad, torch.zeros(50, 3, dtype=torch.float64).index_add_(0, rows, grad))

    leaf = source.detach().bfloat16().requires_grad_()
    grad = grad.bfloat16()
    gather_rows(leaf, rows).backward(grad)
    assert leaf.grad.dtype == torch.bfloat16
    assert torch.equal(leaf.grad, torch.zeros(50, 3).index_add_(0, rows, grad.float()).bfloat16())


def test_attention_dropout_is_refused(reference_flash_attn):
    layout, trie = _trie_row()
    q = k = v = torch.zeros(1, 2, layout.num_tokens, 8)
    with pytest.raises(ValueError, match="dropout"):
        trie_attention_forward(None, q, k, v, None, dropout=0.1, miles_trie_attn_args=trie)


def test_a_head_dim_full_attention_was_not_checked_at_is_refused(reference_flash_attn):
    """FA4's backward is wrong at some head dims, so full attention runs only on those its masked path was checked
    at."""
    layout, trie = _trie_row()
    q = k = v = torch.zeros(1, 2, layout.num_tokens, 40)
    with pytest.raises(ValueError, match="head dims"):
        trie_attention_forward(None, q, k, v, None, miles_trie_attn_args=trie)


def test_a_layer_type_that_would_mix_across_samples_is_refused():
    config = SimpleNamespace(layer_types=["full_attention", "chunked_attention"], sliding_window=None)
    with pytest.raises(ValueError, match="chunked_attention"):
        validate_trie_model(config)


def test_linear_attention_other_than_gated_deltanet_is_refused():
    config = SimpleNamespace(layer_types=["linear_attention"], sliding_window=None)
    with pytest.raises(ValueError, match="GatedDeltaNet linear attention only"):
        validate_trie_model(config)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("layers_block_type", ["mamba", "attention"]),
        ("hybrid_override_pattern", "M-M*"),
        ("mamba_num_heads", 16),
        ("ssm_state_size", 128),
    ],
)
def test_hybrid_ssm_models_without_layer_types_are_refused(field, value):
    config = SimpleNamespace(**{field: value})
    with pytest.raises(ValueError, match=field):
        validate_trie_model(config)


def test_a_call_without_the_trie_row_is_refused(reference_flash_attn):
    q = k = v = torch.zeros(1, 2, 8, 8)
    with pytest.raises(ValueError, match="miles_trie_attn_args"):
        trie_attention_forward(None, q, k, v, None)


def test_a_sliding_window_outside_layer_types_is_refused():
    """Some models' layers pass ``sliding_window`` with no sliding layer type, so rows would lack its gather."""
    config = SimpleNamespace(layer_types=["full_attention"], sliding_window=8)
    with pytest.raises(ValueError, match="sliding_window=8"):
        validate_trie_model(config)


@pytest.mark.parametrize("argument", ["s_aux", "softcap"])
def test_attention_arguments_flash_attn_cannot_honor_are_refused(reference_flash_attn, argument):
    layout, trie = _trie_row()
    q = k = v = torch.zeros(1, 2, layout.num_tokens, 8)
    with pytest.raises(ValueError, match=argument):
        trie_attention_forward(None, q, k, v, None, miles_trie_attn_args=trie, **{argument: torch.ones(2)})
