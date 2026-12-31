"""Plain-PyTorch stand-ins for the flash-attn calls trie attention makes, for the CPU tests.

``flash_attn_varlen_func`` stands in for the sliding-window call. ``use_reference_flash_attn_4`` puts
``flash_attn_func`` in place of the FlashAttention 4 call for full attention and shrinks the tiles, so that short rows
span many, the forward's key tile unlike the backward's as at head dim 256. That call attends with the mask its aux
tensor gives (key ``p`` visible to query ``q`` iff ``p <= q < subtree_ends[p]``), after checking that each of its tile
lists, forward and backward, skips only tiles the mask hides and lists as full only tiles it shows whole.
"""

import sys
from types import SimpleNamespace
from typing import NamedTuple

import torch
from tests.fast.backends.training_utils.reference_trie_attention import reference_attention

from miles.backends.fsdp_utils.adaptations.trie import attention as trie_attention

TILE = 4
FORWARD_KEY_TILE = 6
# Head dims the stand-in serves, small ones that real FA4 refuses (trie_attention._KEY_TILES) included.
HEAD_DIMS = (8, 16, 24, 32, 64)


def flash_attn_varlen_func(
    q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal, window_size, softmax_scale
):
    """flash_attn_varlen_func on ``[tokens, heads, dim]`` tensors: each sequence's queries attend to its keys, the
    causal diagonal aligned bottom-right, at most ``window_size[0]`` keys back (any number if negative)."""
    assert causal
    assert v.size(-1) == q.size(-1), "flash-attn takes values of the queries' head dim"

    def sequence_and_distance_to_end(cu_seqlens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sequence = torch.repeat_interleave(torch.arange(cu_seqlens.numel() - 1), cu_seqlens.diff().long())
        return sequence, cu_seqlens[sequence + 1] - torch.arange(sequence.numel())

    query_sequence, query_distance = sequence_and_distance_to_end(cu_seqlens_q)
    key_sequence, key_distance = sequence_and_distance_to_end(cu_seqlens_k)
    behind = key_distance[None, :] - query_distance[:, None]  # how many keys back from the query's diagonal
    visible = (query_sequence[:, None] == key_sequence[None, :]) & (behind >= 0)
    if window_size[0] >= 0:
        visible &= behind <= window_size[0]
    return reference_attention(q, k, v, visible, softmax_scale=softmax_scale)


class BlockSparseTensorsTorch(NamedTuple):
    mask_block_cnt: torch.Tensor
    mask_block_idx: torch.Tensor
    full_block_cnt: torch.Tensor
    full_block_idx: torch.Tensor
    block_size: tuple[int, int]


def _listed(counts: torch.Tensor, indices: torch.Tensor, columns: int) -> torch.Tensor:
    """The tiles a list names, as a ``[rows, columns]`` boolean matrix."""
    tiles = torch.zeros(counts.size(-1), columns, dtype=torch.bool)
    for row in range(counts.size(-1)):
        tiles[row, indices[0, 0, row, : counts[0, 0, row]].long()] = True
    return tiles


def _check_tile_lists(tiles: BlockSparseTensorsTorch, visible: torch.Tensor, *, per_key_tile: bool) -> None:
    """Check that block-sparse lists skip only tiles ``visible`` hides and list as full only tiles it shows whole;
    the backward's lists run per key tile (``per_key_tile``), the forward's per query tile."""
    length = visible.size(0)
    query_tile, key_tile = tiles.block_size
    query_tiles, key_tiles = -(-length // query_tile), -(-length // key_tile)
    columns = query_tiles if per_key_tile else key_tiles
    partial = _listed(tiles.mask_block_cnt, tiles.mask_block_idx, columns)
    full = _listed(tiles.full_block_cnt, tiles.full_block_idx, columns)
    if per_key_tile:
        partial, full = partial.T, full.T

    def per_pair(listed: torch.Tensor) -> torch.Tensor:
        return listed.repeat_interleave(query_tile, 0)[:length].repeat_interleave(key_tile, 1)[:, :length]

    assert not (partial & full).any(), "a tile listed both in part and in full"
    assert not (visible & ~per_pair(partial | full)).any(), "a skipped tile holds a visible pair"
    assert visible[per_pair(full)].all(), "a tile listed in full holds a hidden pair"


def flash_attn_func(q, k, v, *, softmax_scale, mask_mod, aux_tensors, block_sparse_tensors, block_sparse_tensors_bwd):
    """FA4's flash_attn_func on one ``[1, T, heads, dim]`` sequence, with the trie mask and its tile lists."""
    length, heads = q.size(1), q.size(2)
    positions = torch.arange(length)
    visible = (positions[None, :] <= positions[:, None]) & (positions[:, None] < aux_tensors[0][None, :length])
    _check_tile_lists(block_sparse_tensors, visible, per_key_tile=False)
    _check_tile_lists(block_sparse_tensors_bwd, visible, per_key_tile=True)
    group = heads // k.size(2)
    scale = q.size(-1) ** -0.5 if softmax_scale is None else softmax_scale
    scores = torch.einsum("qhd,khd->hqk", q[0], k[0].repeat_interleave(group, 1)) * scale
    weights = scores.masked_fill(~visible, float("-inf")).softmax(-1)
    return torch.einsum("hqk,khd->qhd", weights, v[0].repeat_interleave(group, 1))[None], None


def use_reference_flash_attn_4(monkeypatch) -> None:
    """FA4 replaced by ``flash_attn_func`` above, with tiles of ``TILE`` tokens at ``HEAD_DIMS`` (forward key tiles of
    ``FORWARD_KEY_TILE``)."""
    monkeypatch.setitem(sys.modules, "flash_attn.cute", SimpleNamespace(flash_attn_func=flash_attn_func))
    monkeypatch.setitem(
        sys.modules, "flash_attn.cute.block_sparsity", SimpleNamespace(BlockSparseTensorsTorch=BlockSparseTensorsTorch)
    )
    monkeypatch.setattr(trie_attention, "_trie_mask", lambda: None)
    monkeypatch.setattr(trie_attention, "_QUERY_TILE", TILE)
    monkeypatch.setattr(trie_attention, "_KEY_TILES", dict.fromkeys(HEAD_DIMS, TILE))
    monkeypatch.setattr(trie_attention, "_FORWARD_KEY_TILES", dict.fromkeys(HEAD_DIMS, FORWARD_KEY_TILE))
