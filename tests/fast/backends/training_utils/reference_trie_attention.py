"""Plain-PyTorch trie attention, the reference the trie packing tests compare kernels and layouts against."""

import torch

from miles.backends.training_utils.data.trie_packing import TriePackedLayout


def reference_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    visible: torch.Tensor,
    *,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Attention of ``[queries, heads, dim]`` queries over ``[keys, kv_heads, dim]`` keys and values, query ``q``
    seeing key ``p`` iff ``visible[q, p]``."""
    group = query.size(1) // key.size(1)
    scale = query.size(-1) ** -0.5 if softmax_scale is None else softmax_scale
    scores = torch.einsum("qhd,khd->hqk", query, key.repeat_interleave(group, 1)) * scale
    weights = scores.masked_fill(~visible, float("-inf")).softmax(-1)
    return torch.einsum("hqk,khd->qhd", weights, value.repeat_interleave(group, 1))


def trie_visible(layout: TriePackedLayout, window_left: int | None = None) -> torch.Tensor:
    """The trie mask over a row, ``[T, T]``: key ``p`` is visible to query ``q`` iff ``p <= q < subtree_ends[p]``
    and, with ``window_left``, ``q`` is at most ``window_left`` positions past ``p``."""
    rows = torch.arange(layout.num_tokens)
    visible = (rows[None, :] <= rows[:, None]) & (rows[:, None] < layout.subtree_ends[None, :])
    if window_left is not None:
        visible &= layout.positions[:, None] - layout.positions[None, :] <= window_left
    return visible


def reference_trie_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    layout: TriePackedLayout,
    *,
    window_left: int | None = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Trie attention over a row's ``[T, heads, dim]`` tensors, in place under the trie mask (``trie_visible``)."""
    visible = trie_visible(layout, window_left).to(query.device)
    return reference_attention(query, key, value, visible, softmax_scale=softmax_scale)
