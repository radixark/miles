"""Gathers over a trie row: the row cut into chains for a varlen kernel, each with the keys it reads
(``trie_chains``), and a row gather whose backward sums a shared row's copies in fp32 (``gather_rows``).

A token the samples share is stored once in a trie row, and gathered once for every chain that reads it, so its
gradient is a sum over those copies. ``index_select``'s own backward adds the copies in the source dtype, rounding
to bf16 after each one, which leaves a trie row's gradients measurably less accurate than standard packing's.
"""

import dataclasses
import itertools
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TrieChains:
    """A trie row cut into chains, as a varlen kernel's sequences. ``cu_seqlens_q`` and ``max_seqlen_q`` bound the
    chains in the row; ``key_index`` lists each chain's keys as indices into the row's tokens, bounded by
    ``cu_seqlens_k`` and ``max_seqlen_k``."""

    cu_seqlens_q: torch.Tensor
    max_seqlen_q: int
    key_index: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_k: int

    def to(self, device: torch.device) -> "TrieChains":
        return dataclasses.replace(
            self,
            cu_seqlens_q=self.cu_seqlens_q.to(device),
            key_index=self.key_index.to(device),
            cu_seqlens_k=self.cu_seqlens_k.to(device),
        )


def trie_chains(positions: torch.Tensor, window_left: int | None = None, start_multiple: int = 1) -> TrieChains:
    """The trie row whose tokens sit at logical ``positions`` cut into chains, each chain's keys being its ancestors'
    tokens and then its own.

    A chain is a longest run of tokens each one position past the token before it, which is then its parent. A chain
    whose first token is at position ``d`` has ``d`` ancestors, one at each position below; depth-first order puts
    only a parent's subtree between the parent and its child, so the ancestor at position ``k`` is the latest earlier
    token at position ``k``. With ``window_left``, a chain keeps only its last ``window_left`` ancestors, extended back
    so that its keys start at a logical position that is a multiple of ``start_multiple``.
    """
    starts = (positions[1:] != positions[:-1] + 1).nonzero().squeeze(1) + 1
    bounds = [0, *starts.tolist(), positions.numel()]
    # path[k]: the index of the latest token at position k so far, the next chain's ancestor at k
    path = torch.empty(int(positions.max()) + 1, dtype=torch.long)
    keys, key_lengths = [], []
    for (start, end), first in zip(itertools.pairwise(bounds), positions[bounds[:-1]].tolist(), strict=True):
        ancestor_count = first if window_left is None else min(first, window_left)
        ancestor_count += (first - ancestor_count) % start_multiple
        own = torch.arange(start, end)
        keys += [path[first - ancestor_count : first].clone(), own]
        path[first : first + end - start] = own
        key_lengths.append(ancestor_count + end - start)
    lengths = torch.tensor(bounds, dtype=torch.int32).diff()
    return TrieChains(
        cu_seqlens_q=torch.tensor(bounds, dtype=torch.int32),
        max_seqlen_q=int(lengths.max()),
        key_index=torch.cat(keys),
        cu_seqlens_k=torch.tensor([0, *itertools.accumulate(key_lengths)], dtype=torch.int32),
        max_seqlen_k=max(key_lengths),
    )


class _GatherRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(rows)
        ctx.source_shape = source.shape
        return source.index_select(0, rows)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        (rows,) = ctx.saved_tensors
        total = grad.new_zeros(ctx.source_shape, dtype=torch.promote_types(grad.dtype, torch.float32))
        return total.index_add_(0, rows, grad.to(total.dtype)).to(grad.dtype), None


def gather_rows(source: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """``source.index_select(0, rows)``, with a backward that sums each source row's copies in fp32."""
    return _GatherRows.apply(source, rows)
