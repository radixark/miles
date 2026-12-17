"""Fast unit tests for fused Triton QSA indexer alignment and top-k fallback semantics."""

import torch

from miles.kernels.attention.qsa.indexer import (
    SCORE_ROW_ALIGN,
    aligned_num_blocks,
    qsa_aligned_topk,
)


def test_aligned_num_blocks_multiples_of_four():
    assert SCORE_ROW_ALIGN == 4
    assert aligned_num_blocks(0) == 0
    for nb in (1, 2, 3, 4):
        assert aligned_num_blocks(nb) == 4
    for nb in (65, 66, 67, 68):
        assert aligned_num_blocks(nb) == 68
    for nb in (129, 257, 1001, 2049):
        padded = aligned_num_blocks(nb)
        assert padded >= nb
        assert padded % SCORE_ROW_ALIGN == 0
        assert padded - nb < SCORE_ROW_ALIGN


def test_qsa_aligned_topk_masks_neginf_and_padding_on_odd_block_counts():
    torch.manual_seed(0)
    for nb in (5, 65, 129):
        nb_pad = aligned_num_blocks(nb)
        logits = torch.full((16, nb_pad), float("-inf"), dtype=torch.float32)
        logits[:, :nb] = torch.randn(16, nb, dtype=torch.float32)
        # First two rows are all -inf (e.g. queries before first full compressed block).
        logits[:2, :] = float("-inf")

        k = min(8, nb)
        _, idx = qsa_aligned_topk(logits, k, nb)

        assert idx.shape == (16, k)
        assert (idx[:2] == -1).all()
        assert (idx[2:] >= 0).all()
        assert (idx[2:] < nb).all()

        # Verify exact top-k set parity against reference torch.topk on unpadded logits.
        ref_scores, ref_idx = torch.topk(logits[:, :nb], k, dim=-1)
        ref_idx = ref_idx.masked_fill(ref_scores == float("-inf"), -1)
        assert torch.equal(idx[2:].sort(dim=-1).values, ref_idx[2:].sort(dim=-1).values)
