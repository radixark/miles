"""Fast unit tests for Blackwell cuDNN Indexed QSA dispatch guards and index preparation."""

import torch

from miles.kernels.attention.qsa.cudnn_indexed_attention import (
    cudnn_qsa_indexed_available,
    prepare_cudnn_qsa_indices,
)


def test_prepare_cudnn_qsa_indices_padding_and_clamp():
    sel = torch.tensor([[0, 1, 2], [3, 4, -1]], dtype=torch.int64)
    out = prepare_cudnn_qsa_indices(sel, total_k=2)
    assert out.dtype == torch.int32
    assert out.shape == (2, 4)
    assert out.is_contiguous()
    assert torch.equal(out, torch.tensor([[0, 1, 2, -1], [3, 4, -1, -1]], dtype=torch.int32))

    wide = torch.zeros((2, 2100), dtype=torch.int32)
    clamped = prepare_cudnn_qsa_indices(wide, total_k=2)
    assert clamped.shape == (2, 2052)


def test_prepare_cudnn_qsa_indices_cp_row_scatter():
    sel = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32)
    query_rows = torch.tensor([1, 4], dtype=torch.int64)
    full = prepare_cudnn_qsa_indices(sel, total_k=6, query_rows=query_rows)
    assert full.shape == (6, 4)
    assert torch.equal(full[1], sel[0])
    assert torch.equal(full[4], sel[1])
    for r in (0, 2, 3, 5):
        assert (full[r] == -1).all()


def test_cudnn_qsa_indexed_available_rejects_cpu_and_invalid_shapes():
    q = torch.randn(8, 16, 256, dtype=torch.bfloat16)
    k = torch.randn(8, 2, 256, dtype=torch.bfloat16)
    v = torch.randn(8, 2, 256, dtype=torch.bfloat16)
    sel = torch.zeros(8, 64, dtype=torch.int32)
    # CPU tensors must always fall back cleanly to Triton/reference.
    assert not cudnn_qsa_indexed_available(q, k, v, sel)
    # Mismatched T_q != T_k without query_rows must return False.
    assert not cudnn_qsa_indexed_available(q[:4], k, v, sel[:4])
    # Unsupported head_dim != 256 must return False.
    assert not cudnn_qsa_indexed_available(q[..., :128], k[..., :128], v[..., :128], sel)
