"""`miles.kernels.tpu.moe_combine.onehot_sum` against the index_add_ it replaces in AllGatherTokenDispatcher (CPU).

The cases rebuild what the capped dispatcher hands `_sum_copies`: ep*T gathered tokens, each routed to top_k distinct
experts, this rank's buffer holding the rows of its local experts in expert order up to a capacity (so some tokens own
several rows and most own none), the rows of other ranks' experts zeroed but still carrying their token index.
"""

import math

import pytest
import torch
from tests.ci.ci_register import register_cpu_ci

from miles.kernels.tpu.moe_combine import onehot_sum

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

_F32_ULP = 2.0**-24


def _case(seed: int, *, tokens=96, top_k=4, experts=16, ep=4, capacity_factor=2.0, dtype=torch.bfloat16, hidden=24):
    """rows_CD, token_indices_C, num_tokens as the dispatcher builds them for EP rank 1 of `ep`."""
    gen = torch.Generator().manual_seed(seed)
    num_tokens = tokens * ep
    local_experts = experts // ep
    rank = 1
    expert_ids_TK = torch.stack([torch.randperm(experts, generator=gen)[:top_k] for _ in range(num_tokens)])
    local_ids_N = expert_ids_TK.reshape(-1) - rank * local_experts
    is_local_N = (local_ids_N >= 0) & (local_ids_N < local_experts)
    order_N = torch.argsort(torch.where(is_local_N, local_ids_N, local_experts), stable=True)
    capacity = min(math.ceil(capacity_factor * tokens * top_k), order_N.shape[0])
    order_C = order_N[:capacity]
    token_indices_C = (order_C // top_k).to(torch.int32)
    rows_CD = torch.randn(capacity, hidden, generator=gen).to(dtype) * 3
    rows_CD = torch.where(is_local_N[order_C].unsqueeze(1), rows_CD, 0)
    return rows_CD, token_indices_C, num_tokens


def _scatter_sum(rows_CD, token_indices_C, num_tokens):
    """The dispatcher's stock sum: zeros + index_add_ in f32, rounded once to the rows' dtype."""
    acc_dtype = torch.promote_types(rows_CD.dtype, torch.float32)
    sum_MD = rows_CD.new_zeros(num_tokens, rows_CD.shape[-1], dtype=acc_dtype)
    return sum_MD.index_add_(0, token_indices_C, rows_CD.to(acc_dtype)).to(rows_CD.dtype)


@pytest.mark.parametrize("seed", range(4))
def test_the_cases_have_collisions_and_tokens_without_rows(seed):
    rows_CD, token_indices_C, num_tokens = _case(seed)
    counts = torch.bincount(token_indices_C.long(), minlength=num_tokens)
    assert (counts == 0).sum() > 0 and (counts > 1).sum() > 0
    assert (rows_CD == 0).all(dim=1).sum() > 0  # the other ranks' rows, zeroed


@pytest.mark.parametrize("seed", range(4))
def test_onehot_equals_the_f32_scatter_up_to_reassociation(seed):
    """A token's sum has at most top_k terms; reordering a k-term f32 sum moves it by at most (k - 1) ulp of the sum of
    the terms' magnitudes, so that bound (not a loose rtol) is the tolerance."""
    rows_CD, token_indices_C, num_tokens = _case(seed, dtype=torch.float32, top_k=4)
    scatter = _scatter_sum(rows_CD, token_indices_C, num_tokens)
    onehot = onehot_sum(rows_CD, token_indices_C, num_tokens)
    assert onehot.dtype == torch.float32 and onehot.shape == scatter.shape
    abs_sum = _scatter_sum(rows_CD.abs().double(), token_indices_C, num_tokens)
    assert ((onehot.double() - scatter.double()).abs() <= 3 * _F32_ULP * abs_sum).all()


@pytest.mark.parametrize("seed", range(4))
def test_onehot_bf16_rows_round_the_f32_sum_once(seed):
    """bf16 rows: the matmul accumulates in f32 and rounds once, as the scatter does; where the two f32 sums straddle
    a bf16 rounding boundary the results differ by one bf16 ulp, never more."""
    rows_CD, token_indices_C, num_tokens = _case(seed, dtype=torch.bfloat16)
    scatter = _scatter_sum(rows_CD, token_indices_C, num_tokens)
    onehot = onehot_sum(rows_CD, token_indices_C, num_tokens)
    assert onehot.dtype == torch.bfloat16
    ulp = torch.maximum(scatter.abs(), onehot.abs()).float() * 2.0**-7
    assert ((onehot.float() - scatter.float()).abs() <= ulp).all()


def test_tokens_without_a_row_are_plus_zero():
    rows_CD, token_indices_C, num_tokens = _case(3)
    counts = torch.bincount(token_indices_C.long(), minlength=num_tokens)
    out = onehot_sum(rows_CD, token_indices_C, num_tokens)
    assert torch.isfinite(out).all()
    assert (out[counts == 0].view(torch.int16) == 0).all(), "+0.0, not -0.0 or a denormal"
    # a -0.0 row sums to +0.0 in both (the sum starts from +0.0 zeros)
    rows = torch.tensor([[-0.0, 1.0], [0.0, 0.0]], dtype=torch.bfloat16)
    idx = torch.tensor([0, 1], dtype=torch.int32)
    assert torch.equal(onehot_sum(rows, idx, 2).view(torch.int16), _scatter_sum(rows, idx, 2).view(torch.int16))


def test_the_dispatcher_shape_runs_on_cpu_at_a_reduced_hidden_size():
    # ep 16 x 1024 tokens x top-k 10, 32 local experts of 512, capacity 2.0: the 2.4T trainer's chunk, hidden 8
    rows_CD, token_indices_C, num_tokens = _case(7, tokens=1024, top_k=10, experts=512, ep=16, hidden=8)
    assert (num_tokens, rows_CD.shape[0]) == (16384, 20480)
    scatter = _scatter_sum(rows_CD, token_indices_C, num_tokens)
    onehot = onehot_sum(rows_CD, token_indices_C, num_tokens)
    ulp = torch.maximum(scatter.abs(), onehot.abs()).float() * 2.0**-7
    assert ((onehot.float() - scatter.float()).abs() <= ulp).all()


@pytest.mark.parametrize("seed", range(2))
def test_the_dispatchers_autograd_functions_agree_in_both_modes(seed):
    """_SumCopies forward and _GatherCopies backward are the sum; their adjoints are the gather in both modes."""
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.allgather_token_dispatcher import _GatherCopies, _SumCopies

    rows_CD, token_indices_C, num_tokens = _case(seed, dtype=torch.float32)
    grad_MD = torch.randn(num_tokens, rows_CD.shape[-1], generator=torch.Generator().manual_seed(seed + 100))
    tokens_MD = torch.randn(num_tokens, rows_CD.shape[-1], generator=torch.Generator().manual_seed(seed + 200))
    abs_sum = _scatter_sum(rows_CD.abs().double(), token_indices_C, num_tokens)
    results = {}
    for onehot in (False, True):
        rows = rows_CD.clone().requires_grad_()
        out = _SumCopies.apply(rows, token_indices_C, num_tokens, onehot)
        out.backward(grad_MD)
        tokens = tokens_MD.clone().requires_grad_()
        copies = _GatherCopies.apply(tokens, token_indices_C, onehot)
        copies.backward(rows_CD)
        results[onehot] = (out.detach(), rows.grad, copies.detach(), tokens.grad)
    scatter, onehot = results[False], results[True]
    assert ((onehot[0].double() - scatter[0].double()).abs() <= 3 * _F32_ULP * abs_sum).all()
    assert torch.equal(onehot[1], scatter[1])  # the sum's backward is the same gather
    assert torch.equal(onehot[2], scatter[2])  # the gather's forward is the same gather
    assert ((onehot[3].double() - scatter[3].double()).abs() <= 3 * _F32_ULP * abs_sum).all()
