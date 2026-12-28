"""AllGatherTokenDispatcher on two gloo EP ranks, with a per-row loop standing in for the grouped GEMMs.

Each rank's MoE output and the gradients of its tokens, routing scores and own experts must equal one rank routing
every token over all experts, also when every token picks the same rank's experts (the worst-case buffer fill);
under a capacity factor, the reference skips the rows each rank drops past its buffer.
"""

import functools

import pytest
import torch
from tests.fast.dist_utils import init_gloo, run_multiprocess
from torch.distributed.device_mesh import init_device_mesh

pytest.importorskip("torchtitan")

_TOKENS_PER_RANK, _DIM, _NUM_EXPERTS, _TOP_K = 6, 8, 4, 2


def _grouped_linear(routed_ND, num_tokens_per_expert_e, weight_eDD):
    """Expert e on its rows; the rows past the last offset, and their input grads, come out NaN, as unmasked as
    torch_tpu's grouped GEMM leaves them."""
    out_ND = torch.empty_like(routed_ND)
    start = 0
    for expert, end in enumerate(num_tokens_per_expert_e.cumsum(0).tolist()):
        out_ND[start:end] = routed_ND[start:end] @ weight_eDD[expert]
        start = end
    out_ND[start:] = routed_ND[start:] * float("nan")
    return out_ND


def _routing(world_size: int, *, skewed: bool):
    generator = torch.Generator().manual_seed(0)
    num_tokens = world_size * _TOKENS_PER_RANK
    x_TD = torch.randn(num_tokens, _DIM, generator=generator, dtype=torch.float64)
    scores_TK = torch.rand(num_tokens, _TOP_K, generator=generator, dtype=torch.float64)
    weight_EDD = torch.randn(_NUM_EXPERTS, _DIM, _DIM, generator=generator, dtype=torch.float64)
    grad_out_TD = torch.randn(num_tokens, _DIM, generator=generator, dtype=torch.float64)
    if skewed:  # every token picks rank 0's two experts
        ids_TK = torch.tensor([[0, 1]]).expand(num_tokens, _TOP_K)
    else:
        ids_TK = torch.stack([torch.randperm(_NUM_EXPERTS, generator=generator)[:_TOP_K] for _ in range(num_tokens)])
    return x_TD, scores_TK, ids_TK, weight_EDD, grad_out_TD


def _kept_rows(ids_TK, world_size: int, capacity: int):
    """Each rank keeps the first `capacity` rows of its experts by (position in its rank's microbatch, rank, k)."""
    experts_per_rank = _NUM_EXPERTS // world_size
    kept_TK = torch.zeros(ids_TK.shape, dtype=torch.bool)
    for rank in range(world_size):
        own_rows = sorted(
            (t % _TOKENS_PER_RANK, t // _TOKENS_PER_RANK, k)
            for t in range(ids_TK.shape[0])
            for k in range(_TOP_K)
            if int(ids_TK[t, k]) // experts_per_rank == rank
        )
        for position, source_rank, k in own_rows[:capacity]:
            kept_TK[source_rank * _TOKENS_PER_RANK + position, k] = True
    return kept_TK


def _reference(x_TD, scores_TK, ids_TK, weight_EDD, grad_out_TD, kept_TK):
    x_TD, scores_TK, weight_EDD = (t.clone().requires_grad_() for t in (x_TD, scores_TK, weight_EDD))
    out_TD = sum(
        (kept_TK[:, k, None] * scores_TK[:, k, None]) * torch.einsum("td,tdf->tf", x_TD, weight_EDD[ids_TK[:, k]])
        for k in range(_TOP_K)
    )
    out_TD.backward(grad_out_TD)
    return out_TD.detach(), x_TD.grad, scores_TK.grad, weight_EDD.grad


def _worker(rank: int, world_size: int, port: int, capacity_factor: float | None) -> None:
    init_gloo(rank, world_size, port=port)
    from miles.backends.torchtitan_utils.allgather_token_dispatcher import AllGatherTokenDispatcher

    mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("ep",))
    AllGatherTokenDispatcher.ep_mesh = property(lambda self: mesh)
    dispatcher = AllGatherTokenDispatcher(
        AllGatherTokenDispatcher.Config(num_experts=_NUM_EXPERTS, top_k=_TOP_K, capacity_factor=capacity_factor)
    )
    shard = slice(rank * _TOKENS_PER_RANK, (rank + 1) * _TOKENS_PER_RANK)
    num_local_experts = _NUM_EXPERTS // world_size
    local_experts = slice(rank * num_local_experts, (rank + 1) * num_local_experts)
    capacity = dispatcher._capacity(_TOKENS_PER_RANK, world_size)

    for skewed in (False, True):
        x_TD, scores_TK, ids_TK, weight_EDD, grad_out_TD = _routing(world_size, skewed=skewed)
        kept_TK = _kept_rows(ids_TK, world_size, capacity)
        if capacity_factor is not None and skewed:
            assert not kept_TK.all()  # the cap drops rows
        expected = _reference(x_TD, scores_TK, ids_TK, weight_EDD, grad_out_TD, kept_TK)

        x_local = x_TD[shard].clone().requires_grad_()
        scores_local = scores_TK[shard].clone().requires_grad_()
        weight_local = weight_EDD[local_experts].clone().requires_grad_()
        counts_E = torch.bincount(ids_TK[shard].flatten(), minlength=_NUM_EXPERTS)
        routed_ND, num_tokens_per_local_expert_e, metadata = dispatcher.dispatch(
            x_local, scores_local, ids_TK[shard], counts_E
        )
        assert routed_ND.shape == (capacity, _DIM)
        if capacity_factor == 1.5 and skewed and rank == 0:
            # rank 0's two experts get 12 rows each; the 18-row buffer keeps the first 9 positions of both
            assert num_tokens_per_local_expert_e.tolist() == [9, 9]
        routed_out_ND = _grouped_linear(routed_ND, num_tokens_per_local_expert_e, weight_local)
        out_TD = dispatcher.combine(routed_out_ND, metadata, x_local)
        out_TD.backward(grad_out_TD[shard])

        got = (out_TD.detach(), x_local.grad, scores_local.grad, weight_local.grad)
        want = (expected[0][shard], expected[1][shard], expected[2][shard], expected[3][local_experts])
        for name, actual, reference in zip(("out", "dx", "dscores", "dweight"), got, want, strict=True):
            torch.testing.assert_close(
                actual, reference, msg=lambda m, name=name, skewed=skewed: f"skewed={skewed} {name}: {m}"
            )


@pytest.mark.parametrize("capacity_factor", [None, 1.0, 1.5])
def test_allgather_dispatch_equals_routing_every_token_on_one_rank(capacity_factor):
    run_multiprocess(functools.partial(_worker, capacity_factor=capacity_factor), world_size=2)


def _unwritten_rows_worker(rank: int, world_size: int, port: int, capacity_factor: float | None) -> None:
    """_worker under a scatter-add that leaves the rows its index does not name unwritten (NaN here)."""
    index_add_ = torch.Tensor.index_add_

    def index_add_named_rows_only(self, dim, index, source):
        assert dim == 0 and self.dim() == 2
        named_M = torch.zeros(self.shape[0], dtype=torch.bool)
        named_M[index.long()] = True
        return index_add_(self, dim, index, source).masked_fill_(~named_M.unsqueeze(1), float("nan"))

    torch.Tensor.index_add_ = index_add_named_rows_only
    _worker(rank, world_size, port, capacity_factor)


@pytest.mark.parametrize("capacity_factor", [None, 1.0, 1.5])
def test_the_sum_writes_every_token_row_also_under_a_cap(capacity_factor):
    run_multiprocess(functools.partial(_unwritten_rows_worker, capacity_factor=capacity_factor), world_size=2)


def _cross_rank_padding_worker(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    from miles.backends.torchtitan_utils.allgather_token_dispatcher import AllGatherTokenDispatcher, valid_token_mask

    mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("ep",))
    AllGatherTokenDispatcher.ep_mesh = property(lambda self: mesh)
    # 12 routed rows/rank -> capacity 15; rank 0 has 1 real token (2 rows) + 5 pad, rank 1 has 6 real tokens (12 rows).
    dispatcher = AllGatherTokenDispatcher(
        AllGatherTokenDispatcher.Config(num_experts=_NUM_EXPERTS, top_k=_TOP_K, capacity_factor=1.25)
    )
    shard = slice(rank * _TOKENS_PER_RANK, (rank + 1) * _TOKENS_PER_RANK)
    num_local_experts = _NUM_EXPERTS // world_size
    local_experts = slice(rank * num_local_experts, (rank + 1) * num_local_experts)

    x_TD, scores_TK, ids_TK, weight_EDD, grad_out_TD = _routing(world_size, skewed=True)
    valid_all_T = torch.tensor([True] + [False] * (_TOKENS_PER_RANK - 1) + [True] * _TOKENS_PER_RANK)
    # Every real row across both ranks (14 total) fits inside capacity=15; only 1 pad row (rank 0, pos 1, k 0) enters.
    kept_TK = torch.zeros_like(ids_TK, dtype=torch.bool)
    kept_TK[0, :] = True  # rank 0 real token
    kept_TK[_TOKENS_PER_RANK:, :] = True  # all 6 rank 1 real tokens
    kept_TK[1, 0] = True  # earliest padding row fills the 15th slot
    expected = _reference(x_TD, scores_TK, ids_TK, weight_EDD, grad_out_TD, kept_TK)

    x_local = x_TD[shard].clone().requires_grad_()
    scores_local = scores_TK[shard].clone().requires_grad_()
    weight_local = weight_EDD[local_experts].clone().requires_grad_()
    counts_E = torch.bincount(ids_TK[shard].flatten(), minlength=_NUM_EXPERTS)
    with valid_token_mask(valid_all_T[shard]):
        routed_ND, num_tokens_per_local_expert_e, metadata = dispatcher.dispatch(
            x_local, scores_local, ids_TK[shard], counts_E
        )
    routed_out_ND = _grouped_linear(routed_ND, num_tokens_per_local_expert_e, weight_local)
    out_TD = dispatcher.combine(routed_out_ND, metadata, x_local)
    out_TD.backward(grad_out_TD[shard])

    got = (out_TD.detach(), x_local.grad, scores_local.grad, weight_local.grad)
    want = (expected[0][shard], expected[1][shard], expected[2][shard], expected[3][local_experts])
    for name, actual, reference in zip(("out", "dx", "dscores", "dweight"), got, want, strict=True):
        torch.testing.assert_close(actual, reference, msg=lambda m, name=name: f"rank={rank} {name}: {m}")


def test_short_rank_padding_does_not_evict_long_rank_real_tokens():
    run_multiprocess(_cross_rank_padding_worker, world_size=2)


def test_capacity_clamps_huge_finite_factor_without_overflow():
    from miles.backends.torchtitan_utils.allgather_token_dispatcher import AllGatherTokenDispatcher

    dispatcher = AllGatherTokenDispatcher(
        AllGatherTokenDispatcher.Config(num_experts=_NUM_EXPERTS, top_k=_TOP_K, capacity_factor=1e308)
    )
    assert dispatcher._capacity(_TOKENS_PER_RANK, ep_size=2) == 2 * _TOKENS_PER_RANK * _TOP_K


def test_gather_and_sum_copies_accumulate_bf16_in_fp32():
    """Summing 1.0 + 16 * (1/512) in bf16 rounds every increment away to 1.0; fp32 accumulation yields 1.03125."""
    from miles.backends.torchtitan_utils.allgather_token_dispatcher import _GatherCopies, _SumCopies

    rows = torch.tensor([[1.0]] + [[1.0 / 512.0]] * 16, dtype=torch.bfloat16)
    indices = torch.zeros(rows.shape[0], dtype=torch.int32)
    expected = torch.tensor([[1.03125]], dtype=torch.bfloat16)

    summed = _SumCopies.apply(rows, indices, 1, True)
    assert torch.equal(summed, expected)

    tokens = torch.zeros((1, 1), dtype=torch.bfloat16, requires_grad=True)
    _GatherCopies.apply(tokens, indices, True).backward(rows)
    assert torch.equal(tokens.grad, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_tokens_without_a_buffer_row_sum_to_exact_zero_and_get_zero_gradient(dtype):
    from miles.backends.torchtitan_utils.allgather_token_dispatcher import _GatherCopies, _SumCopies

    num_tokens = 7
    indices = torch.tensor([5, 1, 5, 2], dtype=torch.int32)  # tokens 0, 3, 4, 6 have no row
    rows = torch.arange(1, 13, dtype=torch.float32).reshape(4, 3).to(dtype).requires_grad_()
    expected = torch.zeros(num_tokens, 3, dtype=torch.float32)
    expected.index_add_(0, indices, rows.detach().float())

    summed = _SumCopies.apply(rows, indices, num_tokens, False)
    assert summed.dtype == dtype and torch.equal(summed, expected.to(dtype))
    assert torch.equal(summed[[0, 3, 4, 6]], torch.zeros(4, 3, dtype=dtype))
    grad_out = torch.arange(num_tokens * 3, dtype=torch.float32).reshape(num_tokens, 3).to(dtype) + 1
    summed.backward(grad_out)
    assert torch.equal(rows.grad, grad_out[indices])

    tokens = torch.ones(num_tokens, 3, dtype=dtype, requires_grad=True)
    _GatherCopies.apply(tokens, indices, False).backward(rows.detach())
    assert torch.equal(tokens.grad, expected.to(dtype))
    assert torch.equal(tokens.grad[[0, 3, 4, 6]], torch.zeros(4, 3, dtype=dtype))


def _capped_flag_worker(rank: int, world_size: int, port: int) -> None:
    """The dispatcher passes covers_every_token=False exactly when its buffer is capped, forward and backward."""
    init_gloo(rank, world_size, port=port)
    from miles.backends.torchtitan_utils import allgather_token_dispatcher
    from miles.backends.torchtitan_utils.allgather_token_dispatcher import AllGatherTokenDispatcher

    mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("ep",))
    AllGatherTokenDispatcher.ep_mesh = property(lambda self: mesh)
    flags = []
    sum_copies = allgather_token_dispatcher._sum_copies

    def recording_sum_copies(rows, indices, num_tokens, *, covers_every_token):
        flags.append(covers_every_token)
        return sum_copies(rows, indices, num_tokens, covers_every_token=covers_every_token)

    allgather_token_dispatcher._sum_copies = recording_sum_copies
    shard = slice(rank * _TOKENS_PER_RANK, (rank + 1) * _TOKENS_PER_RANK)
    num_local_experts = _NUM_EXPERTS // world_size
    for capacity_factor, expected in ((None, True), (2.0, True), (1.5, False)):
        dispatcher = AllGatherTokenDispatcher(
            AllGatherTokenDispatcher.Config(num_experts=_NUM_EXPERTS, top_k=_TOP_K, capacity_factor=capacity_factor)
        )
        x_TD, scores_TK, ids_TK, weight_EDD, grad_out_TD = _routing(world_size, skewed=True)
        x_local = x_TD[shard].clone().requires_grad_()
        counts_E = torch.bincount(ids_TK[shard].flatten(), minlength=_NUM_EXPERTS)
        routed_ND, counts_e, metadata = dispatcher.dispatch(x_local, scores_TK[shard].clone(), ids_TK[shard], counts_E)
        weight_local = weight_EDD[rank * num_local_experts : (rank + 1) * num_local_experts]
        out_TD = dispatcher.combine(_grouped_linear(routed_ND, counts_e, weight_local), metadata, x_local)
        out_TD.backward(grad_out_TD[shard])
        assert flags == [expected, expected], (capacity_factor, flags)  # combine's sum, then the gather's backward
        flags.clear()


def test_only_a_capped_buffer_adds_the_zero_rows():
    run_multiprocess(_capped_flag_worker, world_size=2)
