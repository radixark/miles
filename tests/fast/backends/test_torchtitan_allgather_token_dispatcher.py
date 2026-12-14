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
    """Each rank keeps `capacity` rows of its experts, shallowest first. A row's depth is its place among its
    expert's rows ordered by (position in its rank's microbatch, rank, k); equal depths go in expert order."""
    experts_per_rank = _NUM_EXPERTS // world_size
    kept_TK = torch.zeros(ids_TK.shape, dtype=torch.bool)
    for rank in range(world_size):
        rows_by_expert = {}
        for t in range(ids_TK.shape[0]):
            for k in range(_TOP_K):
                expert = int(ids_TK[t, k])
                if expert // experts_per_rank == rank:
                    position = (t % _TOKENS_PER_RANK, t // _TOKENS_PER_RANK, k)
                    rows_by_expert.setdefault(expert, []).append((position, t, k))
        ranked = sorted(
            (depth, expert, t, k)
            for expert, rows in rows_by_expert.items()
            for depth, (_, t, k) in enumerate(sorted(rows))
        )
        for _, _, t, k in ranked[:capacity]:
            kept_TK[t, k] = True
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
            # rank 0's two experts get 12 rows each; the 18-row buffer keeps 9 of each, not 12 and 6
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
