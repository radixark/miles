"""AllGatherTokenDispatcher on two gloo EP ranks, with a per-row loop standing in for the grouped GEMMs.

Each rank's MoE output and the gradients of its tokens, routing scores and own experts must equal one rank routing
every token over all experts, also when every token picks the same rank's experts (the worst-case buffer fill).
"""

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


def _reference(x_TD, scores_TK, ids_TK, weight_EDD, grad_out_TD):
    x_TD, scores_TK, weight_EDD = (t.clone().requires_grad_() for t in (x_TD, scores_TK, weight_EDD))
    out_TD = sum(
        scores_TK[:, k, None] * torch.einsum("td,tdf->tf", x_TD, weight_EDD[ids_TK[:, k]]) for k in range(_TOP_K)
    )
    out_TD.backward(grad_out_TD)
    return out_TD.detach(), x_TD.grad, scores_TK.grad, weight_EDD.grad


def _worker(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    from miles.backends.torchtitan_utils.allgather_token_dispatcher import AllGatherTokenDispatcher

    mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("ep",))
    AllGatherTokenDispatcher.ep_mesh = property(lambda self: mesh)
    dispatcher = AllGatherTokenDispatcher(AllGatherTokenDispatcher.Config(num_experts=_NUM_EXPERTS, top_k=_TOP_K))
    shard = slice(rank * _TOKENS_PER_RANK, (rank + 1) * _TOKENS_PER_RANK)
    num_local_experts = _NUM_EXPERTS // world_size
    local_experts = slice(rank * num_local_experts, (rank + 1) * num_local_experts)

    for skewed in (False, True):
        x_TD, scores_TK, ids_TK, weight_EDD, grad_out_TD = _routing(world_size, skewed=skewed)
        expected = _reference(x_TD, scores_TK, ids_TK, weight_EDD, grad_out_TD)

        x_local = x_TD[shard].clone().requires_grad_()
        scores_local = scores_TK[shard].clone().requires_grad_()
        weight_local = weight_EDD[local_experts].clone().requires_grad_()
        counts_E = torch.bincount(ids_TK[shard].flatten(), minlength=_NUM_EXPERTS)
        routed_ND, num_tokens_per_local_expert_e, metadata = dispatcher.dispatch(
            x_local, scores_local, ids_TK[shard], counts_E
        )
        # the buffer holds every routed row of every rank
        assert routed_ND.shape == (world_size * _TOKENS_PER_RANK * _TOP_K, _DIM)
        routed_out_ND = _grouped_linear(routed_ND, num_tokens_per_local_expert_e, weight_local)
        out_TD = dispatcher.combine(routed_out_ND, metadata, x_local)
        out_TD.backward(grad_out_TD[shard])

        got = (out_TD.detach(), x_local.grad, scores_local.grad, weight_local.grad)
        want = (expected[0][shard], expected[1][shard], expected[2][shard], expected[3][local_experts])
        for name, actual, reference in zip(("out", "dx", "dscores", "dweight"), got, want, strict=True):
            torch.testing.assert_close(
                actual, reference, msg=lambda m, name=name, skewed=skewed: f"skewed={skewed} {name}: {m}"
            )


def test_allgather_dispatch_equals_routing_every_token_on_one_rank():
    run_multiprocess(_worker, world_size=2)
