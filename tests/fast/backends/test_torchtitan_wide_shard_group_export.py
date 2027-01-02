"""Rank-local export of grouped experts when the trainer's expert shard group is m engines wide (S = m k).

Shard c of S holds experts [c E/S, (c+1) E/S); engine EP rank j = trainer rank % k loads [j E/k, (j+1) E/k), the m
shards j m .. (j+1) m - 1. Each trainer rank gathers those with one all-to-all before it sends them."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tests.ci.ci_register import register_cpu_ci
from tests.fast.dist_utils import find_free_port, init_gloo
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

from miles.backends.torchtitan_utils import hf_weight_iterator

register_cpu_ci(est_time=60, suite="stage-b-cpu", labels=["torchtitan", "weight-update"])

_KEY = "layers.1.feed_forward.routed_experts.w13.weight"
_PREFIX = "model.language_model.layers.1.mlp.experts"


class _GroupedExpertAdapter:
    """Qwen3.5: w13 [E, 2, F, D] -> HF grouped experts.gate_up_proj [E, 2F, D]; the rank's slice stays a DTensor."""

    def to_hf(self, state):
        ((_key, w13),) = state.items()
        return {f"{_PREFIX}.gate_up_proj": w13.flatten(1, 2)}


@pytest.mark.parametrize(("size", "k", "replicas"), [(4, 2, 1), (8, 2, 2), (32, 16, 2), (64, 16, 1), (128, 16, 4)])
def test_plan_gathers_each_engine_ranks_experts_and_is_symmetric(size, k, replicas):
    """Every rank's sources are its EP rank's shards in expert order, and a sends to b iff b receives from a."""
    m = size // k
    for replica in range(replicas):
        shard_ranks = [replica * size + shard for shard in range(size)]
        plans = {rank: hf_weight_iterator._engine_expert_plan(shard_ranks, rank, k) for rank in shard_ranks}
        for rank, (sources, destinations) in plans.items():
            ep_rank = rank % k
            assert sources == shard_ranks[ep_rank * m : (ep_rank + 1) * m]
            assert len(destinations) == m
            for other in shard_ranks:
                assert (other in destinations) == (rank in plans[other][0])


def test_plan_of_a_shard_group_four_engines_wide():
    """Shard group 64 behind TP16/EP16 engines (m = 4): rank 5 loads shards 20-23 and feeds shards 1, 17, 33, 49."""
    ranks = list(range(64))
    assert hf_weight_iterator._engine_expert_plan(ranks, 5, 16) == ([20, 21, 22, 23], [1, 17, 33, 49])


# (mesh shape, mesh dim names, placements per dim, engine size, experts, export dtype), all over 8 trainer ranks
_LAYOUTS = [
    # FSDP over 8 ranks behind engines of 4 (m = 2) and of 2 (m = 4)
    ((8,), ("dp_shard",), "S", 4, 32, None),
    ((8,), ("dp_shard",), "S", 2, 32, None),
    # HSDP 2 x 4 behind engines of 2: two shard groups exchange side by side over the world group
    ((2, 4), ("dp_replicate", "dp_shard"), "RS", 2, 16, None),
    # torchtitan's FSDP mesh may carry cp = tp = 1 axes
    ((2, 4, 1), ("dp_replicate", "dp_shard", "cp"), "RSR", 2, 16, None),
    # trainer EP over one replica's 4 ranks (efsdp = 1) behind engines of 2
    ((2, 1, 4), ("dp_replicate", "efsdp", "ep"), "RSS", 2, 16, None),
    # a shard group of one engine sends its own shard, no exchange
    ((2, 4), ("dp_replicate", "dp_shard"), "RS", 4, 16, None),
    # the fp32 master goes out in the checkpoint's bf16, cast before the exchange
    ((2, 4), ("dp_replicate", "dp_shard"), "RS", 2, 16, torch.bfloat16),
]


def _export_every_layout(rank, world_size, port):
    init_gloo(rank, world_size, port=port)
    try:
        hf_weight_iterator.current_platform = SimpleNamespace(current_device=lambda: torch.device("cpu"))
        for shape, names, placements, engine_size, num_experts, dtype in _LAYOUTS:
            mesh = init_device_mesh("cpu", shape, mesh_dim_names=names)
            full = torch.randn(num_experts, 2, 2, 3, generator=torch.Generator().manual_seed(0))
            w13 = distribute_tensor(full, mesh, [Shard(0) if p == "S" else Replicate() for p in placements])
            exported = dict(
                hf_weight_iterator._local_experts(
                    _GroupedExpertAdapter(),
                    {_KEY: w13},
                    [_KEY],
                    engine_size=engine_size,
                    engine_dtypes={f"{_PREFIX}.gate_up_proj": dtype} if dtype else {},
                )
            )
            per_engine = num_experts // engine_size
            first = rank % engine_size * per_engine
            expected = {
                f"{_PREFIX}.{expert}.{projection}.weight": full[expert, index].to(dtype or full.dtype)
                for expert in range(first, first + per_engine)
                for index, projection in enumerate(("gate_proj", "up_proj"))
            }
            assert list(exported) == list(expected), (shape, engine_size, rank, list(exported)[:2])
            assert all(
                exported[name].dtype == expected[name].dtype and torch.equal(exported[name], expected[name])
                for name in expected
            ), (shape, engine_size, rank)
    finally:
        dist.destroy_process_group()


def test_each_rank_sends_its_engine_ranks_experts():
    """Real gloo all-to-all over 8 ranks: every rank sends exactly the experts of the engine EP rank it feeds."""
    mp.spawn(_export_every_layout, args=(8, find_free_port()), nprocs=8, join=True)
