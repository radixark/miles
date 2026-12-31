import logging
from typing import TYPE_CHECKING

import torch.distributed as dist

from miles.backends.training_utils.parallel import ParallelState
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.ft_utils.process_group_utils import GroupInfo

if TYPE_CHECKING:
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed import ParallelismContext

logger = logging.getLogger(__name__)


def parallelism_context_from_config(
    parallelism_config: "ParallelismConfig", *, output_dir: str
) -> "ParallelismContext":
    # deferred: the CPU suite imports this module (through the actor) without torchtitan installed
    from torchtitan.distributed import ParallelismContext
    from torchtitan.distributed.parallelism_context import DistributedTopology

    return ParallelismContext.from_config(
        parallelism_config, DistributedTopology(dist.get_world_size()), dump_folder=output_dir
    )


def _gloo_subgroup(my_ranks: list[int]):
    if len(my_ranks) == dist.get_world_size():
        return get_gloo_group()

    all_lists: list = [None] * dist.get_world_size()
    dist.all_gather_object(all_lists, my_ranks)
    my_group = None
    for ranks in sorted({tuple(lst) for lst in all_lists}):
        group = dist.new_group(list(ranks), backend="gloo")
        if dist.get_rank() in ranks:
            my_group = group
    return my_group


def _singleton_group() -> dist.ProcessGroup:
    # every rank must create every subgroup, in the same order (tpu_dist enforces it), so build all and keep ours
    mine, _ = dist.new_subgroups_by_enumeration([[rank] for rank in range(dist.get_world_size())])
    return mine


def _group_info(
    parallelism: "ParallelismContext", mesh_name: str, *, alone: GroupInfo, with_gloo: bool = False
) -> GroupInfo:
    mesh = parallelism.get_optional_mesh(mesh_name)
    if mesh is None:
        ranks = [dist.get_rank()]
        group = alone.group
    else:
        group = mesh.get_group()
        ranks = dist.get_process_group_ranks(group)
    return GroupInfo(
        rank=dist.get_rank(group=group),
        size=dist.get_world_size(group=group),
        group=group,
        gloo_group=_gloo_subgroup(ranks) if with_gloo else None,
    )


def create_titan_parallel_state(parallelism: "ParallelismContext", *, is_pp_last_stage: bool = True) -> ParallelState:
    alone = GroupInfo(rank=0, size=1, group=_singleton_group())
    dp = _group_info(parallelism, "dp", alone=alone, with_gloo=True)
    cp_mesh = parallelism.get_optional_mesh("cp")
    backend_cp_rank = 0 if cp_mesh is None else dist.get_rank(cp_mesh.get_group())
    state = ParallelState(
        intra_dp=dp,
        intra_dp_cp=dp,
        cp=alone,
        tp=_group_info(parallelism, "tp", alone=alone),
        pp=_group_info(parallelism, "pp", alone=alone),
        ep=_group_info(parallelism, "ep", alone=alone),
        etp=alone,
        indep_dp=alone,
        meshes={},
        is_pp_last_stage=is_pp_last_stage,
        backend_cp_rank=backend_cp_rank,
        vpp_size=1,
    )
    logger.info(
        f"[Rank {dist.get_rank()}] titan ParallelState: dp={state.intra_dp.size} tp={state.tp.size} "
        f"pp={state.pp.size} ep={state.ep.size} pp_last={is_pp_last_stage}"
    )
    return state
