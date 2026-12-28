"""Weight sync from a trainer whose FSDP shards routed experts by matrix rows.

torchtitan shards a routed-expert weight on dim 0 while ``edp_shard x ep <= num_experts``; with more ranks (2.4T on
1,024 ranks: 512 experts) EP still splits the experts (dim 0) and ``edp_shard`` splits the rows of every expert
(``Shard(ndim - 2)``). The sync protocols describe a rank's piece as ONE even block along ONE axis, and the engines
take experts whole, so such a rank cannot send what it holds.

Here the ``edp_shard`` group all-gathers the rows of one expert tensor at a time (what FSDP's own unshard does in
every forward) and rank j of the group keeps expert j of the group's experts, whole; ranks j >= experts-per-group keep
nothing. The engines then see the layout of a trainer with one whole expert per rank, sent by a subset of the ranks.
"""

import torch
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

NO_EXPERT = -1  # block index of a rank that keeps no expert of a regrouped tensor

# HF name -> (number of experts, this rank's expert id or NO_EXPERT); written by the weight iterator on every rank
# in every sync, read by the protocol's send_bucket in the same process
_blocks: dict[str, tuple[int, int]] = {}


def register(name: str, count: int, index: int) -> None:
    _blocks[name] = (count, index)


def lookup(name: str) -> tuple[int, int] | None:
    return _blocks.get(name)


def _row_axes(param: torch.Tensor) -> list[int]:
    """Mesh dims along which ``param`` is sharded on a tensor dim other than 0."""
    if not isinstance(param, DTensor):
        return []
    return [
        mesh_dim
        for mesh_dim, placement in enumerate(param.placements)
        if type(placement) is Shard and placement.dim % param.ndim != 0
    ]


def is_row_sharded(param: torch.Tensor) -> bool:
    return bool(_row_axes(param))


def whole_experts(param: DTensor) -> tuple[torch.Tensor, int, int]:
    """``(experts, num_experts, expert_id)``: this rank's whole expert ``[1, ...]`` of a row-sharded ``[E, ...]``
    expert weight in torchtitan's layout, or ``[0, ...]`` and ``NO_EXPERT``. One all-gather over the row axis; the
    gathered block is dropped before returning."""
    row_axes = _row_axes(param)
    if len(row_axes) != 1:
        raise NotImplementedError(f"expert weight sharded on rows along mesh dims {row_axes}: expected exactly one")
    (row_axis,) = row_axes
    mesh = param.device_mesh
    for mesh_dim, placement in enumerate(param.placements):
        if mesh_dim == row_axis or isinstance(placement, Replicate) and mesh.size(mesh_dim) == 1:
            continue
        if not (type(placement) is Shard and placement.dim == 0):
            raise NotImplementedError(
                f"row-sharded expert weight with {placement} on mesh dim {mesh_dim} of {tuple(mesh.shape)}: only "
                "whole-expert Shard(0) axes and size-1 replicated axes are supported next to the row axis"
            )
    gathered_placements = [Replicate() if d == row_axis else p for d, p in enumerate(param.placements)]
    local_shape, global_offset = compute_local_shape_and_global_offset(param.shape, mesh, gathered_placements)
    experts_here, first_expert = int(local_shape[0]), int(global_offset[0])
    group_rank, group_size = mesh.get_local_rank(row_axis), mesh.size(row_axis)
    if experts_here > group_size:
        raise NotImplementedError(
            f"{experts_here} experts over a row-shard group of {group_size} ranks: torchtitan shards rows only when "
            "the ranks outnumber the experts"
        )
    if tuple(local_shape[1:]) != tuple(param.shape[1:]):
        raise AssertionError(f"gathered rows {tuple(local_shape)} are not whole experts of {tuple(param.shape)}")
    if group_rank >= experts_here:
        # nothing to keep: skip the collective's result; every rank of the group still issues the same all-gather
        param.redistribute(placements=gathered_placements)
        return param.to_local().new_empty((0, *param.shape[1:])), int(param.shape[0]), NO_EXPERT
    gathered = param.redistribute(placements=gathered_placements).to_local()
    assert tuple(gathered.shape) == tuple(local_shape), (tuple(gathered.shape), tuple(local_shape))
    mine = gathered.narrow(0, group_rank, 1).clone()
    del gathered
    return mine, int(param.shape[0]), first_expert + group_rank
