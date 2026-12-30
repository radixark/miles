from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch

from miles.backends.training_utils.weight_update.protocols.utils.rollout_engine_rank_assignment import (
    RolloutEngineRankAssignment,
)
from miles.backends.training_utils.weight_update.rollout_cell_updater import _RolloutCellUpdater


class RemoteWeightLocation(NamedTuple):
    address: int
    numel: int
    element_size: int


@dataclass(frozen=True)
class RemoteShard:
    """Published weight addresses of one engine rank's target or draft runner."""

    cell_id: str
    rollout_engine_ind: int
    rollout_engine_rank: int
    runner_role: str
    # what the transport names the runner it writes into, such as a Mooncake session or a NIXL agent
    transport_peer: str
    weight_locations_by_name: dict[str, RemoteWeightLocation]

    @property
    def published_nbytes_by_name(self) -> dict[str, int]:
        return {
            name: location.numel * location.element_size for name, location in self.weight_locations_by_name.items()
        }


def query_remote_shards(
    cell_updaters_of_cell_id: dict[str, _RolloutCellUpdater],
    engine_cell_ids: Sequence[str],
    assignments: Sequence[RolloutEngineRankAssignment],
    runner_roles: Sequence[str],
    connect_peer: Callable[[dict | None], str],
) -> dict[str, dict[int, list[RemoteShard]]]:
    """Return assigned shards by runner role and rollout rank, built from the rank info each rollout engine rank
    published; `connect_peer` turns its transfer engine info into the shard's transport peer. A rank whose cell
    returned no info is left out."""
    return {
        runner_role: {
            assignment.rollout_engine_rank: [
                remote_shard
                for rollout_engine_ind in assignment.rollout_engine_indices
                if (
                    remote_shard := _query_remote_shard(
                        cell_updaters_of_cell_id[engine_cell_ids[rollout_engine_ind]],
                        rollout_engine_ind,
                        assignment.rollout_engine_rank,
                        runner_role,
                        connect_peer,
                    )
                )
                is not None
            ]
            for assignment in assignments
        }
        for runner_role in runner_roles
    }


def assert_tensors_fit(remote_shard: RemoteShard, tensors_by_name: dict[str, torch.Tensor]) -> None:
    target = (
        f"the {remote_shard.runner_role} of rollout engine {remote_shard.rollout_engine_ind} "
        f"rank {remote_shard.rollout_engine_rank}"
    )
    for name, tensor in tensors_by_name.items():
        assert name in remote_shard.weight_locations_by_name, f"{target} publishes no {name}"
        location = remote_shard.weight_locations_by_name[name]
        target_nbytes = location.numel * location.element_size
        assert target_nbytes == tensor.nbytes, (
            f"{name} is {tensor.nbytes} bytes here but {target_nbytes} bytes on {target}; "
            "writing it would run past the target"
        )


def assert_published_for(transport_name: str, transfer_engine_info: dict | None) -> None:
    if transfer_engine_info is None:
        raise AssertionError(
            f"a rollout engine rank publishes no transfer engine, but --p2p-transport is {transport_name}"
        )
    published_transport = transfer_engine_info["transport"]
    assert published_transport == transport_name, (
        f"a rollout engine rank publishes its weights for {published_transport}, but --p2p-transport is "
        f"{transport_name}"
    )


def _query_remote_shard(
    cell_updater: _RolloutCellUpdater,
    rollout_engine_ind: int,
    rollout_engine_rank: int,
    runner_role: str,
    connect_peer: Callable[[dict | None], str],
) -> RemoteShard | None:
    rank_info = cell_updater.submit_client_call("get_rank_info", rank=rollout_engine_rank, role=runner_role).result()
    if rank_info is None:
        return None
    weight_locations = rank_info["weight_locations"]
    assert weight_locations is not None, (
        f"the {runner_role} of rollout engine {rollout_engine_ind} rank {rollout_engine_rank} "
        "published no weight_locations in /rank_info"
    )
    return RemoteShard(
        cell_id=cell_updater.cell_id,
        rollout_engine_ind=rollout_engine_ind,
        rollout_engine_rank=rollout_engine_rank,
        runner_role=runner_role,
        transport_peer=connect_peer(rank_info["transfer_engine_info"]),
        weight_locations_by_name={
            name: RemoteWeightLocation(*location) for name, location in weight_locations.items()
        },
    )
