"""Where a ``--cluster-backend monarch`` run's gpu workers go: its Monarch hosts and the gpu slots laid out on them.

Monarch neither assigns gpus nor knows Miles' slots, so the layout here maps every logical gpu slot onto a
``(host, device)`` of the worker host mesh, packing hosts in mesh order like a Ray ``PACK`` placement group.
Every gpu worker sees its whole host, as under Ray, and selects the devices the manager placed it on.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
from monarch.actor import HostMesh, endpoint

from miles.utils.misc import VISIBLE_DEVICES_ENV_VARS, get_current_node_ip, visible_devices
from miles.utils.workers.env_vars import OMP_NUM_THREADS_ENV_VAR
from miles.utils.workers.monarch.base import MilesActor

_PROCS_DIM = "procs"


@dataclass(frozen=True, kw_only=True)
class GpuSlot:
    """One gpu a worker can be placed on."""

    # the host's position in the worker host mesh
    host_rank: int
    # the gpu's physical id on that host
    gpu_id: int


@dataclass(frozen=True, kw_only=True)
class GpuLayoutRequest:
    """What the driver asks of the gpu layout, as it asks Ray for placement groups."""

    # gpus the run's gpu workers take in total, trainers and rollout engines together
    num_gpus: int
    # the slot the rollout engines' slots start at: past the trainers' slots, or 0 when they share them (colocate)
    rollout_offset: int
    # whether the critic gets a layout too, which shares the actor's slots
    use_critic: bool
    # gpus to use on each host at most (--num-gpus-per-node), even where a host shows more
    num_gpus_per_node: int


@dataclass(frozen=True, kw_only=True)
class MonarchGpuLayout:
    """The same role as Ray's placement groups: logical slots of each named layout, in placement order."""

    slots_of_layout: dict[str, list[GpuSlot]]


@dataclass(frozen=True, kw_only=True)
class ProbedHost:
    """What a host reports about itself before the layout is computed."""

    # the address other hosts reach it by
    ip: str
    # the host's gpu ids, numbered as before any visible-devices mask applies; what to_local_gpu_id maps a worker's
    # gpu ids from
    gpu_ids: list[int]
    # whether the processes Monarch starts on the host inherit an OMP_NUM_THREADS, which Ray's default leaves alone
    inherits_omp_num_threads: bool


def compute_monarch_gpu_layout(*, request: GpuLayoutRequest, hosts: list[ProbedHost]) -> MonarchGpuLayout:
    """Lay the run's gpu slots out on the hosts, filling each host before the next, as a Ray ``PACK`` group does.

    Every host offers the same number of gpus, the fewest any host shows, capped by ``num_gpus_per_node``. The
    "actor" layout is every slot, "rollout" the slots from ``rollout_offset`` on, and "critic", if used, the actor's.

    ``num_gpus`` is the run's total over all hosts, not a per-host count. Examples, as ``(host_rank, gpu_id)`` slots:

    - 2 hosts with 8 gpus each (num_gpus_per_node=8); the run needs 12 gpus in total, 8 for the trainers and 4 for
      rollout (num_gpus=12, rollout_offset=8). Slots fill host 0 first, then host 1:
      actor = (0,0) .. (0,7), (1,0) .. (1,3), of which the trainers take the first 8, i.e. all of host 0;
      rollout = (1,0) .. (1,3). Gpus 4..7 of host 1 stay unused.
    - the same 2 hosts with num_gpus_per_node=4: each host offers only gpus 0..3, 8 slots in total, so a run
      needing 12 fails. One needing 8, 4 for the trainers and 4 for rollout (num_gpus=8, rollout_offset=4), gets
      actor = (0,0) .. (0,3), (1,0) .. (1,3), the trainers taking host 0's 4; rollout = (1,0) .. (1,3).
    - 1 host whose processes see only gpus 2 and 3 (CUDA_VISIBLE_DEVICES=2,3); a colocated run of 2 gpus, the
      trainers and rollout sharing them (num_gpus=2, rollout_offset=0): actor = rollout = (0,2), (0,3).
    """
    num_gpus = request.num_gpus
    num_gpus_per_host = min([len(host.gpu_ids) for host in hosts] + [request.num_gpus_per_node])
    capacity = len(hosts) * num_gpus_per_host
    assert num_gpus <= capacity, (
        f"the run lays its gpu workers out on {num_gpus} gpus, but the {len(hosts)} monarch hosts offer "
        f"{num_gpus_per_host} each ({capacity} in total)"
    )
    slots = [
        GpuSlot(host_rank=host_rank, gpu_id=gpu_id)
        for host_rank, host in enumerate(hosts)
        for gpu_id in host.gpu_ids[:num_gpus_per_host]
    ][:num_gpus]
    slots_of_layout = {"actor": slots, "rollout": slots[request.rollout_offset :]}
    if request.use_critic:
        slots_of_layout["critic"] = slots_of_layout["actor"]
    return MonarchGpuLayout(slots_of_layout=slots_of_layout)


class MonarchNodeProbe(MilesActor):
    """A throwaway actor, one per worker host, that reports the host's address, its gpus, and whether the
    processes started there inherit an OMP_NUM_THREADS.

    Monarch has no view of a host's gpus, so the manager spawns one of these on every host before it lays the gpu
    slots out, and stops them once they answered.
    """

    @endpoint
    def probe(self) -> ProbedHost:
        # TODO: get_current_node_ip asks Ray's private lookup, which off a Ray node probes the default route;
        # Monarch could offer its own node address instead, but that lookup already works, so no need yet.
        return ProbedHost(
            ip=get_current_node_ip(),
            gpu_ids=visible_gpu_ids(),
            inherits_omp_num_threads=OMP_NUM_THREADS_ENV_VAR in os.environ,
        )


def visible_gpu_ids() -> list[int]:
    """The ids of the gpus processes on this host can use, as to_local_gpu_id maps them back in each worker.

    Examples:

    - ``CUDA_VISIBLE_DEVICES=2,3``, e.g. a SLURM job given part of a node: ``[2, 3]``
    - a visible-devices variable set empty: ``[]``, every gpu is hidden
    - none set: ``[0, ..., n - 1]`` for the ``n`` devices the accelerator runtime counts, numbered as this host's
      processes number them. A container given gpus 2 and 3 of a node counts 2 devices, ``[0, 1]``, though its
      device nodes keep the node's numbers (``/dev/nvidia2``, ``/dev/nvidia3``).
    """
    if (visible := visible_devices()) is not None:
        devices = [device.strip() for device in visible.split(",") if device.strip()]
        assert all(device.isdigit() for device in devices), f"monarch places gpus by index, not by uuid: {visible}"
        return [int(device) for device in devices]
    if any(name in os.environ for name in VISIBLE_DEVICES_ENV_VARS):
        # set, but to an empty list: every gpu is hidden
        return []
    return list(range(torch.accelerator.device_count()))


async def probe_hosts(worker_hosts: HostMesh) -> list[ProbedHost]:
    """What every host reports about itself (``ProbedHost``), in mesh order."""
    probe_procs = worker_hosts.spawn_procs(per_host={_PROCS_DIM: 1}, name="miles-node-probe")
    try:
        probes = probe_procs.spawn("miles-node-probe", MonarchNodeProbe)
        answers = await probes.probe.call()
    finally:
        await probe_procs.stop()
    return [host for _, host in sorted(answers.items(), key=lambda item: item[0].rank)]
