"""Which engine workers each pod of a colocated trainer cell hosts as its own processes.

`hosted_slots` is the one mapping from the trainer pods' geometry to the engine workers they run, with each
worker's devices and ports. The launcher validates a run with it, a trainer pod starts its engines from it, and the
worker provider projects a trainer pod into the engine cells it backs from it, so the three always agree.
"""

from __future__ import annotations

from miles.utils.pydantic_utils import FrozenStrictBaseModel
from miles.utils.workers.connection_config import WorkerPodMetadata
from miles.utils.workers.worker_spec import PortInfo

HOSTED_LAYOUT_ANNOTATION = "miles.radixark.io/hosted-layout"
HOSTED_PORT_BASE = 20000
# Linux's default ip_local_port_range starts here; a listening port above it can lose to an outgoing connection.
_EPHEMERAL_PORT_START = 32768


class HostedPool(FrozenStrictBaseModel):
    pool_id: str
    num_cells: int
    num_workers_per_cell: int
    gpus_per_worker: int
    gpu_offset: int
    worker_metadata: WorkerPodMetadata

    @property
    def port_infos(self) -> list[PortInfo]:
        return self.worker_metadata.port_infos


class HostedLayout(FrozenStrictBaseModel):
    gpus_per_trainer_pod: int
    pods_per_trainer_cell: int
    pools: list[HostedPool]


class HostedSlot(FrozenStrictBaseModel):
    pool_id: str
    cell_index: int
    worker_in_cell_index: int
    trainer_pod_index: int
    local_gpu_ids: list[int]
    leader_pod_index: int
    ports: dict[str, int]


def hosted_slots(layout: HostedLayout, *, trainer_pod_index: int | None = None) -> list[HostedSlot]:
    """Every engine worker the trainer cell hosts, or only those of one of its pods.

    A worker takes `gpus_per_worker` consecutive gpus of the cell, counted from its pool's `gpu_offset`, and must sit
    inside one pod. Each worker owns one block of ports above `HOSTED_PORT_BASE`; a `master` port is the one in the
    block of its cell's first worker, which every worker of the cell then shares.
    """
    width = layout.gpus_per_trainer_pod
    ports_per_worker = max((sum(port.num_consecutive for port in pool.port_infos) for pool in layout.pools), default=0)
    slots: list[HostedSlot] = []
    for pool in layout.pools:
        for cell_index in range(pool.num_cells):
            leader_ports: dict[str, int] = {}
            leader_pod_index = 0
            for worker_in_cell_index in range(pool.num_workers_per_cell):
                first_gpu = pool.gpu_offset + (
                    (cell_index * pool.num_workers_per_cell + worker_in_cell_index) * pool.gpus_per_worker
                )
                pod_index, first_local_gpu = divmod(first_gpu, width)
                assert first_local_gpu + pool.gpus_per_worker <= width and pod_index < layout.pods_per_trainer_cell, (
                    f"engine worker {worker_in_cell_index} of cell {cell_index} of '{pool.pool_id}' takes gpus "
                    f"{first_gpu}..{first_gpu + pool.gpus_per_worker - 1} of the trainer cell, which does not fit "
                    f"inside one of its {layout.pods_per_trainer_cell} pods of {width} gpus; a colocated engine "
                    f"either fits in one trainer pod or spans whole trainer pods"
                )
                own_ports = _port_block(pool.port_infos, first_port=HOSTED_PORT_BASE + len(slots) * ports_per_worker)
                if worker_in_cell_index == 0:
                    leader_ports, leader_pod_index = own_ports, pod_index
                slots.append(
                    HostedSlot(
                        pool_id=pool.pool_id,
                        cell_index=cell_index,
                        worker_in_cell_index=worker_in_cell_index,
                        trainer_pod_index=pod_index,
                        local_gpu_ids=list(range(first_local_gpu, first_local_gpu + pool.gpus_per_worker)),
                        leader_pod_index=leader_pod_index,
                        ports={
                            port.name: (leader_ports if port.mode == "master" else own_ports)[port.name]
                            for port in pool.port_infos
                        },
                    )
                )

    assert HOSTED_PORT_BASE + len(slots) * ports_per_worker <= _EPHEMERAL_PORT_START, (
        f"{len(slots)} hosted engine workers of {ports_per_worker} ports each reach past port "
        f"{_EPHEMERAL_PORT_START}, where the kernel hands out ports for outgoing connections"
    )
    _assert_gpus_are_disjoint(slots)
    return [slot for slot in slots if trainer_pod_index is None or slot.trainer_pod_index == trainer_pod_index]


def _port_block(port_infos: list[PortInfo], *, first_port: int) -> dict[str, int]:
    ports = {}
    for port in port_infos:
        ports[port.name] = first_port
        first_port += port.num_consecutive
    return ports


def _assert_gpus_are_disjoint(slots: list[HostedSlot]) -> None:
    owner_of_gpu: dict[tuple[int, int], str] = {}
    for slot in slots:
        owner = f"{slot.pool_id}/{slot.cell_index}/{slot.worker_in_cell_index}"
        for gpu in slot.local_gpu_ids:
            other = owner_of_gpu.setdefault((slot.trainer_pod_index, gpu), owner)
            assert (
                other == owner
            ), f"engine workers {owner} and {other} both take gpu {gpu} of trainer pod {slot.trainer_pod_index}"
