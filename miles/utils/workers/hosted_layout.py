"""Which engine workers each pod of a colocated trainer cell hosts as its own processes.

`HostedLayout.compute_workers` is the one mapping from the trainer pods' geometry to the engine workers they run, with
each worker's devices and ports. The launcher validates a run with it, a trainer pod starts its engines from it, and
the worker provider projects a trainer pod into the engine cells it backs from it, so the three always agree.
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
    gpu_offset: int
    worker_metadata: WorkerPodMetadata

    @property
    def num_workers_per_cell(self) -> int:
        return self.worker_metadata.pods_per_cell * self.worker_metadata.workers_per_pod

    @property
    def gpus_per_worker(self) -> int:
        return self.worker_metadata.gpu_slots_per_worker

    @property
    def port_infos(self) -> list[PortInfo]:
        return self.worker_metadata.port_infos


class HostedWorker(FrozenStrictBaseModel):
    pool: HostedPool
    cell_index: int
    worker_in_cell_index: int
    trainer_pod_index: int
    leader_pod_index: int
    local_gpu_ids: list[int]
    ports: dict[str, int]

    @property
    def name(self) -> str:
        return f"{self.pool.pool_id}/{self.cell_index}/{self.worker_in_cell_index}"


class HostedLayout(FrozenStrictBaseModel):
    gpus_per_trainer_pod: int
    pods_per_trainer_cell: int
    pools: list[HostedPool]

    def compute_workers_of_pod(self, trainer_pod_index: int) -> list[HostedWorker]:
        return [worker for worker in self.compute_workers() if worker.trainer_pod_index == trainer_pod_index]

    def compute_workers(self) -> list[HostedWorker]:
        """Every engine worker the trainer cell hosts.

        A worker takes `gpus_per_worker` consecutive gpus of the cell, counted from its pool's `gpu_offset`, and must
        sit inside one pod. Each worker owns one block of ports above `HOSTED_PORT_BASE`; a `master` port is the one in
        the block of its cell's first worker, which every worker of the cell then shares.
        """
        ports_per_worker = max(
            (sum(port.num_consecutive for port in pool.port_infos) for pool in self.pools), default=0
        )
        workers: list[HostedWorker] = []
        for pool in self.pools:
            for cell_index in range(pool.num_cells):
                leader_ports: dict[str, int] = {}
                leader_pod_index = 0
                for worker_in_cell_index in range(pool.num_workers_per_cell):
                    worker_index = cell_index * pool.num_workers_per_cell + worker_in_cell_index
                    first_gpu = pool.gpu_offset + worker_index * pool.gpus_per_worker
                    self._assert_worker_fits_one_pod(pool, worker_index=worker_index, first_gpu=first_gpu)
                    pod_index, first_local_gpu = divmod(first_gpu, self.gpus_per_trainer_pod)

                    own_ports = _port_block(
                        pool.port_infos, first_port=HOSTED_PORT_BASE + len(workers) * ports_per_worker
                    )
                    if worker_in_cell_index == 0:
                        leader_ports, leader_pod_index = own_ports, pod_index
                    workers.append(
                        HostedWorker(
                            pool=pool,
                            cell_index=cell_index,
                            worker_in_cell_index=worker_in_cell_index,
                            trainer_pod_index=pod_index,
                            leader_pod_index=leader_pod_index,
                            local_gpu_ids=list(range(first_local_gpu, first_local_gpu + pool.gpus_per_worker)),
                            ports={
                                port.name: (leader_ports if port.mode == "master" else own_ports)[port.name]
                                for port in pool.port_infos
                            },
                        )
                    )

        assert HOSTED_PORT_BASE + len(workers) * ports_per_worker <= _EPHEMERAL_PORT_START, (
            f"{len(workers)} hosted engine workers of {ports_per_worker} ports each reach past port "
            f"{_EPHEMERAL_PORT_START}, where the kernel hands out ports for outgoing connections"
        )
        _assert_gpus_are_disjoint(workers)
        return workers

    def _assert_worker_fits_one_pod(self, pool: HostedPool, *, worker_index: int, first_gpu: int) -> None:
        pod_index, first_local_gpu = divmod(first_gpu, self.gpus_per_trainer_pod)
        fits = first_local_gpu + pool.gpus_per_worker <= self.gpus_per_trainer_pod
        assert fits and pod_index < self.pods_per_trainer_cell, (
            f"engine worker {worker_index} of '{pool.pool_id}' takes gpus "
            f"{first_gpu}..{first_gpu + pool.gpus_per_worker - 1} of the trainer cell, which does not fit inside one "
            f"of its {self.pods_per_trainer_cell} pods of {self.gpus_per_trainer_pod} gpus; a colocated engine either "
            f"fits in one trainer pod or spans whole trainer pods"
        )


def _port_block(port_infos: list[PortInfo], *, first_port: int) -> dict[str, int]:
    ports = {}
    for port in port_infos:
        ports[port.name] = first_port
        first_port += port.num_consecutive
    return ports


def _assert_gpus_are_disjoint(workers: list[HostedWorker]) -> None:
    owner_of_gpu: dict[tuple[int, int], str] = {}
    for worker in workers:
        for gpu in worker.local_gpu_ids:
            other = owner_of_gpu.setdefault((worker.trainer_pod_index, gpu), worker.name)
            assert (
                other == worker.name
            ), f"engine workers {worker.name} and {other} both take gpu {gpu} of trainer pod {worker.trainer_pod_index}"
