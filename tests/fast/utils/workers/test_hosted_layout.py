from __future__ import annotations

import pytest

from miles.utils.workers.connection_config import WorkerPodMetadata
from miles.utils.workers.hosted_layout import HOSTED_PORT_BASE, HostedLayout, HostedPool, hosted_slots
from miles.utils.workers.worker_spec import PortInfo, StaticMeta

PORT_INFOS = [
    PortInfo(name="primary", static_port=8000),
    PortInfo(name="dist_init", static_port=9000, mode="master", num_consecutive=3),
]
PORTS_PER_WORKER = 4


def _pool(
    *, gpus_per_engine: int, num_cells: int, pod_gpus: int, gpu_offset: int = 0, pool_id: str = "engine"
) -> HostedPool:
    return HostedPool(
        pool_id=pool_id,
        num_cells=num_cells,
        num_workers_per_cell=max(1, gpus_per_engine // pod_gpus),
        gpus_per_worker=min(gpus_per_engine, pod_gpus),
        gpu_offset=gpu_offset,
        worker_metadata=WorkerPodMetadata(
            workers_per_pod=1,
            pods_per_cell=max(1, gpus_per_engine // pod_gpus),
            gpu_slots_per_worker=min(gpus_per_engine, pod_gpus),
            dynamic_pool=True,
            worker_class=None,
            port_infos=PORT_INFOS,
            static_meta=StaticMeta(),
        ),
    )


def _layout(*pools: HostedPool, pod_gpus: int, pods: int) -> HostedLayout:
    return HostedLayout(gpus_per_trainer_pod=pod_gpus, pods_per_trainer_cell=pods, pools=list(pools))


class TestEnginesInsideOnePod:
    def test_each_engine_gets_its_own_gpus_of_the_pod_and_its_own_ports(self):
        """Two engines in one container must not open the same card or listen on the same port."""
        layout = _layout(_pool(gpus_per_engine=1, num_cells=4, pod_gpus=2), pod_gpus=2, pods=2)

        slots = hosted_slots(layout)

        assert [(slot.cell_index, slot.trainer_pod_index, slot.local_gpu_ids) for slot in slots] == [
            (0, 0, [0]),
            (1, 0, [1]),
            (2, 1, [0]),
            (3, 1, [1]),
        ]
        assert [slot.ports["primary"] for slot in slots] == [
            HOSTED_PORT_BASE + index * PORTS_PER_WORKER for index in range(4)
        ]

    def test_a_pod_is_asked_only_for_the_engines_it_hosts(self):
        """A trainer pod starts what this returns for its own index, so another pod's engines must stay out."""
        layout = _layout(_pool(gpus_per_engine=1, num_cells=4, pod_gpus=2), pod_gpus=2, pods=2)

        assert [slot.cell_index for slot in hosted_slots(layout, trainer_pod_index=1)] == [2, 3]

    def test_gpus_an_engine_does_not_fill_are_left_to_the_trainer(self):
        """A three-gpu engine in a four-gpu pod is a valid run; the fourth card just hosts no engine."""
        layout = _layout(_pool(gpus_per_engine=3, num_cells=1, pod_gpus=4), pod_gpus=4, pods=1)

        assert [slot.local_gpu_ids for slot in hosted_slots(layout)] == [[0, 1, 2]]


class TestEnginesSpanningPods:
    def test_an_engine_wider_than_a_pod_runs_one_worker_in_each_pod_it_spans(self):
        """SGLang runs such an engine as one node per pod, and its nodes meet on the ports of the first."""
        layout = _layout(_pool(gpus_per_engine=4, num_cells=2, pod_gpus=2), pod_gpus=2, pods=4)

        slots = hosted_slots(layout)

        assert [(slot.cell_index, slot.worker_in_cell_index, slot.trainer_pod_index) for slot in slots] == [
            (0, 0, 0),
            (0, 1, 1),
            (1, 0, 2),
            (1, 1, 3),
        ]
        assert [slot.leader_pod_index for slot in slots] == [0, 0, 2, 2]
        assert slots[1].ports["dist_init"] == slots[0].ports["dist_init"]
        assert slots[1].ports["primary"] != slots[0].ports["primary"]

    def test_an_engine_that_would_straddle_two_pods_unevenly_is_refused(self):
        """SGLang gives every node of an engine the same number of gpus, so a 1+2 split cannot be launched."""
        layout = _layout(_pool(gpus_per_engine=3, num_cells=2, pod_gpus=4), pod_gpus=4, pods=2)

        with pytest.raises(AssertionError, match="does not fit inside one"):
            hosted_slots(layout)


class TestRefusedLayouts:
    def test_two_pools_on_the_same_gpus_are_refused(self):
        """Pools are told apart by their offsets alone, and a wrong one would start two engines on one card."""
        layout = _layout(
            _pool(gpus_per_engine=1, num_cells=2, pod_gpus=2),
            _pool(gpus_per_engine=1, num_cells=1, pod_gpus=2, gpu_offset=1, pool_id="decode"),
            pod_gpus=2,
            pods=1,
        )

        with pytest.raises(AssertionError, match="both take gpu 1"):
            hosted_slots(layout)

    def test_more_engines_than_the_port_range_holds_are_refused(self):
        """Past the range the kernel hands out outgoing ports from, and an engine could lose its port to one."""
        layout = _layout(_pool(gpus_per_engine=1, num_cells=4000, pod_gpus=8), pod_gpus=8, pods=500)

        with pytest.raises(AssertionError, match="outgoing connections"):
            hosted_slots(layout)
