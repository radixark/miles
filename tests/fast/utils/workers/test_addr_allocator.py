from __future__ import annotations

import asyncio
import sys
from unittest.mock import MagicMock

import pytest

from tests.fast.ray.rollout.conftest import FAKE_SERVICE_PORT_START, fake_engine

from miles.utils import port_range
from miles.utils.misc import NodeProbeMixin
from miles.utils.workers.addr_allocator import PortAllocator


def _make_probe_fail(engine: MagicMock) -> None:
    async def _fail(start_port: int | None = None, count: int = 1):
        raise RuntimeError("free port probe failed")

    engine._get_free_port_block.remote.side_effect = _fail


def _make_probe_slow(engine: MagicMock, *, delay_seconds: float) -> None:
    async def _slow(start_port: int | None = None, count: int = 1):
        await asyncio.sleep(delay_seconds)
        port = max(engine._port_cursor, FAKE_SERVICE_PORT_START if start_port is None else start_port)
        engine._port_cursor = port + count
        return port

    engine._get_free_port_block.remote.side_effect = _slow


def _actor_on_this_host() -> MagicMock:
    """An actor whose probe is the real one, run on the host the test runs on."""
    actor = MagicMock()

    async def _probe(*, start_port: int | None, count: int) -> int:
        return NodeProbeMixin._get_free_port_block(start_port=start_port, count=count)

    actor._get_free_port_block.remote.side_effect = _probe
    return actor


@pytest.fixture
def released_port_reservations(monkeypatch):
    """Give back the ports a test was handed, which the process would otherwise hold until it exits."""
    reservations: list = []
    monkeypatch.setattr(port_range, "_port_reservations", reservations)
    yield
    for reservation in reservations:
        reservation.close()


@pytest.mark.skipif(sys.platform != "linux", reason="ports are reserved through abstract unix sockets")
class TestAllocatorsOfTwoClustersOnOneHost:
    """Each Ray cluster has its own allocator, and two clusters can place workers on the same host.

    Their cursors both start at the start of the host's service port range, and a port that was
    handed out is bound only when its server starts, so the second cluster's probe finds it free.
    """

    async def test_two_allocators_never_hand_out_the_same_port(self, released_port_reservations):
        """The second cluster's server would otherwise fail to bind with "Address already in use"."""
        first_cluster, second_cluster = PortAllocator(), PortAllocator()
        node_ip = "10.0.0.1"

        handed_out: list[int] = []
        for allocator in (first_cluster, second_cluster, first_cluster, second_cluster):
            first_port = await allocator.alloc(_actor_on_this_host(), node_ip=node_ip, consecutive=3)
            handed_out.extend(range(first_port, first_port + 3))

        assert len(set(handed_out)) == len(handed_out)


class TestPortAllocator:
    def test_a_fresh_allocator_has_no_cursors(self):
        """A brand new allocator starts with no per-node cursors."""
        c = PortAllocator()
        assert c._next_port_of_ip == {}

    async def test_alloc_advances_the_cursor_of_its_node(self):
        """Two allocations on the same node must hand out non-overlapping ports."""
        cursors = PortAllocator()
        engine = fake_engine(host="10.0.0.1", port_seed=0)
        first = await cursors.alloc(engine._get_free_port_block.remote, node_ip="10.0.0.1")
        second = await cursors.alloc(engine._get_free_port_block.remote, node_ip="10.0.0.1")
        assert second > first
        assert cursors._next_port_of_ip["10.0.0.1"] == second + 1

    async def test_an_unseen_node_is_probed_without_a_cursor(self):
        """Only the node knows its service port range, so a node with no cursor yet starts wherever that range starts."""
        cursors = PortAllocator()
        engine = fake_engine(host="10.0.0.1", port_seed=0)
        assert await cursors.alloc(engine._get_free_port_block.remote, node_ip="10.0.0.1") == FAKE_SERVICE_PORT_START
        engine._get_free_port_block.remote.assert_called_once_with(start_port=None, count=1)

    async def test_alloc_consecutive_reserves_a_whole_block(self):
        """A consecutive=N allocation must move this node's cursor past the entire block."""
        cursors = PortAllocator()
        engine = fake_engine(host="10.0.0.1", port_seed=0)
        first = await cursors.alloc(engine._get_free_port_block.remote, node_ip="10.0.0.1", consecutive=5)
        assert cursors._next_port_of_ip["10.0.0.1"] == first + 5

    async def test_a_skipped_candidate_range_advances_from_the_returned_block(self):
        """When the actor skips occupied candidates, the cursor must advance from the returned port plus the block size."""
        cursors = PortAllocator()
        engine = fake_engine(host="10.0.0.1", port_seed=25000)
        first = await cursors.alloc(engine._get_free_port_block.remote, node_ip="10.0.0.1", consecutive=4)
        assert first == 25000
        assert cursors._next_port_of_ip["10.0.0.1"] == 25004

    async def test_a_failed_probe_does_not_advance_the_node_cursor(self):
        """A probe that fails on result retrieval propagates its error and leaves this node's cursor untouched."""
        cursors = PortAllocator()
        cursors._next_port_of_ip["10.0.0.1"] = 20005
        engine = fake_engine(host="10.0.0.1", port_seed=0)
        _make_probe_fail(engine)
        with pytest.raises(RuntimeError, match="free port probe failed"):
            await cursors.alloc(engine._get_free_port_block.remote, node_ip="10.0.0.1", consecutive=3)
        assert cursors._next_port_of_ip == {"10.0.0.1": 20005}

    async def test_a_failed_probe_does_not_create_a_cursor_for_an_unseen_node(self):
        """A probe that fails on result retrieval leaves a never-seen node without any cursor."""
        cursors = PortAllocator()
        engine = fake_engine(host="10.0.0.1", port_seed=0)
        _make_probe_fail(engine)
        with pytest.raises(RuntimeError, match="free port probe failed"):
            await cursors.alloc(engine._get_free_port_block.remote, node_ip="10.0.0.1", consecutive=3)
        assert cursors._next_port_of_ip == {}

    async def test_a_failed_probe_releases_the_lock_for_the_next_allocation(self):
        """A failed probe must not leave the allocator locked, so a later allocation still goes through."""
        cursors = PortAllocator()
        engine = fake_engine(host="10.0.0.1", port_seed=0)
        _make_probe_fail(engine)
        with pytest.raises(RuntimeError, match="free port probe failed"):
            await cursors.alloc(engine._get_free_port_block.remote, node_ip="10.0.0.1")

        healthy = fake_engine(host="10.0.0.1", port_seed=0)
        assert (
            await asyncio.wait_for(cursors.alloc(healthy._get_free_port_block.remote, node_ip="10.0.0.1"), timeout=1.0)
            == FAKE_SERVICE_PORT_START
        )

    async def test_alloc_tracks_nodes_independently(self):
        """Each node ip owns its own cursor."""
        cursors = PortAllocator()
        engine_a = fake_engine(host="10.0.0.1", port_seed=0)
        engine_b = fake_engine(host="10.0.0.2", port_seed=0)
        await cursors.alloc(engine_a._get_free_port_block.remote, node_ip="10.0.0.1")
        await cursors.alloc(engine_b._get_free_port_block.remote, node_ip="10.0.0.2")
        assert set(cursors._next_port_of_ip.keys()) == {"10.0.0.1", "10.0.0.2"}

    async def test_a_known_node_is_probed_from_its_cursor_as_is(self):
        """Wrapping is the node's call: only it knows where its service port range ends."""
        cursors = PortAllocator()
        engine = fake_engine(host="10.0.0.1", port_seed=0)
        cursors._next_port_of_ip["10.0.0.1"] = 65535

        await cursors.alloc(engine._get_free_port_block.remote, node_ip="10.0.0.1", consecutive=4)

        engine._get_free_port_block.remote.assert_called_once_with(start_port=65535, count=4)

    async def test_concurrent_allocations_on_one_node_never_overlap(self):
        """Allocations racing on the same node while a probe is in flight must still get disjoint blocks."""
        cursors = PortAllocator()
        engine = fake_engine(host="10.0.0.1", port_seed=0)
        _make_probe_slow(engine, delay_seconds=0.01)

        ports = await asyncio.gather(
            *[cursors.alloc(engine._get_free_port_block.remote, node_ip="10.0.0.1", consecutive=2) for _ in range(5)]
        )

        assert sorted(ports) == [FAKE_SERVICE_PORT_START + offset for offset in range(0, 10, 2)]
        assert cursors._next_port_of_ip["10.0.0.1"] == FAKE_SERVICE_PORT_START + 10

    async def test_a_probe_in_flight_does_not_block_the_event_loop(self):
        """The probe is awaited, so unrelated coroutines keep running while it is pending."""
        cursors = PortAllocator()
        engine = fake_engine(host="10.0.0.1", port_seed=0)
        _make_probe_slow(engine, delay_seconds=0.05)
        ticks: list[int] = []

        async def _tick() -> None:
            for i in range(3):
                ticks.append(i)
                await asyncio.sleep(0.01)

        await asyncio.gather(cursors.alloc(engine._get_free_port_block.remote, node_ip="10.0.0.1"), _tick())

        assert ticks == [0, 1, 2]
