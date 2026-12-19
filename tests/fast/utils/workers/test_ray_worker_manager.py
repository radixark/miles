from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from unittest.mock import patch

import pytest
import ray
from tests.fast.utils.workers.conftest import worker_manager_args
from tests.fast.utils.workers.fake_ray import EVENT_CREATE, EVENT_KILL, READINESS_METHOD, FakeRayCluster
from tests.fast.utils.workers.fake_specs import FakeCommandSpec

from miles.ray.placement_group import PlacementGroupInfo
from miles.utils import observers
from miles.utils.test_utils.fault_injector.actions.process import KillProcessAction
from miles.utils.test_utils.fault_injector.controller import FaultHookCommand, FaultHookOperation
from miles.utils.test_utils.fault_injector.models import FaultHookRequest, ObservedFaultHookTarget
from miles.utils.workers import ray_worker_manager
from miles.utils.workers.cell_operations.base import StaleFaultTargetError
from miles.utils.workers.command_actor import CommandActor
from miles.utils.workers.naming import compute_cell_id, compute_worker_name
from miles.utils.workers.ray_worker_manager import RayWorkerManager
from miles.utils.workers.types import WorkerCommBackend
from miles.utils.workers.worker_manager import core as worker_manager_core
from miles.utils.workers.worker_manager.core import _BaseActorManager, _CommandActorManager
from miles.utils.workers.worker_spec import BaseCommandSpec, LaunchCommandContext, PortInfo, SchedulingSpec, StaticMeta


@dataclass
class _LaunchRecorder:
    contexts: list[LaunchCommandContext] = field(default_factory=list)

    def command(self, ctx: LaunchCommandContext) -> str:
        self.contexts.append(ctx)
        return f"run-{ctx.cell_index}-{ctx.worker_in_cell_index}"

    def context_of(self, *, cell_index: int, worker_in_cell_index: int) -> LaunchCommandContext:
        matches = [
            ctx
            for ctx in self.contexts
            if ctx.cell_index == cell_index and ctx.worker_in_cell_index == worker_in_cell_index
        ]
        assert len(matches) == 1, f"{matches=}"
        return matches[0]


def _make_spec(
    name: str,
    *,
    num_cells: int = 1,
    num_workers_per_cell: int = 1,
    port_infos: list[PortInfo] | None = None,
    env_var: dict[str, str] | None = None,
    launch_command: Callable[[LaunchCommandContext], str] | None = None,
    gpu_check: Callable[[LaunchCommandContext], None] | None = None,
    num_gpus_per_worker: float = 0,
    num_gpu_slots_per_worker: int = 0,
    pg_name: str | None = None,
    pg_slot_offset: int = 0,
    pin_to_head: bool = False,
) -> BaseCommandSpec:
    return FakeCommandSpec(
        name=name,
        port_infos=(
            port_infos if port_infos is not None else [PortInfo(name="primary", static_port=8000, allow_dynamic=True)]
        ),
        env_vars=lambda _ctx: dict(env_var or {}),
        fixed_scheduling=SchedulingSpec(
            num_cells=num_cells,
            num_workers_per_cell=num_workers_per_cell,
            num_gpus_per_worker=num_gpus_per_worker,
            num_gpu_slots_per_worker=num_gpu_slots_per_worker,
            pg_name=pg_name,
            pg_slot_offset=pg_slot_offset,
            pin_to_head=pin_to_head,
        ),
        command=launch_command if launch_command is not None else (lambda ctx: "sleep 600"),
        **({"gpu_check": gpu_check} if gpu_check is not None else {}),
    )


def _make_pgs(
    *, num_slots: int = 8, first_gpu_id: int = 0, gpu_ids: list[int] | None = None, node_ips: list[str] | None = None
) -> dict[str, PlacementGroupInfo]:
    gpu_ids = gpu_ids if gpu_ids is not None else [first_gpu_id + slot for slot in range(num_slots)]
    return {
        "rollout": PlacementGroupInfo(
            pg="fake-pg",
            pg_reordered_bundle_indices=[(slot * 3 + 1) % len(gpu_ids) for slot in range(len(gpu_ids))],
            pg_reordered_gpu_ids=gpu_ids,
            pg_reordered_node_ips=node_ips,
        )
    }


async def _launch(
    specs: list[BaseCommandSpec],
    pgs: dict[str, PlacementGroupInfo] | None = None,
    *,
    report_process_ends: bool = False,
) -> RayWorkerManager:
    manager = RayWorkerManager()
    await manager.init(
        worker_manager_args(),
        specs,
        pgs if pgs is not None else {},
        comm_backend=WorkerCommBackend.RAY,
        report_process_ends=report_process_ends,
    )
    return manager


_GATE_MAX_YIELDS = 200


@dataclass
class _AllocPortsGate:
    should_block: Callable[[_BaseActorManager], bool]
    blocked: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)
    allocated_names: list[str] = field(default_factory=list)

    def install(self, patched: pytest.MonkeyPatch) -> None:
        original_alloc_ports = _CommandActorManager.alloc_ports

        async def gated_alloc_ports(actor: _BaseActorManager) -> None:
            if self.should_block(actor):
                self.blocked.set()
                await asyncio.wait_for(self.release.wait(), timeout=5)
            await original_alloc_ports(actor)
            self.allocated_names.append(actor.name)

        patched.setattr(_CommandActorManager, "alloc_ports", gated_alloc_ports)

    async def wait_until_allocated(self, *, worker_names: list[str]) -> None:
        await asyncio.wait_for(self.blocked.wait(), timeout=5)
        for _ in range(_GATE_MAX_YIELDS):
            if set(worker_names) <= set(self.allocated_names):
                return
            await asyncio.sleep(0)
        raise AssertionError(f"{worker_names=} were never allocated, only {self.allocated_names=}")


class TestLaunchEntryPoint:
    async def test_the_manager_is_registered_under_its_well_known_name(self, fake_ray_cluster: FakeRayCluster):
        """Consumers find the manager by a fixed actor name, so it must be launched under that name."""
        handle = RayWorkerManager.launch(worker_manager_args(), [], {}, comm_backend=WorkerCommBackend.RAY)

        assert handle.options["name"] == "ray_worker_manager"
        assert handle.actor_class is RayWorkerManager
        assert [call.method for call in fake_ray_cluster.calls] == ["init"]

    async def test_launch_waits_for_init_to_finish(self, fake_ray_cluster: FakeRayCluster):
        """Returning before init completes would expose a manager whose workers have no addresses yet."""
        specs = [_make_spec("router")]
        pgs: dict = {}
        args = worker_manager_args()

        RayWorkerManager.launch(args, specs, pgs, comm_backend=WorkerCommBackend.RAY)

        init_calls = fake_ray_cluster.calls_of("init")
        assert len(init_calls) == 1
        assert init_calls[0].args == (args, specs, pgs)
        assert fake_ray_cluster.resolved_refs == ["init"]

    async def test_launch_propagates_an_init_failure(self, fake_ray_cluster: FakeRayCluster):
        """A pool that failed to come up must not look like a successful launch."""
        fake_ray_cluster.method_errors["init"] = RuntimeError("init exploded")

        with pytest.raises(RuntimeError, match="init exploded"):
            RayWorkerManager.launch(
                worker_manager_args(), [_make_spec("router")], {}, comm_backend=WorkerCommBackend.RAY
            )

    async def test_get_handle_resolves_the_same_well_known_name(self, fake_ray_cluster: FakeRayCluster):
        """The lookup helper and the launcher must agree on the actor name."""
        RayWorkerManager.launch(worker_manager_args(), [], {}, comm_backend=WorkerCommBackend.RAY)

        assert RayWorkerManager.get_handle() is fake_ray_cluster.named_actors["ray_worker_manager"]


class TestInitLaunchesWorkers:
    async def test_creates_one_command_actor_per_worker_of_every_cell(self, fake_ray_cluster: FakeRayCluster):
        """Every cell of every spec gets its own actor per worker slot."""
        await _launch([_make_spec("engine", num_cells=2, num_workers_per_cell=2), _make_spec("router")])

        assert len(fake_ray_cluster.handles) == 5
        assert {handle.actor_class for handle in fake_ray_cluster.handles} == {CommandActor}
        assert fake_ray_cluster.ctor_kwargs == [{} for _ in range(5)]

    async def test_a_spec_without_cells_launches_nothing(self, fake_ray_cluster: FakeRayCluster):
        """A disabled spec contributes no workers instead of an idle one."""
        await _launch([_make_spec("session-server", num_cells=0)])

        assert fake_ray_cluster.handles == []

    async def test_duplicate_pool_names_are_rejected(self, fake_ray_cluster: FakeRayCluster):
        """Two specs sharing a name would collide in the worker registry, so init fails fast."""
        with pytest.raises(AssertionError):
            await _launch([_make_spec("router"), _make_spec("router")])

    async def test_the_specs_env_vars_become_the_actors_runtime_env(self, fake_ray_cluster: FakeRayCluster):
        """The spec's env vars are handed to ray as the actor's runtime env."""
        await _launch([_make_spec("router", env_var={"MILES_TEST_VAR": "7"})])

        assert fake_ray_cluster.handles[0].options["runtime_env"] == {"env_vars": {"MILES_TEST_VAR": "7"}}

    async def test_each_phase_completes_for_all_workers_before_the_next_starts(self, fake_ray_cluster: FakeRayCluster):
        """Launching, port allocation and command start are global barriers, so every worker sees complete state."""
        await _launch([_make_spec("engine", num_cells=2, num_workers_per_cell=2), _make_spec("router")])

        assert fake_ray_cluster.last_event_index(EVENT_CREATE) < fake_ray_cluster.first_event_index("_get_node_ip")
        assert fake_ray_cluster.last_event_index("_get_free_port_block") < fake_ray_cluster.first_event_index("run")

    async def test_a_failing_phase_stops_the_pipeline(self, fake_ray_cluster: FakeRayCluster):
        """A worker that cannot allocate its ports must not leave other workers starting their commands."""
        spec = _make_spec("engine", num_workers_per_cell=2)

        async def failing_alloc(self) -> None:
            raise RuntimeError("no ports")

        manager = RayWorkerManager()
        with pytest.raises(RuntimeError, match="no ports"):
            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(worker_manager_core._CommandActorManager, "alloc_ports", failing_alloc)
                await manager.init(worker_manager_args(), [spec], {}, comm_backend=WorkerCommBackend.RAY)

        assert len(fake_ray_cluster.handles) == 2
        assert fake_ray_cluster.calls_of("run") == []


class TestInitAllocatesPorts:
    async def test_dynamic_ports_of_one_node_never_overlap(self, fake_ray_cluster: FakeRayCluster):
        """Workers sharing a node must be handed distinct ports."""
        manager = await _launch([_make_spec("engine", num_cells=2, num_workers_per_cell=2)])

        ports = [
            manager.get_worker_addrs(
                compute_worker_name(pool_id="engine", cell_index=cell_index, worker_in_cell_index=worker_in_cell_index)
            )["primary"].port
            for cell_index in range(2)
            for worker_in_cell_index in range(2)
        ]
        assert len(set(ports)) == 4

    async def test_a_consecutive_port_block_is_reserved_as_a_whole(self, fake_ray_cluster: FakeRayCluster):
        """A worker asking for a port block leaves the whole block out of the next worker's reach."""
        spec = _make_spec(
            "engine",
            num_workers_per_cell=2,
            port_infos=[PortInfo(name="primary", static_port=8000, allow_dynamic=True, num_consecutive=5)],
        )
        manager = await _launch([spec])

        first = manager.get_worker_addrs("engine-00000-00000")["primary"].port
        second = manager.get_worker_addrs("engine-00000-00001")["primary"].port
        assert second >= first + 5
        assert [call.kwargs["count"] for call in fake_ray_cluster.calls_of("_get_free_port_block")] == [5, 5]

    async def test_static_ports_bypass_the_allocator(self, fake_ray_cluster: FakeRayCluster):
        """A port the worker cannot choose is taken from the spec verbatim, without asking the allocator."""
        spec = _make_spec(
            "router",
            port_infos=[
                PortInfo(name="primary", static_port=7777, allow_dynamic=False),
                PortInfo(name="prometheus", static_port=9000, allow_dynamic=True),
            ],
        )
        manager = await _launch([spec])

        assert manager.get_worker_addrs("router-00000-00000")["primary"].port == 7777
        assert len(fake_ray_cluster.calls_of("_get_free_port_block")) == 1
        assert [call.kwargs["port"] for call in fake_ray_cluster.calls_of("_is_port_available")] == [7777]

    async def test_a_static_port_already_taken_on_the_node_fails_the_launch(self, fake_ray_cluster: FakeRayCluster):
        """A stale listener on the pinned port would otherwise be mistaken for our own worker."""
        fake_ray_cluster.occupy_ports("10.0.0.1", 7777)
        spec = _make_spec("router", port_infos=[PortInfo(name="primary", static_port=7777, allow_dynamic=False)])

        with pytest.raises(AssertionError, match="7777 on 10.0.0.1 is already in use"):
            await _launch([spec])

    async def test_static_ports_marked_offset_by_cell_advance_per_cell(self, fake_ray_cluster: FakeRayCluster):
        """Cells sharing one pinned base port would bind the same address twice on a node."""
        spec = _make_spec(
            "session-server",
            num_cells=3,
            port_infos=[PortInfo(name="primary", static_port=7000, allow_dynamic=False, offset_by_cell=True)],
        )
        manager = await _launch([spec])

        assert [
            manager.get_worker_addrs(compute_worker_name(pool_id="session-server", cell_index=cell_index))[
                "primary"
            ].port
            for cell_index in range(3)
        ] == [7000, 7001, 7002]

    async def test_ports_are_tracked_per_node(self, fake_ray_cluster: FakeRayCluster):
        """Workers on different nodes may reuse the same port number."""
        fake_ray_cluster.use_node_ips("10.0.0.1", "10.0.0.2")
        manager = await _launch([_make_spec("engine", num_workers_per_cell=2)])

        first = manager.get_worker_addrs("engine-00000-00000")["primary"]
        second = manager.get_worker_addrs("engine-00000-00001")["primary"]
        assert (first.host, second.host) == ("10.0.0.1", "10.0.0.2")
        assert first.port == second.port

    async def test_the_worker_addr_host_is_the_node_the_actor_landed_on(self, fake_ray_cluster: FakeRayCluster):
        """Addresses advertise the actor's own node, not the driver's."""
        fake_ray_cluster.use_node_ips("10.1.2.3")
        manager = await _launch([_make_spec("router")])

        assert manager.get_worker_addrs("router-00000-00000")["primary"].host == "10.1.2.3"

    async def test_the_node_reported_external_address_reaches_the_worker_addr(self, fake_ray_cluster: FakeRayCluster):
        """Each worker carries the external address its own node reported; a node that
        reported none leaves the field unset and the placed address serves both views."""
        fake_ray_cluster.use_node_ips("10.0.0.1", "10.0.0.2")
        fake_ray_cluster.node_external_ips = {"10.0.0.1": "100.64.0.1"}
        manager = await _launch([_make_spec("session-server", num_cells=2)])

        with_external = manager.get_worker_addrs(compute_worker_name(pool_id="session-server", cell_index=0))[
            "primary"
        ]
        without_external = manager.get_worker_addrs(compute_worker_name(pool_id="session-server", cell_index=1))[
            "primary"
        ]
        assert with_external.external_host == "100.64.0.1"
        assert with_external.external_netloc == f"100.64.0.1:{with_external.port}"
        assert without_external.external_host is None
        assert without_external.external_netloc == without_external.netloc

    async def test_ipv6_hosts_are_bracketed(self, fake_ray_cluster: FakeRayCluster):
        """An ipv6 node address is advertised in url-safe bracketed form."""
        fake_ray_cluster.use_node_ips("2001:db8::7")
        manager = await _launch([_make_spec("router")])

        assert manager.get_worker_addrs("router-00000-00000")["primary"].host == "[2001:db8::7]"


class TestStaticPortsAreProbedBeforeUse:
    async def test_the_probe_asks_for_the_cell_offset_port_rather_than_the_spec_base(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """Probing the spec's base port would leave every cell but the first checking an address it never binds."""
        spec = _make_spec(
            "session-server",
            num_cells=3,
            port_infos=[PortInfo(name="primary", static_port=7000, allow_dynamic=False, offset_by_cell=True)],
        )
        await _launch([spec])

        assert [call.kwargs["port"] for call in fake_ray_cluster.calls_of("_is_port_available")] == [7000, 7001, 7002]

    async def test_an_occupied_cell_offset_port_refuses_the_launch(self, fake_ray_cluster: FakeRayCluster):
        """A stale listener on a later cell's offset port must be caught too, not only one on the base port."""
        fake_ray_cluster.occupy_ports("10.0.0.1", 7002)
        spec = _make_spec(
            "session-server",
            num_cells=3,
            port_infos=[PortInfo(name="primary", static_port=7000, allow_dynamic=False, offset_by_cell=True)],
        )

        with pytest.raises(AssertionError, match="Port 7002 on 10.0.0.1 is already in use"):
            await _launch([spec])

    async def test_the_probe_runs_on_the_node_the_worker_landed_on(self, fake_ray_cluster: FakeRayCluster):
        """A port is only contended on the node that binds it, so the probe must go through the worker's own actor."""
        fake_ray_cluster.use_node_ips("10.0.0.1", "10.0.0.2")
        fake_ray_cluster.occupy_ports("10.0.0.2", 7777)
        spec = _make_spec(
            "router",
            num_workers_per_cell=2,
            port_infos=[PortInfo(name="primary", static_port=7777, allow_dynamic=False)],
        )

        with pytest.raises(AssertionError, match="Port 7777 on 10.0.0.2 is already in use"):
            await _launch([spec])

        assert [call.handle.node_ip for call in fake_ray_cluster.calls_of("_is_port_available")] == [
            "10.0.0.1",
            "10.0.0.2",
        ]

    async def test_a_port_occupied_on_an_unrelated_node_does_not_block_the_launch(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """Refusing a port because another machine uses it would make every run hostage to unrelated nodes."""
        fake_ray_cluster.occupy_ports("10.0.0.2", 7777)
        spec = _make_spec("router", port_infos=[PortInfo(name="primary", static_port=7777, allow_dynamic=False)])

        manager = await _launch([spec])

        assert manager.get_worker_addrs("router-00000-00000")["primary"].port == 7777

    async def test_a_master_static_port_is_probed_only_by_the_worker_that_reserves_it(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """Peers that never bind the cell's master port would otherwise refuse a port their own worker 0 is serving."""
        spec = _make_spec(
            "engine",
            num_cells=2,
            num_workers_per_cell=3,
            port_infos=[
                PortInfo(name="primary", static_port=8000, allow_dynamic=True),
                PortInfo(name="dist_init", static_port=9000, mode="master", allow_dynamic=False),
            ],
        )
        await _launch([spec])

        assert [call.kwargs["port"] for call in fake_ray_cluster.calls_of("_is_port_available")] == [9000, 9000]

    async def test_dynamic_ports_are_never_probed_by_the_static_check(self, fake_ray_cluster: FakeRayCluster):
        """The allocator already hands out a free port, and re-probing its own reservation would refuse it."""
        spec = _make_spec(
            "engine",
            num_cells=2,
            num_workers_per_cell=2,
            port_infos=[
                PortInfo(name="primary", static_port=8000, allow_dynamic=True),
                PortInfo(name="nccl", static_port=10000, allow_dynamic=True),
            ],
        )
        await _launch([spec])

        assert fake_ray_cluster.calls_of("_is_port_available") == []

    async def test_the_refusal_names_the_worker_and_the_endpoint_it_could_not_serve(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """An operator hunting the stale process needs to know which worker wanted which endpoint."""
        fake_ray_cluster.occupy_ports("10.0.0.1", 7777)
        spec = _make_spec("router", port_infos=[PortInfo(name="prometheus", static_port=7777, allow_dynamic=False)])

        with pytest.raises(AssertionError, match="router-00000-00000 cannot serve its 'prometheus' endpoint"):
            await _launch([spec])

    async def test_a_refused_port_rolls_the_cell_back_before_any_command_runs(self, fake_ray_cluster: FakeRayCluster):
        """A refusal that let the commands start would add our own processes to the stale ones already there."""
        fake_ray_cluster.occupy_ports("10.0.0.1", 7777)
        spec = _make_spec(
            "router",
            num_workers_per_cell=2,
            port_infos=[PortInfo(name="primary", static_port=7777, allow_dynamic=False)],
        )

        with pytest.raises(AssertionError):
            await _launch([spec])

        assert fake_ray_cluster.calls_of("run") == []
        assert [handle.killed for handle in fake_ray_cluster.handles] == [True, True]


class TestPortAllocationDetails:
    async def test_the_allocator_probes_the_workers_own_actor_on_its_own_node(self, fake_ray_cluster: FakeRayCluster):
        """Ports must be probed on the node that will bind them, through that worker's own actor."""
        fake_ray_cluster.use_node_ips("10.0.0.1", "10.0.0.2")
        await _launch([_make_spec("engine", num_workers_per_cell=2)])

        probes = fake_ray_cluster.calls_of("_get_free_port_block")
        assert [probe.handle for probe in probes] == fake_ray_cluster.handles
        assert [probe.handle.node_ip for probe in probes] == ["10.0.0.1", "10.0.0.2"]

    async def test_every_declared_port_is_allocated_in_spec_order(self, fake_ray_cluster: FakeRayCluster):
        """A worker is launched with an address for every port name its spec declares."""
        recorder = _LaunchRecorder()
        spec = _make_spec(
            "engine",
            launch_command=recorder.command,
            port_infos=[
                PortInfo(name="primary", static_port=8000, allow_dynamic=True),
                PortInfo(name="nccl", static_port=10000, allow_dynamic=True),
                PortInfo(name="engine_info_bootstrap", static_port=12000, allow_dynamic=True),
            ],
        )
        await _launch([spec])

        addrs = recorder.context_of(cell_index=0, worker_in_cell_index=0).self_addrs
        assert list(addrs) == ["primary", "nccl", "engine_info_bootstrap"]
        assert len({addr.port for addr in addrs.values()}) == 3

    async def test_workers_of_different_specs_never_share_a_port(self, fake_ray_cluster: FakeRayCluster):
        """One allocator serves the whole pool, so specs cannot hand out the same port twice."""
        manager = await _launch([_make_spec("router", num_workers_per_cell=2), _make_spec("engine", num_cells=2)])

        ports = [
            manager.get_worker_addrs(name)["primary"].port
            for name in ["router-00000-00000", "router-00000-00001", "engine-00000-00000", "engine-00001-00000"]
        ]
        assert len(set(ports)) == 4


class TestInitStartsCommands:
    async def test_every_worker_runs_the_command_rendered_for_it(self, fake_ray_cluster: FakeRayCluster):
        """Each worker's actor execs the command its own launch context rendered, so no shell sits in between."""
        recorder = _LaunchRecorder()
        await _launch([_make_spec("engine", num_cells=2, launch_command=recorder.command)])

        run_calls = fake_ray_cluster.calls_of("run")
        assert [call.kwargs["cmd"] for call in run_calls] == ["exec run-0-0", "exec run-1-0"]
        assert [call.kwargs["envs"] for call in run_calls] == [{}, {}]

    async def test_the_launch_context_carries_the_workers_own_indices_and_addrs(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """A worker's launch context describes that worker: its cell, its slot and its own addresses."""
        recorder = _LaunchRecorder()
        spec = _make_spec("engine", num_cells=2, num_workers_per_cell=2, launch_command=recorder.command)
        manager = await _launch([spec])

        assert {(ctx.cell_index, ctx.worker_in_cell_index) for ctx in recorder.contexts} == {
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
        }
        for cell_index in range(2):
            for worker_in_cell_index in range(2):
                ctx = recorder.context_of(cell_index=cell_index, worker_in_cell_index=worker_in_cell_index)
                expected = manager.get_worker_addrs(
                    compute_worker_name(
                        pool_id="engine", cell_index=cell_index, worker_in_cell_index=worker_in_cell_index
                    )
                )["primary"]
                assert ctx.self_addrs["primary"] == expected

    async def test_each_worker_is_told_its_own_node_as_the_host_its_peers_reach(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """A follower's master port carries its leader's host, so only reachable_host names the follower's own node."""
        fake_ray_cluster.use_node_ips("10.0.0.1", "10.0.0.2")
        recorder = _LaunchRecorder()
        spec = _make_spec(
            "engine",
            num_workers_per_cell=2,
            launch_command=recorder.command,
            port_infos=[
                PortInfo(name="primary", static_port=8000, allow_dynamic=True),
                PortInfo(name="dist_init", static_port=9000, mode="master", allow_dynamic=True),
            ],
        )
        await _launch([spec])

        follower = recorder.context_of(cell_index=0, worker_in_cell_index=1)
        assert follower.self_addrs["dist_init"].host == "10.0.0.1"
        reachable_hosts = [
            recorder.context_of(cell_index=0, worker_in_cell_index=index).reachable_host for index in range(2)
        ]
        assert reachable_hosts == ["10.0.0.1", "10.0.0.2"]


class TestSpecEnvVars:
    async def test_each_spec_contributes_its_own_env_to_its_own_workers(self, fake_ray_cluster: FakeRayCluster):
        """Env vars are per spec, so one spec's variables must not leak into another spec's workers."""
        await _launch(
            [
                _make_spec("router", env_var={"ROUTER_ONLY": "1"}),
                _make_spec("engine", num_cells=2, env_var={"ENGINE_ONLY": "2"}),
            ]
        )

        assert [handle.options["runtime_env"] for handle in fake_ray_cluster.handles] == [
            {"env_vars": {"ROUTER_ONLY": "1"}},
            {"env_vars": {"ENGINE_ONLY": "2"}},
            {"env_vars": {"ENGINE_ONLY": "2"}},
        ]

    async def test_the_env_of_a_spec_is_resolved_once_per_worker(self, fake_ray_cluster: FakeRayCluster):
        """The spec's env callable is what the manager stores, evaluated per worker rather than cached globally."""
        calls: list[int] = []

        def _env(_ctx) -> dict[str, str]:
            calls.append(len(calls))
            return {"CALL_INDEX": str(len(calls))}

        spec = FakeCommandSpec(
            name="engine",
            port_infos=[PortInfo(name="primary", static_port=8000, allow_dynamic=True)],
            env_vars=_env,
            fixed_scheduling=SchedulingSpec(num_cells=2, num_workers_per_cell=1, num_gpus_per_worker=0),
            command=lambda ctx: "sleep 600",
        )
        await _launch([spec])

        assert len(calls) == 2
        assert [handle.options["runtime_env"]["env_vars"]["CALL_INDEX"] for handle in fake_ray_cluster.handles] == [
            "1",
            "2",
        ]


class TestActorResources:
    async def test_every_worker_reserves_a_fraction_of_a_cpu(self, fake_ray_cluster: FakeRayCluster):
        """Workers are launchers, not compute, so they must not each claim a whole cpu."""
        await _launch([_make_spec("router")])

        assert fake_ray_cluster.handles[0].options["num_cpus"] == 0.2


class TestFailureModes:
    async def test_a_failed_worker_launch_stops_before_any_port_is_allocated(self, fake_ray_cluster: FakeRayCluster):
        """Nothing downstream may run when the pool could not even be created."""

        async def failing_launch(self, *, cell_id, launches):
            raise RuntimeError("no capacity")

        with pytest.raises(RuntimeError, match="no capacity"):
            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(ray_worker_manager.RayWorkerRuntime, "launch_cell", failing_launch)
                await _launch([_make_spec("engine", num_cells=2)])

        assert fake_ray_cluster.calls_of("_get_free_port_block") == []
        assert fake_ray_cluster.calls_of("run") == []

    async def test_a_command_that_cannot_be_rendered_starts_nothing(self, fake_ray_cluster: FakeRayCluster):
        """A spec whose launch command raises must not leave half of the pool running."""

        def _explode(ctx: LaunchCommandContext) -> str:
            raise ValueError("cannot render")

        with pytest.raises(ValueError, match="cannot render"):
            await _launch([_make_spec("engine", num_cells=2, launch_command=_explode)])

        assert fake_ray_cluster.calls_of("run") == []


class TestGetWorkerAddrs:
    async def test_names_are_the_pool_with_the_cell_and_worker_index(self, fake_ray_cluster: FakeRayCluster):
        """Workers are addressable under ``<spec>-<cell>-<worker>``."""
        manager = await _launch([_make_spec("engine", num_cells=2, num_workers_per_cell=2)])

        for name in ["engine-00000-00000", "engine-00000-00001", "engine-00001-00000", "engine-00001-00001"]:
            assert manager.get_worker_addrs(name)["primary"].port > 0

    async def test_an_unknown_worker_name_fails_loudly(self, fake_ray_cluster: FakeRayCluster):
        """Looking up a worker that does not exist must not silently return an arbitrary address."""
        manager = await _launch([_make_spec("engine", num_cells=2)])

        with pytest.raises(AssertionError):
            manager.get_worker_addrs("engine-00002-00000")["primary"]

    async def test_nothing_is_published_until_every_port_is_allocated(self, fake_ray_cluster: FakeRayCluster):
        """Allocation crosses an await per port and the manager answers reads in between, so a map
        published as it fills lets a reader take the endpoints not there yet for endpoints the
        worker does not have -- which is how a restarting engine is read as having no primary."""
        observed: list[dict | None] = []

        async def observe(self, port: int, *, port_name: str, node_ip: str) -> None:
            observed.append(None if self.self_addrs is None else dict(self.self_addrs))

        spec = _make_spec(
            "engine",
            port_infos=[
                PortInfo(name="primary", static_port=8000, allow_dynamic=False),
                PortInfo(name="rpc", static_port=9000, allow_dynamic=False),
            ],
        )
        with patch.object(worker_manager_core._BaseActorManager, "_assert_static_port_is_free", observe):
            manager = await _launch([spec])

        assert observed == [None, None]
        assert set(manager.get_worker_addrs("engine-00000-00000")) == {"primary", "rpc"}

    async def test_a_worker_without_its_ports_yet_is_refused_rather_than_answered(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """Returning nothing would be read as a worker that has no endpoints at all."""
        manager = await _launch([_make_spec("engine")])
        manager._find_actor("engine-00000-00000").self_addrs = None

        with pytest.raises(AssertionError, match="has not been given its ports yet"):
            manager.get_worker_addrs("engine-00000-00000")


class TestPinToHead:
    async def test_a_pinned_worker_keeps_its_resources_and_gains_head_affinity(
        self, fake_ray_cluster: FakeRayCluster, monkeypatch: pytest.MonkeyPatch
    ):
        """Pinning adds the head-affinity strategy without dropping the other actor options."""
        monkeypatch.setattr(
            ray_worker_manager,
            "compute_ray_pin_head_options",
            lambda: {"scheduling_strategy": "head-affinity"},
        )
        await _launch([_make_spec("router", pin_to_head=True, env_var={"A": "1"})])

        options = fake_ray_cluster.handles[0].options
        assert options["scheduling_strategy"] == "head-affinity"
        assert options["num_cpus"] == 0.2
        assert options["runtime_env"] == {"env_vars": {"A": "1"}}

    async def test_an_unpinned_worker_never_resolves_the_head_node(
        self, fake_ray_cluster: FakeRayCluster, monkeypatch: pytest.MonkeyPatch
    ):
        """Unpinned workers must not even look the head node up, let alone all land on it."""

        def _fail() -> dict:
            raise AssertionError("the head node must not be resolved for unpinned workers")

        monkeypatch.setattr(ray_worker_manager, "compute_ray_pin_head_options", _fail)
        await _launch([_make_spec("router")])

        assert "scheduling_strategy" not in fake_ray_cluster.handles[0].options


class TestSpecAddrs:
    async def test_every_worker_sees_the_addresses_of_all_specs(self, fake_ray_cluster: FakeRayCluster):
        """Cross-spec wiring works because each command is rendered with the whole pool's addresses."""
        recorder = _LaunchRecorder()
        manager = await _launch(
            [
                _make_spec("inference-router-0"),
                _make_spec("session-server", num_cells=2, launch_command=recorder.command),
            ]
        )

        for ctx in recorder.contexts:
            assert sorted(ctx.pool_addrs) == ["inference-router-0", "session-server"]
            assert (
                ctx.pool_addrs["inference-router-0"][0]["primary"]
                == manager.get_worker_addrs("inference-router-0-00000-00000")["primary"]
            )
            assert [addr["primary"] for addr in ctx.pool_addrs["session-server"]] == [
                manager.get_worker_addrs("session-server-00000-00000")["primary"],
                manager.get_worker_addrs("session-server-00001-00000")["primary"],
            ]


class TestGetAddrs:
    async def test_groups_are_listed_in_cell_then_worker_order(self, fake_ray_cluster: FakeRayCluster):
        """Consumers index this map positionally, so the order must follow cells and then workers."""
        recorder = _LaunchRecorder()
        manager = await _launch(
            [_make_spec("engine", num_cells=2, num_workers_per_cell=2, launch_command=recorder.command)]
        )

        expected = [
            manager.get_worker_addrs(
                compute_worker_name(pool_id="engine", cell_index=cell_index, worker_in_cell_index=worker_in_cell_index)
            )["primary"]
            for cell_index in range(2)
            for worker_in_cell_index in range(2)
        ]
        assert [addr["primary"] for addr in manager.get_addrs()["engine"]] == expected

    async def test_a_disabled_group_is_listed_as_empty(self, fake_ray_cluster: FakeRayCluster):
        """A spec with no cells is still visible to consumers, with no addresses."""
        manager = await _launch([_make_spec("router"), _make_spec("session-server", num_cells=0)])

        assert manager.get_addrs()["session-server"] == []
        assert len(manager.get_addrs()["router"]) == 1


class TestMasterPorts:
    async def test_a_master_port_is_allocated_once_per_cell(self, fake_ray_cluster: FakeRayCluster):
        """Only worker 0 reserves the cell's master port, so peers cannot each take their own."""
        spec = _make_spec(
            "engine",
            num_cells=2,
            num_workers_per_cell=3,
            port_infos=[
                PortInfo(name="primary", static_port=8000, allow_dynamic=True),
                PortInfo(name="dist_init", static_port=9000, mode="master", allow_dynamic=True, num_consecutive=5),
            ],
        )
        manager = await _launch([spec])

        assert [call.kwargs["count"] for call in fake_ray_cluster.calls_of("_get_free_port_block")].count(5) == 2
        addrs = manager.get_addrs()["engine"]
        assert [sorted(addr) for addr in addrs] == [
            ["dist_init", "primary"],
            ["primary"],
            ["primary"],
            ["dist_init", "primary"],
            ["primary"],
            ["primary"],
        ]

    async def test_a_static_master_port_is_recorded_only_on_worker_zero(self, fake_ray_cluster: FakeRayCluster):
        """A pinned master port is not allocated, and still belongs to worker 0 alone."""
        spec = _make_spec(
            "engine",
            num_workers_per_cell=2,
            port_infos=[
                PortInfo(name="primary", static_port=8000, allow_dynamic=True),
                PortInfo(name="dist_init", static_port=9123, mode="master", allow_dynamic=False),
            ],
        )
        manager = await _launch([spec])

        addrs = manager.get_addrs()["engine"]
        assert addrs[0]["dist_init"].port == 9123
        assert "dist_init" not in addrs[1]
        assert len(fake_ray_cluster.calls_of("_get_free_port_block")) == 2

    async def test_every_worker_of_a_cell_launches_with_that_cells_master_addr(self, fake_ray_cluster: FakeRayCluster):
        """All ranks of a cell must be told the same master endpoint, and never another cell's."""
        recorder = _LaunchRecorder()
        spec = _make_spec(
            "engine",
            num_cells=2,
            num_workers_per_cell=2,
            port_infos=[
                PortInfo(name="primary", static_port=8000, allow_dynamic=True),
                PortInfo(name="dist_init", static_port=9000, mode="master", allow_dynamic=True),
            ],
            launch_command=recorder.command,
        )
        await _launch([spec])

        masters = {
            (cell_index, worker_in_cell_index): recorder.context_of(
                cell_index=cell_index, worker_in_cell_index=worker_in_cell_index
            ).self_addrs["dist_init"]
            for cell_index in range(2)
            for worker_in_cell_index in range(2)
        }
        assert masters[(0, 0)] == masters[(0, 1)]
        assert masters[(1, 0)] == masters[(1, 1)]
        assert masters[(0, 0)] != masters[(1, 0)]

    async def test_a_master_addr_keeps_rank_zeros_host_on_another_node(self, fake_ray_cluster: FakeRayCluster):
        """A peer on a second node must dial rank 0's host, not its own, or torch.distributed hangs."""
        fake_ray_cluster.use_node_ips("10.0.0.1", "10.0.0.2")
        recorder = _LaunchRecorder()
        spec = _make_spec(
            "engine",
            num_workers_per_cell=2,
            port_infos=[
                PortInfo(name="primary", static_port=8000, allow_dynamic=True),
                PortInfo(name="dist_init", static_port=9000, mode="master", allow_dynamic=True),
            ],
            launch_command=recorder.command,
        )
        await _launch([spec])

        peer = recorder.context_of(cell_index=0, worker_in_cell_index=1).self_addrs
        assert peer["primary"].host == "10.0.0.2"
        assert peer["dist_init"].host == "10.0.0.1"

    async def test_a_master_addr_does_not_overwrite_a_workers_own_ports(self, fake_ray_cluster: FakeRayCluster):
        """Merging the cell's master addr must leave each worker's own addresses intact."""
        recorder = _LaunchRecorder()
        spec = _make_spec(
            "engine",
            num_workers_per_cell=2,
            port_infos=[
                PortInfo(name="primary", static_port=8000, allow_dynamic=True),
                PortInfo(name="dist_init", static_port=9000, mode="master", allow_dynamic=True),
            ],
            launch_command=recorder.command,
        )
        manager = await _launch([spec])

        for worker_in_cell_index in range(2):
            ctx = recorder.context_of(cell_index=0, worker_in_cell_index=worker_in_cell_index)
            assert (
                ctx.self_addrs["primary"]
                == manager.get_worker_addrs(
                    compute_worker_name(pool_id="engine", worker_in_cell_index=worker_in_cell_index)
                )["primary"]
            )


class TestConcurrentPhases:
    async def test_all_cells_of_a_phase_run_concurrently(self, fake_ray_cluster: FakeRayCluster):
        """Cells are configured concurrently, so a large pool does not start up one cell at a time."""
        from miles.utils.workers.worker_manager.core import _CommandActorManager

        original_alloc_ports = _CommandActorManager.alloc_ports
        entered: list[int] = []
        release = asyncio.Event()

        async def gated_alloc(self) -> None:
            entered.append(self.parent.cell_index)
            if len(entered) == 3:
                release.set()
            await asyncio.wait_for(release.wait(), timeout=5)
            await original_alloc_ports(self)

        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(_CommandActorManager, "alloc_ports", gated_alloc)
            manager = await asyncio.wait_for(_launch([_make_spec("engine", num_cells=3)]), timeout=10)

        assert sorted(entered) == [0, 1, 2]
        assert (
            len(
                {
                    manager.get_worker_addrs(compute_worker_name(pool_id="engine", cell_index=index))["primary"].port
                    for index in range(3)
                }
            )
            == 3
        )

    async def test_workers_within_one_cell_run_each_phase_concurrently(self, fake_ray_cluster: FakeRayCluster):
        """The ranks of one engine configure together; serialising them adds a full setup per rank."""
        from miles.utils.workers.worker_manager.core import _CommandActorManager

        original_alloc_ports = _CommandActorManager.alloc_ports
        entered: list[int] = []
        release = asyncio.Event()

        async def gated_alloc(self) -> None:
            entered.append(self.worker_in_cell_index)
            if len(entered) == 3:
                release.set()
            await asyncio.wait_for(release.wait(), timeout=5)
            await original_alloc_ports(self)

        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(_CommandActorManager, "alloc_ports", gated_alloc)
            manager = await asyncio.wait_for(_launch([_make_spec("engine", num_workers_per_cell=3)]), timeout=10)

        assert sorted(entered) == [0, 1, 2]
        ports = {
            manager.get_worker_addrs(compute_worker_name(pool_id="engine", worker_in_cell_index=index))["primary"].port
            for index in range(3)
        }
        assert len(ports) == 3


class TestAddressPublication:
    async def test_reading_the_addrs_of_a_worker_mid_allocation_is_refused(self, fake_ray_cluster: FakeRayCluster):
        """A half-filled map reads like a worker that simply has no such endpoint, so it must not be observable."""
        original_alloc_ports = _CommandActorManager.alloc_ports
        entered = asyncio.Event()
        release = asyncio.Event()

        async def gated_alloc(self) -> None:
            entered.set()
            await asyncio.wait_for(release.wait(), timeout=5)
            await original_alloc_ports(self)

        manager = RayWorkerManager()
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(_CommandActorManager, "alloc_ports", gated_alloc)
            task = asyncio.create_task(
                manager.init(worker_manager_args(), [_make_spec("engine")], {}, comm_backend=WorkerCommBackend.RAY)
            )
            await asyncio.wait_for(entered.wait(), timeout=5)

            with pytest.raises(AssertionError, match="has not been given its ports yet"):
                manager.get_worker_addrs("engine-00000-00000")

            release.set()
            await asyncio.wait_for(task, timeout=5)

        assert "primary" in manager.get_worker_addrs("engine-00000-00000")

    async def test_a_read_between_two_ports_of_one_worker_is_refused(self, fake_ray_cluster: FakeRayCluster):
        """A worker caught between two of its ports refuses the read rather than answering with the ports so far."""
        spec = _make_spec(
            "router",
            port_infos=[
                PortInfo(name="primary", static_port=8000, allow_dynamic=True),
                PortInfo(name="prometheus", static_port=7001, allow_dynamic=False),
                PortInfo(name="debug", static_port=7002, allow_dynamic=False),
            ],
        )
        original_assert_free = _CommandActorManager._assert_static_port_is_free
        observed: list[object] = []

        async def probing_assert_free(self, *, port: int, port_name: str, node_ip: str) -> None:
            try:
                observed.append(self.manager.get_worker_addrs(self.name))
            except AssertionError as error:
                observed.append(str(error))
            await original_assert_free(self, port=port, port_name=port_name, node_ip=node_ip)

        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(_CommandActorManager, "_assert_static_port_is_free", probing_assert_free)
            manager = await _launch([spec])

        assert len(observed) == 2
        assert all(isinstance(seen, str) and "has not been given its ports yet" in seen for seen in observed)
        assert sorted(manager.get_worker_addrs("router-00000-00000")) == ["debug", "primary", "prometheus"]

    async def test_a_worker_that_declares_no_ports_publishes_an_empty_map(self, fake_ray_cluster: FakeRayCluster):
        """Owning no endpoint is a finished answer, so an empty map must read as published, not as unallocated."""
        manager = await _launch([_make_spec("controller", port_infos=[])])

        assert manager.get_worker_addrs("controller-00000-00000") == {}

    async def test_a_settled_worker_stays_readable_while_a_peer_allocates(self, fake_ray_cluster: FakeRayCluster):
        """Only the worker still being given its ports is unreadable; one that already has all of its own answers."""
        specs = [
            _make_spec("router"),
            _make_spec("engine", port_infos=[PortInfo(name="primary", static_port=7001, allow_dynamic=False)]),
        ]
        manager = await _launch(specs)
        router_port = manager.get_worker_addrs("router-00000-00000")["primary"].port
        await manager.stop_cells(["engine-00000"])

        original_assert_free = _CommandActorManager._assert_static_port_is_free
        observed: list[int] = []

        async def probing_assert_free(self, *, port: int, port_name: str, node_ip: str) -> None:
            observed.append(self.manager.get_worker_addrs("router-00000-00000")["primary"].port)
            await original_assert_free(self, port=port, port_name=port_name, node_ip=node_ip)

        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(_CommandActorManager, "_assert_static_port_is_free", probing_assert_free)
            await manager.start_cells(["engine-00000"])

        assert observed == [router_port]
        assert manager.get_worker_addrs("engine-00000-00000")["primary"].port == 7001

    async def test_a_cell_is_published_only_once_every_worker_is_addressed(self, fake_ray_cluster: FakeRayCluster):
        """One unaddressed rank makes the whole cell unusable, so the cell must not be observed as alive yet."""
        original_alloc_ports = _CommandActorManager.alloc_ports
        first_done = asyncio.Event()
        release = asyncio.Event()

        async def gated_alloc(self) -> None:
            if self.worker_in_cell_index == 0:
                await original_alloc_ports(self)
                first_done.set()
                return
            await asyncio.wait_for(release.wait(), timeout=5)
            await original_alloc_ports(self)

        manager = RayWorkerManager()
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(_CommandActorManager, "alloc_ports", gated_alloc)
            task = asyncio.create_task(
                manager.init(
                    worker_manager_args(),
                    [_make_spec("engine", num_workers_per_cell=2)],
                    {},
                    comm_backend=WorkerCommBackend.RAY,
                )
            )
            await asyncio.wait_for(first_done.wait(), timeout=5)

            assert manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].alive is False
            assert manager.get_addrs()["engine"][1] == {}

            release.set()
            await asyncio.wait_for(task, timeout=5)

        assert manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].alive is True

    async def test_a_worker_still_being_addressed_is_described_with_an_empty_addr_map(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """A missing addr map, unlike an empty one, cannot be described at all and loses the cell's description."""
        gate = _AllocPortsGate(should_block=lambda actor: actor.worker_in_cell_index == 1)

        manager = RayWorkerManager()
        with pytest.MonkeyPatch.context() as patched:
            gate.install(patched)
            task = asyncio.create_task(
                manager.init(
                    worker_manager_args(),
                    [_make_spec("engine", num_workers_per_cell=2)],
                    {},
                    comm_backend=WorkerCommBackend.RAY,
                )
            )
            await gate.wait_until_allocated(worker_names=["engine-00000-00000"])

            infos = manager.get_worker_infos("engine-00000")

            assert [info.name for info in infos] == ["engine-00000-00000", "engine-00000-00001"]
            assert "primary" in infos[0].self_addrs
            assert infos[1].self_addrs == {}

            gate.release.set()
            await asyncio.wait_for(task, timeout=5)

        assert "primary" in manager.get_worker_infos("engine-00000")[1].self_addrs

    async def test_a_cell_still_being_addressed_stays_listed_with_all_of_its_workers(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """A cell being addressed is only unpublished, never hidden, so an observer can still track it."""
        gate = _AllocPortsGate(should_block=lambda actor: actor.worker_in_cell_index == 1)

        manager = RayWorkerManager()
        with pytest.MonkeyPatch.context() as patched:
            gate.install(patched)
            task = asyncio.create_task(
                manager.init(
                    worker_manager_args(),
                    [_make_spec("engine", num_workers_per_cell=2)],
                    {},
                    comm_backend=WorkerCommBackend.RAY,
                )
            )
            await gate.wait_until_allocated(worker_names=["engine-00000-00000"])

            info = manager.get_cell_infos(pool_ids=["engine"])["engine-00000"]

            assert info.alive is False
            assert info.worker_names == ["engine-00000-00000", "engine-00000-00001"]

            gate.release.set()
            await asyncio.wait_for(task, timeout=5)

        assert manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].alive is True

    async def test_a_fully_addressed_cell_is_published_while_a_sibling_still_waits_for_ports(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """Addressing is judged per cell, so one slow cell must not withhold the cells that are ready to serve."""
        gate = _AllocPortsGate(should_block=lambda actor: actor.parent.cell_index == 1)

        manager = RayWorkerManager()
        with pytest.MonkeyPatch.context() as patched:
            gate.install(patched)
            task = asyncio.create_task(
                manager.init(
                    worker_manager_args(),
                    [_make_spec("engine", num_cells=2, num_workers_per_cell=2)],
                    {},
                    comm_backend=WorkerCommBackend.RAY,
                )
            )
            await gate.wait_until_allocated(worker_names=["engine-00000-00000", "engine-00000-00001"])

            infos = manager.get_cell_infos(pool_ids=["engine"])

            assert infos["engine-00000"].alive is True
            assert infos["engine-00001"].alive is False

            gate.release.set()
            await asyncio.wait_for(task, timeout=5)

        assert [info.alive for info in manager.get_cell_infos(pool_ids=["engine"]).values()] == [True, True]

    async def test_a_resumed_cell_is_unpublished_again_until_its_new_ports_are_handed_out(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """A resumed cell hands out fresh ports, so having been addressed once must not vouch for it again."""
        manager = await _launch([_make_spec("engine", num_workers_per_cell=2)])
        await manager.stop_cells(["engine-00000"])
        gate = _AllocPortsGate(should_block=lambda actor: actor.worker_in_cell_index == 1)

        with pytest.MonkeyPatch.context() as patched:
            gate.install(patched)
            task = asyncio.create_task(manager.start_cells(["engine-00000"]))
            await gate.wait_until_allocated(worker_names=["engine-00000-00000"])

            assert manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].alive is False
            assert manager.get_addrs()["engine"][1] == {}

            gate.release.set()
            await asyncio.wait_for(task, timeout=5)

        assert manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].alive is True


class TestGpuPlacement:
    async def test_gpu_slots_expand_over_cells_and_workers(self, fake_ray_cluster: FakeRayCluster):
        """Each worker occupies its own contiguous slot span after its group's base offset."""
        recorder = _LaunchRecorder()
        spec = _make_spec(
            "engine",
            num_cells=2,
            num_workers_per_cell=2,
            num_gpus_per_worker=0.2,
            num_gpu_slots_per_worker=2,
            pg_name="rollout",
            pg_slot_offset=2,
            launch_command=recorder.command,
        )
        await _launch([spec], _make_pgs(num_slots=10, first_gpu_id=0))

        assert [
            recorder.context_of(cell_index=cell_index, worker_in_cell_index=worker_in_cell_index).gpu_ids
            for cell_index in range(2)
            for worker_in_cell_index in range(2)
        ] == [[2, 3], [4, 5], [6, 7], [8, 9]]

    async def test_gpu_ids_come_from_the_reordered_slot_mapping(self, fake_ray_cluster: FakeRayCluster):
        """A worker's gpu ids start at the node-local id its slot maps to, not at the slot index."""
        recorder = _LaunchRecorder()
        spec = _make_spec(
            "engine",
            num_workers_per_cell=2,
            num_gpus_per_worker=0.2,
            num_gpu_slots_per_worker=2,
            pg_name="rollout",
            launch_command=recorder.command,
        )
        await _launch([spec], _make_pgs(num_slots=8, first_gpu_id=4))

        assert recorder.context_of(cell_index=0, worker_in_cell_index=0).gpu_ids == [4, 5]
        assert recorder.context_of(cell_index=0, worker_in_cell_index=1).gpu_ids == [6, 7]

    async def test_a_text_engine_counts_up_onto_the_gpus_it_was_placed_on_when_visible_gpus_have_gaps(
        self, fake_ray_cluster: FakeRayCluster, monkeypatch
    ):
        """Ray names the GPUs of a node started under CUDA_VISIBLE_DEVICES=0,2,4,6 by those ids."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,2,4,6")
        fake_ray_cluster.resolves_local_gpu_ids = True
        recorder = _LaunchRecorder()
        spec = _make_spec(
            "engine",
            num_gpus_per_worker=0.2,
            num_gpu_slots_per_worker=2,
            pg_name="rollout",
            launch_command=recorder.command,
        )
        await _launch([spec], _make_pgs(gpu_ids=[0, 2, 4, 6], node_ips=["a"] * 4))

        local = recorder.context_of(cell_index=0, worker_in_cell_index=0).local_gpu_ids
        sglang_gpus = [[0, 2, 4, 6][gpu] for gpu in range(local[0], local[0] + 2)]
        assert sglang_gpus == [0, 2]

    async def test_a_worker_gets_exactly_the_gpus_its_slots_hold_gaps_included(
        self, fake_ray_cluster: FakeRayCluster, monkeypatch
    ):
        """A diffusion engine pins the GPUs it is given, so a gap in its slots must reach it as a gap."""
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        fake_ray_cluster.resolves_local_gpu_ids = True
        recorder = _LaunchRecorder()
        spec = _make_spec(
            "engine",
            num_cells=2,
            num_gpus_per_worker=0.2,
            num_gpu_slots_per_worker=2,
            pg_name="rollout",
            launch_command=recorder.command,
        )
        await _launch([spec], _make_pgs(gpu_ids=[0, 2, 3, 5], node_ips=["a"] * 4))

        assert [recorder.context_of(cell_index=c, worker_in_cell_index=0).local_gpu_ids for c in range(2)] == [
            [0, 2],
            [3, 5],
        ]
        assert [call.kwargs["gpu_ids"] for call in fake_ray_cluster.calls_of("run")] == [[0, 2], [3, 5]]

    @pytest.mark.parametrize(
        ("gpu_ids", "node_ips", "first_slot"),
        [
            pytest.param(
                [*range(8), *range(8)], ["a"] * 8 + ["b"] * 8, 7, id="last_gpu_of_one_node_first_of_the_next"
            ),
            pytest.param([*range(4), *range(4, 8)], ["a"] * 4 + ["b"] * 4, 3, id="consecutive_ids_on_two_nodes"),
        ],
    )
    async def test_a_worker_whose_slots_span_two_nodes_is_refused(
        self, fake_ray_cluster: FakeRayCluster, gpu_ids, node_ips, first_slot
    ):
        """A worker runs on its first slot's node, where the other node's GPU ids name GPUs it does not hold."""
        spec = _make_spec(
            "engine", num_gpus_per_worker=0.2, num_gpu_slots_per_worker=2, pg_name="rollout", pg_slot_offset=first_slot
        )

        with pytest.raises(ValueError, match=r"GPUs \[\d+, \d+\] on nodes \['a', 'b'\]"):
            await _launch([spec], _make_pgs(gpu_ids=gpu_ids, node_ips=node_ips))

    async def test_a_worker_whose_placed_gpus_its_command_cannot_address_is_never_launched(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """Only this launcher knows the GPUs a worker really holds, so it asks the spec before building the command."""
        recorder = _LaunchRecorder()
        checked: list[list[int]] = []

        def refuse(ctx: LaunchCommandContext) -> None:
            checked.append(ctx.local_gpu_ids)
            raise ValueError("cannot address these GPUs")

        spec = _make_spec(
            "engine",
            num_gpus_per_worker=0.2,
            num_gpu_slots_per_worker=2,
            pg_name="rollout",
            launch_command=recorder.command,
            gpu_check=refuse,
        )
        with pytest.raises(ValueError, match="cannot address these GPUs"):
            await _launch([spec], _make_pgs(num_slots=2))

        assert checked == [[0, 1]] and recorder.contexts == []
        assert fake_ray_cluster.calls_of("run") == []

    async def test_local_gpu_ids_are_resolved_by_the_worker_itself_before_its_command_is_built(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """The manager has no visibility mask of its own, so only the worker can turn its ids into local ones."""
        recorder = _LaunchRecorder()
        spec = _make_spec(
            "engine",
            num_workers_per_cell=2,
            num_gpus_per_worker=0.2,
            num_gpu_slots_per_worker=2,
            pg_name="rollout",
            launch_command=recorder.command,
        )
        await _launch([spec], _make_pgs(num_slots=8, first_gpu_id=4))

        assert [call.kwargs["gpu_ids"] for call in fake_ray_cluster.calls_of("_to_local_gpu_ids")] == [[4, 5], [6, 7]]
        assert recorder.context_of(cell_index=0, worker_in_cell_index=0).local_gpu_ids == [0, 1]
        assert recorder.context_of(cell_index=0, worker_in_cell_index=1).local_gpu_ids == [0, 1]
        assert fake_ray_cluster.last_event_index("_to_local_gpu_ids") < fake_ray_cluster.first_event_index("run")

    async def test_each_worker_is_asked_about_its_own_gpu_ids(self, fake_ray_cluster: FakeRayCluster):
        """Probing one worker on behalf of the whole cell would describe every engine with that worker's mask."""
        spec = _make_spec(
            "engine",
            num_workers_per_cell=2,
            num_gpus_per_worker=0.2,
            num_gpu_slots_per_worker=2,
            pg_name="rollout",
        )
        await _launch([spec], _make_pgs(num_slots=8, first_gpu_id=4))

        asked = {call.handle.index: call.kwargs["gpu_ids"] for call in fake_ray_cluster.calls_of("_to_local_gpu_ids")}
        assert asked == {0: [4, 5], 1: [6, 7]}

    async def test_each_command_is_told_the_physical_gpus_it_runs_on(self, fake_ray_cluster: FakeRayCluster):
        """Engines do not see their GPUs through CUDA_VISIBLE_DEVICES, so only the manager can say which they hold."""
        spec = _make_spec(
            "engine",
            num_workers_per_cell=2,
            num_gpus_per_worker=0.2,
            num_gpu_slots_per_worker=2,
            pg_name="rollout",
        )
        await _launch([spec], _make_pgs(num_slots=8, first_gpu_id=4))

        told = {call.handle.index: call.kwargs["gpu_ids"] for call in fake_ray_cluster.calls_of("run")}
        assert told == {0: [4, 5], 1: [6, 7]}

    async def test_a_worker_that_owns_no_gpu_is_launched_with_an_empty_local_gpu_id_list(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """A gpu-less worker is probed like any other, and its command still has to receive a list."""
        recorder = _LaunchRecorder()
        spec = _make_spec("router", launch_command=recorder.command)
        await _launch([spec])

        assert [call.kwargs["gpu_ids"] for call in fake_ray_cluster.calls_of("_to_local_gpu_ids")] == [[]]
        assert recorder.context_of(cell_index=0, worker_in_cell_index=0).local_gpu_ids == []

    async def test_a_pg_worker_is_scheduled_on_the_bundle_its_slot_maps_to(self, fake_ray_cluster: FakeRayCluster):
        """The actor is placed on the reordered bundle of its slot, not on the raw slot index."""
        pgs = _make_pgs(num_slots=8)
        spec = _make_spec(
            "engine",
            num_workers_per_cell=2,
            num_gpus_per_worker=0.2,
            num_gpu_slots_per_worker=1,
            pg_name="rollout",
            pg_slot_offset=3,
        )
        await _launch([spec], pgs)

        strategies = [handle.options["scheduling_strategy"] for handle in fake_ray_cluster.handles]
        assert [strategy.placement_group_bundle_index for strategy in strategies] == [
            pgs["rollout"].pg_reordered_bundle_indices[3],
            pgs["rollout"].pg_reordered_bundle_indices[4],
        ]
        assert all(strategy.placement_group == "fake-pg" for strategy in strategies)
        assert all(handle.options["num_gpus"] == 0.2 for handle in fake_ray_cluster.handles)

    async def test_a_worker_without_a_pg_asks_for_no_placement(self, fake_ray_cluster: FakeRayCluster):
        """Specs that do not own gpus are scheduled anywhere and get no gpu ids."""
        recorder = _LaunchRecorder()
        await _launch([_make_spec("router", launch_command=recorder.command)])

        assert "scheduling_strategy" not in fake_ray_cluster.handles[0].options
        assert fake_ray_cluster.handles[0].options["num_gpus"] == 0
        assert recorder.context_of(cell_index=0, worker_in_cell_index=0).gpu_ids == []


class TestPgActorResources:
    async def test_the_gpu_request_comes_from_the_spec(self, fake_ray_cluster: FakeRayCluster):
        """A spec that declares a gpu fraction gets exactly that, so co-located engines still fit."""
        await _launch([_make_spec("engine", num_gpus_per_worker=0.2)])

        assert fake_ray_cluster.handles[0].options["num_gpus"] == 0.2

    async def test_pg_workers_capture_their_child_tasks_in_the_group(self, fake_ray_cluster: FakeRayCluster):
        """Child tasks must stay inside the placement group, or they escape the reserved gpus."""
        spec = _make_spec(
            "engine",
            num_gpus_per_worker=0.2,
            num_gpu_slots_per_worker=1,
            pg_name="rollout",
        )
        await _launch([spec], _make_pgs())

        assert fake_ray_cluster.handles[0].options["scheduling_strategy"].placement_group_capture_child_tasks is True

    @pytest.mark.parametrize(("resource", "expected_num_gpus"), [("TPU", 0), ("GPU", 0.2)])
    async def test_non_gpu_pg_omits_actor_gpu_request(
        self, fake_ray_cluster: FakeRayCluster, resource: str, expected_num_gpus: float
    ):
        """Non-GPU placement groups schedule actors with num_gpus=0, while GPU placement groups keep num_gpus."""
        pg_handle = f"pg-{resource.lower()}"
        pgs = {
            "rollout": PlacementGroupInfo(
                pg=pg_handle,
                pg_reordered_bundle_indices=[0] * 4 + [1] * 4,
                pg_reordered_gpu_ids=[0, 1, 2, 3, 0, 1, 2, 3],
                resource=resource,
            )
        }
        spec = _make_spec(
            "engine",
            num_cells=2,
            num_workers_per_cell=1,
            num_gpus_per_worker=0.2,
            num_gpu_slots_per_worker=4,
            pg_name="rollout",
        )
        await _launch([spec], pgs)

        assert [handle.options["num_gpus"] for handle in fake_ray_cluster.handles] == [expected_num_gpus] * 2
        assert all("resources" not in handle.options for handle in fake_ray_cluster.handles)
        strategies = [handle.options["scheduling_strategy"] for handle in fake_ray_cluster.handles]
        assert [s.placement_group for s in strategies] == [pg_handle, pg_handle]
        assert [s.placement_group_bundle_index for s in strategies] == [0, 1]

    async def test_non_gpu_pg_places_multiple_trainer_workers_on_one_slice_bundle(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """Multiple trainer ranks sharing one whole-slice TPU bundle get num_gpus=0 and distinct local device IDs."""
        recorder = _LaunchRecorder()
        pgs = {
            "actor": PlacementGroupInfo(
                pg="pg-tpu",
                pg_reordered_bundle_indices=[0, 0, 0, 0],
                pg_reordered_gpu_ids=[0, 1, 2, 3],
                resource="TPU",
            )
        }
        spec = _make_spec(
            "trainer",
            num_cells=1,
            num_workers_per_cell=4,
            num_gpus_per_worker=1,
            num_gpu_slots_per_worker=1,
            pg_name="actor",
            launch_command=recorder.command,
        )
        await _launch([spec], pgs)

        assert [handle.options["num_gpus"] for handle in fake_ray_cluster.handles] == [0, 0, 0, 0]
        assert all("resources" not in handle.options for handle in fake_ray_cluster.handles)
        assert [
            handle.options["scheduling_strategy"].placement_group_bundle_index for handle in fake_ray_cluster.handles
        ] == [0, 0, 0, 0]
        assert [recorder.context_of(cell_index=0, worker_in_cell_index=i).gpu_ids for i in range(4)] == [
            [0],
            [1],
            [2],
            [3],
        ]


class TestPgFailureModes:
    async def test_a_spec_pointing_at_an_unknown_placement_group_fails(self, fake_ray_cluster: FakeRayCluster):
        """Mistyping the placement group name must fail instead of silently ignoring placement."""
        spec = _make_spec("engine", num_gpus_per_worker=0.2, num_gpu_slots_per_worker=1, pg_name="typo")

        with pytest.raises(KeyError):
            await _launch([spec], _make_pgs())

        assert fake_ray_cluster.calls_of("run") == []


class TestCellLifecycle:
    async def test_a_cell_launches_its_workers_only_once(self, fake_ray_cluster: FakeRayCluster):
        """Launching an already-populated cell again would orphan the first generation of actors."""
        manager = await _launch([_make_spec("engine", num_workers_per_cell=2)])
        cell = manager._pools["engine"].cells[0]

        with pytest.raises(AssertionError):
            await cell.launch_actors()

        assert len(fake_ray_cluster.handles) == 2

    async def test_the_stages_of_a_cell_fan_out_to_every_worker(self, fake_ray_cluster: FakeRayCluster):
        """Each stage covers all workers of the cell, so no rank is left half-configured."""
        manager = await _launch([_make_spec("engine", num_workers_per_cell=3)])

        assert len(fake_ray_cluster.calls_of("_get_node_ip")) == 3
        assert len(fake_ray_cluster.calls_of("run")) == 3
        assert len(manager._pools["engine"].cells[0].actors) == 3


class TestCellStop:
    async def test_shutting_down_the_manager_stops_every_cell_it_owns(self, fake_ray_cluster: FakeRayCluster):
        """A finished run releases its own workers without selecting unrelated host processes by name."""
        manager = await _launch([_make_spec("engine", num_cells=2), _make_spec("router")])

        await manager.shutdown()

        assert fake_ray_cluster.events.count(EVENT_KILL) == 3
        assert not any(info.alive for info in manager.get_cell_infos(pool_ids=["engine", "router"]).values())

    async def test_stopping_a_cell_shuts_down_and_kills_every_worker(self, fake_ray_cluster: FakeRayCluster):
        """A stopped cell releases all of its workers, not just the first one."""
        manager = await _launch([_make_spec("engine", num_workers_per_cell=2)])
        cell = manager._pools["engine"].cells[0]

        await cell.stop()

        assert [call.method for call in fake_ray_cluster.calls if call.method == "shutdown"] == ["shutdown"] * 2
        assert fake_ray_cluster.events.count(EVENT_KILL) == 2
        assert all(handle.killed for handle in fake_ray_cluster.handles)
        assert cell.actors is None

    async def test_stopping_one_cell_leaves_the_others_running(self, fake_ray_cluster: FakeRayCluster):
        """Stopping a cell must not touch the workers of its siblings."""
        manager = await _launch([_make_spec("engine", num_cells=2)])

        await manager._pools["engine"].cells[0].stop()

        assert [handle.killed for handle in fake_ray_cluster.handles] == [True, False]
        assert manager._pools["engine"].cells[1].actors is not None

    async def test_a_worker_that_cannot_shut_down_gracefully_is_still_killed(self, fake_ray_cluster: FakeRayCluster):
        """A hung or broken worker is exactly the one that must be force-killed."""
        manager = await _launch([_make_spec("engine")])
        cell = manager._pools["engine"].cells[0]
        fake_ray_cluster.handles[0].failing_methods["shutdown"] = RuntimeError("shutdown timed out")

        await cell.stop()

        assert fake_ray_cluster.events.count(EVENT_KILL) == 1
        assert cell.actors is None

    async def test_a_failing_kill_does_not_abort_the_teardown_of_other_workers(self, fake_ray_cluster: FakeRayCluster):
        """One worker ray cannot kill must not stop the cell from tearing the rest down."""
        manager = await _launch([_make_spec("engine", num_workers_per_cell=2)])
        cell = manager._pools["engine"].cells[0]
        fake_ray_cluster.kill_error = RuntimeError("kill failed")

        await cell.stop()

        assert fake_ray_cluster.events.count(EVENT_KILL) == 2
        assert cell.actors is None


@contextmanager
def _capture_worker_manager_logs(level: int = logging.INFO) -> Iterator[list[str]]:
    """Attach a handler directly to the worker manager's loggers after ``_launch``.

    ``RayWorkerManager.__init__`` calls ``configure_logger`` -> ``logging.basicConfig(force=True)``,
    which removes pytest's ``caplog`` handler from the root logger.
    """
    messages: list[str] = []

    class _Recorder(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    handler = _Recorder(level=level)
    # the bookkeeping logs through its module's logger, the Ray runtime's kills through the Ray module's
    loggers = {worker_manager_core.logger, ray_worker_manager.logger}
    previous_levels = {logger: logger.level for logger in loggers}
    for logger in loggers:
        logger.addHandler(handler)
        logger.setLevel(level)
    try:
        yield messages
    finally:
        for logger, previous_level in previous_levels.items():
            logger.removeHandler(handler)
            logger.setLevel(previous_level)


class TestStopDetails:
    async def test_each_worker_is_asked_to_shut_down_before_it_is_killed(self, fake_ray_cluster: FakeRayCluster):
        """Graceful shutdown first gives the subprocess a chance to exit cleanly."""
        manager = await _launch([_make_spec("engine")])

        await manager._pools["engine"].cells[0].stop()

        assert fake_ray_cluster.events[-2:] == ["shutdown", EVENT_KILL]

    async def test_graceful_shutdown_is_bounded_by_a_timeout(self, fake_ray_cluster: FakeRayCluster):
        """A hung worker must not block teardown forever."""
        manager = await _launch([_make_spec("engine")])
        fake_ray_cluster.handles[0].hanging_methods["shutdown"] = 3600

        with patch.object(worker_manager_core, "_SHUTDOWN_TIMEOUT", 0.01):
            await manager._pools["engine"].cells[0].stop()

        assert fake_ray_cluster.events.count(EVENT_KILL) == 1

    async def test_shutdown_leaves_the_managers_event_loop_free(self, fake_ray_cluster: FakeRayCluster):
        """A slow shutdown must not block the manager loop, which still has to answer cell polls meanwhile."""
        manager = await _launch([_make_spec("engine")])
        fake_ray_cluster.handles[0].hanging_methods["shutdown"] = 0.05
        polls: int = 0

        async def poll_cells() -> None:
            nonlocal polls
            while True:
                assert "engine-00000" in manager.get_cell_infos(pool_ids=["engine"])
                polls += 1
                await asyncio.sleep(0)

        stop_task = asyncio.create_task(manager._pools["engine"].cells[0].stop())
        poll_task = asyncio.create_task(poll_cells())
        await stop_task
        polls_during_stop: int = polls
        poll_task.cancel()
        await asyncio.gather(poll_task, return_exceptions=True)

        assert polls_during_stop > 20

    async def test_a_hung_shutdown_does_not_delay_killing_peer_workers(self, fake_ray_cluster: FakeRayCluster):
        """One rank ignoring shutdown must not keep its peers holding gpus for the whole grace period."""
        manager = await _launch([_make_spec("engine", num_workers_per_cell=2)])
        fake_ray_cluster.handles[0].hanging_methods["shutdown"] = 3600

        with patch.object(worker_manager_core, "_SHUTDOWN_TIMEOUT", 0.5):
            stop_task = asyncio.create_task(manager._pools["engine"].cells[0].stop())
            await asyncio.sleep(0.05)
            assert fake_ray_cluster.handles[1].killed
            assert not stop_task.done()
            await asyncio.wait_for(stop_task, timeout=5)

        assert fake_ray_cluster.events.count(EVENT_KILL) == 2

    async def test_at_the_run_end_a_worker_ends_its_run_observers_before_it_is_killed(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """A worker killed first loses what its observers still buffer, such as the run's last eval."""
        manager = await _launch([_make_spec("engine")], report_process_ends=True)

        await manager.shutdown()

        assert fake_ray_cluster.events[-3:] == ["shutdown", "report_process_end", EVENT_KILL]
        assert callable(getattr(fake_ray_cluster.handles[0].actor_class, "report_process_end", None))

    async def test_a_worker_whose_observers_do_not_end_is_killed_after_the_timeout(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """A hung observer must not keep the worker, and the GPUs it holds, from being released."""
        manager = await _launch([_make_spec("engine")], report_process_ends=True)
        fake_ray_cluster.handles[0].hanging_methods["report_process_end"] = 3600

        with patch.object(observers, "END_PROCESS_TIMEOUT_S", 0.01):
            await manager.shutdown()

        assert fake_ray_cluster.events.count(EVENT_KILL) == 1

    async def test_a_run_whose_observers_ignore_process_ends_kills_its_workers_without_asking_them(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """Asking a worker stuck in a collective can cost its stop the whole timeout, wasted when no observer takes process ends."""
        manager = await _launch([_make_spec("engine")])

        await manager.shutdown()

        assert fake_ray_cluster.calls_of("report_process_end") == []
        assert fake_ray_cluster.events.count(EVENT_KILL) == 1

    async def test_fault_tolerance_kills_workers_without_asking_them(self, fake_ray_cluster: FakeRayCluster):
        """Its stops hold the membership lock, so asking a worker stuck beside a dead peer would block recovery for the whole timeout."""
        manager = await _launch([_make_spec("engine", num_cells=2, num_workers_per_cell=2)], report_process_ends=True)
        lost = manager._pools["engine"].cells[1].actors[1].process.native_handle
        lost.failing_methods[READINESS_METHOD] = ray.exceptions.RayActorError()

        await manager.stop_cells(["engine-00000"])
        await manager._pools["engine"].cells[1]._scan_liveness_once()

        assert fake_ray_cluster.calls_of("report_process_end") == []
        assert fake_ray_cluster.events.count(EVENT_KILL) == 4

    async def test_a_cell_that_fails_to_start_is_killed_without_asking_its_workers(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """Its rollback holds the membership lock like any mid-run stop, so it must not wait on a worker either."""
        fake_ray_cluster.method_errors["_get_node_ip"] = RuntimeError("node gone")

        with pytest.raises(RuntimeError, match="node gone"):
            await _launch([_make_spec("engine")], report_process_ends=True)

        assert fake_ray_cluster.calls_of("report_process_end") == []
        assert fake_ray_cluster.events.count(EVENT_KILL) == 1

    async def test_all_workers_are_killed_even_when_one_shutdown_hangs(self, fake_ray_cluster: FakeRayCluster):
        """One broken worker must not save its peers from teardown."""
        manager = await _launch([_make_spec("engine", num_workers_per_cell=3)])
        fake_ray_cluster.handles[1].failing_methods["shutdown"] = TimeoutError("hung")

        await manager._pools["engine"].cells[0].stop()

        assert fake_ray_cluster.events.count(EVENT_KILL) == 3
        assert all(handle.killed for handle in fake_ray_cluster.handles)

    async def test_shutdown_logs_worker_name_without_calling_repr(
        self,
        fake_ray_cluster: FakeRayCluster,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Shutdown logs must format ``self.name`` rather than recursively dumping dataclass ``repr(self)``."""
        manager = await _launch([_make_spec("engine")], report_process_ends=True)
        fake_ray_cluster.handles[0].failing_methods["shutdown"] = RuntimeError("shutdown boom")
        fake_ray_cluster.handles[0].failing_methods["report_process_end"] = RuntimeError("observer boom")

        def _forbid_repr(self: object) -> str:
            raise AssertionError("repr(self) must not be called during shutdown logging")

        monkeypatch.setattr(_BaseActorManager, "__repr__", _forbid_repr)
        monkeypatch.setattr(_CommandActorManager, "__repr__", _forbid_repr)

        with _capture_worker_manager_logs(logging.INFO) as messages:
            await manager.shutdown()

        assert "Graceful shutdown of engine-00000-00000 failed (shutdown boom)" in messages
        expected_observer_log = (
            "Reporting the end of engine-00000-00000 to its run observers failed "
            "(RuntimeError('observer boom')); killing it anyway"
        )
        assert expected_observer_log in messages
        assert "Killed actor engine-00000-00000" in messages

    async def test_failed_kill_logs_worker_name_without_calling_repr(
        self,
        fake_ray_cluster: FakeRayCluster,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A failing ``ray.kill`` logs ``self.name`` and the exception without calling ``repr(self)``."""
        manager = await _launch([_make_spec("engine")])

        def _forbid_repr(self: object) -> str:
            raise AssertionError("repr(self) must not be called during shutdown logging")

        def _failing_kill(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("kill boom")

        monkeypatch.setattr(_BaseActorManager, "__repr__", _forbid_repr)
        monkeypatch.setattr(_CommandActorManager, "__repr__", _forbid_repr)
        monkeypatch.setattr(ray_worker_manager.ray, "kill", _failing_kill)

        with _capture_worker_manager_logs(logging.WARNING) as messages:
            await manager._pools["engine"].cells[0].stop()

        assert "Failed to kill actor engine-00000-00000 (kill boom)" in messages


class TestGetWorkerInfos:
    async def test_a_worker_still_being_given_its_ports_is_described_as_holding_none(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """A description is taken of whatever exists at the time, and a cell mid-start is part of that;
        it has to render as a worker holding no endpoints rather than fail the whole description."""
        manager = await _launch([_make_spec("engine", num_workers_per_cell=2)])
        manager._find_actor("engine-00000-00001").self_addrs = None

        infos = manager.get_worker_infos("engine-00000")

        assert [info.name for info in infos] == ["engine-00000-00000", "engine-00000-00001"]
        assert infos[1].self_addrs == {}
        assert manager.get_addrs()["engine"][1] == {}

    async def test_describes_every_worker_of_only_the_requested_cell(self, fake_ray_cluster: FakeRayCluster):
        """A consumer asking about one cell gets that cell's workers, in rank order, fully described."""
        spec = _make_spec(
            "engine",
            num_cells=2,
            num_workers_per_cell=2,
            num_gpus_per_worker=0.2,
            num_gpu_slots_per_worker=2,
            pg_name="rollout",
        )
        manager = await _launch([spec], _make_pgs(num_slots=8))

        infos = manager.get_worker_infos("engine-00001")

        assert [info.name for info in infos] == ["engine-00001-00000", "engine-00001-00001"]
        assert [info.generation for info in infos] == [1, 1]
        assert [info.gpu_ids for info in infos] == [[4, 5], [6, 7]]
        assert [info.self_addrs for info in infos] == manager.get_addrs()["engine"][2:]
        assert [
            manager.get_actor_handle(info.name, expected_generation=info.generation) for info in infos
        ] == fake_ray_cluster.handles[2:]

    async def test_a_stopped_cell_reports_no_workers_instead_of_raising(self, fake_ray_cluster: FakeRayCluster):
        """A cell stopped between snapshot and round-trip must report an empty worker list, not crash."""
        manager = await _launch([_make_spec("engine")])
        await manager.stop_cells(["engine-00000"])

        infos = manager.get_worker_infos("engine-00000")

        assert infos == []


class TestGetActorHandle:
    async def test_a_cell_restarted_after_its_info_was_read_refuses_the_new_generation_handle(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """A stale worker description must not resolve to the replacement generation's actor."""
        manager = await _launch([_make_spec("engine")])
        cell_id = next(iter(manager.get_cell_infos(pool_ids=["engine"])))
        worker_info = manager.get_worker_infos(cell_id)[0]

        await manager.stop_cells([cell_id])
        await manager.start_cells([cell_id])

        with pytest.raises(AssertionError, match="is now generation 2, not the 1 it was described as"):
            manager.get_actor_handle(worker_info.name, expected_generation=worker_info.generation)


class TestGetWorkerInfosErrors:
    async def test_an_unknown_pool_is_reported_instead_of_guessed(self, fake_ray_cluster: FakeRayCluster):
        """Asking about a spec the manager never launched must fail loudly."""
        manager = await _launch([_make_spec("engine")])

        with pytest.raises(AssertionError):
            manager.get_worker_infos("router-00000")

    async def test_a_cell_index_beyond_the_group_is_reported(self, fake_ray_cluster: FakeRayCluster):
        """Asking about a cell that does not exist must fail rather than return another cell."""
        manager = await _launch([_make_spec("engine", num_cells=2)])

        with pytest.raises(AssertionError):
            manager.get_worker_infos("engine-00002")


class TestGetCellInfos:
    async def test_only_the_asked_for_specs_are_reported(self, fake_ray_cluster: FakeRayCluster):
        """The controller owns engines only; reconciling a router would try to serve from it."""
        manager = await _launch([_make_spec("engine", num_cells=2), _make_spec("router")])

        infos = manager.get_cell_infos(pool_ids=["engine"])

        assert sorted(infos) == ["engine-00000", "engine-00001"]

    async def test_every_info_carries_the_spec_it_came_from(self, fake_ray_cluster: FakeRayCluster):
        """The spec name is what makes a cell's role explicit instead of sniffed from its meta."""
        manager = await _launch([_make_spec("engine")])

        assert manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].pool_id == "engine"

    async def test_an_unknown_pool_is_reported_instead_of_silently_empty(self, fake_ray_cluster: FakeRayCluster):
        """A renamed spec would otherwise make every consumer see zero cells and blame something else."""
        manager = await _launch([_make_spec("engine")])

        with pytest.raises(AssertionError):
            manager.get_cell_infos(pool_ids=["engine", "router"])

    async def test_asking_for_nothing_reports_nothing(self, fake_ray_cluster: FakeRayCluster):
        """A run with no engines of its own must not fall back to seeing everyone else's."""
        manager = await _launch([_make_spec("engine")])

        assert manager.get_cell_infos(pool_ids=[]) == {}

    async def test_every_info_says_whether_its_cell_still_has_a_process(self, fake_ray_cluster: FakeRayCluster):
        """A suspended cell must stay listed, or nothing could ever ask for it to be resumed."""
        manager = await _launch([_make_spec("engine")])

        assert manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].alive

    async def test_each_cell_meta_is_computed_from_its_own_cell_index(self, fake_ray_cluster: FakeRayCluster):
        """Meta carries per-cell placement facts, so a shared index would mislabel every cell but one."""
        spec = _make_spec("engine", num_cells=3).model_copy(
            update={"partial_static_meta": StaticMeta(gpu_offset_base=0, gpu_offset_stride_per_cell=2)}
        )
        manager = await _launch([spec])

        infos = manager.get_cell_infos(pool_ids=["engine"])

        assert [infos[compute_cell_id(pool_id="engine", cell_index=cell_index)].meta for cell_index in range(3)] == [
            {"gpu_offset": 0},
            {"gpu_offset": 2},
            {"gpu_offset": 4},
        ]


class TestStartAndStopCells:
    async def test_stopping_by_id_releases_only_the_named_cell(self, fake_ray_cluster: FakeRayCluster):
        """Suspending one engine must leave its siblings serving."""
        manager = await _launch([_make_spec("engine", num_cells=2)])

        await manager.stop_cells(["engine-00000"])

        infos = manager.get_cell_infos(pool_ids=["engine"])
        assert not infos["engine-00000"].alive
        assert infos["engine-00001"].alive
        assert [handle.killed for handle in fake_ray_cluster.handles] == [True, False]

    async def test_a_stopped_cell_comes_back_on_start(self, fake_ray_cluster: FakeRayCluster):
        """Resume is a fresh launch of the same cell, so the cell reappears to the reconciler."""
        manager = await _launch([_make_spec("engine", num_cells=2)])
        await manager.stop_cells(["engine-00000"])

        await manager.start_cells(["engine-00000"])

        assert all(info.alive for info in manager.get_cell_infos(pool_ids=["engine"]).values())

    async def test_a_restarted_cell_reports_a_new_workers_hash(self, fake_ray_cluster: FakeRayCluster):
        """The hash is what tells the trainer to rebuild its connection to the new process."""
        manager = await _launch([_make_spec("engine")])
        before = manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].workers_hash

        await manager.stop_cells(["engine-00000"])
        await manager.start_cells(["engine-00000"])

        assert manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].workers_hash != before

    async def test_a_restarted_cell_runs_its_command_again(self, fake_ray_cluster: FakeRayCluster):
        """Resume must relaunch the subprocess, not merely re-register the old actors."""
        manager = await _launch([_make_spec("engine")])

        await manager.stop_cells(["engine-00000"])
        await manager.start_cells(["engine-00000"])

        assert len(fake_ray_cluster.calls_of("run")) == 2

    async def test_starting_a_running_cell_leaves_it_alone(self, fake_ray_cluster: FakeRayCluster):
        """Relaunching a live cell would orphan its current actors, so a repeated resume is a no-op."""
        manager = await _launch([_make_spec("engine")])
        handles_before = list(fake_ray_cluster.handles)

        await manager.start_cells(["engine-00000"])

        assert fake_ray_cluster.handles == handles_before

    async def test_duplicate_cell_ids_in_one_stop_release_the_workers_once(self, fake_ray_cluster: FakeRayCluster):
        manager = await _launch([_make_spec("engine")])

        await manager.stop_cells(["engine-00000", "engine-00000"])

        assert fake_ray_cluster.events.count(EVENT_KILL) == 1
        assert not manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].alive

    async def test_stopping_an_already_stopped_cell_is_a_noop(self, fake_ray_cluster: FakeRayCluster):
        """Heal loops retry, so a redundant suspend must not blow up on missing actors."""
        manager = await _launch([_make_spec("engine")])
        await manager.stop_cells(["engine-00000"])

        await manager.stop_cells(["engine-00000"])

        assert fake_ray_cluster.events.count(EVENT_KILL) == 1

    async def test_starting_an_already_running_cell_is_a_noop(self, fake_ray_cluster: FakeRayCluster):
        """A repeated resume must not relaunch a live cell, nor fail the request that asked for it."""
        manager = await _launch([_make_spec("engine")])
        created_before = fake_ray_cluster.events.count(EVENT_CREATE)

        await manager.start_cells(["engine-00000"])

        assert fake_ray_cluster.events.count(EVENT_CREATE) == created_before
        assert manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].alive

    async def test_a_cell_whose_actor_is_already_dead_still_stops(self, fake_ray_cluster: FakeRayCluster):
        """Suspend is step one of healing a crashed cell, so a dead actor is the normal case."""
        manager = await _launch([_make_spec("engine")])
        fake_ray_cluster.handles[0].failing_methods["shutdown"] = RuntimeError("actor died")

        await manager.stop_cells(["engine-00000"])

        assert not manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].alive

    async def test_several_cells_are_stopped_together(self, fake_ray_cluster: FakeRayCluster):
        """A multi-cell suspend is one request, not a caller-side loop."""
        manager = await _launch([_make_spec("engine", num_cells=3)])

        await manager.stop_cells(["engine-00000", "engine-00002"])

        assert not any(manager.get_cell_infos(pool_ids=["engine"])[c].alive for c in ["engine-00000", "engine-00002"])

    async def test_a_cell_is_not_reported_alive_until_every_worker_has_its_ports(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """An observer builds cells out of this report, so a worker it could not address must not appear in one."""
        manager = await _launch([_make_spec("engine", num_workers_per_cell=2)])
        actors = manager._pools["engine"].cells[0].actors

        assert manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].alive

        actors[1].self_addrs = None

        assert not manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].alive

    async def test_a_half_started_cell_is_withheld_without_withholding_its_healthy_siblings(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """An observer must still reconcile the rest of the round, which one unaddressable worker used to abort."""
        manager = await _launch([_make_spec("engine", num_cells=2, num_workers_per_cell=2)])
        manager._pools["engine"].cells[1].actors[0].self_addrs = None

        alive_cell_ids = [
            cell_id for cell_id, info in manager.get_cell_infos(pool_ids=["engine"]).items() if info.alive
        ]

        assert alive_cell_ids == ["engine-00000"]
        for info in manager.get_worker_infos("engine-00000"):
            assert "primary" in info.self_addrs, f"{info.name} is reported alive but describes no ports"

    async def test_an_unknown_cell_id_fails_loudly(self, fake_ray_cluster: FakeRayCluster):
        """A typo'd cell id must not silently suspend nothing."""
        manager = await _launch([_make_spec("engine")])

        with pytest.raises(AssertionError):
            await manager.stop_cells(["engine-00007"])

    async def test_starting_an_unknown_cell_id_fails_loudly(self, fake_ray_cluster: FakeRayCluster):
        """A typo'd cell id must not silently start nothing while the caller believes it resumed."""
        manager = await _launch([_make_spec("engine")])

        with pytest.raises(AssertionError):
            await manager.start_cells(["engine-00007"])

    async def test_a_cell_that_fails_while_allocating_ports_is_rolled_back_and_can_be_retried(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """A resume dying mid-setup must leave the cell stopped, else every later resume is skipped as a no-op."""
        manager = await _launch([_make_spec("engine")])
        await manager.stop_cells(["engine-00000"])
        fake_ray_cluster.method_errors["_get_node_ip"] = RuntimeError("node gone")

        with pytest.raises(RuntimeError, match="node gone"):
            await manager.start_cells(["engine-00000"])

        assert not manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].alive
        assert fake_ray_cluster.handles[-1].killed

        del fake_ray_cluster.method_errors["_get_node_ip"]
        await manager.start_cells(["engine-00000"])

        assert manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].alive
        assert len(fake_ray_cluster.calls_of("run")) == 2

    async def test_a_cell_that_fails_its_post_setup_is_rolled_back(self, fake_ray_cluster: FakeRayCluster):
        """Failing after the actors exist must still release them, or the cell stays alive but never serves."""
        command_fails = False

        def launch_command(ctx: LaunchCommandContext) -> str:
            if command_fails:
                raise RuntimeError("cannot render command")
            return "sleep 600"

        manager = await _launch([_make_spec("engine", launch_command=launch_command)])
        await manager.stop_cells(["engine-00000"])
        command_fails = True

        with pytest.raises(RuntimeError, match="cannot render command"):
            await manager.start_cells(["engine-00000"])

        assert not manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].alive
        assert fake_ray_cluster.handles[-1].killed

    async def test_a_failed_start_leaves_the_running_cells_alone(self, fake_ray_cluster: FakeRayCluster):
        """Rollback must be scoped to the cell that failed, not to the siblings that are already serving."""
        manager = await _launch([_make_spec("engine", num_cells=2)])
        await manager.stop_cells(["engine-00000"])
        fake_ray_cluster.method_errors["_get_node_ip"] = RuntimeError("node gone")

        with pytest.raises(RuntimeError, match="node gone"):
            await manager.start_cells(["engine-00000"])

        infos = manager.get_cell_infos(pool_ids=["engine"])
        assert not infos["engine-00000"].alive
        assert infos["engine-00001"].alive

    async def test_a_restarted_cell_allocates_ports_and_addrs_again(self, fake_ray_cluster: FakeRayCluster):
        """The new process needs its own addresses; a stale addr book would point at the dead one."""
        manager = await _launch([_make_spec("engine")])

        await manager.stop_cells(["engine-00000"])
        await manager.start_cells(["engine-00000"])

        assert manager.get_worker_addrs("engine-00000-00000")["primary"] is not None
        assert len(fake_ray_cluster.calls_of("_get_node_ip")) == 2

    async def test_start_runs_every_phase_before_the_next_one(self, fake_ray_cluster: FakeRayCluster):
        """A worker must be addressable before any worker of the cell is handed its command."""
        manager = await _launch([_make_spec("engine", num_workers_per_cell=2)])
        await manager.stop_cells(["engine-00000"])
        fake_ray_cluster.calls.clear()

        await manager.start_cells(["engine-00000"])

        methods = [call.method for call in fake_ray_cluster.calls]
        assert methods.index("run") > max(i for i, m in enumerate(methods) if m == "_get_node_ip")

    async def test_a_suspended_sibling_does_not_break_the_addr_book(self, fake_ray_cluster: FakeRayCluster):
        """Launch commands are rendered from every spec's addrs, so a suspended cell must drop out of it."""
        manager = await _launch([_make_spec("engine", num_cells=2)])

        await manager.stop_cells(["engine-00000"])

        assert [len(addrs) for addrs in manager.get_addrs().values()] == [1]

    async def test_a_cell_restarts_while_a_sibling_stays_suspended(self, fake_ray_cluster: FakeRayCluster):
        """Healing one cell must not depend on every other cell being up."""
        manager = await _launch([_make_spec("engine", num_cells=3)])
        await manager.stop_cells(["engine-00000", "engine-00001"])

        await manager.start_cells(["engine-00001"])

        infos = manager.get_cell_infos(pool_ids=["engine"])
        assert not infos["engine-00000"].alive
        assert infos["engine-00001"].alive and infos["engine-00002"].alive

    async def test_worker_addrs_ignore_suspended_cells(self, fake_ray_cluster: FakeRayCluster):
        """Resolving a live worker must not walk into a suspended cell's missing actors."""
        manager = await _launch([_make_spec("engine", num_cells=2)])

        await manager.stop_cells(["engine-00000"])

        assert manager.get_worker_addrs("engine-00001-00000")["primary"] is not None


class TestStartCellsRollback:
    async def test_a_worker_that_cannot_be_created_stops_the_launch_of_its_cell(
        self, fake_ray_cluster: FakeRayCluster
    ):
        """The workers after it are never created, and the ones before it are killed with no graceful shutdown."""
        original_create_actor = fake_ray_cluster.create_actor
        attempts = []

        def fail_the_second(**kwargs):
            attempts.append(kwargs)
            if len(attempts) == 2:
                raise RuntimeError("gcs unavailable")
            return original_create_actor(**kwargs)

        manager = RayWorkerManager()
        with pytest.raises(RuntimeError, match="gcs unavailable"):
            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(fake_ray_cluster, "create_actor", fail_the_second)
                await manager.init(
                    worker_manager_args(),
                    [_make_spec("engine", num_workers_per_cell=3)],
                    {},
                    comm_backend=WorkerCommBackend.RAY,
                )

        assert len(attempts) == 2
        assert len(fake_ray_cluster.handles) == 1
        assert fake_ray_cluster.handles[0].killed
        assert fake_ray_cluster.calls_of("shutdown") == []

    async def test_a_resume_that_fails_midway_leaves_the_cell_suspended(self, fake_ray_cluster: FakeRayCluster):
        """A half-started cell that still looked alive would never be retried by the heal loop."""
        manager = await _launch([_make_spec("engine")])
        await manager.stop_cells(["engine-00000"])

        async def failing_alloc(self) -> None:
            raise RuntimeError("no ports")

        with pytest.raises(RuntimeError, match="no ports"):
            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(worker_manager_core._CommandActorManager, "alloc_ports", failing_alloc)
                await manager.start_cells(["engine-00000"])

        assert not manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].alive

    async def test_a_resume_that_fails_midway_kills_the_actors_it_created(self, fake_ray_cluster: FakeRayCluster):
        """Leaked actors keep holding their GPUs, so the next resume would find no capacity."""
        manager = await _launch([_make_spec("engine")])
        await manager.stop_cells(["engine-00000"])

        async def failing_post_setup(self) -> None:
            raise RuntimeError("cannot render")

        with pytest.raises(RuntimeError, match="cannot render"):
            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(worker_manager_core._CommandActorManager, "post_setup", failing_post_setup)
                await manager.start_cells(["engine-00000"])

        assert [handle.killed for handle in fake_ray_cluster.handles] == [True, True]

    async def test_the_resume_after_a_failed_one_starts_the_cell_for_real(self, fake_ray_cluster: FakeRayCluster):
        """The whole point of rolling back is that the very next resume attempt is not skipped."""
        manager = await _launch([_make_spec("engine")])
        await manager.stop_cells(["engine-00000"])

        async def failing_alloc(self) -> None:
            raise RuntimeError("no ports")

        with pytest.raises(RuntimeError, match="no ports"):
            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(worker_manager_core._CommandActorManager, "alloc_ports", failing_alloc)
                await manager.start_cells(["engine-00000"])

        await manager.start_cells(["engine-00000"])

        assert manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].alive
        assert len(fake_ray_cluster.calls_of("run")) == 2

    async def test_a_failed_start_leaves_no_late_sibling_actor_alive(self, fake_ray_cluster: FakeRayCluster):
        """A sibling still launching when the request failed must not survive the rollback holding its gpus."""
        original_launch_cell = ray_worker_manager.RayWorkerRuntime.launch_cell
        first_failed = asyncio.Event()

        async def staggered_launch(self, *, cell_id, launches):
            if cell_id == "engine-00000":
                first_failed.set()
                raise RuntimeError("no capacity")
            await first_failed.wait()
            await asyncio.sleep(0.05)
            return await original_launch_cell(self, cell_id=cell_id, launches=launches)

        manager = RayWorkerManager()
        with pytest.raises(RuntimeError, match="no capacity"):
            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(ray_worker_manager.RayWorkerRuntime, "launch_cell", staggered_launch)
                await manager.init(
                    worker_manager_args(), [_make_spec("engine", num_cells=2)], {}, comm_backend=WorkerCommBackend.RAY
                )
        await asyncio.sleep(0.1)

        assert all(handle.killed for handle in fake_ray_cluster.handles)
        assert not any(info.alive for info in manager.get_cell_infos(pool_ids=["engine"]).values())

    async def test_a_failed_start_rolls_back_the_siblings_of_the_failing_cell(self, fake_ray_cluster: FakeRayCluster):
        """One request is one transaction, so no cell of it may survive half configured."""
        spec = _make_spec("engine", num_cells=2)

        async def failing_post_setup(self) -> None:
            raise RuntimeError("cannot render")

        manager = RayWorkerManager()
        with pytest.raises(RuntimeError, match="cannot render"):
            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(worker_manager_core._CommandActorManager, "post_setup", failing_post_setup)
                await manager.init(worker_manager_args(), [spec], {}, comm_backend=WorkerCommBackend.RAY)

        assert not any(info.alive for info in manager.get_cell_infos(pool_ids=["engine"]).values())


class TestSuspendedCellInfos:
    async def test_a_suspended_cell_is_still_described(self, fake_ray_cluster: FakeRayCluster):
        """The api server must still list a suspended cell, or it could never be resumed."""
        manager = await _launch([_make_spec("engine", num_cells=2)])
        await manager.stop_cells(["engine-00000"])

        infos = manager.get_cell_infos(pool_ids=["engine"])

        assert sorted(infos) == ["engine-00000", "engine-00001"]
        assert not infos["engine-00000"].alive
        assert infos["engine-00001"].alive

    async def test_the_meta_of_a_suspended_cell_is_still_known(self, fake_ray_cluster: FakeRayCluster):
        """Meta comes from the spec, so suspending a cell must not make it unidentifiable."""
        spec = _make_spec("engine").model_copy(
            update={"partial_static_meta": StaticMeta(values={"model_id": "default"})}
        )
        manager = await _launch([spec])
        await manager.stop_cells(["engine-00000"])

        assert manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].meta == {"model_id": "default"}

    async def test_a_suspended_cell_reports_no_workers(self, fake_ray_cluster: FakeRayCluster):
        """Its actors are gone, so anything reading worker names off it must get an empty list."""
        manager = await _launch([_make_spec("engine")])
        await manager.stop_cells(["engine-00000"])

        assert manager.get_cell_infos(pool_ids=["engine"])["engine-00000"].worker_names == []


class TestControlFaultHook:
    async def test_the_fault_reaches_the_selected_worker(self, fake_ray_cluster: FakeRayCluster):
        """A multi-node engine is crashed by crashing one of its node ranks."""
        manager = await _launch([_make_spec("engine", num_workers_per_cell=2)])
        target = manager.observe_fault_target("engine-00000", rank=1)
        command = _fault_command(target)

        await manager.control_fault_hook(command)

        calls = fake_ray_cluster.calls_of("control_fault_hook")
        assert [call.kwargs for call in calls] == [{"command": command}]
        assert calls[0].handle is fake_ray_cluster.handles[1]

    async def test_a_worker_failure_leaves_the_fault_outcome_unknown(self, fake_ray_cluster: FakeRayCluster) -> None:
        """A missing worker reply must not be reported as a confirmed fault."""
        manager = await _launch([_make_spec("engine")])
        fake_ray_cluster.handles[0].failing_methods["control_fault_hook"] = RuntimeError("actor died")
        command = _fault_command(manager.observe_fault_target("engine-00000", rank=0))

        with pytest.raises(RuntimeError, match="actor died"):
            await manager.control_fault_hook(command)

    async def test_injecting_into_a_suspended_cell_is_rejected(self, fake_ray_cluster: FakeRayCluster):
        """A suspended cell has no worker to crash."""
        manager = await _launch([_make_spec("engine")])
        command = _fault_command(manager.observe_fault_target("engine-00000", rank=0))
        await manager.stop_cells(["engine-00000"])

        with pytest.raises(StaleFaultTargetError, match="no live worker"):
            await manager.control_fault_hook(command)
        assert fake_ray_cluster.calls_of("control_fault_hook") == []

    async def test_a_worker_index_beyond_the_cell_is_rejected(self, fake_ray_cluster: FakeRayCluster):
        """Injecting into a neighbouring cell by accident would corrupt the test's premise."""
        manager = await _launch([_make_spec("engine", num_cells=2, num_workers_per_cell=1)])

        with pytest.raises(StaleFaultTargetError, match="no live worker at index 1"):
            manager.observe_fault_target("engine-00000", rank=1)
        assert fake_ray_cluster.calls_of("control_fault_hook") == []

    async def test_a_negative_worker_index_is_rejected(self, fake_ray_cluster: FakeRayCluster):
        """Negative indexing would silently select the last worker instead of failing."""
        manager = await _launch([_make_spec("engine", num_workers_per_cell=2)])

        with pytest.raises(StaleFaultTargetError, match="no live worker at index -1"):
            manager.observe_fault_target("engine-00000", rank=-1)
        assert fake_ray_cluster.calls_of("control_fault_hook") == []

    async def test_an_unknown_cell_is_rejected(self, fake_ray_cluster: FakeRayCluster):
        """A typo must not silently inject nothing."""
        manager = await _launch([_make_spec("engine")])
        command = _fault_command(ObservedFaultHookTarget(cell_id="engine-00007", rank=0, workers_hash="missing"))

        with pytest.raises(AssertionError):
            await manager.control_fault_hook(command)
        assert fake_ray_cluster.calls_of("control_fault_hook") == []

    async def test_a_replaced_worker_rejects_the_previous_observed_target(
        self, fake_ray_cluster: FakeRayCluster
    ) -> None:
        """A fault observed before a restart must not crash the replacement worker."""
        manager = await _launch([_make_spec("engine")])
        command = _fault_command(manager.observe_fault_target("engine-00000", rank=0))
        await manager.stop_cells(["engine-00000"])
        await manager.start_cells(["engine-00000"])

        with pytest.raises(StaleFaultTargetError, match="no longer matches"):
            await manager.control_fault_hook(command)
        assert fake_ray_cluster.calls_of("control_fault_hook") == []


def _fault_command(target: ObservedFaultHookTarget) -> FaultHookCommand:
    return FaultHookCommand(
        operation=FaultHookOperation.SET,
        request=FaultHookRequest(request_id="test", action=KillProcessAction(), target=target),
    )
