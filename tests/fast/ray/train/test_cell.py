import asyncio
import contextlib
from typing import Any

import httpx
import pytest
import ray
from tests.ci.ci_register import register_cpu_ci
from tests.fast.ray.train import conftest as train_conftest
from tests.fast.ray.train.conftest import (
    RecordingHealthChecker,
    get_raw_actor_handles,
    make_alive_cell,
    make_cell,
    make_indep_dp_info,
)

from miles.ray.train import cell as cell_module
from miles.utils.workers.rpc.client import handle as rpc_handle_module
from miles.utils.workers.rpc.client.handle import RpcWorkerHandle
from miles.utils.workers.rpc.client.misc import ServerRestartedError
from miles.utils.workers.rpc.server.app import create_rpc_app
from miles.utils.workers.worker_handle import BaseWorkerHandle
from miles.utils.workers.worker_info import WorkerInfo
from miles.utils.workers.worker_manager.client import ManagerWorkerProvider

register_cpu_ci(est_time=140, suite="stage-b-cpu", labels=["algorithm", "ft-short"])

pytestmark = pytest.mark.asyncio


class TestInitialState:
    def test_starts_as_uninitialized_after_init(self):
        """After __init__, cell is allocated (uninitialized) — actors created but not init'd."""
        cell = make_cell()

        assert cell.is_allocated
        assert not cell.is_alive
        assert cell.is_uninitialized

    def test_worker_handles_wrap_real_ray_actors(self):
        cell = make_cell(actor_count=3)

        handles = cell._get_worker_handles()
        assert len(handles) == 3
        assert all(isinstance(h, BaseWorkerHandle) for h in handles)
        assert all(isinstance(h, ray.actor.ActorHandle) for h in get_raw_actor_handles(cell))

    def test_a_cell_refuses_worker_infos_without_callable_handles(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Every described trainer rank must have a handle or the collective would silently omit it."""

        def _no_handles(_provider: ManagerWorkerProvider, _infos: list[WorkerInfo]) -> dict[str, BaseWorkerHandle]:
            return {}

        monkeypatch.setattr(ManagerWorkerProvider, "get_handles_of_worker_infos", _no_handles)

        with pytest.raises(AssertionError, match="holds workers that cannot be called"):
            make_cell(actor_count=2)


class TestKillWorkers:
    async def test_a_restarted_worker_is_already_gone_for_killing(self):
        """A stale handle that reaches a new server must not make cell teardown fail."""

        class RestartedHandle:
            async def kill_self(self) -> None:
                raise ServerRestartedError

        await cell_module._kill_worker(RestartedHandle())

    async def test_killing_reaches_every_worker(self):
        """The dead workers must not linger in a cross-cell collective."""
        cell = make_alive_cell(0, alive_cell_indices=[0])
        handles = get_raw_actor_handles(cell)

        await cell._kill_workers_and_confirm_dead()

        for handle in handles:
            with pytest.raises(ray.exceptions.RayActorError):
                ray.get(handle.get_calls.remote())

    async def test_killing_does_not_involve_the_worker_manager(self):
        """The manager keeps reporting the cell alive so its errored status stays visible."""
        cell = make_alive_cell(0, alive_cell_indices=[0])

        await cell._kill_workers_and_confirm_dead()

        assert train_conftest.fake_worker_manager.stopped_cell_ids == []

    async def test_teardown_leaves_every_worker_handle_confirmed_dead(self):
        """Teardown really kills its workers, so every handle is confirmed dead and rejects new calls."""
        cell = make_cell(actor_count=2)
        wrapped_handles = cell._get_worker_handles()

        await cell._kill_workers_and_confirm_dead()

        for wrapped in wrapped_handles:
            await asyncio.wait_for(wrapped.wait_dead(timeout=30.0), timeout=35.0)
            with pytest.raises(ray.exceptions.RayActorError):
                ray.get(wrapped._actor_handle.get_calls.remote())


class TestMarkAsAlive:
    def test_transitions_uninitialized_to_alive(self):
        cell = make_cell()
        info = make_indep_dp_info(alive_cell_indices=[0, 1, 2])

        cell._mark_as_alive(indep_dp_info=info)

        assert cell.is_alive
        assert cell.indep_dp_info == info

    def test_preserves_actor_handles(self):
        cell = make_cell(actor_count=3)
        handles_before = get_raw_actor_handles(cell)

        cell._mark_as_alive(indep_dp_info=make_indep_dp_info())

        assert get_raw_actor_handles(cell) == handles_before

    def test_rejects_from_alive(self):
        cell = make_alive_cell(0, alive_cell_indices=[0])

        with pytest.raises(AssertionError):
            cell._mark_as_alive(indep_dp_info=make_indep_dp_info())


class TestUpdateIndepDPInfo:
    def test_updates_stored_info(self):
        cell = make_alive_cell(0, alive_cell_indices=[0, 1, 2])

        new_info = make_indep_dp_info(alive_cell_indices=[0, 2], quorum_id=2)
        cell._update_indep_dp_info(new_info)

        assert cell.indep_dp_info == new_info

    def test_preserves_actor_handles(self):
        cell = make_alive_cell(0, alive_cell_indices=[0])
        handles = get_raw_actor_handles(cell)

        cell._update_indep_dp_info(make_indep_dp_info(quorum_id=5))

        assert get_raw_actor_handles(cell) == handles

    def test_rejects_from_uninitialized(self):
        cell = make_cell()

        with pytest.raises(AssertionError):
            cell._update_indep_dp_info(make_indep_dp_info())


class TestMarkAsErrored:
    def test_transitions_alive_to_errored(self):
        cell = make_alive_cell(0, alive_cell_indices=[0])
        info = cell.indep_dp_info

        cell._mark_as_errored()

        assert cell.is_errored
        assert not cell.is_alive
        assert cell.is_allocated
        assert cell.indep_dp_info == info

    def test_errored_is_idempotent(self):
        cell = make_alive_cell(0, alive_cell_indices=[0])
        cell._mark_as_errored()

        cell._mark_as_errored()

        assert cell.is_errored

    def test_transitions_uninitialized_to_errored_without_info(self):
        """A cell whose init never completed can still be marked errored; its indep_dp_info is None."""
        cell = make_cell()

        cell._mark_as_errored()

        assert cell.is_errored
        assert cell.indep_dp_info is None


class TestErroredCellTeardown:
    async def test_kill_from_errored_reaches_the_workers(self):
        """An errored cell is torn down by killing its own workers."""
        cell = make_alive_cell(0, alive_cell_indices=[0])
        cell._mark_as_errored()
        assert cell.is_errored
        handles = get_raw_actor_handles(cell)

        await cell._kill_workers_and_confirm_dead()

        for handle in handles:
            with pytest.raises(ray.exceptions.RayActorError):
                ray.get(handle.get_calls.remote())

    async def test_the_replacement_cell_recovers_the_lifecycle(self):
        """Errored → kill → heal restarts the cell → reconcile builds a fresh one → alive."""
        cell = make_alive_cell(0, alive_cell_indices=[0])
        cell._mark_as_errored()
        await cell._kill_workers_and_confirm_dead()

        train_conftest.fake_worker_manager._stop_cells([cell.cell_id])
        replacement = make_cell(cell.cell_index)
        replacement._mark_as_alive(indep_dp_info=make_indep_dp_info(quorum_id=99))

        assert replacement.is_alive
        assert replacement.indep_dp_info.quorum_id == 99


class TestAsyncInit:
    async def test_dispatches_init_and_marks_alive(self):
        """Init configures the rendezvous address on every worker before dispatching init itself."""
        cell = make_cell(actor_count=2)
        info = make_indep_dp_info()

        results = await cell.init(ckpt_load_config=None, indep_dp_info=info, indep_dp_store_addr="10.0.0.9:1234")

        assert len(results) == 2
        assert cell.is_alive
        assert cell.indep_dp_info == info

        for handle in get_raw_actor_handles(cell):
            calls = ray.get(handle.get_calls.remote())
            assert [call[0] for call in calls] == ["configure_master_addr_and_port", "init"]
            assert calls[0][2] == {"master_addr": "10.0.0.1", "master_port": 20000}
            kwargs = calls[1][2]
            assert kwargs["indep_dp_info"] == info
            assert kwargs["indep_dp_store_addr"] == "10.0.0.9:1234"
            assert kwargs["recv_ckpt_src_rank"] is None

    async def test_health_checking_starts_on_an_alive_cell_and_is_running_when_init_returns(self):
        """A checker that is only scheduled never probes until the next await, which may be a whole train step away."""
        checker = RecordingHealthChecker()
        cell = make_cell(actor_count=1, health_checker=checker)
        checker.observe_alive = lambda: cell.is_alive

        await cell.init(ckpt_load_config=None, indep_dp_info=make_indep_dp_info(), indep_dp_store_addr=None)

        assert checker.start_count == 1
        assert checker.alive_when_started is True
        assert checker.task_started


class _EntryBarrier:
    def __init__(self, party_size: int) -> None:
        self._remaining = party_size
        self._all_entered = asyncio.Event()

    async def enter(self) -> None:
        self._remaining -= 1
        if self._remaining == 0:
            self._all_entered.set()
        await asyncio.wait_for(self._all_entered.wait(), timeout=10.0)


class _BarrierWorkerHandle:
    def __init__(self, barrier: _EntryBarrier) -> None:
        self._barrier = barrier

    async def train(self, **_kwargs) -> str:
        await self._barrier.enter()
        return "done"


class TestExecuteConcurrency:
    async def test_every_worker_rpc_is_entered_before_any_of_them_returns(self, monkeypatch: pytest.MonkeyPatch):
        """Worker methods enter a collective, so dispatching them one at a time deadlocks the cell."""
        cell = make_alive_cell(0, alive_cell_indices=[0])
        barrier = _EntryBarrier(3)
        monkeypatch.setattr(cell, "_get_worker_handles", lambda: [_BarrierWorkerHandle(barrier) for _ in range(3)])

        results = await cell.execute("train", rollout_id=0)

        assert results == ["done", "done", "done"]


class TestPartialWorkerFailure:
    async def test_one_failing_rank_errors_the_cell_and_kills_every_rank(self):
        """A surviving rank of a broken cell would sit in the collective and stall the cells that are still healthy."""
        cell = make_cell(actor_count=3)
        cell._mark_as_alive(indep_dp_info=make_indep_dp_info())
        handles = get_raw_actor_handles(cell)
        ray.get(handles[1].set_fail_methods.remote(["train"]))

        with pytest.raises(RuntimeError, match="Injected failure"):
            await cell.execute("train", rollout_id=0)

        assert cell.is_errored
        for handle in handles:
            with pytest.raises(ray.exceptions.RayActorError):
                ray.get(handle.get_calls.remote())

    async def test_a_failure_that_must_not_kill_leaves_the_cell_alive_and_reachable(self):
        """The heartbeat probe rides on execute; recycling a cell because one probe raised would kill live training."""
        cell = make_alive_cell(0, alive_cell_indices=[0])
        handles = get_raw_actor_handles(cell)
        ray.get(handles[0].set_fail_methods.remote(["train"]))

        with pytest.raises(RuntimeError, match="Injected failure"):
            await cell.execute("train", kill_on_failure=False, rollout_id=0)

        assert cell.is_alive
        assert not cell.is_errored
        for handle in handles:
            assert ray.get(handle.get_calls.remote())


class TestAsyncInitFailure:
    async def test_init_failure_leaves_cell_not_alive(self):
        """A failed remote init marks the cell errored and tears it down; it is never reported alive."""
        cell = make_cell(actor_count=1)
        for handle in get_raw_actor_handles(cell):
            ray.get(handle.set_fail_methods.remote(["init"]))

        with pytest.raises(RuntimeError, match="Injected failure"):
            await cell.init(ckpt_load_config=None, indep_dp_info=make_indep_dp_info(), indep_dp_store_addr=None)

        assert not cell.is_alive
        for handle in get_raw_actor_handles(cell):
            with pytest.raises(ray.exceptions.RayActorError):
                ray.get(handle.get_calls.remote())


class TestPrepareIndepDPModeAlive:
    async def test_reconfigure_and_update_info(self):
        cell = make_alive_cell(0, alive_cell_indices=[0, 1, 2])

        new_info = make_indep_dp_info(alive_cell_indices=[0, 2], quorum_id=2)
        await cell.prepare_indep_dp_mode_alive(
            indep_dp_info=new_info, indep_dp_store_addr="10.0.0.9:1234", send_ckpt_dst_ranks=[]
        )

        assert cell.indep_dp_info == new_info
        assert cell.is_alive

        for handle in get_raw_actor_handles(cell):
            calls = ray.get(handle.get_calls.remote())
            reconfig_calls = [c for c in calls if c[0] == "reconfigure_indep_dp"]
            assert len(reconfig_calls) == 1
            assert reconfig_calls[0][2]["indep_dp_info"] == new_info
            assert reconfig_calls[0][2]["indep_dp_store_addr"] == "10.0.0.9:1234"

    async def test_sends_ckpt_to_correct_dst_ranks(self):
        cell = make_alive_cell(0, alive_cell_indices=[0, 1, 2])

        new_info = make_indep_dp_info(alive_cell_indices=[0, 1, 2], quorum_id=2)
        await cell.prepare_indep_dp_mode_alive(
            indep_dp_info=new_info, indep_dp_store_addr=None, send_ckpt_dst_ranks=[1, 2]
        )

        handle = get_raw_actor_handles(cell)[0]
        calls = ray.get(handle.get_calls.remote())
        send_calls = [c for c in calls if c[0] == "send_ckpt"]
        assert len(send_calls) == 2
        assert send_calls[0][2]["dst_rank"] == 1
        assert send_calls[1][2]["dst_rank"] == 2


class TestPrepareIndepDPModeHealing:
    async def test_healing_inits_and_marks_alive(self):
        cell = make_cell(actor_count=1)
        info = make_indep_dp_info()

        await cell.prepare_indep_dp_mode_healing(indep_dp_info=info, indep_dp_store_addr=None, recv_ckpt_src_rank=None)

        assert cell.is_alive
        assert cell.indep_dp_info == info

        handle = get_raw_actor_handles(cell)[0]
        calls = ray.get(handle.get_calls.remote())
        assert any(c[0] == "init" for c in calls)


class TestStatePredicates:
    def test_uninitialized(self):
        cell = make_cell()

        assert cell.is_allocated
        assert cell.is_uninitialized
        assert not cell.is_alive
        assert not cell.is_errored

    def test_alive(self):
        cell = make_alive_cell(0, alive_cell_indices=[0])

        assert cell.is_allocated
        assert not cell.is_uninitialized
        assert cell.is_alive
        assert not cell.is_errored

    def test_errored(self):
        cell = make_alive_cell(0, alive_cell_indices=[0])
        cell._mark_as_errored()

        assert cell.is_allocated
        assert not cell.is_uninitialized
        assert not cell.is_alive
        assert cell.is_errored


class TestFullLifecycle:
    async def test_full_kill_and_replacement_cycle(self):
        """Full lifecycle: attach → alive → kill → heal restarts → reconcile replaces the object → alive again."""
        # Step 1: Create (attaches to the manager's workers)
        cell = make_cell(actor_count=2)
        assert cell.is_uninitialized and not cell.is_alive

        # Step 2: Alive
        info_v1 = make_indep_dp_info(alive_cell_indices=[0, 1, 2], quorum_id=1)
        cell._mark_as_alive(indep_dp_info=info_v1)
        assert cell.is_alive

        # Step 3: Kill the workers directly
        await cell._kill_workers_and_confirm_dead()

        # Step 4: The ft controller heals it and reconcile builds a fresh object on the new workers
        train_conftest.fake_worker_manager._stop_cells([cell.cell_id])
        cell = make_cell(actor_count=2)
        assert cell.is_uninitialized and not cell.is_alive

        # Step 5: Alive again with new config
        info_v2 = make_indep_dp_info(alive_cell_indices=[0, 2], quorum_id=2)
        cell._mark_as_alive(indep_dp_info=info_v2)
        assert cell.is_alive
        assert cell.indep_dp_info.quorum_id == 2


class _HangingWorkerHandle:
    def __init__(self, released: asyncio.Event) -> None:
        self._released = released
        self.killed = False

    async def update_weights(self, **_kwargs) -> str:
        await self._released.wait()
        return "done"

    async def kill_self(self) -> None:
        self.killed = True

    async def wait_dead(self, *, timeout: float) -> None:
        assert self.killed


class _SlowWorkerHandle:
    def __init__(self, delay: float) -> None:
        self._delay = delay

    async def update_weights(self, **_kwargs) -> str:
        await asyncio.sleep(self._delay)
        return "done"


class TestExecuteDeadline:
    async def test_an_update_that_never_returns_errors_and_kills_the_cell(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A trainer cell hung on a weight update would stall the whole run instead of being replaced."""
        cell = make_alive_cell(0, alive_cell_indices=[0])
        released = asyncio.Event()
        handles = [_HangingWorkerHandle(released) for _ in range(2)]
        monkeypatch.setattr(cell, "_get_worker_handles", lambda: handles)

        with pytest.raises(TimeoutError):
            await cell.execute("update_weights", timeout=0.05, info=None)

        assert cell.is_errored
        assert all(handle.killed for handle in handles)

    async def test_a_call_that_beats_its_deadline_returns_normally(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A deadline that fires on a healthy update would recycle cells that are doing their job."""
        cell = make_alive_cell(0, alive_cell_indices=[0])
        monkeypatch.setattr(cell, "_get_worker_handles", lambda: [_SlowWorkerHandle(0.01) for _ in range(2)])

        assert await cell.execute("update_weights", timeout=30.0, info=None) == ["done", "done"]
        assert cell.is_alive

    async def test_a_call_without_a_deadline_is_left_to_run_as_long_as_it_needs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Training steps and checkpoint loads legitimately outlast any weight-update deadline."""
        cell = make_alive_cell(0, alive_cell_indices=[0])
        monkeypatch.setattr(cell, "_get_worker_handles", lambda: [_SlowWorkerHandle(0.2)])

        assert await cell.execute("update_weights", info=None) == ["done"]
        assert cell.is_alive

    async def test_a_timed_out_call_that_must_not_kill_leaves_the_cell_alive(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The deadline reports the failure the same way any other one does, kill decision included."""
        cell = make_alive_cell(0, alive_cell_indices=[0])
        released = asyncio.Event()
        monkeypatch.setattr(cell, "_get_worker_handles", lambda: [_HangingWorkerHandle(released)])

        with pytest.raises(TimeoutError):
            await cell.execute("update_weights", kill_on_failure=False, timeout=0.05, info=None)

        assert cell.is_alive
        assert not cell.is_errored


class _RpcTrainerWorker:
    def __init__(self) -> None:
        self.updates: list[dict[str, Any]] = []
        self.trains: list[dict[str, Any]] = []

    def update_weights(self, info: dict[str, Any], rollout_id: int | None = None) -> str:
        self.updates.append({"info": info, "rollout_id": rollout_id})
        return f"updated:{rollout_id}"

    def train(
        self,
        rollout_id: int,
        rollout_data_ref: str,
        witness_info: dict[str, list[int]] | None = None,
        attempt: int = 0,
        external_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        call = {
            "rollout_id": rollout_id,
            "rollout_data_ref": rollout_data_ref,
            "witness_info": witness_info,
            "attempt": attempt,
            "external_data": external_data,
        }
        self.trains.append(call)
        return call


class TestExecuteSharedRpcEncoding:
    async def test_execute_and_train_without_external_data_encode_rpc_payload_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cell-wide RPC broadcasts encode identical payloads once instead of once per rank."""
        workers = [_RpcTrainerWorker() for _ in range(3)]
        encode_calls = 0
        original_encode = rpc_handle_module.encode_rpc_query

        def counting_encode(spec: Any, kwargs: dict[str, Any]) -> Any:
            nonlocal encode_calls
            encode_calls += 1
            return original_encode(spec, kwargs)

        monkeypatch.setattr(rpc_handle_module, "encode_rpc_query", counting_encode)

        cell = make_alive_cell(0, alive_cell_indices=[0])
        async with contextlib.AsyncExitStack() as stack:
            handles = []
            for idx, worker in enumerate(workers):
                app = create_rpc_app(worker)
                await stack.enter_async_context(app.router.lifespan_context(app))
                client = await stack.enter_async_context(httpx.AsyncClient(transport=httpx.ASGITransport(app=app)))
                handles.append(
                    RpcWorkerHandle(_RpcTrainerWorker, server_url=f"http://worker-{idx}", http_client=client)
                )
            monkeypatch.setattr(cell, "_get_worker_handles", lambda: handles)

            assert (
                await cell.execute("update_weights", info={"engines": ["http://e0"]}, rollout_id=9)
                == ["updated:9"] * 3
            )
            assert encode_calls == 1
            assert all(w.updates == [{"info": {"engines": ["http://e0"]}, "rollout_id": 9}] for w in workers)

            await cell.train(rollout_id=9, rollout_data_ref="ref-9", witness_info={"ids": [1, 2]}, attempt=1)
            assert encode_calls == 2
            assert all(
                w.trains[0]["witness_info"] == {"ids": [1, 2]} and w.trains[0]["external_data"] is None
                for w in workers
            )

            ext = await cell.train(
                rollout_id=10,
                rollout_data_ref="ref-10",
                witness_info=None,
                attempt=0,
                external_data=[{"rank": i} for i in range(3)],
            )
            assert [r["external_data"] for r in ext] == [{"rank": 0}, {"rank": 1}, {"rank": 2}]
            assert encode_calls == 5
