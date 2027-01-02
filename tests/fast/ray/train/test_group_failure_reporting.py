import asyncio
import logging
from types import SimpleNamespace

import pytest
import ray
from tests.ci.ci_register import register_cpu_ci
from tests.fast.ray.train.conftest import get_raw_actor_handles, make_alive_cell, make_cell, make_indep_dp_info

from miles.backends.training_utils.types import TrainStepOutcome, TrainStepOutput
from miles.ray.train.group import TrainerController
from miles.utils import object_store
from miles.utils.data import RolloutDataPack
from miles.utils.ft_utils.health_checker import ActivenessTracker
from miles.utils.ft_utils.indep_dp import IndepDPInfo
from miles.utils.object_store import _MooncakeStoreObjectRef
from miles.utils.retry_utils import NonRetryableError

register_cpu_ci(est_time=100, suite="stage-b-cpu", labels=["algorithm", "ft-short"])


async def _noop_run_after_step(**kwargs) -> None:
    return None


pytestmark = pytest.mark.asyncio

_DUMMY_DATA_PACK = RolloutDataPack(sample_indices=[0], data_ref=_MooncakeStoreObjectRef(payload="data"))


@pytest.fixture(autouse=True)
def _object_store_of_inited_controller() -> None:
    """init() mints the store these controllers are faked past, and the failure path frees refs through it."""
    object_store.init_instance(
        SimpleNamespace(object_store_backend="ray", worker_comm_backend="ray"), contribute_segment=False
    )


def _make_controller(cells: list) -> TrainerController:
    group = object.__new__(TrainerController)
    group._cells_by_id = {cell.cell_id: cell for cell in cells}
    group.args = SimpleNamespace(enable_event_analyzer=False, save_debug_event_data=None)
    group._witness_allocator = None
    group._indep_dp_quorum_id = 0
    group._health_checker_activeness = ActivenessTracker(active=True)
    group._test_action_executor = SimpleNamespace(run_after_step=_noop_run_after_step)
    return group


def _make_failing_controller(fn_name: str) -> TrainerController:
    cell = make_alive_cell(0, alive_cell_indices=[0])
    for handle in get_raw_actor_handles(cell):
        ray.get(handle.set_fail_methods.remote([fn_name]))
    return _make_controller([cell])


class TestSingleCellFailsFast:
    async def test_train_does_not_retry_when_no_cell_is_left(self):
        """A lone dead cell can never be healed, so retrying only delays the crash."""
        group = _make_failing_controller("train")

        with pytest.raises(NonRetryableError):
            await group.train(3, _DUMMY_DATA_PACK)

    async def test_train_keeps_the_original_failure_as_the_cause(self):
        """Without the cause the driver traceback says nothing about why training died."""
        group = _make_failing_controller("train")

        with pytest.raises(NonRetryableError) as excinfo:
            await group.train(3, _DUMMY_DATA_PACK)

        assert "Injected failure in train" in str(excinfo.value.__cause__)

    async def test_save_model_does_not_retry_when_no_cell_is_left(self):
        """The save path shares the retry wrapper and must fail fast too."""
        group = _make_failing_controller("save_model")

        with pytest.raises(NonRetryableError):
            await group.save_model(3)


class TestLifecycleCallsAreNotSilent:
    @pytest.mark.parametrize(
        ("method_name", "actor_fn_name"),
        [("onload", "wake_up"), ("offload", "sleep"), ("clear_memory", "clear_memory")],
    )
    async def test_a_lost_last_cell_is_reported(self, method_name, actor_fn_name):
        """Swallowing this hides the real error until an unrelated call fails much later."""
        group = _make_failing_controller(actor_fn_name)

        with pytest.raises(NonRetryableError) as excinfo:
            await getattr(group, method_name)()

        assert f"Injected failure in {actor_fn_name}" in str(excinfo.value.__cause__)


class TestOnlyAliveCellsKeepTheControllerRetryable:
    async def test_a_failed_attempt_is_retryable_while_another_cell_is_still_alive(self):
        """The next attempt runs on the surviving cell, so the failure must stay retryable, not fatal."""
        errored_cell = make_alive_cell(0, alive_cell_indices=[0, 1])
        surviving_cell = make_alive_cell(1, alive_cell_indices=[0, 1])
        group = _make_controller([errored_cell, surviving_cell])
        errored_cell._mark_as_errored()

        with pytest.raises(RuntimeError) as excinfo:
            group._check_train_one_attempt(
                snapshot_alive_cells=[errored_cell],
                results=[ValueError("Injected failure in train")],
            )

        assert not isinstance(excinfo.value, NonRetryableError)
        assert surviving_cell.is_alive

    async def test_a_failed_attempt_is_fatal_when_only_a_healing_cell_is_left(self):
        """The next attempt refreshes on alive cells alone, so calling a healing cell recoverable only stalls."""
        alive_cell = make_alive_cell(0, alive_cell_indices=[0])
        uninitialized_cell = make_cell(1)
        group = _make_controller([alive_cell, uninitialized_cell])
        alive_cell._mark_as_errored()

        with pytest.raises(NonRetryableError):
            group._check_train_one_attempt(
                snapshot_alive_cells=[alive_cell],
                results=[ValueError("Injected failure in train")],
            )

        assert uninitialized_cell.is_uninitialized

    async def test_a_failed_attempt_is_fatal_once_no_cell_can_come_back(self):
        """With every cell errored there is nothing left to heal, so the group must fail fast."""
        alive_cell = make_alive_cell(0, alive_cell_indices=[0])
        group = _make_controller([alive_cell])
        alive_cell._mark_as_errored()

        with pytest.raises(NonRetryableError):
            group._check_train_one_attempt(
                snapshot_alive_cells=[alive_cell],
                results=[ValueError("Injected failure in train")],
            )

    async def test_offload_fails_fast_when_the_last_alive_cell_is_lost(self):
        """_refresh_cells accepts alive cells only, so a healing cell must not be reported as a survivor."""
        alive_cell = make_alive_cell(0, alive_cell_indices=[0])
        for handle in get_raw_actor_handles(alive_cell):
            ray.get(handle.set_fail_methods.remote(["sleep"]))
        uninitialized_cell = make_cell(1)
        group = _make_controller([alive_cell, uninitialized_cell])

        with pytest.raises(NonRetryableError):
            await group.offload()

        assert not alive_cell.is_alive
        assert uninitialized_cell.is_uninitialized


class TestIsRecoverableCountsOnlyAliveCells:
    async def test_an_alive_cell_next_to_an_errored_one_keeps_the_group_recoverable(self):
        """One survivor can carry the next attempt, so the group must still be reported as retryable."""
        alive_cell = make_alive_cell(0, alive_cell_indices=[0, 1])
        errored_cell = make_alive_cell(1, alive_cell_indices=[0, 1])
        errored_cell._mark_as_errored()
        group = _make_controller([alive_cell, errored_cell])

        assert group._is_recoverable()

    async def test_a_healing_cell_next_to_an_alive_one_keeps_the_group_recoverable(self):
        """A cell that is still coming back must not make a group with a survivor look doomed."""
        group = _make_controller([make_alive_cell(0, alive_cell_indices=[0]), make_cell(1)])

        assert group._is_recoverable()

    async def test_a_group_of_only_healing_cells_is_not_recoverable(self):
        """The next attempt refreshes on alive cells alone, so healing cells alone cannot rescue the group."""
        group = _make_controller([make_cell(0), make_cell(1)])

        assert not group._is_recoverable()

    async def test_an_errored_cell_next_to_a_healing_one_is_not_recoverable(self):
        """Neither an errored nor a healing cell can run the next attempt, so the group must be fatal."""
        errored_cell = make_alive_cell(0, alive_cell_indices=[0])
        errored_cell._mark_as_errored()
        group = _make_controller([errored_cell, make_cell(1)])

        assert not group._is_recoverable()

    async def test_a_group_without_any_cell_is_not_recoverable(self):
        """With no cell at all there is nothing to heal from, so the group must never be called retryable."""
        group = _make_controller([])

        assert not group._is_recoverable()


class TestSaveModelNeedsAnAliveCellToRetryOnto:
    async def test_save_model_reports_the_original_failure_when_only_a_healing_cell_is_left(self):
        """A healing cell cannot take the save, so retrying past it would bury the real error behind 'no alive cells'."""
        alive_cell = make_alive_cell(0, alive_cell_indices=[0])
        for handle in get_raw_actor_handles(alive_cell):
            ray.get(handle.set_fail_methods.remote(["save_model"]))
        uninitialized_cell = make_cell(1)
        group = _make_controller([alive_cell, uninitialized_cell])

        with pytest.raises(NonRetryableError) as excinfo:
            await group.save_model(3)

        assert "All cells failed during execute_on#save_model" in str(excinfo.value)
        assert "Injected failure in save_model" in str(excinfo.value.__cause__)
        assert uninitialized_cell.is_uninitialized

    async def test_save_model_moves_on_to_the_next_alive_cell(self):
        """A second alive cell keeps the save retryable, so the group must not give up when the first cell dies."""
        failing_cell = make_alive_cell(0, alive_cell_indices=[0, 1])
        surviving_cell = make_alive_cell(1, alive_cell_indices=[0, 1])
        for handle in get_raw_actor_handles(failing_cell):
            ray.get(handle.set_fail_methods.remote(["save_model"]))
        group = _make_controller([failing_cell, surviving_cell])

        await group.save_model(3)

        assert not failing_cell.is_alive
        for handle in get_raw_actor_handles(surviving_cell):
            assert [call[0] for call in ray.get(handle.get_calls.remote())] == ["save_model"]


class TestTerminalDecisionLogging:
    async def test_an_unrecoverable_attempt_is_logged_as_giving_up(self, caplog: pytest.LogCaptureFixture):
        """A log that says retry while the raised error is fatal sends every reader looking for a retry that never came."""
        alive_cell = make_alive_cell(0, alive_cell_indices=[0])
        group = _make_controller([alive_cell])
        alive_cell._mark_as_errored()

        with caplog.at_level(logging.ERROR, logger="miles.ray.train.group"), pytest.raises(NonRetryableError):
            group._check_train_one_attempt(
                snapshot_alive_cells=[alive_cell],
                results=[ValueError("Injected failure in train")],
            )

        assert any("decision=give_up" in record.message for record in caplog.records)

    async def test_a_recoverable_attempt_is_logged_as_retrying(self, caplog: pytest.LogCaptureFixture):
        """A surviving cell makes the failure retryable, and the log must say so."""
        errored_cell = make_alive_cell(0, alive_cell_indices=[0, 1])
        surviving_cell = make_alive_cell(1, alive_cell_indices=[0, 1])
        group = _make_controller([errored_cell, surviving_cell])
        errored_cell._mark_as_errored()

        with caplog.at_level(logging.ERROR, logger="miles.ray.train.group"), pytest.raises(RuntimeError):
            group._check_train_one_attempt(
                snapshot_alive_cells=[errored_cell],
                results=[ValueError("Injected failure in train")],
            )

        assert any("decision=retry" in record.message for record in caplog.records)

    async def test_a_discarded_attempt_with_no_survivor_is_logged_as_giving_up(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ):
        """The retry it asks for cannot happen once refresh finds no alive cell, so the log must not promise one."""
        alive_cell = make_alive_cell(0, alive_cell_indices=[0])
        group = _make_controller([alive_cell])
        alive_cell._mark_as_errored()
        monkeypatch.setattr(
            TrainerController,
            "_compute_attempt_outcomes",
            staticmethod(lambda cells, results: {"normal": [], "discarded": [0], "errored": []}),
        )

        with caplog.at_level(logging.WARNING, logger="miles.ray.train.group"), pytest.raises(ValueError):
            group._check_train_one_attempt(snapshot_alive_cells=[alive_cell], results=[None])

        assert any("decision=give_up" in record.message for record in caplog.records)

    async def test_a_fatal_cause_is_logged_as_giving_up_even_while_another_cell_survives(
        self, caplog: pytest.LogCaptureFixture
    ):
        """A cause that forbids retrying wins over the surviving cell, so a log reading the pool instead of the raised error lies."""
        errored_cell = make_alive_cell(0, alive_cell_indices=[0, 1])
        surviving_cell = make_alive_cell(1, alive_cell_indices=[0, 1])
        group = _make_controller([errored_cell, surviving_cell])
        errored_cell._mark_as_errored()

        with caplog.at_level(logging.ERROR, logger="miles.ray.train.group"), pytest.raises(NonRetryableError):
            group._check_train_one_attempt(
                snapshot_alive_cells=[errored_cell],
                results=[NonRetryableError("Injected fatal failure in train")],
            )

        assert surviving_cell.is_alive
        assert any("decision=give_up" in record.message for record in caplog.records)
        assert not any("decision=retry" in record.message for record in caplog.records)

    async def test_a_discarded_attempt_with_a_survivor_is_logged_as_retrying(self, caplog: pytest.LogCaptureFixture):
        """A discarded step is replayed while a cell is still alive, so the log must announce that retry."""
        alive_cell = make_alive_cell(0, alive_cell_indices=[0])
        group = _make_controller([alive_cell])

        with caplog.at_level(logging.WARNING, logger="miles.ray.train.group"), pytest.raises(ValueError):
            group._check_train_one_attempt(
                snapshot_alive_cells=[alive_cell],
                results=[[SimpleNamespace(outcome=TrainStepOutcome.DISCARDED_SHOULD_RETRY)]],
            )

        assert any("decision=retry" in record.message for record in caplog.records)
        assert not any("decision=give_up" in record.message for record in caplog.records)

    async def test_the_terminal_decision_log_still_names_the_cells_behind_it(self, caplog: pytest.LogCaptureFixture):
        """A decision without the per-cell outcomes leaves an operator unable to tell which cells drove it."""
        errored_cells = [make_alive_cell(index, alive_cell_indices=[0, 1]) for index in range(2)]
        group = _make_controller(errored_cells)
        for cell in errored_cells:
            cell._mark_as_errored()

        with caplog.at_level(logging.ERROR, logger="miles.ray.train.group"), pytest.raises(NonRetryableError):
            group._check_train_one_attempt(
                snapshot_alive_cells=errored_cells,
                results=[ValueError("Injected failure in train") for _ in errored_cells],
            )

        decision_records = [record.message for record in caplog.records if "decision=give_up" in record.message]
        assert decision_records
        assert all("errored=0,1" in message for message in decision_records)


class TestTrainWithoutAnyCell:
    async def test_train_fails_fast_once_reconcile_has_dropped_every_cell(self):
        """A pool the manager no longer reports can never come back on its own, so retrying only stalls the driver."""
        group = _make_controller([])

        with pytest.raises(NonRetryableError, match="Cannot recover when all cells are dead"):
            await group.train(3, _DUMMY_DATA_PACK)


class TestExportHf:
    async def test_export_stops_once_no_cell_is_left_to_take_it(self):
        """Retrying an export forever would hide the crash behind a run that never finishes the checkpoint."""
        group = _make_failing_controller("export_hf")

        with pytest.raises(NonRetryableError):
            await group.export_hf(3, "/ckpt/hf-3")


class _ActivenessRecordingCell:
    def __init__(self, cell_id: str) -> None:
        self.cell_id = cell_id
        self.cell_index = int(cell_id.rsplit("-", 1)[1])
        self.tracker: ActivenessTracker | None = None
        self.indep_dp_info: IndepDPInfo | None = None
        self.calls: list[tuple[str, bool]] = []

    @property
    def is_alive(self) -> bool:
        return True

    @property
    def is_uninitialized(self) -> bool:
        return False

    @property
    def state_name(self) -> str:
        return "StateAllocatedAlive"

    async def execute(self, fn_name: str, **_kwargs) -> None:
        self.calls.append((fn_name, self.tracker.get().active))

    async def train(self, **_kwargs) -> list[TrainStepOutput]:
        self.calls.append(("train", self.tracker.get().active))
        return [TrainStepOutput(outcome=TrainStepOutcome.NORMAL)]


class TestOffloadOnloadBracketsHealthChecking:
    async def test_health_checks_are_off_for_the_whole_sleep_and_wake_up_window(self):
        """A probe that reaches a sleeping or half-woken worker recycles a perfectly healthy cell."""
        cells = [_ActivenessRecordingCell(f"trainer-actor-{cell_index}") for cell_index in range(2)]
        group = _make_controller(cells)
        for cell in cells:
            cell.tracker = group._health_checker_activeness

        await group.offload()
        assert not group._health_checker_activeness.get().active

        await group.onload()

        assert group._health_checker_activeness.get().active
        for cell in cells:
            assert cell.calls == [("sleep", False), ("wake_up", False)]

    async def test_health_checks_are_on_again_from_the_train_request_that_follows_an_offload(self):
        """The colocated loop never calls onload(): a sleeping worker wakes itself inside train. Checks left off
        report every cell as Unknown for the rest of the run, so a cell that stops answering is never replaced."""
        cells = [_ActivenessRecordingCell(f"trainer-actor-{cell_index}") for cell_index in range(2)]
        group = _make_controller(cells)
        for cell in cells:
            cell.tracker = group._health_checker_activeness
            cell.indep_dp_info = make_indep_dp_info(cell_index=cell.cell_index, alive_cell_indices=[0, 1])

        await group.offload()
        assert not group._health_checker_activeness.get().active

        await asyncio.wait_for(group.train(3, _DUMMY_DATA_PACK), timeout=60)

        # The checks are off during the sleep request and on from the train request that wakes the worker.
        # Each checker waits first_wait again after a resume; a wake-up shorter than that gets no probe.
        for cell in cells:
            assert cell.calls == [("sleep", False), ("train", True)]
        assert group._health_checker_activeness.get().active


class TestMultipleCellsStillTolerateFailures:
    async def test_one_dead_cell_does_not_stop_the_lifecycle_call(self):
        """Fault tolerance depends on surviving cells carrying on without the dead one."""
        cells = [make_alive_cell(index, alive_cell_indices=[0, 1]) for index in range(2)]
        ray.get(get_raw_actor_handles(cells[0])[0].set_fail_methods.remote(["sleep"]))
        group = _make_controller(cells)

        await group.offload()

        assert not cells[0].is_alive
        assert cells[1].is_alive
