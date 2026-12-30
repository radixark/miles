import asyncio
from types import SimpleNamespace

import pytest

from miles.ray.train.group import TrainerController
from miles.utils.retry_utils import NonRetryableError


class FakeCell:
    def __init__(self, cell_id: str, *, results=None, error: BaseException | None = None, hangs: bool = False) -> None:
        self.cell_id = cell_id
        self.hangs = hangs
        self.is_alive = True
        self.results = results if results is not None else [True, True]
        self.error = error
        self.calls: list[tuple[str, dict]] = []

    async def execute(self, fn_name: str, *, timeout: float | None = None, **kwargs):
        self.calls.append((fn_name, kwargs))
        if self.hangs:
            await asyncio.wait_for(asyncio.Event().wait(), timeout=timeout)
        if self.error is not None:
            raise self.error
        return self.results


def _controller(saving_cell: FakeCell | None, *, cells: list[FakeCell]) -> TrainerController:
    controller = object.__new__(TrainerController)
    controller._trainer_id = "actor"
    controller.args = SimpleNamespace(save_finalize_timeout_s=0.05)
    controller._pending_save_cell = saving_cell
    controller._cells_by_id = {cell.cell_id: cell for cell in cells}
    controller._raise_if_no_cell_can_recover = lambda **_kwargs: None
    return controller


@pytest.mark.parametrize("subdir", [None, "attempt"])
@pytest.mark.parametrize("results, exported", [([True, True], True), ([False, True], False), ([], False)])
async def test_periodic_export_requires_success_on_every_rank(subdir, results, exported):
    cell = FakeCell("c0", results=results)
    cell.cell_index = 0
    controller = _controller(None, cells=[cell])
    assert await controller.save_model(4, save_subdir=subdir) is exported
    assert controller._pending_save_cell is cell


class TestFinalizeSave:
    async def test_nothing_pending_is_finished(self):
        assert await _controller(None, cells=[]).finalize_save() == "finished"

    async def test_finalize_runs_on_the_cell_that_saved(self):
        saving, other = FakeCell("c0", results=[False, False]), FakeCell("c1")
        controller = _controller(saving, cells=[saving, other])

        assert await controller.finalize_save(wait=False) == "writing"
        saving.results = [True, True]
        assert await controller.finalize_save(wait=False) == "finished"

        assert saving.calls == [("finalize_save", {"wait": False})] * 2
        assert other.calls == []
        assert await controller.finalize_save() == "finished"

    async def test_a_dead_cell_loses_its_save_without_raising(self):
        saving = FakeCell("c0")
        saving.is_alive = False
        controller = _controller(saving, cells=[saving])

        assert await controller.finalize_save() == "lost"
        assert await controller.finalize_save() == "finished", "a lost save is reported once, then nothing is pending"

    async def test_a_replaced_cell_loses_its_save_even_while_it_reads_as_alive(self):
        """A replaced cell is disposed, not torn down, so is_alive alone cannot tell."""
        saving, replacement = FakeCell("c0"), FakeCell("c0")
        controller = _controller(saving, cells=[replacement])

        assert await controller.finalize_save() == "lost"
        assert saving.calls == []

    async def test_a_failed_finalize_loses_the_save(self):
        saving = FakeCell("c0", error=RuntimeError("checkpoint write failed"))
        controller = _controller(saving, cells=[saving])

        assert await controller.finalize_save() == "lost"

    @pytest.mark.parametrize("wait", [True, False])
    async def test_a_finalize_that_never_returns_loses_the_save_after_the_timeout(self, wait):
        """A poll that finds the write done publishes it; a hung storage there would otherwise wedge the run."""
        saving = FakeCell("c0", hangs=True)
        controller = _controller(saving, cells=[saving])

        assert await asyncio.wait_for(controller.finalize_save(wait=wait), timeout=10) == "lost"

    async def test_no_cell_left_to_recover_still_ends_the_run(self):
        saving = FakeCell("c0", error=NonRetryableError("No alive cells"))
        controller = _controller(saving, cells=[saving])

        with pytest.raises(NonRetryableError):
            await controller.finalize_save()
