from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass


@dataclass(frozen=True)
class PendingSave:
    """A checkpoint save whose writes run in the background. ``publish`` runs on every rank once every rank's
    ``futures`` are done; it writes the files that mark the step complete, such as the tracker."""

    futures: list[Future]
    publish: Callable[[], None]


class SaveCellLostError(RuntimeError):
    """A trainer cell failed while saving into a ``save_subdir``; it may still be writing there, so another live cell
    saves the step into a different one."""
