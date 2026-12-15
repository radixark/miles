"""What the backend-neutral worker manager needs from the cluster backend that runs its workers.

The manager owns pools, cells, generations, ports and liveness; a runtime only knows how to start a cell's
processes on the gpus the manager picked for them, talk to them, and take them down again.
"""

from __future__ import annotations

import abc
from typing import Any


class WorkerProcess(abc.ABC):
    """One launched worker, whatever runs it."""

    @abc.abstractmethod
    async def call(self, method: str, /, **kwargs: Any) -> Any: ...

    @abc.abstractmethod
    def call_without_result(self, method: str, /, **kwargs: Any) -> None: ...

    @abc.abstractmethod
    async def probe_is_dead(self) -> bool: ...

    @property
    @abc.abstractmethod
    def native_handle(self) -> Any:
        """What a driver of this backend calls the worker through natively, e.g. a ray ActorHandle."""
