import asyncio
import logging
from argparse import Namespace
from collections.abc import Coroutine, Sequence
from concurrent.futures import Future
from typing import Any

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient, WorkerType
from miles.utils import async_utils

logger = logging.getLogger(__name__)


class _RolloutCellUpdater:
    def __init__(
        self,
        args: Namespace,
        cell_id: str,
        api_client: SGLangApiClient,
        worker_type: WorkerType = WorkerType.REGULAR,
    ) -> None:
        self._args = args
        self.cell_id = cell_id
        self._api_client = api_client
        self.worker_type = worker_type
        self._error: BaseException | None = None

    @property
    def is_errored(self) -> bool:
        return self._error is not None

    def mark_errored(self, error: BaseException) -> None:
        if "weight_update" not in self._args.ft_components:
            raise error

        if self._error is not None:
            logger.warning(f"rollout cell {self.cell_id} failed again, keeping the first error", exc_info=error)
            return
        self._error = error
        logger.error(f"rollout cell {self.cell_id} can no longer be updated", exc_info=error)

    def submit_client_call(self, name: str, **kwargs: Any) -> Future[Any]:
        if self.is_errored:
            done: Future[Any] = Future()
            done.set_result(None)
            return done
        return async_utils.submit(
            self._run_guarded(getattr(self._api_client, name)(**kwargs))
        )  # config-access-exempt: attribute selected at runtime from name

    async def _run_guarded(self, request: Coroutine[Any, Any, Any]) -> object | None:
        try:
            return await asyncio.wait_for(request, timeout=self._args.update_weight_engine_request_timeout)
        except Exception as error:
            self.mark_errored(error)
            return None


def create_rollout_cell_updaters(
    args: Namespace,
    rollout_engines: Sequence[SGLangApiClient],
    engine_cell_ids: Sequence[str],
    *,
    engine_worker_types: Sequence[WorkerType] | None = None,
) -> dict[str, _RolloutCellUpdater]:
    worker_types = (
        engine_worker_types if engine_worker_types is not None else [WorkerType.REGULAR] * len(rollout_engines)
    )
    return {
        cell_id: _RolloutCellUpdater(args=args, cell_id=cell_id, api_client=api_client, worker_type=worker_type)
        for api_client, cell_id, worker_type in zip(rollout_engines, engine_cell_ids, worker_types, strict=True)
    }
