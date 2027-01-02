import asyncio
import logging
import time
from argparse import Namespace
from collections.abc import Coroutine, Sequence
from concurrent.futures import Future
from typing import Any

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.utils import async_utils

logger = logging.getLogger(__name__)


class _RolloutCellUpdater:
    def __init__(
        self, args: Namespace, cell_id: str, api_client: SGLangApiClient, *, deadline: float | None = None
    ) -> None:
        self._args = args
        self.cell_id = cell_id
        self._api_client = api_client
        self._deadline = deadline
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
        timeout = self._args.update_weight_engine_request_timeout
        if self._deadline is not None:
            remaining = self._deadline - time.monotonic()
            if remaining <= 0:
                request.close()
                raise TimeoutError(
                    f"weight-update deadline exceeded before calling RPC on rollout cell {self.cell_id}"
                )
            timeout = min(timeout, remaining)
        try:
            return await asyncio.wait_for(request, timeout=timeout)
        except TimeoutError as error:
            if self._deadline is not None and time.monotonic() >= self._deadline:
                raise
            self.mark_errored(error)
            return None
        except Exception as error:
            self.mark_errored(error)
            return None


def create_rollout_cell_updaters(
    args: Namespace,
    rollout_engines: Sequence[SGLangApiClient],
    engine_cell_ids: Sequence[str],
    *,
    deadline: float | None = None,
) -> dict[str, _RolloutCellUpdater]:
    return {
        cell_id: _RolloutCellUpdater(args=args, cell_id=cell_id, api_client=api_client, deadline=deadline)
        for api_client, cell_id in zip(rollout_engines, engine_cell_ids, strict=True)
    }
