import asyncio
import dataclasses
import logging
from typing import Any

import httpx

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient, WorkerType
from miles.backends.training_utils.weight_update.session import check_weight_sync_results
from miles.ray.rollout.server_cell import ServerCell, ServerCellMetadata
from miles.ray.rollout.serving_registry import ServingRegistryFactory
from miles.router.backend import make_router_backend
from miles.utils import async_utils
from miles.utils.context_lock import ContextLock, enforce_lock_discipline, lock_exempt, requires_lock
from miles.utils.ft_utils.health_checker import ActivenessTracker
from miles.utils.retry_utils import retry_until_deadline
from miles.utils.workers.worker_provider.base import BaseWorkerProvider
from miles.utils.workers.worker_spec import HostAndPort

logger = logging.getLogger(__name__)

_DEFAULT_INIT_EXPECTED_NUM_CELLS = 1

WAIT_CELLS_INITIAL_DELAY_SECONDS = 1.0
WAIT_CELLS_MAX_DELAY_SECONDS = 5.0

ABORT_ALL_TIMEOUT_SECONDS = 60.0


async def create_rollout_servers(
    args,
    context_lock: ContextLock,
    *,
    engine_provider: BaseWorkerProvider,
    router_addrs: dict[str, HostAndPort],
) -> dict[str, "RolloutServer"]:
    """Create rollout servers: one per model, each with its own router."""
    config = args.sglang
    router_backend = make_router_backend(args)

    servers: dict[str, RolloutServer] = {}

    for model_cfg in config.models:
        router_addr = router_addrs[model_cfg.name]
        servers[model_cfg.name] = RolloutServer(
            all_server_cells={},
            args=args,
            context_lock=context_lock,
            engine_provider=engine_provider,
            serving_registry=router_backend.serving_registry_factory(
                provider=engine_provider, model_cfg=model_cfg, router_addr=router_addr
            ),
            router_ip=router_addr.host,
            router_port=router_addr.port,
            model_name=model_cfg.name,
            update_weights=model_cfg.update_weights,
            init_expected_num_cells=_compute_init_expected_num_cells(args, engine_provider, model_cfg=model_cfg),
        )

    return servers


def _compute_init_expected_num_cells(args, engine_provider: BaseWorkerProvider, *, model_cfg) -> int:
    declared = args.init_expected_num_cells
    if isinstance(declared, dict):
        declared = declared.get(model_cfg.name)
    if declared is not None:
        return declared
    if (answered := engine_provider.expected_num_cells(group_id=model_cfg.name)) is not None:
        return answered
    return _DEFAULT_INIT_EXPECTED_NUM_CELLS


def _engine_key(cell: ServerCell) -> str:
    return f"{cell.meta.cell_id}@{cell.meta.workers_hash}"


@dataclasses.dataclass
@enforce_lock_discipline
class RolloutServer:
    """A model served behind a shared router, as a dict of cell id -> cell.

    Each RolloutServer represents one model deployed behind a single router.
    """

    all_server_cells: dict[str, ServerCell]
    args: Any
    context_lock: ContextLock
    engine_provider: BaseWorkerProvider
    serving_registry: ServingRegistryFactory
    router_ip: str | None = None
    router_port: int | None = None
    model_name: str = "default"
    update_weights: bool = True
    health_checker_activeness: ActivenessTracker = dataclasses.field(
        default_factory=lambda: ActivenessTracker(active=True)
    )
    init_expected_num_cells: int = 0

    @property
    @requires_lock
    def api_clients(self) -> list[SGLangApiClient]:
        """One client per cell, talking to its primary (node-0) engine."""
        return [cell.api_client for cell in self._cells_by_gpu_offset()]

    @property
    @requires_lock
    def engine_gpu_counts(self) -> list[int]:
        """Per-engine GPU count for all node-0 engines, parallel to ``engines``."""
        return [cell.meta.num_gpus_per_engine for cell in self._cells_by_gpu_offset()]

    @property
    @requires_lock
    def engine_gpu_offsets(self) -> list[int]:
        return [cell.meta.gpu_offset for cell in self._cells_by_gpu_offset()]

    @property
    @requires_lock
    def engine_cell_ids(self) -> list[str]:
        return [cell.meta.cell_id for cell in self._cells_by_gpu_offset()]

    @property
    @requires_lock
    def engine_worker_types(self) -> list[WorkerType]:
        return [cell.meta.worker_type for cell in self._cells_by_gpu_offset()]

    @property
    @requires_lock
    def normal_server_cells(self) -> dict[str, ServerCell]:
        return {cell_id: cell for cell_id, cell in self.all_server_cells.items() if not cell.is_errored}

    @requires_lock
    def _cells_by_gpu_offset(self) -> list[ServerCell]:
        return sorted(self.normal_server_cells.values(), key=lambda cell: cell.meta.gpu_offset)

    @requires_lock
    async def add_cell(self, cell_meta: ServerCellMetadata):
        cell_id = cell_meta.cell_id
        assert cell_id not in self.all_server_cells
        cell = ServerCell(
            args=self.args,
            meta=cell_meta,
            provider=self.engine_provider,
            health_checker_activeness=self.health_checker_activeness.get,
            serving_registry=self.serving_registry.for_worker(
                worker_name=cell_meta.worker_name, api_key=cell_meta.sglang_api_key
            ),
        )
        self.all_server_cells[cell_id] = cell
        if not (self.args.colocate and cell_meta.needs_offload):
            try:
                await cell.init()
            except Exception:
                del self.all_server_cells[cell_id]
                await cell.dispose()
                raise

    @requires_lock
    async def remove_cell(self, cell_id: str):
        logger.info(f"Killing server {cell_id=}...")
        await self.all_server_cells[cell_id].dispose()
        del self.all_server_cells[cell_id]

    @requires_lock
    async def dispose(self) -> None:
        for cell_id in list(self.all_server_cells.keys()):
            await self.remove_cell(cell_id)

    @requires_lock
    async def offload(self, tags: list[str] | None = None):
        return await asyncio.gather(
            *[cell.offload(tags=tags) for cell in self._addressable_cells() if cell.meta.needs_offload]
        )

    @requires_lock
    async def onload(self, tags: list[str] | None = None):
        return await asyncio.gather(
            *[cell.onload(tags=tags) for cell in self._addressable_cells() if cell.meta.needs_offload]
        )

    @requires_lock
    async def pause_generation(self, mode: str):
        cells = self._addressable_cells()
        prefill_and_other = [cell for cell in cells if cell.meta.worker_type != WorkerType.DECODE]
        decode = [cell for cell in cells if cell.meta.worker_type == WorkerType.DECODE]
        results = []
        if prefill_and_other:
            results.extend(await asyncio.gather(*[cell.pause_generation(mode=mode) for cell in prefill_and_other]))
        if decode:
            results.extend(await asyncio.gather(*[cell.pause_generation(mode=mode) for cell in decode]))
        return results

    @requires_lock
    async def continue_generation(self):
        cells = self._addressable_cells()
        prefill_and_other = [cell for cell in cells if cell.meta.worker_type != WorkerType.DECODE]
        decode = [cell for cell in cells if cell.meta.worker_type == WorkerType.DECODE]
        results = []
        if prefill_and_other:
            results.extend(await asyncio.gather(*[cell.continue_generation() for cell in prefill_and_other]))
        if decode:
            results.extend(await asyncio.gather(*[cell.continue_generation() for cell in decode]))
        return results

    @requires_lock
    async def flush_cache(self):
        cells = self._addressable_cells()
        prefill_and_other = [cell for cell in cells if cell.meta.worker_type != WorkerType.DECODE]
        decode = [cell for cell in cells if cell.meta.worker_type == WorkerType.DECODE]
        results = []
        if prefill_and_other:
            results.extend(await asyncio.gather(*[cell.flush_cache() for cell in prefill_and_other]))
        if decode:
            results.extend(await asyncio.gather(*[cell.flush_cache() for cell in decode]))
        return results

    @requires_lock
    def engine_keys(self) -> list[str]:
        """One key per addressable engine; a restarted engine comes back under a new key."""
        return [_engine_key(cell) for cell in self._addressable_cells()]

    @requires_lock
    async def upsert_lora_adapter(self, lora_name: str, lora_path: str) -> dict[str, str | None]:
        """Load the adapter on every addressable engine, replacing a same-name one in place; engine key -> error."""

        async def _upsert(cell: ServerCell) -> str | None:
            try:
                await cell.upsert_lora_adapter(lora_name, lora_path)
            except httpx.HTTPStatusError as error:
                # a value, not a raise: one engine's refusal must not hide what the other engines did
                return f"{error}: {error.response.text}"
            except httpx.HTTPError as error:
                return repr(error)
            return None

        cells = self._addressable_cells()
        errors = await asyncio.gather(*[_upsert(cell) for cell in cells])
        return {_engine_key(cell): error for cell, error in zip(cells, errors, strict=True)}

    @requires_lock
    async def prepare_weight_update(self):
        cells = self._addressable_cells()
        await async_utils.gather_and_raise_first(
            [cell.prepare_weight_update() for cell in cells],
            describe_failure=lambda index: f"Withdrawing cell {cells[index].meta.cell_id} before weight transfer failed",
        )

    @requires_lock
    async def abort_all(self) -> None:
        cells = self._addressable_cells()
        await async_utils.gather_and_raise_first(
            [asyncio.wait_for(cell.abort_all(), timeout=ABORT_ALL_TIMEOUT_SECONDS) for cell in cells],
            describe_failure=lambda index: (
                f"Aborting the generations of cell {cells[index].meta.cell_id} of {self.model_name} failed, so a "
                f"request of the previous orchestration script may still be running on it"
            ),
        )

    @requires_lock
    async def check_weights(
        self,
        action: str,
        allow_quant_error: bool = False,
        selector: str = "all",
        skip_list: list[str] | None = None,
        cell_ids: list[str] | None = None,
    ) -> list[tuple[ServerCellMetadata, Any]]:
        cells = [cell for cell in self._addressable_cells() if cell_ids is None or cell.meta.cell_id in cell_ids]
        bodies = await asyncio.gather(
            *[
                cell.check_weights(
                    action=action, allow_quant_error=allow_quant_error, selector=selector, skip_list=skip_list
                )
                for cell in cells
            ]
        )
        return [(cell.meta, body) for cell, body in zip(cells, bodies, strict=True)]

    @requires_lock
    async def reload_weights_from_disk(self, checkpoint_dir: str, weight_version: str, cell_ids: list[str]) -> None:
        cells = [cell for cell in self._addressable_cells() if cell.meta.cell_id in cell_ids]
        wave = self.args.update_weight_disk_reload_wave or max(1, len(cells))
        results = []
        for start in range(0, len(cells), wave):
            results += await asyncio.gather(
                *[
                    cell.api_client.update_weights_from_disk(model_path=checkpoint_dir, weight_version=weight_version)
                    for cell in cells[start : start + wave]
                ]
            )
        check_weight_sync_results(results, is_lora=False)

    @requires_lock
    def _addressable_cells(self) -> list[ServerCell]:
        return [cell for cell in self.all_server_cells.values() if cell.is_pending_weights_or_serving]

    @lock_exempt
    async def wait_init_expected_num_cells(self, timeout: float = 3600):
        async def _check(remaining_seconds: float) -> None:
            count = self._count_startable_cells()
            if count < self.init_expected_num_cells:
                raise Exception(f"Only {count}/{self.init_expected_num_cells} cells of {self.model_name} are ready")

        await retry_until_deadline(
            _check,
            total_seconds=timeout,
            retry_on=Exception,
            initial_delay=WAIT_CELLS_INITIAL_DELAY_SECONDS,
            max_delay=WAIT_CELLS_MAX_DELAY_SECONDS,
            log_fields=dict(op="wait_init_expected_num_cells", model_name=self.model_name),
        )

    @lock_exempt
    def _count_startable_cells(self) -> int:
        return sum(
            1
            for cell in self.all_server_cells.values()
            if not cell.is_errored
            and ((self.args.colocate and cell.meta.needs_offload) or cell.is_pending_weights_or_serving)
        )
