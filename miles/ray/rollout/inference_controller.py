import asyncio
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH, GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient, WorkerType
from miles.ray.rollout.engine_topology_reporter import EngineTopologyReporter
from miles.ray.rollout.eval_fleet import EvalFleetInfo, EvalFleetPin, InferenceControllerEvalFleet
from miles.ray.rollout.rollout_server import RolloutServer, create_rollout_servers
from miles.ray.rollout.router_manager import resolve_router_addrs
from miles.ray.rollout.server_cell import ServerCell, ServerCellMetadata
from miles.utils import async_utils, observers
from miles.utils.args.component_rollout import InferenceRuntimeImmutState
from miles.utils.audit_utils.checksum_utils import (
    ChecksumCollectionFailure,
    diff_inference_engine_checksums,
    merge_inference_engine_ranks,
)
from miles.utils.audit_utils.process_identity import SimpleProcessIdentity
from miles.utils.context_lock import (
    ContextLock,
    acquires_lock,
    enforce_lock_discipline,
    lock_exempt,
    releases_lock,
    requires_lock,
    with_lock,
)
from miles.utils.ft_utils.api_server.models import CellStatus
from miles.utils.init_once import InitOnce, init_once
from miles.utils.logging_utils import configure_logger
from miles.utils.misc import SimpleTicker
from miles.utils.retry_utils import retry
from miles.utils.workers.registration.hub import RegistrationHub
from miles.utils.workers.registration.models import RegistrationSnapshot
from miles.utils.workers.worker_provider.base import BaseWorkerProvider, CellInfo, StopWatchFn
from miles.utils.workers.worker_provider.utils import apply_cell_observation

logger = logging.getLogger(__name__)

TICK_INTERVAL_SECONDS = 5.0
CELL_TICK_TIMEOUT_SECONDS = 120.0
CELLS_READY_POLL_INTERVAL_SECONDS = 2.0
CELLS_READY_TIMEOUT_SECONDS = 3600.0


@enforce_lock_discipline
class InferenceController:
    @lock_exempt
    def __init__(
        self,
        args,
        *,
        engine_provider: BaseWorkerProvider,
        router_providers: Sequence[BaseWorkerProvider],
    ) -> None:
        self._init_once = InitOnce(type(self).__name__)
        self.args = args
        self._engine_provider = engine_provider
        self._router_providers = router_providers
        self.context_lock = ContextLock("InferenceController")
        self.servers: dict[str, RolloutServer] = {}
        self._eval_fleet: InferenceControllerEvalFleet | None = None
        self._watcher_disposers: list[StopWatchFn] = []
        self._ticker: SimpleTicker | None = None
        self._engine_topology_reporter = EngineTopologyReporter()
        self._published_protocol_receipts: dict[tuple[str | None, str], object] = {}
        self._active_weight_update_key: tuple[str | None, str] | None = None

    @lock_exempt
    @init_once
    async def init(self) -> None:
        configure_logger(self.args, source=SimpleProcessIdentity(component="inference_controller"))
        observers.start_process("inference_controller")

        if not self.args.starts_inference_engines:
            return

        await self._engine_provider.init()
        router_addrs = await resolve_router_addrs(self.args, router_providers=self._router_providers)
        self.servers = await create_rollout_servers(
            self.args,
            context_lock=self.context_lock,
            engine_provider=self._engine_provider,
            router_addrs=router_addrs,
        )
        if "eval" in self.servers:
            self._eval_fleet = InferenceControllerEvalFleet(self.args, srv=self.servers["eval"])

        self._watcher_disposers.append(await self._engine_provider.watch_cells(self._reconcile))
        self._ticker = SimpleTicker(self._tick_cells, interval_seconds=TICK_INTERVAL_SECONDS)

        await self.wait_expected_num_cells()

    # -------------------------- take over -----------------------------

    @lock_exempt
    async def is_initialized(self) -> bool:
        return self._init_once.is_initialized()

    @lock_exempt
    async def wait_expected_num_cells(self, timeout: float = CELLS_READY_TIMEOUT_SECONDS) -> None:
        await asyncio.gather(*[srv.wait_init_expected_num_cells(timeout=timeout) for srv in self.servers.values()])

    @with_lock
    async def abort_all(self) -> None:
        await async_utils.gather_and_raise_first([srv.abort_all() for srv in self.servers.values()])

    @with_lock
    async def abort_model(self, *, model_id: str) -> None:
        if not model_id or model_id not in self.servers:
            raise ValueError(f"Unknown inference model for abort: {model_id!r}")
        await self.servers[model_id].abort_all()

    # -------------------------- registration -----------------------------

    @lock_exempt
    async def registration_ingest(self, *, snapshot: RegistrationSnapshot) -> None:
        assert self.servers, (
            f"this inference controller is not ready: reporter {snapshot.reporter_id} announced its cells before "
            f"the orchestration script built this controller's servers, so it does not know yet which models this "
            f"run serves; the reporter announces them again, and they are taken in once the controller is up"
        )
        assert isinstance(provider := self._engine_provider, RegistrationHub), (
            f"run {self.args.run_uuid} deploys its own engines and takes no registration "
            f"(reporter {snapshot.reporter_id})"
        )
        for cell in snapshot.cells:
            assert (
                model_id := cell.info.meta.get("model_id")
            ) in self.servers, (
                f"cell {cell.info.cell_id} serves model {model_id!r}, this run serves {sorted(self.servers)}"
            )
        await provider.ingest(snapshot)

    # -------------------------- rollout lifecycle hooks -----------------------------

    @with_lock
    async def prepare_rollout(self, rollout_id: int, model_id: str | None = None) -> None:
        await self._health_monitoring_resume(model_id)
        await self._engine_topology_reporter.report_if_changed(self.servers, provider=self._engine_provider)

    @with_lock
    async def prepare_eval(self, model_id: str | None = None) -> None:
        await self._health_monitoring_resume(model_id)

    @with_lock
    async def dispose(self) -> None:
        if (ticker := self._ticker) is not None:
            self._ticker = None
            await ticker.dispose()

        for disposer in self._watcher_disposers:
            await disposer()
        self._watcher_disposers = []

        for srv in self.servers.values():
            await srv.dispose()

    # -------------------------- offload/onload -----------------------------

    # TODO may parallelly execute offload/onload across services
    @with_lock
    async def offload(self, tags: list[str] | None = None, *, drain: bool = False) -> None:
        await self._offload(tags=tags, drain=drain)

    @with_lock
    async def onload(self, tags: list[str] | None = None) -> None:
        await self._onload(tags=tags)

    @with_lock
    async def onload_weights(self) -> None:
        if "weight" not in self.args.offload_rollout_level:
            return
        await self._onload(tags=[GPU_MEMORY_TYPE_WEIGHTS])

    @with_lock
    async def onload_kv(self, *, resume_generation: bool = False) -> None:
        await self._onload(tags=[GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_CUDA_GRAPH])
        if resume_generation:
            await asyncio.gather(*[srv.resume_after_offload() for srv in self.servers.values()])

    @with_lock
    async def offload_kv(self, *, drain: bool = False) -> None:
        tags = [GPU_MEMORY_TYPE_CUDA_GRAPH]
        if "kv_cache" in self.args.offload_rollout_level:
            tags.append(GPU_MEMORY_TYPE_KV_CACHE)
        await self._offload(tags=tags, drain=drain)

    @with_lock
    async def offload_weights(self) -> None:
        if "weight" not in self.args.offload_rollout_level:
            return
        await self._offload(tags=[GPU_MEMORY_TYPE_WEIGHTS])

    @requires_lock
    async def _offload(self, tags: list[str] | None, *, drain: bool = False):
        await self._health_monitoring_pause(None)
        if drain:
            await asyncio.gather(*[srv.drain_for_offload() for srv in self.servers.values()])
        for srv in self.servers.values():
            if srv.update_weights:
                # Withdraw while the worker is still healthy, before releasing any region.
                await srv.prepare_weight_update()
            await srv.offload(tags=tags)

    @requires_lock
    async def _onload(self, tags: list[str] | None):
        for srv in self.servers.values():
            await srv.onload(tags)

    # -------------------------- generation pause -----------------------------

    @with_lock
    async def pause_generation(self, mode: str) -> None:
        await asyncio.gather(*[srv.pause_generation(mode=mode) for srv in self.servers.values()])

    @with_lock
    async def continue_generation(self) -> None:
        await asyncio.gather(*[srv.continue_generation() for srv in self.servers.values()])

    @with_lock
    async def flush_cache(self) -> None:
        await asyncio.gather(*[srv.flush_cache() for srv in self.servers.values()])

    @with_lock
    async def get_engine_keys(self, model_name: str) -> list[str]:
        return self.servers[model_name].engine_keys()

    @with_lock
    async def upsert_lora_adapter(self, model_name: str, lora_name: str, lora_path: str) -> dict[str, str | None]:
        return await self.servers[model_name].upsert_lora_adapter(lora_name, lora_path)

    # -------------------------- engine management -----------------------------

    @acquires_lock
    async def start_update_weights(
        self, model_id: str | None = None, receiver_pool: str = "rollout"
    ) -> "UpdatableEngines":
        """Return engines eligible for weight updates."""
        if receiver_pool not in {"rollout", "eval"}:
            raise ValueError(f"Unknown receiver pool: {receiver_pool!r}")
        if receiver_pool == "eval":
            if self._eval_fleet is None:
                raise ValueError("This run has no dedicated eval pool")
            if model_id is not None:
                raise ValueError("Dedicated eval synchronization does not select a training model")
            model_id = "eval"
        await self._health_monitoring_pause(model_id)
        await self._ensure_cells_ready(model_id=model_id)

        update_key = (model_id, receiver_pool)
        srv = self._get_updatable_server(model_id=model_id, receiver_pool=receiver_pool)
        if not srv:
            self._active_weight_update_key = update_key
            return UpdatableEngines(
                rollout_engines=[],
                engine_gpu_counts=[],
                engine_gpu_offsets=[],
                engine_cell_ids=[],
                snapshot_cell_id_to_hashes={},
                receiver_pool=receiver_pool,
                published_protocol_receipt=self._published_protocol_receipts.get(update_key),
            )

        await srv.prepare_weight_update()
        self._active_weight_update_key = update_key
        return UpdatableEngines(
            rollout_engines=srv.api_clients,
            engine_gpu_counts=srv.engine_gpu_counts,
            engine_gpu_offsets=srv.engine_gpu_offsets,
            engine_cell_ids=srv.engine_cell_ids,
            snapshot_cell_id_to_hashes={
                cell_id: cell.meta.workers_hash for cell_id, cell in srv.normal_server_cells.items()
            },
            receiver_pool=receiver_pool,
            engine_worker_types=srv.engine_worker_types,
            published_protocol_receipt=self._published_protocol_receipts.get(update_key),
            kv_offloaded_cell_ids=frozenset(
                cell_id for cell_id, cell in srv.normal_server_cells.items() if self.args.colocate and cell.kv_released
            ),
        )

    @lock_exempt
    async def abort_update_weights(self) -> None:
        update_key, self._active_weight_update_key = self._active_weight_update_key, None
        if update_key is not None:
            self._published_protocol_receipts.pop(update_key, None)
        self.context_lock.release_if_detached()

    @releases_lock
    async def end_update_weights(
        self,
        snapshot_cell_id_to_hashes: dict[str, str],
        failed_cell_ids: Sequence[str],
        checksum_model_id: str | None = None,
        collect_checksums: bool = False,
        weight_version: str | None = None,
        replay_checkpoint_dir: str | None = None,
        replay_weight_version: str | None = None,
        published_protocol_receipt: object | None = None,
    ) -> list[tuple[ServerCellMetadata, Any]] | ChecksumCollectionFailure:
        update_key, self._active_weight_update_key = self._active_weight_update_key, None
        try:
            updated_cell_ids = sorted(set(snapshot_cell_id_to_hashes) - set(failed_cell_ids))
            if replay_checkpoint_dir is not None:
                assert replay_weight_version is not None
                async with asyncio.timeout(self.args.check_weight_update_replay_timeout):
                    await self._check_weight_update_replay(
                        model_id=checksum_model_id,
                        cell_ids=updated_cell_ids,
                        checkpoint_dir=replay_checkpoint_dir,
                        weight_version=replay_weight_version,
                    )

            checksum_results: list[tuple[ServerCellMetadata, Any]] | ChecksumCollectionFailure = []
            if collect_checksums:
                try:
                    async with asyncio.timeout(self.args.update_weight_engine_request_timeout):
                        checksum_results = await self._collect_update_checksums(
                            model_id=checksum_model_id, cell_ids=updated_cell_ids
                        )
                except Exception as error:
                    logger.exception("Could not collect inference engine checksum observation")
                    checksum_results = ChecksumCollectionFailure(reason=repr(error))

            cells = [
                (cell_id, cell)
                for srv in self.servers.values()
                for cell_id, cell in srv.all_server_cells.items()
                if cell_id in snapshot_cell_id_to_hashes
                and snapshot_cell_id_to_hashes[cell_id] == cell.meta.workers_hash
            ]

            async def finish_cell(cell_id: str, cell: ServerCell) -> None:
                if cell_id in failed_cell_ids:
                    await cell.mark_errored()
                elif cell.is_pending_weights:
                    try:
                        await cell.mark_weights_ready(weight_version=weight_version)
                    except BaseException as error:
                        try:
                            await cell.mark_errored()
                        except Exception as cleanup_error:
                            error.add_note(
                                f"Cleaning up cell {cell_id} after admission failure also failed: {cleanup_error!r}"
                            )
                        raise

            await async_utils.gather_and_raise_first(
                [finish_cell(cell_id, cell) for cell_id, cell in cells],
                describe_failure=lambda index: f"Completing weight update for cell {cells[index][0]} failed",
            )
        except BaseException:
            if update_key is not None:
                self._published_protocol_receipts.pop(update_key, None)
            raise

        if update_key is not None:
            if published_protocol_receipt is not None and weight_version is not None and not failed_cell_ids:
                self._published_protocol_receipts[update_key] = published_protocol_receipt
            else:
                self._published_protocol_receipts.pop(update_key, None)

        return checksum_results

    @requires_lock
    async def _check_weight_update_replay(
        self, *, model_id: str | None, cell_ids: list[str], checkpoint_dir: str, weight_version: str
    ) -> None:
        """Reload the version the trainer just synced through the engines' standard load path and require that
        nothing their kernels read changes: the transfer protocol and the loader must produce the same bytes."""
        srv = self._get_updatable_server(model_id=model_id)
        assert srv is not None, "a weight-update replay check needs the engines that were updated"

        async def kernel_state() -> dict[str, dict[str, str]]:
            bodies = await srv.check_weights(
                action="kernel_state_checksum", selector=self.args.check_weight_update_selector, cell_ids=cell_ids
            )
            return {meta.cell_id: merge_inference_engine_ranks(body) for meta, body in bodies}

        synced = await kernel_state()
        await srv.reload_weights_from_disk(checkpoint_dir, weight_version, cell_ids)
        reloaded = await kernel_state()

        assert (
            synced.keys() == reloaded.keys()
        ), f"cells changed during the replay: {sorted(synced)} -> {sorted(reloaded)}"
        mismatches = {
            cell_id: names
            for cell_id in synced
            if (names := diff_inference_engine_checksums(reloaded[cell_id], synced[cell_id]))
        }
        if mismatches:
            raise RuntimeError(
                f"Weight update to version {weight_version} left the engines with different bytes than a reload "
                f"of the same weights from {checkpoint_dir}: "
                + "; ".join(
                    f"cell {cell_id}: {len(names)} tensors differ, e.g. {names[:20]}"
                    for cell_id, names in mismatches.items()
                )
            )

        logger.info(
            f"Weight update replay check passed for version {weight_version}: "
            f"{sum(len(checksums) for checksums in synced.values())} tensors on {len(synced)} cells"
        )

    @requires_lock
    async def _collect_update_checksums(
        self, *, model_id: str | None, cell_ids: list[str]
    ) -> list[tuple[ServerCellMetadata, Any]]:
        srv = self._get_updatable_server(model_id=model_id)
        if srv is None:
            return []
        return await retry(
            lambda _: srv.check_weights(action="checksum", cell_ids=cell_ids),
            initial_delay=2.0,
            max_delay=2.0,
        )

    @requires_lock
    async def _ensure_cells_ready(self, model_id: str | None = None) -> None:
        deadline = time.monotonic() + CELLS_READY_TIMEOUT_SECONDS
        while True:
            cells = [
                cell for srv in self._get_servers_of_model_id(model_id) for cell in srv.normal_server_cells.values()
            ]
            if self.args.colocate:
                await asyncio.gather(*[cell.init() for cell in cells if cell.is_uninitialized])
            pending = [cell for cell in cells if not cell.is_pending_weights_or_serving]
            if not pending:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out after {CELLS_READY_TIMEOUT_SECONDS}s waiting for "
                    f"{len(pending)}/{len(cells)} cells to become ready"
                )
            logger.info(f"Waiting for {len(pending)}/{len(cells)} cells to become ready...")
            async with self.context_lock.with_released():
                await asyncio.sleep(CELLS_READY_POLL_INTERVAL_SECONDS)

    @requires_lock
    def _get_servers_of_model_id(self, model_id: str | None) -> list[RolloutServer]:
        if model_id is None:
            return list(self.servers.values())
        srv = self.servers.get(model_id)
        assert srv is not None, f"No server for model_id {model_id!r}, known ids: {sorted(self.servers)}"
        return [srv]

    @requires_lock
    def _get_updatable_server(
        self, model_id: str | None = None, receiver_pool: str = "rollout"
    ) -> RolloutServer | None:
        if model_id is not None:
            [srv] = self._get_servers_of_model_id(model_id)
            # Explicit eval selection is admitted above; ordinary updates keep eval frozen.
            assert (
                srv.update_weights or receiver_pool == "eval"
            ), f"Server for model_id {model_id!r} is frozen (update_weights=False)"
            return srv

        updatable = [srv for srv in self.servers.values() if srv.update_weights]
        match updatable:
            case []:
                return None
            case [srv]:
                return srv
            case _:
                raise ValueError(
                    f"Multiple servers have update_weights=True: {[srv.model_name for srv in updatable]}. "
                    f"Pass model_id to update exactly one of them."
                )

    # -------------------------- eval fleet -----------------------------

    @lock_exempt
    async def get_eval_fleet_info(self) -> EvalFleetInfo | None:
        return await self._eval_fleet.info() if self._eval_fleet is not None else None

    @lock_exempt
    async def pin_eval_fleet(self, checkpoint_dir: str, weight_version: str) -> EvalFleetPin:
        assert (
            self._eval_fleet is not None
        ), "this run deploys no eval fleet, so nothing asked this controller to pin one"
        return await self._eval_fleet.pin(checkpoint_dir=checkpoint_dir, weight_version=weight_version)

    @lock_exempt
    async def check_eval_fleet_version(self, weight_version: str) -> EvalFleetPin:
        """Check the already-synchronized eval pool without loading a checkpoint."""
        if self._eval_fleet is None:
            raise ValueError("This run has no dedicated eval fleet")
        return await self._eval_fleet.check_version(weight_version)

    # -------------------------- misc APIs -----------------------------

    @with_lock
    async def get_inference_runtime_immut_state(self) -> InferenceRuntimeImmutState:
        engine_gpu_counts = [
            count for name, srv in self.servers.items() if name != "eval" for count in srv.engine_gpu_counts
        ]
        eval_srv = self.servers.get("eval")
        return InferenceRuntimeImmutState(
            engine_count=len(engine_gpu_counts),
            gpu_count=sum(engine_gpu_counts),
            eval_engine_count=len(eval_srv.engine_gpu_counts) if eval_srv is not None else 0,
        )

    @lock_exempt
    async def get_cell_statuses(self) -> dict[str, CellStatus]:
        return {
            cell_id: cell.cell_status()
            for srv in list(self.servers.values())
            for cell_id, cell in list(srv.all_server_cells.items())
        }

    @with_lock
    async def check_weights(
        self,
        action: str,
        allow_quant_error: bool = False,
        selector: str = "all",
        skip_list: list[str] | None = None,
        model_id: str | None = None,
        cell_ids: list[str] | None = None,
    ) -> list[tuple[ServerCellMetadata, Any]]:
        # Only the updatable model is re-synced; a frozen model would always mismatch.
        srv = self._get_updatable_server(model_id=model_id)
        if srv is None:
            return []
        return await srv.check_weights(
            action=action,
            allow_quant_error=allow_quant_error,
            selector=selector,
            skip_list=skip_list,
            cell_ids=cell_ids,
        )

    # -------------------------- tick -----------------------------

    @with_lock
    async def _tick_cells(self) -> None:
        cells = [cell for srv in list(self.servers.values()) for cell in list(srv.all_server_cells.values())]
        results = await asyncio.gather(
            *[asyncio.wait_for(cell.tick(), timeout=CELL_TICK_TIMEOUT_SECONDS) for cell in cells],
            return_exceptions=True,
        )
        for cell, result in zip(cells, results, strict=True):
            if isinstance(result, BaseException):
                logger.error(f"Ticking cell {cell.meta.cell_id} failed", exc_info=result)

    # -------------------------- reconcile -----------------------------

    @with_lock
    async def _reconcile(self, cell_id: str, observed: CellInfo | None) -> None:
        actual_srv: RolloutServer | None = None
        actual_cell: ServerCell | None = None
        for srv in self.servers.values():
            if (c := srv.all_server_cells.get(cell_id)) is not None:
                actual_srv, actual_cell = srv, c
                break

        async def _add(_cell_id: str, observed_info: CellInfo) -> None:
            observed_cell_meta = _compute_server_cell_meta_from_info(observed_info)
            await self.servers[observed_cell_meta.model_id].add_cell(observed_cell_meta)

        async def _remove(remove_cell_id: str) -> None:
            await actual_srv.remove_cell(remove_cell_id)

        await apply_cell_observation(
            cell_id=cell_id,
            observed=observed,
            actual_workers_hash=actual_cell.meta.workers_hash if actual_cell is not None else None,
            add=_add,
            remove=_remove,
        )

    # -------------------------- utils -----------------------------

    @requires_lock
    async def _health_monitoring_pause(self, model_id: str | None) -> None:
        for srv in self._get_servers_of_model_id(model_id):
            srv.health_checker_activeness.bump_active(False)

    @requires_lock
    async def _health_monitoring_resume(self, model_id: str | None) -> None:
        for srv in self._get_servers_of_model_id(model_id):
            srv.health_checker_activeness.bump_active(True)


@dataclass(frozen=True)
class UpdatableEngines:
    rollout_engines: list[SGLangApiClient]
    engine_gpu_counts: list[int]
    engine_gpu_offsets: list[int]
    engine_cell_ids: list[str]
    snapshot_cell_id_to_hashes: dict[str, str]
    receiver_pool: str = "rollout"
    engine_worker_types: list[WorkerType] | None = None
    kv_offloaded_cell_ids: frozenset[str] = frozenset()
    published_protocol_receipt: object | None = None

    def __post_init__(self) -> None:
        num_engines = len(self.rollout_engines)
        assert (
            len(self.engine_gpu_counts) == len(self.engine_gpu_offsets) == len(self.engine_cell_ids) == num_engines
        ), "Per-engine metadata lists must be aligned with the rollout engines"
        if self.engine_worker_types is not None:
            assert (
                len(self.engine_worker_types) == num_engines
            ), "engine_worker_types must be aligned with the rollout engines"
        assert len(set(self.engine_cell_ids)) == num_engines, "Each engine must name its own cell"
        assert set(self.snapshot_cell_id_to_hashes) == set(
            self.engine_cell_ids
        ), "The generation snapshot must cover exactly these engines"
        assert all(
            type(count) is int and count > 0 for count in self.engine_gpu_counts
        ), f"Engine GPU counts include a value which cannot be updated: {self.engine_gpu_counts}"

    def __getitem__(self, s: slice) -> "UpdatableEngines":
        cell_ids = self.engine_cell_ids[s]
        return UpdatableEngines(
            rollout_engines=self.rollout_engines[s],
            engine_gpu_counts=self.engine_gpu_counts[s],
            engine_gpu_offsets=self.engine_gpu_offsets[s],
            engine_cell_ids=cell_ids,
            snapshot_cell_id_to_hashes={c: self.snapshot_cell_id_to_hashes[c] for c in cell_ids},
            receiver_pool=self.receiver_pool,
            kv_offloaded_cell_ids=self.kv_offloaded_cell_ids.intersection(cell_ids),
            engine_worker_types=None if self.engine_worker_types is None else self.engine_worker_types[s],
            published_protocol_receipt=self.published_protocol_receipt,
        )


# TODO may move and generalize later
def _compute_server_cell_meta_from_info(info: CellInfo) -> ServerCellMetadata:
    return ServerCellMetadata(
        model_id=info.meta["model_id"],
        worker_type=info.meta["worker_type"],
        cell_id=info.cell_id,
        num_gpus_per_engine=info.meta["num_gpus_per_engine"],
        gpu_offset=info.meta["gpu_offset"],
        sglang_api_key=info.meta["sglang_api_key"],
        # a custom worker provider written before admin keys may publish none
        sglang_admin_api_key=info.meta.get("sglang_admin_api_key"),
        worker_name=info.worker_names[0],
        needs_offload=info.meta["needs_offload"],
        update_weights=info.meta["update_weights"],
        health_check_timeout_seconds=info.meta["health_check_timeout_seconds"],
        workers_hash=info.workers_hash,
    )
