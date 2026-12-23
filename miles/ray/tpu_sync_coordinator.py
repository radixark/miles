"""Orchestrator-owned control plane for google/tpu-sync weight updates.

``TpuSyncCoordinator`` owns the ``RaidenController``, its RPC server, and the rollout
engine session lifecycle. Its blocking session calls and transfer-plan waits run on a
dedicated single-worker thread so the orchestrator's event loop stays responsive.

Public surface is intentionally narrow (``controller_address``, ``can_overlap``, ``in_flight``, ``publish``, ``close``)
so V1 Raiden details stay contained inside this module.
"""

from __future__ import annotations

import asyncio
import logging
import random
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from miles.backends.training_utils.weight_update.protocols.tpu_sync import (
    _controller_module,
    _engine_job_name,
    _unit_id,
)
from miles.backends.training_utils.weight_update.rollout_cell_updater import (
    _RolloutCellUpdater,
    create_rollout_cell_updaters,
)
from miles.backends.training_utils.weight_update.session import (
    begin_weight_update,
    end_weight_update,
    maybe_pause_engines,
    maybe_resume_engines,
    set_weight_version,
    weight_update_selector,
)
from miles.ray.rollout.inference_controller import UpdatableEngines
from miles.ray.train_actor import StagedWeights, WeightUpdateOutput
from miles.utils import async_utils
from miles.utils.misc import NodeProbeMixin

logger = logging.getLogger(__name__)


class TpuSyncCoordinator:
    """Owns the tpu-sync controller and rollout engine session for one training driver."""

    def __init__(self, args: Any) -> None:
        self._args = args
        self._parallelism = args.tpu_sync_parallelism
        self._group_size = args.tpu_sync_group_size
        self._registration_timeout_s = args.tpu_sync_registration_timeout
        self._release_staging_hbm = args.tpu_sync_release_staging_hbm
        self._request_timeout_s = args.update_weight_engine_request_timeout
        self._update_weights_timeout_s = args.update_weights_timeout

        self._lock = threading.Lock()
        self._controller: Any = None
        self._controller_server: Any = None
        self._controller_address: str | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tpu-sync-coordinator")
        self._initialized_cell_hashes: dict[str, str] = {}
        self._last_completed_cell_hashes: dict[str, str] | None = None
        self._registered_manifest: tuple[tuple[str, tuple[int, ...], str], ...] | None = None
        self._sync_counter = 0
        self._in_flight = False
        self._poisoned = False
        self._closed = False

    @property
    def controller_address(self) -> str:
        """Return ``host:port`` for the controller RPC server, starting it on first access."""
        return self._ensure_started()

    @property
    def in_flight(self) -> bool:
        """Return whether a publish worker call is currently queued or running."""
        with self._lock:
            return self._in_flight

    def can_overlap(self, info: UpdatableEngines) -> bool:
        """Return whether ``info`` has a completed cached transfer plan so the trainer may D2H and unbind first."""
        with self._lock:
            return (
                not self._closed
                and not self._poisoned
                and not self._in_flight
                and bool(info.snapshot_cell_id_to_hashes)
                and self._last_completed_cell_hashes == info.snapshot_cell_id_to_hashes
            )

    async def publish(
        self,
        info: UpdatableEngines,
        staged: StagedWeights,
        *,
        weight_version: int,
        timeout_s: float | None = None,
    ) -> WeightUpdateOutput:
        """Transfer previously staged trainer weights to ``info`` and apply ``weight_version``."""
        with self._lock:
            self._check_usable_locked()
            if self._in_flight:
                raise RuntimeError("[tpu-sync] a publish is already in flight")
            self._in_flight = True
        cf_future = None
        try:
            self._ensure_started()
            budget_s = self._update_weights_timeout_s if timeout_s is None else timeout_s
            deadline = time.monotonic() + budget_s
            loop = asyncio.get_running_loop()
            cf_future = self._executor.submit(self._publish_sync, info, staged, weight_version, deadline)
            future = asyncio.wrap_future(cf_future, loop=loop)
        except BaseException:
            not_started = cf_future is None or cf_future.cancel() or cf_future.cancelled()
            with self._lock:
                if not_started:
                    self._in_flight = False
                elif self._in_flight:
                    self._poisoned = True
            raise
        try:
            return await future
        except asyncio.CancelledError:
            # A running worker thread cannot be interrupted; poison immediately so no later stage
            # proceeds and callers can keep staged weights and the engine update lock intact until exit.
            not_started = cf_future.cancel() or cf_future.cancelled()
            with self._lock:
                if not_started:
                    self._in_flight = False
                elif self._in_flight:
                    self._poisoned = True
            raise

    def close(self) -> None:
        """Stop the controller RPC server and worker thread (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            server, self._controller_server = self._controller_server, None
            self._controller = None
            self._controller_address = None
            wait = not self._poisoned and not self._in_flight
        if server is not None:
            server.stop()
        self._executor.shutdown(wait=wait, cancel_futures=True)

    def _check_usable_locked(self) -> None:
        if self._closed:
            raise RuntimeError("[tpu-sync] coordinator is closed")
        if self._poisoned:
            raise RuntimeError(
                "[tpu-sync] coordinator is poisoned after a transfer timeout or cancellation; "
                "further syncs are disallowed"
            )

    def _ensure_started(self) -> str:
        with self._lock:
            self._check_usable_locked()
            if self._controller_address is not None:
                return self._controller_address
            module = _controller_module()
            controller = module.RaidenController(port=0)
            server = module.RaidenControllerServer(controller)
            port = server.start()
            address = f"{NodeProbeMixin._get_node_ip()}:{port}"
            self._controller = controller
            self._controller_server = server
            self._controller_address = address
            logger.info("[tpu-sync] RaidenController started at %s", address)
            return address

    def _publish_sync(
        self,
        info: UpdatableEngines,
        staged: StagedWeights,
        weight_version: int,
        deadline: float,
    ) -> WeightUpdateOutput:
        try:
            return self._run_session(info, staged, weight_version, deadline=deadline)
        finally:
            with self._lock:
                self._in_flight = False

    def _poison(self) -> None:
        with self._lock:
            self._poisoned = True
            self._last_completed_cell_hashes = None

    def _remaining_timeout(self, deadline: float, *, sync_uuid: int, stage: str) -> float:
        with self._lock:
            self._check_usable_locked()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"[tpu-sync] sync#{sync_uuid} exceeded update_weights_timeout before {stage}; "
                "coordinator is poisoned and no further syncs are allowed"
            )
        return remaining

    def _pause_and_begin(self, updaters: list[_RolloutCellUpdater], *, sync_uuid: int, deadline: float) -> float:
        t0 = time.perf_counter()
        self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="pause_generation")
        maybe_pause_engines(self._args, updaters)
        self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="begin_weight_update")
        begin_weight_update(
            updaters,
            weight_update_selector(enable_mtp_training=self._args.enable_mtp_training),
            sync_base=True,
        )
        return time.perf_counter() - t0

    def _wait_and_transfer(
        self,
        updaters: list[_RolloutCellUpdater],
        num_trainer_ranks: int,
        engine_tp_sizes: dict[str, int],
        *,
        sync_uuid: int,
        deadline: float,
        skip_d2h: bool,
    ) -> tuple[float, float]:
        reg_timeout_s = min(
            self._registration_timeout_s,
            self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="wait_registered"),
        )
        t_reg0 = time.perf_counter()
        self._wait_registered(updaters, num_trainer_ranks, engine_tp_sizes, timeout_s=reg_timeout_s)
        reg_s = time.perf_counter() - t_reg0

        xfer_timeout_s = min(
            self._request_timeout_s,
            self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="start_transfer"),
        )
        t_xfer0 = time.perf_counter()
        self._execute_transfer(
            updaters,
            num_trainer_ranks,
            engine_tp_sizes,
            sync_uuid=sync_uuid,
            timeout_s=xfer_timeout_s,
            skip_d2h=skip_d2h,
        )
        return reg_s, time.perf_counter() - t_xfer0

    def _install_and_finalize(
        self,
        all_updaters: list[_RolloutCellUpdater],
        updaters: list[_RolloutCellUpdater],
        *,
        sync_uuid: int,
        weight_version: int,
        deadline: float,
    ) -> tuple[float, float]:
        install_timeout_s = min(
            self._request_timeout_s,
            self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="tpu_sync.install"),
        )
        t_inst0 = time.perf_counter()
        _call_engines(
            updaters,
            "tpu_sync.install",
            lambda _updater: {"sync_uuid": sync_uuid, "timeout_s": install_timeout_s},
            flush_cache=False,
        )
        updaters = _require_alive(all_updaters, stage="tpu_sync.install")
        inst_s = time.perf_counter() - t_inst0

        t_fin0 = time.perf_counter()
        self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="end_weight_update")
        end_weight_update(updaters)
        self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="set_weight_version")
        set_weight_version(updaters, weight_version)
        self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="resume_engines")
        maybe_resume_engines(self._args, all_updaters)
        return inst_s, time.perf_counter() - t_fin0

    def _run_session(
        self,
        info: UpdatableEngines,
        staged: StagedWeights,
        weight_version: int,
        *,
        deadline: float,
    ) -> WeightUpdateOutput:
        all_updaters = list(
            create_rollout_cell_updaters(
                self._args, info.rollout_engines, info.engine_cell_ids, deadline=deadline
            ).values()
        )
        if not all_updaters:
            raise RuntimeError("[tpu-sync] no healthy rollout engines available for weight sync")
        skip_d2h = staged.skip_d2h
        plan_matches = (
            self._registered_manifest == staged.manifest
            and self._last_completed_cell_hashes == info.snapshot_cell_id_to_hashes
            and self._initialized_cell_hashes == info.snapshot_cell_id_to_hashes
        )
        if skip_d2h and not plan_matches:
            raise RuntimeError(
                "[tpu-sync] skip_d2h requires a prior completed transfer with matching manifest and rollout topology"
            )
        transfer_first = skip_d2h and not self._release_staging_hbm
        engine_tp_sizes = dict(zip(info.engine_cell_ids, info.engine_gpu_counts, strict=True))
        self._sync_counter += 1
        sync_uuid = self._sync_counter

        t0 = time.perf_counter()
        succeeded = False
        try:
            if transfer_first:
                # Transfer lands in rollout host DRAM only (auto_h2d=False); keep generation running until install.
                init_s = 0.0
                prep_s = 0.0
                reg_s, xfer_s = self._wait_and_transfer(
                    all_updaters,
                    staged.num_trainer_ranks,
                    engine_tp_sizes,
                    sync_uuid=sync_uuid,
                    deadline=deadline,
                    skip_d2h=True,
                )
                t_pause_wall0 = time.perf_counter()
                pause_s = self._pause_and_begin(all_updaters, sync_uuid=sync_uuid, deadline=deadline)
                updaters = _require_alive(all_updaters, stage="begin_weight_update")
                inst_s, fin_s = self._install_and_finalize(
                    all_updaters, updaters, sync_uuid=sync_uuid, weight_version=weight_version, deadline=deadline
                )
                paused_wall_s = time.perf_counter() - t_pause_wall0
            else:
                t_pause_wall0 = time.perf_counter()
                pause_s = self._pause_and_begin(all_updaters, sync_uuid=sync_uuid, deadline=deadline)
                updaters, init_s, prep_s = self._prepare_receivers(
                    all_updaters, info, staged, sync_uuid=sync_uuid, deadline=deadline
                )
                reg_s, xfer_s = self._wait_and_transfer(
                    updaters,
                    staged.num_trainer_ranks,
                    engine_tp_sizes,
                    sync_uuid=sync_uuid,
                    deadline=deadline,
                    skip_d2h=skip_d2h,
                )
                inst_s, fin_s = self._install_and_finalize(
                    all_updaters, updaters, sync_uuid=sync_uuid, weight_version=weight_version, deadline=deadline
                )
                paused_wall_s = time.perf_counter() - t_pause_wall0
            succeeded = True
        except TimeoutError:
            # Fail-stop even when "weight_update" FT is enabled: once a transfer or overall deadline expires,
            # an in-flight push could still read single-buffered host staging memory or leave receivers mixed.
            self._poison()
            raise
        finally:
            # Leave engines paused on failure after begin_weight_update(): quantized engine weights (e.g. FP8)
            # may be invalidated until end_weight_update() succeeds.
            any_errored = False
            for updater in all_updaters:
                if updater.is_errored:
                    any_errored = True
                    self._initialized_cell_hashes.pop(updater.cell_id, None)
            if not succeeded or any_errored:
                with self._lock:
                    self._last_completed_cell_hashes = None

        failed_cell_ids = tuple(updater.cell_id for updater in all_updaters if updater.is_errored)
        if not failed_cell_ids:
            with self._lock:
                self._last_completed_cell_hashes = dict(info.snapshot_cell_id_to_hashes)
        metrics: tuple[tuple[str, float], ...] = (
            ("tpu_sync/pause_s", pause_s),
            ("tpu_sync/init_receiver_s", init_s),
            ("tpu_sync/prepare_receive_s", prep_s),
            ("tpu_sync/registration_s", reg_s),
            ("tpu_sync/d2h_net_s", xfer_s),
            ("tpu_sync/engine_install_s", inst_s),
            ("tpu_sync/finalize_s", fin_s),
        )
        if skip_d2h:
            metrics = (*metrics, ("tpu_sync/rollout_paused_wall_s", paused_wall_s))
        logger.info(
            "[tpu-sync] sync#%d version=%d engines=%d/%d skip_d2h=%s transfer_first=%s total=%.3fs "
            "paused_wall=%.3fs (pause=%.3fs init=%.3fs prep=%.3fs reg=%.3fs xfer=%.3fs install=%.3fs finalize=%.3fs)",
            sync_uuid,
            weight_version,
            len(all_updaters) - len(failed_cell_ids),
            len(all_updaters),
            skip_d2h,
            transfer_first,
            time.perf_counter() - t0,
            paused_wall_s,
            pause_s,
            init_s,
            prep_s,
            reg_s,
            xfer_s,
            inst_s,
            fin_s,
        )
        return WeightUpdateOutput(weight_version=weight_version, failed_cell_ids=failed_cell_ids, metrics=metrics)

    def _prepare_receivers(
        self,
        all_updaters: list[_RolloutCellUpdater],
        info: UpdatableEngines,
        staged: StagedWeights,
        *,
        sync_uuid: int,
        deadline: float,
    ) -> tuple[list[_RolloutCellUpdater], float, float]:
        updaters = _require_alive(all_updaters, stage="begin_weight_update")
        if self._registered_manifest != staged.manifest:
            self._initialized_cell_hashes.clear()
            with self._lock:
                self._last_completed_cell_hashes = None

        need_init = [
            updater
            for updater in updaters
            if self._initialized_cell_hashes.get(updater.cell_id) != info.snapshot_cell_id_to_hashes[updater.cell_id]
        ]
        already_init = [
            updater
            for updater in updaters
            if self._initialized_cell_hashes.get(updater.cell_id) == info.snapshot_cell_id_to_hashes[updater.cell_id]
        ]

        t_init0 = time.perf_counter()
        if need_init:
            self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="tpu_sync.init_receiver")
            weight_shapes = {name: list(shape) for name, shape, _ in staged.manifest}
            weight_dtypes = {name: dtype for name, _, dtype in staged.manifest}
            receiver_transfer_timeout_s = min(self._request_timeout_s, self._update_weights_timeout_s)
            _call_engines(
                need_init,
                "tpu_sync.init_receiver",
                lambda updater: dict(
                    controller_address=self._controller_address,
                    job_name=_engine_job_name(updater.cell_id),
                    weight_shapes=weight_shapes,
                    weight_dtypes=weight_dtypes,
                    parallelism=self._parallelism,
                    release_staging_hbm=self._release_staging_hbm,
                    transfer_timeout_s=receiver_transfer_timeout_s,
                ),
                flush_cache=False,
            )
            for updater in need_init:
                if not updater.is_errored:
                    self._initialized_cell_hashes[updater.cell_id] = info.snapshot_cell_id_to_hashes[updater.cell_id]
            _require_alive(all_updaters, stage="tpu_sync.init_receiver")
            self._registered_manifest = staged.manifest
        init_s = time.perf_counter() - t_init0

        t_prep0 = time.perf_counter()
        if self._release_staging_hbm and already_init:
            self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="tpu_sync.prepare_receive")
            _call_engines(
                already_init,
                "tpu_sync.prepare_receive",
                lambda _updater: {"sync_uuid": sync_uuid},
                flush_cache=False,
            )
        updaters = _require_alive(all_updaters, stage="tpu_sync.prepare_receive")
        prep_s = time.perf_counter() - t_prep0
        return updaters, init_s, prep_s

    def _wait_registered(
        self,
        updaters: Sequence[_RolloutCellUpdater],
        num_trainer_ranks: int,
        engine_tp_sizes: dict[str, int],
        *,
        timeout_s: float,
    ) -> None:
        src_units, dst_units = _transfer_units(updaters, num_trainer_ranks, engine_tp_sizes)
        _wait_for_registration(self._controller, src_units + dst_units, timeout_s=timeout_s)

    def _execute_transfer(
        self,
        updaters: Sequence[_RolloutCellUpdater],
        num_trainer_ranks: int,
        engine_tp_sizes: dict[str, int],
        *,
        sync_uuid: int,
        timeout_s: float,
        skip_d2h: bool = False,
    ) -> None:
        src_units, dst_units = _transfer_units(updaters, num_trainer_ranks, engine_tp_sizes)
        transfer = self._controller.start_transfer(
            src_units=src_units,
            dst_units=dst_units,
            dst_mem_type=_controller_module().RaidenMemoryType.DRAM,
            use_block_chunks=True,
            is_sender=True,
            expected_block_count=0,
            parallelism=self._parallelism,
            group_size=self._group_size,
            uuid=sync_uuid,
            req_id=f"miles-{sync_uuid}-{time.time_ns()}",
            skip_d2h=skip_d2h,
        )
        try:
            # Run on this dedicated worker thread's own loop so synchronous plan computation on a
            # cache miss blocks neither the orchestrator loop nor async_utils' shared loop thread.
            asyncio.run(asyncio.wait_for(transfer.wait(), timeout=timeout_s))
        except TimeoutError as exc:
            # RaidenController returns one aggregate future without per-unit status; the caller poisons the
            # coordinator so no subsequent sync can touch staging memory or leave receivers mixed.
            raise TimeoutError(
                f"[tpu-sync] transfer sync#{sync_uuid} timed out after {timeout_s:.3g}s; "
                "coordinator is poisoned and no further syncs are allowed"
            ) from exc


def create_tpu_sync_coordinator(args: Any) -> TpuSyncCoordinator | None:
    """Create a ``TpuSyncCoordinator`` when this run uses active tpu-sync weight transfer."""
    if args.update_weight_transfer_mode != "tpu-sync" or args.debug_train_only or args.debug_rollout_only:
        return None
    return TpuSyncCoordinator(args)


async def verify_engine_version(
    info: UpdatableEngines,
    *,
    failed_cell_ids: Sequence[str],
    weight_version: int,
    timeout_s: float | None = None,
) -> None:
    """Verify one healthy updated engine reports ``weight_version`` (used under ``--ci-test``)."""
    failed = set(failed_cell_ids)
    healthy = [
        engine
        for engine, cell_id in zip(info.rollout_engines, info.engine_cell_ids, strict=True)
        if cell_id not in failed
    ]
    if not healthy:
        return
    if timeout_s is not None and timeout_s <= 0:
        raise TimeoutError(f"[tpu-sync] timed out verifying weight version {weight_version} on engine")
    engine = random.choice(healthy)
    try:
        engine_version = await asyncio.wait_for(engine.get_weight_version(), timeout=timeout_s)
    except TimeoutError as exc:
        assert timeout_s is not None
        raise TimeoutError(
            f"[tpu-sync] timed out after {timeout_s:.3g}s verifying weight version {weight_version} on engine"
        ) from exc
    if str(engine_version) != str(weight_version):
        raise RuntimeError(f"Weight version mismatch! Engine: {engine_version}, Coordinator: {weight_version}")


def _transfer_units(
    updaters: Sequence[_RolloutCellUpdater],
    num_trainer_ranks: int,
    engine_tp_sizes: dict[str, int],
) -> tuple[list[Any], list[Any]]:
    src_units = [_unit_id("trainer", rank) for rank in range(num_trainer_ranks)]
    dst_units = [
        _unit_id(_engine_job_name(updater.cell_id), rank)
        for updater in updaters
        for rank in range(engine_tp_sizes[updater.cell_id])
    ]
    return src_units, dst_units


def _require_alive(updaters: Sequence[_RolloutCellUpdater], *, stage: str) -> list[_RolloutCellUpdater]:
    alive = [updater for updater in updaters if not updater.is_errored]
    if not alive:
        raise RuntimeError(f"[tpu-sync] {stage} failed on all rollout engines")
    return alive


def _call_engines(
    updaters: Sequence[_RolloutCellUpdater],
    handler: str,
    payload_of: Callable[[_RolloutCellUpdater], dict[str, Any]],
    *,
    flush_cache: bool,
) -> None:
    futures = [
        updater.submit_client_call(
            "plugin_weight_update",
            handler=handler,
            payload=payload_of(updater),
            flush_cache=flush_cache,
        )
        for updater in updaters
    ]
    results = async_utils.wait_futures(futures)
    for updater, res in zip(updaters, results, strict=True):
        if res is None:
            if not updater.is_errored:
                updater.mark_errored(
                    RuntimeError(f"[tpu-sync] {handler} RPC failed/timed out on cell {updater.cell_id}")
                )
            continue
        if isinstance(res, dict) and res.get("success") is False:
            updater.mark_errored(RuntimeError(f"[tpu-sync] {handler} rejected by cell {updater.cell_id}: {res}"))


def _wait_for_registration(controller: Any, units: list[Any], *, timeout_s: float = 120.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while True:
        registered = controller.get_registered_units()
        missing = [unit for unit in units if unit not in registered]
        if not missing:
            return
        if time.perf_counter() > deadline:
            raise TimeoutError(f"[tpu-sync] units never registered with controller: {missing}")
        time.sleep(0.1)
