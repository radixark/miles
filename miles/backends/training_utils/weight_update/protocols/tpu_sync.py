"""Weight sync over tpu-sync: trainer FSDP/EP local shards -> rollout TP/EP slices over DCN.

Rank 0 hosts an in-process tpu-sync RaidenController; each trainer rank collects its
local FSDP / EP single-axis shards from ``iter_hf_weights`` (zero full-model All-Gather),
binds them in ``after_base_weights()``, registers once, and rank 0 coordinates one
resharded transfer to all connected SGLang-TorchTPU engines via /plugin_weight_update
(tpu_sync.init_receiver / prepare_receive / install).
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from argparse import Namespace
from collections.abc import Callable, Iterator, Sequence
from typing import NamedTuple

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from miles.backends.fsdp_utils.dtensor import gather_full_param
from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.backends.training_utils.weight_update.session import (
    begin_weight_update,
    end_weight_update,
    maybe_pause_engines,
    maybe_resume_engines,
    set_weight_version,
)
from miles.platforms import current_platform
from miles.utils import async_utils
from miles.utils.distributed_utils import agree_on_failure_context, get_gloo_group
from miles.utils.misc import NodeProbeMixin

logger = logging.getLogger(__name__)


def _sync_accelerator() -> None:
    if torch.accelerator.is_available():
        torch.accelerator.synchronize()


def _run_d2h(synchronizer) -> None:
    future = synchronizer.d2h()
    if future is None:
        raise RuntimeError(
            "[tpu-sync] WeightSynchronizer.d2h() returned None instead of a RaidenFuture; "
            "upgrade tpu-sync-torch to use --tpu-sync-return-after-d2h"
        )
    future.wait()
    if not future.ok():
        raise RuntimeError(f"[tpu-sync] D2H failed: {future.error_message()}")


class _ShardBlock(NamedTuple):
    """Single-axis even shard owned by this rank: slice ``index`` of ``count`` along ``dim``."""

    dim: int
    count: int
    index: int


def _fsdp_shard_block(param: torch.Tensor) -> _ShardBlock | None:
    """Return ``_ShardBlock(dim, count, index)`` for an even single-axis shard, else ``None``."""
    if not isinstance(param, DTensor) or param.ndim < 2:
        return None
    shard_dims: set[int] = set()
    for p in param.placements:
        if isinstance(p, Replicate):
            continue
        if type(p) is not Shard:
            return None
        dim = p.dim if p.dim >= 0 else param.ndim + p.dim
        if not 0 <= dim < param.ndim:
            return None
        shard_dims.add(dim)
    if len(shard_dims) != 1:
        return None
    dim = next(iter(shard_dims))
    count = math.prod(param.device_mesh.size(d) for d, p in enumerate(param.placements) if type(p) is Shard)
    if count <= 1 or param.shape[dim] % count != 0:
        return None
    if param.device_mesh.ndim == 1:
        return _ShardBlock(dim=dim, count=count, index=param.device_mesh.get_local_rank(0))
    # 2D/ND mesh (e.g. HSDP / FSDP+EP): verify the local slice is one contiguous even block along `dim`.
    local_shape, global_offset = compute_local_shape_and_global_offset(
        param.shape, param.device_mesh, param.placements
    )
    expected_dim = param.shape[dim] // count
    if local_shape[dim] != expected_dim or global_offset[dim] % expected_dim != 0:
        return None
    for axis in range(param.ndim):
        if axis != dim and (local_shape[axis] != param.shape[axis] or global_offset[axis] != 0):
            return None
    return _ShardBlock(dim=dim, count=count, index=global_offset[dim] // expected_dim)


def _has_oversized_base(tensor: torch.Tensor) -> bool:
    """Whether ``tensor`` is a view into a larger or nested base tensor (beyond DTensor.to_local's same-shape alias)."""
    base = tensor._base
    return base is not None and (
        base.numel() != tensor.numel() or base.dtype != tensor.dtype or base._base is not None
    )


# (HF name, local tensor, single-axis FSDP/EP shard descriptor or None for whole tensor)
_LocalWeight = tuple[str, torch.Tensor, _ShardBlock | None]


class UpdateWeightTpuSync(WeightTransferProtocol):
    """Cross-slice DCN weight transfer protocol powered by google/tpu-sync."""

    # A new sender cannot take over receivers that a failed one left mid-sync: SGLang's
    # begin_weight_update() refuses while a session is open, and tpu_sync.init_receiver() raises
    # while the previous receiver still has an active wait. A failed sync surfaces instead of
    # being resent from another trainer cell.
    supports_sender_failover = False
    required_placement = WeightUpdatePlacement(gather_pp=False, gather_ep=False, gather_fsdp=False)

    @classmethod
    def validate_args(cls, args: Namespace) -> None:
        if args.tpu_sync_return_after_d2h:
            assert (
                args.fully_async
            ), "--tpu-sync-return-after-d2h requires --fully-async; sync training cannot overlap weight transfer with the next step."
            assert not args.log_inference_engine_weight_checksums, (
                "--tpu-sync-return-after-d2h is incompatible with --log-inference-engine-weight-checksums "
                "(checksum collection reads rollout engine weights immediately after update_weights returns)."
            )

    def __init__(self, args) -> None:
        super().__init__(args)
        self._parallelism = args.tpu_sync_parallelism
        self._group_size = args.tpu_sync_group_size
        self._registration_timeout_s = args.tpu_sync_registration_timeout
        self._release_staging_hbm = args.tpu_sync_release_staging_hbm
        self._return_after_d2h = args.tpu_sync_return_after_d2h
        # In return_after_d2h mode, UpdateWeightTpuSync owns the engine session frame
        # (pause -> begin -> push -> end -> set_version -> resume) so steady-state syncs
        # can run the full frame on rank 0's background thread after D2H + HBM unbind.
        self.use_weight_update_session = not self._return_after_d2h

        self._synchronizer = None
        self._weights_bound = False
        self._signature: list[tuple] | None = None
        self._controller_address: str | None = None
        self._controller = None
        self._controller_server = None
        self._receivers_registered = False
        self._sync_counter = 0
        self._collected_weights: list[_LocalWeight] = []
        self._iter_t0: float | None = None
        self._selector = "all"
        self._current_weight_version = 0
        self._cached_dst_cell_ids: tuple[str, ...] | None = None
        self._has_pending_sync = False
        self._bg_thread: threading.Thread | None = None
        self._bg_error: BaseException | None = None
        self._bg_timings: dict[str, float] = {}
        self._bg_dst_cell_ids: tuple[str, ...] | None = None
        self._last_wait_prev_s = 0.0

    @property
    def has_pending_sync(self) -> bool:
        return self._has_pending_sync

    def connect(
        self,
        rollout_engines: Sequence[SGLangApiClient],
        engine_gpu_counts: Sequence[int] | None,
        engine_gpu_offsets: Sequence[int] | None,
        engine_cell_ids: Sequence[str],
        parallel_state: ParallelState,
        placement: WeightUpdatePlacement,
        selector: str,
    ) -> None:
        self.wait_pending_sync()
        self.rollout_engines = rollout_engines
        self.cell_updaters_of_cell_id = create_rollout_cell_updaters(self.args, rollout_engines, engine_cell_ids)
        self.group_name = "miles-tpu-sync"
        self.is_sender = True
        self._selector = selector
        self._engine_tp_sizes = dict(zip(engine_cell_ids, engine_gpu_counts or (), strict=True))
        self._receivers_registered = False
        self._cached_dst_cell_ids = None

    def begin_sync(
        self,
        weight_version: int,
        iter_buckets: Callable[..., Iterator[list[tuple[str, torch.Tensor]]]],
    ) -> bool:
        self.wait_pending_sync()
        self._current_weight_version = weight_version
        self._collected_weights = []
        self._iter_t0 = None
        return True

    def wait_pending_sync(self) -> None:
        if not self._has_pending_sync:
            self._last_wait_prev_s = 0.0
            return
        t_wait0 = time.perf_counter()
        try:
            with agree_on_failure_context(context="[tpu-sync] background transfer"):
                if dist.get_rank() == 0:
                    self._join_bg_transfer()
            self._broadcast_errored_cells()
            dist.barrier(group=get_gloo_group())
        finally:
            self._has_pending_sync = False
        wait_s = time.perf_counter() - t_wait0
        self._last_wait_prev_s = wait_s
        if dist.get_rank() == 0:
            self.update_weight_metrics["tpu_sync/wait_prev_s"] = wait_s
            if self._bg_timings:
                self.update_weight_metrics.update(self._bg_timings)
                self._bg_timings = {}

    def send_bucket(self, bucket: list[tuple[str, torch.Tensor]]) -> None:
        if self._iter_t0 is None:
            self._iter_t0 = time.perf_counter()
        device = current_platform.current_device()
        for name, tensor in bucket:
            block = _fsdp_shard_block(tensor)
            if block is None and isinstance(tensor, DTensor) and tensor.ndim >= 2 and tensor.numel() >= 1_000_000:
                logger.warning(
                    "[tpu-sync] %s (shape=%s, placements=%s) fell back to full-tensor gather instead of local "
                    "shard export",
                    name,
                    tuple(tensor.shape),
                    tensor.placements,
                )
            raw = tensor.to_local() if block is not None else gather_full_param(tensor)
            local = raw.detach().to(device).contiguous()
            if block is None or _has_oversized_base(raw) or local.storage_offset() != 0:
                # FSDP2 unpad on gather_full_param (e.g. dim0 < FSDP world_size such as
                # Qwen3.5 GDN A_log [16] on 32 cores) or views into larger tensors can
                # leave oversized backing storage; copy into a fresh exact-shape tensor
                # so raw tpu-sync buffers match logical tensor sizes.
                fresh = torch.empty_like(local)
                fresh.copy_(local)
                local = fresh
            self._collected_weights.append((name, local, block))

    def after_base_weights(self) -> None:
        t0 = self._iter_t0 if self._iter_t0 is not None else time.perf_counter()
        t_unbind_start: float | None = None
        run_async = False
        try:
            # Sort by HF name so trainer layer_idx matches TpuSyncReceiver's sorted(weight_shapes),
            # even when atomic groups, experts, and checkpoint towers arrive in separate stream segments.
            local_weights = sorted(self._collected_weights, key=lambda item: item[0])
            _sync_accelerator()
            t_iter = time.perf_counter()

            weight_shapes, weight_dtypes = _gather_and_validate_manifest(local_weights)

            self._ensure_controller()
            signature_was_cached = False
            with agree_on_failure_context(context="[tpu-sync] bind weights"):
                signature_was_cached = self._bind(local_weights)
            # Ensure every trainer rank has finished bind_weights() before rank 0 triggers start_transfer() or d2h().
            dist.barrier(group=get_gloo_group())
            t_bind = time.perf_counter()

            run_async = self._decide_run_async(signature_was_cached=signature_was_cached)
            self._sync_counter += 1
            sync_uuid = self._sync_counter

            if run_async:
                self._dispatch_after_d2h(
                    t0=t0,
                    t_iter=t_iter,
                    t_bind=t_bind,
                    weight_shapes=weight_shapes,
                    weight_dtypes=weight_dtypes,
                    sync_uuid=sync_uuid,
                )
                return

            transfer_timings: dict[str, float] = {}
            with agree_on_failure_context(context="[tpu-sync] transfer"):
                if dist.get_rank() == 0:
                    if self.use_weight_update_session:
                        transfer_timings, dst_cell_ids = self._push(
                            weight_shapes=weight_shapes,
                            weight_dtypes=weight_dtypes,
                            sync_uuid=sync_uuid,
                            skip_d2h=False,
                        )
                    else:
                        transfer_timings, dst_cell_ids = self._run_engine_session(
                            weight_shapes=weight_shapes,
                            weight_dtypes=weight_dtypes,
                            sync_uuid=sync_uuid,
                            weight_version=self._current_weight_version,
                            skip_d2h=False,
                        )
                    self._cached_dst_cell_ids = dst_cell_ids
            dist.barrier(group=get_gloo_group())
            t_unbind_start = time.perf_counter()
        finally:
            self._unbind_local_weights()
        t_end = time.perf_counter()

        if dist.get_rank() == 0 and not run_async:
            total_s = t_end - t0
            unbind_s = t_end - t_unbind_start if t_unbind_start is not None else 0.0
            self.update_weight_metrics.update(
                {
                    "tpu_sync/iter_local_s": t_iter - t0,
                    "tpu_sync/bind_s": t_bind - t_iter,
                    "tpu_sync/total_transfer_s": total_s,
                    **transfer_timings,
                }
            )
            logger.info(
                "[tpu-sync] sync#%d total=%.3fs (iter=%.3fs bind=%.3fs init=%.3fs prep=%.3fs "
                "xfer=%.3fs install=%.3fs unbind=%.3fs)",
                sync_uuid,
                total_s,
                t_iter - t0,
                t_bind - t_iter,
                transfer_timings.get("tpu_sync/init_receiver_s", 0.0),
                transfer_timings.get("tpu_sync/prepare_receive_s", 0.0),
                transfer_timings.get("tpu_sync/d2h_net_s", 0.0),
                transfer_timings.get("tpu_sync/engine_install_s", 0.0),
                unbind_s,
            )

    def _unbind_local_weights(self) -> None:
        if self._weights_bound and self._synchronizer is not None:
            self._synchronizer.unbind_weights()
            self._weights_bound = False
        self._collected_weights.clear()
        self._iter_t0 = None

    def _healthy_cell_ids(self) -> tuple[str, ...]:
        return tuple(u.cell_id for u in self.cell_updaters_of_cell_id.values() if not u.is_errored)

    def _decide_run_async(self, *, signature_was_cached: bool) -> bool:
        """Agree across all trainer ranks whether this sync may return after D2H.

        tpu-sync requires device weights to remain bound across the first transfer to any
        uncached destination topology (or freshly created WeightSynchronizer) so skip_tiling
        layout mismatches can re-stage from device. Only rank 0 tracks receiver registration
        and cached destination topology, so rank 0 broadcasts the decision to all ranks.
        """
        if not self._return_after_d2h:
            return False
        local_ok = signature_was_cached
        # Every rank must have reused its WeightSynchronizer (same signature).
        all_cached = [False] * dist.get_world_size()
        dist.all_gather_object(all_cached, local_ok, group=get_gloo_group())
        decision = False
        if dist.get_rank() == 0:
            healthy_ids = self._healthy_cell_ids()
            decision = (
                all(all_cached)
                and self._receivers_registered
                and self._sync_counter >= 1
                and bool(healthy_ids)
                and healthy_ids == self._cached_dst_cell_ids
            )
        flag = [decision]
        dist.broadcast_object_list(flag, src=0, group=get_gloo_group())
        return bool(flag[0])

    def _dispatch_after_d2h(
        self,
        *,
        t0: float,
        t_iter: float,
        t_bind: float,
        weight_shapes: dict[str, list[int]],
        weight_dtypes: dict[str, str],
        sync_uuid: int,
    ) -> None:
        with agree_on_failure_context(context="[tpu-sync] d2h"):
            _run_d2h(self._synchronizer)
        # Every rank's host staging buffers are populated before unbinding HBM or starting skip_d2h transfer.
        dist.barrier(group=get_gloo_group())
        t_d2h = time.perf_counter()

        self._unbind_local_weights()
        t_unbind = time.perf_counter()

        with agree_on_failure_context(context="[tpu-sync] start background transfer"):
            if dist.get_rank() == 0:
                self._start_bg_transfer(
                    weight_shapes=weight_shapes,
                    weight_dtypes=weight_dtypes,
                    sync_uuid=sync_uuid,
                    weight_version=self._current_weight_version,
                )
        self._has_pending_sync = True
        t_end = time.perf_counter()

        if dist.get_rank() == 0:
            exposed_s = t_end - t0
            self.update_weight_metrics.update(
                {
                    "tpu_sync/wait_prev_s": self._last_wait_prev_s,
                    "tpu_sync/iter_local_s": t_iter - t0,
                    "tpu_sync/bind_s": t_bind - t_iter,
                    "tpu_sync/d2h_s": t_d2h - t_bind,
                    "tpu_sync/exposed_s": exposed_s,
                }
            )
            logger.info(
                "[tpu-sync] sync#%d async-dispatched exposed=%.3fs "
                "(wait_prev=%.3fs iter=%.3fs bind=%.3fs d2h=%.3fs unbind=%.3fs)",
                sync_uuid,
                exposed_s,
                self._last_wait_prev_s,
                t_iter - t0,
                t_bind - t_iter,
                t_d2h - t_bind,
                t_unbind - t_d2h,
            )

    def _start_bg_transfer(
        self,
        *,
        weight_shapes: dict[str, list[int]],
        weight_dtypes: dict[str, str],
        sync_uuid: int,
        weight_version: int,
    ) -> None:
        assert self._bg_thread is None, "previous background tpu-sync thread was not joined"
        self._bg_error = None
        self._bg_timings = {}
        self._bg_dst_cell_ids = None

        def _worker() -> None:
            t_bg0 = time.perf_counter()
            try:
                timings, dst_cell_ids = self._run_engine_session(
                    weight_shapes=weight_shapes,
                    weight_dtypes=weight_dtypes,
                    sync_uuid=sync_uuid,
                    weight_version=weight_version,
                    skip_d2h=True,
                )
                bg_total_s = time.perf_counter() - t_bg0
                timings["tpu_sync/bg_total_s"] = bg_total_s
                self._bg_timings = timings
                self._bg_dst_cell_ids = dst_cell_ids
                logger.info(
                    "[tpu-sync] sync#%d bg-done total=%.3fs "
                    "(pause=%.3fs prep=%.3fs xfer=%.3fs install=%.3fs finalize=%.3fs)",
                    sync_uuid,
                    bg_total_s,
                    timings.get("tpu_sync/bg_pause_s", 0.0),
                    timings.get("tpu_sync/bg_prepare_receive_s", 0.0),
                    timings.get("tpu_sync/bg_xfer_s", 0.0),
                    timings.get("tpu_sync/bg_install_s", 0.0),
                    timings.get("tpu_sync/bg_finalize_s", 0.0),
                )
            except BaseException as exc:  # noqa: BLE001
                self._bg_error = exc
                self._bg_dst_cell_ids = None
                logger.error("[tpu-sync] sync#%d background transfer failed: %s", sync_uuid, exc, exc_info=True)

        thread = threading.Thread(target=_worker, name=f"tpu-sync-bg-{sync_uuid}", daemon=True)
        thread.start()
        self._bg_thread = thread

    def _join_bg_transfer(self) -> None:
        thread, self._bg_thread = self._bg_thread, None
        if thread is not None:
            thread.join()
        err, self._bg_error = self._bg_error, None
        dst_cell_ids, self._bg_dst_cell_ids = self._bg_dst_cell_ids, None
        if err is not None:
            self._cached_dst_cell_ids = None
            raise err
        self._cached_dst_cell_ids = dst_cell_ids

    def _broadcast_errored_cells(self) -> None:
        errored = (
            [u.cell_id for u in self.cell_updaters_of_cell_id.values() if u.is_errored] if dist.get_rank() == 0 else []
        )
        payload = [errored]
        dist.broadcast_object_list(payload, src=0, group=get_gloo_group())
        for cell_id in payload[0]:
            updater = self.cell_updaters_of_cell_id.get(cell_id)
            if updater is not None and not updater.is_errored:
                updater.mark_errored(RuntimeError(f"[tpu-sync] rank 0 failed to update cell {cell_id}"))

    def _ensure_controller(self) -> None:
        if self._controller_address is not None:
            return
        with agree_on_failure_context(context="[tpu-sync] start controller"):
            if dist.get_rank() == 0:
                module = _controller_module()
                self._controller = module.RaidenController(port=0)
                self._controller_server = module.RaidenControllerServer(self._controller)
                port = self._controller_server.start()
                self._controller_address = f"{NodeProbeMixin._get_node_ip()}:{port}"
                logger.info("[tpu-sync] RaidenController started at %s", self._controller_address)
        address = [self._controller_address]
        dist.broadcast_object_list(address, src=0, group=get_gloo_group())
        self._controller_address = address[0]

    def _bind(self, local_weights: list[_LocalWeight]) -> bool:
        signature = [(name, tuple(t.shape), t.dtype, block) for name, t, block in local_weights]
        tensors = [[t] for _, t, _ in local_weights]
        if signature == self._signature:
            self._synchronizer.bind_weights(tensors)
            self._weights_bound = True
            return True
        bind_ip = NodeProbeMixin._get_node_ip()
        self._synchronizer = _new_weight_synchronizer(tensors, parallelism=self._parallelism, bind_ip=bind_ip)
        self._weights_bound = True
        fsdp_size = max([1] + [block.count for _, _, block in local_weights if block is not None])
        data_addr = _pick_data_endpoint(self._synchronizer, bind_ip, dist.get_rank())
        _controller_module().RaidenControllerClientFacade(
            self._controller_address, name_resolver=None
        ).register_work_unit(
            _unit_id("trainer", dist.get_rank()),
            [data_addr],
            f"{bind_ip}:{self._synchronizer.listener_port}",
            mesh_shape=[fsdp_size, 1],
            variables=[_trainer_variable(i, name, t, block) for i, (name, t, block) in enumerate(local_weights)],
            mesh_axes=["fsdp", "tp"],
        )
        self._signature = signature
        return False

    def _run_engine_session(
        self,
        *,
        weight_shapes: dict[str, list[int]],
        weight_dtypes: dict[str, str],
        sync_uuid: int,
        weight_version: int,
        skip_d2h: bool,
    ) -> tuple[dict[str, float], tuple[str, ...] | None]:
        """Run the full rollout-side engine session for a sync (pause, begin, transfer, install, end, resume).

        When receivers are already registered and ``release_staging_hbm`` is disabled, no engine RPC runs
        before the DCN transfer (which only writes rollout host DRAM), so generation stays unpaused until
        right before ``install``. Otherwise ``init_receiver`` / ``prepare_receive`` must run inside an open
        weight-update session, so engines are paused first.
        """
        healthy = [u for u in self.cell_updaters_of_cell_id.values() if not u.is_errored]
        if not healthy:
            raise RuntimeError("[tpu-sync] no healthy rollout engines available for weight sync")

        needs_pre_transfer_rpc = (not self._receivers_registered) or self._release_staging_hbm
        pause_key = "tpu_sync/bg_pause_s" if skip_d2h else "tpu_sync/pause_s"
        finalize_key = "tpu_sync/bg_finalize_s" if skip_d2h else "tpu_sync/finalize_s"
        paused = False
        resumed = False
        timings: dict[str, float] = {}
        try:
            if needs_pre_transfer_rpc:
                t_pause0 = time.perf_counter()
                paused = True
                maybe_pause_engines(self.args, healthy)
                begin_weight_update(healthy, self._selector, sync_base=True)
                timings[pause_key] = time.perf_counter() - t_pause0

                push_timings, dst_cell_ids = self._push(
                    weight_shapes=weight_shapes,
                    weight_dtypes=weight_dtypes,
                    sync_uuid=sync_uuid,
                    skip_d2h=skip_d2h,
                )
                timings.update(push_timings)
                if dst_cell_ids is None and skip_d2h:
                    raise TimeoutError(
                        f"[tpu-sync] background transfer sync#{sync_uuid} timed out after "
                        f"{self.args.update_weight_engine_request_timeout}s"
                    )
            else:
                # Transfer lands in rollout host DRAM only (auto_h2d=False); keep generation running until install.
                updaters, transfer_timings, dst_cell_ids = self._transfer_only(
                    sync_uuid=sync_uuid,
                    skip_d2h=skip_d2h,
                )
                timings.update(transfer_timings)
                if dst_cell_ids is None:
                    if skip_d2h:
                        raise TimeoutError(
                            f"[tpu-sync] background transfer sync#{sync_uuid} timed out after "
                            f"{self.args.update_weight_engine_request_timeout}s"
                        )
                    return timings, None

                t_pause0 = time.perf_counter()
                paused = True
                maybe_pause_engines(self.args, updaters)
                begin_weight_update(updaters, self._selector, sync_base=True)
                timings[pause_key] = time.perf_counter() - t_pause0

                t_inst0 = time.perf_counter()
                updaters = _call_engines(
                    [u for u in updaters if not u.is_errored],
                    "tpu_sync.install",
                    lambda updater: {
                        "sync_uuid": sync_uuid,
                        "timeout_s": self.args.update_weight_engine_request_timeout,
                    },
                    flush_cache=False,
                )
                install_key = "tpu_sync/bg_install_s" if skip_d2h else "tpu_sync/engine_install_s"
                timings[install_key] = time.perf_counter() - t_inst0

            t_fin0 = time.perf_counter()
            post_updaters = [u for u in healthy if not u.is_errored]
            if post_updaters:
                end_weight_update(post_updaters)
                set_weight_version(post_updaters, weight_version)
            resumed = True
            maybe_resume_engines(self.args, healthy)
            timings[finalize_key] = time.perf_counter() - t_fin0
            return timings, dst_cell_ids
        finally:
            if paused and not resumed:
                try:
                    maybe_resume_engines(self.args, healthy)
                except Exception:
                    logger.warning(
                        "[tpu-sync] sync#%d best-effort resume failed while unwinding an earlier error",
                        sync_uuid,
                        exc_info=True,
                    )

    def _transfer_only(
        self,
        *,
        sync_uuid: int,
        skip_d2h: bool,
    ) -> tuple[list, dict[str, float], tuple[str, ...] | None]:
        prep_key = "tpu_sync/bg_prepare_receive_s" if skip_d2h else "tpu_sync/prepare_receive_s"
        xfer_key = "tpu_sync/bg_xfer_s" if skip_d2h else "tpu_sync/d2h_net_s"
        timings: dict[str, float] = {prep_key: 0.0}
        if not skip_d2h:
            timings["tpu_sync/init_receiver_s"] = 0.0
        updaters = [u for u in self.cell_updaters_of_cell_id.values() if not u.is_errored]
        if not updaters:
            raise RuntimeError("[tpu-sync] no healthy rollout engines available for weight sync")
        transfer_cell_ids = tuple(u.cell_id for u in updaters)
        ok, xfer_s = self._run_controller_transfer(updaters=updaters, sync_uuid=sync_uuid, skip_d2h=skip_d2h)
        timings[xfer_key] = xfer_s
        return updaters, timings, transfer_cell_ids if ok else None

    def _run_controller_transfer(self, *, updaters: list, sync_uuid: int, skip_d2h: bool) -> tuple[bool, float]:
        src_units = [_unit_id("trainer", rank) for rank in range(dist.get_world_size())]
        dst_units = [
            _unit_id(_engine_job_name(u.cell_id), rank)
            for u in updaters
            for rank in range(self._engine_tp_sizes[u.cell_id])
        ]
        _wait_for_registration(self._controller, src_units + dst_units, timeout_s=self._registration_timeout_s)

        t_xfer0 = time.perf_counter()
        transfer_kwargs = {"skip_d2h": True} if skip_d2h else {}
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
            **transfer_kwargs,
        )
        try:
            async_utils.run(asyncio.wait_for(transfer.wait(), timeout=self.args.update_weight_engine_request_timeout))
        except TimeoutError:
            err = TimeoutError(
                f"[tpu-sync] transfer sync#{sync_uuid} timed out after "
                f"{self.args.update_weight_engine_request_timeout}s"
            )
            # RaidenController.start_transfer returns one aggregate RaidenFuture without per-unit status,
            # so mark every participating engine errored to avoid installing partial/mixed weight versions.
            for updater in updaters:
                if not updater.is_errored:
                    updater.mark_errored(err)
            return False, time.perf_counter() - t_xfer0
        return True, time.perf_counter() - t_xfer0

    def _push(
        self,
        *,
        weight_shapes: dict[str, list[int]],
        weight_dtypes: dict[str, str],
        sync_uuid: int,
        skip_d2h: bool = False,
    ) -> tuple[dict[str, float], tuple[str, ...] | None]:
        timings: dict[str, float] = {}
        updaters = [u for u in self.cell_updaters_of_cell_id.values() if not u.is_errored]
        if not updaters:
            raise RuntimeError("[tpu-sync] no healthy rollout engines available for weight sync")
        t_init0 = time.perf_counter()
        just_initialized = False
        if not self._receivers_registered:
            updaters = _call_engines(
                updaters,
                "tpu_sync.init_receiver",
                lambda updater: dict(
                    controller_address=self._controller_address,
                    job_name=_engine_job_name(updater.cell_id),
                    weight_shapes=weight_shapes,
                    weight_dtypes=weight_dtypes,
                    parallelism=self._parallelism,
                    release_staging_hbm=self._release_staging_hbm,
                    transfer_timeout_s=self.args.update_weight_engine_request_timeout,
                ),
                flush_cache=False,
            )
            self._receivers_registered = True
            just_initialized = True
        if not skip_d2h:
            timings["tpu_sync/init_receiver_s"] = time.perf_counter() - t_init0

        prep_key = "tpu_sync/bg_prepare_receive_s" if skip_d2h else "tpu_sync/prepare_receive_s"
        xfer_key = "tpu_sync/bg_xfer_s" if skip_d2h else "tpu_sync/d2h_net_s"
        install_key = "tpu_sync/bg_install_s" if skip_d2h else "tpu_sync/engine_install_s"

        t_prep0 = time.perf_counter()
        if self._release_staging_hbm and not just_initialized:
            updaters = _call_engines(
                updaters,
                "tpu_sync.prepare_receive",
                lambda updater: {"sync_uuid": sync_uuid},
                flush_cache=False,
            )
        timings[prep_key] = time.perf_counter() - t_prep0

        transfer_cell_ids = tuple(u.cell_id for u in updaters)
        ok, xfer_s = self._run_controller_transfer(updaters=updaters, sync_uuid=sync_uuid, skip_d2h=skip_d2h)
        timings[xfer_key] = xfer_s
        if not ok:
            return timings, None

        t_inst0 = time.perf_counter()
        updaters = _call_engines(
            updaters,
            "tpu_sync.install",
            lambda updater: {
                "sync_uuid": sync_uuid,
                "timeout_s": self.args.update_weight_engine_request_timeout,
            },
            flush_cache=False,
        )
        timings[install_key] = time.perf_counter() - t_inst0
        return timings, transfer_cell_ids


def _call_engines(updaters, handler: str, payload_of, *, flush_cache: bool) -> list:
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
    alive = [u for u in updaters if not u.is_errored]
    if not alive:
        raise RuntimeError(f"[tpu-sync] {handler} failed on all rollout engines")
    return alive


def _gather_and_validate_manifest(
    local_weights: list[_LocalWeight],
) -> tuple[dict[str, list[int]], dict[str, str]]:
    """Gather the ordered HF manifest from every rank and require an exact match across ranks."""
    local_manifest = [
        (name, _full_shape(t, block), str(t.dtype).removeprefix("torch.")) for name, t, block in local_weights
    ]
    world = dist.get_world_size()
    manifests: list[list[tuple[str, list[int], str]] | None] = [None] * world
    dist.all_gather_object(manifests, local_manifest, group=get_gloo_group())
    ref = manifests[0]
    assert ref is not None
    for peer_rank, peer_manifest in enumerate(manifests[1:], start=1):
        if peer_manifest != ref:
            ref_names = {entry[0] for entry in ref}
            peer_names = {entry[0] for entry in peer_manifest} if peer_manifest is not None else set()
            only_ref = sorted(ref_names - peer_names)[:5]
            only_peer = sorted(peer_names - ref_names)[:5]
            raise ValueError(
                f"[tpu-sync] weight manifest mismatch between rank 0 and rank {peer_rank} "
                f"(rank0_count={len(ref)}, rank{peer_rank}_count={len(peer_manifest or ())}, "
                f"only_on_rank0={only_ref}, only_on_rank{peer_rank}={only_peer}). "
                "Per-rank split MoE experts are not yet supported by tpu-sync; every trainer rank must emit "
                "the same ordered HF weight manifest."
            )
    weight_shapes = {name: shape for name, shape, _ in ref}
    weight_dtypes = {name: dtype for name, _, dtype in ref}
    return weight_shapes, weight_dtypes


def _full_shape(tensor: torch.Tensor, block: _ShardBlock | None) -> list[int]:
    shape = list(tensor.shape)
    if block is not None:
        shape[block.dim] *= block.count
    return shape


def _trainer_variable(index: int, name: str, tensor: torch.Tensor, block: _ShardBlock | None):
    shape = _full_shape(tensor, block)
    if block is None:
        sharding = {"mesh_shape": [1] * len(shape), "sharding_spec": [""] * len(shape)}
    else:
        sharding = {
            "mesh_shape": [block.count if axis == block.dim else 1 for axis in range(len(shape))],
            "sharding_spec": ["fsdp" if axis == block.dim else "" for axis in range(len(shape))],
            "global_shard_indices": [block.index],
        }
    from tpu_sync.rpc import raiden_service_pb2

    return raiden_service_pb2.VariableMetadataProto(
        name=name,
        shape=shape,
        layout=list(range(len(shape) - 1, -1, -1)),
        item_size=tensor.element_size(),
        layer_idx=index,
        **sharding,
    )


def _wait_for_registration(controller, units: list, *, timeout_s: float = 120.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while True:
        registered = controller.get_registered_units()
        missing = [unit for unit in units if unit not in registered]
        if not missing:
            return
        if time.perf_counter() > deadline:
            raise TimeoutError(f"[tpu-sync] units never registered with controller: {missing}")
        time.sleep(0.1)


def _pick_data_endpoint(ws, fallback_ip: str, rank: int) -> str:
    eps = ws.get_local_endpoints()
    endpoints = [ep["endpoint"] for ep in eps if ep.get("endpoint")]
    if endpoints:
        return endpoints[rank % len(endpoints)]
    return f"{fallback_ip}:{ws.local_port}"


def _new_weight_synchronizer(tensors: list[list[torch.Tensor]], *, parallelism: int, bind_ip: str):
    from tpu_sync.api.torch.weight_synchronizer import WeightSynchronizer

    return WeightSynchronizer(
        tensors,
        local_port=0,
        parallelism=parallelism,
        listener_port=0,
        bind_ip=bind_ip,
        unsafe_skip_buffer_lock=True,
        auto_h2d=False,
    )


def _controller_module():
    from tpu_sync.rpc import raiden_controller

    return raiden_controller


def _unit_id(job_name: str, rank: int):
    from tpu_sync.api.common import RaidenId

    return RaidenId(job_name=job_name, job_replica_id=str(rank), data_name="weights")


def _engine_job_name(cell_id: str) -> str:
    return f"engine-{cell_id}"
