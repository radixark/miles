"""Weight sync over tpu-sync: trainer FSDP/EP local shards -> rollout TP/EP slices over DCN.

Rank 0 hosts an in-process tpu-sync RaidenController; each trainer rank collects its
local FSDP / EP single-axis shards from ``iter_hf_weights`` (zero full-model All-Gather),
binds them in ``after_base_weights()``, registers once, and rank 0 coordinates one
resharded transfer to all connected SGLang-TorchTPU engines via /plugin_weight_update
(tpu_sync.init_receiver / prepare_receive / install).
"""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import logging
import math
import re
import time
from collections.abc import Callable, Iterator, Sequence
from typing import NamedTuple

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.distributed.tensor.placement_types import _StridedShard

from miles.backends.fsdp_utils.dtensor import gather_full_param
from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.platforms import current_platform
from miles.utils import async_utils
from miles.utils.distributed_utils import agree_on_failure_context, get_gloo_group
from miles.utils.misc import NodeProbeMixin

logger = logging.getLogger(__name__)


def _sync_accelerator() -> None:
    if torch.accelerator.is_available():
        torch.accelerator.synchronize()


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
    # Walk innermost-to-outermost: _StridedShard(0, sf=k) is only a contiguous dim-0 block when it wraps
    # inner Shard(0) dims whose product size equals split_factor (e.g. FSDP2 over EP-sharded experts).
    # Reversed [Shard(0), _StridedShard(0, ...)] produces interleaved rows, not a contiguous slice.
    inner_dim0_size = 1
    saw_strided = False
    for d in range(param.device_mesh.ndim - 1, -1, -1):
        p = param.placements[d]
        if isinstance(p, Replicate):
            continue
        if isinstance(p, _StridedShard):
            if p.dim != 0 or inner_dim0_size <= 1 or p.split_factor != inner_dim0_size:
                return None
            saw_strided = True
            inner_dim0_size *= param.device_mesh.size(d)
            shard_dims.add(0)
        elif type(p) is Shard:
            if saw_strided:
                return None
            dim = p.dim if p.dim >= 0 else param.ndim + p.dim
            if not 0 <= dim < param.ndim:
                return None
            if dim == 0:
                inner_dim0_size *= param.device_mesh.size(d)
            shard_dims.add(dim)
        else:
            return None
    if len(shard_dims) != 1:
        return None
    dim = next(iter(shard_dims))
    count = math.prod(
        param.device_mesh.size(d)
        for d, p in enumerate(param.placements)
        if type(p) is Shard or (isinstance(p, _StridedShard) and p.dim == 0)
    )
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

    def __init__(self, args) -> None:
        super().__init__(args)
        self._parallelism = args.tpu_sync_parallelism
        self._group_size = args.tpu_sync_group_size
        self._registration_timeout_s = args.tpu_sync_registration_timeout
        self._release_staging_hbm = args.tpu_sync_release_staging_hbm
        self._num_groups = args.tpu_sync_num_groups

        self._groups: dict[int, _TransferGroup] = {}
        self._controller_address: str | None = None
        self._controller = None
        self._controller_server = None
        self._sync_counter = 0
        self._collected_weights: list[_LocalWeight] = []
        self._iter_t0: float | None = None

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
        self.rollout_engines = rollout_engines
        self.cell_updaters_of_cell_id = create_rollout_cell_updaters(self.args, rollout_engines, engine_cell_ids)
        self.group_name = "miles-tpu-sync"
        self.is_sender = True
        self._engine_tp_sizes = dict(zip(engine_cell_ids, engine_gpu_counts or (), strict=True))
        for group in self._groups.values():
            group.receivers_registered = False

    def begin_sync(
        self,
        weight_version: int,
        iter_buckets: Callable[..., Iterator[list[tuple[str, torch.Tensor]]]],
    ) -> bool:
        self._collected_weights = []
        self._iter_t0 = None
        return True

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
        try:
            # Sort by HF name so trainer layer_idx matches TpuSyncReceiver's sorted(weight_shapes),
            # even when atomic groups, experts, and checkpoint towers arrive in separate stream segments.
            local_weights = sorted(self._collected_weights, key=lambda item: item[0])
            _sync_accelerator()
            t_iter = time.perf_counter()

            weight_shapes, weight_dtypes = _gather_and_validate_manifest(local_weights)
            self._ensure_controller()
            self._sync_counter += 1
            timings: dict[str, float] = collections.defaultdict(float)
            # Every rank holds the same ordered manifest, so every rank splits it into the same groups.
            for index, weights in enumerate(_split_into_layer_groups(local_weights, self._num_groups)):
                self._transfer_group(
                    self._group(index),
                    weights,
                    weight_shapes={name: weight_shapes[name] for name, _, _ in weights},
                    weight_dtypes={name: weight_dtypes[name] for name, _, _ in weights},
                    timings=timings,
                )
        finally:
            self._collected_weights.clear()
            self._iter_t0 = None
        t_end = time.perf_counter()

        if dist.get_rank() == 0:
            total_s = t_end - t0
            self.update_weight_metrics.update(
                {"tpu_sync/iter_local_s": t_iter - t0, "tpu_sync/total_transfer_s": total_s, **timings}
            )
            logger.info(
                "[tpu-sync] sync#%d total=%.3fs (iter=%.3fs bind=%.3fs init=%.3fs prep=%.3fs "
                "xfer=%.3fs install=%.3fs, %d groups)",
                self._sync_counter,
                total_s,
                t_iter - t0,
                timings["tpu_sync/bind_s"],
                timings["tpu_sync/init_receiver_s"],
                timings["tpu_sync/prepare_receive_s"],
                timings["tpu_sync/d2h_net_s"],
                timings["tpu_sync/engine_install_s"],
                len(self._groups),
            )

    def _group(self, index: int) -> _TransferGroup:
        if index not in self._groups:
            self._groups[index] = _TransferGroup(index=index)
        return self._groups[index]

    def _transfer_group(
        self,
        group: _TransferGroup,
        weights: list[_LocalWeight],
        *,
        weight_shapes: dict[str, list[int]],
        weight_dtypes: dict[str, str],
        timings: dict[str, float],
    ) -> None:
        t0 = time.perf_counter()
        try:
            with agree_on_failure_context(context="[tpu-sync] bind weights"):
                self._bind(group, weights)
            # Ensure every trainer rank has finished bind_weights() before rank 0 triggers start_transfer().
            dist.barrier(group=get_gloo_group())
            timings["tpu_sync/bind_s"] += time.perf_counter() - t0
            with agree_on_failure_context(context="[tpu-sync] transfer"):
                if dist.get_rank() == 0:
                    self._push(group, weight_shapes=weight_shapes, weight_dtypes=weight_dtypes, timings=timings)
            dist.barrier(group=get_gloo_group())
        finally:
            # Release trainer HBM holds immediately after the transfer completes (or fails).
            if group.weights_bound:
                group.synchronizer.unbind_weights()
                group.weights_bound = False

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

    def _bind(self, group: _TransferGroup, weights: list[_LocalWeight]) -> None:
        signature = [(name, tuple(t.shape), t.dtype, block) for name, t, block in weights]
        tensors = [[t] for _, t, _ in weights]
        if signature == group.signature:
            group.synchronizer.bind_weights(tensors)
            group.weights_bound = True
            return
        bind_ip = NodeProbeMixin._get_node_ip()
        group.synchronizer = _new_weight_synchronizer(tensors, parallelism=self._parallelism, bind_ip=bind_ip)
        group.weights_bound = True
        fsdp_size = max([1] + [block.count for _, _, block in weights if block is not None])
        data_addr = _pick_data_endpoint(group.synchronizer, bind_ip, dist.get_rank())
        _controller_module().RaidenControllerClientFacade(
            self._controller_address, name_resolver=None
        ).register_work_unit(
            _unit_id(group.trainer_job, dist.get_rank()),
            [data_addr],
            f"{bind_ip}:{group.synchronizer.listener_port}",
            mesh_shape=[fsdp_size, 1],
            variables=[_trainer_variable(i, name, t, block) for i, (name, t, block) in enumerate(weights)],
            mesh_axes=["fsdp", "tp"],
        )
        group.signature = signature

    def _push(
        self,
        group: _TransferGroup,
        *,
        weight_shapes: dict[str, list[int]],
        weight_dtypes: dict[str, str],
        timings: dict[str, float],
    ) -> None:
        sync_uuid = self._sync_counter
        updaters = [u for u in self.cell_updaters_of_cell_id.values() if not u.is_errored]
        if not updaters:
            raise RuntimeError("[tpu-sync] no healthy rollout engines available for weight sync")
        t_init0 = time.perf_counter()
        just_initialized = False
        if not group.receivers_registered:
            updaters = _call_engines(
                updaters,
                "tpu_sync.init_receiver",
                lambda updater: dict(
                    controller_address=self._controller_address,
                    job_name=group.engine_job(updater.cell_id),
                    weight_shapes=weight_shapes,
                    weight_dtypes=weight_dtypes,
                    parallelism=self._parallelism,
                    release_staging_hbm=self._release_staging_hbm,
                    transfer_timeout_s=self.args.update_weight_engine_request_timeout,
                ),
                flush_cache=False,
            )
            group.receivers_registered = True
            just_initialized = True
        timings["tpu_sync/init_receiver_s"] += time.perf_counter() - t_init0

        t_prep0 = time.perf_counter()
        if self._release_staging_hbm and not just_initialized:
            updaters = _call_engines(
                updaters,
                "tpu_sync.prepare_receive",
                lambda updater: {"job_name": group.engine_job(updater.cell_id), "sync_uuid": sync_uuid},
                flush_cache=False,
            )
        timings["tpu_sync/prepare_receive_s"] += time.perf_counter() - t_prep0

        src_units = [_unit_id(group.trainer_job, rank) for rank in range(dist.get_world_size())]
        dst_units = [
            _unit_id(group.engine_job(u.cell_id), rank)
            for u in updaters
            for rank in range(self._engine_tp_sizes[u.cell_id])
        ]
        _wait_for_registration(self._controller, src_units + dst_units, timeout_s=self._registration_timeout_s)

        t_xfer0 = time.perf_counter()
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
            timings["tpu_sync/d2h_net_s"] += time.perf_counter() - t_xfer0
            return
        timings["tpu_sync/d2h_net_s"] += time.perf_counter() - t_xfer0

        t_inst0 = time.perf_counter()
        _call_engines(
            updaters,
            "tpu_sync.install",
            lambda updater: {
                "job_name": group.engine_job(updater.cell_id),
                "sync_uuid": sync_uuid,
                "timeout_s": self.args.update_weight_engine_request_timeout,
            },
            flush_cache=False,
        )
        timings["tpu_sync/engine_install_s"] += time.perf_counter() - t_inst0


@dataclasses.dataclass
class _TransferGroup:
    """One transfer round of a sync: its own trainer synchronizer, units and engine receivers."""

    index: int
    synchronizer: object = None
    signature: list[tuple] | None = None
    weights_bound: bool = False
    receivers_registered: bool = False

    @property
    def trainer_job(self) -> str:
        return f"trainer-g{self.index}"

    def engine_job(self, cell_id: str) -> str:
        return f"engine-{cell_id}-g{self.index}"


_LAYER_INDEX = re.compile(r"\.layers\.(\d+)\.")


def _split_into_layer_groups(weights: list[_LocalWeight], num_groups: int) -> list[list[_LocalWeight]]:
    """Contiguous layer ranges, so a layer's fused projections and experts arrive in one group; the rest go first."""
    layers = [int(m.group(1)) if (m := _LAYER_INDEX.search(name)) else -1 for name, _, _ in weights]
    num_layers = max(layers) + 1
    groups: list[list[_LocalWeight]] = [[] for _ in range(num_groups)]
    for weight, layer in zip(weights, layers, strict=True):
        groups[max(layer, 0) * num_groups // max(num_layers, 1)].append(weight)
    return [group for group in groups if group]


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
