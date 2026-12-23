"""Trainer-side weight staging for google/tpu-sync (FSDP/EP local shards -> rollout over DCN).

Each trainer rank collects its local FSDP / EP single-axis shards from ``iter_hf_weights``
(zero full-model All-Gather), validates the ordered HF manifest across ranks, and binds
them to its local ``WeightSynchronizer`` against the orchestrator-owned
``RaidenController``. The orchestrator's ``TpuSyncCoordinator`` drives the control plane
and rollout engine session (pause / begin / init_receiver / prepare_receive / transfer /
install / end / set_weight_version / resume).
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterator, Sequence
from typing import ClassVar, NamedTuple

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from miles.backends.fsdp_utils.dtensor import gather_full_param
from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.platforms import current_platform
from miles.ray.train_actor import StagedWeights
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


def _all_ranks_true(flag: bool) -> bool:
    world = dist.get_world_size()
    if world <= 1:
        return flag
    flags: list[bool | None] = [None] * world
    dist.all_gather_object(flags, flag, group=get_gloo_group())
    return all(bool(item) for item in flags)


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

_PUBLISH_IMPL_METRIC_KEYS: tuple[str, ...] = (
    "tpu_sync/init_receiver_s",
    "tpu_sync/prepare_receive_s",
    "tpu_sync/registration_s",
    "tpu_sync/d2h_net_s",
    "tpu_sync/engine_install_s",
)


class UpdateWeightTpuSync(WeightTransferProtocol):
    """Cross-slice DCN weight transfer protocol powered by google/tpu-sync."""

    # A new sender cannot take over receivers that a failed one left mid-sync: SGLang's
    # begin_weight_update() refuses while a session is open, and tpu_sync.init_receiver() raises
    # while the previous receiver still has an active wait. A failed sync surfaces instead of
    # being resent from another trainer cell.
    supports_sender_failover = False
    use_weight_update_session: ClassVar[bool] = False
    required_placement = WeightUpdatePlacement(gather_pp=False, gather_ep=False, gather_fsdp=False)

    def __init__(self, args) -> None:
        super().__init__(args)
        self._parallelism = args.tpu_sync_parallelism

        self._synchronizer = None
        self._weights_bound = False
        self._signature: list[tuple] | None = None
        self._controller_address: str | None = None
        self._stage_configured = False
        self._d2h_and_unbind = False
        self._staged_weights: StagedWeights | None = None
        self._collected_weights: list[_LocalWeight] = []
        self._iter_t0: float | None = None
        self._last_stage_s: float | None = None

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
        self.cell_updaters_of_cell_id = {}
        self.group_name = "miles-tpu-sync"
        self.is_sender = True

    def configure_stage(self, *, controller_address: str, d2h_and_unbind: bool = False) -> None:
        """Configure the upcoming staging pass against the orchestrator's controller."""
        if not controller_address:
            raise ValueError("[tpu-sync] controller_address must be non-empty")
        if self._weights_bound:
            raise RuntimeError("[tpu-sync] previous staged weights are still bound; release them before staging again")
        if self._controller_address is not None and self._controller_address != controller_address:
            # Force re-registration of trainer work units when attached to a new controller instance.
            self._signature = None
        self._controller_address = controller_address
        self._d2h_and_unbind = d2h_and_unbind
        self._staged_weights = None
        self._stage_configured = True

    def pop_staged_weights(self) -> StagedWeights | None:
        """Return and clear the staged metadata produced by ``after_base_weights``."""
        staged, self._staged_weights = self._staged_weights, None
        return staged

    def unbind_weights(self) -> None:
        """Release any bound device tensors and drop local tensor references (idempotent)."""
        try:
            if self._weights_bound and self._synchronizer is not None:
                self._synchronizer.unbind_weights()
        finally:
            self._weights_bound = False
            self._stage_configured = False
            self._d2h_and_unbind = False
            self._staged_weights = None
            self._collected_weights.clear()
            self._iter_t0 = None

    def record_publish_metrics(self, metrics: dict[str, float], *, unbind_s: float) -> None:
        """Record coordinator publish stage durations on rank 0 alongside the preceding stage timings."""
        if dist.get_rank() != 0:
            return
        stage_s = self._last_stage_s
        self._last_stage_s = None
        if stage_s is None:
            raise RuntimeError("[tpu-sync] record_publish_metrics() called without a preceding after_base_weights()")
        self.update_weight_metrics.update(metrics)
        self.update_weight_metrics["tpu_sync/total_transfer_s"] = (
            stage_s + sum(metrics[key] for key in _PUBLISH_IMPL_METRIC_KEYS) + unbind_s
        )

    def begin_sync(
        self,
        weight_version: int,
        iter_buckets: Callable[..., Iterator[list[tuple[str, torch.Tensor]]]],
    ) -> bool:
        if self._weights_bound:
            raise RuntimeError("[tpu-sync] cannot begin a new sync while previous staged weights remain bound")
        if not self._stage_configured or not self._controller_address:
            raise RuntimeError("[tpu-sync] configure_stage() must be called before staging weights")
        self._collected_weights = []
        self._staged_weights = None
        self._iter_t0 = None
        self._last_stage_s = None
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
        if not self._stage_configured or not self._controller_address:
            raise RuntimeError("[tpu-sync] configure_stage() must be called before after_base_weights()")
        t0 = self._iter_t0 if self._iter_t0 is not None else time.perf_counter()
        try:
            # Sort by HF name so trainer layer_idx matches TpuSyncReceiver's sorted(weight_shapes),
            # even when atomic groups, experts, and checkpoint towers arrive in separate stream segments.
            local_weights = sorted(self._collected_weights, key=lambda item: item[0])
            _sync_accelerator()
            t_iter = time.perf_counter()

            weight_shapes, weight_dtypes = _gather_and_validate_manifest(local_weights)
            manifest = tuple((name, tuple(shape), weight_dtypes[name]) for name, shape in weight_shapes.items())

            with agree_on_failure_context(context="[tpu-sync] bind weights"):
                reused_signature = self._bind(local_weights)
            t_bind = time.perf_counter()

            skip_d2h = False
            t_d2h = t_bind
            t_unbind = t_bind
            if self._d2h_and_unbind and _all_ranks_true(reused_signature):
                # Copy into host staging DRAM and release device HBM before returning so training
                # can resume while the coordinator publishes from host memory with skip_d2h=True.
                with agree_on_failure_context(context="[tpu-sync] d2h"):
                    _run_d2h(self._synchronizer)
                t_d2h = time.perf_counter()
                self._synchronizer.unbind_weights()
                self._weights_bound = False
                self._collected_weights.clear()
                dist.barrier(group=get_gloo_group())
                t_unbind = time.perf_counter()
                skip_d2h = True
            else:
                # Ensure every trainer rank has finished bind_weights() before the coordinator calls start_transfer().
                dist.barrier(group=get_gloo_group())
                t_bind = time.perf_counter()

            # When skip_d2h is False, keep Python references to bound local tensors alive in
            # ``self._collected_weights`` until ``unbind_weights()`` runs after publish.
            self._staged_weights = StagedWeights(
                manifest=manifest,
                num_trainer_ranks=dist.get_world_size(),
                skip_d2h=skip_d2h,
            )
        except BaseException:
            self.unbind_weights()
            raise
        finally:
            self._stage_configured = False
            self._d2h_and_unbind = False
            self._iter_t0 = None

        if dist.get_rank() == 0:
            if skip_d2h:
                exposed_s = t_unbind - t0
                self.update_weight_metrics.update(
                    {
                        "tpu_sync/iter_local_s": t_iter - t0,
                        "tpu_sync/bind_s": t_bind - t_iter,
                        "tpu_sync/d2h_s": t_d2h - t_bind,
                        "tpu_sync/unbind_s": t_unbind - t_d2h,
                        "tpu_sync/exposed_s": exposed_s,
                    }
                )
                logger.info(
                    "[tpu-sync] staged %d tensors (skip_d2h=True exposed=%.3fs "
                    "iter=%.3fs bind=%.3fs d2h=%.3fs unbind=%.3fs)",
                    len(manifest),
                    exposed_s,
                    t_iter - t0,
                    t_bind - t_iter,
                    t_d2h - t_bind,
                    t_unbind - t_d2h,
                )
            else:
                self._last_stage_s = t_bind - t0
                self.update_weight_metrics.update(
                    {
                        "tpu_sync/iter_local_s": t_iter - t0,
                        "tpu_sync/bind_s": t_bind - t_iter,
                    }
                )
                logger.info(
                    "[tpu-sync] staged %d tensors (iter=%.3fs bind=%.3fs)",
                    len(manifest),
                    t_iter - t0,
                    t_bind - t_iter,
                )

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
