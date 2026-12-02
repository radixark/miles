"""Low-overhead DTensor-aware gradient clipping for the TorchTitan backend.

TorchTitan's default ``dist_utils.clip_grad_norm_`` dispatches ``_foreach_norm``, ``stack``, and
``_foreach_mul_`` through ``DTensor`` across hundreds of sharded parameters, and on CPU-offloaded
gradients (``--optimizer-cpu-offload``) PyTorch's CPU ``_foreach_norm`` does not scale across host
threads and still runs an unconditional full-memory ``_foreach_mul_`` write pass when unclipped.

``clip_grad_norm_`` here unwraps local shards directly while preserving exact ``DTensor`` placement
semantics (reducing only across ``Shard`` / ``_StridedShard`` mesh axes, never ``Replicate`` axes,
and supporting multiple meshes plus ``pp_mesh``):
- Device-resident gradients (e.g. TPU HBM) run native ``_foreach_norm`` / ``_foreach_mul_`` on local
  tensors with one scalar ``all_reduce`` per sharded mesh axis and no host synchronization.
- CPU-offloaded gradients run LPT-balanced multi-threaded norm and clip passes across a reusable
  worker pool, accumulate squared norms in float64 to avoid single-precision absorption on large
  tensors, and skip the in-place scaling pass when ``total_norm <= max_norm``.
"""

from __future__ import annotations

import math
import os
import weakref
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard
from torch.utils._foreach_utils import _device_has_foreach_support

if TYPE_CHECKING:
    from torchtitan.distributed import ParallelismContext

# Contiguous CPU tensors larger than this are split into zero-copy views for load-balanced threading.
_CPU_CHUNK_ELEMS = 4 * 1024 * 1024
# Row width for 2D vector_norm reduction on CPU: limits fp32 inner reduction length so fp64 outer
# accumulation matches exact float64 within ~1e-7 while keeping row outputs in L1 cache.
_CPU_ROW_WIDTH = 16_384
# Minimum total CPU gradient elements before dispatching to the thread pool.
_CPU_THREAD_THRESHOLD_ELEMS = 1024 * 1024
# Upper bound on per-rank CPU worker threads to avoid memory-bus and scheduler contention.
_MAX_CPU_WORKERS = 16


def _local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor._local_tensor if isinstance(tensor, DTensor) else tensor


def _default_cpu_workers() -> int:
    local_ws = int(os.environ.get("LOCAL_WORLD_SIZE", 0))
    if local_ws <= 0:
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        local_ws = min(max(world_size, 1), 8)
    cpu_count = os.cpu_count() or 1
    torch_threads = max(torch.get_num_threads(), 1)
    budget = max(1, cpu_count // (local_ws * torch_threads))
    return min(budget, _MAX_CPU_WORKERS)


def _partition_cpu_work(
    tensors: list[torch.Tensor],
    num_workers: int,
    chunk_elems: int = _CPU_CHUNK_ELEMS,
) -> list[list[torch.Tensor]]:
    """Slice large contiguous tensors and LPT-balance them into at most ``num_workers`` batches."""
    slices: list[torch.Tensor] = []
    for tensor in tensors:
        numel = tensor.numel()
        if numel == 0:
            continue
        if tensor.is_contiguous() and numel > chunk_elems:
            flat = tensor.view(-1)
            for start in range(0, numel, chunk_elems):
                slices.append(flat[start : start + chunk_elems])
        else:
            slices.append(tensor)
    if not slices:
        return []
    if num_workers <= 1 or len(slices) == 1:
        return [slices]
    slices.sort(key=lambda t: t.numel(), reverse=True)
    n_buckets = min(num_workers, len(slices))
    buckets: list[list[torch.Tensor]] = [[] for _ in range(n_buckets)]
    loads = [0] * n_buckets
    for chunk in slices:
        idx = min(range(n_buckets), key=loads.__getitem__)
        buckets[idx].append(chunk)
        loads[idx] += chunk.numel()
    return [b for b in buckets if b]


def _max_nan_propagating(values: Iterable[float]) -> float:
    best = 0.0
    for value in values:
        if math.isnan(value):
            return value
        if value > best:
            best = value
    return best


def _cpu_tensor_stat(tensor: torch.Tensor, norm_type: float) -> float:
    if tensor.numel() == 0:
        return 0.0
    if math.isinf(norm_type):
        return float(torch.linalg.vector_norm(tensor, norm_type).item())
    if norm_type == 2.0:
        if tensor.is_contiguous() and tensor.numel() >= 2 * _CPU_ROW_WIDTH:
            flat = tensor.view(-1)
            full = (flat.numel() // _CPU_ROW_WIDTH) * _CPU_ROW_WIDTH
            row_norms = torch.linalg.vector_norm(flat[:full].view(-1, _CPU_ROW_WIDTH), 2.0, dim=1)
            acc = float(row_norms.double().square().sum().item())
            if full < flat.numel():
                rem = float(torch.linalg.vector_norm(flat[full:], 2.0).item())
                acc += rem * rem
            return acc
        val = float(torch.linalg.vector_norm(tensor, 2.0).item())
        return val * val
    if norm_type == 0.0:
        return float(torch.linalg.vector_norm(tensor, 0.0).item())
    val = float(torch.linalg.vector_norm(tensor, norm_type).item())
    return val**norm_type


def _cpu_batch_stat(batch: list[torch.Tensor], norm_type: float) -> float:
    if math.isinf(norm_type):
        return _max_nan_propagating(_cpu_tensor_stat(t, norm_type) for t in batch)
    return math.fsum(_cpu_tensor_stat(t, norm_type) for t in batch)


def _cpu_batch_mul(batch: list[torch.Tensor], coef: float) -> None:
    for tensor in batch:
        tensor.mul_(coef)


class _CpuClipPool:
    """Lazily-created reusable thread pool for CPU-offloaded gradient norm and clipping."""

    def __init__(self, max_workers: int | None = None) -> None:
        self._requested_workers = max_workers
        self._executor: ThreadPoolExecutor | None = None
        self._num_workers: int = 1

    def get(self) -> tuple[ThreadPoolExecutor | None, int]:
        if self._executor is not None:
            return self._executor, self._num_workers
        workers = self._requested_workers if self._requested_workers is not None else _default_cpu_workers()
        workers = max(1, workers)
        self._num_workers = workers
        if workers <= 1:
            return None, 1
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="miles-grad-clip")
        self._finalizer = weakref.finalize(self, self._executor.shutdown, False)
        return self._executor, workers

    def close(self) -> None:
        if self._executor is not None:
            self._finalizer()
            self._executor = None


def _combine_stats(stats: list[torch.Tensor], norm_type: float) -> torch.Tensor:
    if len(stats) == 1:
        return stats[0]
    first_device = stats[0].device
    stacked = torch.stack([s.to(first_device) for s in stats])
    if math.isinf(norm_type):
        return stacked.amax()
    return stacked.sum()


def _device_grads_stat(tensors: list[torch.Tensor], norm_type: float) -> torch.Tensor:
    by_device_dtype: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = defaultdict(list)
    first_device = tensors[0].device
    for tensor in tensors:
        if tensor.numel() > 0:
            by_device_dtype[(tensor.device, tensor.dtype)].append(tensor)
    if not by_device_dtype:
        return torch.zeros((), dtype=torch.float32, device=first_device)

    parts: list[torch.Tensor] = []
    for (device, _), group in by_device_dtype.items():
        if _device_has_foreach_support(device):
            per_norms = torch._foreach_norm(group, norm_type)
        else:
            per_norms = [torch.linalg.vector_norm(t, norm_type) for t in group]
        stacked = torch.stack(per_norms).float()
        if math.isinf(norm_type):
            parts.append(stacked.amax())
        elif norm_type == 2.0:
            parts.append(stacked.square().sum())
        elif norm_type == 0.0:
            parts.append(stacked.sum())
        else:
            parts.append(stacked.pow(norm_type).sum())
    return _combine_stats(parts, norm_type)


def _cpu_grads_stat(
    tensors: list[torch.Tensor],
    norm_type: float,
    pool: _CpuClipPool | None,
) -> torch.Tensor:
    total_elems = sum(t.numel() for t in tensors)
    if total_elems == 0:
        return torch.zeros((), dtype=torch.float64, device="cpu")

    executor, num_workers = (None, 1)
    if pool is not None and total_elems >= _CPU_THREAD_THRESHOLD_ELEMS:
        executor, num_workers = pool.get()

    batches = _partition_cpu_work(tensors, num_workers)
    if not batches:
        return torch.zeros((), dtype=torch.float64, device="cpu")
    if executor is not None and len(batches) > 1:
        partials = list(executor.map(lambda b: _cpu_batch_stat(b, norm_type), batches))
    else:
        partials = [_cpu_batch_stat(b, norm_type) for b in batches]

    val = _max_nan_propagating(partials) if math.isinf(norm_type) else math.fsum(partials)
    return torch.tensor(val, dtype=torch.float64, device="cpu")


def _all_reduce_stat(
    stat: torch.Tensor,
    *,
    norm_type: float,
    mesh: DeviceMesh,
    mesh_dims: tuple[int, ...],
) -> torch.Tensor:
    op = dist.ReduceOp.MAX if math.isinf(norm_type) else dist.ReduceOp.SUM
    for dim in mesh_dims:
        dist.all_reduce(stat, op=op, group=mesh.get_group(dim))
    return stat


def _fallback_clip_grad_norm_(
    parameters: list[torch.Tensor],
    max_norm: float,
    norm_type: float,
    error_if_nonfinite: bool,
    pp_mesh: DeviceMesh | None,
) -> torch.Tensor:
    try:
        from torchtitan.distributed import utils as dist_utils

        return dist_utils.clip_grad_norm_(
            parameters,
            max_norm,
            norm_type=norm_type,
            error_if_nonfinite=error_if_nonfinite,
            foreach=True,
            pp_mesh=pp_mesh,
        )
    except ModuleNotFoundError:
        params_by_mesh: dict[DeviceMesh | None, list[torch.Tensor]] = defaultdict(list)
        for param in parameters:
            if param.grad is not None:
                mesh = param.grad.device_mesh if isinstance(param.grad, DTensor) else None
                params_by_mesh[mesh].append(param)
        norms = []
        for mesh_params in params_by_mesh.values() or [[]]:
            norm = torch.nn.utils.get_total_norm(
                [p.grad for p in mesh_params if p.grad is not None],
                norm_type,
                error_if_nonfinite,
                foreach=True,
            )
            if isinstance(norm, DTensor):
                norm = norm.full_tensor()
            norms.append(norm)
        if len(norms) == 1:
            total_norm = norms[0]
        elif math.isinf(norm_type):
            total_norm = torch.stack(norms).amax()
        else:
            total_norm = sum(n**norm_type for n in norms) ** (1.0 / norm_type)
        if pp_mesh is not None:
            if math.isinf(norm_type):
                dist.all_reduce(total_norm, op=dist.ReduceOp.MAX, group=pp_mesh.get_group())
            else:
                total_norm = total_norm**norm_type
                dist.all_reduce(total_norm, op=dist.ReduceOp.SUM, group=pp_mesh.get_group())
                total_norm = total_norm ** (1.0 / norm_type)
        for mesh_params in params_by_mesh.values():
            torch.nn.utils.clip_grads_with_norm_(mesh_params, max_norm, total_norm, foreach=True)
        return total_norm


@torch.no_grad()
def clip_grad_norm_(
    parameters: torch.Tensor | Iterable[torch.Tensor],
    max_norm: float,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
    pp_mesh: DeviceMesh | None = None,
    *,
    cpu_pool: _CpuClipPool | None = None,
) -> torch.Tensor:
    """Clip gradient norm directly on local shards while preserving DTensor placement semantics.

    Returns the pre-clip global norm as a local zero-dimensional tensor with an equivalent value on
    every rank. Non-finite norms are preserved and the returned tensor is never mutated as scratch.
    """
    if isinstance(parameters, torch.Tensor):
        param_list = [parameters]
    else:
        param_list = list(parameters)

    norm_type = float(norm_type)
    max_norm = float(max_norm)

    # Non-positive norms (0-norm counts non-zero tensors rather than elements; negative norms like
    # -inf are rare) delegate to the reference implementation for exact parity.
    if norm_type <= 0.0:
        return _fallback_clip_grad_norm_(param_list, max_norm, norm_type, error_if_nonfinite, pp_mesh)

    # Group local gradient shards by (mesh, sharded_mesh_dims). Replicate axes are excluded so
    # replicated parameters are never double-counted; any Partial placement falls back safely.
    buckets: dict[tuple[DeviceMesh | None, tuple[int, ...]], list[torch.Tensor]] = defaultdict(list)
    all_cpu_grads: list[torch.Tensor] = []
    all_dev_grads: list[torch.Tensor] = []

    for param in param_list:
        grad = param.grad
        if grad is None:
            continue
        if isinstance(grad, DTensor):
            shard_dims: list[int] = []
            for mesh_dim, placement in enumerate(grad.placements):
                if isinstance(placement, (Shard, _StridedShard)):
                    shard_dims.append(mesh_dim)
                elif isinstance(placement, Replicate):
                    continue
                else:
                    return _fallback_clip_grad_norm_(param_list, max_norm, norm_type, error_if_nonfinite, pp_mesh)
            local = grad._local_tensor
            buckets[(grad.device_mesh, tuple(shard_dims))].append(local)
        else:
            local = grad
            buckets[(None, ())].append(local)

        if local.device.type == "cpu":
            all_cpu_grads.append(local)
        else:
            all_dev_grads.append(local)

    if not buckets:
        # Match other PP stages' device when participating in pp_mesh all_reduce with no local grads.
        empty_device = torch.device("cpu")
        if param_list:
            empty_device = _local_tensor(param_list[0]).device
        elif pp_mesh is not None and pp_mesh.device_type != "cpu":
            empty_device = torch.device(pp_mesh.device_type)
        empty_dtype = torch.float64 if empty_device.type == "cpu" else torch.float32
        total_stat = torch.zeros((), dtype=empty_dtype, device=empty_device)
    else:
        bucket_stats: list[torch.Tensor] = []
        for (mesh, shard_dims), local_grads in buckets.items():
            cpu_in_bucket = [t for t in local_grads if t.device.type == "cpu"]
            dev_in_bucket = [t for t in local_grads if t.device.type != "cpu"]

            sub_stats: list[torch.Tensor] = []
            if dev_in_bucket:
                sub_stats.append(_device_grads_stat(dev_in_bucket, norm_type))
            if cpu_in_bucket:
                sub_stats.append(_cpu_grads_stat(cpu_in_bucket, norm_type, cpu_pool))

            if len(sub_stats) == 2:
                # Mixed device + CPU inside one bucket: accumulate on the device in float32.
                bucket_stat = _combine_stats(
                    [sub_stats[0], sub_stats[1].to(sub_stats[0].device, torch.float32)], norm_type
                )
            else:
                bucket_stat = sub_stats[0]

            if mesh is not None and shard_dims:
                bucket_stat = _all_reduce_stat(bucket_stat, norm_type=norm_type, mesh=mesh, mesh_dims=shard_dims)
            bucket_stats.append(bucket_stat)

        # Harmonize dtypes/devices across buckets (e.g. if one mesh is on CPU and another on device).
        if any(s.device.type != "cpu" for s in bucket_stats):
            target_dev = next(s.device for s in bucket_stats if s.device.type != "cpu")
            bucket_stats = [s.to(device=target_dev, dtype=torch.float32) for s in bucket_stats]
        total_stat = _combine_stats(bucket_stats, norm_type)

    if pp_mesh is not None:
        op = dist.ReduceOp.MAX if math.isinf(norm_type) else dist.ReduceOp.SUM
        dist.all_reduce(total_stat, op=op, group=pp_mesh.get_group())

    if math.isinf(norm_type) or norm_type == 0.0:
        total_norm = total_stat.clone()
    elif norm_type == 2.0:
        total_norm = total_stat.sqrt()
    else:
        total_norm = total_stat.pow(1.0 / norm_type)

    if total_norm.dtype != torch.float32:
        total_norm = total_norm.to(torch.float32)

    if error_if_nonfinite and torch.logical_or(total_norm.isnan(), total_norm.isinf()):
        raise RuntimeError(
            f"The total norm of order {norm_type} for gradients from "
            "`parameters` is non-finite, so it cannot be clipped. To disable "
            "this error and scale the gradients by the non-finite norm anyway, "
            "set `error_if_nonfinite=False`"
        )

    if not buckets:
        return total_norm

    if all_dev_grads:
        clip_coef = max_norm / (total_norm + 1e-6)
        clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
        by_dev_dtype: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = defaultdict(list)
        for grad in all_dev_grads:
            if grad.numel() > 0:
                by_dev_dtype[(grad.device, grad.dtype)].append(grad)
        for (device, _), group in by_dev_dtype.items():
            # Keep clip_coef_clamped as a 0-d device tensor (not a Python float) so static-shape
            # backends like torch_tpu reuse one cached program across steps.
            coef_dev = clip_coef_clamped.to(device)
            if _device_has_foreach_support(device):
                torch._foreach_mul_(group, coef_dev)
            else:
                for grad in group:
                    grad.mul_(coef_dev)

    if all_cpu_grads:
        total_norm_val = float(total_norm.item())
        clip_coef_val = max_norm / (total_norm_val + 1e-6)
        # Skip the full-memory write pass when unclipped (clip_coef >= 1.0). The negated test keeps
        # NaN flowing into the scaling loop so non-finite gradients match PyTorch's clip semantics.
        if not (clip_coef_val >= 1.0):
            coef_clamped = min(clip_coef_val, 1.0) if math.isfinite(clip_coef_val) else clip_coef_val
            total_cpu_elems = sum(t.numel() for t in all_cpu_grads)
            executor, num_workers = (None, 1)
            if cpu_pool is not None and total_cpu_elems >= _CPU_THREAD_THRESHOLD_ELEMS:
                executor, num_workers = cpu_pool.get()
            batches = _partition_cpu_work(all_cpu_grads, num_workers)
            if executor is not None and len(batches) > 1:
                list(executor.map(lambda b: _cpu_batch_mul(b, coef_clamped), batches))
            else:
                for batch in batches:
                    _cpu_batch_mul(batch, coef_clamped)

    return total_norm


try:
    from torchtitan.components.optim import GradientClipper as _TorchTitanGradientClipper
except ModuleNotFoundError:  # CPU-only unit test environments without torchtitan installed
    _TorchTitanGradientClipper = None


if _TorchTitanGradientClipper is not None:

    class LocalGradientClipper(_TorchTitanGradientClipper):
        """TorchTitan ``GradientClipper`` running directly on local shards with explicit reductions."""

        @dataclass(kw_only=True, slots=True)
        class Config(_TorchTitanGradientClipper.Config):
            cpu_num_workers: int | None = None

        def __init__(self, config: Config) -> None:
            super().__init__(config)
            self._cpu_pool = _CpuClipPool(max_workers=config.cpu_num_workers)

        def clip_grad_norm_(
            self,
            parameters: list[torch.nn.Parameter],
            max_norm: float | int,
            *,
            parallelism_context: ParallelismContext,
        ) -> torch.Tensor:
            return clip_grad_norm_(
                parameters,
                max_norm,
                pp_mesh=parallelism_context.get_optional_mesh("pp"),
                cpu_pool=self._cpu_pool,
            )

        def close(self) -> None:
            self._cpu_pool.close()
