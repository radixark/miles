"""Align PyTorch FSDP2 all-gather and reduce-scatter buffers for TPU.

On TPU (torch_tpu / XLA), FSDP2's default flat communication buffers hit slow fallback paths when a unit mixes large
weights with small norms or biases whose per-rank element counts are not aligned:

- ``torch._chunk_cat`` drops to multi-concatenate copies unless every tensor has ``dim0 % world_size == 0`` and per-rank
  chunk size divisible by 1024 (inserting separate zero-pad tensors between misaligned inputs is not enough; each
  misaligned input is pre-padded individually).
- ``all_gather`` drops to a slower rewrite unless the per-rank buffer size is divisible by 1024 (and 128/256/512 can
  trigger multi-minute XLA compiles). Only the total per-rank buffer needs tail padding; ``fsdp::split_with_sizes_copy``
  discards the trailing columns on copy-out. To avoid per-parameter cast/copy ops and ``all_gather_copy_in``'s
  ``as_strided`` copy on TPU, homogeneous mixed-precision units concatenate sharded parameter buffers first (with tail
  zero padding) and perform a single dtype cast, and all units pack via ``torch.cat`` instead of
  ``torch.ops.fsdp.all_gather_copy_in``.
- ``reduce_scatter`` drops to a slower rewrite unless the buffer is 2D with a 128-element minor dimension and the
  per-rank total is a multiple of 49,152 for non-trivial units (``>= 16,384`` elements per rank).

The hooks wrap ``foreach_all_gather`` and ``foreach_reduce`` without duplicating ``foreach_reduce`` or
``foreach_all_gather_copy_out``, so they work across both PyTorch 2.11 (6-tuple ``foreach_reduce`` return) and 2.14+
(7-tuple return).
"""

from __future__ import annotations

import inspect
import logging
import math
from collections.abc import Callable, Sequence
from itertools import chain
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import _get_device_handle
from torch.distributed.fsdp._fully_shard import _fsdp_collectives, _fsdp_param_group
from torch.distributed.fsdp._fully_shard._fsdp_api import AllGather, ReduceScatter
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam, ShardedState

logger = logging.getLogger(__name__)

# Per-rank chunk alignment for _chunk_cat inputs and all-gather totals (elements).
PER_RANK_ALIGN = 1024
# Per-rank total alignment for non-trivial reduce-scatter buffers (elements; divisible by 1024 and 16,384).
REDUCE_SCATTER_TAIL_ALIGN = 49152
# Keep tiny units (e.g. a standalone RMSNorm in the root FSDP unit) aligned to PER_RANK_ALIGN instead of 49,152.
REDUCE_SCATTER_TAIL_MIN_ELEMENTS = 16384
# Minor dimension for the 2D reduce-scatter view.
REDUCE_SCATTER_MINOR_DIM = 128

_EXPECTED_FOREACH_ALL_GATHER_PARAMS = (
    "fsdp_params",
    "group",
    "async_op",
    "all_gather_copy_in_stream",
    "all_gather_stream",
    "device",
    "all_gather_comm",
)
_EXPECTED_FOREACH_REDUCE_PARAMS = (
    "fsdp_params",
    "unsharded_grads",
    "reduce_scatter_group",
    "reduce_scatter_stream",
    "reduce_scatter_comm",
    "orig_dtype",
    "reduce_dtype",
    "device",
    "gradient_divide_factor",
    "all_reduce_group",
    "all_reduce_stream",
    "all_reduce_grads",
    "partial_reduce_output",
    "all_reduce_hook",
    "force_sum_reduction_for_comms",
)

_orig_foreach_all_gather: Callable[..., Any] | None = None
_orig_foreach_reduce: Callable[..., Any] | None = None
_installed_device: str | None = None
# Kept alive at module scope so PyTorch does not unregister the split_with_sizes_copy override on GC.
_fsdp_impl_lib: torch.library.Library | None = None


def _align_up(value: int, align: int) -> int:
    return math.ceil(value / align) * align


def _positional_or_keyword_params(fn: Callable[..., Any]) -> tuple[str, ...] | None:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return None
    if not all(param.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for param in params.values()):
        return None
    return tuple(params)


def _prepad_grad(grad: torch.Tensor, world_size: int, orig_chunk: int, aligned_chunk: int) -> torch.Tensor:
    """Zero-pad a Shard(0) gradient so dim 0 divides ``world_size`` and each rank chunk has ``aligned_chunk`` elems."""
    d0 = grad.shape[0]
    padded_d0 = math.ceil(d0 / world_size) * world_size
    flat = grad.contiguous().view(-1)
    padded_raw_numel = world_size * orig_chunk
    if flat.numel() < padded_raw_numel:
        flat = F.pad(flat, (0, padded_raw_numel - flat.numel()))
    if aligned_chunk == orig_chunk:
        return flat.view(padded_d0, *grad.shape[1:])
    return F.pad(flat.view(world_size, orig_chunk), (0, aligned_chunk - orig_chunk)).reshape(-1)


class _View2DReduceScatter(ReduceScatter):
    """Forwards allocation and exposes contiguous 1D reduce-scatter buffers as 2D ``(-1, 128)`` views."""

    def __init__(self, inner: ReduceScatter) -> None:
        self._inner = inner

    def allocate(
        self,
        size: Sequence[int | torch.SymInt],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        return self._inner.allocate(size, dtype=dtype, device=device)

    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        op: Any,
        async_op: bool = False,
    ) -> dist.Work | None:
        if (
            output_tensor.ndim == 1
            and input_tensor.ndim == 1
            and output_tensor.is_contiguous()
            and input_tensor.is_contiguous()
            and output_tensor.numel() > 0
            and output_tensor.numel() % REDUCE_SCATTER_MINOR_DIM == 0
            and input_tensor.numel() % REDUCE_SCATTER_MINOR_DIM == 0
        ):
            output_tensor = output_tensor.view(-1, REDUCE_SCATTER_MINOR_DIM)
            input_tensor = input_tensor.view(-1, REDUCE_SCATTER_MINOR_DIM)
        return self._inner(
            output_tensor=output_tensor,
            input_tensor=input_tensor,
            group=group,
            op=op,
            async_op=async_op,
        )


def _split_with_sizes_copy_strip_tail(
    all_gather_output: torch.Tensor,
    all_gather_input_split_sizes: list[int],
    dim: int = 0,
    *,
    out: list[torch.Tensor],
) -> None:
    total = sum(all_gather_input_split_sizes)
    dim_size = all_gather_output.size(dim)
    tail = dim_size - total
    if tail < 0:
        raise ValueError(
            f"fsdp::split_with_sizes_copy split sizes sum to {total}, exceeding dim {dim} size {dim_size}"
        )
    if tail == 0:
        torch.split_with_sizes_copy(all_gather_output, all_gather_input_split_sizes, dim=dim, out=out)
        return
    norm_dim = dim if dim >= 0 else dim + all_gather_output.ndim
    scratch_shape = [*all_gather_output.shape[:norm_dim], tail, *all_gather_output.shape[norm_dim + 1 :]]
    scratch = torch.empty(scratch_shape, dtype=all_gather_output.dtype, device=all_gather_output.device)
    torch.split_with_sizes_copy(
        all_gather_output,
        [*all_gather_input_split_sizes, tail],
        dim=dim,
        out=[*out, scratch],
    )


def _can_fast_cast_all_gather(fsdp_params: list[FSDPParam]) -> bool:
    """Whether ``fsdp_params`` can bypass ``_get_param_all_gather_inputs`` for a single cat + cast."""
    if torch.compiler.is_compiling():
        return False
    first_dtype = fsdp_params[0].param_dtype
    if first_dtype is None or first_dtype == torch.uint8:
        return False
    # FSDP pads uneven nonzero-dim shards between rows, before the flat buffer's alignment padding.
    return all(
        p.param_dtype == first_dtype
        and not p.offload_to_cpu
        and not getattr(p, "needs_nonzero_dim_padding", False)  # config-access-exempt: added in torch 2.16
        and p.sharded_state in (ShardedState.SHARDED, ShardedState.SHARDED_POST_FORWARD)
        and not hasattr(
            p._sharded_local_tensor, "fsdp_pre_all_gather"
        )  # config-access-exempt: optional FSDP2 tensor-subclass hook matching _fsdp_collectives
        for p in fsdp_params
    )


def _pack_all_gather_input(
    fsdp_params: list[FSDPParam],
    device: torch.device,
) -> tuple[torch.Tensor, int, torch.dtype, list[list[torch.dtype]], list[list[int]], list[int]]:
    """Build the flat (tail-padded) per-rank all-gather input via ``torch.cat`` and optional fused cast."""
    if _can_fast_cast_all_gather(fsdp_params):
        dtype = fsdp_params[0].param_dtype
        raw_inputs: list[torch.Tensor] = [
            p._sharded_param_data if p.sharded_state == ShardedState.SHARDED else p._sharded_post_forward_param_data
            for p in fsdp_params
        ]
        inp_split_sizes = [t.numel() for t in raw_inputs]
        raw_numel = sum(inp_split_sizes)
        padded_numel = _align_up(raw_numel, PER_RANK_ALIGN)
        tail = padded_numel - raw_numel
        if len({t.dtype for t in raw_inputs}) == 1:
            parts = [t.reshape(-1) for t in raw_inputs]
            if tail > 0:
                parts.append(torch.zeros((tail,), dtype=parts[0].dtype, device=device))
            all_gather_input = torch.cat(parts, dim=0)
            if all_gather_input.dtype != dtype:
                all_gather_input = all_gather_input.to(dtype)
        else:
            parts = [t.reshape(-1).to(dtype) for t in raw_inputs]
            if tail > 0:
                parts.append(torch.zeros((tail,), dtype=dtype, device=device))
            all_gather_input = torch.cat(parts, dim=0)
        return (
            all_gather_input,
            padded_numel,
            dtype,
            [[dtype] for _ in fsdp_params],
            [[n] for n in inp_split_sizes],
            inp_split_sizes,
        )

    param_all_gather_inputs = _fsdp_collectives._get_param_all_gather_inputs(fsdp_params)
    (
        param_all_gather_input_dtypes,
        param_all_gather_input_numels,
        dtype,
    ) = _fsdp_collectives._get_all_gather_input_metadatas(param_all_gather_inputs)
    if dtype == torch.uint8:
        all_gather_inputs = [t.view(torch.uint8) for ts in param_all_gather_inputs for t in ts]
    else:
        all_gather_inputs = [*chain.from_iterable(param_all_gather_inputs)]
    inp_split_sizes = [t.numel() for t in all_gather_inputs]
    raw_numel = sum(inp_split_sizes)
    padded_numel = _align_up(raw_numel, PER_RANK_ALIGN) if dtype != torch.uint8 else raw_numel
    tail = padded_numel - raw_numel
    parts = [t.reshape(-1) for t in all_gather_inputs]
    if tail > 0:
        parts.append(torch.zeros((tail,), dtype=dtype, device=device))
    all_gather_input = torch.cat(parts, dim=0)
    return (
        all_gather_input,
        padded_numel,
        dtype,
        param_all_gather_input_dtypes,
        param_all_gather_input_numels,
        inp_split_sizes,
    )


def _make_foreach_all_gather(orig: Callable[..., Any], target_device: str) -> Callable[..., Any]:
    @torch.no_grad()
    def _aligned_foreach_all_gather(
        fsdp_params: list[FSDPParam],
        group: dist.ProcessGroup,
        async_op: bool,
        all_gather_copy_in_stream: torch.Stream,
        all_gather_stream: torch.Stream,
        device: torch.device,
        all_gather_comm: AllGather,
    ) -> _fsdp_collectives.AllGatherResult | None:
        world_size = group.size()
        if device.type != target_device or world_size <= 1 or not fsdp_params:
            return orig(
                fsdp_params,
                group,
                async_op,
                all_gather_copy_in_stream,
                all_gather_stream,
                device,
                all_gather_comm,
            )

        device_handle = _get_device_handle(device.type)
        with device_handle.stream(all_gather_copy_in_stream):
            (
                all_gather_input,
                padded_numel,
                dtype,
                param_all_gather_input_dtypes,
                param_all_gather_input_numels,
                inp_split_sizes,
            ) = _pack_all_gather_input(fsdp_params, device)
            all_gather_output = all_gather_comm.allocate((padded_numel * world_size,), dtype=dtype, device=device)
        all_gather_stream.wait_stream(all_gather_copy_in_stream)
        with device_handle.stream(all_gather_stream):
            all_gather_work = all_gather_comm(
                output_tensor=all_gather_output,
                input_tensor=all_gather_input,
                group=group,
                async_op=async_op,
            )
            all_gather_event = all_gather_stream.record_event()
            return _fsdp_collectives.AllGatherResult(
                all_gather_output,
                all_gather_event,
                all_gather_work,
                param_all_gather_input_dtypes,
                param_all_gather_input_numels,
                inp_split_sizes,
            )

    return _aligned_foreach_all_gather


def _prepare_aligned_grads(
    fsdp_params: list[FSDPParam],
    unsharded_grads: list[torch.Tensor],
    world_size: int,
    device: torch.device,
) -> list[torch.Tensor] | None:
    """Return a replacement grad list with aligned chunks + optional tail pad, or ``None`` to fall back unchanged."""
    if not unsharded_grads or len(unsharded_grads) != len(fsdp_params):
        return None
    if len({grad.dtype for grad in unsharded_grads}) != 1:
        return None

    aligned_grads: list[torch.Tensor] = []
    shard_sum = 0
    for fsdp_param, grad in zip(fsdp_params, unsharded_grads, strict=True):
        if grad.ndim == 0:
            return None
        shard_dim = fsdp_param.fsdp_placement.dim
        if shard_dim != 0:
            if grad.size(shard_dim) % world_size != 0:
                return None
            chunk_numel = grad.numel() // world_size
            if chunk_numel % PER_RANK_ALIGN != 0:
                return None
            aligned_grads.append(grad)
            shard_sum += chunk_numel
            continue

        d0 = grad.shape[0]
        if d0 == 0:
            return None
        row_numel = grad.numel() // d0
        orig_chunk = math.ceil(d0 / world_size) * row_numel
        aligned_chunk = _align_up(orig_chunk, PER_RANK_ALIGN)
        if aligned_chunk == orig_chunk and d0 % world_size == 0:
            aligned_grads.append(grad)
        else:
            aligned_grads.append(_prepad_grad(grad, world_size, orig_chunk, aligned_chunk))
        shard_sum += aligned_chunk

    tail_align = REDUCE_SCATTER_TAIL_ALIGN if shard_sum >= REDUCE_SCATTER_TAIL_MIN_ELEMENTS else PER_RANK_ALIGN
    tail_pad = _align_up(shard_sum, tail_align) - shard_sum
    if tail_pad > 0:
        aligned_grads.append(torch.zeros((world_size * tail_pad,), dtype=unsharded_grads[0].dtype, device=device))
    return aligned_grads


def _make_foreach_reduce(orig: Callable[..., Any], target_device: str) -> Callable[..., Any]:
    @torch.no_grad()
    def _aligned_foreach_reduce(
        fsdp_params: list[FSDPParam],
        unsharded_grads: list[torch.Tensor],
        reduce_scatter_group: dist.ProcessGroup | None,
        reduce_scatter_stream: torch.Stream,
        reduce_scatter_comm: ReduceScatter,
        orig_dtype: torch.dtype | None,
        reduce_dtype: torch.dtype | None,
        device: torch.device,
        gradient_divide_factor: float | None,
        all_reduce_group: dist.ProcessGroup | None,
        all_reduce_stream: torch.Stream,
        all_reduce_grads: bool,
        partial_reduce_output: torch.Tensor | None,
        all_reduce_hook: Callable[[torch.Tensor], None] | None,
        force_sum_reduction_for_comms: bool = False,
    ) -> Any:
        world_size = reduce_scatter_group.size() if reduce_scatter_group is not None else 1
        comm = reduce_scatter_comm
        if device.type == target_device and world_size > 1 and all_reduce_hook is None:
            aligned = _prepare_aligned_grads(fsdp_params, unsharded_grads, world_size, device)
            if aligned is not None:
                # Replace in place and drop the local list so PyTorch's ``unsharded_grads.clear()`` frees the padded
                # copies immediately.
                unsharded_grads[:] = aligned
                comm = _View2DReduceScatter(reduce_scatter_comm)
            del aligned
        return orig(
            fsdp_params,
            unsharded_grads,
            reduce_scatter_group,
            reduce_scatter_stream,
            comm,
            orig_dtype,
            reduce_dtype,
            device,
            gradient_divide_factor,
            all_reduce_group,
            all_reduce_stream,
            all_reduce_grads,
            partial_reduce_output,
            all_reduce_hook,
            force_sum_reduction_for_comms,
        )

    return _aligned_foreach_reduce


def _install_for_device(*, device_type: str, dispatch_key: str) -> None:
    global _orig_foreach_all_gather, _orig_foreach_reduce, _installed_device, _fsdp_impl_lib
    if _installed_device == device_type:
        return
    if _installed_device is not None:
        raise RuntimeError(
            f"fsdp_align is already installed for {_installed_device!r}, cannot switch to {device_type!r}"
        )

    orig_ag = _fsdp_collectives.foreach_all_gather
    orig_rs = _fsdp_collectives.foreach_reduce
    patched_ag = False
    patched_rs = False

    ag_params = _positional_or_keyword_params(orig_ag)
    if ag_params == _EXPECTED_FOREACH_ALL_GATHER_PARAMS:
        _orig_foreach_all_gather = orig_ag
        wrapped_ag = _make_foreach_all_gather(orig_ag, device_type)
        lib = torch.library.Library("fsdp", "IMPL", dispatch_key)
        lib.impl("split_with_sizes_copy", _split_with_sizes_copy_strip_tail, allow_override=True)
        _fsdp_impl_lib = lib
        _fsdp_collectives.foreach_all_gather = wrapped_ag
        _fsdp_param_group.foreach_all_gather = wrapped_ag
        patched_ag = True
    else:
        logger.warning(
            "Skipping FSDP2 foreach_all_gather alignment on torch %s: unexpected signature %s",
            torch.__version__,
            ag_params,
        )

    rs_params = _positional_or_keyword_params(orig_rs)
    if rs_params == _EXPECTED_FOREACH_REDUCE_PARAMS:
        _orig_foreach_reduce = orig_rs
        wrapped_rs = _make_foreach_reduce(orig_rs, device_type)
        _fsdp_collectives.foreach_reduce = wrapped_rs
        _fsdp_param_group.foreach_reduce = wrapped_rs
        patched_rs = True
    else:
        logger.warning(
            "Skipping FSDP2 foreach_reduce alignment on torch %s: unexpected signature %s",
            torch.__version__,
            rs_params,
        )

    _installed_device = device_type
    if patched_ag or patched_rs:
        logger.info(
            "Installed FSDP2 collective alignment for %s (all_gather=%s, reduce=%s, per_rank=%d, rs_tail=%d, rs_minor=%d)",
            device_type,
            patched_ag,
            patched_rs,
            PER_RANK_ALIGN,
            REDUCE_SCATTER_TAIL_ALIGN,
            REDUCE_SCATTER_MINOR_DIM,
        )


def install() -> None:
    """Install FSDP2 collective alignment hooks for TPU (idempotent)."""
    _install_for_device(device_type="tpu", dispatch_key="PrivateUse1")
