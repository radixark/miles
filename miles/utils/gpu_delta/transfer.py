"""Shared CUDA transfer, packing, occupancy, and pinned-metadata primitives for GPU delta.

Used by both trainers (``encoder.py``) and receivers (``codec.py``, ``apply.py``)
so general-purpose H2D/pack optimizations remain decoupled from any specific inner codec.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl

_COPY_BLOCK = 512
_MAX_COPY_SPAN = 1 << 20


class PinnedInt64Buffer:
    """Reusable grow-only pinned int64 scratch buffer to avoid per-batch ``cudaHostAlloc`` churn."""

    __slots__ = ("_buf",)

    def __init__(self):
        self._buf: torch.Tensor | None = None

    def view(self, shape: tuple[int, ...]) -> torch.Tensor:
        needed = 1
        for dim in shape:
            needed *= dim
        if self._buf is None or self._buf.numel() < needed:
            capacity = max(needed, self._buf.numel() * 2 if self._buf is not None else needed)
            self._buf = torch.empty(capacity, dtype=torch.int64, device="cpu", pin_memory=True)
        return self._buf[:needed].view(shape)


@lru_cache(maxsize=None, typed=True)
def resident_ctas(kernel, device_index: int) -> int:
    """One resource-residency CTA wave for a compiled Triton kernel, cached per device."""
    from cuda.bindings import driver

    with torch.cuda.device(device_index):
        status, blocks = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            driver.CUfunction(int(kernel.function)),
            kernel.metadata.num_warps * 32,
            kernel.metadata.shared,
        )
        if status != driver.CUresult.CUDA_SUCCESS or blocks <= 0:
            raise RuntimeError(f"CUDA occupancy query failed: status={status}, blocks={blocks}")
        return blocks * torch.cuda.get_device_properties(device_index).multi_processor_count


def split_copy_spans(srcs, dsts, lens, max_span: int = _MAX_COPY_SPAN):
    """Split any span larger than ``max_span`` (a multiple of 16) so every CTA has bounded work."""
    srcs_arr = np.asarray(srcs, dtype=np.int64)
    dsts_arr = np.asarray(dsts, dtype=np.int64)
    lens_arr = np.asarray(lens, dtype=np.int64)
    if not len(lens_arr) or int(lens_arr.max()) <= max_span:
        return srcs_arr, dsts_arr, lens_arr
    out_s, out_d, out_l = [], [], []
    for src, dst, length in zip(srcs_arr.tolist(), dsts_arr.tolist(), lens_arr.tolist(), strict=True):
        if length <= max_span:
            out_s.append(src)
            out_d.append(dst)
            out_l.append(length)
        else:
            pos = 0
            while pos < length:
                chunk = min(max_span, length - pos)
                out_s.append(src + pos)
                out_d.append(dst + pos)
                out_l.append(chunk)
                pos += chunk
    return (
        np.asarray(out_s, dtype=np.int64),
        np.asarray(out_d, dtype=np.int64),
        np.asarray(out_l, dtype=np.int64),
    )


def stage_span_table(srcs, dsts, lens, device, alloc_pinned=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``(srcs, dsts, lens)`` into pinned int64 host memory and enqueue an async H2D copy."""
    count = len(lens)
    staged = (
        alloc_pinned((3, count))
        if alloc_pinned is not None
        else torch.empty((3, count), dtype=torch.int64, device="cpu", pin_memory=True)
    )
    staged_np = staged.numpy()
    staged_np[0] = srcs
    staged_np[1] = dsts
    staged_np[2] = lens
    return staged, staged.to(device, non_blocking=True)


@triton.jit
def _copy_span_bytes(src_addr, dst_addr, length, BLOCK: tl.constexpr):
    """Copy ``length`` bytes from ``src_addr`` to ``dst_addr``, vectorized on 8-byte alignment."""
    src_u8 = src_addr.to(tl.pointer_type(tl.uint8))
    dst_u8 = dst_addr.to(tl.pointer_type(tl.uint8))
    offs = tl.arange(0, BLOCK)
    if ((src_addr & 7) == 0) & ((dst_addr & 7) == 0):
        words = length // 8
        src_u64 = tl.multiple_of(src_addr.to(tl.pointer_type(tl.uint64)), 8)
        dst_u64 = tl.multiple_of(dst_addr.to(tl.pointer_type(tl.uint64)), 8)
        for base in range(0, words, BLOCK):
            idx = base + offs
            mask = idx < words
            tl.store(dst_u64 + idx, tl.load(src_u64 + idx, mask, other=0), mask)
        tail_start = words * 8
        tail = tl.arange(0, 8)
        tmask = tail_start + tail < length
        tl.store(dst_u8 + tail_start + tail, tl.load(src_u8 + tail_start + tail, tmask, other=0), tmask)
    else:
        for base in range(0, length, BLOCK):
            idx = base + offs
            mask = idx < length
            tl.store(dst_u8 + idx, tl.load(src_u8 + idx, mask, other=0), mask)


@triton.jit(do_not_specialize=["host_base", "dev_base", "srcs", "dsts", "lens", "nspans"])
def _gather_h2d_kernel(host_base, dev_base, srcs, dsts, lens, nspans, BLOCK: tl.constexpr):
    """Gather disjoint spans from a pinned host arena into a device buffer in one launch."""
    pid = tl.program_id(0)
    if pid < nspans:
        src_addr = host_base + tl.load(srcs.to(tl.pointer_type(tl.int64)) + pid)
        dst_addr = dev_base + tl.load(dsts.to(tl.pointer_type(tl.int64)) + pid)
        length = tl.load(lens.to(tl.pointer_type(tl.int64)) + pid)
        _copy_span_bytes(src_addr, dst_addr, length, BLOCK)


@triton.jit(do_not_specialize=["arena_base", "total_bytes", "src_ptrs", "dst_offs", "lens", "nspans"])
def _pack_gpu_slices_kernel(arena_base, total_bytes, src_ptrs, dst_offs, lens, nspans, BLOCK: tl.constexpr):
    """Pack disjoint GPU slices into one 16-byte-aligned device arena with zeroed inter-slice padding."""
    pid = tl.program_id(0)
    if pid < nspans:
        src_addr = tl.load(src_ptrs.to(tl.pointer_type(tl.int64)) + pid)
        dst_off = tl.load(dst_offs.to(tl.pointer_type(tl.int64)) + pid)
        length = tl.load(lens.to(tl.pointer_type(tl.int64)) + pid)
        dst_addr = arena_base + dst_off
        _copy_span_bytes(src_addr, dst_addr, length, BLOCK)
        pad = (-length) & 15
        if (pad > 0) & (dst_off + length + pad <= total_bytes):
            dst_u8 = dst_addr.to(tl.pointer_type(tl.uint8))
            pl = tl.arange(0, 16)
            tl.store(dst_u8 + length + pl, tl.zeros((16,), dtype=tl.uint8), pl < pad)


@lru_cache(maxsize=None, typed=True)
def compiled_gather_h2d(device_index: int):
    """Compile and load the pinned-host H2D gather kernel once per CUDA device."""
    address = 1 << 40
    with torch.cuda.device(device_index):
        kernel = _gather_h2d_kernel.warmup(
            *[address] * 5,
            1,
            BLOCK=_COPY_BLOCK,
            grid=(1, 1, 1),
            num_warps=4,
        )
        _ = kernel.run
        return kernel


@lru_cache(maxsize=None, typed=True)
def compiled_pack_gpu(device_index: int):
    """Compile and load the GPU arena pack kernel once per CUDA device."""
    address = 1 << 40
    with torch.cuda.device(device_index):
        kernel = _pack_gpu_slices_kernel.warmup(
            address,
            address,
            *[address] * 3,
            1,
            BLOCK=_COPY_BLOCK,
            grid=(1, 1, 1),
            num_warps=4,
        )
        _ = kernel.run
        return kernel
