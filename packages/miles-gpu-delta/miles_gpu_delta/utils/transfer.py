"""Shared CUDA transfer, packing, occupancy, and pinned-metadata primitives for GPU delta.

Used by both trainers (``encoder.py``) and receivers (``codec.py``, ``apply.py``)
so general-purpose H2D/pack optimizations remain decoupled from any specific inner codec.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import platform
import sys
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

_COPY_BLOCK = 2048
_PACK_BLOCK = 1024
_COPY_WARPS = 8
_MAX_COPY_SPAN = 1 << 20
# Persistent CTA cap for SM-based H2D gather: 24 CTAs saturate 128-bit v2.b64 PCIe reads
# while leaving the remaining SMs free for concurrent decode/apply compute.
GATHER_MAX_CTAS = 24
# cuMemcpyBatchAsync_v2 runs on hardware Copy Engine (0 SM usage) but incurs per-span
# driver submission cost; gate on large mean span (>=1 MiB) and bounded span count (<=128)
# so CPU submission stays sub-millisecond while high-span scattered batches use Triton.
BATCH_MEMCPY_MIN_MEAN_SPAN_BYTES = 1 << 20
BATCH_MEMCPY_MAX_SPANS = 128

_MPOL_DEFAULT = 0
_MPOL_PREFERRED = 1
_SET_MEMPOLICY_SYSCALL = {"x86_64": 238, "aarch64": 237}

_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_LOCATION_TYPE_HOST = 2
_CU_MEMCPY_SRC_ACCESS_ORDER_STREAM = 1
_CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE = 1


class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUmemcpyAttributes(ctypes.Structure):
    _fields_ = [
        ("srcAccessOrder", ctypes.c_int),
        ("srcLocHint", _CUmemLocation),
        ("dstLocHint", _CUmemLocation),
        ("flags", ctypes.c_uint),
    ]


@lru_cache(maxsize=1)
def _batch_memcpy_loader():
    """Bind CUDA 13 ``cuMemcpyBatchAsync_v2`` from ``libcuda.so.1`` on 64-bit Linux, or return None."""
    if sys.platform != "linux" or ctypes.sizeof(ctypes.c_size_t) != 8:
        return None
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        fn = lib.cuMemcpyBatchAsync_v2
    except (OSError, AttributeError):
        return None
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    zero_idx = (ctypes.c_size_t * 1)(0)
    return fn, zero_idx


def batch_memcpy_h2d_available() -> bool:
    """True when CUDA 13 ``cuMemcpyBatchAsync_v2`` is available in the loaded driver."""
    return _batch_memcpy_loader() is not None


def use_batch_memcpy_h2d(count: int, total_bytes: int) -> bool:
    """Use copy engines for a bounded number of large spans, SM gather otherwise."""
    return (
        0 < count <= BATCH_MEMCPY_MAX_SPANS
        and total_bytes >= BATCH_MEMCPY_MIN_MEAN_SPAN_BYTES * count
        and batch_memcpy_h2d_available()
    )


@cache
def _h2d_batch_attrs(device_index: int) -> _CUmemcpyAttributes:
    return _CUmemcpyAttributes(
        srcAccessOrder=_CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
        srcLocHint=_CUmemLocation(_CU_MEM_LOCATION_TYPE_HOST, 0),
        dstLocHint=_CUmemLocation(_CU_MEM_LOCATION_TYPE_DEVICE, device_index),
        flags=_CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE,
    )


def batch_memcpy_h2d_async(
    dst_ptrs: np.ndarray,
    src_ptrs: np.ndarray,
    sizes: np.ndarray,
    device_index: int,
    stream,
) -> None:
    """Enqueue a batched pinned-host-to-device DMA transfer via ``cuMemcpyBatchAsync_v2``.

    ``dst_ptrs``, ``src_ptrs``, and ``sizes`` are 1-D ``uint64`` arrays of equal length.
    """
    count = len(sizes)
    if not count:
        return
    stream_handle = stream if isinstance(stream, int) else int(stream.cuda_stream)
    if not stream_handle:
        raise ValueError("cuMemcpyBatchAsync_v2 does not accept the legacy NULL stream")
    loaded = _batch_memcpy_loader()
    if loaded is None:
        raise RuntimeError("cuMemcpyBatchAsync_v2 is unavailable on this driver")
    fn, zero_idx = loaded
    dst_arr = np.ascontiguousarray(dst_ptrs, dtype=np.uint64)
    src_arr = np.ascontiguousarray(src_ptrs, dtype=np.uint64)
    len_arr = np.ascontiguousarray(sizes, dtype=np.uint64)
    attrs = _h2d_batch_attrs(device_index)
    status = fn(
        dst_arr.ctypes.data,
        src_arr.ctypes.data,
        len_arr.ctypes.data,
        count,
        ctypes.byref(attrs),
        zero_idx,
        1,
        stream_handle,
    )
    if status:
        raise RuntimeError(f"cuMemcpyBatchAsync_v2 failed: CUDA {status}")


@cache
def _device_numa_id(device_index: int) -> int | None:
    """Return the CUDA host NUMA node ID for ``device_index``, or None if unavailable."""
    if sys.platform != "linux" or device_index is None or device_index < 0:
        return None
    try:
        from miles_gpu_delta.utils.memory import _check, _driver

        driver = _driver()
        numa = _check(
            driver.cuDeviceGetAttribute(driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, device_index),
            "HOST_NUMA_ID",
        )
        return int(numa) if numa is not None and numa >= 0 else None
    except (OSError, RuntimeError, ValueError, ImportError, AttributeError):
        return None


@cache
def _device_numa_policy(device_index: int):
    """Return ``(libc, sysno, nodemask_array, maxnode)`` for ``device_index``'s host NUMA node, or None."""
    if sys.platform != "linux" or device_index is None or device_index < 0:
        return None
    sysno = _SET_MEMPOLICY_SYSCALL.get(platform.machine())
    if sysno is None:
        return None
    numa = _device_numa_id(device_index)
    if numa is None:
        return None
    try:
        word_bits = ctypes.sizeof(ctypes.c_ulong) * 8
        n_words = numa // word_bits + 1
        mask = (ctypes.c_ulong * n_words)()
        mask[numa // word_bits] = 1 << (numa % word_bits)
        libc = ctypes.CDLL(None, use_errno=True)
        return libc, sysno, mask, n_words * word_bits
    except (OSError, RuntimeError, ValueError, ImportError, AttributeError):
        return None


@cache
def _device_numa_cpus(device_index: int) -> frozenset[int] | None:
    """Return the online CPU set of ``device_index``'s local host NUMA node, or None."""
    numa = _device_numa_id(device_index)
    if numa is None:
        return None
    try:
        raw = Path(f"/sys/devices/system/node/node{numa}/cpulist").read_text().strip()
        if not raw:
            return None
        cpus: set[int] = set()
        for part in raw.split(","):
            part = part.strip()
            if "-" in part:
                start, end = part.split("-", 1)
                cpus.update(range(int(start), int(end) + 1))
            elif part:
                cpus.add(int(part))
        return frozenset(cpus) if cpus else None
    except (OSError, ValueError):
        return None


def bind_thread_to_device_numa(device_index: int | None) -> None:
    """Pin only the calling thread to ``device_index``'s local host NUMA CPUs (within existing affinity).

    On multi-socket hosts, reading a device-local ``PinnedHostSlab`` (e.g. SHA-256 and file
    writes) from the remote socket can lose >2x throughput across the inter-socket link.
    Linux ``sched_setaffinity(0, ...)`` affects only the calling thread and strictly intersects
    with the process/cgroup affinity mask. Falls back silently if unavailable.
    """
    if sys.platform != "linux" or device_index is None:
        return
    numa_cpus = _device_numa_cpus(device_index)
    if not numa_cpus:
        return
    with contextlib.suppress(OSError, AttributeError, ValueError):
        allowed = os.sched_getaffinity(0)
        local = allowed & numa_cpus
        if local and local != allowed:
            os.sched_setaffinity(0, local)


@contextlib.contextmanager
def preferred_device_numa(device_index: int | None):
    """Temporarily prefer allocations on ``device_index``'s local host NUMA node.

    Uses ``MPOL_PREFERRED`` rather than ``MPOL_BIND`` so pages land on the GPU's local
    memory controller for full PCIe H2D/D2H bandwidth while still spilling cleanly to
    other nodes under memory pressure. Falls back silently if unavailable or seccomp-blocked.
    """
    config = _device_numa_policy(device_index) if device_index is not None else None
    if config is None:
        yield
        return
    libc, sysno, mask, maxnode = config
    applied = False
    try:
        applied = libc.syscall(sysno, _MPOL_PREFERRED, ctypes.byref(mask), ctypes.c_ulong(maxnode)) == 0
    except (OSError, AttributeError):
        applied = False
    try:
        yield
    finally:
        if applied:
            with contextlib.suppress(OSError, AttributeError):
                libc.syscall(sysno, _MPOL_DEFAULT, None, ctypes.c_ulong(0))


class PinnedInt64Buffer:
    """Reusable grow-only pinned int64 scratch buffer to avoid per-batch ``cudaHostAlloc`` churn."""

    __slots__ = ("_buf", "_device_index")

    def __init__(self, device_index: int | None = None):
        self._buf: torch.Tensor | None = None
        self._device_index = device_index

    def view(self, shape: tuple[int, ...]) -> torch.Tensor:
        needed = 1
        for dim in shape:
            needed *= dim
        if self._buf is None or self._buf.numel() < needed:
            capacity = max(needed, self._buf.numel() * 2 if self._buf is not None else needed)
            self._buf = None
            with preferred_device_numa(self._device_index):
                self._buf = torch.empty(capacity, dtype=torch.int64, device="cpu", pin_memory=True)
        return self._buf[:needed].view(shape)


class PinnedByteBuffer:
    """Reusable pinned uint8 buffer backed by an exact ``PinnedHostSlab``.

    Avoids PyTorch ``CachingHostAllocator`` power-of-2 rounding and permanent cache
    retention: growth and ``clear()`` unmap immediately to return RSS to the OS, and
    an oversized startup slab automatically shrinks after ``shrink_after`` consecutive
    small steady-state uses.
    """

    __slots__ = ("_slab", "_device_index", "_align_bytes", "_shrink_min_bytes", "_shrink_after", "_small_streak")

    def __init__(
        self,
        device_index: int | None = None,
        align_bytes: int = 16 << 20,
        shrink_min_bytes: int = 64 << 20,
        shrink_after: int = 2,
    ):
        self._slab = None
        self._device_index = device_index
        self._align_bytes = align_bytes
        self._shrink_min_bytes = shrink_min_bytes
        self._shrink_after = shrink_after
        self._small_streak = 0

    @property
    def capacity(self) -> int:
        return self._slab.nbytes if self._slab is not None else 0

    def _aligned_capacity(self, nbytes: int) -> int:
        align = self._align_bytes
        return (nbytes + align - 1) // align * align if align > 1 else nbytes

    def view(self, nbytes: int) -> torch.Tensor:
        if not nbytes:
            return torch.empty(0, dtype=torch.uint8, device="cpu")
        from miles_gpu_delta.utils.memory import PinnedHostSlab

        if self._slab is None or self._slab.nbytes < nbytes:
            capacity = self._aligned_capacity(nbytes)
            if self._slab is not None:
                # Release before allocating so peak pinned RAM stays bounded during growth.
                self._slab.close()
                self._slab = None
            self._slab = PinnedHostSlab(capacity, device_index=self._device_index, pin=True)
            self._small_streak = 0
        elif (
            self._shrink_after > 0 and self._slab.nbytes >= self._shrink_min_bytes and nbytes <= self._slab.nbytes // 4
        ):
            self._small_streak += 1
            if self._small_streak >= self._shrink_after:
                target_capacity = self._aligned_capacity(max(nbytes * 2, self._align_bytes))
                if target_capacity < self._slab.nbytes:
                    self._slab.close()
                    self._slab = None
                    self._slab = PinnedHostSlab(target_capacity, device_index=self._device_index, pin=True)
                self._small_streak = 0
        else:
            self._small_streak = 0
        return self._slab.tensor[:nbytes]

    def clear(self) -> None:
        if self._slab is not None:
            self._slab.close()
            self._slab = None
        self._small_streak = 0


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
    """Copy ``length`` bytes from ``src_addr`` to ``dst_addr``, vectorized on 16/8-byte alignment."""
    src_u8 = src_addr.to(tl.pointer_type(tl.uint8))
    dst_u8 = dst_addr.to(tl.pointer_type(tl.uint8))
    offs = tl.arange(0, BLOCK)
    if ((src_addr & 15) == 0) & ((dst_addr & 15) == 0):
        words = length // 8
        src_u64 = tl.multiple_of(src_addr, 16).to(tl.pointer_type(tl.uint64))
        dst_u64 = tl.multiple_of(dst_addr, 16).to(tl.pointer_type(tl.uint64))
        for base in range(0, words, BLOCK):
            idx = base + offs
            mask = idx < words
            val = tl.load(src_u64 + idx, mask, other=0, eviction_policy="evict_first")
            tl.store(dst_u64 + idx, val, mask, eviction_policy="evict_first")
        tail_start = words * 8
        tail = tl.arange(0, 8)
        tmask = tail_start + tail < length
        tl.store(
            dst_u8 + tail_start + tail,
            tl.load(src_u8 + tail_start + tail, tmask, other=0, eviction_policy="evict_first"),
            tmask,
            eviction_policy="evict_first",
        )
    elif ((src_addr & 7) == 0) & ((dst_addr & 7) == 0):
        words = length // 8
        src_u64 = tl.multiple_of(src_addr, 8).to(tl.pointer_type(tl.uint64))
        dst_u64 = tl.multiple_of(dst_addr, 8).to(tl.pointer_type(tl.uint64))
        for base in range(0, words, BLOCK):
            idx = base + offs
            mask = idx < words
            val = tl.load(src_u64 + idx, mask, other=0, eviction_policy="evict_first")
            tl.store(dst_u64 + idx, val, mask, eviction_policy="evict_first")
        tail_start = words * 8
        tail = tl.arange(0, 8)
        tmask = tail_start + tail < length
        tl.store(
            dst_u8 + tail_start + tail,
            tl.load(src_u8 + tail_start + tail, tmask, other=0, eviction_policy="evict_first"),
            tmask,
            eviction_policy="evict_first",
        )
    else:
        for base in range(0, length, BLOCK):
            idx = base + offs
            mask = idx < length
            tl.store(
                dst_u8 + idx,
                tl.load(src_u8 + idx, mask, other=0, eviction_policy="evict_first"),
                mask,
                eviction_policy="evict_first",
            )


@triton.jit(
    do_not_specialize=["nspans"],
    do_not_specialize_on_alignment=["srcs", "dsts", "lens"],
)
def _gather_h2d_kernel(host_u64, dev_u64, srcs, dsts, lens, nspans, BLOCK: tl.constexpr):
    """Persistent SM-bounded 128-bit (v2.b64) gather from pinned host memory into a device buffer.

    Using typed ``*i64`` pointer parameters preserves Triton's 16-byte alignment tracking on
    ``host_u64`` / ``dev_u64`` so unmasked full tiles lower to ``ld.global.v2.b64`` /
    ``st.global.v2.b64`` while unaligned spans fall back to exact byte copies. ``srcs``,
    ``dsts``, and ``lens`` opt out of 16-byte alignment specialization because packed ``(3, N)``
    int64 tables have 8-byte-aligned inner rows when ``N`` is odd. Grid-striding caps resident
    CTAs (``GATHER_MAX_CTAS``) so concurrent compute kernels on another stream are never
    SM-starved.
    """
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK), 2), BLOCK)
    host_u8 = host_u64.to(tl.pointer_type(tl.uint8))
    dev_u8 = dev_u64.to(tl.pointer_type(tl.uint8))
    base_misaligned = (host_u64.to(tl.int64) | dev_u64.to(tl.int64)) & 15
    while pid < nspans:
        s = tl.load(srcs + pid)
        d = tl.load(dsts + pid)
        length = tl.load(lens + pid)
        if ((base_misaligned | s | d) & 15) == 0:
            s_w = tl.multiple_of(s // 8, 2)
            d_w = tl.multiple_of(d // 8, 2)
            words = length // 8
            full = (words // BLOCK) * BLOCK
            for base in range(0, full, BLOCK):
                b = tl.multiple_of(base, BLOCK)
                val = tl.load(host_u64 + s_w + b + offs, eviction_policy="evict_first")
                tl.store(dev_u64 + d_w + b + offs, val, eviction_policy="evict_first")
            rem = full + offs
            rmask = rem < words
            rval = tl.load(host_u64 + s_w + rem, rmask, other=0, eviction_policy="evict_first")
            tl.store(dev_u64 + d_w + rem, rval, rmask, eviction_policy="evict_first")
            tail_start = words * 8
            if tail_start < length:
                tail = tl.arange(0, 8)
                tmask = tail_start + tail < length
                tl.store(
                    dev_u8 + d + tail_start + tail,
                    tl.load(host_u8 + s + tail_start + tail, tmask, other=0, eviction_policy="evict_first"),
                    tmask,
                    eviction_policy="evict_first",
                )
        else:
            for base in range(0, length, BLOCK):
                idx = base + offs
                mask = idx < length
                tl.store(
                    dev_u8 + d + idx,
                    tl.load(host_u8 + s + idx, mask, other=0, eviction_policy="evict_first"),
                    mask,
                    eviction_policy="evict_first",
                )
        pid += step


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
    """Compile and load the 128-bit persistent pinned-host H2D gather kernel once per CUDA device."""
    with torch.cuda.device(device_index):
        kernel = _gather_h2d_kernel.warmup(
            torch.int64,
            torch.int64,
            torch.int64,
            torch.int64,
            torch.int64,
            1,
            BLOCK=_COPY_BLOCK,
            grid=(1, 1, 1),
            num_warps=_COPY_WARPS,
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
            BLOCK=_PACK_BLOCK,
            grid=(1, 1, 1),
            num_warps=_COPY_WARPS,
        )
        _ = kernel.run
        return kernel
