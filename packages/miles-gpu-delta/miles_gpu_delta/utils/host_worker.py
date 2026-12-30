"""CPU-only builder for one engine host; shared files carry all bulk data.

Launched by absolute file path so the child never imports SGLang or Torch.
The child owns publication locks, shared allocations and READY/release transitions.
"""

import argparse
import contextlib
import ctypes
import ctypes.util
import errno
import fcntl
import hashlib
import json
import math
import mmap
import os
import platform
import queue
import re
import select
import signal
import struct
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, wait
from functools import cache
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import orjson

# CpuWorker passes exactly "1" or "0".
if os.environ.get("SGLANG_ENABLE_NVTX_OPERATIONS") == "1":
    from nvtx import annotate
else:

    def annotate(name):
        return lambda function: function


TENSOR_DTYPE = np.dtype(
    [
        (name, "<i8")
        for name in (
            "prepared_offset",
            "prepared_nbytes",
            "frame_start",
            "frame_count",
            "gap_start",
            "gap_count",
            "changed_bytes",
        )
    ]
)

_NATURAL_SPLIT = re.compile(r"(\d+)")
# 512 KiB chunks keep each read slice L2-resident for immediate incremental SHA-256 without a second DRAM pass.
_READ_HASH_CHUNK_BYTES = 512 << 10
# Larger 2 MiB chunks for pipelined read+hash amortize readinto syscalls while staying LLC-resident.
_READ_HASH_PIPELINE_CHUNK_BYTES = 2 << 20
_READ_HASH_PIPELINE_MIN_BYTES = 4 << 20
_GIL_RELEASE_COPY_BYTES = 256 << 10
_ZSTD_DIRECT_MIN_BYTES = 1 << 20
_PR_SET_PDEATHSIG = 1
_MPOL_DEFAULT = 0
_MPOL_INTERLEAVE = 3
_SET_MEMPOLICY_SYSCALL = {"x86_64": 238, "aarch64": 237}
_GET_MEMPOLICY_SYSCALL = {"x86_64": 239, "aarch64": 236}


def _parse_online_nodes(spec: str) -> list[int]:
    """Parse Linux sysfs node list strings such as ``'0-3'`` or ``'0,2-3'`` into sorted node IDs."""
    nodes = []
    for part in spec.strip().split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            nodes.extend(range(int(lo), int(hi) + 1))
        else:
            nodes.append(int(part))
    return nodes


def _allowed_numa_nodes() -> list[int]:
    """Return sorted online NUMA nodes intersected with this process's ``Mems_allowed_list``."""
    nodes = _parse_online_nodes(Path("/sys/devices/system/node/online").read_text())
    with contextlib.suppress(OSError, ValueError):
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("Mems_allowed_list:"):
                allowed = set(_parse_online_nodes(line.split(":", 1)[1]))
                if allowed:
                    nodes = [node for node in nodes if node in allowed]
                break
    return nodes


def _nodemask(nodes: list[int] | tuple[int, ...], n_words: int):
    word_bits = ctypes.sizeof(ctypes.c_ulong) * 8
    mask = (ctypes.c_ulong * n_words)()
    for node in nodes:
        mask[node // word_bits] |= 1 << (node % word_bits)
    return mask


@cache
def _numa_interleave_config():
    """Return ``(libc, set_sysno, get_sysno, nodemask_array, maxnode)`` on multi-NUMA Linux."""
    if sys.platform != "linux":
        return None
    arch = platform.machine()
    set_sysno = _SET_MEMPOLICY_SYSCALL.get(arch)
    get_sysno = _GET_MEMPOLICY_SYSCALL.get(arch)
    if set_sysno is None or get_sysno is None:
        return None
    try:
        nodes = tuple(_allowed_numa_nodes())
        if len(nodes) < 2:
            return None
        word_bits = ctypes.sizeof(ctypes.c_ulong) * 8
        n_words = max(nodes) // word_bits + 1
        mask = _nodemask(nodes, n_words)
        libc = ctypes.CDLL(None, use_errno=True)
        return libc, set_sysno, get_sysno, mask, n_words * word_bits
    except (OSError, ValueError, AttributeError):
        return None


@contextlib.contextmanager
def _numa_interleave():
    """Temporarily interleave tmpfs page allocation across all allowed online NUMA nodes.

    On multi-NUMA GPU hosts, default ``posix_fallocate`` places the entire shared ``prepared``
    arena on one NUMA node, forcing remote GPUs over inter-socket links and saturating a single
    memory controller during pause H2D. Interleaving balances H2D across all DRAM controllers
    while keeping ``posix_fallocate``'s upfront ``ENOSPC`` reservation, and restores the caller's
    previous mempolicy (such as per-rank ``MPOL_BIND``) so subsequent ``encoded`` cache growths
    stay NUMA-local to reader/hasher threads. Falls back silently if mempolicy syscalls are
    unavailable or blocked by seccomp.
    """
    config = _numa_interleave_config()
    if config is None:
        yield
        return
    libc, set_sysno, get_sysno, mask, maxnode = config
    prev_mode = ctypes.c_int(_MPOL_DEFAULT)
    prev_mask = (ctypes.c_ulong * len(mask))()
    saved = False
    applied = False
    try:
        saved = (
            libc.syscall(
                get_sysno,
                ctypes.byref(prev_mode),
                ctypes.byref(prev_mask),
                ctypes.c_ulong(maxnode),
                None,
                ctypes.c_ulong(0),
            )
            == 0
        )
        applied = libc.syscall(set_sysno, _MPOL_INTERLEAVE, ctypes.byref(mask), ctypes.c_ulong(maxnode)) == 0
    except (OSError, AttributeError):
        applied = False
    try:
        yield
    finally:
        if applied:
            with contextlib.suppress(OSError, AttributeError):
                if saved and prev_mode.value != _MPOL_DEFAULT:
                    restored = (
                        libc.syscall(set_sysno, prev_mode.value, ctypes.byref(prev_mask), ctypes.c_ulong(maxnode))
                        if any(prev_mask)
                        else libc.syscall(set_sysno, prev_mode.value, None, ctypes.c_ulong(0))
                    )
                    if restored != 0:
                        libc.syscall(set_sysno, _MPOL_DEFAULT, None, ctypes.c_ulong(0))
                else:
                    libc.syscall(set_sysno, _MPOL_DEFAULT, None, ctypes.c_ulong(0))


def _container_allowed_cpus() -> set[int] | None:
    """Return the CPU set allowed by the container/cgroup, ignoring per-rank NUMA narrowing."""
    sets = []
    with contextlib.suppress(OSError, ValueError):
        for line in Path("/proc/1/status").read_text().splitlines():
            if line.startswith("Cpus_allowed_list:"):
                sets.append(set(_parse_online_nodes(line.split(":", 1)[1])))
                break
    for path in (
        Path("/sys/fs/cgroup/cpuset.cpus.effective"),
        Path("/sys/fs/cgroup/cpuset/cpuset.effective_cpus"),
    ):
        if path.exists():
            with contextlib.suppress(OSError, ValueError):
                text = path.read_text().strip()
                if text:
                    sets.append(set(_parse_online_nodes(text)))
                    break
    if not sets:
        return None
    allowed = sets[0]
    for other in sets[1:]:
        allowed &= other
    return allowed or None


def _reset_host_affinity() -> None:
    """Release inherited per-rank NUMA CPU/memory pinning in forked host-wide Zstd helpers.

    Inference engines such as SGLang (``SGLANG_NUMA_BIND_V2``) bind TP rank 0 to a single
    NUMA node via ``numactl --physcpubind=... --membind=...``. Keeping the parent worker on
    that node preserves L3/DRAM locality between ``encoded`` cache allocation and its paired
    reader/hasher threads, while calling this inside each forked ``_ZstdDirectPool`` helper
    restores the container-allowed CPU mask and ``MPOL_DEFAULT`` so parallel Zstd decode
    scales across all NUMA nodes while respecting cgroup cpusets and PID 1's allowed mask.
    """
    if sys.platform != "linux":
        return
    with contextlib.suppress(OSError, ValueError, AttributeError):
        current = os.sched_getaffinity(0)
        allowed = _container_allowed_cpus()
        if allowed is not None and current < allowed:
            os.sched_setaffinity(0, allowed)
    sysno = _SET_MEMPOLICY_SYSCALL.get(platform.machine())
    if sysno is not None:
        with contextlib.suppress(OSError, AttributeError):
            libc = ctypes.CDLL(None, use_errno=True)
            libc.syscall(sysno, _MPOL_DEFAULT, None, ctypes.c_ulong(0))


def retryable_prepare_errno(error):
    """Storage errors for which rebuilding the same immutable publication can succeed."""
    if isinstance(error, TimeoutError):
        return errno.ETIMEDOUT
    if isinstance(error, OSError) and error.errno in {
        errno.ENOENT,
        errno.EIO,
        errno.ESTALE,
        errno.EAGAIN,
        errno.EINTR,
    }:
        return error.errno
    return None


def validate_codec(manifest):
    """Admit the authenticated publication codec before examining any tensor payload."""
    if (
        manifest.get("codec") not in {"snappy-zstd", "lz4-zstd", "lz4", "bitcomp", "bitcomp-zstd", "gap", "gap-zstd"}
        or type(manifest.get("frame_bytes")) is not int
        or not 0 < manifest["frame_bytes"] <= 4 << 20
    ):
        raise ValueError(
            "GPU delta requires snappy-zstd, lz4-zstd, lz4, bitcomp, bitcomp-zstd, gap or gap-zstd "
            "and an integer frame size in (0, 4 MiB]"
        )


def configured_cpu_workers():
    default = min(128, max(32, (os.cpu_count() or 32) // 2))
    raw = os.environ.get("GPU_DELTA_CPU_WORKERS")
    value = default if raw is None else int(raw)
    if not 1 <= value <= 128:
        raise ValueError("GPU_DELTA_CPU_WORKERS must be between 1 and 128")
    return value


def copy_bytes(destination, source):
    """Copy between retained byte buffers without holding the GIL for large spans."""
    if len(source) < _GIL_RELEASE_COPY_BYTES:
        destination[:] = source
    else:
        np.copyto(
            np.frombuffer(destination, dtype=np.uint8),
            np.frombuffer(source, dtype=np.uint8),
        )


class HostPayloadPool:
    """Reusable bounded CPU workers; no CUDA work or shared decoder contexts."""

    def __init__(self, workers):
        self.workers = workers
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="gpu-delta-payload")
        self.local = threading.local()

    def decode_zstd(self, payloads, sizes, offsets, destination):
        if not hasattr(
            self.local, "decoder"
        ):  # config-access-exempt: Each payload worker lazily owns a thread-local Zstd decoder.
            import zstandard as zstd

            self.local.decoder = zstd.ZstdDecompressor()
        decoded_sizes = np.asarray(sizes, dtype=np.uint64)
        started = time.perf_counter()
        # The existing pool supplies concurrency; native decode stays single-threaded.
        decoded = self.local.decoder.multi_decompress_to_buffer(payloads, decompressed_sizes=decoded_sizes, threads=0)
        # Native decode verifies every declared output size before copying any result.
        dst_u8 = np.frombuffer(destination, dtype=np.uint8)
        offset_list = offsets.tolist() if isinstance(offsets, np.ndarray) else offsets
        size_list = sizes.tolist() if isinstance(sizes, np.ndarray) else sizes
        for segment, offset, size in zip(decoded, offset_list, size_list, strict=True):
            if size < _GIL_RELEASE_COPY_BYTES:
                destination[offset : offset + size] = memoryview(segment)
            else:
                np.copyto(dst_u8[offset : offset + size], np.frombuffer(segment, dtype=np.uint8))
        return time.perf_counter() - started

    def close(self):
        self.executor.shutdown(wait=True)


def _identity(info):
    # RW mapping metadata timestamps can change on attachment. The feature owns
    # immutable contents after READY; bind the exact retained inode and extent.
    return [info.st_dev, info.st_ino, info.st_size]


def _stat_key(info):
    """Changes whenever a publication source file is replaced or rewritten."""
    return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _map_cache(directory, allocation, flags=mmap.MAP_SHARED):
    """Attach the exact retained cache inode, without resizing its storage."""
    with (directory / allocation["file"]).open("r+b") as source:
        if _identity(os.fstat(source.fileno())) != allocation["identity"]:
            raise ValueError("host cache inode or extent changed")
        return (
            mmap.mmap(source.fileno(), allocation["capacity"], flags=flags) if allocation["capacity"] else bytearray()
        )


class _MetadataMapping:
    """The child and every rank remap metadata only for a new capacity generation."""

    def _attach_metadata(self, allocation):
        if self._metadata_capacity != allocation:
            old = self._metadata_mapping
            self._metadata_mapping = _map_cache(self.directory, allocation)
            self._metadata_capacity = allocation
            if isinstance(old, mmap.mmap):
                with contextlib.suppress(BufferError):
                    old.close()


_CAPACITY_ALIGNMENT = 64 << 20
_COLD_HEADROOM_SHIFT = 3  # +12.5% (1/8) headroom on cold (or from-zero) allocation
_MIN_GROWTH_HEADROOM_SHIFT = 2  # +25.0% (1/4) floor on growth headroom
_MAX_GROWTH_HEADROOM_SHIFT = 1  # +50.0% (1/2) cap on growth headroom
_SHRINK_DIVISOR = 4  # low-utilization threshold: size <= capacity // 4
_SHRINK_HYSTERESIS = 4  # consecutive low-utilization publications before shrinking
try:
    _PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")
except (AttributeError, OSError, ValueError):
    _PAGE_SIZE = 4096


def _align_up(size, alignment):
    return (size + alignment - 1) // alignment * alignment


def _clamp_capacity(capacity, size, max_capacity):
    if max_capacity is None or capacity <= max_capacity or max_capacity < size:
        return capacity
    aligned_max = max_capacity // _CAPACITY_ALIGNMENT * _CAPACITY_ALIGNMENT
    if aligned_max >= size:
        return aligned_max
    page_aligned = _align_up(size, _PAGE_SIZE)
    return page_aligned if page_aligned <= max_capacity else size


def _available_cache_bytes(directory):
    try:
        stat = os.statvfs(directory)
    except OSError:
        return None
    return stat.f_bavail * stat.f_frsize


def next_low_streak(previous, size, low_streak):
    """Advance or reset the consecutive low-utilization counter for hysteresis shrinking."""
    if previous is not None and previous["capacity"] > 0 and size <= previous["capacity"] // _SHRINK_DIVISOR:
        return low_streak + 1
    return 0


def grown_capacity(previous, size, max_capacity=None):
    """None when ``previous`` fits ``size``; otherwise the (capacity, generation) of its replacement.

    Cold capacity (including replacing a zero-capacity allocation) reserves 1/8 (12.5%) headroom
    rounded up to ``_CAPACITY_ALIGNMENT``. Growth from a non-empty allocation adapts headroom to
    the observed step delta ``size - previous["capacity"]`` clamped to ``[1/4, 1/2]`` of ``size``
    so capacity scales uniformly across arena sizes without hardcoded size breakpoints while
    amortizing re-pinning during early RL density ramp-up. When ``max_capacity`` is provided and
    ``size <= max_capacity < capacity``, speculative headroom is clamped so a fitting publication
    does not fail with ENOSPC.
    """
    if previous is not None and size <= previous["capacity"]:
        return None
    generation = previous["generation"] + 1 if previous else 1
    if size == 0:
        return 0, generation
    if previous is None or previous["capacity"] == 0:
        headroom = size >> _COLD_HEADROOM_SHIFT
    else:
        delta = size - previous["capacity"]
        headroom = min(size >> _MAX_GROWTH_HEADROOM_SHIFT, max(size >> _MIN_GROWTH_HEADROOM_SHIFT, delta))
    capacity = _align_up(size + headroom, _CAPACITY_ALIGNMENT)
    capacity = _clamp_capacity(capacity, size, max_capacity)
    return capacity, generation


def shrunk_capacity(previous, size, low_streak, max_capacity=None):
    """Return ``(capacity, generation)`` after sustained low utilization, or ``None``.

    Shrinks only after ``_SHRINK_HYSTERESIS`` consecutive publications with
    ``size <= previous["capacity"] // _SHRINK_DIVISOR`` and when the cold target is strictly
    smaller than ``previous["capacity"]`` (and fits in ``max_capacity`` when provided).
    """
    if (
        previous is None
        or previous["capacity"] == 0
        or low_streak < _SHRINK_HYSTERESIS
        or size > previous["capacity"] // _SHRINK_DIVISOR
    ):
        return None
    target, _ = grown_capacity(None, size, max_capacity=max_capacity)
    if target >= previous["capacity"]:
        return None
    if max_capacity is not None and target > max_capacity:
        return None
    return target, previous["generation"] + 1


def arena_layout(sizes):
    """Aligned starts and the unpadded extent of the last nonempty tensor."""
    aligned = (sizes + 15) // 16 * 16
    offsets = np.cumsum(aligned) - aligned
    return offsets, int(np.max((offsets + sizes)[sizes != 0], initial=0))


def _reserve_cache(directory, previous, size, metrics, kind, low_streak=0):
    avail = _available_cache_bytes(directory)
    old_capacity = previous["capacity"] if previous is not None else 0
    can_extend = previous is not None and old_capacity > 0
    grow_max = (old_capacity + avail) if (can_extend and avail is not None) else avail
    grown = grown_capacity(previous, size, max_capacity=grow_max)
    shrinking = False
    if grown is None:
        streak = next_low_streak(previous, size, low_streak)
        grown = shrunk_capacity(previous, size, streak, max_capacity=avail)
        if grown is None:
            return previous, streak
        shrinking = True
    capacity, generation = grown
    started = time.perf_counter()
    # Interleave the shared prepared arena across online NUMA nodes so all local GPUs see uniform
    # H2D bandwidth, while keeping encoded shard pages NUMA-local to readers.
    policy = _numa_interleave() if kind == "prepared" else contextlib.nullcontext()
    if can_extend and not shrinking:
        # Grow the retained tmpfs inode in place so only incremental tail pages are allocated,
        # avoiding an old_capacity + new_capacity transient /dev/shm peak. Existing mappings of
        # [0, old_capacity) stay valid until ranks remap to the bumped generation and identity.
        path = directory / previous["file"]
        delta = capacity - old_capacity
        with path.open("r+b") as target:
            if _identity(os.fstat(target.fileno())) != previous["identity"]:
                raise ValueError("host cache inode or extent changed")
            if delta:
                try:
                    with policy:
                        os.posix_fallocate(target.fileno(), old_capacity, delta)
                except BaseException:
                    with contextlib.suppress(OSError):
                        os.ftruncate(target.fileno(), old_capacity)
                    raise
            identity = _identity(os.fstat(target.fileno()))
        allocated_bytes = delta
    else:
        # Cold creation, growth from 0, or shrink: always create a fresh inode so ranks holding
        # FOLL_PIN mappings on an oversized previous file never experience SIGBUS from ftruncate.
        path = directory / f"{kind}-{generation}.bin"
        with path.open("xb+") as target:
            if capacity:
                try:
                    with policy:
                        os.posix_fallocate(target.fileno(), 0, capacity)
                except BaseException:
                    with contextlib.suppress(OSError):
                        path.unlink()
                    raise
            identity = _identity(os.fstat(target.fileno()))
        allocated_bytes = capacity
    metrics[f"host_{kind}_cache_allocation_s"] += time.perf_counter() - started
    metrics[f"host_{kind}_cache_allocation_calls"] += 1
    metrics[f"host_{kind}_cache_allocation_bytes"] += allocated_bytes
    return {
        "file": path.name,
        "generation": generation,
        "capacity": capacity,
        "identity": identity,
    }, 0


@annotate("gpu_delta.host.sha256_worker")
def _hash_stream_worker(destination, chunk_queue, expected_sha256):
    digest = hashlib.sha256()
    hash_s = 0.0
    while True:
        item = chunk_queue.get()
        if item is None:
            break
        start, end = item
        t0 = time.perf_counter()
        digest.update(destination[start:end])
        hash_s += time.perf_counter() - t0
    if digest.hexdigest() != expected_sha256:
        raise ValueError("delta payload SHA256 mismatch")
    return hash_s


@annotate("gpu_delta.host.read_verify_worker")
def _read_verify_payload(source, destination, expected, skip_payload_hash, chunk_queue=None):
    read_s = 0.0
    hash_s = 0.0
    digest = None if (skip_payload_hash or chunk_queue is not None) else hashlib.sha256()
    try:
        with source.open("rb", buffering=0) as incoming:
            before = os.fstat(incoming.fileno())
            if before.st_size != expected["nbytes"]:
                raise ValueError("delta payload size mismatch")
            total = len(destination)
            position = 0
            if chunk_queue is not None:
                chunk_bytes = _READ_HASH_PIPELINE_CHUNK_BYTES
            else:
                chunk_bytes = _READ_HASH_CHUNK_BYTES if digest is not None else total
            while position < total:
                t0 = time.perf_counter()
                count = incoming.readinto(destination[position : position + chunk_bytes])
                t1 = time.perf_counter()
                read_s += t1 - t0
                if not count:
                    raise ValueError("truncated delta payload")
                if chunk_queue is not None:
                    chunk_queue.put((position, position + count))
                elif digest is not None:
                    # Hash the retained slice while it is still L2-hot.
                    digest.update(destination[position : position + count])
                    hash_s += time.perf_counter() - t1
                position += count
            t0 = time.perf_counter()
            after = _stat_key(os.fstat(incoming.fileno()))
            trailing = incoming.read(1)
            read_s += time.perf_counter() - t0
            if trailing or _stat_key(before) != after:
                raise ValueError("delta payload size mismatch or source changed")
        if digest is not None and digest.hexdigest() != expected["sha256"]:
            raise ValueError("delta payload SHA256 mismatch")
        return read_s, hash_s
    finally:
        if chunk_queue is not None:
            chunk_queue.put(None)


@annotate("gpu_delta.host.read_verify")
def _read_verify_payloads(publication, backing, file_spans, definitions, pool, metrics, skip_payload_hash):
    started = time.perf_counter()
    # Pipeline file reads with SHA-256 on paired worker threads only when the pool has headroom
    # for both readers and hashers concurrently (guaranteed deadlock-free).
    can_pipeline = not skip_payload_hash and len(definitions) > 0 and 2 * len(definitions) <= pool.workers
    read_futures = []
    hash_futures = []
    try:
        for (name, record), (start, size) in zip(definitions.items(), file_spans, strict=True):
            source = (publication.parent / name).resolve(strict=True)
            if source.parent != publication.parent:
                raise ValueError("delta payload escapes immutable publication")
            target_view = backing[start : start + size]
            read_args = (source, target_view, record, skip_payload_hash)
            if can_pipeline and size >= _READ_HASH_PIPELINE_MIN_BYTES:
                chunk_queue = queue.Queue(maxsize=4)
                read_futures.append(pool.executor.submit(_read_verify_payload, *read_args, chunk_queue))
                hash_futures.append(
                    pool.executor.submit(_hash_stream_worker, target_view, chunk_queue, record["sha256"])
                )
            else:
                read_futures.append(pool.executor.submit(_read_verify_payload, *read_args))
        for future in read_futures:
            read_s, hash_s = future.result()
            metrics["host_encoded_cache_read_worker_sum_s"] += read_s
            metrics["host_encoded_cache_sha256_worker_sum_s"] += hash_s
        for future in hash_futures:
            metrics["host_encoded_cache_sha256_worker_sum_s"] += future.result()
    except BaseException:
        # Submitted readers and hashers own views into backing until they finish.
        wait(read_futures + hash_futures)
        raise
    metrics["host_encoded_cache_read_hash_s"] = time.perf_counter() - started


def _load_libzstd():
    """Bind system libzstd for direct-into-mmap decompression."""
    path = ctypes.util.find_library("zstd")
    if not path:
        raise RuntimeError("GPU-delta's forked Zstd decoders need the system libzstd")
    lib = ctypes.CDLL(path)
    lib.ZSTD_createDCtx.argtypes = []
    lib.ZSTD_createDCtx.restype = ctypes.c_void_p
    lib.ZSTD_freeDCtx.argtypes = [ctypes.c_void_p]
    lib.ZSTD_freeDCtx.restype = ctypes.c_size_t
    lib.ZSTD_decompressDCtx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.ZSTD_decompressDCtx.restype = ctypes.c_size_t
    return lib


def _mmap_address(mapping):
    """Return raw address of an mmap (read-only or read-write) without retaining a buffer export."""
    view = np.frombuffer(mapping, dtype=np.uint8, count=1)
    address = int(view.ctypes.data)
    del view
    return address


def _read_exact(fd, size):
    chunks = []
    remaining = size
    while remaining:
        chunk = os.read(fd, remaining)
        if not chunk:
            return b""
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _write_all(fd, data):
    view = memoryview(data)
    written = 0
    while written < len(view):
        written += os.write(fd, view[written:])


def _set_pdeathsig_kill():
    with contextlib.suppress(OSError, AttributeError):
        libc = ctypes.CDLL(None)
        libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)


def _zstd_helper_loop(directory, lib, cmd_fd, res_fd):
    """Persistent single-threaded worker: decompresses Zstd frames directly into shared mmap."""
    _set_pdeathsig_kill()
    _reset_host_affinity()
    dctx = lib.ZSTD_createDCtx()
    if not dctx:
        print("GPU-delta Zstd helper: ZSTD_createDCtx failed", file=sys.stderr, flush=True)
        os._exit(2)
    decompress = lib.ZSTD_decompressDCtx
    enc_mm = enc_key = None
    enc_base = 0
    prep_mm = prep_key = None
    prep_base = 0
    work_mm = work_key = work_arr = None
    try:
        while True:
            header = _read_exact(cmd_fd, 4)
            if not header:
                break
            (msg_len,) = struct.unpack("<I", header)
            payload = _read_exact(cmd_fd, msg_len)
            if not payload:
                break
            task = orjson.loads(payload)
            drop_files = task.get("drop_files")
            if drop_files is not None:
                drop_set = set(drop_files)
                if enc_key is not None and enc_key[0] in drop_set:
                    if enc_mm is not None:
                        with contextlib.suppress(BufferError, OSError):
                            enc_mm.close()
                    enc_mm = enc_key = None
                    enc_base = 0
                if prep_key is not None and prep_key[0] in drop_set:
                    if prep_mm is not None:
                        with contextlib.suppress(BufferError, OSError):
                            prep_mm.close()
                    prep_mm = prep_key = None
                    prep_base = 0
                _write_all(res_fd, struct.pack("<QQ", 1, 0))
                continue
            ek = (task["enc_file"], task["enc_cap"])
            if ek != enc_key:
                if enc_mm is not None:
                    enc_mm.close()
                with (directory / ek[0]).open("rb") as src:
                    enc_mm = mmap.mmap(src.fileno(), ek[1], prot=mmap.PROT_READ)
                enc_base = _mmap_address(enc_mm)
                enc_key = ek
            pk = (task["prep_file"], task["prep_cap"])
            if pk != prep_key:
                if prep_mm is not None:
                    prep_mm.close()
                with (directory / pk[0]).open("r+b") as dst:
                    prep_mm = mmap.mmap(dst.fileno(), pk[1], flags=mmap.MAP_SHARED)
                prep_base = _mmap_address(prep_mm)
                prep_key = pk
            wk = (task["work_file"], task["work_cap"])
            if wk != work_key:
                work_arr = None
                if work_mm is not None:
                    work_mm.close()
                with (directory / wk[0]).open("rb") as wf:
                    work_mm = mmap.mmap(wf.fileno(), wk[1], prot=mmap.PROT_READ)
                work_key = wk
            n_frames = task["n"]
            start, stop = task["start"], task["stop"]
            work_arr = np.ndarray((4, n_frames), dtype="<i8", buffer=work_mm)
            ss = work_arr[0, start:stop].tolist()
            sl = work_arr[1, start:stop].tolist()
            do = work_arr[2, start:stop].tolist()
            dl = work_arr[3, start:stop].tolist()
            work_arr = None
            t0 = time.perf_counter()
            ok = 1
            for s0, enc_n, d0, dec_n in zip(ss, sl, do, dl, strict=True):
                result = decompress(dctx, prep_base + d0, dec_n, enc_base + s0, enc_n)
                # Zstd errors are negative codes returned as size_t, outside the bounded frame size.
                if result != dec_n:
                    ok = 0
                    break
            decode_us = int((time.perf_counter() - t0) * 1e6)
            _write_all(res_fd, struct.pack("<QQ", ok, decode_us))
    except BaseException:
        # A forked child must not unwind into the parent's frames; the parent sees the closed pipe and raises.
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(3)
    finally:
        work_arr = None
        for mm in (enc_mm, prep_mm, work_mm):
            if mm is not None:
                with contextlib.suppress(BufferError, OSError):
                    mm.close()
        lib.ZSTD_freeDCtx(dctx)
        os.close(cmd_fd)
        os.close(res_fd)
    os._exit(0)


class _ZstdDirectPool:
    """Persistent forked libzstd workers that decompress directly into MAP_SHARED prepared cache.

    Eliminates multi-gigabyte temporary allocations, copies and GIL contention across workers.
    Must only be instantiated from a single-threaded process (before starting worker threads).
    """

    def __init__(self, directory, workers, close_fds=()):
        self.directory = Path(directory)
        self.workers = workers
        self._pipes = []
        self._pids = []
        self._work_mm = None
        self._work_file = None
        self._work_cap = 0
        self._work_gen = 0
        # a single worker decodes in its own process, with nothing to fork
        if workers <= 1:
            return
        lib = _load_libzstd()
        try:
            for _ in range(workers):
                c_rd, p_wr = os.pipe()
                p_rd, c_wr = os.pipe()
                pid = os.fork()
                if pid == 0:
                    os.close(p_wr)
                    os.close(p_rd)
                    for prev_rd, prev_wr in self._pipes:
                        os.close(prev_rd)
                        os.close(prev_wr)
                    for fd in close_fds:
                        with contextlib.suppress(OSError):
                            os.close(fd)
                    _zstd_helper_loop(self.directory, lib, c_rd, c_wr)
                else:
                    os.close(c_rd)
                    os.close(c_wr)
                    self._pipes.append((p_rd, p_wr))
                    self._pids.append(pid)
        except BaseException:
            self.close()
            raise

    @property
    def active(self):
        return bool(self._pipes)

    def _ensure_work(self, n_frames):
        needed = n_frames * 4 * 8
        if self._work_mm is not None and needed <= self._work_cap:
            return
        old_file = self._work_file
        if self._work_mm is not None:
            self._work_mm.close()
            self._work_mm = None
        cap = max(needed, 4 << 20)
        cap = (cap + 4095) // 4096 * 4096
        self._work_gen += 1
        name = f"zstd-work-{self._work_gen}.bin"
        path = self.directory / name
        with path.open("xb+") as wf:
            wf.truncate(cap)
            self._work_mm = mmap.mmap(wf.fileno(), cap, flags=mmap.MAP_SHARED)
        self._work_file = name
        self._work_cap = cap
        if old_file is not None:
            with contextlib.suppress(FileNotFoundError):
                (self.directory / old_file).unlink()

    def plan(self, encoded_bytes, prepared_bytes, src_start, src_size, dst_off, dst_size):
        """Build the shared work table alongside payload I/O. Do not dispatch readers yet."""
        n_frames = len(src_start)
        if not n_frames:
            return [0]
        if np.any((src_start < 0) | (src_start > encoded_bytes - src_size)):
            raise ValueError("delta payload span escapes encoded cache")
        if np.any((dst_off < 0) | (dst_size < 0) | (dst_off > prepared_bytes - dst_size)):
            raise ValueError("delta decoded span escapes prepared cache")
        self._ensure_work(n_frames)
        table = np.ndarray((4, n_frames), dtype="<i8", buffer=self._work_mm)
        table[0] = src_start
        table[1] = src_size
        table[2] = dst_off
        table[3] = dst_size
        del table
        n_workers = min(len(self._pipes), n_frames)
        cum = np.cumsum(dst_size)
        total_b = int(cum[-1])
        # A frame ending on a boundary belongs to the preceding worker.
        targets = np.arange(1, n_workers, dtype=np.int64) * total_b // n_workers
        return [0, *np.searchsorted(cum, targets, side="right").tolist(), n_frames]

    def decode(self, encoded_alloc, prepared_alloc, cuts):
        base_task = {
            "enc_file": encoded_alloc["file"],
            "enc_cap": encoded_alloc["capacity"],
            "prep_file": prepared_alloc["file"],
            "prep_cap": prepared_alloc["capacity"],
            "work_file": self._work_file,
            "work_cap": self._work_cap,
            "n": cuts[-1],
        }
        dispatched = []
        for idx, (a, b) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
            if a >= b:
                continue
            p_rd, p_wr = self._pipes[idx]
            payload = orjson.dumps(base_task | {"start": a, "stop": b})
            _write_all(p_wr, struct.pack("<I", len(payload)) + payload)
            dispatched.append(p_rd)
        decode_us_sum = 0
        failed = False
        for p_rd in dispatched:
            reply = _read_exact(p_rd, 16)
            if len(reply) != 16:
                self.close()
                raise RuntimeError("GPU-delta Zstd helper exited unexpectedly")
            ok, decode_us = struct.unpack("<QQ", reply)
            decode_us_sum += decode_us
            if not ok:
                failed = True
        if failed:
            raise ValueError("delta outer Zstd decompression failed or output size differs")
        return decode_us_sum / 1e6

    def drop_mappings(self, files):
        """Drop helper mmaps for replaced/unlinked tmpfs files so idle workers reclaim pages immediately."""
        if not self._pipes or not files:
            return
        payload = orjson.dumps({"drop_files": list(files)})
        frame = struct.pack("<I", len(payload)) + payload
        for _, p_wr in self._pipes:
            _write_all(p_wr, frame)
        for p_rd, _ in self._pipes:
            reply = _read_exact(p_rd, 16)
            if len(reply) != 16:
                self.close()
                raise RuntimeError("GPU-delta Zstd helper exited unexpectedly")

    def close(self):
        pipes, self._pipes = self._pipes, []
        pids, self._pids = self._pids, []
        for p_rd, p_wr in pipes:
            with contextlib.suppress(OSError):
                os.close(p_wr)
            with contextlib.suppress(OSError):
                os.close(p_rd)
        for pid in pids:
            with contextlib.suppress(ChildProcessError):
                os.waitpid(pid, 0)
        if self._work_mm is not None:
            with contextlib.suppress(BufferError, OSError):
                self._work_mm.close()
            self._work_mm = None
        if self._work_file is not None:
            with contextlib.suppress(FileNotFoundError):
                (self.directory / self._work_file).unlink()
            self._work_file = None


def natural_key(name):
    parts = _NATURAL_SPLIT.split(name)
    for index in range(1, len(parts), 2):
        parts[index] = int(parts[index])
    return tuple(parts)


def _is_raw(encoding):
    # The isolated child cannot import publication.py, which owns the same two encodings.
    if encoding == "xor_raw_bytes":
        return True
    elif encoding == "xor_bytes":
        return False
    else:
        raise ValueError(f"unsupported GPU-delta tensor encoding: {encoding}")


def _read_sidecar(publication, record):
    path = (publication.parent / record["file"]).resolve(strict=True)
    if path.parent != publication.parent or path.stat().st_size != record["nbytes"]:
        raise ValueError("delta metadata path or size differs")
    with path.open("rb") as source:
        before = _stat_key(os.fstat(source.fileno()))
        raw = source.read()
        after = _stat_key(os.fstat(source.fileno()))
    if before != after or hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("delta metadata changed or SHA256 differs")
    return raw


def _metadata_layout(counts):
    tensor_count, frame_count, gap_count = counts
    frames_offset = (tensor_count * TENSOR_DTYPE.itemsize + 15) // 16 * 16
    gaps_offset = frames_offset + 4 * frame_count * 8
    total_size = gaps_offset + gap_count * 16
    return frames_offset, gaps_offset, total_size


def _metadata_views(mapping, counts):
    tensor_count, frame_count, gap_count = counts
    frames_offset, gaps_offset, _ = _metadata_layout(counts)
    return (
        np.ndarray(tensor_count, dtype=TENSOR_DTYPE, buffer=mapping),
        np.ndarray((4, frame_count), dtype="<i8", buffer=mapping, offset=frames_offset),
        np.ndarray((gap_count, 2), dtype="<i8", buffer=mapping, offset=gaps_offset),
    )


_PREPARE_METRICS = (
    "host_rank_outer_zstd_worker_decode_sum_s",
    "host_rank_outer_zstd_encoded_bytes",
    "host_rank_outer_zstd_decoded_bytes",
    "host_rank_outer_zstd_tensors",
    "host_rank_outer_zstd_frames",
    "host_rank_encoded_copy_worker_sum_s",
    "host_rank_encoded_copy_bytes",
    "host_rank_encoded_copy_tensors",
)


def _outer_frames(jobs, file_spans, columns, tensors):
    """Expand canonical tensor IDs into byte spans for either Zstd backend."""
    ends = columns["tensors.outer_end"]
    starts = np.where(jobs == 0, 0, ends[np.maximum(jobs - 1, 0)])
    counts = ends[jobs] - starts
    owners = np.repeat(jobs, counts)
    rows = np.repeat(ends[jobs] - np.cumsum(counts), counts) + np.arange(len(owners))
    files = file_spans[columns["tensors.payload_file"][owners]]
    start = columns["tensors.payload_offset"][owners] + columns["outer_frames.encoded_offset"][rows]
    size = columns["outer_frames.encoded_bytes"][rows]
    if np.any((start < 0) | (size < 0) | (start > files[:, 1] - size)):
        raise ValueError("delta payload span escapes declared file")
    decoded = columns["outer_frames.decoded_bytes"][rows]
    offsets = tensors["prepared_offset"][owners] + columns["outer_frames.decoded_offset"][rows]
    return files[:, 0] + start, size, offsets, decoded


def _zstd_metrics(jobs, columns, n_frames, decode_s):
    return {
        "host_rank_outer_zstd_worker_decode_sum_s": decode_s,
        "host_rank_outer_zstd_encoded_bytes": int(columns["tensors.payload_nbytes"][jobs].sum()),
        "host_rank_outer_zstd_decoded_bytes": int(columns["tensors.inner_nbytes"][jobs].sum()),
        "host_rank_outer_zstd_tensors": len(jobs),
        "host_rank_outer_zstd_frames": n_frames,
    }


@annotate("gpu_delta.host.outer_zstd_worker")
def _decode_zstd_group(jobs, destination, backing, file_spans, columns, tensors, pool):
    from zstandard import BufferWithSegments

    starts, lengths, offsets, sizes = _outer_frames(jobs, file_spans, columns, tensors)
    segments = np.column_stack((starts, lengths)).astype("<u8", copy=False)
    decode_s = pool.decode_zstd(BufferWithSegments(backing, segments.tobytes()), sizes, offsets, destination)
    return _zstd_metrics(jobs, columns, len(sizes), decode_s)


def _copy_tensor(ordinal, destination, backing, file_spans, columns, tensors):
    file_start, file_size = file_spans[columns["tensors.payload_file"][ordinal]]
    start = int(columns["tensors.payload_offset"][ordinal])
    length = int(columns["tensors.payload_nbytes"][ordinal])
    if not 0 <= start <= start + length <= file_size:
        raise ValueError("delta payload span escapes declared file")
    offset = int(tensors["prepared_offset"][ordinal])
    start += int(file_start)
    copy_bytes(destination[offset : offset + length], backing[start : start + length])
    return length


@annotate("gpu_delta.host.copy_worker")
def _copy_group(jobs, destination, backing, file_spans, columns, tensors, pool):
    copied = 0
    copy_s = 0.0
    for ordinal in jobs:
        started = time.perf_counter()
        copied += _copy_tensor(ordinal, destination, backing, file_spans, columns, tensors)
        copy_s += time.perf_counter() - started
    return {
        "host_rank_encoded_copy_worker_sum_s": copy_s,
        "host_rank_encoded_copy_bytes": copied,
        "host_rank_encoded_copy_tensors": len(jobs),
    }


def _arena_jobs(tensors, raw, order):
    active = order[tensors["prepared_nbytes"][order] != 0]
    is_raw = raw[active]
    return active[is_raw], active[~is_raw]


@annotate("gpu_delta.host.prepare_arena")
def _prepare_arena(
    destination,
    tensors,
    jobs,
    backing,
    file_spans,
    columns,
    pool,
    metrics,
    codec,
    *,
    cuts=None,
    zstd_pool=None,
    encoded_alloc=None,
    prepared_alloc=None,
):
    started = time.perf_counter()
    raw_jobs, encoded_jobs = jobs
    if codec in {"lz4", "bitcomp", "gap"}:
        worker, phase = _copy_group, "host_rank_encoded_copy_s"
    elif codec in {"snappy-zstd", "lz4-zstd", "bitcomp-zstd", "gap-zstd"}:
        worker, phase = _decode_zstd_group, "host_rank_outer_zstd_decode_s"
    else:
        raise ValueError(f"unsupported GPU-delta codec: {codec}")
    for ordinal in raw_jobs:
        _copy_tensor(ordinal, destination, backing, file_spans, columns, tensors)
    if cuts is not None:
        decode_s = zstd_pool.decode(encoded_alloc, prepared_alloc, cuts)
        metrics.update(_zstd_metrics(encoded_jobs, columns, cuts[-1], decode_s))
    else:
        futures = []
        count = min(4 * pool.workers, len(encoded_jobs))
        try:
            for start in range(count):
                group = encoded_jobs[start::count]
                futures.append(
                    pool.executor.submit(worker, group, destination, backing, file_spans, columns, tensors, pool)
                )
            for future in futures:
                for key, value in future.result().items():
                    metrics[key] += value
        except BaseException:
            wait(futures)  # Finish all writes before the shared destination can be released.
            raise
    metrics[phase] = time.perf_counter() - started


_SAFETENSORS_DTYPES = {
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "I8": np.dtype("<i1"),
    "U8": np.dtype("<u1"),
    "F32": np.dtype("<f4"),
    "F64": np.dtype("<f8"),
    "BOOL": np.dtype("?"),
}


def load_columns(raw):
    """Zero-copy validated safetensors reader returning read-only NumPy views over ``raw``."""
    view = memoryview(raw)
    if len(view) < 8:
        raise ValueError("truncated safetensors header")
    (header_len,) = struct.unpack_from("<Q", view, 0)
    data_start = 8 + header_len
    if data_start > len(view):
        raise ValueError("safetensors header exceeds buffer")
    header = orjson.loads(view[8:data_start])
    if not isinstance(header, dict):
        raise ValueError("invalid safetensors header")
    data = view[data_start:]
    data_len = len(data)
    columns = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"invalid safetensors entry: {name}")
        dtype = _SAFETENSORS_DTYPES.get(meta.get("dtype"))
        if dtype is None:
            raise ValueError(f"unsupported safetensors dtype: {meta.get('dtype')}")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if (
            not isinstance(shape, list)
            or any(type(dim) is not int or dim < 0 for dim in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(pos) is not int for pos in offsets)
        ):
            raise ValueError(f"invalid safetensors metadata: {name}")
        start, end = offsets
        count = math.prod(shape)
        if not 0 <= start <= end <= data_len or end - start != count * dtype.itemsize:
            raise ValueError(f"safetensors data span mismatch: {name}")
        array = np.frombuffer(data, dtype=dtype, count=count, offset=start)
        columns[name] = array if len(shape) == 1 else array.reshape(shape)
    return columns


def _file_spans(definitions):
    # Rows follow the manifest's file order, which payload_file indexes.
    sizes = np.asarray([record["nbytes"] for record in definitions.values()], dtype=np.int64)
    return np.column_stack((np.cumsum(sizes) - sizes, sizes))


def new_metrics():
    return {
        name: 0
        for name in (
            "host_manifest_read_parse_s",
            "host_rank_metadata_release_s",
            "host_encoded_cache_read_hash_s",
            "host_encoded_cache_read_worker_sum_s",
            "host_encoded_cache_sha256_worker_sum_s",
            "host_encoded_cache_hash_bytes",
            "host_encoded_cache_hash_files",
            "host_encoded_cache_created",
            "host_encoded_cache_reused",
            "host_encoded_cache_allocation_s",
            "host_encoded_cache_allocation_calls",
            "host_encoded_cache_allocation_bytes",
            "host_prepared_cache_layout_s",
            "host_prepared_cache_allocation_s",
            "host_prepared_cache_allocation_calls",
            "host_prepared_cache_allocation_bytes",
            "host_metadata_cache_allocation_s",
            "host_metadata_cache_allocation_calls",
            "host_metadata_cache_allocation_bytes",
            "host_rank_allocation_s",
            "host_rank_allocation_calls",
            "host_rank_allocation_bytes",
            "host_rank_mapping_reused",
            "host_rank_outer_zstd_decode_s",
            "host_rank_encoded_copy_s",
            "host_cpu_worker_spawn_s",
            "host_cpu_worker_wait_s",
            *_PREPARE_METRICS,
        )
    }


def publication_token(expected):
    return hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()


def _write_record(directory, name, record):
    temporary = directory / (name + ".pending")
    temporary.write_bytes(orjson.dumps(record))
    temporary.replace(directory / (name + ".json"))


def process_start_ticks():
    """Clock-tick start time of this process; with its PID it names one incarnation."""
    # proc stat starttime is the 22nd field; comm may contain spaces and ')'.
    with open("/proc/self/stat") as source:
        return int(source.read().rsplit(")", 1)[1].split()[19])


class HostBuilder(_MetadataMapping):
    """Persistent CPU state; no device, model, CUDA registration or rank objects."""

    def __init__(self, directory, workers, *, fork_zstd=False, close_fds=()):
        self.directory = Path(directory)
        self._shared_order = self._raw = None
        self._index = None
        self._metadata_mapping = self._metadata_capacity = None
        self._encoded_mapping = self._encoded_capacity = None
        self._encoded_view = memoryview(b"")
        self._prepared_mapping = self._prepared_capacity = None
        self._prepared_view = memoryview(b"")
        self._low_streaks = {"encoded": 0, "prepared": 0, "metadata": 0}
        # Fork Zstd helpers while single-threaded, before creating any threads.
        self._zstd_pool = _ZstdDirectPool(self.directory, workers, close_fds=close_fds) if fork_zstd else None
        self.pool = HostPayloadPool(workers)
        self.identity = {"pid": os.getpid(), "start_ticks": process_start_ticks(), "workers": workers}

    def prepare(self, expected, namespace):
        token = publication_token(expected)
        waiting = time.perf_counter()
        with (self.directory / ".lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            wait_s = time.perf_counter() - waiting
            state_path = self.directory / "state.json"
            state = orjson.loads(state_path.read_bytes()) if state_path.exists() else None
            previous = self._index
            if previous and previous["namespace"] != namespace:
                raise ValueError("encoded cache namespace differs")
            metrics = new_metrics()
            metrics["host_encoded_cache_wait_s"] = wait_s
            if state is not None and state["token"] == token:
                # Never rebuild a publication: its XOR mask may already be applied.
                # Only this child's own unreleased READY image is returned again.
                if state["state"] != "READY" or not previous or previous["token"] != token:
                    raise ValueError("encoded publication is failed or already released")
                metrics["host_encoded_cache_reused"] = 1
                return {"index": previous, "metrics": metrics}
            if previous and (
                state is None
                or state["state"] != "REUSABLE"
                or state["token"] != previous["token"]
                or previous["publication"]["plan_digest"] != expected["plan_digest"]
            ):
                raise ValueError("encoded cache requires prior engine APPLIED release before overwrite")
            index = self._index = {"namespace": namespace, "publication": expected, "token": token}
            try:
                _write_record(self.directory, "index", index)
                _write_record(self.directory, "state", {"token": token, "state": "BUILDING"})
                self._build(index, previous, metrics)
                _write_record(self.directory, "index", index)
                _write_record(self.directory, "state", {"token": token, "state": "READY"})
            except OSError as error:
                # Followers may report first. Record the same error before unlocking the shared arena.
                code = retryable_prepare_errno(error)
                if code is not None:
                    _write_record(self.directory, "state", {"token": token, "state": "FAILED", "errno": code})
                raise
            if previous:
                dropped_payload = []
                for kind in ("encoded", "prepared", "metadata"):
                    if previous[kind]["file"] != index[kind]["file"]:
                        (self.directory / previous[kind]["file"]).unlink()
                        if kind in ("encoded", "prepared") and previous[kind]["capacity"] > 0:
                            dropped_payload.append(previous[kind]["file"])
                if dropped_payload and self._zstd_pool is not None and self._zstd_pool.active:
                    self._zstd_pool.drop_mappings(dropped_payload)
            return {"index": index, "metrics": metrics}

    def release(self, token):
        # Late or duplicate releases grant no rights. Failed builds stay nonreusable.
        with (self.directory / ".lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = orjson.loads((self.directory / "state.json").read_bytes())
            if state["state"] == "READY" and state["token"] == token:
                _write_record(self.directory, "state", {"token": token, "state": "REUSABLE"})
            elif state["state"] not in {"READY", "REUSABLE", "BUILDING", "FAILED"}:
                raise ValueError(f"unknown GPU-delta host cache state: {state['state']}")

    def _attach_encoded(self, allocation):
        if self._encoded_capacity != allocation:
            with contextlib.suppress(BufferError):
                self._encoded_view.release()
            self._encoded_view = memoryview(b"")
            old, self._encoded_mapping = self._encoded_mapping, None
            if isinstance(old, mmap.mmap):
                with contextlib.suppress(BufferError):
                    old.close()
            self._encoded_mapping = _map_cache(self.directory, allocation)
            self._encoded_view = memoryview(self._encoded_mapping)
            self._encoded_capacity = allocation

    def _attach_prepared(self, allocation):
        if self._prepared_capacity != allocation:
            with contextlib.suppress(BufferError):
                self._prepared_view.release()
            self._prepared_view = memoryview(b"")
            old, self._prepared_mapping = self._prepared_mapping, None
            if isinstance(old, mmap.mmap):
                with contextlib.suppress(BufferError):
                    old.close()
            self._prepared_mapping = _map_cache(self.directory, allocation)
            self._prepared_view = memoryview(self._prepared_mapping)
            self._prepared_capacity = allocation

    def _catalog(self, manifest, previous, raw):
        source = manifest["catalog"]
        descriptor = source | {"file": "catalog.json"}
        if previous is not None:
            if descriptor != previous["catalog"]:
                raise ValueError("publication canonical catalog changed")
            return descriptor
        catalog = orjson.loads(raw)
        if catalog["plan_digest"] != manifest["plan_digest"]:
            raise ValueError("publication catalog plan changed")
        with (self.directory / "catalog.json").open("xb") as target:
            target.write(raw)
        entries = catalog["tensors"]
        raw_flags = [_is_raw(entry["encoding"]) for entry in entries]
        self._raw = np.array(raw_flags, dtype=bool)
        order = sorted(range(len(entries)), key=lambda i: (raw_flags[i], natural_key(entries[i]["name"])))
        self._shared_order = np.array(order, dtype=np.int64)
        return descriptor

    @annotate("gpu_delta.host.tensor_layout")
    def _prepare_metadata(
        self,
        manifest_path,
        previous,
        manifest,
        file_spans,
        encoded_capacity,
        metrics,
        metadata_low_streak,
        raw_metadata=None,
        raw_catalog=None,
    ):
        catalog = self._catalog(manifest, previous, raw_catalog)
        if raw_metadata is None:
            raw_metadata = _read_sidecar(manifest_path, manifest["metadata"])
        columns = load_columns(raw_metadata)
        count = len(self._raw)
        if any(len(value) != count for key, value in columns.items() if key.startswith("tensors.")):
            raise ValueError("publication canonical tensor set changed")
        counts = (
            count,
            len(columns["frames.encoded_offset"]),
            len(columns["gaps.offset"]),
        )
        _, _, size = _metadata_layout(counts)
        allocation, metadata_streak = _reserve_cache(
            self.directory,
            previous["metadata"] if previous else None,
            size,
            metrics,
            "metadata",
            metadata_low_streak,
        )
        self._attach_metadata(allocation)
        tensors, frames, gaps = _metadata_views(self._metadata_mapping, counts)
        tensors["changed_bytes"] = columns["tensors.changed_bytes"]
        for kind in ("frame", "gap"):
            ends = columns[f"tensors.{kind}_end"]
            starts = tensors[f"{kind}_start"]
            starts[:1] = 0
            starts[1:] = ends[:-1]
            np.subtract(ends, starts, out=tensors[f"{kind}_count"])
        tensors["prepared_nbytes"] = np.where(
            self._raw,
            columns["tensors.payload_nbytes"],
            np.where(tensors["frame_count"] != 0, columns["tensors.inner_nbytes"], 0),
        )
        sizes = tensors["prepared_nbytes"][self._shared_order]
        offsets, prepared_size = arena_layout(sizes)
        tensors["prepared_offset"][self._shared_order] = offsets
        tensors["prepared_offset"][tensors["prepared_nbytes"] == 0] = -1
        for i, field in enumerate(("encoded_offset", "encoded_bytes", "decoded_bytes", "decoded_offset")):
            frames[i] = columns["frames." + field]
        gaps[:, 0], gaps[:, 1] = columns["gaps.offset"], columns["gaps.nbytes"]
        index_updates = {
            "catalog": catalog,
            "metadata": allocation,
            "metadata_counts": counts,
            "metadata_size": size,
            "prepared_size": prepared_size,
        }
        jobs = _arena_jobs(tensors, self._raw, self._shared_order)
        cuts = None
        if (
            self._zstd_pool is not None
            and self._zstd_pool.active
            and manifest["codec"].endswith("-zstd")
            and columns["tensors.inner_nbytes"][jobs[1]].sum() >= _ZSTD_DIRECT_MIN_BYTES
        ):
            spans = _outer_frames(jobs[1], file_spans, columns, tensors)
            cuts = self._zstd_pool.plan(encoded_capacity, prepared_size, *spans)
        return index_updates, metadata_streak, columns, tensors, jobs, cuts

    @annotate("gpu_delta.host.prepare_shared")
    def _prepare_shared_arena(self, index, previous, file_spans, metrics, prepared_metadata):
        started = time.perf_counter()
        columns, tensors, jobs, cuts = prepared_metadata
        prepared, prepared_streak = _reserve_cache(
            self.directory,
            previous["prepared"] if previous else None,
            index["prepared_size"],
            metrics,
            "prepared",
            self._low_streaks["prepared"],
        )
        self._attach_prepared(prepared)
        _prepare_arena(
            self._prepared_view,
            tensors,
            jobs,
            self._encoded_view,
            file_spans,
            columns,
            self.pool,
            metrics,
            index["publication"]["codec"],
            cuts=cuts,
            zstd_pool=self._zstd_pool,
            encoded_alloc=index["encoded"],
            prepared_alloc=prepared,
        )
        index.update(prepared=prepared, prepared_build_s=time.perf_counter() - started)
        return prepared_streak

    @annotate("gpu_delta.host.build_publication")
    def _build(self, index, previous, metrics):
        expected = index["publication"]
        publication = Path(expected["manifest_path"])
        parse_started = time.perf_counter()
        content = publication.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected["manifest_sha256"]:
            raise ValueError("immutable delta manifest SHA256 mismatch")
        manifest = orjson.loads(content)
        metrics["host_manifest_read_parse_s"] = time.perf_counter() - parse_started
        validate_codec(manifest)
        if any(
            manifest[key] != expected[key]
            for key in ("base_stream_id", "base_version", "stream_id", "target_version", "plan_digest")
        ):
            raise ValueError("publication header differs from prepare request")
        index["publication"] = expected | {"codec": manifest["codec"], "frame_bytes": manifest["frame_bytes"]}
        definitions = {}
        for record in manifest["files"]:
            if record["nbytes"] < 0:
                raise ValueError("negative delta payload size")
            if record["sha256"] is None and not expected["skip_payload_hash"]:
                raise ValueError(
                    "payload checksum omitted; request validate_payload_hash=False "
                    "to accept an unchecked publication"
                )
            definitions[record["name"]] = record
        build_started = time.perf_counter()
        encoded_bytes = sum(record["nbytes"] for record in definitions.values())
        encoded, encoded_streak = _reserve_cache(
            self.directory,
            previous["encoded"] if previous else None,
            encoded_bytes,
            metrics,
            "encoded",
            self._low_streaks["encoded"],
        )
        index["encoded"] = encoded
        self._attach_encoded(encoded)
        backing = self._encoded_view
        file_spans = _file_spans(definitions)
        # On warm updates, overlap full metadata preparation with payload read+hash, keeping
        # index/metrics updates isolated until both complete on the main thread.
        # On cold updates, overlap only GIL-free sidecar reads+SHA256 so Python catalog sorting never stalls readers.
        meta_metrics = new_metrics()
        if previous is not None:
            metadata_future = self.pool.executor.submit(
                self._prepare_metadata,
                publication,
                previous,
                manifest,
                file_spans,
                encoded["capacity"],
                meta_metrics,
                self._low_streaks["metadata"],
            )
            sidecar_futures = (metadata_future,)
        else:
            catalog_future = self.pool.executor.submit(_read_sidecar, publication, manifest["catalog"])
            meta_raw_future = self.pool.executor.submit(_read_sidecar, publication, manifest["metadata"])
            metadata_future = None
            sidecar_futures = (catalog_future, meta_raw_future)
        try:
            _read_verify_payloads(
                publication,
                backing,
                file_spans,
                definitions,
                self.pool,
                metrics,
                expected["skip_payload_hash"],
            )
        except BaseException:
            wait(sidecar_futures)
            raise
        if not expected["skip_payload_hash"]:
            metrics["host_encoded_cache_hash_bytes"] = encoded_bytes
            metrics["host_encoded_cache_hash_files"] = len(definitions)
        index["build_s"] = time.perf_counter() - build_started
        layout_wait_started = time.perf_counter()
        if metadata_future is not None:
            index_updates, metadata_streak, *meta_result = metadata_future.result()
            for key in (
                "host_metadata_cache_allocation_s",
                "host_metadata_cache_allocation_calls",
                "host_metadata_cache_allocation_bytes",
            ):
                metrics[key] += meta_metrics[key]
        else:
            index_updates, metadata_streak, *meta_result = self._prepare_metadata(
                publication,
                previous,
                manifest,
                file_spans,
                encoded["capacity"],
                metrics,
                self._low_streaks["metadata"],
                meta_raw_future.result(),
                catalog_future.result(),
            )
        index.update(index_updates)
        metrics["host_prepared_cache_layout_s"] = time.perf_counter() - layout_wait_started
        prepared_streak = self._prepare_shared_arena(index, previous, file_spans, metrics, meta_result)
        self._low_streaks = {"encoded": encoded_streak, "prepared": prepared_streak, "metadata": metadata_streak}
        release_started = time.perf_counter()
        del manifest, content, meta_result
        metrics["host_rank_metadata_release_s"] = time.perf_counter() - release_started
        metrics["host_encoded_cache_created"] = 1
        index["cpu_worker"] = self.identity

    def close(self):
        if self._zstd_pool is not None:
            self._zstd_pool.close()
        self.pool.close()
        with contextlib.suppress(BufferError):
            self._encoded_view.release()
        self._encoded_view = memoryview(b"")
        if isinstance(self._encoded_mapping, mmap.mmap):
            with contextlib.suppress(BufferError):
                self._encoded_mapping.close()
        self._encoded_mapping = self._encoded_capacity = None
        with contextlib.suppress(BufferError):
            self._prepared_view.release()
        self._prepared_view = memoryview(b"")
        if isinstance(self._prepared_mapping, mmap.mmap):
            with contextlib.suppress(BufferError):
                self._prepared_mapping.close()
        self._prepared_mapping = self._prepared_capacity = None
        if isinstance(self._metadata_mapping, mmap.mmap):
            with contextlib.suppress(BufferError):
                self._metadata_mapping.close()
        self._metadata_mapping = self._metadata_capacity = None


def _parent_watch(parent_fd):
    # poll, not select: the inherited pidfd keeps the scheduler's number, which may exceed FD_SETSIZE.
    watcher = select.poll()
    watcher.register(parent_fd, select.POLLIN)
    watcher.poll()
    # The exact parent process died, even if another process inherited an IPC fd.
    os._exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket-fd", type=int, required=True)
    parser.add_argument("--parent-fd", type=int, required=True)
    args = parser.parse_args()
    # Wait on both parent pidfd and config socket while single-threaded so Zstd helpers can fork safely.
    poller = select.poll()
    poller.register(args.socket_fd, select.POLLIN)
    poller.register(args.parent_fd, select.POLLIN)
    if args.parent_fd in dict(poller.poll()):
        os._exit(1)
    connection = Connection(args.socket_fd)
    builder = None
    try:
        config = orjson.loads(connection.recv_bytes(1 << 20))
        builder = HostBuilder(**config, fork_zstd=True, close_fds=(args.socket_fd, args.parent_fd))
        threading.Thread(target=_parent_watch, args=(args.parent_fd,), daemon=True).start()
        while True:
            request = orjson.loads(connection.recv_bytes(1 << 20))
            if request is None:
                break
            try:
                if request["command"] == "prepare":
                    result = builder.prepare(request["expected"], request["namespace"])
                elif request["command"] == "release":
                    builder.release(request["token"])
                    result = {}
                else:
                    raise ValueError(f"unknown GPU-delta CPU worker command: {request['command']}")
                result["status"] = "OK"
            except BaseException as error:
                connection.send_bytes(
                    orjson.dumps(
                        {
                            "status": "FAILED",
                            "error_type": type(error).__name__,
                            "error": str(error),
                            "errno": retryable_prepare_errno(error),
                        }
                    )
                )
                raise
            connection.send_bytes(orjson.dumps(result))
    except EOFError:
        pass
    finally:
        if builder is not None:
            builder.close()
        connection.close()
        os.close(args.parent_fd)


if __name__ == "__main__":
    main()
