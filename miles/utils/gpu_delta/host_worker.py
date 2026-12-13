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
from concurrent.futures import ThreadPoolExecutor, wait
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
_NUMA_INTERLEAVE_STATE = None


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


def _numa_interleave_config():
    """Return ``(libc, sysno, nodemask_array, maxnode)`` on multi-NUMA Linux, else ``None``."""
    global _NUMA_INTERLEAVE_STATE
    if _NUMA_INTERLEAVE_STATE is not None:
        return _NUMA_INTERLEAVE_STATE or None
    if sys.platform != "linux":
        _NUMA_INTERLEAVE_STATE = False
        return None
    sysno = _SET_MEMPOLICY_SYSCALL.get(platform.machine())
    if sysno is None:
        _NUMA_INTERLEAVE_STATE = False
        return None
    try:
        nodes = _parse_online_nodes(Path("/sys/devices/system/node/online").read_text())
        if len(nodes) < 2:
            _NUMA_INTERLEAVE_STATE = False
            return None
        word_bits = ctypes.sizeof(ctypes.c_ulong) * 8
        n_words = max(nodes) // word_bits + 1
        mask = (ctypes.c_ulong * n_words)()
        for node in nodes:
            mask[node // word_bits] |= 1 << (node % word_bits)
        libc = ctypes.CDLL(None, use_errno=True)
        _NUMA_INTERLEAVE_STATE = (libc, sysno, mask, n_words * word_bits)
        return _NUMA_INTERLEAVE_STATE
    except (OSError, ValueError, AttributeError):
        _NUMA_INTERLEAVE_STATE = False
        return None


@contextlib.contextmanager
def _numa_interleave():
    """Temporarily interleave tmpfs page allocation across all online NUMA nodes.

    On multi-NUMA GPU hosts, default ``posix_fallocate`` places the entire shared ``prepared``
    arena on one NUMA node, forcing remote GPUs over inter-socket links and saturating a single
    memory controller during pause H2D. Interleaving balances H2D across all DRAM controllers
    while keeping ``posix_fallocate``'s upfront ``ENOSPC`` reservation. Falls back silently if
    mempolicy syscalls are unavailable or blocked by seccomp.
    """
    config = _numa_interleave_config()
    if config is None:
        yield
        return
    libc, sysno, mask, maxnode = config
    applied = False
    try:
        applied = libc.syscall(sysno, _MPOL_INTERLEAVE, ctypes.byref(mask), ctypes.c_ulong(maxnode)) == 0
    except (OSError, AttributeError):
        applied = False
    try:
        yield
    finally:
        if applied:
            with contextlib.suppress(OSError, AttributeError):
                libc.syscall(sysno, _MPOL_DEFAULT, None, ctypes.c_ulong(0))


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
        manifest.get("codec") not in {"snappy-zstd", "lz4-zstd", "lz4", "bitcomp", "bitcomp-zstd"}
        or type(manifest.get("frame_bytes")) is not int
        or not 0 < manifest["frame_bytes"] <= 4 << 20
    ):
        raise ValueError(
            "GPU delta requires snappy-zstd, lz4-zstd, lz4, bitcomp or bitcomp-zstd "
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
            self._metadata_mapping = _map_cache(self.directory, allocation)
            self._metadata_capacity = allocation


_CAPACITY_ALIGNMENT = 64 << 20


def grown_capacity(previous, size):
    """None when ``previous`` fits ``size``; otherwise the (capacity, generation) of its replacement.

    Cold capacity fits the required extent; growth reserves twice the new extent.
    """
    if previous is not None and size <= previous["capacity"]:
        return None
    capacity = size if previous is None else 2 * size
    capacity = (capacity + _CAPACITY_ALIGNMENT - 1) // _CAPACITY_ALIGNMENT * _CAPACITY_ALIGNMENT
    return capacity, previous["generation"] + 1 if previous else 1


def arena_layout(sizes):
    """Aligned starts and the unpadded extent of the last nonempty tensor."""
    aligned = (sizes + 15) // 16 * 16
    offsets = np.cumsum(aligned) - aligned
    return offsets, int(np.max((offsets + sizes)[sizes != 0], initial=0))


def _reserve_cache(directory, previous, size, metrics, kind):
    grown = grown_capacity(previous, size)
    if grown is None:
        return previous
    capacity, generation = grown
    path = directory / f"{kind}-{generation}.bin"
    started = time.perf_counter()
    with path.open("xb+") as target:
        if capacity:
            # Reserve pages once per capacity generation; fitting updates never
            # truncate or resize the retained cache inode. Interleave the shared
            # prepared arena across online NUMA nodes so all local GPUs see uniform
            # H2D bandwidth, while keeping encoded shard pages NUMA-local to readers.
            policy = _numa_interleave() if kind == "prepared" else contextlib.nullcontext()
            with policy:
                os.posix_fallocate(target.fileno(), 0, capacity)
        identity = _identity(os.fstat(target.fileno()))
    metrics[f"host_{kind}_cache_allocation_s"] += time.perf_counter() - started
    metrics[f"host_{kind}_cache_allocation_calls"] += 1
    metrics[f"host_{kind}_cache_allocation_bytes"] += capacity
    return {
        "file": path.name,
        "generation": generation,
        "capacity": capacity,
        "identity": identity,
    }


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
                while position < total:
                    end = min(position + _READ_HASH_PIPELINE_CHUNK_BYTES, total)
                    t0 = time.perf_counter()
                    count = incoming.readinto(destination[position:end])
                    read_s += time.perf_counter() - t0
                    if not count:
                        raise ValueError("truncated delta payload")
                    chunk_queue.put((position, position + count))
                    position += count
            elif digest is None:
                started = time.perf_counter()
                while position < total:
                    count = incoming.readinto(destination[position:])
                    if not count:
                        raise ValueError("truncated delta payload")
                    position += count
                read_s = time.perf_counter() - started
            else:
                # Hash each retained slice while it is still L2-hot, never rereading the source file.
                while position < total:
                    end = min(position + _READ_HASH_CHUNK_BYTES, total)
                    t0 = time.perf_counter()
                    count = incoming.readinto(destination[position:end])
                    t1 = time.perf_counter()
                    read_s += t1 - t0
                    if not count:
                        raise ValueError("truncated delta payload")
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
    all_futures = []
    try:
        for (name, record), (start, size) in zip(definitions.items(), file_spans, strict=True):
            source = (publication.parent / name).resolve(strict=True)
            if source.parent != publication.parent:
                raise ValueError("delta payload escapes immutable publication")
            target_view = backing[start : start + size]
            if can_pipeline and size >= _READ_HASH_PIPELINE_MIN_BYTES:
                chunk_queue = queue.Queue(maxsize=4)
                rf = pool.executor.submit(
                    _read_verify_payload,
                    source,
                    target_view,
                    record,
                    skip_payload_hash,
                    chunk_queue,
                )
                hf = pool.executor.submit(_hash_stream_worker, target_view, chunk_queue, record["sha256"])
                read_futures.append(rf)
                hash_futures.append(hf)
                all_futures.extend((rf, hf))
            else:
                rf = pool.executor.submit(
                    _read_verify_payload,
                    source,
                    target_view,
                    record,
                    skip_payload_hash,
                )
                read_futures.append(rf)
                all_futures.append(rf)
        for future in read_futures:
            read_s, hash_s = future.result()
            metrics["host_encoded_cache_read_worker_sum_s"] += read_s
            metrics["host_encoded_cache_sha256_worker_sum_s"] += hash_s
        for future in hash_futures:
            metrics["host_encoded_cache_sha256_worker_sum_s"] += future.result()
    except BaseException:
        wait(all_futures)  # Submitted readers and hashers own views into backing until they finish.
        raise
    metrics["host_encoded_cache_read_hash_s"] = time.perf_counter() - started


def _load_libzstd():
    """Bind system libzstd for direct-into-mmap decompression, or return None if unavailable."""
    if sys.platform != "linux":
        return None
    path = ctypes.util.find_library("zstd")
    if not path:
        return None
    try:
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
        lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
        lib.ZSTD_isError.restype = ctypes.c_uint
    except (OSError, AttributeError):
        return None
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
        os._exit(2)
    decompress = lib.ZSTD_decompressDCtx
    is_error = lib.ZSTD_isError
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
                if is_error(result) or result != dec_n:
                    ok = 0
                    break
            decode_us = int((time.perf_counter() - t0) * 1e6)
            _write_all(res_fd, struct.pack("<QQ", ok, decode_us))
    except BaseException:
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
        lib = _load_libzstd() if workers > 1 else None
        if lib is None:
            return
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

    def decode(self, encoded_alloc, prepared_alloc, src_start, src_size, dst_off, dst_size):
        n_frames = len(src_start)
        if not n_frames:
            return 0.0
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
        cuts = [0] + [int(np.searchsorted(cum, (i * total_b) // n_workers)) for i in range(1, n_workers)] + [n_frames]
        base_task = {
            "enc_file": encoded_alloc["file"],
            "enc_cap": encoded_alloc["capacity"],
            "prep_file": prepared_alloc["file"],
            "prep_cap": prepared_alloc["capacity"],
            "work_file": self._work_file,
            "work_cap": self._work_cap,
            "n": n_frames,
        }
        dispatched = []
        for idx in range(n_workers):
            a, b = cuts[idx], cuts[idx + 1]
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


@annotate("gpu_delta.host.outer_zstd_worker")
def _decode_zstd_group(jobs, destination, backing, file_spans, columns, tensors, pool):
    from zstandard import BufferWithSegments

    ends = columns["tensors.outer_end"]
    starts = np.where(jobs == 0, 0, ends[np.maximum(jobs - 1, 0)])
    counts = ends[jobs] - starts
    rows = np.repeat(starts - (np.cumsum(counts) - counts), counts) + np.arange(int(counts.sum()))
    owners = np.repeat(jobs, counts)
    files = file_spans[columns["tensors.payload_file"][owners]]
    start = columns["tensors.payload_offset"][owners] + columns["outer_frames.encoded_offset"][rows]
    size = columns["outer_frames.encoded_bytes"][rows]
    if np.any((start < 0) | (size < 0) | (start + size > files[:, 1])):
        raise ValueError("delta payload span escapes declared file")
    segments = np.column_stack((files[:, 0] + start, size)).astype("<u8", copy=False)
    sizes = columns["outer_frames.decoded_bytes"][rows]
    offsets = tensors["prepared_offset"][owners] + columns["outer_frames.decoded_offset"][rows]
    decode_s = pool.decode_zstd(BufferWithSegments(backing, segments.tobytes()), sizes, offsets, destination)
    return {
        "host_rank_outer_zstd_worker_decode_sum_s": decode_s,
        "host_rank_outer_zstd_encoded_bytes": int(columns["tensors.payload_nbytes"][jobs].sum()),
        "host_rank_outer_zstd_decoded_bytes": int(columns["tensors.inner_nbytes"][jobs].sum()),
        "host_rank_outer_zstd_tensors": len(jobs),
        "host_rank_outer_zstd_frames": len(rows),
    }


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


@annotate("gpu_delta.host.prepare_arena")
def _prepare_arena(
    destination,
    tensors,
    raw,
    backing,
    file_spans,
    columns,
    order,
    pool,
    metrics,
    codec,
    *,
    zstd_pool=None,
    encoded_alloc=None,
    prepared_alloc=None,
):
    started = time.perf_counter()
    futures = []
    active = order[tensors["prepared_nbytes"][order] != 0]
    jobs = active[~raw[active]]
    if codec in {"lz4", "bitcomp"}:
        worker, phase = _copy_group, "host_rank_encoded_copy_s"
    elif codec in {"snappy-zstd", "lz4-zstd", "bitcomp-zstd"}:
        worker, phase = _decode_zstd_group, "host_rank_outer_zstd_decode_s"
    else:
        raise ValueError(f"unsupported GPU-delta codec: {codec}")
    try:
        for ordinal in active[raw[active]]:
            _copy_tensor(ordinal, destination, backing, file_spans, columns, tensors)
        use_direct = (
            worker is _decode_zstd_group
            and zstd_pool is not None
            and zstd_pool.active
            and encoded_alloc is not None
            and prepared_alloc is not None
            and len(jobs) > 0
            and getattr(pool.decode_zstd, "__func__", None)
            is HostPayloadPool.decode_zstd  # config-access-exempt: Preserve unit-test mocks of pool.decode_zstd.
        )
        if use_direct:
            decoded_total = int(columns["tensors.inner_nbytes"][jobs].sum())
            use_direct = decoded_total >= _ZSTD_DIRECT_MIN_BYTES
        if use_direct:
            ends = columns["tensors.outer_end"]
            starts = np.where(jobs == 0, 0, ends[np.maximum(jobs - 1, 0)])
            counts = ends[jobs] - starts
            n_rows = int(counts.sum())
            if n_rows:
                rows = np.repeat(starts - (np.cumsum(counts) - counts), counts) + np.arange(n_rows)
                owners = np.repeat(jobs, counts)
                files = file_spans[columns["tensors.payload_file"][owners]]
                rel_start = columns["tensors.payload_offset"][owners] + columns["outer_frames.encoded_offset"][rows]
                src_size = columns["outer_frames.encoded_bytes"][rows]
                if np.any((rel_start < 0) | (src_size < 0) | (rel_start + src_size > files[:, 1])):
                    raise ValueError("delta payload span escapes declared file")
                src_start = files[:, 0] + rel_start
                dst_off = tensors["prepared_offset"][owners] + columns["outer_frames.decoded_offset"][rows]
                dst_size = columns["outer_frames.decoded_bytes"][rows]
                if np.any((src_start < 0) | (src_start + src_size > encoded_alloc["capacity"])):
                    raise ValueError("delta payload span escapes encoded cache")
                if np.any((dst_off < 0) | (dst_size < 0) | (dst_off + dst_size > prepared_alloc["capacity"])):
                    raise ValueError("delta decoded span escapes prepared cache")
                decode_s = zstd_pool.decode(encoded_alloc, prepared_alloc, src_start, src_size, dst_off, dst_size)
                metrics["host_rank_outer_zstd_worker_decode_sum_s"] += decode_s
                metrics["host_rank_outer_zstd_encoded_bytes"] += int(columns["tensors.payload_nbytes"][jobs].sum())
                metrics["host_rank_outer_zstd_decoded_bytes"] += decoded_total
                metrics["host_rank_outer_zstd_tensors"] += len(jobs)
                metrics["host_rank_outer_zstd_frames"] += n_rows
        else:
            count = min(4 * pool.workers, len(jobs))
            for start in range(count):
                futures.append(
                    pool.executor.submit(
                        worker,
                        jobs[start::count],
                        destination,
                        backing,
                        file_spans,
                        columns,
                        tensors,
                        pool,
                    )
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
        self._encoded_capacity = None
        self._encoded_view = memoryview(b"")
        self._prepared_capacity = None
        self._prepared_view = memoryview(b"")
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
                for kind in ("encoded", "prepared", "metadata"):
                    if previous[kind]["file"] != index[kind]["file"]:
                        (self.directory / previous[kind]["file"]).unlink()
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
            self._encoded_view = memoryview(_map_cache(self.directory, allocation))
            self._encoded_capacity = allocation

    def _attach_prepared(self, allocation):
        if self._prepared_capacity != allocation:
            self._prepared_view.release()
            self._prepared_view = memoryview(_map_cache(self.directory, allocation))
            self._prepared_capacity = allocation

    def _catalog(self, publication, manifest, previous, prefetched_catalog=None):
        source = manifest["catalog"]
        descriptor = source | {"file": "catalog.json"}
        if previous is not None:
            if descriptor != previous["catalog"]:
                raise ValueError("publication canonical catalog changed")
            return descriptor
        raw = prefetched_catalog if prefetched_catalog is not None else _read_sidecar(publication, source)
        catalog = orjson.loads(raw)
        if catalog["plan_digest"] != manifest["plan_digest"]:
            raise ValueError("publication catalog plan changed")
        with (self.directory / "catalog.json").open("xb") as target:
            target.write(raw)
        entries = catalog["tensors"]
        self._raw = np.array([_is_raw(entry["encoding"]) for entry in entries], dtype=bool)
        raw_list = self._raw.tolist()
        keys = [(raw_list[i], natural_key(entry["name"])) for i, entry in enumerate(entries)]
        self._shared_order = np.array(sorted(range(len(entries)), key=keys.__getitem__), dtype=np.int64)
        return descriptor

    @annotate("gpu_delta.host.tensor_layout")
    def _prepare_metadata(
        self,
        publication,
        manifest,
        previous,
        metrics,
        prefetched_metadata=None,
        prefetched_catalog=None,
    ):
        catalog = self._catalog(publication, manifest, previous, prefetched_catalog=prefetched_catalog)
        raw_metadata = (
            prefetched_metadata
            if prefetched_metadata is not None
            else _read_sidecar(publication, manifest["metadata"])
        )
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
        allocation = _reserve_cache(
            self.directory,
            previous["metadata"] if previous else None,
            size,
            metrics,
            "metadata",
        )
        self._attach_metadata(allocation)
        tensors, frames, gaps = _metadata_views(self._metadata_mapping, counts)
        tensors["changed_bytes"] = columns["tensors.changed_bytes"]
        frame_ends = columns["tensors.frame_end"]
        frame_starts = np.empty_like(frame_ends)
        if len(frame_ends):
            frame_starts[0] = 0
            frame_starts[1:] = frame_ends[:-1]
        frame_counts = frame_ends - frame_starts
        tensors["frame_count"] = frame_counts
        tensors["frame_start"] = frame_starts
        gap_ends = columns["tensors.gap_end"]
        gap_starts = np.empty_like(gap_ends)
        if len(gap_ends):
            gap_starts[0] = 0
            gap_starts[1:] = gap_ends[:-1]
        gap_counts = gap_ends - gap_starts
        tensors["gap_count"] = gap_counts
        tensors["gap_start"] = gap_starts
        tensors["prepared_nbytes"] = np.where(
            self._raw,
            columns["tensors.payload_nbytes"],
            np.where(frame_counts != 0, columns["tensors.inner_nbytes"], 0),
        )
        sizes = tensors["prepared_nbytes"][self._shared_order]
        offsets, prepared_size = arena_layout(sizes)
        tensors["prepared_offset"][self._shared_order] = offsets
        tensors["prepared_offset"][tensors["prepared_nbytes"] == 0] = -1
        for index, field in enumerate(("encoded_offset", "encoded_bytes", "decoded_bytes", "decoded_offset")):
            frames[index] = columns["frames." + field]
        gaps[:, 0], gaps[:, 1] = columns["gaps.offset"], columns["gaps.nbytes"]
        return catalog, allocation, counts, columns, tensors, prepared_size, size

    @annotate("gpu_delta.host.prepare_shared")
    def _prepare_shared_arena(self, index, previous, backing, file_spans, manifest, metrics, prepared_metadata=None):
        layout_started = time.perf_counter()
        if prepared_metadata is None:
            catalog, metadata, counts, columns, tensors, size, metadata_size = self._prepare_metadata(
                Path(index["publication"]["manifest_path"]),
                manifest,
                previous,
                metrics,
            )
            metrics["host_prepared_cache_layout_s"] = time.perf_counter() - layout_started
        else:
            catalog, metadata, counts, columns, tensors, size, metadata_size, layout_wait_s = prepared_metadata
            metrics["host_prepared_cache_layout_s"] = layout_wait_s
        prepared = _reserve_cache(
            self.directory,
            previous["prepared"] if previous else None,
            size,
            metrics,
            "prepared",
        )
        self._attach_prepared(prepared)
        _prepare_arena(
            self._prepared_view,
            tensors,
            self._raw,
            backing,
            file_spans,
            columns,
            self._shared_order,
            self.pool,
            metrics,
            index["publication"]["codec"],
            zstd_pool=self._zstd_pool,
            encoded_alloc=index["encoded"],
            prepared_alloc=prepared,
        )
        index.update(
            catalog=catalog,
            metadata=metadata,
            metadata_counts=counts,
            metadata_size=metadata_size,
            prepared=prepared,
            prepared_size=size,
            prepared_build_s=time.perf_counter() - layout_started,
        )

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
        encoded = _reserve_cache(
            self.directory, previous["encoded"] if previous else None, encoded_bytes, metrics, "encoded"
        )
        index["encoded"] = encoded
        self._attach_encoded(encoded)
        backing = self._encoded_view
        file_spans = _file_spans(definitions)
        # On warm updates, overlap full metadata preparation with payload read+hash.
        # On cold updates, overlap only GIL-free sidecar reads+SHA256 so Python catalog sorting never stalls readers.
        meta_metrics = new_metrics()
        if previous is not None:
            metadata_future = self.pool.executor.submit(
                self._prepare_metadata, publication, manifest, previous, meta_metrics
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
            meta_result = metadata_future.result()
            layout_wait_s = time.perf_counter() - layout_wait_started
            for key in (
                "host_metadata_cache_allocation_s",
                "host_metadata_cache_allocation_calls",
                "host_metadata_cache_allocation_bytes",
            ):
                metrics[key] += meta_metrics[key]
        else:
            raw_catalog = catalog_future.result()
            raw_metadata = meta_raw_future.result()
            meta_result = self._prepare_metadata(
                publication,
                manifest,
                previous,
                metrics,
                prefetched_metadata=raw_metadata,
                prefetched_catalog=raw_catalog,
            )
            layout_wait_s = time.perf_counter() - layout_wait_started
        self._prepare_shared_arena(
            index,
            previous,
            backing,
            file_spans,
            manifest,
            metrics,
            prepared_metadata=(*meta_result, layout_wait_s),
        )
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
        self._encoded_capacity = None
        with contextlib.suppress(BufferError):
            self._prepared_view.release()
        self._prepared_view = memoryview(b"")
        self._metadata_mapping = None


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
