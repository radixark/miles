"""CPU-only builder for one engine host; shared files carry all bulk data.

Launched by absolute file path so the child never imports SGLang or Torch.
The child owns publication locks, shared allocations and READY/release transitions.
"""

import argparse
import errno
import fcntl
import hashlib
import json
import mmap
import os
import re
import select
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import orjson
from safetensors.numpy import load as load_columns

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
_GIL_RELEASE_COPY_BYTES = 256 << 10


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
    value = int(os.environ.get("GPU_DELTA_CPU_WORKERS", "32"))
    if not 1 <= value <= 64:
        raise ValueError("GPU_DELTA_CPU_WORKERS must be between 1 and 64")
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
            # truncate or resize the retained cache inode.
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


@annotate("gpu_delta.host.read_verify_worker")
def _read_verify_payload(source, destination, expected, skip_payload_hash):
    read_s = 0.0
    hash_s = 0.0
    digest = None if skip_payload_hash else hashlib.sha256()
    with source.open("rb", buffering=0) as incoming:
        before = os.fstat(incoming.fileno())
        if before.st_size != expected["nbytes"]:
            raise ValueError("delta payload size mismatch")
        total = len(destination)
        position = 0
        if digest is None:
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


@annotate("gpu_delta.host.read_verify")
def _read_verify_payloads(publication, backing, file_spans, definitions, pool, metrics, skip_payload_hash):
    started = time.perf_counter()
    futures = []
    try:
        for (name, record), (start, size) in zip(definitions.items(), file_spans, strict=True):
            source = (publication.parent / name).resolve(strict=True)
            if source.parent != publication.parent:
                raise ValueError("delta payload escapes immutable publication")
            futures.append(
                pool.executor.submit(
                    _read_verify_payload,
                    source,
                    backing[start : start + size],
                    record,
                    skip_payload_hash,
                )
            )
        for future in futures:
            read_s, hash_s = future.result()
            metrics["host_encoded_cache_read_worker_sum_s"] += read_s
            metrics["host_encoded_cache_sha256_worker_sum_s"] += hash_s
    except BaseException:
        wait(futures)  # Submitted readers own views into backing until they finish.
        raise
    metrics["host_encoded_cache_read_hash_s"] = time.perf_counter() - started


def natural_key(name):
    return tuple(int(piece) if piece.isdigit() else piece for piece in _NATURAL_SPLIT.split(name))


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
def _prepare_arena(destination, tensors, raw, backing, file_spans, columns, order, pool, metrics, codec):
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


def _map_encoded(directory, encoded, definitions):
    # Rows follow the manifest's file order, which payload_file indexes.
    sizes = np.asarray([record["nbytes"] for record in definitions.values()], dtype=np.int64)
    # The view owns its mmap, including while drained failure tracebacks retain it.
    return memoryview(_map_cache(directory, encoded)), np.column_stack((np.cumsum(sizes) - sizes, sizes))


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

    def __init__(self, directory, workers):
        self.directory = Path(directory)
        self._shared_order = self._raw = None
        self._index = None
        self._metadata_mapping = self._metadata_capacity = None
        self._prepared_capacity = None
        self._prepared_view = memoryview(b"")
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

    def _attach_prepared(self, allocation):
        if self._prepared_capacity != allocation:
            self._prepared_view.release()
            self._prepared_view = memoryview(_map_cache(self.directory, allocation))
            self._prepared_capacity = allocation

    def _catalog(self, publication, manifest, previous):
        source = manifest["catalog"]
        descriptor = source | {"file": "catalog.json"}
        if previous is not None:
            if descriptor != previous["catalog"]:
                raise ValueError("publication canonical catalog changed")
            return descriptor
        raw = _read_sidecar(publication, source)
        catalog = orjson.loads(raw)
        if catalog["plan_digest"] != manifest["plan_digest"]:
            raise ValueError("publication catalog plan changed")
        with (self.directory / "catalog.json").open("xb") as target:
            target.write(raw)
        entries = catalog["tensors"]
        self._raw = np.array([_is_raw(entry["encoding"]) for entry in entries], dtype=bool)
        self._shared_order = np.array(
            sorted(range(len(entries)), key=lambda i: (self._raw[i], natural_key(entries[i]["name"]))),
            dtype=np.int64,
        )
        return descriptor

    @annotate("gpu_delta.host.tensor_layout")
    def _prepare_metadata(self, publication, manifest, previous, metrics, prefetched_metadata=None):
        catalog = self._catalog(publication, manifest, previous)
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
        frame_counts = np.diff(frame_ends, prepend=0)
        tensors["frame_count"] = frame_counts
        tensors["frame_start"] = frame_ends - frame_counts
        gap_ends = columns["tensors.gap_end"]
        gap_counts = np.diff(gap_ends, prepend=0)
        tensors["gap_count"] = gap_counts
        tensors["gap_start"] = gap_ends - gap_counts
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
    def _prepare_shared_arena(self, index, previous, backing, file_spans, manifest, metrics, prefetched_metadata=None):
        layout_started = time.perf_counter()
        catalog, metadata, counts, columns, tensors, size, metadata_size = self._prepare_metadata(
            Path(index["publication"]["manifest_path"]),
            manifest,
            previous,
            metrics,
            prefetched_metadata=prefetched_metadata,
        )
        metrics["host_prepared_cache_layout_s"] = time.perf_counter() - layout_started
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
        index["publication"] = expected | {"codec": manifest["codec"]}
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
        backing, file_spans = _map_encoded(self.directory, encoded, definitions)
        # Overlap metadata.safetensors read+SHA256 with owner file reads (uses 1 idle pool thread).
        metadata_future = self.pool.executor.submit(_read_sidecar, publication, manifest["metadata"])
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
            wait((metadata_future,))
            raise
        if not expected["skip_payload_hash"]:
            metrics["host_encoded_cache_hash_bytes"] = encoded_bytes
            metrics["host_encoded_cache_hash_files"] = len(definitions)
        index["build_s"] = time.perf_counter() - build_started
        prefetched_metadata = metadata_future.result()
        self._prepare_shared_arena(
            index, previous, backing, file_spans, manifest, metrics, prefetched_metadata=prefetched_metadata
        )
        release_started = time.perf_counter()
        del manifest, content, backing, prefetched_metadata
        metrics["host_rank_metadata_release_s"] = time.perf_counter() - release_started
        metrics["host_encoded_cache_created"] = 1
        index["cpu_worker"] = self.identity

    def close(self):
        self.pool.close()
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
    threading.Thread(target=_parent_watch, args=(args.parent_fd,), daemon=True).start()
    connection = Connection(args.socket_fd)
    builder = None
    try:
        builder = HostBuilder(**orjson.loads(connection.recv_bytes(1 << 20)))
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
