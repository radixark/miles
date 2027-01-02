"""Load an HF safetensors checkpoint with DCP: each rank plans its own reads, optionally with ``os.preadv``.

torch's ``HuggingFaceStorageReader`` reads each item through ``safe_open(...).get_slice`` (mmap), so a rank's load
is a stream of page faults, each one a small read on a network filesystem such as gcsfuse. This reader keeps torch's
metadata and planning and replaces ``read_data``: per read item it reads only the contiguous byte runs that hold the
requested slice, in 64 MiB pieces on a thread pool, then narrows whatever trailing dims are left in memory.

A slice whose last narrowed dim is k is one run per index of dims 0..k-1: a dim-0 shard is one run, and FSDP's row
shard of grouped experts ``[E, F, D]`` is one run per expert. Past ``_MAX_RUNS``, or below ``_MIN_RUN_BYTES`` a run
(a column shard of a dense weight), the split moves to an earlier dim: on a network filesystem a few long reads beat
thousands of tiny ones, even when they fetch bytes the slice does not need.
"""

import json
import os
import struct
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import CheckpointException, FileSystemReader, HuggingFaceStorageReader
from torch.futures import Future

from miles.utils.distributed_utils import get_gloo_group, raise_if_any_rank_failed

_CHUNK_BYTES = 64 << 20
# bytes of read buffers held at once per rank (one item larger than this is read alone)
_BATCH_BYTES = 1 << 30
# files one batch keeps open; blocks are sorted by file, so most batches open one or two
_MAX_OPEN_FILES = 16
_THREADS = 16
# contiguous byte runs per read item (each is at least one pread)
_MAX_RUNS = 4096
# a run shorter than this is not worth its own pread: the split moves to an earlier dim instead
_MIN_RUN_BYTES = 256 << 10


def _plan_runs(
    shape: Sequence[int],
    offsets: Sequence[int],
    lengths: Sequence[int],
    itemsize: int,
    *,
    max_runs: int,
    min_run_bytes: int = 0,
) -> tuple[int, list[tuple[int, int]], list[int]]:
    """Byte runs holding the slice ``[offsets, offsets + lengths)`` of a C-ordered tensor of ``shape``.

    Returns ``(split, runs, buf_shape)``: ``runs`` are ``(byte offset in the tensor, byte length)`` in C order and
    concatenate to a tensor of ``buf_shape = lengths[: split + 1] + shape[split + 1 :]``; the caller still narrows the
    dims after ``split``. A scalar is one run.
    """
    shape, offsets, lengths = list(shape), list(offsets), list(lengths)
    if not shape:
        return 0, [(0, itemsize)], []
    if 0 in lengths:
        return len(shape) - 1, [], lengths
    strides = [itemsize] * len(shape)
    for dim in range(len(shape) - 2, -1, -1):
        strides[dim] = strides[dim + 1] * shape[dim + 1]
    split = 0
    for dim in range(len(shape)):
        if offsets[dim] != 0 or lengths[dim] != shape[dim]:
            split = dim
    while split > 0:
        num_runs = 1
        for dim in range(split):
            num_runs *= lengths[dim]
        if num_runs <= max_runs and lengths[split] * strides[split] >= min_run_bytes:
            break
        split -= 1
    run_bytes = lengths[split] * strides[split]
    starts = [offsets[split] * strides[split]]
    for dim in range(split - 1, -1, -1):
        starts = [(offsets[dim] + index) * strides[dim] + start for index in range(lengths[dim]) for start in starts]
    return split, [(start, run_bytes) for start in starts], lengths[: split + 1] + shape[split + 1 :]


@dataclass(frozen=True)
class _SliceRuns:
    file_name: str
    # (byte offset in the file, byte length) of each contiguous run, in C order
    runs: tuple[tuple[int, int], ...]
    num_bytes: int
    # the runs concatenated; dims after ``split`` are narrowed in memory
    buf_shape: list[int]
    split: int
    shape: list[int]
    dtype: torch.dtype


class PreadHuggingFaceStorageReader(HuggingFaceStorageReader):
    def __init__(self, path: str) -> None:
        super().__init__(path=path, thread_count=_THREADS)
        self._headers: dict[str, tuple[int, dict]] = {}

    def _header(self, file_name: str) -> tuple[int, dict]:
        if file_name not in self._headers:
            with open(file_name, "rb") as f:
                (size,) = struct.unpack("<Q", f.read(8))
                self._headers[file_name] = (8 + size, json.loads(f.read(size)))
        return self._headers[file_name]

    def _slice_runs(self, req) -> _SliceRuns:
        """The byte runs holding ``req``'s slice (``_plan_runs``)."""
        info = self.storage_data[req.storage_index]
        data_start, header = self._header(info.relative_path)
        entry = header[req.storage_index.fqn]
        shape = entry["shape"]
        begin, end = entry["data_offsets"]
        row_bytes = info.dtype.itemsize
        for size in shape[1:]:
            row_bytes *= size
        if end - begin != row_bytes * (shape[0] if shape else 1):
            raise ValueError(
                f"{req.storage_index.fqn} in {info.relative_path}: {end - begin} bytes do not match {shape}"
            )
        split, runs, buf_shape = _plan_runs(
            shape,
            req.storage_offsets,
            req.lengths,
            info.dtype.itemsize,
            max_runs=_MAX_RUNS,
            min_run_bytes=_MIN_RUN_BYTES,
        )
        return _SliceRuns(
            file_name=info.relative_path,
            runs=tuple((data_start + begin + start, num_bytes) for start, num_bytes in runs),
            num_bytes=sum(num_bytes for _, num_bytes in runs),
            buf_shape=buf_shape,
            split=split,
            shape=shape,
            dtype=info.dtype,
        )

    @staticmethod
    def _pread_into(fd: int, buf: memoryview, offset: int) -> None:
        done = 0
        while done < len(buf):
            n = os.preadv(fd, [buf[done:]], offset + done)
            if n <= 0:
                raise OSError(f"short read at byte {offset + done}")
            done += n

    def _read_batch(self, batch: list, planner, pool: ThreadPoolExecutor) -> None:
        jobs, items = [], []
        with ExitStack() as stack:
            fds = {}
            for name in dict.fromkeys(block.file_name for _, block in batch):
                fds[name] = os.open(name, os.O_RDONLY)
                stack.callback(os.close, fds[name])
            try:
                for req, block in batch:
                    buf = torch.empty(block.num_bytes, dtype=torch.uint8)
                    view = memoryview(buf.numpy())
                    filled = 0
                    for run_offset, run_bytes in block.runs:
                        for start in range(0, run_bytes, _CHUNK_BYTES):
                            piece = view[filled + start : filled + min(start + _CHUNK_BYTES, run_bytes)]
                            jobs.append(pool.submit(self._pread_into, fds[block.file_name], piece, run_offset + start))
                        filled += run_bytes
                    items.append((req, block, buf))
            finally:
                # no read may still use a descriptor when the stack closes it
                wait(jobs)
            for job in jobs:
                job.result()

        for req, block, buf in items:
            tensor = buf.view(block.dtype).reshape(block.buf_shape)
            for dim in range(block.split + 1, len(block.shape)):
                tensor = tensor.narrow(dim, req.storage_offsets[dim], req.lengths[dim])
            target = planner.resolve_tensor(req).detach()
            if target.size() != tensor.size():
                raise AssertionError(f"req {req.storage_index} mismatch sizes {target.size()} vs {tensor.size()}")
            target.copy_(tensor)
            planner.commit_tensor(req, target)

    def read_data(self, plan, planner) -> Future:
        blocks = sorted(((req, self._slice_runs(req)) for req in plan.items), key=lambda rb: rb[1].file_name)
        with ThreadPoolExecutor(self.thread_count) as pool:
            batch, batch_bytes, batch_files = [], 0, set()
            for req, block in blocks:
                new_file = block.file_name not in batch_files
                if batch and (
                    batch_bytes + block.num_bytes > _BATCH_BYTES or (new_file and len(batch_files) >= _MAX_OPEN_FILES)
                ):
                    self._read_batch(batch, planner, pool)
                    batch, batch_bytes, batch_files = [], 0, set()
                batch.append((req, block))
                batch_bytes += block.num_bytes
                batch_files.add(block.file_name)
            if batch:
                self._read_batch(batch, planner, pool)
        fut: Future = Future()
        fut.set_result(None)
        return fut


def load_hf_checkpoint(
    state_dict: dict, make_reader: Callable[[], HuggingFaceStorageReader], *, pread: bool, timeout: timedelta
) -> None:
    """``dcp.load`` with local plans only: no gather of every rank's plan to rank 0 and no scatter back.

    The default load planner's global step returns the local plans unchanged, and so does a reader that keeps
    ``FileSystemReader.prepare_global_plan``; any other reader gets the central plan. A failure on any rank, reader
    construction included, raises on all; a rank that never arrives fails the others after ``timeout``.
    """
    error = None
    try:
        _load(state_dict, make_reader(), pread=pread)
    except Exception as exc:
        error = exc
    if dist.is_initialized():
        # names the ranks that never arrive instead of waiting out the gloo group's own timeout in the gather
        dist.monitored_barrier(group=get_gloo_group(), timeout=timeout)
    raise_if_any_rank_failed(error, context="HF checkpoint load")


def _load(state_dict: dict, reader: HuggingFaceStorageReader, *, pread: bool) -> None:
    if pread:
        if type(reader) is not HuggingFaceStorageReader:
            raise ValueError(
                f"--titan-hf-pread-reader replaces HuggingFaceStorageReader; this model uses {type(reader).__name__}"
            )
        reader = PreadHuggingFaceStorageReader(reader.path)
    if type(reader).prepare_global_plan is not FileSystemReader.prepare_global_plan:
        dcp.load(state_dict, storage_reader=reader)
        return
    with warnings.catch_warnings():
        # no_dist is what this call asks for, not a missing process group
        warnings.filterwarnings("ignore", message="torch.distributed is disabled")
        try:
            dcp.load(state_dict, storage_reader=reader, no_dist=True)
        except CheckpointException as error:
            # with no_dist it wraps this rank's failure only; an Exception joins the agreement
            ((cause, _),) = error.failures.values()
            if not isinstance(cause, Exception):
                raise
            raise cause from error
