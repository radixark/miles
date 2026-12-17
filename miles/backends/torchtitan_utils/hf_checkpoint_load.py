"""Load an HF safetensors checkpoint with DCP: each rank plans its own reads, optionally with ``os.preadv``.

torch's ``HuggingFaceStorageReader`` reads each item through ``safe_open(...).get_slice`` (mmap), so a rank's load
is a stream of page faults, each one a small read on a network filesystem such as gcsfuse. This reader keeps torch's
metadata and planning and replaces ``read_data``: per read item it reads the dim-0 row block it needs (trailing dims
whole, one contiguous range) in 64 MiB pieces on a thread pool, then narrows the trailing dims in memory.
"""

import json
import os
import struct
import warnings
from collections.abc import Callable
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


@dataclass(frozen=True)
class _RowBlock:
    file_name: str
    offset: int
    num_bytes: int
    num_rows: int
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

    def _row_block(self, req) -> _RowBlock:
        """The contiguous byte range holding ``req``'s dim-0 rows, every trailing dim whole."""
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
        first_row, num_rows = (req.storage_offsets[0], req.lengths[0]) if shape else (0, 1)
        return _RowBlock(
            file_name=info.relative_path,
            offset=data_start + begin + first_row * row_bytes,
            num_bytes=num_rows * row_bytes,
            num_rows=num_rows,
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
                    for start in range(0, block.num_bytes, _CHUNK_BYTES):
                        piece = view[start : start + _CHUNK_BYTES]
                        jobs.append(pool.submit(self._pread_into, fds[block.file_name], piece, block.offset + start))
                    items.append((req, block, buf))
            finally:
                # no read may still use a descriptor when the stack closes it
                wait(jobs)
            for job in jobs:
                job.result()

        for req, block, buf in items:
            tensor = buf.view(block.dtype).reshape([block.num_rows, *block.shape[1:]] if block.shape else [])
            for dim in range(1, len(block.shape)):
                tensor = tensor.narrow(dim, req.storage_offsets[dim], req.lengths[dim])
            target = planner.resolve_tensor(req).detach()
            if target.size() != tensor.size():
                raise AssertionError(f"req {req.storage_index} mismatch sizes {target.size()} vs {tensor.size()}")
            target.copy_(tensor)
            planner.commit_tensor(req, target)

    def read_data(self, plan, planner) -> Future:
        blocks = sorted(((req, self._row_block(req)) for req in plan.items), key=lambda rb: rb[1].file_name)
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
