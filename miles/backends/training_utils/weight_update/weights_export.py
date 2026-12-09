"""Writes the HF weights a weight update streams to the engines into a checkpoint directory, in the background.

These are the tensors the engines receive, already converted and quantized to the HF checkpoint's format, so the
directory is an ordinary HF checkpoint (once the caller adds the config and index) that any engine layout loads.
"""

from __future__ import annotations

import os
import queue
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from safetensors.torch import save_file

from miles.utils.file_utils import fsync_path

# bounds one write and the host copies collected for it
_SHARD_BYTES = 4 * 1024**3
# host copies waiting for the disk; past this the update waits instead of piling more up
_QUEUED_BUCKETS = 2


@dataclass(frozen=True)
class WeightsExport:
    """One rank's share of an HF weights export, or the whole export once merged: ``files`` maps each tensor name to
    its safetensors file."""

    state: Literal["writing", "saved", "failed"]
    files: dict[str, str]
    error: str | None

    @classmethod
    def merge(cls, shares: Sequence[WeightsExport]) -> WeightsExport:
        # a failed rank does not stop the others; the export stays writing until every rank settles
        if any(share.state == "writing" for share in shares):
            return cls(state="writing", files={}, error=None)
        if errors := [share.error for share in shares if share.state == "failed"]:
            return cls(state="failed", files={}, error="; ".join(sorted(set(errors))))
        return cls(
            state="saved", files={name: file for share in shares for name, file in share.files.items()}, error=None
        )


class WeightsExportWriter:
    """One rank's share of an export: bucket ``i`` of the update is written by rank ``i % world_size``. Every rank
    yields every bucket (a full-gather placement), so the shares are disjoint and need no communication."""

    def __init__(self, path: str | Path, *, rank: int, world_size: int) -> None:
        self.path = Path(path)
        self._rank = rank
        self._world_size = world_size
        self._queue: queue.Queue[list[tuple[str, torch.Tensor]] | None] = queue.Queue(maxsize=_QUEUED_BUCKETS)
        self._files: dict[str, str] = {}
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="weights-export", daemon=True)
        self._thread.start()

    def add(self, index: int, bucket: Sequence[tuple[str, torch.Tensor]]) -> None:
        if index % self._world_size != self._rank or self._error is not None:
            return
        try:
            # the update reuses the device buffers once it sends them
            self._queue.put([(name, tensor.detach().to("cpu", copy=True).contiguous()) for name, tensor in bucket])
        except Exception as error:
            # raising would strand the other ranks in this bucket's collective
            self._error = error

    def close(self, *, failed: BaseException | None = None) -> None:
        """No more buckets: the thread writes what it holds and finishes. ``failed``: the update stopped part way,
        so the export fails instead of looking complete."""
        if failed is not None and self._error is None:
            self._error = failed
        self._queue.put(None)

    def poll(self, *, wait: bool) -> WeightsExport:
        if wait:
            self._thread.join()
        # a failed export still writing may leave files a retry would then race with
        if self._thread.is_alive():
            return WeightsExport(state="writing", files={}, error=None)
        if self._error is not None:
            return WeightsExport(state="failed", files={}, error=repr(self._error))
        return WeightsExport(state="saved", files=dict(self._files), error=None)

    def _run(self) -> None:
        shard: dict[str, torch.Tensor] = {}
        shard_bytes, shard_index = 0, 0
        while (bucket := self._queue.get()) is not None:
            if self._error is not None:
                continue  # drop the host copies of a failed export
            try:
                for name, tensor in bucket:
                    shard[name] = tensor
                    shard_bytes += tensor.numel() * tensor.element_size()
                if shard_bytes >= _SHARD_BYTES:
                    self._write(shard, shard_index)
                    shard, shard_bytes, shard_index = {}, 0, shard_index + 1
            except BaseException as error:
                self._error = error
        try:
            if self._error is None:
                if shard:
                    self._write(shard, shard_index)
                # a rank with no bucket made no name here, and may not see the directory yet
                if self._files:
                    fsync_path(self.path)
        except BaseException as error:
            self._error = error

    def _write(self, tensors: dict[str, torch.Tensor], shard_index: int) -> None:
        name = f"model-r{self._rank:05d}-{shard_index:05d}.safetensors"
        temporary = self.path / f".{name}.tmp"
        # NFS may cache "no such directory" on this node from before the coordinator made it; a mkdir asks the
        # server. Without parents, so an export path not shared with this node still fails.
        self.path.mkdir(exist_ok=True)
        try:
            save_file(tensors, str(temporary), metadata={"format": "pt"})
            # safetensors writes 0600; readers may run as another uid
            os.chmod(temporary, 0o644)
            fsync_path(temporary)
            os.replace(temporary, self.path / name)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        self._files.update(dict.fromkeys(tensors, name))
