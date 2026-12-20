"""The engine weights export: the weights a weight update sends to the engines, written into a checkpoint directory.

The checkpointer decides which updates export and where; a writer per trainer rank writes them. In the ``hf`` format
these are the tensors the engines receive, already converted and quantized to the HF checkpoint's format, so the
directory is an ordinary HF checkpoint (once the config and index are added) that any engine layout loads. Any other
format is an encoding a weight transfer protocol writes itself (``WeightTransferProtocol.engine_weights_formats``).
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import threading
from abc import ABC, abstractmethod
from argparse import Namespace
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

import torch
from safetensors.torch import save_file

from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import get_weight_transfer_protocol_class
from miles.utils.file_utils import atomic_write_text, fsync_path
from miles.utils.hf_utils.metadata_files import copy_hf_metadata_files
from miles.utils.lora.utils import is_lora_enabled

# bounds one write and the host copies collected for it
_SHARD_BYTES = 4 * 1024**3
# host copies waiting for the disk; past this the update waits instead of piling more up
_QUEUED_BUCKETS = 2
HF_FORMAT = "hf"
# the export directory, next to the step's checkpoint
ENGINE_WEIGHTS_DIRNAME = "weights"
_SAFETENSORS_INDEX = "model.safetensors.index.json"


@dataclass(frozen=True)
class WeightsExport:
    """One rank's share of a weights export, or the whole export once merged: ``files`` maps each tensor (in the
    ``hf`` format) or each written artifact (in a protocol's format) to its file."""

    state: Literal["writing", "saved", "failed"]
    files: dict[str, str]
    error: str | None
    format: str = HF_FORMAT

    @classmethod
    def merge(cls, shares: Sequence[WeightsExport]) -> WeightsExport:
        (export_format,) = {share.format for share in shares}
        # a failed rank does not stop the others; the export stays writing until every rank settles
        if any(share.state == "writing" for share in shares):
            return cls(state="writing", files={}, error=None, format=export_format)
        if errors := [share.error for share in shares if share.state == "failed"]:
            return cls(state="failed", files={}, error="; ".join(sorted(set(errors))), format=export_format)
        return cls(
            state="saved",
            files={name: file for share in shares for name, file in share.files.items()},
            error=None,
            format=export_format,
        )


class EngineWeightsWriter(ABC):
    """One trainer rank's share of an engine weights export. Created on every rank of the exporting cell for one
    update, fed that update's buckets if it consumes them, closed on every rank when the update ends, then polled
    (without collectives) until it settles."""

    # whether add() needs the converted buckets on this rank even when the rank sends none
    consumes_buckets: ClassVar[bool]
    path: Path

    @abstractmethod
    def add(self, index: int, bucket: Sequence[tuple[str, torch.Tensor]]) -> None: ...

    @abstractmethod
    def close(self, *, failed: BaseException | None = None) -> None:
        """The update ended; ``failed``: it stopped part way, so the export must fail instead of looking complete."""

    @abstractmethod
    def poll(self, *, wait: bool) -> WeightsExport: ...


class WeightsExportWriter(EngineWeightsWriter):
    """One rank's share of an ``hf`` export, disjoint from the others' without any communication: with
    ``split_by_index`` every rank yields every bucket (a full gather) and bucket ``i`` is written by rank
    ``i % world_size``; without it each tensor is yielded on one rank only (a spread placement), which writes all of its
    own buckets."""

    consumes_buckets = True

    def __init__(self, path: str | Path, *, rank: int, world_size: int, split_by_index: bool = True) -> None:
        self.path = Path(path)
        self._rank = rank
        self._world_size = world_size
        self._split_by_index = split_by_index
        self._queue: queue.Queue[list[tuple[str, torch.Tensor]] | None] = queue.Queue(maxsize=_QUEUED_BUCKETS)
        self._files: dict[str, str] = {}
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="weights-export", daemon=True)
        self._thread.start()

    def add(self, index: int, bucket: Sequence[tuple[str, torch.Tensor]]) -> None:
        if (self._split_by_index and index % self._world_size != self._rank) or self._error is not None:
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


def hf_export_refusal(placement: WeightUpdatePlacement, *, yields_rank_local_experts: bool) -> str | None:
    """Why the update's own buckets cannot form an ``hf`` export, or None: every rank must hold every bucket, or every
    tensor must be yielded on exactly one rank."""
    if placement.spread_across_replicas:
        return None
    if not placement.is_full_gather:
        return (
            f"an hf engine weights export needs every rank to hold every bucket, or each tensor yielded on one rank "
            f"only (spread_across_replicas); the weight transfer gathers only {placement}"
        )
    if yields_rank_local_experts:
        return "the weight transfer streams each rank's own experts, so the ranks hold different buckets"
    return None


def validate_engine_weights_export_args(args: Namespace) -> None:
    """The checks --save-engine-weights-interval / --save-engine-weights-format can make from the flags alone; the
    ``hf`` placement check needs the resolved weight iterator, so the weight updater makes it when it is built."""
    interval = args.save_engine_weights_interval
    if interval is None:
        return
    if interval <= 0:
        raise ValueError(f"--save-engine-weights-interval must be positive, got {interval}.")
    if args.save_interval is None or interval % args.save_interval != 0:
        raise ValueError(
            f"--save-engine-weights-interval {interval} must be a multiple of --save-interval {args.save_interval}: "
            "the engine weights are a part of a checkpoint step."
        )
    if interval % args.update_weights_interval != 0:
        raise ValueError(
            f"--save-engine-weights-interval {interval} must be a multiple of --update-weights-interval "
            f"{args.update_weights_interval}: the export writes the weights a weight update sends."
        )
    if args.custom_checkpointer_path is None and args.train_backend != "megatron":
        raise ValueError(
            "--save-engine-weights-interval with the default checkpointer writes into iter_N/weights, Megatron's "
            f"step layout; --train-backend {args.train_backend} keeps its steps elsewhere."
        )
    if args.custom_checkpointer_path is None and args.megatron_config is not None:
        raise ValueError(
            "--save-engine-weights-interval with the default checkpointer writes into iter_N/weights; "
            "--megatron-config trainers save under <save>/trainers/<trainer_id>."
        )
    if args.hf_checkpoint is None or not os.path.isdir(args.hf_checkpoint):
        raise ValueError(
            "--save-engine-weights-interval copies the config and tokenizer files of --hf-checkpoint next to the "
            f"exported weights, so --hf-checkpoint must be a local directory, got {args.hf_checkpoint!r}."
        )
    if is_lora_enabled(args):
        raise ValueError(
            "--save-engine-weights-interval does not support LoRA: the export would hold the base weights without "
            "the adapter."
        )
    # --load-debug-rollout-data sets --debug-train-only only after this check
    for flag, enabled in [
        ("--debug-train-only", args.debug_train_only),
        ("--load-debug-rollout-data", args.load_debug_rollout_data is not None),
        ("--debug-rollout-only", args.debug_rollout_only),
        ("--debug-skip-weight-update", args.debug_skip_weight_update),
    ]:
        if enabled:
            raise ValueError(f"--save-engine-weights-interval writes during weight updates; {flag} runs none.")
    formats = get_weight_transfer_protocol_class(args).engine_weights_formats
    if args.save_engine_weights_format not in (HF_FORMAT, *formats):
        raise ValueError(
            f"--save-engine-weights-format {args.save_engine_weights_format!r}: "
            f"{args.update_weight_transfer_mode!r} weight transfer writes {[HF_FORMAT, *formats]}."
        )


def prepare_engine_weights_dir(weights_dir: Path, *, hf_checkpoint: str) -> None:
    """Copy the HF config and tokenizer so an engine can start from the directory; the exported weights keep the
    checkpoint's format."""
    weights_dir.mkdir(parents=True)
    copy_hf_metadata_files(hf_checkpoint, weights_dir)


def finish_engine_weights_export(weights_dir: Path, export: WeightsExport | None) -> str | None:
    """Complete a settled export: an ``hf`` export gets its safetensors index. Returns why it failed, or None; a failed
    export's directory is removed."""
    error = "no export ran" if export is None else export.error
    if export is not None and export.state == "saved" and not export.files:
        error = "the export wrote no files"
    elif export is not None and export.state == "saved":
        try:
            if export.format == HF_FORMAT:
                _write_safetensors_index(weights_dir, weight_map=export.files)
        except OSError as index_error:
            error = repr(index_error)
        else:
            error = None
    if error is not None:
        shutil.rmtree(weights_dir, ignore_errors=True)
    return error


def _write_safetensors_index(weights_dir: Path, *, weight_map: dict[str, str]) -> None:
    total_size = sum((weights_dir / file).stat().st_size for file in set(weight_map.values()))
    index = {"metadata": {"total_size": total_size}, "weight_map": dict(sorted(weight_map.items()))}
    atomic_write_text(weights_dir / _SAFETENSORS_INDEX, json.dumps(index, indent=2))
