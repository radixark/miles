"""CUDA-only owner-local GPU delta publication with in-place SGLang activation.

Ordinary layers are consumed by their PP-local owners after TP reconstruction.
ETP1 routed experts are consumed by their exporter owners before the usual gather.
ETP>1 uses the direct exporter's gathered tensors, with one sender per PP stage.
Ready owner batches compress during export. Owner-wide finalization optionally
adds GPU Zstd, then packs the final payload for one D2H transfer.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from miles_gpu_delta.trainer import client as gpu_delta_client
from miles_gpu_delta.trainer import metrics as gpu_delta_metrics
from miles_gpu_delta.trainer import session as gpu_delta_session
from miles_gpu_delta.trainer.weights_export import GPU_DELTA_FORMAT, GpuDeltaWeightsWriter
from miles_gpu_delta.utils import encoder as gpu_delta_encoder
from miles_gpu_delta.utils import publication as gpu_delta_publication
from miles_gpu_delta.utils.admission import validate_gpu_delta_args
from miles_gpu_delta.utils.memory import PinnedHostSlab

from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.protocols.utils.data_replica import get_data_replica_rank_and_size
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.backends.training_utils.weight_update.session import set_weight_version
from miles.utils import async_utils
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.function_registry import load_function
from miles.utils.test_utils.fault_injector.controller import reach_fault_hook
from miles.utils.test_utils.fault_injector.models import FaultHookName

logger = logging.getLogger(__name__)

_SAFETENSORS_DTYPE_BY_TORCH_DTYPE = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
    torch.complex64: "C64",
    **{
        getattr(
            torch, torch_dtype_name
        ): safetensors_dtype  # config-access-exempt: attribute selected at runtime from torch_dtype_name
        for torch_dtype_name, safetensors_dtype in (
            ("float8_e4m3fn", "F8_E4M3"),
            ("float8_e8m0fnu", "F8_E8M0"),
            ("float8_e4m3fnuz", "F8_E4M3FNUZ"),
            ("float8_e5m2", "F8_E5M2"),
            ("float8_e5m2fnuz", "F8_E5M2FNUZ"),
            ("uint64", "U64"),
            ("uint32", "U32"),
            ("uint16", "U16"),
        )
        if hasattr(
            torch, torch_dtype_name
        )  # config-access-exempt: attribute selected at runtime from torch_dtype_name
    },
}


def _safetensors_dtype(dtype: torch.dtype) -> str:
    try:
        return _SAFETENSORS_DTYPE_BY_TORCH_DTYPE[dtype]
    except KeyError as exc:
        raise ValueError(f"Unsupported safetensors dtype {dtype!r}") from exc


_PLAIN_FLOAT_DTYPE_BY_SAFETENSORS_DTYPE = {
    _safetensors_dtype(dtype): dtype for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16)
}


def _canonical_nbytes(spec) -> int:
    return math.prod(spec["shape"]) * gpu_delta_publication.DTYPE_BYTES[spec["dtype"]]


def _allocate_snapshot_slab(ordered_names, sizes, device_index, pin: bool = True):
    """Sub-allocate 16-byte-aligned views for ``ordered_names`` inside one exact ``PinnedHostSlab``."""
    offsets = []
    total = 0
    for name in ordered_names:
        nbytes = sizes[name]
        if nbytes:
            offset = (total + 15) // 16 * 16
            total = offset + nbytes
        else:
            offset = total
        offsets.append((name, offset, nbytes))
    slab = PinnedHostSlab(total, device_index=device_index, pin=pin)
    views = {name: slab.tensor[offset : offset + nbytes] for name, offset, nbytes in offsets}
    return slab, views


class _CheckpointBase:
    """Each canonical tensor's HF base, read pageably from the checkpoint as a batch asks for it."""

    def __init__(self, checkpoint, plan, locations=None):
        self._read = gpu_delta_publication.make_checkpoint_reader(checkpoint, locations=locations)
        self._plan = plan

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._read.close()
        return False

    def __getitem__(self, name):
        original = gpu_delta_publication.read_canonical_tensor(self._read, name, self._plan[name])
        return torch.from_numpy(original)


class UpdateWeightFromGpuDelta(WeightTransferProtocol):
    """Publish owner-local GPU deltas and commit baselines after activation."""

    use_weight_update_session = False
    # Each owner encodes the tensors it holds: experts stay on their ranks and the gathered tensors are divided among
    # their data replicas, so no rank gathers or encodes the whole model.
    required_placement = WeightUpdatePlacement(gather_pp=False, gather_ep=False, spread_across_replicas=True)
    # A receiver that fails mid-activation is marked errored and replaced; the others still commit.
    supports_partial_target = True
    # The receivers' base is the GPU tensors patched in place, which a new sender's stream does not know.
    supports_sender_failover = False
    engine_weights_formats = (GPU_DELTA_FORMAT,)

    @classmethod
    def validate_args(cls, args):
        validate_gpu_delta_args(args)

    def __init__(self, args):
        self._encoder_pool = None
        self._raw_pool = None
        super().__init__(args)
        self._update_codec = gpu_delta_publication.configured_codec()
        self._initial_sync_codec = gpu_delta_publication.configured_codec(initial_sync=True)
        self._frame_bytes = gpu_delta_publication.configured_frame_bytes()
        # Trainer-only (--train-env-vars) values never reach driver admission; reject them before baseline capture.
        gpu_delta_publication.configured_skip_payload_hash()
        configured_keep_hf_base = gpu_delta_publication.configured_keep_hf_base()
        args_dict = vars(args)
        wants_delta_exports = args_dict.get("save_engine_weights_format") == GPU_DELTA_FORMAT and bool(
            args_dict.get("save_engine_weights_interval")
        )
        self._keep_hf_base = wants_delta_exports if configured_keep_hf_base is None else configured_keep_hf_base
        self._inplace_snapshot = gpu_delta_publication.configured_inplace_snapshot()
        if self._inplace_snapshot and self._keep_hf_base:
            raise ValueError("GPU_DELTA_INPLACE_SNAPSHOT=1 requires GPU_DELTA_KEEP_HF_BASE=0")
        self._checkpoint_locations = None
        if (
            configured_keep_hf_base is False
            and wants_delta_exports
            and (not dist.is_initialized() or dist.get_rank() == 0)
        ):
            logger.warning(
                "[gpu delta] GPU_DELTA_KEEP_HF_BASE=0 with --save-engine-weights-format %s re-reads --hf-checkpoint "
                "on every export; keep GPU_DELTA_KEEP_HF_BASE=auto or 1 if host RAM permits",
                GPU_DELTA_FORMAT,
            )
        self.codec = self._initial_sync_codec
        self._snapshot = {}
        self._snapshot_slab = None
        self._next_snapshot = {}
        self._next_snapshot_slab = None
        self._hf_snapshot = None
        self._hf_snapshot_slab = None
        self._owned_names = []
        self._source_step = None
        self._snapshot_step = None
        self._target_step = None
        self._recovery_step = None
        self._recovery_payload = self._recovery_publication = None
        self._committed_incarnations = {}
        self._raw_names = self._gpu_batch_names = ()
        self._batch_by_name = {}
        self._plan = {}
        self._kimi_k3_linear_num_heads = None
        self._capturing = False
        self._baseline_captured = False
        self._base_stream_id = None
        self._publication_version = 0
        self._reserved_version = 0
        self._reserved_step = None
        self._uncommitted = False
        self._staging_stream = None
        self._inplace_d2h_stream = None
        self._gpu_encoder = None
        self._gpu_encoders = {}
        self._cached_catalog = None
        self._catalog_cached = False
        self._direct_gpu = {}
        self._ephemeral_staging = {}
        self._ephemeral_staging_bytes = 0
        self._reset_sync()
        self._post_write_hook = None
        if args.custom_update_weight_post_write_path:
            self._post_write_hook = load_function(args.custom_update_weight_post_write_path)

    def close(self):
        """Drain worker pools and CUDA streams, then release owned host slabs immediately."""
        for pool in (self._encoder_pool, self._raw_pool):
            if pool is not None:
                pool.shutdown(wait=True)
        self._encoder_pool = self._raw_pool = None
        if self._staging_stream is not None:
            self._staging_stream.synchronize()
        if self._streaming_publisher is not None:
            self._streaming_publisher.abort()
            self._streaming_publisher = None
        for encoder in self._gpu_encoders.values():
            encoder.clear_host_slab()
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        self._streaming_publisher = None
        self._encoding_jobs = []
        self._direct_gpu.clear()
        self._snapshot = {}
        self._next_snapshot = {}
        self._hf_snapshot = None
        self._recovery_payload = None
        for slab in (self._snapshot_slab, self._next_snapshot_slab, self._hf_snapshot_slab):
            if slab is not None:
                slab.close()
        self._snapshot_slab = self._next_snapshot_slab = self._hf_snapshot_slab = None

    def __del__(self):
        for pool in (self._encoder_pool, self._raw_pool):
            if pool is not None:
                pool.shutdown(wait=False)

    def _reset_sync(self):
        """Reset update-local work; retain the stream, pools, snapshots and checkpoint cache."""
        self._error, self._seen = None, set()
        self._encode_wall_s = 0.0
        self._encoded_transfer_bytes = dict.fromkeys(
            ("baseline_h2d_bytes", "current_h2d_bytes", "baseline_d2h_bytes", "encoded_d2h_bytes"), 0
        )
        self._encoding_tail_wait_s = self._recovery_encode_s = 0.0
        self._export_staging_wait_s = self._bulk_encode_s = 0.0
        self._raw_tail_wait_s = self._raw_cpu_write_s = 0.0
        self._gpu_batch_count = 0
        self._host_tail_bytes = 0
        self._writer = None
        self._streaming_publisher = None
        self._encoding_jobs = []
        self._encoding_started = None
        self._direct_gpu.clear()
        self._direct_gpu_bytes = 0
        self._ephemeral_staging.clear()
        self._ephemeral_staging_bytes = 0
        self._batch_remaining = [len(names) for names in self._gpu_batch_names]

    def connect(
        self,
        rollout_engines,
        engine_gpu_counts,
        engine_gpu_offsets,
        engine_cell_ids,
        parallel_state,
        placement,
        selector,
    ):
        self.rollout_engines = rollout_engines
        self._engine_cell_ids = tuple(engine_cell_ids)
        self.cell_updaters_of_cell_id = create_rollout_cell_updaters(self.args, rollout_engines, engine_cell_ids)
        engine_ids = tuple(f"engine-{offset:05d}" for offset in engine_gpu_offsets)
        self.group_name = "miles-gpu-delta"
        self.initialize_export(parallel_state, placement)
        descriptions = _on_root(lambda: self._describe(engine_ids))
        active = [i for i, description in enumerate(descriptions) if description is not None]
        self.rollout_engines = [self.rollout_engines[i] for i in active]
        self._engine_cell_ids = tuple(self._engine_cell_ids[i] for i in active)
        self._receivers = gpu_delta_session.engine_identities([descriptions[i] for i in active])
        incarnations = self._incarnations()
        self._committed_incarnations = {
            engine_id: incarnations[engine_id]
            for engine_id, i in zip(self._receivers.engine_ids, active, strict=True)
            if descriptions[i]["participants"][0]["version"] != 0
        }

    def initialize_export(self, parallel_state, placement):
        """Initialize producer ownership, the canonical plan and the recovery encoder before any receiver contact."""
        if placement.spread_across_replicas:
            # every rank takes the share of the gathered tensors the iterator gives it
            self.is_sender = True
        else:
            # The gathered tensors are identical across a data replica set whether or not the experts are gathered.
            replica_rank, _ = get_data_replica_rank_and_size(
                parallel_state, dataclasses.replace(placement, gather_ep=True)
            )
            self.is_sender = replica_rank == 0
        # a rank that does not send the gathered tensors still owns the experts only it holds
        self._owns_local_experts = not placement.gather_ep
        with _collective_phase("canonical plan"):
            self.get_export_plan()
        # Recovery, checkpoint and eval payloads always use the initial-sync codec.
        self._encoder(self._initial_sync_codec)

    def _incarnations(self):
        return {
            engine_id: tuple(sorted(participants, key=lambda identity: identity["rank_id"]))
            for engine_id, participants in zip(self._receivers.engine_ids, self._receivers.participants, strict=True)
        }

    def get_export_plan(self):
        if not self._plan:
            plan = gpu_delta_publication.read_checkpoint_plan(self.args.hf_checkpoint)
            self._plan = {spec["name"]: spec for spec in plan}
            self._plan_digest = gpu_delta_publication.checkpoint_plan_digest(self.args.hf_checkpoint, plan)
            config = json.loads((Path(self.args.hf_checkpoint) / "config.json").read_text())
            if (config.get("architectures") or [None])[0] in (
                "KimiK3ForConditionalGeneration",
                "KimiK31ForConditionalGeneration",
            ):
                linear_cfg = (config.get("text_config") or {}).get("linear_attn_config") or {}
                num_heads = linear_cfg.get("num_heads")
                self._kimi_k3_linear_num_heads = int(num_heads) if num_heads is not None else None
        return self._plan

    def _encoder(self, codec):
        """Create each codec's encoder once; every rank caches it only after collective admission."""
        if codec not in self._gpu_encoders:
            with _collective_phase("nvCOMP producer admission"):
                device = torch.device("cuda", torch.cuda.current_device())
                encoder = gpu_delta_encoder.GpuBatchEncoder(device, frame_bytes=self._frame_bytes, codec=codec)
            self._gpu_encoders[codec] = encoder
        return self._gpu_encoders[codec]

    def _describe(self, engine_ids):
        futures = [
            self.cell_updaters_of_cell_id[cell_id].submit_client_call(
                "_make_request", **gpu_delta_client.info_request(engine_id)
            )
            for engine_id, cell_id in zip(engine_ids, self._engine_cell_ids, strict=True)
        ]
        descriptions = []
        for engine_id, cell_id, future in zip(engine_ids, self._engine_cell_ids, futures, strict=True):
            description = future.result()
            if description is not None:
                participants = [row["identity"] for row in description["participants"]]
                try:
                    point = gpu_delta_session.committed_endpoint(description, participants, self._plan_digest)
                    # A retained receiver can continue from the saved point; fresh engines take HF-relative recovery.
                    if point not in {(None, 0), (self._base_stream_id, self._publication_version)}:
                        raise RuntimeError(
                            f"GPU-delta receiver {engine_id} must be at the immutable HF base or committed point "
                            f"{(self._base_stream_id, self._publication_version)}, got {point}; replacement required"
                        )
                except RuntimeError as error:
                    self.cell_updaters_of_cell_id[cell_id].mark_errored(error)
                    description = None
            descriptions.append(description)
        return descriptions

    def begin_sync(self, weight_version, iter_buckets):
        if self._uncommitted:
            raise RuntimeError("Previous GPU delta did not commit; automatic replay is forbidden")
        self._reset_sync()
        # weight_version changes with every optimizer step, so it alone names the weights this update sends
        self._source_step = weight_version
        initial_sync = self._publication_version == 0
        if not self._baseline_captured:
            self._capture_baseline(iter_buckets)
            # A resumed trainer can differ from the immutable HF base. Publish
            # its actual bytes before generation, even for direct protocol callers.
            self._seen.clear()
        if initial_sync:
            self._declare_receiver_baseline()
        # The first receiver publication uses the initial codec even when a
        # checkpoint or eval snapshot already captured the immutable HF prior.
        # Cache setup precedes timed publication/export and is never per bucket.
        self.codec = self._initial_sync_codec if initial_sync else self._update_codec
        self._gpu_encoder = self._encoder(self.codec)
        self._uncommitted = True
        self._target_version = self._reserve_version(self._source_step)
        self._started = time.monotonic()
        self._version_dir = self._stream_dir / f"weight_v{self._target_version:06d}"
        try:
            if self._staging_stream is None:
                self._staging_stream = torch.cuda.Stream(device=torch.cuda.current_device())
            if self._inplace_snapshot and self._inplace_d2h_stream is None:
                self._inplace_d2h_stream = torch.cuda.Stream(device=torch.cuda.current_device())
            self._writer = gpu_delta_publication.PublicationWriter(
                self._version_dir,
                stream_id=self._stream_id,
                publication_id=f"{self._stream_id}:{self._target_version}",
                base_stream_id=self._base_stream_id,
                base_version=self._publication_version,
                target_version=self._target_version,
                plan_digest=self._plan_digest,
                owner=dist.get_rank(),
                frame_bytes=self._gpu_encoder.frame_bytes,
                codec=self.codec,
            )
            if self._gpu_batch_names and self._encoder_pool is None:
                self._encoder_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-delta-encode")
            if self._gpu_batch_names and isinstance(self._gpu_encoder, gpu_delta_encoder.GpuBatchEncoder):
                self._streaming_publisher = self._gpu_encoder.open_streaming_publisher(self._writer, self._plan)
            if not self._inplace_snapshot:
                self._ensure_next_snapshot()
        except Exception as error:
            self._error = error
        try:
            _collective_check(self._error, "publication setup")
        except Exception:
            if self._streaming_publisher is not None:
                self._streaming_publisher.abort()
                self._streaming_publisher = None
            if self._writer is not None:
                self._writer.close()
            raise
        return True

    def _ordered_snapshot_names(self):
        if self._gpu_batch_names or self._raw_names:
            return [name for batch in self._gpu_batch_names for name in batch] + list(self._raw_names)
        return list(self._snapshot)

    def _ensure_next_snapshot(self, device_index=None):
        """Allocate one contiguous exact-size pinned slab for ``_next_snapshot`` in batch order."""
        if len(self._next_snapshot) == len(self._snapshot):
            return
        ordered = self._ordered_snapshot_names()
        sizes = {name: self._snapshot[name].numel() for name in ordered}
        if device_index is None and torch.cuda.is_available():
            device_index = torch.cuda.current_device()
        self._next_snapshot_slab, self._next_snapshot = _allocate_snapshot_slab(ordered, sizes, device_index, pin=True)

    def _capture_buckets(self, iter_buckets):
        """Read the HF prior of every tensor this rank owns into one contiguous pinned slab."""
        self._capturing = True
        self._owned_names = []
        try:
            with ExitStack() as cleanup:
                try:
                    self._read_baseline = gpu_delta_publication.make_checkpoint_reader(self.args.hf_checkpoint)
                    self._checkpoint_locations = getattr(self._read_baseline, "_locations", None)
                    cleanup.callback(self._read_baseline.close)
                except Exception as error:
                    # Finish the export collectives even if this owner's local setup failed.
                    self.record_export_error(error)
                for bucket in iter_buckets(materialize=self.is_sender):
                    if self.is_sender or self._owns_local_experts:
                        self.send_bucket(bucket)
                if self._error is not None:
                    raise self._error
                self._prepare_gpu_schedule(self._owned_names)
                ordered = self._ordered_snapshot_names()
                sizes = {name: _canonical_nbytes(self._plan[name]) for name in ordered}
                dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else None
                slab, views = _allocate_snapshot_slab(ordered, sizes, dev_idx, pin=True)
                try:
                    for name in ordered:
                        original = gpu_delta_publication.read_canonical_tensor(
                            self._read_baseline, name, self._plan[name]
                        )
                        view = views[name]
                        if original.nbytes != view.numel():
                            raise ValueError(f"Canonical tensor byte count differs for {name}")
                        if view.numel():
                            np.copyto(view.numpy(), original)
                except Exception:
                    slab.close()
                    raise
                self._snapshot_slab = slab
                self._snapshot = views
        finally:
            self._capturing = False
            self._read_baseline = None

    def _capture_baseline(self, iter_buckets):
        with _collective_phase("baseline capture"):
            self._capture_buckets(iter_buckets)
        inventory = _gather_all(list(self._snapshot))
        names = [name for shard in inventory for name in shard]
        if len(set(names)) != len(names) or set(names) != set(self._plan):
            if self._snapshot_slab is not None:
                self._snapshot_slab.close()
                self._snapshot_slab = None
            self._snapshot = {}
            missing = sorted(set(self._plan) - set(names))
            extra = sorted(set(names) - set(self._plan))
            duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
            raise RuntimeError(
                f"GPU-delta mutable inventory/ownership mismatch: missing={missing}, extra={extra}, duplicates={duplicates}"
            )
        self._stream_id = _on_root(lambda: uuid.uuid4().hex)
        self._stream_dir = Path(self.args.update_weight_disk_dir) / self._stream_id
        # Rolling and immutable snapshots share the startup slab until the first commit.
        # When retained (GPU_DELTA_KEEP_HF_BASE=1, or auto with gpu-delta exports), commit 1
        # unpins this slab in place instead of recycling it; otherwise commit 1 recycles it and
        # rare HF-relative exports read from --hf-checkpoint via _CheckpointBase.
        self._hf_snapshot = self._snapshot if self._keep_hf_base else None
        self._hf_snapshot_slab = self._snapshot_slab if self._keep_hf_base else None
        self._baseline_captured = True
        if dist.get_rank() == 0:
            logger.info(
                "[gpu delta] captured canonical baseline tensors=%d stream=%s",
                len(names),
                self._stream_id,
            )

    def _reserve_version(self, source_step):
        # Never hand a different snapshot an already published coordinate.
        if self._reserved_step != source_step:
            self._reserved_version += 1
            self._reserved_step = source_step
        return self._reserved_version

    def _declare_receiver_baseline(self):
        # Fresh-launch receivers start on the immutable HF prior. Wait for every engine's
        # scheduler/tokenizer acknowledgement before rollout; an ambiguous
        # partial acknowledgement must not be automatically retried.
        self._uncommitted = True
        _on_root(lambda: set_weight_version(list(self.cell_updaters_of_cell_id.values()), 0), broadcast_value=False)
        self._uncommitted = False
        self._committed_incarnations = self._incarnations()

    def _is_narrowed_kimi_k3_a_log(self, name, tensor, spec):
        return (
            self._kimi_k3_linear_num_heads is not None
            and name.endswith(".self_attn.A_log")
            and len(spec["shape"]) == 1
            and list(tensor.shape) == [self._kimi_k3_linear_num_heads]
            and spec["shape"][0] > self._kimi_k3_linear_num_heads
            and spec["dtype"] in _PLAIN_FLOAT_DTYPE_BY_SAFETENSORS_DTYPE
        )

    def _match_layout(self, name, tensor):
        spec = self._plan[name]
        if spec.get("format") == "fp8-block128-ue8m0" and name.endswith(".weight_scale_inv"):
            if tensor.dtype == torch.int32:
                # DeepGEMM expands each block to 128 rows and packs four exponents per word.
                rows, cols = spec["shape"]
                m, _ = self._plan[name.removesuffix("_scale_inv")]["shape"]
                if tensor.shape != (m, (cols + 3) // 4) or (m + 127) // 128 != rows:
                    raise ValueError(f"Invalid packed block128 scale shape for {name!r}")
                tensor = tensor[::128].clone(memory_format=torch.contiguous_format).view(torch.uint8)[:, :cols]
            elif tensor.dtype == torch.float32:
                # Preserve invalid scales as UE8M0 NaN for the raw writer to reject after the existing D2H fence.
                bits = tensor.view(torch.int32)
                exponent = bits >> 23
                exact = ((bits & 0x7FFFFF) == 0) & (exponent > 0) & (exponent < 255)
                tensor = torch.where(exact | (bits == 0x00400000), exponent, 255).to(torch.uint8)
        if list(tensor.shape) != spec["shape"] and not self._is_narrowed_kimi_k3_a_log(name, tensor, spec):
            raise ValueError(f"Exporter/checkpoint canonical shape differs for {name!r}")
        target_dtype = spec["dtype"]
        emitted = _safetensors_dtype(tensor.dtype)
        if emitted == target_dtype:
            return tensor
        if target_dtype == "U8" and emitted == spec.get("checkpoint_dtype") and tensor.element_size() == 1:
            # the plan relabels these 1-byte checkpoint dtypes to U8 without changing a byte
            return tensor.view(torch.uint8)
        if (
            emitted in _PLAIN_FLOAT_DTYPE_BY_SAFETENSORS_DTYPE
            and target_dtype in _PLAIN_FLOAT_DTYPE_BY_SAFETENSORS_DTYPE
        ):
            # Cold inventory capture reads the HF prior and discards the export.
            if self._capturing:
                return tensor
            return tensor.to(_PLAIN_FLOAT_DTYPE_BY_SAFETENSORS_DTYPE[target_dtype])
        raise ValueError(f"Exporter/checkpoint packed dtype differs for {name!r}")

    def record_export_error(self, error):
        self._error = self._error or error

    def _flush_host_copies(self, host_copies):
        if not host_copies:
            return
        # All casts in this bucket were enqueued on the caller stream.
        # One dependency covers the whole batch of copies; no per-tensor event.
        self._staging_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._staging_stream):
            for name, flat, destination in host_copies:
                if self._kimi_k3_linear_num_heads is not None and flat.numel() < destination.numel():
                    # _match_layout permits a shorter export only for Kimi K3 A_log.
                    # This raw vector's unused HF tail can stay entirely on the host.
                    end = flat.numel()
                    baseline = (self._hf_snapshot or {}).get(name, self._snapshot[name])
                    destination[end:].copy_(baseline[end:])
                    self._host_tail_bytes += destination.numel() - end
                    destination = destination[:end]
                destination.copy_(flat, non_blocking=True)
                # Keep each source allocation alive through its D2H read.
                flat.record_stream(self._staging_stream)
        host_copies.clear()

    def send_bucket(self, bucket):
        staged = {}
        host_copies = []
        for name, tensor in bucket:
            if self._error is not None:
                return
            try:
                tensor = self._match_layout(name, tensor)
                if name in self._seen:
                    raise ValueError(f"Duplicate canonical tensor owner for {name!r}")
                self._seen.add(name)
                if self._capturing:
                    self._owned_names.append(name)
                    continue
                if name not in self._snapshot:
                    raise ValueError(f"Canonical ownership changed for {name!r}")
                flat = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
                if self._inplace_snapshot and name in self._batch_by_name:
                    index = self._batch_by_name[name]
                    batch_names = self._gpu_batch_names[index]
                    single_ready = len(batch_names) == 1
                    batch_bytes = sum(self._snapshot[n].numel() for n in batch_names)
                    staging_limit = max(self.args.update_weight_buffer_size, batch_bytes)
                    if not single_ready and (
                        self._direct_gpu_bytes + self._ephemeral_staging_bytes + flat.nbytes > staging_limit
                    ):
                        raise ValueError(
                            f"GPU_DELTA_INPLACE_SNAPSHOT=1 incomplete staging exceeded {staging_limit} bytes "
                            f"at {name!r}; export tensors grouped by encoder batch"
                        )
                    if flat.device.type == "cuda" and (
                        single_ready or self._direct_gpu_bytes + flat.nbytes <= self.args.update_weight_buffer_size
                    ):
                        self._direct_gpu[name] = flat
                        self._direct_gpu_bytes += flat.nbytes
                    else:
                        dst = torch.empty(
                            self._snapshot[name].numel(), dtype=torch.uint8, device="cpu", pin_memory=True
                        )
                        self._ephemeral_staging[name] = dst
                        self._ephemeral_staging_bytes += dst.nbytes
                        host_copies.append((name, flat, dst))
                    staged[name] = flat
                    if all(n in self._direct_gpu or n in self._ephemeral_staging for n in batch_names):
                        # Enqueue completed batches immediately so their staging bytes are released
                        # before subsequent tensors in the same bucket are charged against the limit.
                        self._flush_host_copies(host_copies)
                        self._enqueue_ready_batches(staged)
                        staged.clear()
                else:
                    if name not in self._next_snapshot:
                        if self._inplace_snapshot:
                            self._next_snapshot[name] = torch.empty(
                                self._snapshot[name].numel(), dtype=torch.uint8, device="cpu", pin_memory=True
                            )
                        else:
                            dev_idx = flat.device.index if flat.device.type == "cuda" else None
                            self._ensure_next_snapshot(device_index=dev_idx)
                    host_copies.append((name, flat, self._next_snapshot[name]))
                    staged[name] = flat
            except Exception as error:
                self._error = error
                return
        if staged or host_copies:
            try:
                self._flush_host_copies(host_copies)
                if staged:
                    self._enqueue_ready_batches(staged)
            except Exception as error:
                self._error = error

    def _enqueue_ready_batches(self, current_tensors):
        if not self._batch_by_name:
            return
        if not self._inplace_snapshot:
            worker_busy = bool(self._encoding_jobs) and not self._encoding_jobs[-1][1].done()
            if worker_busy:
                self._direct_gpu.clear()
                self._direct_gpu_bytes = 0
            else:
                limit = self.args.update_weight_buffer_size
                for name, flat in current_tensors.items():
                    if name in self._batch_by_name and flat.device.type == "cuda":
                        if self._direct_gpu_bytes + flat.nbytes <= limit and name not in self._direct_gpu:
                            self._direct_gpu[name] = flat
                            self._direct_gpu_bytes += flat.nbytes
        complete = []
        for name in current_tensors:
            index = self._batch_by_name.get(name)
            if index is not None:
                self._batch_remaining[index] -= 1
                if self._batch_remaining[index] == 0:
                    complete.append(index)
        if complete:
            if not self._encoding_jobs:
                self._encoding_started = time.monotonic()
            staging_ready = None
            export_ready = None
            for index in complete:
                batch_names = self._gpu_batch_names[index]
                if self._inplace_snapshot:
                    # Bound queued GPU/ephemeral batches to at most 2 in-flight jobs so
                    # neither GPU HBM nor temporary host staging grows unboundedly.
                    if len(self._encoding_jobs) >= 2 and not self._encoding_jobs[-2][1].done():
                        futures_wait([self._encoding_jobs[-2][1]])
                    tensors = []
                    all_cuda_direct = True
                    any_cuda_direct = False
                    for name in batch_names:
                        direct_tensor = self._direct_gpu.pop(name, None)
                        if direct_tensor is not None:
                            self._direct_gpu_bytes -= direct_tensor.nbytes
                            current = direct_tensor
                            any_cuda_direct = True
                        else:
                            current = self._ephemeral_staging.pop(name)
                            self._ephemeral_staging_bytes -= current.nbytes
                            all_cuda_direct = False
                        tensors.append((self._snapshot[name], current))
                    if not all_cuda_direct and any_cuda_direct:
                        self._staging_stream.wait_stream(torch.cuda.current_stream())
                        staging_ready = None
                else:
                    # Only the idle worker may retain current-bucket GPU inputs.
                    # Queued/earlier buckets use pinned snapshots, bounding live
                    # exporter storage to one batch without blocking export.
                    idle = not self._encoding_jobs or self._encoding_jobs[-1][1].done()
                    if not idle:
                        self._direct_gpu.clear()
                        self._direct_gpu_bytes = 0
                    tensors = []
                    all_cuda_direct = idle
                    for name in batch_names:
                        if idle:
                            direct_tensor = self._direct_gpu.pop(name, None)
                            if direct_tensor is not None:
                                self._direct_gpu_bytes -= direct_tensor.nbytes
                                current = direct_tensor
                            else:
                                current = current_tensors.get(name, self._next_snapshot[name])
                                if current.device.type != "cuda":
                                    all_cuda_direct = False
                        else:
                            current = self._next_snapshot[name]
                        tensors.append((self._snapshot[name], current))
                if all_cuda_direct:
                    if export_ready is None:
                        export_ready = torch.cuda.Event()
                        export_ready.record(torch.cuda.current_stream())
                    ready = export_ready
                else:
                    if staging_ready is None:
                        staging_ready = torch.cuda.Event()
                        staging_ready.record(self._staging_stream)
                    ready = staging_ready
                job = self._encoder_pool.submit(self._encode_ready_batch, batch_names, tensors, ready)
                self._encoding_jobs.append((batch_names, job))

    def _encode_ready_batch(self, batch_names, tensors, ready):
        # The worker never enters distributed collectives. The stream dependency
        # orders direct GPU reads and queued H2D after export preparation.
        self._gpu_encoder.stream.wait_event(ready)
        encoded = self._gpu_encoder.encode_device(tensors)
        if self._inplace_snapshot:
            self._commit_batch_inplace(tensors)
        if self._streaming_publisher is not None:
            self._streaming_publisher.submit(batch_names, encoded)
            return None
        return encoded

    def _commit_batch_inplace(self, tensors):
        # encode_device synchronizes its metadata event after uploading baselines and
        # running XOR, so old pinned buffers are no longer read by any GPU stream.
        cuda_pairs = [(old, cur) for old, cur in tensors if cur.device.type == "cuda"]
        if cuda_pairs:
            if self._inplace_d2h_stream is None:
                self._inplace_d2h_stream = torch.cuda.Stream(device=cuda_pairs[0][1].device)
            with torch.cuda.stream(self._inplace_d2h_stream):
                for old, cur in cuda_pairs:
                    old.copy_(cur, non_blocking=True)
                    cur.record_stream(self._inplace_d2h_stream)
        for old, cur in tensors:
            if cur.device.type != "cuda":
                old.copy_(cur)

    def _finish_encoding(self):
        """Drain inner batches, optionally wrap with Zstd, then publish final bytes."""
        # This enclosing span overlaps export; the caller's tail wait is separate.
        started = time.monotonic() if self._encoding_started is None else self._encoding_started
        names, encoded = [], []
        raw_job = None
        if self._raw_names and self._raw_pool is None:
            self._raw_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-delta-raw")
        try:
            if self._raw_names:
                raw_job = self._raw_pool.submit(self._write_raw_tensors)
            if self._streaming_publisher is not None:
                for _, job in self._encoding_jobs:
                    job.result()
                    self._gpu_batch_count += 1
                summary = self._streaming_publisher.finish()
                self._streaming_publisher = None
                self._bulk_encode_s = time.monotonic() - started
                self._encode_wall_s += summary.encode_wall_s
                for key in self._encoded_transfer_bytes:
                    self._encoded_transfer_bytes[key] += summary.transfer_bytes[key]
            else:
                for batch_names, job in self._encoding_jobs:
                    result = job.result()
                    names.extend(batch_names)
                    encoded.extend(result)
                    self._gpu_batch_count += 1
                # Learned updates publish immediately, so the pinned slab can be reused on the next step.
                finalized = self._gpu_encoder.finish_device(encoded, reuse_host_slab=True)
                self._bulk_encode_s = time.monotonic() - started
                for result in finalized:
                    metrics = result[4]
                    self._encode_wall_s += metrics["encode_wall_s"]
                    for key in self._encoded_transfer_bytes:
                        self._encoded_transfer_bytes[key] += metrics[key]
                gpu_delta_publication.write_encoded_batch(
                    self._writer,
                    ((name, result, self._plan[name]) for name, result in zip(names, finalized, strict=True)),
                    self._gpu_encoder.take_last_slab(),
                )
            if self._inplace_snapshot and hasattr(self._gpu_encoder, "clear_host_slab"):
                self._gpu_encoder.clear_host_slab()
        finally:
            if raw_job is not None:
                # Always drain the one raw writer before closing payloads or
                # releasing buffer leases, including after GPU encoding fails.
                started = time.monotonic()
                try:
                    raw_job.result()
                finally:
                    self._raw_tail_wait_s += time.monotonic() - started

    def _write_raw_tensors(self):
        started = time.monotonic()
        for name in self._raw_names:
            current = self._next_snapshot[name].numpy()
            spec = self._plan[name]
            if (
                spec.get("format") in ("fp8-block128-ue8m0", "fp8-block32-ue8m0")
                or spec.get("checkpoint_dtype") == "F8_E8M0"
            ) and current.max(initial=0) == 255:
                raise ValueError(f"Exported scale {name!r} is not exact positive finite UE8M0")
            self._writer.add_raw_xor_tensor(name, np.bitwise_xor(self._snapshot[name].numpy(), current), spec)
        self._raw_cpu_write_s = time.monotonic() - started

    def _prepare_gpu_schedule(self, names=None):
        """Partition immutable owner geometry once, before the first update.

        Cache names in baseline callback order rather than lexical order or
        snapshot views: expert callbacks follow ordinary export, and commit
        swaps old/current buffers. Batches become eligible independently.
        """
        limit = self.args.update_weight_buffer_size
        if limit <= 0:
            raise ValueError("GPU delta requires a positive update_weight_buffer_size")
        owned = list(self._snapshot) if names is None else list(names)
        sizes = {
            name: (self._snapshot[name].numel() if name in self._snapshot else _canonical_nbytes(self._plan[name]))
            for name in owned
        }
        raw_names, batches, batch, size = [], [], [], 0
        for name in owned:
            encoding = self._plan[name]["encoding"]
            if encoding == "xor_raw_bytes":
                raw_names.append(name)
                continue
            if encoding != "xor_bytes":
                raise ValueError(f"Unsupported GPU delta encoding for {name!r}: {encoding!r}")
            nbytes = sizes[name]
            if batch and size + nbytes > limit:
                batches.append(tuple(batch))
                batch, size = [], 0
            batch.append(name)
            size += nbytes
        if batch:
            batches.append(tuple(batch))
        self._raw_names, self._gpu_batch_names = tuple(raw_names), tuple(batches)
        self._batch_by_name = {name: index for index, names in enumerate(batches) for name in names}
        self._batch_remaining = [len(names) for names in batches]
        sorted_names = sorted(owned)
        self._owner_canonical_bytes = sum(sizes.values())
        self._owner_raw_bytes = sum(sizes[name] for name in raw_names)
        self._owner_raw_mask = np.fromiter(
            (self._plan[name]["encoding"] == "xor_raw_bytes" for name in sorted_names),
            dtype=bool,
            count=len(sorted_names),
        )

    def after_base_weights(self):
        self._direct_gpu.clear()
        self._direct_gpu_bytes = 0
        started = time.monotonic()
        try:
            # Matrix encoding already runs on ready buckets. This final D2H
            # fence admits raw CPU readers and drains even an incomplete export.
            ready = torch.cuda.Event()
            ready.record(self._staging_stream)
            ready.synchronize()
        except Exception as error:
            self._error = self._error or error
        self._export_staging_wait_s = time.monotonic() - started
        if self._seen != self._snapshot.keys():
            self._error = self._error or ValueError("Exporter omitted original owner tensors")
        if self._error is None:
            started = time.monotonic()
            try:
                self._finish_encoding()
            except Exception as error:
                self._error = error
            self._encoding_tail_wait_s = time.monotonic() - started
        if self._error is not None:
            for _, job in self._encoding_jobs:
                try:
                    job.result()
                except Exception as error:
                    self.record_export_error(error)
            if self._streaming_publisher is not None:
                try:
                    self._streaming_publisher.abort()
                except Exception as error:
                    self.record_export_error(error)
                self._streaming_publisher = None
            try:
                self._gpu_encoder.stream.synchronize()
            except Exception as error:
                self.record_export_error(error)
        self._encoding_jobs.clear()  # Futures own compact inner-codec arenas until the final GPU drain.
        if self._inplace_d2h_stream is not None:
            try:
                self._inplace_d2h_stream.synchronize()
            except Exception as error:
                self.record_export_error(error)
        self._ephemeral_staging.clear()
        self._ephemeral_staging_bytes = 0
        if self._inplace_snapshot:
            _release_host_pin_cache()
        try:
            _collective_check(self._error, "encoding")
        except Exception:
            self._writer.close()
            raise
        self._target_step = self._source_step

    def _active_engine_ids(self):
        return [
            engine_id
            for engine_id, cell_id in zip(self._receivers.engine_ids, self._engine_cell_ids, strict=True)
            if not self.cell_updaters_of_cell_id[cell_id].is_errored
        ]

    def _commit_baseline(self, active=None):
        """Advance the baseline only after receiver activation succeeds."""
        if self._inplace_snapshot:
            for name in self._raw_names:
                self._snapshot[name], self._next_snapshot[name] = self._next_snapshot[name], self._snapshot[name]
        else:
            if self._snapshot is self._hf_snapshot:
                if self._hf_snapshot_slab is not None:
                    # Retained HF base is only needed for rare exports/recovery; unpin in place without copying.
                    self._hf_snapshot_slab.unpin()
                reusable, reusable_slab = {}, None
            else:
                reusable, reusable_slab = self._snapshot, self._snapshot_slab
            self._snapshot, self._next_snapshot = self._next_snapshot, reusable
            self._snapshot_slab, self._next_snapshot_slab = self._next_snapshot_slab, reusable_slab
        if self._publication_version == 0 and self._initial_sync_codec != self._update_codec:
            initial_encoder = self._gpu_encoders.get(self._initial_sync_codec)
            if initial_encoder is not None:
                initial_encoder.clear_host_slab()
        self._snapshot_step = self._source_step
        self._target_step = None
        self._base_stream_id = self._stream_id
        self._publication_version = self._target_version
        self._reserved_step = None
        if self._recovery_step != self._snapshot_step:
            # Step keys repeat after a load_state rollback; keep only the committed target's payload.
            self._recovery_payload = self._recovery_publication = self._recovery_step = None
        if self._inplace_snapshot:
            _release_host_pin_cache()
        if active is None:
            active = _on_root(self._active_engine_ids)
        self._committed_incarnations = {
            engine_id: identity for engine_id, identity in self._incarnations().items() if engine_id in active
        }
        self._uncommitted = False

    def _cache_recovery_payload(self, target, source_step, collective=False):
        """Compress the captured target, committing a snapshot cache only after all owners succeed."""
        if self._recovery_step == source_step:
            return
        # An engine weights export can be retried. On peer failure every rank must
        # retain the prior cache identity. FT activation instead drains HTTP first.
        with _collective_phase("snapshot compression") if collective else nullcontext():
            started = time.monotonic()
            if self._keep_hf_base:
                base_ctx = nullcontext(self._hf_snapshot)
            elif self._snapshot_step is None and self._publication_version == 0 and not self._inplace_snapshot:
                # Before the first commit, _snapshot still holds the pinned startup HF base.
                base_ctx = nullcontext(self._snapshot)
            else:
                base_ctx = _CheckpointBase(self.args.hf_checkpoint, self._plan, locations=self._checkpoint_locations)
            with base_ctx as base:
                payload = gpu_delta_encoder.RecoveryPayload.encode(
                    self._gpu_encoders[self._initial_sync_codec],
                    self._gpu_batch_names,
                    self._raw_names,
                    base,
                    target,
                )
            elapsed = time.monotonic() - started
        self._recovery_payload = payload
        self._recovery_step = source_step
        self._recovery_publication = None
        self._recovery_encode_s = elapsed

    def _publish_recovery(self, directory, target_version):
        """Persist each owner's cached bytes; gather only the manifest records. The caller runs the hook."""
        metadata = dict(
            stream_id=self._stream_id,
            publication_id=_on_root(lambda: uuid.uuid4().hex),
            base_stream_id=None,
            base_version=0,
            target_version=target_version,
            plan_digest=self._plan_digest,
        )

        def write_owner():
            shard = self._recovery_payload.write(
                directory, metadata, dist.get_rank(), self._plan, include_tensors=not self._catalog_cached
            )
            shard["metadata"].update(base_checkpoint=str(self.args.hf_checkpoint))
            return shard

        return self._seal_shards(directory, write_owner, "recovery publication")

    def _after_write(self, directory, readers):
        """Run the post-write hook on every rank once a publication is complete, before any reader."""
        if self._post_write_hook is None:
            return
        with _collective_phase("publication visibility"):
            fn_args = compute_custom_function_config(self.args, self.args.custom_update_weight_post_write_path)
            self._post_write_hook(fn_args, str(directory), list(readers))

    def _recovery_descriptor(self):
        # A repeated model/step can reuse compressed bytes, but fresh receivers
        # must join the current publication sequence before the next delta.
        if self._recovery_publication is None or self._recovery_publication["target_version"] != self._target_version:
            directory = self._stream_dir / f"recovery_v{self._target_version:06d}"
            descriptor = self._publish_recovery(directory, self._target_version)
            self._after_write(directory, self.rollout_engines)
            self._recovery_publication = descriptor
        return self._recovery_publication

    def engine_weights_writer(self, export_dir, format):
        assert format == GPU_DELTA_FORMAT, format
        return GpuDeltaWeightsWriter(self, export_dir)

    def publish_committed_weights(self, directory):
        """Write the committed weights into ``directory`` as one publication against the anchor, which an engine
        started from --hf-checkpoint applies; the same bytes a replacement engine's recovery uses."""
        if self._uncommitted:
            raise RuntimeError("Cannot export GPU-delta weights during incomplete activation")
        # the updater closes the writer only after finalize committed this update
        assert self._snapshot_step is not None, "no committed GPU-delta update to export"
        self._cache_recovery_payload(self._snapshot, self._snapshot_step, collective=True)
        descriptor = self._publish_recovery(directory, self._publication_version)
        _on_root(lambda: gpu_delta_publication.write_checkpoint_ready(directory, descriptor), broadcast_value=False)
        # No rollout engine reads it, so the hook gets no readers.
        self._after_write(directory, ())

    def _activate_subset(self, publication, engine_ids, weight_version, pause_mode=None):
        selected = set(engine_ids)
        indices = [
            i
            for i, (engine_id, cell_id) in enumerate(
                zip(self._receivers.engine_ids, self._engine_cell_ids, strict=True)
            )
            if engine_id in selected and not self.cell_updaters_of_cell_id[cell_id].is_errored
        ]
        identities = gpu_delta_session.EngineIdentities(
            tuple(self._receivers.participants[i] for i in indices),
            tuple(self._receivers.engine_ids[i] for i in indices),
        )
        return gpu_delta_session.activate_publication(
            [self.rollout_engines[i] for i in indices],
            identities,
            publication,
            weight_version=str(weight_version),
            fault_tolerant="weight_update" in self.args.ft_components,
            request_timeout=self.args.update_weight_engine_request_timeout,
            pause_mode=pause_mode,
        )

    def _record_activation_failures(self, result):
        if not result["failed_engines"]:
            return
        cells = dict(zip(self._receivers.engine_ids, self._engine_cell_ids, strict=True))
        for engine_id, message in result["failed_engines"].items():
            self.cell_updaters_of_cell_id[cells[engine_id]].mark_errored(RuntimeError(message))

    async def _update_restarted_engines(self, publication, engine_ids, weight_version):
        started = time.monotonic()
        result = await self._activate_subset(publication, engine_ids, weight_version)
        self._record_activation_failures(result)
        logger.info(
            "[gpu delta recovery] %s",
            gpu_delta_publication.canonical_json(
                {
                    "base_version": 0,
                    "target_version": self._target_version,
                    "engine_ids": result["succeeded_engine_ids"],
                    "resumed_receipts": result["resumed_receipts"],
                }
            ).decode(),
        )
        return {"perf/gpu_delta/recovery_load_s": time.monotonic() - started}

    def _publish(self):
        """Seal owner payloads independently of receiver activation."""

        def finish_owner():
            seal_started = time.monotonic()
            shard = self._writer.finish_shard(include_tensors=not self._catalog_cached)
            columns = shard["columns"]
            raw_bytes = columns["tensors.payload_nbytes"][self._owner_raw_mask]
            shard["producer_metrics"] = {
                "owner_rank": dist.get_rank(),
                "codec": self.codec,
                "tensor_count": len(self._snapshot),
                "canonical_bytes": self._owner_canonical_bytes,
                "changed_bytes": int(columns["tensors.changed_bytes"].sum()),
                "raw_tensor_count": raw_bytes.size,
                "raw_changed_tensors": int(np.count_nonzero(raw_bytes)),
                "raw_bytes": int(raw_bytes.sum()),
                "wire_bytes": sum(f["nbytes"] for f in shard["files"]),
                "producer_wall_s": time.monotonic() - self._started,
                "encode_tensor_wall_sum_s": self._encode_wall_s,
                "encoding_tail_wait_s": self._encoding_tail_wait_s,
                "export_staging_wait_s": self._export_staging_wait_s,
                "bulk_encode_s": self._bulk_encode_s,
                "encoded_hash_write_s": self._writer.payload_metrics["matrix_hash_write_s"],
                "encoder_batches": self._gpu_batch_count,
                "encoding_granularity": "batch",
                "owner_seal_s": time.monotonic() - seal_started,
                **self._encoded_transfer_bytes,
                # baseline_d2h_bytes counts the current export; the old pinned baseline
                # is retained, not transferred back from the GPU.
                "baseline_d2h_bytes": self._encoded_transfer_bytes["baseline_d2h_bytes"]
                + self._owner_canonical_bytes
                - self._host_tail_bytes,
                "raw_cpu_write_s": self._raw_cpu_write_s,
                "raw_tail_wait_s": self._raw_tail_wait_s,
                "raw_export_d2h_bytes": self._owner_raw_bytes - self._host_tail_bytes,
                **self._writer.payload_metrics,
                **self._gpu_encoder.finalization_metrics,
            }
            return shard

        publication = self._seal_shards(self._version_dir, finish_owner, "payload sealing")
        self._after_write(self._version_dir, self.rollout_engines)
        return publication

    def _seal_shards(self, directory, finish_owner, phase):
        """Gather only dynamic columns after the first publication of this owner inventory.

        Rollout, eval and recovery share a catalog, but each writes its own complete
        publication. Every owner still joins the gather if a local write fails.
        """
        try:
            payload = {"shard": finish_owner()}
        except Exception as caught:
            payload = {"error": f"{type(caught).__name__}: {caught}"}
        gathered = _gather_on_root(payload)
        metrics = []

        def seal():
            for rank, item in enumerate(gathered):
                if "error" in item:
                    raise RuntimeError(f"GPU-delta {phase} failed on rank {rank}: {item['error']}")
            shards = [item["shard"] for item in gathered]
            if self._cached_catalog is None:
                self._cached_catalog = gpu_delta_publication.build_cached_catalog(self._plan_digest, shards)
            descriptor = gpu_delta_publication.seal_publication(directory, shards, cached_catalog=self._cached_catalog)
            if "producer_metrics" in shards[0]:
                metrics.extend(owner["producer_metrics"] for owner in shards)
                descriptor["summary_counts"] = {
                    key: sum(owner[key] for owner in metrics)
                    for key in (
                        "tensor_count",
                        "wire_bytes",
                        "changed_bytes",
                        "canonical_bytes",
                        "raw_tensor_count",
                        "raw_changed_tensors",
                        "raw_bytes",
                        "matrix_inner_arena_bytes",
                        "matrix_payload_bytes",
                    )
                }
                descriptor["producer_summary_metrics"] = gpu_delta_metrics.producer_metrics(metrics)
            return descriptor

        publication = _on_root(seal)
        self._catalog_cached = True
        # Keep full per-owner timing distributions on root only.
        if metrics:
            publication["producer_metrics"] = metrics
        return publication

    def finalize(self, weight_version):
        publication = self._publish()
        incarnations = self._incarnations()
        ordinary, fresh = [], []
        for engine_id, identity in incarnations.items():
            if self._committed_incarnations.get(engine_id) == identity:
                ordinary.append(engine_id)
            else:
                fresh.append(engine_id)
        future = None
        if dist.get_rank() == 0:
            reach_fault_hook(FaultHookName.TRAINER_WEIGHT_UPDATE_BEFORE_SEND)
            # Rollout syncs pause in --pause-generation-mode; replacement recovery keeps the receiver's defaults.
            future = async_utils.submit(
                self._activate_subset(
                    publication, ordinary, weight_version, pause_mode=self.args.pause_generation_mode
                )
            )
        error = None
        try:
            # Only replacements need an HF-relative payload. Healthy updates
            # retain the canonical target; checkpoints request their own cache.
            # Recovery compression still overlaps healthy engines' activation.
            if fresh:
                target = {**self._snapshot, **self._next_snapshot} if self._inplace_snapshot else self._next_snapshot
                self._cache_recovery_payload(target, self._source_step)
        except Exception as caught:
            error = caught

        def settle():
            result = future.result()
            self._record_activation_failures(result)
            logger.info(
                "[gpu delta activation] %s",
                gpu_delta_publication.canonical_json(
                    {
                        "base_version": publication["base_version"],
                        "target_version": publication["target_version"],
                        "weight_version": weight_version,
                        "resumed_engine_ids": result["succeeded_engine_ids"],
                        "incarnations": incarnations,
                    }
                ).decode(),
            )
            metrics = gpu_delta_metrics.activation_metrics(result) if result["resumed_receipts"] else {}
            return metrics, self._active_engine_ids()

        # Drain HTTP even on an encoding error; never abandon an in-flight XOR.
        joined = time.monotonic()
        activation, active = _on_root(settle)
        self._activation_join_s = time.monotonic() - joined
        if fresh:
            _collective_check(error, "base-relative compression")
            descriptor = self._recovery_descriptor()

            def recover():
                return (
                    async_utils.run(self._update_restarted_engines(descriptor, fresh, weight_version)),
                    self._active_engine_ids(),
                )

            recovery_metrics, active = _on_root(recover)
            activation.update(recovery_metrics)
        self._commit_activation(publication, activation, active)

    def _commit_activation(self, publication, activation, active=None):
        self._commit_baseline(active=active)
        counts = publication["summary_counts"]
        wire, changed, total = (counts[key] for key in ("wire_bytes", "changed_bytes", "canonical_bytes"))
        elapsed = time.monotonic() - self._started
        # The metrics logger can live on the last PP stage instead of global
        # rank 0. Reuse the existing broadcasts for compact summaries, not receipts.
        self.update_weight_metrics = {
            **publication["producer_summary_metrics"],
            **activation,
            **{f"perf/gpu_delta/payload_{key}": value for key, value in counts.items() if key != "wire_bytes"},
            "perf/update_weights_density": changed / max(total, 1),
            "perf/update_weights_wire_bytes": wire,
            "perf/update_weights_gpu_delta_s": elapsed,
            "perf/gpu_delta/recovery_owner_encode_s": self._recovery_encode_s,
            "perf/gpu_delta/activation_join_s": self._activation_join_s,
        }

    def after_engines_resumed(self):
        # The updater has completed its existing final trainer barrier. This is
        # one logging trainer's interval, not an all-rank min/max or GPU-idle time.
        self.update_weight_metrics.update(
            {
                "perf/gpu_delta/trainer_logging_rank": dist.get_rank(),
                "perf/gpu_delta/trainer_logging_rank_blocked_s": time.monotonic() - self._started,
            }
        )


def _release_host_pin_cache():
    """Return freed pinned allocations from PyTorch's CachingHostAllocator to the OS."""
    if torch.cuda.is_available() and hasattr(torch._C, "_host_emptyCache"):
        torch._C._host_emptyCache()


def _gather_on_root(value):
    gathered = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
    dist.gather_object(value, gathered, dst=0, group=get_gloo_group())
    return gathered


def _gather_all(value):
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, value, group=get_gloo_group())
    return gathered


def _collective_check(error, phase):
    errors = _gather_all(None if error is None else f"{type(error).__name__}: {error}")
    for rank, message in enumerate(errors):
        if message is not None:
            raise RuntimeError(f"GPU-delta {phase} failed on rank {rank}: {message}") from error


@contextmanager
def _collective_phase(phase):
    """Report a rank-local failure to all peers before any rank advances."""
    error = None
    try:
        yield
    except Exception as caught:
        error = caught
    _collective_check(error, phase)


def _on_root(action, broadcast_value=True):
    result = [None]
    if dist.get_rank() == 0:
        try:
            value = action()
            result[0] = {"value": value if broadcast_value else None}
        except Exception as error:
            result[0] = {"error": f"{type(error).__name__}: {error}"}
    dist.broadcast_object_list(result, src=0, group=get_gloo_group())
    if "error" in result[0]:
        raise RuntimeError(result[0]["error"])
    return result[0]["value"]
