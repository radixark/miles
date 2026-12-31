"""CUDA-only receiver preparation and double-buffer transfer/decode/apply scheduling."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch

from miles_gpu_delta.receiver.bindings import REMOTE_EXPERT, prepare_raw_xor
from miles_gpu_delta.receiver.byte_views import _byte_view
from miles_gpu_delta.receiver.checkpoint import read_canonical_checkpoint
from miles_gpu_delta.receiver.derived import prepare_updates
from miles_gpu_delta.receiver.layout import GpuDeltaLayout
from miles_gpu_delta.receiver.session import PreparationDrainError
from miles_gpu_delta.utils import profiling
from miles_gpu_delta.utils.codec import create_decoder, decoder_cache_key
from miles_gpu_delta.utils.host import HostArena
from miles_gpu_delta.utils.host_worker import copy_bytes
from miles_gpu_delta.utils.publication import CODECS, DTYPE_BYTES, FRAME_BYTES, plan_digest
from miles_gpu_delta.utils.transfer import PinnedByteBuffer, PinnedInt64Buffer


@dataclass(frozen=True)
class _DirectGapPlan:
    """Cached flat rank-local direct-scatter tensor and affine piece tables across all batches."""

    n_batches: int
    tensor_ordinals: np.ndarray
    tensor_batch: np.ndarray
    tensor_piece_start: np.ndarray
    tensor_piece_count: np.ndarray
    tensor_min_start: np.ndarray
    tensor_max_end: np.ndarray
    piece_src_off: np.ndarray
    piece_span_end: np.ndarray
    piece_desc_off: np.ndarray
    piece_target_ptr: np.ndarray
    all_single_piece: bool


class _ApplySlab:
    """Keep launch bindings and descriptors stable. Patch only addresses that move."""

    def __init__(self, key, groups, slots, device, error):
        self.key = key
        self.groups = groups
        active = [group for group in groups if group is not None]
        pointers = sum(2 * len(group.sources) for group in active)
        descriptors = sum(group.metadata_size for group in active)
        pin = device.type == "cuda"
        self.host_pointers = torch.empty(pointers, dtype=torch.int64, pin_memory=pin)
        self.host_view = self.host_pointers.numpy()
        self.device_pointers = torch.empty(pointers, dtype=torch.int64, device=device)
        self.device_metadata = torch.empty(descriptors, dtype=torch.int64, device=device)
        host_metadata = torch.empty(descriptors, dtype=torch.int64, pin_memory=pin)
        metadata = host_metadata.numpy()
        self._staged_metadata = host_metadata if descriptors else None
        self.apply_bindings = []
        self.cpu_storages, self.cpu_target_groups = {}, []
        self.grid_ctas = self.contracts = self.word32_contracts = 0
        self.pointer_bytes, self.descriptor_bytes = pointers * 8, descriptors * 8

        indices, offsets = [[] for _ in range(slots)], [[] for _ in range(slots)]
        limits = [0] * slots
        ptr = meta = 0
        for index, group in enumerate(groups):
            if group is None:
                self.apply_bindings.append(None)
                continue
            ptr_end = ptr + 2 * len(group.sources)
            meta_end = meta + group.metadata_size
            self.host_view[ptr:ptr_end] = group.base_pointers_array
            metadata[meta:meta_end] = group.metadata_array
            if group.cpu_targets:
                self.cpu_storages.update(group.cpu_storages)
                self.cpu_target_groups.append((group, self.host_view[ptr:ptr_end]))
            self.apply_bindings.append(
                group.bind_launch(self.device_pointers[ptr:ptr_end], self.device_metadata[meta:meta_end], error)
            )
            slot = index % slots
            indices[slot].extend(ptr + i for i in group.source_indices)
            offsets[slot].extend(group.sources)
            limits[slot] = max(limits[slot], group.source_limit)
            self.grid_ctas += group.grid_ctas
            self.contracts += len(group.contracts)
            self.word32_contracts += group.word32_contracts
            ptr, meta = ptr_end, meta_end
        if descriptors:
            self.device_metadata.copy_(host_metadata, non_blocking=pin)
        self.patches = [
            (slot, np.asarray(rows, dtype=np.int64), np.asarray(values, dtype=np.int64), limits[slot], max(values))
            for slot, (rows, values) in enumerate(zip(indices, offsets, strict=True))
            if rows
        ]

    def bind(self, sources):
        from miles_gpu_delta.utils.apply import checked_source_pointer

        # Validate the full slot set before mutating any part of the cached pointer table.
        origins = [checked_source_pointer(sources[i], limit, last) for i, _, _, limit, last in self.patches]
        for origin, (_, rows, offsets, _, _) in zip(origins, self.patches, strict=True):
            self.host_view[rows] = offsets + origin

    def upload(self):
        if self.pointer_bytes:
            self.device_pointers.copy_(self.host_pointers, non_blocking=True)

    def release_staged_metadata(self):
        self._staged_metadata = None


class GpuDeltaBackend:
    """Scheduler-owned plan; large decoded masks exist only during apply."""

    _receiver_kernels_prewarmed = False

    def __init__(self, model_runner, identity, shadows):
        self.binding_table = None
        self.batch_plan = None
        self.apply_slab_cache = None
        self.derived_transpose_cache = None
        self.computed_refresh_cache = None
        self._receiver_kernels_prewarmed = False
        self.raw_slab_cache = None
        self.layers_per_batch = int(os.environ.get("GPU_DELTA_LAYERS_PER_BATCH", "1"))
        if self.layers_per_batch < 1:
            raise ValueError("GPU_DELTA_LAYERS_PER_BATCH must be positive")
        try:
            checkpoint = read_canonical_checkpoint(model_runner)
            self.layout = GpuDeltaLayout(model_runner.model, checkpoint, shadows)
            definitions = (
                {"name": name, **metadata}
                for name, metadata in self.layout.inventory.items()
                if self.layout.excluded.get(name) in (None, REMOTE_EXPERT)
            )
            self.plan_digest = plan_digest(definitions, checkpoint.content_digest)
        except ValueError as error:
            # A failed describe may reply without an identity; name the rank rejecting its checkpoint or layout.
            raise ValueError(f"tp_rank={identity['tp_rank']} dp_rank={identity['dp_rank']}: {error}") from error
        self.device = torch.device(model_runner.device, model_runner.gpu_id)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("direct GPU deltas require an explicit CUDA device")
        self.host_arena = HostArena(identity["engine_id"], self.device.index, identity)
        self.decoders = {}
        self.apply_stream = None
        self.io_stream = None
        self.error = None
        self.error_host = None
        self.apply_done_event = None
        self.decoded_ready = None
        self.decoded_free = None
        self.meta_ready_events = None
        self.decode_host_meta = PinnedInt64Buffer(self.device.index)
        self.gather_host_meta = PinnedInt64Buffer(self.device.index)
        self.direct_jobs_host_meta = PinnedInt64Buffer(self.device.index)
        self.direct_descriptors_gpu = None
        self.raw_pinned_buf = PinnedByteBuffer(self.device.index, align_bytes=1 << 20)

    def prepare(self, request, cancelled=None):
        # Called by the background worker. Small scalar calibration may be read
        # to prepare derived values; no live writes, collectives, loader hooks
        # or generation-stream synchronization occur here.
        with torch.cuda.device(self.device):
            prepared = PreparedDelta(self)
            try:
                prepared.prepare(request, cancelled)
                return prepared
            except BaseException:
                # The all-rank reset closes the shared arena only after its readers drain.
                try:
                    prepared.close()
                except Exception as exc:
                    raise PreparationDrainError(str(exc)) from exc
                raise

    def close(self):
        self.apply_slab_cache = None
        self.derived_transpose_cache = None
        self.computed_refresh_cache = None
        self._receiver_kernels_prewarmed = False
        self.raw_slab_cache = None
        self.error = self.error_host = None
        self.apply_done_event = None
        self.decoded_ready = self.decoded_free = self.meta_ready_events = None
        self.decode_host_meta = self.gather_host_meta = self.direct_jobs_host_meta = None
        self.direct_descriptors_gpu = None
        if self.raw_pinned_buf is not None:
            self.raw_pinned_buf.clear()
            self.raw_pinned_buf = None
        self.host_arena.close()


@dataclass
class _PreparedBatch:
    decoder: object
    apply: Callable[[], None] | None
    zero_ranges: list[torch.Tensor]
    check_status: Callable[[], None]
    direct_apply: Callable[[], None] | None = None


class _BindingTable:
    """Rank-local geometry; only publication row values change between updates."""

    def __init__(self, layout, entries):
        self.bindings = tuple(layout.bindings)
        self.ordinals = np.asarray([entries[b.name][0] for b in self.bindings], dtype=np.int64)
        self.nbytes = np.asarray([entries[b.name][1]["nbytes"] for b in self.bindings], dtype=np.int64)
        self.raw = np.asarray([b.is_raw for b in self.bindings], dtype=bool)
        self.apply_pieces = None
        non_layers = {"embed_tokens": [], "lm_head": [], "standalone": []}
        layers, storage_rows = {}, {}
        for row, binding in enumerate(self.bindings):
            if binding.layer is None:
                # Batch by the live module: DeepSeek-V4.1's canonical embed and head name model.embed_tokens and lm_head.
                live_name = binding.name if binding.live_name is None else binding.live_name
                module = live_name.rpartition(".")[0].rpartition(".")[2]
                non_layers.get(module, non_layers["standalone"]).append(row)
            else:
                layers.setdefault(binding.layer, []).append(row)
            for pointer in binding.storage_pointers:
                storage_rows.setdefault(pointer, []).append(row)
        self.non_layers = tuple(np.asarray(rows, np.int64) for rows in non_layers.values())
        self.layers = tuple(np.asarray(rows, np.int64) for rows in layers.values())
        self.derived = tuple(layout.derived)
        self.computed = tuple(layout.computed)
        # An image refreshes when any binding sharing one of its source storages is active.
        pairs = [
            (row, index)
            for index, image in enumerate((*self.derived, *self.computed))
            for pointer in image.source_pointers
            for row in storage_rows.get(pointer, ())
        ]
        self.image_rows, self.image_indices = np.asarray(pairs, np.int64).reshape(-1, 2).T

    def ensure_geometry(self):
        """Resolve local affine geometry once per backend."""
        if self.apply_pieces is not None:
            return
        from miles_gpu_delta.utils.apply import apply_geometry, raw_geometry

        # Even an empty first update admits the whole local catalog. Segments of one
        # binding share its canonical bytes. CPU aliases share a single storage view.
        cpu_storages = {}
        self.raw_pieces = {
            id(binding.storage[0]): raw_geometry(_byte_view(binding.storage[0]), cpu_storages)
            for binding in self.bindings
            if binding.is_raw
        }
        self.apply_pieces = tuple(
            () if binding.is_raw else apply_geometry((binding,), size, cpu_storages)
            for binding, size in zip(self.bindings, self.nbytes.tolist(), strict=True)
        )
        from miles_gpu_delta.utils.gap import pack_direct_descriptors

        self.direct_eligible, self.direct_descriptors, self.direct_pieces = pack_direct_descriptors(self.apply_pieces)

    def plan_batches(self, groups, previous):
        from miles_gpu_delta.utils.apply import group_apply

        self.ensure_geometry()

        # Membership churn can move later batches. Reuse an identical batch by its
        # canonical row sequence, retaining only plans used by this publication.
        cached = {plan[0][0].tobytes(): plan for plan in previous if plan[0].shape[1]}
        plans = []
        for rows in groups:
            if not len(rows):
                plans.append((np.empty((2, 0), dtype=np.int64), 0, None))
                continue
            ordinals = self.ordinals[rows]
            plan = cached.get(ordinals.tobytes())
            if plan is None:
                sizes = self.nbytes[rows]
                aligned = (sizes + 15) // 16 * 16
                offsets = np.cumsum(aligned) - aligned
                group = group_apply(
                    (self.apply_pieces[row], offset)
                    for row, offset in zip(rows.tolist(), offsets.tolist(), strict=True)
                )
                plan = np.stack((ordinals, offsets)), int(offsets[-1] + sizes[-1]), group
            plans.append(plan)
        return plans

    def plan_direct_batches(self, groups, previous):
        """Partition each batch into dense-fallback tensors (first) and flat direct-scatter CUDA plan (second)."""
        self.ensure_geometry()
        fallback_groups = []
        direct_groups = []
        for rows in groups:
            if not len(rows):
                fallback_groups.append(rows)
                direct_groups.append(rows)
                continue
            eligible = self.direct_eligible[rows]
            fallback_groups.append(rows[~eligible])
            direct_groups.append(rows[eligible])
        fallback_plans = self.plan_batches(fallback_groups, previous)
        direct_plan = _build_direct_gap_plan(self, direct_groups)
        return fallback_plans, direct_plan

    def select(self, tensors):
        # Index only the two required fields instead of copying all 56-byte structured records.
        matrices = (tensors["frame_count"][self.ordinals] != 0) & ~self.raw
        raw = (tensors["changed_bytes"][self.ordinals] != 0) & self.raw
        active = matrices | raw
        images = np.zeros(len(self.derived) + len(self.computed), dtype=bool)
        images[self.image_indices[active[self.image_rows]]] = True
        copies, computed = images[: len(self.derived)], images[len(self.derived) :]
        return (
            np.flatnonzero(matrices),
            np.flatnonzero(raw),
            [self.derived[index] for index in np.flatnonzero(copies)],
            [self.computed[index] for index in np.flatnonzero(computed)],
        )


def _build_flat_plan(plans):
    """Pre-concatenate batch tensor ordinals and output offsets for single-pass decode planning."""
    if not plans:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.zeros(1, dtype=np.int64)
    outputs = [batch for batch, _, _ in plans]
    boundaries = np.cumsum([0, *(batch.shape[1] for batch in outputs)])
    ids, offsets = np.concatenate(outputs, axis=1)
    return ids, offsets, boundaries


def _build_direct_gap_plan(table, direct_groups):
    """Build flat cross-batch direct-scatter tensor and affine piece tables for vectorized frame filtering."""
    t_ordinals, t_batch, t_pstart, t_pcount, t_min_start, t_max_end = [], [], [], [], [], []
    p_src_off, p_span_end, p_desc_off, p_target_ptr = [], [], [], []
    ordinals = table.ordinals
    direct_pieces = table.direct_pieces
    for batch_idx, rows in enumerate(direct_groups):
        for row in rows.tolist():
            entries = direct_pieces[row]
            t_ordinals.append(int(ordinals[row]))
            t_batch.append(batch_idx)
            t_pstart.append(len(p_src_off))
            t_pcount.append(len(entries))
            min_start = entries[0][0]
            max_end = entries[0][0] + entries[0][1]
            for src_off, src_span, desc_off, tgt_ptr in entries:
                span_end = src_off + src_span
                if src_off < min_start:
                    min_start = src_off
                if span_end > max_end:
                    max_end = span_end
                p_src_off.append(src_off)
                p_span_end.append(span_end)
                p_desc_off.append(desc_off)
                p_target_ptr.append(tgt_ptr)
            t_min_start.append(min_start)
            t_max_end.append(max_end)
    p_count_arr = np.asarray(t_pcount, dtype=np.int64)
    return _DirectGapPlan(
        n_batches=len(direct_groups),
        tensor_ordinals=np.asarray(t_ordinals, dtype=np.int64),
        tensor_batch=np.asarray(t_batch, dtype=np.int64),
        tensor_piece_start=np.asarray(t_pstart, dtype=np.int64),
        tensor_piece_count=p_count_arr,
        tensor_min_start=np.asarray(t_min_start, dtype=np.int64),
        tensor_max_end=np.asarray(t_max_end, dtype=np.int64),
        piece_src_off=np.asarray(p_src_off, dtype=np.int64),
        piece_span_end=np.asarray(p_span_end, dtype=np.int64),
        piece_desc_off=np.asarray(p_desc_off, dtype=np.int64),
        piece_target_ptr=np.asarray(p_target_ptr, dtype=np.int64),
        all_single_piece=bool(len(p_count_arr) and np.all(p_count_arr == 1)),
    )


@profiling.annotate("gpu_delta.prepare.layer_plan")
def _plan_layers(backend, table, rows, direct=False):
    """Cache membership, canonical offsets and apply geometry, never wire frames."""
    key = (rows.tobytes(), bool(direct))
    if backend.batch_plan is None or backend.batch_plan[0] != key:
        active = np.zeros(len(table.bindings), dtype=bool)
        active[rows] = True
        groups = [group[active[group]] for group in table.non_layers]
        groups = [group for group in groups if len(group)]
        model_layers = [group[active[group]] for group in table.layers]
        model_layers = [group for group in model_layers if len(group)]
        layers_per_batch = backend.layers_per_batch
        groups.extend(
            np.concatenate(model_layers[start : start + layers_per_batch])
            for start in range(0, len(model_layers), layers_per_batch)
        )
        previous = (
            backend.batch_plan[1]
            if backend.batch_plan is not None and backend.batch_plan[0][1] == bool(direct)
            else ()
        )
        if direct:
            plans, direct_plan = table.plan_direct_batches(groups, previous)
        else:
            plans, direct_plan = table.plan_batches(groups, previous), None
        backend.batch_plan = key, plans, _build_flat_plan(plans), direct_plan
    return backend.batch_plan[1]


@profiling.annotate("gpu_delta.prepare.frame_plan")
def _plan_decode(plans, publication, offsets, flat_plan=None):
    """Rebase shared numeric frame and gap slices into this rank's layer batches in one vectorized pass."""
    ids, decoded_offsets, boundaries = _build_flat_plan(plans) if flat_plan is None else flat_plan
    tensors = publication.tensors

    def rows(kind, counts=None):
        # A prefix sum gives per-batch boundaries even for empty layers.
        if counts is None:
            counts = tensors[f"{kind}_count"][ids]
        starts = np.empty(len(ids) + 1, dtype=np.int64)
        starts[0] = 0
        np.cumsum(counts, out=starts[1:])
        shift = tensors[f"{kind}_start"][ids] - starts[:-1]
        indices = np.repeat(shift, counts) + np.arange(starts[-1], dtype=np.int64)
        return counts, indices, starts[boundaries]

    counts, indices, frame_ends = rows("frame")
    table = np.take(publication.frames, indices, axis=1)
    table[0] += np.repeat(offsets[ids], counts)
    table[3] += np.repeat(decoded_offsets, counts)

    gap_counts = tensors["gap_count"][ids]
    if gap_counts.any():
        gap_counts, indices, gap_ends = rows("gap", gap_counts)
        values = publication.gaps[indices]
        values[:, 0] += np.repeat(decoded_offsets, gap_counts)
        gaps = [values[a:b] for a, b in zip(gap_ends[:-1], gap_ends[1:], strict=True)]
    else:
        gaps = [np.empty((0, 2), dtype=np.int64)] * len(plans)
    return table, np.diff(frame_ends).tolist(), gaps


@profiling.annotate("gpu_delta.prepare.direct_frame_plan")
def _plan_direct_gap(plans, direct_plan, publication, offsets, flat_plan=None):
    """Rebase fallback frames and rank-overlapping direct-scatter frames/jobs in one flat vectorized pass."""
    fb_table, fb_counts, fb_gaps = _plan_decode(plans, publication, offsets, flat_plan=flat_plan)
    n_batches = direct_plan.n_batches
    empty_jobs = np.empty((4, 0), dtype=np.int64)
    if not len(direct_plan.tensor_ordinals):
        return fb_table, fb_counts, [0] * n_batches, fb_gaps, empty_jobs, [0] * n_batches

    ids = direct_plan.tensor_ordinals
    tensors = publication.tensors
    frame_counts = tensors["frame_count"][ids]
    total_raw = int(frame_counts.sum())
    if not total_raw:
        return fb_table, fb_counts, [0] * n_batches, fb_gaps, empty_jobs, [0] * n_batches

    starts = tensors["frame_start"][ids] - (np.cumsum(frame_counts) - frame_counts)
    indices = np.repeat(starts, frame_counts) + np.arange(total_raw, dtype=np.int64)
    raw_frames = np.empty((4, total_raw), dtype=np.int64)
    pub_frames = publication.frames
    for row in range(4):
        np.take(pub_frames[row], indices, out=raw_frames[row])
    raw_frames[0] += np.repeat(offsets[ids], frame_counts)
    frame_tensor = np.repeat(np.arange(len(ids), dtype=np.int64), frame_counts)

    # Filter out frames that do not overlap this rank's local slice before H2D transfer or GPU validation.
    dec_off, dec_bytes = raw_frames[3], raw_frames[2]
    cand = (dec_off + dec_bytes > direct_plan.tensor_min_start[frame_tensor]) & (
        dec_off < direct_plan.tensor_max_end[frame_tensor]
    )
    if not np.all(cand):
        raw_frames = raw_frames[:, cand]
        frame_tensor = frame_tensor[cand]
    n_cand = len(frame_tensor)
    if not n_cand:
        return fb_table, fb_counts, [0] * n_batches, fb_gaps, empty_jobs, [0] * n_batches

    if direct_plan.all_single_piece:
        kept_frames = raw_frames
        kept_batch = direct_plan.tensor_batch[frame_tensor]
        global_frame_idx = np.arange(n_cand, dtype=np.int64)
        job_piece = frame_tensor
        job_dec_off = kept_frames[3].copy()
    else:
        p_counts = direct_plan.tensor_piece_count[frame_tensor]
        total_pairs = int(p_counts.sum())
        p_starts = direct_plan.tensor_piece_start[frame_tensor] - (np.cumsum(p_counts) - p_counts)
        pair_piece = np.repeat(p_starts, p_counts) + np.arange(total_pairs, dtype=np.int64)
        pair_cand = np.repeat(np.arange(n_cand, dtype=np.int64), p_counts)
        pair_dec_off = raw_frames[3, pair_cand]
        pair_dec_end = pair_dec_off + raw_frames[2, pair_cand]
        ov = (pair_dec_end > direct_plan.piece_src_off[pair_piece]) & (
            pair_dec_off < direct_plan.piece_span_end[pair_piece]
        )
        if not np.all(ov):
            pair_piece = pair_piece[ov]
            pair_cand = pair_cand[ov]
            pair_dec_off = pair_dec_off[ov]
        if not len(pair_cand):
            return fb_table, fb_counts, [0] * n_batches, fb_gaps, empty_jobs, [0] * n_batches
        used = np.zeros(n_cand, dtype=bool)
        used[pair_cand] = True
        if np.all(used):
            kept_frames = raw_frames
            kept_batch = direct_plan.tensor_batch[frame_tensor]
            global_frame_idx = pair_cand
        else:
            kept_frames = raw_frames[:, used]
            kept_batch = direct_plan.tensor_batch[frame_tensor[used]]
            remap = np.empty(n_cand, dtype=np.int64)
            remap[used] = np.arange(int(used.sum()), dtype=np.int64)
            global_frame_idx = remap[pair_cand]
        job_piece = pair_piece
        job_dec_off = pair_dec_off

    direct_counts = np.bincount(kept_batch, minlength=n_batches).tolist()
    job_batch = kept_batch[global_frame_idx]
    direct_job_counts = (
        list(direct_counts) if direct_plan.all_single_piece else np.bincount(job_batch, minlength=n_batches).tolist()
    )
    dc_arr = np.asarray(direct_counts, dtype=np.int64)
    batch_f_starts = np.cumsum(dc_arr) - dc_arr
    direct_jobs = np.empty((4, len(job_piece)), dtype=np.int64)
    direct_jobs[0] = global_frame_idx - batch_f_starts[job_batch]
    direct_jobs[1] = job_dec_off - direct_plan.piece_src_off[job_piece]
    direct_jobs[2] = direct_plan.piece_desc_off[job_piece]
    direct_jobs[3] = direct_plan.piece_target_ptr[job_piece]
    kept_frames[3] = 0

    if not any(fb_counts):
        return (
            np.ascontiguousarray(kept_frames),
            direct_counts,
            direct_counts,
            fb_gaps,
            direct_jobs,
            direct_job_counts,
        )

    counts = [fb + dc for fb, dc in zip(fb_counts, direct_counts, strict=True)]
    frame_table = np.empty((4, sum(counts)), dtype=np.int64)
    fb_pos = dc_pos = out_pos = 0
    for fb_c, dr_c in zip(fb_counts, direct_counts, strict=True):
        if fb_c:
            frame_table[:, out_pos : out_pos + fb_c] = fb_table[:, fb_pos : fb_pos + fb_c]
            fb_pos += fb_c
            out_pos += fb_c
        if dr_c:
            frame_table[:, out_pos : out_pos + dr_c] = kept_frames[:, dc_pos : dc_pos + dr_c]
            dc_pos += dr_c
            out_pos += dr_c
    return frame_table, counts, direct_counts, fb_gaps, direct_jobs, direct_job_counts


@profiling.annotate("gpu_delta.prepare.canonical_plan")
def _qualify_canonical_plan(backend, publication):
    """Bind a canonical publication to the independently prepared local layout."""
    digest = publication.header["plan_digest"]
    if digest != backend.plan_digest:
        raise ValueError("publication does not match the receiver checkpoint bytes and canonical tensor plan")
    if backend.binding_table is not None:
        return backend.binding_table, True
    catalog = publication.read_catalog()
    if catalog["plan_digest"] != digest:
        raise ValueError("shared canonical catalog plan changed")
    entries = {entry["name"]: (ordinal, entry) for ordinal, entry in enumerate(catalog["tensors"])}
    if len(entries) != len(catalog["tensors"]):
        raise ValueError("duplicate canonical tensor")
    bound = {binding.name for binding in backend.layout.bindings}
    excluded = backend.layout.excluded
    inventory = backend.layout.inventory
    for name, (_, entry) in entries.items():
        # Only a tensor this rank binds, or a routed expert another rank owns, may carry a delta;
        # any other exclusion, or an unbound tensor without one, would silently drop its mask.
        exclusion = excluded.get(name)
        if not (exclusion == REMOTE_EXPERT or (exclusion is None and name in bound)):
            raise ValueError(f"delta publication has an unadmitted tensor: {name}")
        meta = inventory[name]
        dtype = meta["dtype"]
        shape = meta["shape"]
        shape_list = shape if type(shape) is list else list(shape)
        fmt = meta.get("format")
        ckpt_dtype = meta.get("checkpoint_dtype")
        expected_len = 6 + (fmt is not None) + (ckpt_dtype is not None)
        if (
            len(entry) != expected_len
            or entry.get("name") != name
            or entry.get("dtype") != dtype
            or entry.get("shape") != shape_list
            or entry.get("nbytes") != math.prod(shape_list) * DTYPE_BYTES[dtype]
            or entry.get("encoding") != meta["encoding"]
            or entry.get("byte_order") != "little"
            or (fmt is not None and entry.get("format") != fmt)
            or (ckpt_dtype is not None and entry.get("checkpoint_dtype") != ckpt_dtype)
        ):
            raise ValueError(f"canonical tensor metadata mismatch: {name}")
    expected = bound | {name for name, reason in excluded.items() if reason == REMOTE_EXPERT}
    missing = expected - entries.keys()
    if missing:
        raise ValueError(f"publication is missing canonical tensors: {sorted(missing)}")
    # Tensor selection and physical layout are receiver-local. The publication
    # never contains TP/EP slices, backend permutations or receiver identities.
    table = _BindingTable(backend.layout, entries)
    backend.binding_table = table
    return table, False


class PreparedDelta:
    apply_slab = None
    raw_slab = None
    derived_transpose = None
    gated_copy = None
    computed_refresh = None

    def __init__(self, backend):
        self.stream = None
        self.io_stream = None
        self.host_snapshot = None
        self._gpu_complete = False
        self.derived_transpose = None
        self.gated_copy = None
        self._gated_copy_keepalive = None
        self.computed_refresh = None
        self.raw_apply = None
        self.raw_masks = self.raw_slab = self.apply_slab = None
        self.cpu_storages, self.cpu_mirrors = {}, {}
        self.cpu_target_groups = []
        self.cpu_derived = []
        self.batches = []
        self.timings = {}
        self.status_checks = []
        self.error = None
        self.error_host = None
        self._direct_counts = None
        self._direct_jobs_np = None
        self._direct_job_counts = None
        self._direct_jobs_gpu = None
        self._direct_jobs_host = None
        self._staged_direct_desc = None
        self._direct_descriptors_gpu = None
        self.backend, self.device = backend, backend.device

    @profiling.annotate("gpu_delta.prepare.layout")
    def prepare(self, request, cancelled=None):
        backend = self.backend
        preparation_started = time.perf_counter()
        publication = backend.host_arena.prepare_publication(request, self.timings, cancelled)
        backend.layout.finish()
        self.codec = publication.header["codec"]
        inner_codec = CODECS[self.codec][0]
        frame_bytes = publication.header.get("frame_bytes", FRAME_BYTES)
        decoder_key = decoder_cache_key(inner_codec, frame_bytes=frame_bytes)
        if decoder_key not in backend.decoders:
            backend.decoders[decoder_key] = create_decoder(self.device, inner_codec, frame_bytes=frame_bytes)
        self.decoder = backend.decoders[decoder_key]
        self.hardware = self.decoder.hardware
        self.target_version = publication.header["target_version"]
        plan_started = time.perf_counter()
        table, reused_plan = _qualify_canonical_plan(backend, publication)
        self.timings["host_plan_validate_s"] = time.perf_counter() - plan_started
        self.timings["host_plan_cache_reused"] = int(reused_plan)
        self.host_snapshot = backend.host_arena.prepare_local(
            publication, table.ordinals, self.timings, self.hardware, cancelled
        )
        self.timings["host_rank_prepare_s"] = time.perf_counter() - preparation_started

        tensors_started = time.perf_counter()
        compressed, raw_rows, self.derived, self.computed = table.select(publication.tensors)
        use_direct = self.decoder.supports_direct_apply
        previous_plan = backend.batch_plan
        self.static_plans = _plan_layers(backend, table, compressed, direct=use_direct)
        self.timings["host_batch_plan_reused"] = int(previous_plan is not None and backend.batch_plan is previous_plan)
        direct_plan = backend.batch_plan[3] if len(backend.batch_plan) > 3 else None
        if use_direct and direct_plan is not None:
            (
                frame_table,
                frame_counts,
                self._direct_counts,
                self.gaps,
                self._direct_jobs_np,
                self._direct_job_counts,
            ) = _plan_direct_gap(
                self.static_plans,
                direct_plan,
                publication,
                self.host_snapshot.offsets,
                flat_plan=backend.batch_plan[2],
            )
        else:
            self._direct_counts = None
            self._direct_jobs_np = None
            self._direct_job_counts = None
            frame_table, frame_counts, self.gaps = _plan_decode(
                self.static_plans,
                publication,
                self.host_snapshot.offsets,
                flat_plan=backend.batch_plan[2],
            )
        self.max_decoded = max((plan[1] for plan in self.static_plans), default=0)
        self.matrix_tensor_count = len(compressed)
        self.raw_tensor_count = len(raw_rows)
        self.timings["host_tensor_prepare_s"] = time.perf_counter() - tensors_started

        # Pack CUDA raw masks in a contiguous prefix followed by CPU raw masks so only CUDA bytes upload here.
        raw_started = time.perf_counter()
        cuda_rows, cpu_rows = [], []
        for row in raw_rows:
            binding = table.bindings[row]
            (cuda_rows if binding.storage[0].device.type == "cuda" else cpu_rows).append(row)
        ordered_raw_rows = cuda_rows + cpu_rows
        raw_targets, raw_total_bytes, cuda_raw_bytes = [], 0, 0
        for index, row in enumerate(ordered_raw_rows):
            binding, size = table.bindings[row], int(table.nbytes[row])
            position = (raw_total_bytes + 7) // 8 * 8
            raw_targets.append((binding, position, size))
            raw_total_bytes = position + size
            if index + 1 == len(cuda_rows):
                cuda_raw_bytes = raw_total_bytes
        raw_buf = backend.raw_pinned_buf if isinstance(backend, GpuDeltaBackend) else None
        self.raw_pinned = (
            raw_buf.view(raw_total_bytes)
            if raw_buf is not None
            else torch.empty(raw_total_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
        )
        raw_view = memoryview(self.raw_pinned.numpy())
        for ordinal, (_, position, size) in zip(table.ordinals[ordered_raw_rows], raw_targets, strict=True):
            copy_bytes(raw_view[position : position + size], self.host_snapshot.get(int(ordinal)))
        self._cuda_raw_bytes = cuda_raw_bytes
        self.timings.update(
            host_raw_pack_s=time.perf_counter() - raw_started,
            raw_tensors=len(raw_rows),
            raw_bytes=int(table.nbytes[raw_rows].sum()),
            raw_h2d_bytes=cuda_raw_bytes,
            compressed_batches=len(self.static_plans),
            computed_images=len(self.computed),
            layers_per_batch=backend.layers_per_batch,
            compressed_tensors=self.matrix_tensor_count,
            de_host_input_bytes=int(frame_table[1].sum()) if self.hardware else 0,
            direct_apply_frames=sum(self._direct_counts) if self._direct_counts else 0,
            direct_apply_jobs=int(self._direct_jobs_np.shape[1]) if self._direct_jobs_np is not None else 0,
            decoded_zero_ranges=sum(map(len, self.gaps)),
            decoded_zero_bytes=sum(int(gaps[:, 1].sum()) for gaps in self.gaps if len(gaps)),
        )
        self._prepare_gpu_metadata(frame_table, frame_counts, raw_targets)
        self.timings["host_prepare_s"] = time.perf_counter() - preparation_started

    @profiling.annotate("gpu_delta.prepare.gpu_metadata")
    def _prepare_gpu_metadata(self, frame_table, frame_counts, raw_targets):
        """Prepare small GPU inputs; retain their leases, not wire-frame objects."""
        started = time.perf_counter()
        backend = self.backend
        if backend.apply_stream is None:
            apply_stream = torch.cuda.Stream(device=self.device)
            io_stream = torch.cuda.Stream(device=self.device)
            backend.apply_stream, backend.io_stream = apply_stream, io_stream
        if backend.error is None:
            backend.error = torch.zeros(1, dtype=torch.int32, device=self.device)
            backend.error_host = torch.zeros(1, dtype=torch.int32, pin_memory=True)
            backend.apply_done_event = torch.cuda.Event()
            backend.decoded_ready = [torch.cuda.Event() for _ in range(2)]
            backend.decoded_free = [torch.cuda.Event() for _ in range(2)]
            backend.meta_ready_events = [torch.cuda.Event() for _ in range(2)]
        self.stream, self.io_stream = backend.apply_stream, backend.io_stream
        self.decoded_ready, self.decoded_free = backend.decoded_ready, backend.decoded_free
        self.error, self.error_host = backend.error, backend.error_host
        with torch.no_grad(), torch.cuda.stream(self.stream):
            raw_updates = self._prepare_raw_masks(raw_targets)
            self.error.zero_()
            from miles_gpu_delta.utils.apply import (
                kernel_cache_info,
                prepare_computed_images,
                prepare_derived_transpose,
                prepare_gated_copies,
                prewarm_apply_kernels,
                prewarm_receiver_kernels,
            )

            is_cuda = torch.device(self.device).type == "cuda"
            if (
                is_cuda
                and not backend._receiver_kernels_prewarmed
                and (self.static_plans or raw_updates or self.derived or self.computed)
            ):
                prewarm_receiver_kernels(
                    self.device.index,
                    backend.binding_table.derived,
                    backend.layout.derived_updates,
                    backend.binding_table.computed,
                )
                prewarm_apply_kernels(self.device.index)
                backend._receiver_kernels_prewarmed = True
            if self.derived and is_cuda:
                self.derived_transpose, self.derived, backend.derived_transpose_cache = prepare_derived_transpose(
                    self.derived, self.error, backend.derived_transpose_cache
                )
                if self.derived:
                    self.gated_copy, self.derived, self._gated_copy_keepalive = prepare_gated_copies(
                        self.derived, self.error
                    )
            if self.computed and is_cuda:
                self.computed_refresh, self.computed, backend.computed_refresh_cache = prepare_computed_images(
                    self.computed, self.error, backend.computed_refresh_cache
                )
            compile_started = time.perf_counter()
            cache_before = kernel_cache_info()
            metadata_reused = self._prepare_raw_apply(raw_updates)
            for _, _, group in self.static_plans:
                if group is not None:
                    metadata_reused = group.prepare_metadata(self.device.index) or metadata_reused
            cache_after = kernel_cache_info()
            self.timings.update(
                host_apply_kernel_prepare_s=time.perf_counter() - compile_started,
                apply_kernel_cache_misses=cache_after.misses - cache_before.misses,
                apply_kernel_cache_reused=int(
                    (metadata_reused or cache_after.hits > cache_before.hits)
                    and cache_after.misses == cache_before.misses
                ),
            )
            slab, slab_uploaded_bytes = self._get_or_build_apply_slab()
            direct_meta_bytes = self._upload_direct_metadata()
        self._prepare_decode_plan(frame_table, frame_counts)
        # PREPARED includes small input transfers, never output-slot allocation,
        # decoding or synchronization with rollout. The fixed apply kernel
        # is already compiled/loaded; membership never specializes its code.
        ready = backend.meta_ready_events
        ready[0].record(self.stream)
        ready[1].record(self.io_stream)
        raw_group = self.raw_slab.groups[0] if self.raw_slab is not None else None
        self.timings.update(
            apply_metadata_h2d_bytes=slab_uploaded_bytes + self._raw_metadata_h2d_bytes + direct_meta_bytes,
            apply_descriptor_h2d_bytes=slab.descriptor_bytes
            + (raw_group.metadata_size * 8 if raw_group is not None else 0),
            apply_groups=sum(group is not None for _, _, group in self.static_plans) + int(raw_group is not None),
            apply_grid_ctas=slab.grid_ctas + (raw_group.grid_ctas if raw_group is not None else 0),
            apply_contracts=slab.contracts + (len(raw_group.contracts) if raw_group is not None else 0),
            apply_word32_contracts=slab.word32_contracts
            + (raw_group.word32_contracts if raw_group is not None else 0),
        )
        waiting = time.perf_counter()
        for event in ready:
            event.synchronize()
        if self.apply_slab is not None:
            self.apply_slab.release_staged_metadata()
        if self.raw_slab is not None:
            self.raw_slab.release_staged_metadata()
        self._direct_jobs_host = self._staged_direct_desc = None
        gather_meta_bytes = self.decode_plan.gather_metadata_bytes if self.decode_plan is not None else 0
        self.timings.update(
            host_metadata_prepare_s=time.perf_counter() - started,
            host_metadata_wait_s=time.perf_counter() - waiting,
            decoder_metadata_h2d_bytes=frame_table.nbytes + gather_meta_bytes,
            decoder_workspace_bytes=(self.workspace.temporary.numel() if self.workspace else 0),
        )

    @profiling.annotate("gpu_delta.prepare.apply_bindings")
    def _get_or_build_apply_slab(self):
        """Reuse static apply descriptors and pre-bound pointer slabs across warm updates."""
        backend = self.backend
        slots = self.decoder.decoded_slot_count
        plan_key = backend.batch_plan[0] if backend.batch_plan is not None else b""
        cache_key = (plan_key, slots)
        slab = backend.apply_slab_cache
        rebuild = slab is None or slab.key != cache_key
        if rebuild:
            groups = [group for _, _, group in self.static_plans]
            slab = _ApplySlab(cache_key, groups, slots, self.device, self.error)
            backend.apply_slab_cache = slab
        self.apply_slab = slab
        self.cpu_storages.update(slab.cpu_storages)
        self.cpu_target_groups.extend(slab.cpu_target_groups)
        return slab, slab.pointer_bytes + (slab.descriptor_bytes if rebuild else 0)

    def _prepare_raw_masks(self, raw_targets):
        """Upload the raw masks, predict derived values without live writes, and split derived copies by device.

        Runs on the apply stream; returns ``prepare_raw_xor``'s physical masks.
        """
        self.raw_device = (
            self.raw_pinned[: self._cuda_raw_bytes].to(self.device, non_blocking=True)
            if self._cuda_raw_bytes
            else None
        )
        raw_updates = prepare_raw_xor(
            [
                (
                    binding,
                    (self.raw_pinned if binding.storage[0].device.type == "cpu" else self.raw_device)[
                        position : position + size
                    ],
                )
                for binding, position, size in raw_targets
            ],
            self.backend.layout.derived_targets,
        )
        raw_values = {id(target): source for target, _, source in raw_updates if source is not None}
        self.derived.extend(prepare_updates(self.backend.layout.derived_updates, raw_values))
        gpu_derived = []
        for image in self.derived:
            destination = (
                self.cpu_derived
                if image.source.device.type == "cpu" or image.destination.device.type == "cpu"
                else gpu_derived
            )
            destination.append(image)
        self.derived = gpu_derived
        return raw_updates

    def _upload_direct_metadata(self):
        """Upload cached direct-scatter descriptors (once per backend) and per-update direct job table."""
        uploaded = 0
        if self._direct_jobs_np is None or not self._direct_jobs_np.shape[1]:
            self._direct_jobs_gpu = self._direct_jobs_host = self._direct_descriptors_gpu = None
            return 0
        backend = self.backend
        pin = torch.device(self.device).type == "cuda"
        desc_gpu = backend.direct_descriptors_gpu if isinstance(backend, GpuDeltaBackend) else None
        if desc_gpu is None:
            desc_np = backend.binding_table.direct_descriptors
            desc_host = torch.empty(len(desc_np), dtype=torch.int64, pin_memory=pin)
            desc_host.numpy()[:] = desc_np
            desc_gpu = desc_host.to(self.device, non_blocking=pin)
            if isinstance(backend, GpuDeltaBackend):
                backend.direct_descriptors_gpu = desc_gpu
            self._staged_direct_desc = desc_host
            uploaded += desc_gpu.nbytes
        self._direct_descriptors_gpu = desc_gpu

        jobs_np = self._direct_jobs_np
        jobs_buf = backend.direct_jobs_host_meta if isinstance(backend, GpuDeltaBackend) else None
        jobs_host = (
            jobs_buf.view(jobs_np.shape)
            if pin and jobs_buf is not None
            else torch.empty(jobs_np.shape, dtype=torch.int64, pin_memory=pin)
        )
        jobs_host.numpy()[:] = jobs_np
        jobs_gpu = jobs_host.to(self.device, non_blocking=pin)
        if pin:
            jobs_gpu.record_stream(self.stream)
            desc_gpu.record_stream(self.stream)
        self._direct_jobs_host = jobs_host
        self._direct_jobs_gpu = jobs_gpu
        uploaded += jobs_gpu.nbytes
        return uploaded

    def _prepare_decode_plan(self, frame_table, frame_counts):
        """Upload the decoder's frame table and bind each decode batch's status check to the sticky error."""
        self.workspace = self.decode_plan = None
        if self.static_plans:
            decode_meta_buf = self.backend.decode_host_meta if isinstance(self.backend, GpuDeltaBackend) else None
            gather_meta_buf = self.backend.gather_host_meta if isinstance(self.backend, GpuDeltaBackend) else None
            self.decode_plan = self.decoder.prepare_batches(
                frame_table,
                frame_counts,
                self.backend.host_arena.tensor,
                self.io_stream if self.hardware else self.stream,
                direct_counts=self._direct_counts,
                alloc_pinned=decode_meta_buf.view if decode_meta_buf is not None else None,
                alloc_gather_pinned=gather_meta_buf.view if gather_meta_buf is not None else None,
            )
            self.decode_plan.record_stream(self.stream)
            self.workspace = self.decode_plan.workspace
            from miles_gpu_delta.utils.apply import prepare_status_check

            with torch.cuda.stream(self.stream):
                self.status_checks = [prepare_status_check(decode, self.error) for decode in self.decode_plan.batches]

    def _prepare_raw_apply(self, updates):
        """Bind the small-mask XOR launch completely before the scheduler pause."""
        self._raw_metadata_h2d_bytes = 0
        if not updates:
            return False
        from miles_gpu_delta.utils.apply import group_apply

        # prepare_raw_xor may reorder by conversion dtype. Preserve the physical mask order.
        key = tuple(id(target) for target, _, _ in updates)
        slab = self.backend.raw_slab_cache
        rebuild = slab is None or slab.key != key
        if rebuild:
            pieces = self.backend.binding_table.raw_pieces
            placed, offset = [], 0
            for target, mask, _ in updates:
                placed.append((pieces[id(target)], offset))
                offset += mask.numel()
            group = group_apply(placed)
            group.prepare_metadata(self.device.index)
            slab = _ApplySlab(key, [group], 1, self.device, self.error)
            self.backend.raw_slab_cache = slab
        elif slab.cpu_target_groups:
            # Cached CPU destinations must be rebound to this update's paused mirrors.
            slab.groups[0].prepare_metadata(self.device.index)

        masks = [mask for _, mask, _ in updates]
        if slab.cpu_storages:
            self.timings["raw_h2d_bytes"] += sum(mask.nbytes for mask in masks if mask.device.type == "cpu")
            masks = [mask.to(self.device, non_blocking=True) for mask in masks]
            self.cpu_storages.update(slab.cpu_storages)
            self.cpu_target_groups.extend(slab.cpu_target_groups)
        self.raw_masks = torch.cat(masks)
        self.raw_slab = slab
        slab.bind([self.raw_masks])
        # For host weights, wait for live mirror pointers before uploading the table once.
        if not slab.cpu_storages:
            slab.upload()
        self._raw_metadata_h2d_bytes = slab.pointer_bytes + (slab.descriptor_bytes if rebuild else 0)
        self.raw_apply = slab.apply_bindings[0]
        return not rebuild

    @profiling.annotate("gpu_delta.pause.bind_apply_metadata")
    def _bind_apply_metadata(self):
        self.apply_slab.bind(self.decoded)
        self.apply_slab.upload()
        return self.apply_slab.apply_bindings

    @profiling.annotate("gpu_delta.pause.cpu_mirrors")
    def _bind_cpu_mirrors(self):
        # Copy current physical bytes only after the reader fence. One complete
        # storage preserves aliases, affine offsets and untouched padding.
        for key, storage in self.cpu_storages.items():
            mirror = torch.empty(storage.numel(), dtype=torch.uint8, device=self.device)
            self.cpu_mirrors[key] = mirror
            mirror.copy_(storage, non_blocking=True)
        for group, pointers in self.cpu_target_groups:
            for index, address in group.bind_cpu_targets(self.cpu_mirrors):
                pointers[index] = address
        if self.raw_slab is not None and self.raw_slab.cpu_storages:
            self.raw_slab.upload()
        self.timings["cpu_weight_h2d_bytes"] = sum(storage.numel() for storage in self.cpu_storages.values())

    @profiling.annotate("gpu_delta.pause.cpu_commit")
    def _commit_cpu(self):
        # The GPU verdict is known before any CPU weight changes. A failure in
        # copying back still poisons the transaction and requires replacement.
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream), torch.no_grad():
            for key, mirror in self.cpu_mirrors.items():
                self.cpu_storages[key].copy_(mirror)
            self.timings["cpu_weight_d2h_bytes"] = sum(mirror.numel() for mirror in self.cpu_mirrors.values())
            pending_gpu = False
            for image in self.cpu_derived:
                pending_gpu |= image.destination.device.type == "cuda"
                image.destination.copy_(image.source, non_blocking=image.destination.device.type == "cuda")
            if pending_gpu:
                done = torch.cuda.Event()
                done.record(self.stream)
                done.synchronize()

    @profiling.annotate("gpu_delta.pause.allocate_bind")
    def _allocate_paused(self):
        """Allocate reusable decoded outputs, then bind their pointers."""
        started = time.perf_counter()
        slots = self.decoder.decoded_slot_count
        self.decoded = (
            [self.decoder.empty(self.max_decoded, torch.uint8) for _ in range(slots)] if self.static_plans else []
        )
        decoders = self.decode_plan.bind_outputs(self.decoded) if self.decode_plan else []
        if decoders and not self.hardware:
            # Start batch-0 compressed H2D immediately while CPU patches and uploads apply pointers.
            self.io_stream.wait_stream(self.stream)
            self._copy_decoder(decoders[0], 0)
        apply_calls = self._bind_apply_metadata()
        direct_job_offset = 0
        for index, decode in enumerate(decoders):
            scratch = self.decoded[index % slots]
            batch_gaps = self.gaps[index]
            direct_apply = None
            njobs = self._direct_job_counts[index] if self._direct_job_counts is not None else 0
            if njobs:
                job_slice = self._direct_jobs_gpu[:, direct_job_offset : direct_job_offset + njobs]
                direct_job_offset += njobs
                direct_apply = partial(
                    decode.direct_apply,
                    job_slice,
                    self._direct_descriptors_gpu,
                    self.error,
                )
            self.batches.append(
                _PreparedBatch(
                    decode,
                    apply_calls[index],
                    [scratch[offset : offset + size] for offset, size in batch_gaps] if len(batch_gaps) else [],
                    self.status_checks[index],
                    direct_apply=direct_apply,
                )
            )
        self.timings.update(
            paused_setup_host_s=time.perf_counter() - started,
            decoder_metadata_uploads=(2 if self.hardware else (3 if self.max_decoded else 2)) * int(bool(decoders)),
            compressed_input_buffers=0 if self.hardware or not decoders else 2,
            compressed_input_capacity_bytes=(self.decode_plan.input_capacity_bytes if self.decode_plan else 0),
            compressed_input_h2d_bytes=(self.decode_plan.input_bytes if self.decode_plan else 0),
            decoded_buffers=len(self.decoded) if self.max_decoded else 0,
            decoded_scratch_bytes=len(self.decoded) * self.max_decoded,
        )
        self.h2d_bytes = sum(
            self.timings[key]
            for key in (
                "raw_h2d_bytes",
                "decoder_metadata_h2d_bytes",
                "apply_metadata_h2d_bytes",
                "compressed_input_h2d_bytes",
            )
        )
        self.h2d_bytes += self.timings.get("cpu_weight_h2d_bytes", 0)

    @profiling.annotate("gpu_delta.pause.apply")
    def apply(self):
        apply_started = time.perf_counter()
        self.backend.layout.check_identity()
        self.timings["host_apply_identity_s"] = time.perf_counter() - apply_started
        with torch.cuda.device(self.device), torch.no_grad():
            self.stream.wait_stream(torch.cuda.default_stream(self.device))
            with torch.cuda.stream(self.stream):
                if self.cpu_storages:
                    self._bind_cpu_mirrors()
                # Queue small XOR masks before allocating and binding matrix buffers.
                self._apply_raw()
                self._allocate_paused()
                self._apply_matrices()
                self.error_host.copy_(self.error, non_blocking=True)
                done = self.backend.apply_done_event
                done.record(self.stream)
        completion_started = time.perf_counter()
        done.synchronize()
        self.timings["host_apply_completion_wait_s"] = time.perf_counter() - completion_started
        if self.error_host.item() != 0:
            raise RuntimeError("direct GPU delta decompression failed; session is poisoned")
        if self.cpu_storages or self.cpu_derived:
            self._commit_cpu()
        # Release output/workspace leases before generation resumes. DE allocation
        # free/fence overhead remains included in paused host wall time.
        self._release_gpu()
        self._gpu_complete = True
        self.timings["paused_apply_host_wall_s"] = time.perf_counter() - apply_started
        return {
            "applied": True,
            "target_version": self.target_version,
            "tensors": self.matrix_tensor_count + self.raw_tensor_count,
            "timings": self.timings,
            "h2d_bytes": self.h2d_bytes,
        }

    @profiling.annotate("gpu_delta.pause.raw_apply")
    def _apply_raw(self):
        if self.raw_apply is not None:
            self.raw_apply()

    @profiling.annotate("gpu_delta.pause.paused_gpu_pipeline")
    def _apply_matrices(self):
        # CUDA's first H2D was queued in _allocate_paused while binding apply pointers.
        if self.batches and self.hardware:
            self.io_stream.wait_stream(self.stream)
            self._decode_batch(self.batches[0], 0)
        matrices_started = time.perf_counter()
        if self.batches:
            if self.hardware:
                self._apply_hardware_batches()
            else:
                self._apply_cuda_batches()
        self.timings["host_matrix_enqueue_s"] = time.perf_counter() - matrices_started
        refresh_started = time.perf_counter()
        self._refresh_images()
        self.timings["host_refresh_images_s"] = time.perf_counter() - refresh_started

    @profiling.annotate("gpu_delta.pause.derived_refresh")
    def _refresh_images(self):
        # After the last matrix batch: batched transpose copies, batched calibration copies,
        # batched computed images, then any remaining fallback images.
        # The sticky error gate keeps every old value when any decode or apply failed.
        if self.derived_transpose is not None:
            self.derived_transpose()
        if self.gated_copy is not None:
            self.gated_copy()
        if self.computed_refresh is not None:
            self.computed_refresh()
        images = (*self.derived, *self.computed)
        if images:
            decode_succeeded = self.error.view(()) == 0
            for image in images:
                image.refresh(decode_succeeded)

    def _apply_hardware_batches(self):
        # DE writes one decoded slot while the SMs consume the other.
        for index, batch in enumerate(self.batches):
            slot = index % 2
            self.stream.wait_event(self.decoded_ready[slot])
            self._apply_batch(batch)
            self.decoded_free[slot].record(self.stream)
            # Queue apply before nvCOMP, which may wait on its calling stream.
            if index + 1 < len(self.batches):
                self._decode_batch(self.batches[index + 1], index + 1)

    @profiling.annotate("gpu_delta.pause.h2d")
    def _copy_decoder(self, decoder, index):
        with torch.cuda.stream(self.io_stream):
            slot = index % 2
            if index >= 2:
                self.io_stream.wait_event(self.decoded_free[slot])
            decoder.copy_input(self.io_stream)
            self.decoded_ready[slot].record(self.io_stream)

    def _apply_cuda_batches(self):
        # CUDA decode and apply share one compute stream. Only compressed H2D
        # overlaps compute; direct-apply decoders also read their input slot during apply.
        for index, batch in enumerate(self.batches):
            slot = index % 2
            self.stream.wait_event(self.decoded_ready[slot])
            if index + 1 < len(self.batches):
                self._copy_decoder(self.batches[index + 1].decoder, index + 1)
            self._enqueue_decode(batch)
            if batch.direct_apply is None:
                self.decoded_free[slot].record(self.stream)
            self._apply_batch(batch)
            if batch.direct_apply is not None:
                self.decoded_free[slot].record(self.stream)

    def _decode_batch(self, batch, index):
        stream = batch.decoder.stream
        with torch.cuda.stream(stream):
            slot = index % 2
            if index >= 2:
                stream.wait_event(self.decoded_free[slot])
            self._enqueue_decode(batch)
            self.decoded_ready[slot].record(stream)

    @profiling.annotate("gpu_delta.pause.decode")
    def _enqueue_decode(self, batch):
        # Zero unwritten gaps, then decode, both on the caller's current stream.
        if batch.zero_ranges:
            torch._foreach_zero_(batch.zero_ranges)
        batch.decoder.enqueue()

    @profiling.annotate("gpu_delta.pause.layout_apply")
    def _apply_batch(self, batch):
        # Sticky status and every consumer of it are ordered on the apply
        # stream. DE never races that gate while decoding the next batch.
        batch.check_status()
        if batch.apply is not None:
            batch.apply()
        if batch.direct_apply is not None:
            batch.direct_apply()

    @profiling.annotate("gpu_delta.pause.release_gpu")
    def _release_gpu(self):
        self.batches.clear()
        self.status_checks.clear()
        if self.apply_slab is not None:
            self.apply_slab.release_staged_metadata()
        if self.raw_slab is not None:
            self.raw_slab.release_staged_metadata()
        self.raw_apply = self.raw_masks = self.raw_slab = self.apply_slab = None
        self._staged_direct_desc = None
        self._direct_jobs_gpu = self._direct_jobs_host = self._direct_descriptors_gpu = None
        self._direct_jobs_np = self._direct_counts = self._direct_job_counts = None
        self.cpu_mirrors.clear()
        self.cpu_storages.clear()
        self.cpu_target_groups.clear()
        self.derived_transpose = None
        self.gated_copy = self._gated_copy_keepalive = None
        self.computed_refresh = None
        self.cpu_derived = []
        self.derived = []
        self.computed = []
        self.decoded = self.raw_device = self.error = self.error_host = self.workspace = self.decode_plan = None

    @profiling.annotate("gpu_delta.release_host")
    def close(self, reuse_host=False):
        # Error/cancel paths must attempt every stream before releasing any
        # storage. Resume can reuse the successful apply fence and scratch
        # release; failure cleanup always drains, even after a completed apply.
        if not reuse_host or not self._gpu_complete:
            failure = None
            for stream in (self.io_stream, self.stream):
                if stream is not None:
                    try:
                        stream.synchronize()
                    except BaseException as error:
                        if failure is None:
                            failure = error
            if failure is not None:
                raise failure
            self._release_gpu()
        if self.host_snapshot is not None:
            self.host_snapshot.close(reuse_host)
            self.host_snapshot = None
        self.raw_pinned = None
