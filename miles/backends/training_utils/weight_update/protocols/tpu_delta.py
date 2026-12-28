"""Cross-slice BF16-to-BF16 gap-byteplane delta weight transfer protocol (TBD1 v1).

Each trainer rank D2Hs its local FSDP/EP shards into host DRAM, encodes changed BF16
elements as idempotent ``GAP_BP_ZSTD1`` frames (falling back to ``FULL_RAW`` for sync 0,
non-BF16 tensors such as FP32 GDN ``A_log``/``dt_bias``, or when compressed bytes are not
smaller), and streams each unique encoded shard once over direct TCP to every rollout
engine rank whose mirror holds an overlapping slice. Control orchestration reuses
``/plugin_weight_update`` (``tpu_delta.init_receiver`` / ``begin_receive`` / ``install``).
"""

from __future__ import annotations

import importlib.util
import logging
import math
import os
import re
import socket
import threading
import time
from argparse import Namespace
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate
from tpu_weight_sync.delta import Coordinator, Sender, TransferPlan, codec
from tpu_weight_sync.delta.adapters import DEFAULT_ENC_WORKERS as _DEFAULT_ENC_WORKERS
from tpu_weight_sync.delta.adapters import EXPERT_LAYOUT_ROW_MAJOR as _EXPERT_LAYOUT_ROW_MAJOR
from tpu_weight_sync.delta.adapters import EXPERT_LAYOUT_TILED as _EXPERT_LAYOUT_TILED
from tpu_weight_sync.delta.adapters import MIN_TP_SHARD_BYTES as _MIN_TP_SHARD_BYTES
from tpu_weight_sync.delta.adapters import NumaPinConfig as _NumaPinConfig
from tpu_weight_sync.delta.adapters import RegistrationServer as _RegistrationServer
from tpu_weight_sync.delta.adapters import SendResult
from tpu_weight_sync.delta.adapters import SliceKey as _SliceKey
from tpu_weight_sync.delta.adapters import apply_numa_to_thread as _apply_numa_to_thread
from tpu_weight_sync.delta.adapters import build_numa_pin_config as _build_numa_pin_config
from tpu_weight_sync.delta.adapters import env_flag as _env_flag
from tpu_weight_sync.delta.adapters import is_grouped_expert as _is_grouped_expert
from tpu_weight_sync.delta.adapters import is_tp_sharded_non_expert as _is_tp_sharded_non_expert
from tpu_weight_sync.delta.adapters import post_bg_json as _post_bg_json
from tpu_weight_sync.delta.adapters import replicated_owner as _replicated_owner
from tpu_weight_sync.delta.adapters import route_shard as _route_shard  # noqa: F401 - legacy adapter import
from tpu_weight_sync.delta.manifest import ManifestCache, gather_manifest

from miles.backends.fsdp_utils.dtensor import gather_full_param
from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.protocols.tpu_sync import (
    _call_engines,
    _fsdp_shard_block,
)
from miles.backends.training_utils.weight_update.protocols.tpu_sync import _full_shape as _full_shape  # noqa: F401
from miles.backends.training_utils.weight_update.protocols.tpu_sync import (
    _has_oversized_base,
    _LocalWeight,
    _ShardBlock,
)
from miles.backends.training_utils.weight_update.rollout_cell_updater import (
    _RolloutCellUpdater,
    create_rollout_cell_updaters,
)
from miles.backends.training_utils.weight_update.session import (
    begin_weight_update,
    end_weight_update,
    maybe_pause_engines,
    maybe_resume_engines,
    set_weight_version,
)
from miles.utils.distributed_utils import agree_on_failure_context, get_gloo_group
from miles.utils.misc import NodeProbeMixin

logger = logging.getLogger(__name__)

_UNSUPPORTED_QUANT_DTYPES = tuple(
    dt
    for name in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz")
    if (dt := getattr(torch, name, None)) is not None  # config-access-exempt: runtime torch dtype probe
)

_SMALL_GATHER_MAX_BYTES = 1 << 20
_PROF_KEYS = (
    "pre_sync_s",
    "shard_meta_s",
    "gather_qkv_s",
    "gather_small_s",
    "batch_gather_s",
    "contig_copy_s",
    "pin_alloc_s",
    "d2h_experts_s",
    "d2h_towers_s",
    "d2h_other_s",
    "d2h_sync_s",
    "raw_d2h_s",
    "n_raw_d2h",
    "n_fb_d2h",
    "ws_d2h_s",
    "ws_d2h_bind_s",
    "ws_d2h_unbind_s",
    "ws_d2h_chunks",
    "n_ws_d2h_fb",
    "pt_d2h_s",
    "pt_n",
    "pt_bytes",
    "sort_s",
    "manifest_s",
    "collect_s",
    "enc_wait_s",
    "hdr_s",
    "send_call_s",
    "done_send_s",
    "pool_join_s",
    "gloo_s",
    "slice_copy_s",
    "codec_s",
    "diff_emit_s",
    "zstd_comp_s",
    "snap_upd_s",
    "adler_s",
    "n_gathers",
    "contig_bytes",
    "n_write_calls",
    "max_routes_per_key",
    "n_unchanged",
    "n_full_raw",
    "n_delta",
    "egress_bytes",
)


_WS_D2H_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")
_TOWER_KEY_PARTS = ("visual", "audio")
_DEFAULT_WS_CHUNK_BYTES = 4 << 30
_TILED_EXPERT_ORDER = [2, 1, 0]
_TILED_EXPERT_TILES = [[8, 128], [2, 1]]
_PRETILED_DMA_MAX_INFLIGHT = 1 << 30
_PRETILED_DMA_CHUNK_BYTES = 64 << 20


def _is_expected_tiled_expert_layout(layout: Any) -> bool:
    if layout is None or len(layout) != 3:
        return False
    order, tiles, element_bits = layout
    return (
        list(order) == _TILED_EXPERT_ORDER
        and [list(t) for t in tiles] == _TILED_EXPERT_TILES
        and element_bits in (0, 16)
    )


def _wait_raw_transfer_future(fut: Any) -> None:
    if fut is None:
        return
    if isinstance(fut, (list, tuple)):
        for item in fut:
            _wait_raw_transfer_future(item)
        return
    if hasattr(fut, "wait"):  # config-access-exempt: PjRtCopyFuture vs RaidenFuture API variance
        fut.wait()
    if hasattr(fut, "ok") and not fut.ok():  # config-access-exempt: PjRtCopyFuture omits .ok() unlike RaidenFuture
        msg = (
            fut.error_message() if hasattr(fut, "error_message") else "unknown error"
        )  # config-access-exempt: optional RaidenFuture error_message() helper
        raise RuntimeError(f"[tpu-delta-pretiled] raw_transfer D2H failed: {msg}")


def _is_tower_key(name: str) -> bool:
    """Match checkpoint_towers.is_tower_key without requiring an import at unit-test load time."""
    return any(part in _TOWER_KEY_PARTS for part in name.split(".")[:-1])


def _parse_raw_d2h_mode() -> int:
    raw = os.environ.get("TPU_DELTA_RAW_D2H", "0").strip() or "0"
    if raw not in ("0", "1", "2"):
        raise ValueError(f"TPU_DELTA_RAW_D2H must be 0, 1, or 2, got {raw!r}")
    return int(raw)


def _parse_ws_d2h_chunk_bytes() -> int:
    raw = os.environ.get("TPU_DELTA_WS_CHUNK_BYTES", "").strip()
    if not raw:
        return _DEFAULT_WS_CHUNK_BYTES
    val = int(raw)
    if val <= 0:
        raise ValueError(f"TPU_DELTA_WS_CHUNK_BYTES must be positive, got {raw!r}")
    return val


def _split_ws_d2h_chunks(
    items: list[tuple[str, torch.Tensor, Any, list[int], torch.Size, torch.dtype, int]],
    max_chunk_bytes: int,
) -> list[list[tuple[str, torch.Tensor, Any, list[int], torch.Size, torch.dtype, int]]]:
    if not items:
        return []
    by_layer: dict[int, list[tuple[str, torch.Tensor, Any, list[int], torch.Size, torch.dtype, int]]] = {}
    for item in items:
        match = _WS_D2H_LAYER_RE.search(item[0])
        layer_idx = int(match.group(1)) if match is not None else -1
        by_layer.setdefault(layer_idx, []).append(item)
    chunks: list[list[tuple[str, torch.Tensor, Any, list[int], torch.Size, torch.dtype, int]]] = []
    current: list[tuple[str, torch.Tensor, Any, list[int], torch.Size, torch.dtype, int]] = []
    current_bytes = 0
    for layer_idx in sorted(by_layer):
        unit = sorted(by_layer[layer_idx], key=lambda x: x[0])
        unit_bytes = sum(x[6] for x in unit)
        if unit_bytes > max_chunk_bytes:
            if current:
                chunks.append(current)
                current, current_bytes = [], 0
            for item in unit:
                if current and current_bytes + item[6] > max_chunk_bytes:
                    chunks.append(current)
                    current, current_bytes = [], 0
                current.append(item)
                current_bytes += item[6]
            if current:
                chunks.append(current)
                current, current_bytes = [], 0
            continue
        if current and current_bytes + unit_bytes > max_chunk_bytes:
            chunks.append(current)
            current, current_bytes = [], 0
        current.extend(unit)
        current_bytes += unit_bytes
    if current:
        chunks.append(current)
    return chunks


def _run_ws_d2h_sync(ws: Any) -> None:
    fut = ws.d2h()
    if fut is not None and hasattr(
        fut, "wait"
    ):  # config-access-exempt: handle stub/older WeightSynchronizer returning None
        fut.wait()
        if hasattr(fut, "ok") and not fut.ok():  # config-access-exempt: optional RaidenFuture status method
            msg = (
                fut.error_message() if hasattr(fut, "error_message") else "unknown error"
            )  # config-access-exempt: optional RaidenFuture error_message() helper
            raise RuntimeError(f"ws.d2h() failed: {msg}")


class _WsD2hChunk:
    __slots__ = ("ws", "names", "sigs", "views")

    def __init__(
        self,
        ws: Any,
        names: list[str],
        sigs: dict[str, tuple[tuple[int, ...], torch.dtype, int]],
        views: dict[str, torch.Tensor],
    ) -> None:
        self.ws = ws
        self.names = names
        self.sigs = sigs
        self.views = views


def _physical_words_i32(tensor: torch.Tensor, layout_api: Any = None) -> int:
    """Return physical int32 word count for a materialized linear 1D TPU buffer."""
    if layout_api is None:
        layout_api = torch.tpu
    layout = layout_api.get_device_layout_if_materialized(tensor)
    if layout is None:
        raise RuntimeError("[tpu-delta] raw D2H requires a materialized int32 buffer")
    order, tiles, element_bits = layout
    if list(order) != [0] or element_bits not in (0, 32):
        raise NotImplementedError(f"[tpu-delta] unsupported raw D2H int32 layout: {layout}")
    words = int(tensor.numel())
    for tile in tiles:
        if len(tile) != 1 or tile[0] <= 0:
            raise NotImplementedError(f"[tpu-delta] unsupported raw D2H 1-D tile: {layout}")
        words = -(-words // tile[0]) * tile[0]
    return words


def _d2h_bit_view_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype == torch.bfloat16:
        return torch.int16
    if dtype == torch.float32:
        return torch.int32
    raise ValueError(f"[tpu-delta] unsupported raw D2H dtype: {dtype}")


def _make_d2h_probe(dtype: torch.dtype, shape: tuple[int, ...]) -> tuple[torch.Tensor, int]:
    numel = math.prod(shape)
    nbytes = numel * dtype.itemsize
    if nbytes % 4 != 0:
        raise ValueError(f"probe shape {shape} dtype {dtype} not 4-byte aligned")
    raw = torch.arange(numel, dtype=torch.int64) * 37 + 0x1234
    if dtype == torch.bfloat16:
        probe = ((raw & 0x7EFF) | 0x0080).to(torch.int16).view(torch.bfloat16)
    elif dtype == torch.float32:
        probe = ((raw & 0x7EFFFFFF) | 0x00800000).to(torch.int32).view(torch.float32)
    else:
        raise ValueError(f"unsupported probe dtype: {dtype}")
    return probe.view(shape).contiguous(), nbytes // 4


def _new_prof_dict() -> dict[str, float]:
    return {k: 0.0 for k in _PROF_KEYS}


def _d2h_bucket_key(name: str, global_shape: list[int]) -> str:
    if _is_grouped_expert(name, global_shape) or ".experts." in name:
        return "d2h_experts_s"
    if _is_tower_key(name):
        return "d2h_towers_s"
    return "d2h_other_s"


class _EngineSession:
    """Rank zero owns the engine session for both blocking and background delta updates."""

    def __init__(self, cells: list[_RolloutCellUpdater]) -> None:
        self.cells = cells
        self.opened = False
        self.install_issued = False
        self.resume_attempted = False
        self.closed = False
        self.abandoned = False


def _owns_shard(tensor: DTensor) -> bool:
    """Select one copy of each shard, independent of mesh dimension order and global rank order."""
    coordinate = tensor.device_mesh.get_coordinate()
    assert coordinate is not None
    return all(
        index == 0
        for index, placement in zip(coordinate, tensor.placements, strict=True)
        if isinstance(placement, Replicate)
    )


class UpdateWeightTpuDelta(WeightTransferProtocol):
    """Cross-slice BF16-to-BF16 delta weight transfer protocol (TBD1 v1 over TCP)."""

    supports_sender_failover = False
    supports_background_sync = True
    use_weight_update_session = False  # Both modes must agree on rank zero RPC failures before committing.
    required_placement = WeightUpdatePlacement(gather_pp=False, gather_ep=False, gather_fsdp=False)

    def __init__(self, args: Namespace) -> None:
        super().__init__(args)
        self._registration_timeout_s = args.tpu_sync_registration_timeout
        self._return_after_d2h = bool(args.tpu_sync_return_after_d2h)
        self._target_snapshot: dict[str, str] = {}
        self._quarantined: set[tuple[str, str | None]] = set()
        self._selector = "all"
        self._current_weight_version = 0
        self._engine_tp_sizes: dict[str, int] = {}

        self._manifest_cache = ManifestCache()
        self._sender: Sender | None = None
        self._coordinator: Coordinator | None = None
        self._d2h_buffers: dict[str, torch.Tensor] = {}
        self._d2h_raw_buffers: dict[str, torch.Tensor] = {}
        self._d2h_sources: list[torch.Tensor] = []
        self._pending_raw_d2h: list[
            tuple[str, torch.Tensor, torch.Tensor, _ShardBlock | None, list[int], torch.Size, torch.dtype, int]
        ] = []
        self._pending_ws_d2h: list[
            tuple[str, torch.Tensor, _ShardBlock | None, list[int], torch.Size, torch.dtype, int]
        ] = []
        self._pending_pretiled_d2h: list[
            tuple[str, torch.Tensor, _ShardBlock | None, list[int], torch.Size, torch.dtype, int]
        ] = []
        self._pretiled_buffers: dict[str, torch.Tensor] = {}
        self._raw_transfer: Any = None
        self._expert_layout = _EXPERT_LAYOUT_ROW_MAJOR
        self._ws_d2h_chunks: list[_WsD2hChunk] = []
        self._ws_d2h_excluded: set[str] = set()
        self._ws_d2h_chunk_bytes = _DEFAULT_WS_CHUNK_BYTES
        self._ws_d2h_cls: Any = None
        self._raw_d2h_mode = 0
        self._raw_d2h_enabled = False
        self._batch_transfer: Any = None
        self._raw_d2h_warned: set[str] = set()
        self._collected_weights: list[_LocalWeight] = []
        self._seen_names: set[str] = set()
        self._shard_meta_cache: dict[tuple[Any, ...], tuple[_ShardBlock | None, bool]] = {}
        self._meta_placeholders: dict[tuple[tuple[int, ...], torch.dtype], torch.Tensor] = {}
        self._pending_small_gathers: list[tuple[str, torch.Tensor, list[int], bool]] = []
        self._iter_included_towers = True
        self._frozen_towers: frozenset[str] = frozenset()
        self._iter_t0: float | None = None
        self._prof: dict[str, float] | None = None
        self._has_pending_sync = False
        self._bg_thread: threading.Thread | None = None
        self._bg_cancel_event: threading.Event | None = None
        self._bg_error: BaseException | None = None

        self._bg_plan: TransferPlan | None = None
        self._bg_result: SendResult | None = None
        self._bg_timings: dict[str, float] = {}
        self._bg_prof: dict[str, float] | None = None
        self._last_wait_prev_s = 0.0
        self._numa_cfg: _NumaPinConfig | None = None

    @property
    def _committed_version(self) -> int | None:
        return self._sender.committed_version if self._sender else None

    @property
    def _stream_id(self) -> str | None:
        return self._sender.stream_id if self._sender else None

    @property
    def _prev_slices(self) -> dict[_SliceKey, np.ndarray]:
        return self._sender.snapshots if self._sender else {}

    @property
    def _endpoint_table(self) -> dict[str, list[dict[str, Any]]]:
        return self._coordinator.endpoints if self._coordinator else {}

    @property
    def _registered_cells(self) -> set[str]:
        return set(self._endpoint_table)

    @property
    def _registrar(self) -> _RegistrationServer | None:
        return self._coordinator.registrar if self._coordinator else None

    def set_target_snapshot(self, snapshot: dict[str, str]) -> None:
        """A replacement engine may reuse a cell ID, but must have a new controller generation."""
        self._target_snapshot = dict(snapshot)

    @property
    def include_checkpoint_towers(self) -> bool:
        return self._iter_included_towers

    def iteration_options(self, iterator, *, exporting: bool) -> dict[str, bool]:
        # An HF export must be self-contained even when the receiver already has the frozen weights.
        if exporting:
            self._iter_included_towers = True
        if self._iter_included_towers:
            return {}
        self._frozen_towers = frozenset(iterator.checkpoint_tower_names)
        return {"include_checkpoint_towers": False}

    def _agree_iteration(self, weight_version: int) -> None:
        # Never put this collective behind a local env flag. A mismatch could change the next gather.
        flags = {
            name: _env_flag(name)
            for name in (
                "TPU_DELTA_SKIP_TOWERS",
                "TPU_DELTA_PROF",
                "TPU_DELTA_PROFILE_SYNC",
                "TPU_DELTA_BATCH_SMALL_GATHERS",
                "TPU_DELTA_SKIP_ON_DEVICE",
                "TPU_DELTA_BATCH_GDN",
                "TPU_DELTA_FAST_W13_FLATTEN",
                "TPU_DELTA_PRETILED_EXPERTS",
            )
        }
        settings = (flags, self._return_after_d2h, self._expert_layout, weight_version)
        cells = self.cell_updaters_of_cell_id
        unsafe = [cell for cell in cells if (cell, self._target_snapshot.get(cell)) in self._quarantined]
        # Only rank zero owns receiver registration and knows whether this update can reuse a baseline.
        need_towers = (
            not flags["TPU_DELTA_SKIP_TOWERS"]
            or self._committed_version is None
            or any(not u.is_errored and u.cell_id not in self._registered_cells for u in cells.values())
        )
        states = [None] * dist.get_world_size()
        dist.all_gather_object(states, (settings, unsafe, need_towers), group=get_gloo_group())
        if any(state[0] != settings for state in states):
            raise RuntimeError(
                f"[tpu-delta] inconsistent trainer settings or policy version: {[s[0] for s in states]}"
            )
        if blocked := {cell for _, failed, _ in states for cell in failed}:
            raise RuntimeError(f"[tpu-delta] replace quarantined rollout engines before retry: {sorted(blocked)}")
        self._iter_included_towers = states[0][2]

    @property
    def has_pending_sync(self) -> bool:
        return self._has_pending_sync

    def __del__(self) -> None:
        try:
            self.shutdown()
        except Exception:
            pass

    @classmethod
    def validate_args(cls, args: Namespace) -> None:
        assert (
            args.train_backend == "torchtitan"
        ), "tpu-delta weight transfer is implemented for the torchtitan trainer only."
        assert not args.colocate, "tpu-delta requires separate trainer and rollout slices (drop --colocate)"
        assert args.prefill_num_servers is None, "tpu-delta weight transfer does not support PD yet."
        assert args.lora_rank <= 0, "tpu-delta does not support LoRA weight sync"
        assert (
            args.pipeline_model_parallel_size == 1
        ), "tpu-delta weight transfer does not support pipeline parallelism yet."
        assert not args.enable_mtp_training, "tpu-delta weight transfer does not support MTP yet."
        if args.titan_fp8_recipe is not None:
            raise ValueError(
                "tpu-delta supports BF16-to-BF16 weight sync only; disable --titan-fp8-recipe or use tpu-sync"
            )
        if args.tpu_sync_return_after_d2h:
            assert (
                not args.log_inference_engine_weight_checksums
            ), "--tpu-sync-return-after-d2h is not yet supported with --log-inference-engine-weight-checksums."
        if importlib.util.find_spec("zstandard") is None:
            raise ImportError("tpu-delta requires the 'zstandard' package to be installed")

    def connect(
        self,
        rollout_engines: Sequence[SGLangApiClient],
        engine_gpu_counts: Sequence[int] | None,
        engine_gpu_offsets: Sequence[int] | None,
        engine_cell_ids: Sequence[str],
        parallel_state: ParallelState,
        placement: WeightUpdatePlacement,
        selector: str,
    ) -> None:
        self.wait_pending_sync()
        self.invalidate_baseline()
        self.rollout_engines = rollout_engines
        self.cell_updaters_of_cell_id = create_rollout_cell_updaters(self.args, rollout_engines, engine_cell_ids)
        self.group_name = "miles-tpu-delta"
        self.is_sender = True
        self._selector = selector
        self._engine_tp_sizes = dict(zip(engine_cell_ids, engine_gpu_counts or (), strict=True))
        self._d2h_buffers.clear()
        self._d2h_raw_buffers.clear()
        self._d2h_sources.clear()
        self._pending_raw_d2h.clear()
        self._pending_ws_d2h.clear()
        self._pending_pretiled_d2h.clear()
        self._pretiled_buffers.clear()
        self._raw_transfer = None
        self._expert_layout = _EXPERT_LAYOUT_ROW_MAJOR
        self._collected_weights = []
        self._shutdown_ws_d2h()
        self._ws_d2h_excluded.clear()
        self._ws_d2h_cls = None
        self._raw_d2h_mode = 0
        self._raw_d2h_enabled = False
        self._batch_transfer = None
        self._raw_d2h_warned.clear()
        self._seen_names.clear()
        self._shard_meta_cache.clear()
        self._meta_placeholders.clear()
        self._pending_small_gathers.clear()
        self._iter_included_towers = True
        self._numa_cfg = None
        if _env_flag("TPU_DELTA_NUMA_PIN"):
            rank = dist.get_rank() if dist.is_initialized() else 0
            try:
                built = _build_numa_pin_config(rank, _DEFAULT_ENC_WORKERS)
                if built is not None:
                    self._numa_cfg, local_rank, local_world = built
                    aff_ok, mp_ok, detail = _apply_numa_to_thread(self._numa_cfg, False)
                    log_fn = logger.info if (aff_ok and mp_ok) else logger.warning
                    log_fn(
                        "[tpu-delta-numa] rank=%d local_rank=%d/%d node=%d main_cpus=%d "
                        "enc_cpus=%d phys_only=%s mempolicy_ok=%s (%s)",
                        rank,
                        local_rank,
                        local_world,
                        self._numa_cfg.node,
                        len(self._numa_cfg.node_cpus),
                        len(self._numa_cfg.enc_cpus),
                        self._numa_cfg.phys_only,
                        mp_ok,
                        detail,
                    )
            except Exception as exc:  # noqa: BLE001 — fail soft to unpinned default
                self._numa_cfg = None
                logger.warning("[tpu-delta-numa] rank=%d pinning disabled due to error: %s", rank, exc)
        codec.prewarm_c_codec()
        self._init_pretiled_experts()
        self._init_raw_d2h()
        with agree_on_failure_context(context="[tpu-delta] check engine dtype"):
            if dist.get_rank() == 0:
                _assert_engines_serve_bf16(self.cell_updaters_of_cell_id)

    def _init_pretiled_experts(self) -> None:
        if not _env_flag("TPU_DELTA_PRETILED_EXPERTS"):
            self._expert_layout = _EXPERT_LAYOUT_ROW_MAJOR
            self._raw_transfer = None
            return
        self._expert_layout = _EXPERT_LAYOUT_TILED
        if not torch.accelerator.is_available():
            logger.warning(
                "[tpu-delta-pretiled] TPU_DELTA_PRETILED_EXPERTS=1 requested without accelerator; "
                "expecting CPU test injection or non-device run"
            )
            self._raw_transfer = None
            return
        dev = torch.accelerator.current_accelerator()
        if dev is None or dev.type == "cpu":
            self._raw_transfer = None
            return
        from tpu_sync.api.torch import raw_transfer as rt

        rt.set_dma_pacing(_PRETILED_DMA_MAX_INFLIGHT, _PRETILED_DMA_CHUNK_BYTES)
        self._raw_transfer = rt
        logger.info(
            "[tpu-delta-pretiled] enabled layout=%s pacing=%r",
            self._expert_layout,
            (
                rt.get_dma_pacing()
                if hasattr(
                    rt, "get_dma_pacing"
                )  # config-access-exempt: optional helper on mocked raw_transfer modules
                else (_PRETILED_DMA_MAX_INFLIGHT, _PRETILED_DMA_CHUNK_BYTES)
            ),
        )

    def _shutdown_ws_d2h(self) -> None:
        chunks, self._ws_d2h_chunks = self._ws_d2h_chunks, []
        for chunk in chunks:
            # Drop nanobind host-buffer views before shutting down WeightSynchronizer.
            chunk.views.clear()
            try:
                chunk.ws.unbind_weights()
            except Exception:
                pass
            chunk.ws.shutdown()

    def _init_raw_d2h(self) -> None:
        mode = _parse_raw_d2h_mode()
        if mode == 0:
            return
        if not torch.accelerator.is_available():
            logger.warning(
                "[tpu-delta] TPU_DELTA_RAW_D2H=%d requested but no accelerator available; using .copy_()", mode
            )
            return
        if mode == 2:
            self._init_ws_d2h()
            return
        try:
            dev = torch.accelerator.current_accelerator()
            if dev is None or dev.type == "cpu":
                logger.warning("[tpu-delta] TPU_DELTA_RAW_D2H=1 skipped on cpu accelerator; using .copy_()")
                return
            from torch_tpu._internal import batch_transfer as bt

            # Test non-tile-multiple 2D BF16, 3D tiled-shaped BF16, and 2D FP32 via reshape(-1).view(int32).
            probes = [
                (torch.bfloat16, (2, 1025)),
                (torch.bfloat16, (2, 16, 128)),
                (torch.float32, (5, 205)),
            ]
            for dtype, shape in probes:
                probe, num_words = _make_d2h_probe(dtype, shape)
                bit_dt = _d2h_bit_view_dtype(dtype)
                probe_dev = probe.to(dev)
                flat_i32 = probe_dev.reshape(-1).view(torch.int32)
                torch.accelerator.synchronize()
                phys_words = _physical_words_i32(flat_i32)
                if phys_words < num_words:
                    raise RuntimeError(f"phys_words={phys_words} < num_words={num_words}")
                host_raw = torch.full((phys_words,), 0x7F7F7F7F, dtype=torch.int32, device="cpu", pin_memory=True)
                fut = bt.batch_transfer_d2h([flat_i32], [host_raw])
                bt.await_all([fut])
                got_bits = host_raw[:num_words].view(dtype).view(shape).view(bit_dt).contiguous()
                probe_bits = probe.view(bit_dt).contiguous()
                del flat_i32, probe_dev
                if not torch.equal(got_bits, probe_bits):
                    raise RuntimeError(f"batch_transfer_d2h self-test mismatch for dtype={dtype}, shape={shape}")
            self._batch_transfer = bt
            self._raw_d2h_mode = 1
            self._raw_d2h_enabled = True
            logger.info("[tpu-delta] TPU_DELTA_RAW_D2H=1 enabled (batch_transfer_d2h self-test passed)")
        except BaseException as exc:  # noqa: BLE001 — fall back cleanly to .copy_()
            self._batch_transfer = None
            self._raw_d2h_mode = 0
            self._raw_d2h_enabled = False
            logger.warning(
                "[tpu-delta] TPU_DELTA_RAW_D2H=1 init/self-test failed (%s); falling back to .copy_()",
                exc,
                exc_info=True,
            )

    def _init_ws_d2h(self) -> None:
        self._ws_d2h_chunk_bytes = _parse_ws_d2h_chunk_bytes()
        try:
            dev = torch.accelerator.current_accelerator()
            if dev is None or dev.type == "cpu":
                logger.warning("[tpu-delta] TPU_DELTA_RAW_D2H=2 skipped on cpu accelerator; using .copy_()")
                return
            from tpu_sync.api.torch.weight_synchronizer import WeightSynchronizer

            for dtype, shape in ((torch.bfloat16, (3, 9, 130)), (torch.float32, (3, 9, 130))):
                probe, _num_words = _make_d2h_probe(dtype, shape)
                probe2 = probe.flip(0).contiguous()
                bit_dt = _d2h_bit_view_dtype(dtype)
                nbytes = int(probe.numel()) * dtype.itemsize
                src_dev = probe.to(dev)
                src2_dev: torch.Tensor | None = None
                ws = None
                host_u8: torch.Tensor | None = None
                got_view: torch.Tensor | None = None
                try:
                    torch.accelerator.synchronize()
                    ws = WeightSynchronizer(
                        [[src_dev]],
                        local_port=None,
                        parallelism=1,
                        listener_port=None,
                        bind_ip=NodeProbeMixin._get_node_ip().strip("[]"),
                        unsafe_skip_buffer_lock=True,
                        auto_h2d=False,
                        global_shard_indices=[0],
                    )
                    ws.bind_weights([[src_dev]])
                    # Keep skip_tiling=False so D2hShard detiles back to logical row-major bytes.
                    _run_ws_d2h_sync(ws)
                    ws.unbind_weights()
                    host_u8 = ws.get_host_buffer(0, 0)
                    if host_u8.dtype != torch.uint8 or not host_u8.is_contiguous() or host_u8.nbytes < nbytes:
                        raise RuntimeError(
                            f"ws.d2h probe host buffer invalid: dtype={host_u8.dtype}, "
                            f"contig={host_u8.is_contiguous()}, nbytes={host_u8.nbytes} < {nbytes}"
                        )
                    got_view = host_u8[:nbytes].view(dtype).view(shape)
                    if not torch.equal(got_view.view(bit_dt).contiguous(), probe.view(bit_dt).contiguous()):
                        raise RuntimeError(f"ws.d2h self-test mismatch for dtype={dtype}, shape={shape}")
                    src2_dev = probe2.to(dev)
                    torch.accelerator.synchronize()
                    ws.bind_weights([[src2_dev]])
                    _run_ws_d2h_sync(ws)
                    ws.unbind_weights()
                    if not torch.equal(got_view.view(bit_dt).contiguous(), probe2.view(bit_dt).contiguous()):
                        raise RuntimeError(f"ws.d2h rebind self-test mismatch for dtype={dtype}, shape={shape}")
                finally:
                    del got_view, host_u8
                    if ws is not None:
                        try:
                            ws.unbind_weights()
                        except Exception:
                            pass
                        ws.shutdown()
                    del src_dev, src2_dev
            self._ws_d2h_cls = WeightSynchronizer
            self._raw_d2h_mode = 2
            logger.info("[tpu-delta] TPU_DELTA_RAW_D2H=2 enabled (native WeightSynchronizer.d2h self-test passed)")
        except BaseException as exc:  # noqa: BLE001 — fall back cleanly to .copy_()
            self._ws_d2h_cls = None
            self._raw_d2h_mode = 0
            logger.warning(
                "[tpu-delta] TPU_DELTA_RAW_D2H=2 init/self-test failed (%s); falling back to .copy_()",
                exc,
                exc_info=True,
            )

    def shutdown(self) -> None:
        if self._bg_cancel_event is not None:
            self._bg_cancel_event.set()

        registrar = self._registrar
        if registrar is not None:
            registrar.shutdown()
        thread = self._bg_thread
        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=2.0)
        if thread is None or not thread.is_alive():
            self._bg_thread = None
            self._bg_cancel_event = None
            self._has_pending_sync = False
            self._collected_weights = []
            self._d2h_buffers.clear()
            self._d2h_raw_buffers.clear()
            self._d2h_sources.clear()
            self._pending_raw_d2h.clear()
            self._pending_ws_d2h.clear()
            self._pending_pretiled_d2h.clear()
            self._pretiled_buffers.clear()
            self._shutdown_ws_d2h()

            self._bg_plan = self._bg_result = None
            self.invalidate_baseline()

    def begin_sync(
        self,
        weight_version: int,
        iter_buckets: Callable[..., Iterator[list[tuple[str, torch.Tensor]]]],
    ) -> bool:
        self.wait_pending_sync()
        self._frozen_towers = frozenset()
        self._agree_iteration(weight_version)
        self._current_weight_version = weight_version
        self._d2h_sources.clear()
        self._pending_raw_d2h.clear()
        self._pending_ws_d2h.clear()
        self._pending_pretiled_d2h.clear()
        self._collected_weights = []
        self._seen_names.clear()
        self._pending_small_gathers.clear()
        self._iter_t0 = None
        self._prof = _new_prof_dict() if _env_flag("TPU_DELTA_PROF") else None
        if _env_flag("TPU_DELTA_PROFILE_SYNC") and torch.accelerator.is_available():
            t_ps0 = time.perf_counter()
            torch.accelerator.synchronize()
            if self._prof is not None:
                self._prof["pre_sync_s"] = time.perf_counter() - t_ps0
        return True

    def wait_pending_sync(self) -> None:
        if not self._has_pending_sync:
            self._last_wait_prev_s = 0.0
            return
        t_wait0 = time.perf_counter()
        rank = dist.get_rank()
        thread, self._bg_thread = self._bg_thread, None
        self._bg_cancel_event = None
        if thread is not None:
            thread.join()
        err, self._bg_error = self._bg_error, None

        plan, self._bg_plan = self._bg_plan, None
        result, self._bg_result = self._bg_result, None
        timings, self._bg_timings = self._bg_timings, {}
        bg_prof, self._bg_prof = self._bg_prof, None
        try:
            with agree_on_failure_context(context="[tpu-delta] background transfer"):
                if err is not None:
                    raise err if isinstance(err, Exception) else RuntimeError(f"{type(err).__name__}: {err}") from err

                if result is None or plan is None:
                    raise RuntimeError("background transfer ended without a result")
            assert result is not None and plan is not None
            self._commit_transfer(plan, result)
            target_version = plan["target_version"]
            _, raw_bytes, wire_bytes, dirty_shards = result
            egress = int(bg_prof["egress_bytes"]) if bg_prof is not None else 0
            counts = torch.tensor([raw_bytes, wire_bytes, dirty_shards, egress], dtype=torch.int64)
            dist.all_reduce(counts, group=get_gloo_group())
            tot_raw, tot_wire, tot_dirty, tot_egress = counts.tolist()
            dist.barrier(group=get_gloo_group())
        except BaseException:
            self.invalidate_baseline()
            raise
        finally:
            self._has_pending_sync = False

            if rank == 0 and self._registrar is not None and plan is not None:
                self._registrar.clear_bg_sync(plan["bg_sync_id"])

        wait_s = time.perf_counter() - t_wait0
        self._last_wait_prev_s = wait_s
        if rank == 0:
            self.update_weight_metrics.update(
                {
                    "tpu_delta/wait_prev_s": wait_s,
                    "tpu_delta/bg_raw_bytes": float(tot_raw),
                    "tpu_delta/bg_wire_bytes": float(tot_wire),
                    "tpu_delta/bg_dirty_shards": float(tot_dirty),
                    **timings,
                }
            )
            logger.info(
                "[tpu-delta] v=%d bg-done total=%.3fs wait_prev=%.3fs (enc=%.3fs send=%.3fs inst=%.3fs "
                "finalize=%.3fs) wire=%.3fMB/%.3fMB (%.1fx) dirty=%d",
                target_version,
                timings.get("tpu_delta/bg_total_s", 0.0),
                wait_s,
                timings.get("tpu_delta/bg_encode_s", 0.0),
                timings.get("tpu_delta/bg_send_s", 0.0),
                timings.get("tpu_delta/bg_install_s", 0.0),
                timings.get("tpu_delta/bg_finalize_s", 0.0),
                tot_wire / 1e6,
                tot_raw / 1e6,
                tot_raw / max(tot_wire, 1),
                tot_dirty,
            )
            if bg_prof is not None:
                self.update_weight_metrics["tpu_delta/bg_trainer_payload_bytes"] = float(tot_egress)
                logger.info(
                    "[tpu-delta-prof] v=%d bg r0=(%s)",
                    target_version,
                    _format_prof_summary(bg_prof),
                )

    def _get_meta_placeholder(self, shape: torch.Size | tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if not _env_flag("TPU_DELTA_CACHE_SHARD_META"):
            return torch.empty(shape, dtype=dtype, device="meta")
        key = (tuple(shape), dtype)
        meta_t = self._meta_placeholders.get(key)
        if meta_t is None:
            meta_t = torch.empty(shape, dtype=dtype, device="meta")
            self._meta_placeholders[key] = meta_t
        return meta_t

    def _copy_owned_to_d2h(
        self,
        name: str,
        raw: torch.Tensor,
        block: _ShardBlock | None,
        global_shape: list[int],
    ) -> None:
        prof = self._prof
        src = raw.detach()
        if block is None or _has_oversized_base(raw) or src.storage_offset() != 0:
            t_c0 = time.perf_counter() if prof is not None else 0.0
            src = src.contiguous()
            if prof is not None:
                prof["contig_copy_s"] += time.perf_counter() - t_c0
                prof["contig_bytes"] += float(src.numel() * src.element_size())
        use_pinned = src.device.type != "cpu"
        nbytes = int(src.numel()) * src.element_size()
        if self._expert_layout == _EXPERT_LAYOUT_TILED and _is_grouped_expert(name, global_shape):
            if (
                src.dtype != torch.bfloat16
                or src.ndim != 3
                or not all(d > 0 for d in src.shape)
                or src.shape[1] % 128 != 0
                or src.shape[2] % 128 != 0
                or (block is not None and block.dim != 0)
            ):
                raise ValueError(
                    f"[tpu-delta-pretiled] grouped expert {name!r} ineligible for {_EXPERT_LAYOUT_TILED}: "
                    f"shape={tuple(src.shape)}, dtype={src.dtype}, block={block}"
                )
            if use_pinned:
                if self._raw_transfer is None:
                    raise RuntimeError(
                        f"[tpu-delta-pretiled] raw_transfer not initialized for grouped expert {name!r}"
                    )
                self._pending_pretiled_d2h.append((name, src, block, global_shape, src.shape, src.dtype, nbytes))
                return
            self._copy_owned_to_d2h_fallback(name, src, block, global_shape, count_fb=False)
            return
        if (
            self._raw_d2h_mode == 2
            and self._ws_d2h_cls is not None
            and use_pinned
            and src.dtype in (torch.bfloat16, torch.float32)
            and 1 <= src.ndim <= 3
            and all(d > 0 for d in src.shape)
            and nbytes >= _MIN_TP_SHARD_BYTES
            and name not in self._ws_d2h_excluded
        ):
            self._pending_ws_d2h.append((name, src, block, global_shape, src.shape, src.dtype, nbytes))
            return
        if (
            self._raw_d2h_enabled
            and use_pinned
            and src.dtype in (torch.bfloat16, torch.float32)
            and nbytes >= _MIN_TP_SHARD_BYTES
            and nbytes % 4 == 0
        ):
            # Defer raw DMA until after_base_weights() so one synchronize() materializes all 1D views.
            flat_i32 = src.reshape(-1).view(torch.int32)
            self._pending_raw_d2h.append((name, src, flat_i32, block, global_shape, src.shape, src.dtype, nbytes // 4))
            return
        self._copy_owned_to_d2h_fallback(
            name,
            src,
            block,
            global_shape,
            count_fb=(self._raw_d2h_enabled or self._raw_d2h_mode == 2) and use_pinned,
        )

    def _copy_owned_to_d2h_fallback(
        self,
        name: str,
        src: torch.Tensor,
        block: _ShardBlock | None,
        global_shape: list[int],
        *,
        count_fb: bool = False,
    ) -> None:
        prof = self._prof
        use_pinned = src.device.type != "cpu"
        self._d2h_raw_buffers.pop(name, None)
        buf = self._d2h_buffers.get(name)
        if buf is None or tuple(buf.shape) != tuple(src.shape) or buf.dtype != src.dtype:
            t_pa0 = time.perf_counter() if prof is not None else 0.0
            buf = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=use_pinned)
            self._d2h_buffers[name] = buf
            if prof is not None:
                prof["pin_alloc_s"] += time.perf_counter() - t_pa0
        t_d0 = time.perf_counter() if prof is not None else 0.0
        buf.copy_(src, non_blocking=use_pinned)
        if prof is not None:
            prof[_d2h_bucket_key(name, global_shape)] += time.perf_counter() - t_d0
            if count_fb:
                prof["n_fb_d2h"] += 1.0
        if use_pinned:
            # Keep device source alive until the single synchronize() in after_base_weights().
            self._d2h_sources.append(src)
        self._collected_weights.append((name, buf, block))

    def _flush_pending_pretiled_d2h(self) -> None:
        pending = self._pending_pretiled_d2h
        self._pending_pretiled_d2h = []
        if not pending:
            return
        rt = self._raw_transfer
        if rt is None:
            raise RuntimeError("[tpu-delta-pretiled] raw_transfer missing at flush time")
        prof = self._prof
        if torch.accelerator.is_available():
            torch.accelerator.synchronize()
        self._d2h_sources.clear()

        srcs: list[torch.Tensor] = []
        host_u8s: list[torch.Tensor] = []
        total_bytes = 0
        for name, src, _block, _gshape, shape, _dtype, nbytes in pending:
            # Call major_slice_bytes() before get_device_layout_if_materialized() so
            # unmaterialized tensors materialize instead of returning layout=None (#99).
            expected_msb = int(shape[1]) * int(shape[2]) * 2
            got_msb = int(rt.major_slice_bytes(src, unsafe_skip_buffer_lock=True))
            if got_msb != expected_msb:
                raise ValueError(
                    f"[tpu-delta-pretiled] expert {name!r} major_slice_bytes={got_msb} != expected={expected_msb}"
                )
            layout = torch.tpu.get_device_layout_if_materialized(src)
            if not _is_expected_tiled_expert_layout(layout):
                raise ValueError(
                    f"[tpu-delta-pretiled] expert {name!r} layout {layout!r} != "
                    f"({_TILED_EXPERT_ORDER}, {_TILED_EXPERT_TILES}, 0|16)"
                )
            self._d2h_buffers.pop(name, None)
            self._d2h_raw_buffers.pop(name, None)
            raw_u8 = self._pretiled_buffers.get(name)
            if raw_u8 is None or raw_u8.dtype != torch.uint8 or raw_u8.numel() != nbytes:
                t_pa0 = time.perf_counter() if prof is not None else 0.0
                raw_u8 = torch.empty(nbytes, dtype=torch.uint8, device="cpu", pin_memory=True)
                self._pretiled_buffers[name] = raw_u8
                if prof is not None:
                    prof["pin_alloc_s"] += time.perf_counter() - t_pa0
            srcs.append(src)
            host_u8s.append(raw_u8)
            total_bytes += nbytes

        t_d0 = time.perf_counter()
        fut = rt.transfer_d2h_batch_async(srcs, host_u8s, unsafe_skip_buffer_lock=True)
        if hasattr(rt, "await_all"):  # config-access-exempt: fallback for mocked raw_transfer without await_all
            rt.await_all(fut)
        else:
            _wait_raw_transfer_future(fut)
        dt = time.perf_counter() - t_d0
        srcs.clear()
        if prof is not None:
            prof["pt_d2h_s"] += dt
            prof["pt_n"] += float(len(pending))
            prof["pt_bytes"] += float(total_bytes)
        for (name, _src, block, _gshape, shape, dtype, _nbytes), raw_u8 in zip(pending, host_u8s, strict=True):
            self._collected_weights.append((name, raw_u8.view(dtype).view(shape), block))

    def _flush_pending_ws_d2h(self) -> None:
        pending = self._pending_ws_d2h
        self._pending_ws_d2h = []
        if not pending:
            return
        prof = self._prof
        ws_cls = self._ws_d2h_cls
        assert ws_cls is not None
        if torch.accelerator.is_available():
            torch.accelerator.synchronize()
        self._d2h_sources.clear()

        pending_map = {item[0]: item for item in pending}
        covered: set[str] = set()
        fallbacks: list[tuple[str, torch.Tensor, _ShardBlock | None, list[int]]] = []

        # Create chunks once on the first eligible step (towers and experts separate from other
        # tensors so TPU_DELTA_SKIP_TOWERS=1 skips only tower ws.d2h chunks).
        if not self._ws_d2h_chunks:
            expert_items = [item for item in pending if ".experts." in item[0]]
            tower_items = [item for item in pending if ".experts." not in item[0] and _is_tower_key(item[0])]
            other_items = [item for item in pending if ".experts." not in item[0] and not _is_tower_key(item[0])]
            chunk_lists = (
                _split_ws_d2h_chunks(other_items, self._ws_d2h_chunk_bytes)
                + _split_ws_d2h_chunks(tower_items, self._ws_d2h_chunk_bytes)
                + _split_ws_d2h_chunks(expert_items, self._ws_d2h_chunk_bytes)
            )
            bind_ip = NodeProbeMixin._get_node_ip().strip("[]")
            for items in chunk_lists:
                names = [x[0] for x in items]
                srcs = [x[1] for x in items]
                ws = None
                views: dict[str, torch.Tensor] = {}
                sigs: dict[str, tuple[tuple[int, ...], torch.dtype, int]] = {}
                t_b0 = time.perf_counter() if prof is not None else 0.0
                try:
                    ws = ws_cls(
                        [[s] for s in srcs],
                        local_port=None,
                        parallelism=1,
                        listener_port=None,
                        bind_ip=bind_ip,
                        unsafe_skip_buffer_lock=True,
                        auto_h2d=False,
                        global_shard_indices=[0],
                    )
                    ws.bind_weights([[s] for s in srcs])
                    if prof is not None:
                        prof["ws_d2h_bind_s"] += time.perf_counter() - t_b0
                    t_d0 = time.perf_counter() if prof is not None else 0.0
                    try:
                        _run_ws_d2h_sync(ws)
                        if prof is not None:
                            prof["ws_d2h_s"] += time.perf_counter() - t_d0
                    finally:
                        t_u0 = time.perf_counter() if prof is not None else 0.0
                        ws.unbind_weights()
                        if prof is not None:
                            prof["ws_d2h_unbind_s"] += time.perf_counter() - t_u0
                    for idx, (name, _src, _block, _gshape, shape, dtype, nbytes) in enumerate(items):
                        host_u8 = ws.get_host_buffer(idx, 0)
                        if host_u8.dtype != torch.uint8 or not host_u8.is_contiguous() or host_u8.nbytes < nbytes:
                            raise RuntimeError(
                                f"ws.d2h host buffer invalid for {name!r}: nbytes={host_u8.nbytes} < {nbytes}"
                            )
                        views[name] = host_u8[:nbytes].view(dtype).view(shape)
                        sigs[name] = (tuple(shape), dtype, nbytes)
                    self._ws_d2h_chunks.append(_WsD2hChunk(ws=ws, names=names, sigs=sigs, views=views))
                    ws = None
                    if prof is not None:
                        prof["ws_d2h_chunks"] += 1.0
                    for name, _src, block, _global_shape, _shape, _dtype, _nbytes in items:
                        self._d2h_buffers.pop(name, None)
                        self._collected_weights.append((name, views[name], block))
                        covered.add(name)
                except BaseException as exc:  # noqa: BLE001 — fall back unsupported chunk to .copy_()
                    logger.warning(
                        "[tpu-delta] ws.d2h chunk init failed for %d tensors (first=%r: %s); "
                        "excluding chunk and falling back to .copy_()",
                        len(items),
                        items[0][0],
                        exc,
                        exc_info=True,
                    )
                    views.clear()
                    if ws is not None:
                        try:
                            ws.unbind_weights()
                        except Exception:
                            pass
                        ws.shutdown()
                    for name, src, block, global_shape, _shape, _dtype, _nbytes in items:
                        self._ws_d2h_excluded.add(name)
                        fallbacks.append((name, src, block, global_shape))
                        covered.add(name)
        else:
            for chunk in self._ws_d2h_chunks:
                if not all(
                    n in pending_map
                    and (tuple(pending_map[n][4]), pending_map[n][5], pending_map[n][6]) == chunk.sigs[n]
                    for n in chunk.names
                ):
                    continue
                srcs = [pending_map[n][1] for n in chunk.names]
                t_b0 = time.perf_counter() if prof is not None else 0.0
                bind_done = False
                bind_failed = False
                try:
                    chunk.ws.bind_weights([[s] for s in srcs])
                    bind_done = True
                    if prof is not None:
                        prof["ws_d2h_bind_s"] += time.perf_counter() - t_b0
                except BaseException as exc:  # noqa: BLE001 — fall back chunk on bind/layout mismatch
                    bind_failed = True
                    logger.warning(
                        "[tpu-delta] ws.d2h bind_weights failed for %d tensors (first=%r: %s); "
                        "falling back to .copy_()",
                        len(chunk.names),
                        chunk.names[0],
                        exc,
                        exc_info=True,
                    )
                    try:
                        chunk.ws.unbind_weights()
                    except Exception:
                        pass
                if bind_failed:
                    for n in chunk.names:
                        _name, src, block, global_shape, _shape, _dtype, _nbytes = pending_map[n]
                        fallbacks.append((n, src, block, global_shape))
                        covered.add(n)
                    continue
                t_d0 = time.perf_counter() if prof is not None else 0.0
                try:
                    _run_ws_d2h_sync(chunk.ws)
                    if prof is not None:
                        prof["ws_d2h_s"] += time.perf_counter() - t_d0
                finally:
                    if bind_done:
                        t_u0 = time.perf_counter() if prof is not None else 0.0
                        try:
                            chunk.ws.unbind_weights()
                        finally:
                            if prof is not None:
                                prof["ws_d2h_unbind_s"] += time.perf_counter() - t_u0
                if prof is not None:
                    prof["ws_d2h_chunks"] += 1.0
                for n in chunk.names:
                    _name, _src, block, _gshape, _shape, _dtype, _nbytes = pending_map[n]
                    self._d2h_buffers.pop(n, None)
                    self._collected_weights.append((n, chunk.views[n], block))
                    covered.add(n)

        for name, src, block, global_shape, _shape, _dtype, _nbytes in pending:
            if name not in covered:
                fallbacks.append((name, src, block, global_shape))

        if fallbacks:
            for name, src, block, global_shape in fallbacks:
                self._copy_owned_to_d2h_fallback(name, src, block, global_shape, count_fb=True)
                if prof is not None:
                    prof["n_ws_d2h_fb"] += 1.0
            if self._d2h_sources and torch.accelerator.is_available():
                torch.accelerator.synchronize()
            self._d2h_sources.clear()

    def _flush_pending_raw_d2h(self) -> None:
        pending = self._pending_raw_d2h
        self._pending_raw_d2h = []
        if not pending:
            return
        prof = self._prof
        bt = self._batch_transfer
        assert bt is not None
        # Materialize all deferred flat_i32 views (and finish any earlier non-raw .copy_()).
        if torch.accelerator.is_available():
            torch.accelerator.synchronize()
        self._d2h_sources.clear()

        groups: dict[
            int,
            list[tuple[str, torch.Tensor, torch.Tensor, _ShardBlock | None, list[int], torch.Size, torch.dtype, int]],
        ] = {}
        fallbacks: list[tuple[str, torch.Tensor, _ShardBlock | None, list[int]]] = []
        for name, src, flat_i32, block, global_shape, shape, dtype, num_words in pending:
            try:
                phys_words = _physical_words_i32(flat_i32)
            except BaseException as exc:  # noqa: BLE001 — fall back to .copy_() for non-linear layouts
                key = str(exc)
                if key not in self._raw_d2h_warned:
                    self._raw_d2h_warned.add(key)
                    logger.warning("[tpu-delta] raw D2H skipped for %r (%s); falling back to .copy_()", name, exc)
                fallbacks.append((name, src, block, global_shape))
                continue
            if phys_words < num_words:
                fallbacks.append((name, src, block, global_shape))
                continue
            self._d2h_buffers.pop(name, None)
            host_raw = self._d2h_raw_buffers.get(name)
            if host_raw is None or host_raw.dtype != torch.int32 or host_raw.numel() < phys_words:
                t_pa0 = time.perf_counter() if prof is not None else 0.0
                host_raw = torch.zeros(phys_words, dtype=torch.int32, device="cpu", pin_memory=True)
                self._d2h_raw_buffers[name] = host_raw
                if prof is not None:
                    prof["pin_alloc_s"] += time.perf_counter() - t_pa0
            groups.setdefault(num_words, []).append(
                (name, flat_i32, host_raw, block, global_shape, shape, dtype, num_words)
            )

        if groups:
            t_r0 = time.perf_counter() if prof is not None else 0.0
            futs: list[Any] = []
            try:
                for items in groups.values():
                    futs.append(
                        bt.batch_transfer_d2h(
                            [item[1] for item in items],
                            [item[2] for item in items],
                        )
                    )
                bt.await_all(futs)
            except BaseException:
                if futs:
                    try:
                        bt.await_all(futs)
                    except Exception:
                        pass
                raise
            dt = time.perf_counter() - t_r0 if prof is not None else 0.0
            total_raw = sum(len(items) for items in groups.values())
            if prof is not None:
                prof["raw_d2h_s"] += dt
                prof["n_raw_d2h"] += float(total_raw)
            for items in groups.values():
                for name, _flat_i32, host_raw, block, global_shape, shape, dtype, num_words in items:
                    buf = host_raw[:num_words].view(dtype).view(shape)
                    self._collected_weights.append((name, buf, block))
                    if prof is not None and total_raw > 0:
                        prof[_d2h_bucket_key(name, global_shape)] += dt / total_raw

        if fallbacks:
            for name, src, block, global_shape in fallbacks:
                self._copy_owned_to_d2h_fallback(name, src, block, global_shape, count_fb=True)
            if self._d2h_sources and torch.accelerator.is_available():
                torch.accelerator.synchronize()
            self._d2h_sources.clear()

    def _flush_pending_small_gathers(self) -> None:
        pending = self._pending_small_gathers
        if not pending:
            return
        self._pending_small_gathers = []
        pending.sort(key=lambda item: item[0])
        world_size = dist.get_world_size()
        prof = self._prof
        t_bg0 = time.perf_counter() if prof is not None else 0.0

        local_sig = [
            (name, tuple(t.to_local().shape), str(t.dtype), tuple(gshape)) for name, t, gshape, _owns in pending
        ]
        all_sigs: list[Any] = [None] * world_size
        dist.all_gather_object(all_sigs, local_sig, group=get_gloo_group())
        same_keys = world_size > 1 and all(sig == local_sig for sig in all_sigs)
        if not same_keys:
            for name, tensor, gshape, owns_data in pending:
                raw = gather_full_param(tensor)
                if not owns_data:
                    self._collected_weights.append((name, self._get_meta_placeholder(raw.shape, raw.dtype), None))
                else:
                    self._copy_owned_to_d2h(name, raw, None, gshape)
            if prof is not None:
                prof["batch_gather_s"] += time.perf_counter() - t_bg0
                prof["n_gathers"] += float(len(pending))
            return

        groups: dict[
            tuple[torch.dtype, int], tuple[Any, list[tuple[str, torch.Tensor, list[int], bool, torch.Size, int]]]
        ] = {}
        for name, tensor, gshape, owns_data in pending:
            assert isinstance(tensor, DTensor)
            local = tensor.to_local()
            pg = tensor.device_mesh.get_group(0)
            gkey = (tensor.dtype, id(pg))
            entry = groups.get(gkey)
            if entry is None:
                entry = (pg, [])
                groups[gkey] = entry
            entry[1].append((name, local, gshape, owns_data, local.shape, int(local.numel())))

        for (dtype, _pg_id), (pg, items) in groups.items():
            parts = [local.contiguous().reshape(-1) for _n, local, _gs, _ow, _ls, numel in items if numel > 0]
            if not parts:
                for name, local, gshape, owns_data, _ls, _numel in items:
                    if not owns_data:
                        self._collected_weights.append((name, self._get_meta_placeholder(gshape, dtype), None))
                    else:
                        empty = torch.empty(gshape, dtype=dtype, device=local.device)
                        self._copy_owned_to_d2h(name, empty, None, gshape)
                continue
            flat_in = torch.cat(parts)
            flat_out = torch.empty((world_size, flat_in.numel()), dtype=dtype, device=flat_in.device)
            dist.all_gather_into_tensor(flat_out, flat_in, group=pg)
            del flat_in, parts
            off = 0
            for name, _local, gshape, owns_data, local_shape, numel in items:
                if not owns_data:
                    self._collected_weights.append((name, self._get_meta_placeholder(gshape, dtype), None))
                elif numel == 0:
                    empty = torch.empty(gshape, dtype=dtype, device=flat_out.device)
                    self._copy_owned_to_d2h(name, empty, None, gshape)
                else:
                    full = (
                        flat_out[:, off : off + numel].contiguous().reshape(world_size, *local_shape).reshape(gshape)
                    )
                    self._copy_owned_to_d2h(name, full, None, gshape)
                off += numel
            del flat_out
        if prof is not None:
            prof["batch_gather_s"] += time.perf_counter() - t_bg0
            prof["n_gathers"] += float(len(groups))

    def send_bucket(self, bucket: list[tuple[str, torch.Tensor]]) -> None:
        if self._iter_t0 is None:
            self._iter_t0 = time.perf_counter()
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        prof = self._prof
        cache_meta = _env_flag("TPU_DELTA_CACHE_SHARD_META")
        batch_small = _env_flag("TPU_DELTA_BATCH_SMALL_GATHERS")
        for name, tensor in bucket:
            if name in self._seen_names:
                raise ValueError(f"[tpu-delta] duplicate weight name {name!r} emitted within one sync")
            self._seen_names.add(name)
            if tensor.dtype in _UNSUPPORTED_QUANT_DTYPES:
                raise ValueError(f"[tpu-delta] unsupported quantized tensor dtype {tensor.dtype} for {name!r}")
            if tensor.is_meta:
                self._collected_weights.append((name, tensor, None))
                continue

            t_sm0 = time.perf_counter() if prof is not None else 0.0
            global_shape = list(tensor.shape)
            is_dtensor = isinstance(tensor, DTensor)
            cache_key: tuple[Any, ...] | None = None
            cached: tuple[_ShardBlock | None, bool] | None = None
            if cache_meta and is_dtensor:
                cache_key = (name, tensor.shape, tensor.dtype, repr(tensor.placements), id(tensor.device_mesh))
                cached = self._shard_meta_cache.get(cache_key)
            if cached is not None:
                block, owns_data = cached
            else:
                block = _fsdp_shard_block(tensor)
                # TP-sharded non-expert receivers slice on dim=0; gather non-zero-dim shards only
                # for tensors that qualify for TP sharding under at least one engine's tp_size.
                if (
                    block is not None
                    and block.dim != 0
                    and any(
                        _is_tp_sharded_non_expert(name, global_shape, tensor.element_size(), tp)
                        for tp in self._engine_tp_sizes.values()
                    )
                ):
                    block = None
                # All ranks participate in manifest validation and send DONE, including replicas with no data.
                owns_data = _owns_shard(tensor) if block is not None else rank == _replicated_owner(name, world_size)
                if cache_key is not None:
                    self._shard_meta_cache[cache_key] = (block, owns_data)
            if prof is not None:
                prof["shard_meta_s"] += time.perf_counter() - t_sm0

            if block is not None:
                raw = tensor.to_local()
            else:
                nbytes = math.prod(global_shape) * tensor.element_size()
                if batch_small and nbytes <= _SMALL_GATHER_MAX_BYTES and is_dtensor:
                    if all(isinstance(p, Replicate) for p in tensor.placements):
                        raw = tensor.to_local()
                        if not owns_data:
                            self._collected_weights.append(
                                (name, self._get_meta_placeholder(raw.shape, raw.dtype), None)
                            )
                            continue
                        self._copy_owned_to_d2h(name, raw, None, global_shape)
                        continue
                    local_preview = tensor.to_local()
                    placement = tensor.placements[0] if tensor.device_mesh.ndim == 1 else None
                    if (
                        world_size > 1
                        and tensor.device_mesh.ndim == 1
                        and tensor.device_mesh.size(0) == world_size
                        and getattr(placement, "is_shard", None)
                        is not None  # config-access-exempt: DTensor Placement API check across test stubs
                        and placement.is_shard(0)
                        and len(global_shape) >= 1
                        and global_shape[0] % world_size == 0
                        and local_preview.device.type != "cpu"
                    ):
                        self._pending_small_gathers.append((name, tensor, global_shape, owns_data))
                        continue
                t_g0 = time.perf_counter() if prof is not None else 0.0
                raw = gather_full_param(tensor)
                if prof is not None:
                    prof["n_gathers"] += 1.0
                    gkey = "gather_qkv_s" if nbytes >= _SMALL_GATHER_MAX_BYTES else "gather_small_s"
                    prof[gkey] += time.perf_counter() - t_g0

            if not owns_data:
                self._collected_weights.append((name, self._get_meta_placeholder(raw.shape, raw.dtype), block))
                continue
            self._copy_owned_to_d2h(name, raw, block, global_shape)

    def invalidate_baseline(self) -> None:
        """Call on every rank after draining a transfer if publication is uncertain."""
        self._manifest_cache.clear()
        if self._sender is not None:
            self._sender.close()
            self._sender = None
        if self._coordinator is not None:
            self._coordinator.close()
            self._coordinator = None
        self._iter_included_towers = True

    def _get_sender(self) -> Sender:
        if self._sender is None:
            self._sender = Sender(
                rank=dist.get_rank() if dist.is_initialized() else 0,
                world_size=dist.get_world_size() if dist.is_initialized() else 1,
                timeout_s=self.args.update_weight_engine_request_timeout,
                expert_layout=self._expert_layout,
                numa_cfg=self._numa_cfg,
            )
        return self._sender

    def _commit_transfer(self, plan: TransferPlan, result: SendResult) -> None:
        with agree_on_failure_context(context="[tpu-delta] commit local mirrors"):
            assert self._sender is not None
            if self._coordinator is not None:
                self._coordinator.commit(plan)
            self._sender.commit(plan, result)

    def _collect_encode_jobs(
        self, local_weights: list[_LocalWeight], *, rank: int, all_endpoints: Sequence[dict[str, Any]]
    ):
        return self._get_sender()._collect_encode_jobs(local_weights, rank=rank, all_endpoints=all_endpoints)

    def _encode_and_send(
        self,
        local_weights: list[_LocalWeight],
        plan: TransferPlan,
        *,
        prof_out: dict[str, float] | None = None,
    ) -> SendResult:
        send_error: BaseException | None = None
        result: SendResult | None = None
        try:
            result = self._get_sender().send(local_weights, plan, prof_out=prof_out)
        except BaseException as exc:  # noqa: BLE001
            send_error = exc

        # Agree across all ranks before rank 0 triggers install().
        t_gl0 = time.perf_counter() if prof_out is not None else 0.0
        send_ok = torch.tensor([int(send_error is None)], dtype=torch.int32)
        dist.all_reduce(send_ok, op=dist.ReduceOp.MIN, group=get_gloo_group())
        if prof_out is not None:
            prof_out["gloo_s"] += time.perf_counter() - t_gl0
        if not send_ok.item():
            with agree_on_failure_context(context="[tpu-delta] encode and send shards"):
                if send_error is not None:
                    raise send_error
            raise RuntimeError("[tpu-delta] a peer trainer rank failed while sending TBD1 shards")
        assert result is not None
        return result

    def _record_metrics(
        self,
        *,
        rank: int,
        target_version: int,
        is_full: bool,
        t0: float,
        t_iter: float,
        t_prep: float,
        t_enc: float,
        t_send: float,
        t_inst: float,
        raw_bytes: int,
        wire_bytes: int,
        dirty_shards: int,
        prof: dict[str, float] | None = None,
    ) -> None:
        egress = int(prof["egress_bytes"]) if prof is not None else 0
        counts = torch.tensor([raw_bytes, wire_bytes, dirty_shards, egress], dtype=torch.int64)
        dist.all_reduce(counts, group=get_gloo_group())
        tot_raw, tot_wire, tot_dirty, tot_egress = counts.tolist()
        prof_max: dict[str, float] | None = None
        snd_diag_recs: list[Any] | None = None
        if prof is not None:
            vec = torch.tensor([prof[k] for k in _PROF_KEYS], dtype=torch.float64)
            dist.all_reduce(vec, op=dist.ReduceOp.MAX, group=get_gloo_group())
            node_idx = self._numa_cfg.node if self._numa_cfg is not None else (0 if (rank % 8) < 4 else 1)
            local_rec = (
                socket.gethostname(),
                int(node_idx),
                int(rank),
                float(prof["send_call_s"]),
                float(prof["enc_wait_s"]),
                float(prof["diff_emit_s"]),
                float(prof["gloo_s"]),
                float(prof["ws_d2h_s"]),
            )
            gathered: list[Any] = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, local_rec, group=get_gloo_group())
            if rank == 0:
                prof_max = dict(zip(_PROF_KEYS, vec.tolist(), strict=True))
                snd_diag_recs = gathered
        if rank != 0:
            return
        total_s = t_inst - t0
        if prof is not None:
            self.update_weight_metrics["tpu_delta/trainer_payload_bytes"] = float(tot_egress)
            logger.info("[tpu-delta-egress] v=%d trainer_payload_bytes=%d", target_version, tot_egress)
        self.update_weight_metrics.update(
            {
                "tpu_delta/is_full": float(is_full),
                "tpu_delta/iter_d2h_s": t_iter - t0,
                "tpu_delta/prep_s": t_prep - t_iter,
                "tpu_delta/encode_s": t_enc - t_prep,
                "tpu_delta/send_s": t_send - t_enc,
                "tpu_delta/install_s": t_inst - t_send,
                "tpu_delta/total_transfer_s": total_s,
                "tpu_delta/raw_bytes": float(tot_raw),
                "tpu_delta/wire_bytes": float(tot_wire),
                "tpu_delta/dirty_shards": float(tot_dirty),
            }
        )
        logger.info(
            "[tpu-delta] v=%d full=%s total=%.3fs (d2h=%.3fs enc=%.3fs send=%.3fs inst=%.3fs) "
            "wire=%.3fMB/%.3fMB (%.1fx) dirty=%d",
            target_version,
            is_full,
            total_s,
            t_iter - t0,
            t_enc - t_prep,
            t_send - t_enc,
            t_inst - t_send,
            tot_wire / 1e6,
            tot_raw / 1e6,
            tot_raw / max(tot_wire, 1),
            tot_dirty,
        )
        if prof is not None and prof_max is not None:
            logger.info(
                "[tpu-delta-prof] v=%d r0=(%s) max=(%s)",
                target_version,
                _format_prof_summary(prof),
                _format_prof_summary(prof_max),
            )
            if snd_diag_recs is not None:
                logger.info("%s", _format_snd_diag(target_version, snd_diag_recs))
            if prof["pt_n"] > 0 or self._expert_layout != _EXPERT_LAYOUT_ROW_MAJOR:
                logger.info(
                    "[tpu-delta-pretiled] v=%d layout=%s n_experts=%d pt_d2h=%.3fs pt_mb=%.1f max_pt_d2h=%.3fs",
                    target_version,
                    self._expert_layout,
                    int(prof["pt_n"]),
                    prof["pt_d2h_s"],
                    prof["pt_bytes"] / 1e6,
                    prof_max["pt_d2h_s"],
                )

    def _open_engine_session(self, session: _EngineSession) -> None:
        maybe_pause_engines(self.args, session.cells)
        begin_weight_update(session.cells, self._selector, sync_base=True)
        if any(u.is_errored for u in session.cells):
            raise RuntimeError("[tpu-delta] pause or begin failed")
        session.opened = True

    def _close_engine_session(self, session: _EngineSession, *, weight_version: int) -> None:
        updated = [u for u in session.cells if not u.is_errored]
        if not updated:
            raise RuntimeError("[tpu-delta] the weight sync reached no rollout engine")
        end_weight_update(updated)
        if any(u.is_errored for u in updated):
            raise RuntimeError("[tpu-delta] end_weight_update failed")
        set_weight_version(updated, weight_version)
        if any(u.is_errored for u in updated):
            raise RuntimeError("[tpu-delta] set_weight_version failed")
        session.resume_attempted = True
        maybe_resume_engines(self.args, updated)
        if any(u.is_errored for u in updated):
            raise RuntimeError("[tpu-delta] resume failed")
        session.closed = True

    def _quarantine_failed_cells(self, cells: Sequence[_RolloutCellUpdater]) -> None:
        self._quarantined.update((u.cell_id, self._target_snapshot.get(u.cell_id)) for u in cells if u.is_errored)

    def _abandon_engine_session(self, session: _EngineSession) -> None:
        if session.abandoned or session.closed:
            return
        session.abandoned = True
        if session.opened and not session.install_issued:
            # No model was written. Only resume after the old session is known to have closed.
            try:
                healthy = [u for u in session.cells if not u.is_errored]
                # A failed cell may still have an open session even if every peer closes.
                self._quarantine_failed_cells(session.cells)
                end_weight_update(healthy)
                if not any(u.is_errored for u in healthy):
                    session.resume_attempted = True
                    maybe_resume_engines(self.args, healthy)
                    if not any(u.is_errored for u in healthy):
                        return
            except Exception:
                logger.warning("[tpu-delta] could not unwind engine session safely", exc_info=True)
        # A lost acknowledgement can mean a partial begin, install or resume. Invalidate by generation
        # even when FT is disabled and mark_errored would just rethrow the original error.
        self._quarantined.update((u.cell_id, self._target_snapshot.get(u.cell_id)) for u in session.cells)
        if session.resume_attempted:
            try:
                maybe_pause_engines(self.args, session.cells)
            except Exception:
                logger.error("[tpu-delta] failed to re-pause quarantined rollout engines", exc_info=True)
        if "weight_update" in self.args.ft_components:
            for updater in session.cells:
                updater.mark_errored(RuntimeError("[tpu-delta] uncertain weight session, replace engine"))

    def _can_relay_full(self, updaters: list[_RolloutCellUpdater]) -> bool:
        return self._coordinator is not None and self._coordinator.can_relay_full([u.cell_id for u in updaters])

    def _start_bg_delta(
        self,
        *,
        local_weights: list[_LocalWeight],
        rank: int,
        sync_meta: TransferPlan,
        session: _EngineSession | None,
        t0: float,
        t_iter: float,
        t_prep: float,
    ) -> None:
        stream_id = sync_meta["stream_id"]
        target_version: int = sync_meta["target_version"]
        bg_sync_id: int = sync_meta["bg_sync_id"]
        controller_address: str = sync_meta["controller_address"]
        world_size = dist.get_world_size()
        timeout_s = float(self.args.update_weight_engine_request_timeout)
        weight_version = self._current_weight_version
        registrar = self._registrar if rank == 0 else None
        cancel_event = threading.Event()
        bg_prof = dict(self._prof) if self._prof is not None else None

        self._bg_error = None

        self._bg_plan = sync_meta
        self._bg_result = None
        self._bg_timings = {}
        self._bg_prof = None

        def _worker() -> None:
            t_bg0 = time.perf_counter()
            reported = False
            try:
                t_enc0 = time.perf_counter()

                assert self._sender is not None
                result = self._sender.send(local_weights, sync_meta, cancel_event=cancel_event, prof_out=bg_prof)
                if cancel_event.is_set():
                    return
                t_enc = t_enc0
                t_send = time.perf_counter()
                bg_payload = {
                    "stream_id": stream_id,
                    "bg_sync_id": bg_sync_id,
                    "target_version": target_version,
                    "rank": rank,
                    "ok": True,
                    "error": None,
                }
                if rank == 0:
                    assert registrar is not None
                    registrar.record_bg_done(bg_payload)
                else:
                    _post_bg_json(controller_address, "/bg_done", bg_payload, timeout_s=timeout_s)
                reported = True

                t_inst = t_send
                t_fin = t_send
                if rank == 0:
                    assert session is not None and registrar is not None
                    registrar.wait_for_bg_done(
                        bg_sync_id, set(range(world_size)), timeout_s=timeout_s, target_version=target_version
                    )
                    if cancel_event.is_set():
                        return
                    session.install_issued = True

                    assert self._coordinator is not None
                    self._coordinator.install(sync_meta)
                    t_inst = time.perf_counter()
                    self._close_engine_session(session, weight_version=weight_version)
                    t_fin = time.perf_counter()

                self._bg_result = result
                self._bg_prof = bg_prof
                if rank == 0:
                    self._bg_timings = {
                        "tpu_delta/bg_encode_s": t_enc - t_enc0,
                        "tpu_delta/bg_send_s": t_send - t_enc,
                        "tpu_delta/bg_install_s": t_inst - t_send,
                        "tpu_delta/bg_finalize_s": t_fin - t_inst,
                        "tpu_delta/bg_total_s": t_fin - t_bg0,
                    }
            except BaseException as exc:  # noqa: BLE001 — surfaced on every rank in wait_pending_sync
                if cancel_event.is_set():
                    return
                self._bg_error = exc
                if not reported:
                    err_payload = {
                        "stream_id": stream_id,
                        "bg_sync_id": bg_sync_id,
                        "target_version": target_version,
                        "rank": rank,
                        "ok": False,
                        "error": str(exc),
                    }
                    try:
                        if rank == 0 and registrar is not None:
                            registrar.record_bg_done(err_payload)
                        elif rank != 0:
                            _post_bg_json(controller_address, "/bg_done", err_payload, timeout_s=min(10.0, timeout_s))
                    except Exception:
                        pass
                if rank == 0 and session is not None:
                    self._abandon_engine_session(session)
                logger.error("[tpu-delta] v=%d background transfer failed: %s", target_version, exc, exc_info=True)

        thread = threading.Thread(target=_worker, name=f"tpu-delta-bg-{target_version}", daemon=True)
        try:
            thread.start()
        except BaseException:
            if rank == 0 and session is not None:
                self._abandon_engine_session(session)
            raise
        self._bg_thread = thread
        self._bg_cancel_event = cancel_event
        self._has_pending_sync = True
        if rank == 0:
            t_end = time.perf_counter()
            self.update_weight_metrics.update(
                {
                    "tpu_delta/wait_prev_s": self._last_wait_prev_s,
                    "tpu_delta/iter_d2h_s": t_iter - t0,
                    "tpu_delta/prep_s": t_prep - t_iter,
                    "tpu_delta/exposed_s": t_end - t0,
                }
            )
            logger.info(
                "[tpu-delta] v=%d async-dispatched exposed=%.3fs (wait_prev=%.3fs d2h=%.3fs prep=%.3fs)",
                target_version,
                t_end - t0,
                self._last_wait_prev_s,
                t_iter - t0,
                t_prep - t_iter,
            )

    def after_base_weights(self) -> None:
        if self._numa_cfg is not None:
            _apply_numa_to_thread(self._numa_cfg, False)
        t0 = self._iter_t0 if self._iter_t0 is not None else time.perf_counter()
        rank = dist.get_rank()
        prof = self._prof
        begun = False
        session: _EngineSession | None = None
        try:
            self._flush_pending_small_gathers()
            t_ds0 = time.perf_counter() if prof is not None else 0.0
            with agree_on_failure_context(context="[tpu-delta] d2h sync"):
                self._get_sender()
                if self._pending_pretiled_d2h:
                    self._flush_pending_pretiled_d2h()
                if self._pending_ws_d2h:
                    self._flush_pending_ws_d2h()
                if self._pending_raw_d2h:
                    self._flush_pending_raw_d2h()
                elif self._d2h_sources and torch.accelerator.is_available():
                    torch.accelerator.synchronize()
            if prof is not None:
                prof["d2h_sync_s"] = time.perf_counter() - t_ds0
            self._d2h_sources.clear()
            t_so0 = time.perf_counter() if prof is not None else 0.0
            local_weights = sorted(self._collected_weights, key=lambda item: item[0])
            if prof is not None:
                prof["sort_s"] = time.perf_counter() - t_so0
            t_iter = time.perf_counter()
            weight_shapes, weight_dtypes, placement = gather_manifest(
                local_weights, group=get_gloo_group(), include_placement=True, cache=self._manifest_cache
            )
            if prof is not None:
                prof["manifest_s"] = time.perf_counter() - t_iter

            meta_obj: list[TransferPlan | None] = [None]
            begun = True
            with agree_on_failure_context(context="[tpu-delta] prepare engines"):
                if rank == 0:
                    session = _EngineSession(
                        cells=[u for u in self.cell_updaters_of_cell_id.values() if not u.is_errored]
                    )
                    if not session.cells:
                        raise RuntimeError("[tpu-delta] no healthy rollout engines available for weight sync")
                    self._open_engine_session(session)
                    meta_obj[0] = self._prepare_engines(
                        weight_shapes=weight_shapes, weight_dtypes=weight_dtypes, placement=placement
                    )
            dist.broadcast_object_list(meta_obj, src=0, group=get_gloo_group())
            sync_meta = meta_obj[0]
            assert sync_meta is not None
            target_version: int = sync_meta["target_version"]
            is_full: bool = sync_meta["is_full"]
            if is_full and not self._iter_included_towers:
                raise RuntimeError(
                    "[tpu-delta] full re-anchor requested on a sync that skipped checkpoint towers "
                    "(TPU_DELTA_SKIP_TOWERS=1); retry sync with include_checkpoint_towers=True"
                )
            t_prep = time.perf_counter()

            if self._return_after_d2h and not is_full:
                with agree_on_failure_context(context="[tpu-delta] start background transfer"):
                    self._start_bg_delta(
                        local_weights=local_weights,
                        rank=rank,
                        sync_meta=sync_meta,
                        session=session,
                        t0=t0,
                        t_iter=t_iter,
                        t_prep=t_prep,
                    )
                return
            t_enc = time.perf_counter()

            result = self._encode_and_send(local_weights, sync_meta, prof_out=prof)
            _, raw_bytes, wire_bytes, dirty_shards = result
            t_send = time.perf_counter()

            with agree_on_failure_context(context="[tpu-delta] install"):
                if rank == 0:
                    assert session is not None
                    session.install_issued = True
                    assert self._coordinator is not None
                    self._coordinator.install(sync_meta)
                    self._close_engine_session(session, weight_version=self._current_weight_version)
            t_inst = time.perf_counter()

            self._commit_transfer(sync_meta, result)
        except BaseException:
            # Stop any background worker launched on this rank before unwinding session/state on partial failure.
            if self._bg_cancel_event is not None:
                self._bg_cancel_event.set()
                if rank == 0 and self._registrar is not None:
                    self._registrar.shutdown()
            if self._bg_thread is not None:
                self._bg_thread.join()
                self._bg_thread = None
            self._bg_cancel_event = None
            self._bg_error = None

            self._bg_plan = None
            self._bg_result = None
            self._bg_timings = {}
            self._bg_prof = None
            self._has_pending_sync = False
            if session is not None:
                self._abandon_engine_session(session)
            if begun:
                # Re-init receivers on retry so any stuck _active_sync is discarded cleanly.
                self.invalidate_baseline()
            raise
        finally:
            self._d2h_sources.clear()
            self._pending_raw_d2h.clear()
            self._pending_pretiled_d2h.clear()
            self._collected_weights.clear()
            self._pending_small_gathers.clear()
            self._seen_names.clear()
            self._iter_t0 = None
            self._prof = None

        self._record_metrics(
            rank=rank,
            target_version=target_version,
            is_full=is_full,
            t0=t0,
            t_iter=t_iter,
            t_prep=t_prep,
            t_enc=t_enc,
            t_send=t_send,
            t_inst=t_inst,
            raw_bytes=raw_bytes,
            wire_bytes=wire_bytes,
            dirty_shards=dirty_shards,
            prof=prof,
        )

    def _dispatch(self, handler: str, payloads: dict[str, dict[str, Any]]) -> list[str]:
        updaters = [self.cell_updaters_of_cell_id[cell] for cell in payloads]
        if handler == "tpu_delta.install" and any(u.is_errored for u in updaters):
            raise RuntimeError("a prepared rollout engine failed before installation")
        alive = _call_engines(updaters, handler, lambda u: payloads[u.cell_id], flush_cache=False)
        self._quarantine_failed_cells(updaters)
        return [u.cell_id for u in alive]

    def _prepare_engines(
        self,
        *,
        weight_shapes: dict[str, list[int]],
        weight_dtypes: dict[str, str],
        placement: dict[str, tuple],
    ) -> TransferPlan:
        updaters = [u for u in self.cell_updaters_of_cell_id.values() if not u.is_errored]
        if not updaters:
            raise RuntimeError("[tpu-delta] no rollout engines available for weight sync")

        if self._coordinator is None:
            self._coordinator = Coordinator(
                bind_ip=NodeProbeMixin._get_node_ip(),
                world_size=dist.get_world_size(),
                engine_tp_sizes=self._engine_tp_sizes,
                dispatch=self._dispatch,
                allow_partial_prepare="weight_update" in self.args.ft_components,
                timeout_s=self.args.update_weight_engine_request_timeout,
                registration_timeout_s=self._registration_timeout_s,
                expert_layout=self._expert_layout,
            )
        return self._coordinator.prepare(
            weight_shapes=weight_shapes,
            weight_dtypes=weight_dtypes,
            placement=placement,
            active_cells=[u.cell_id for u in updaters],
            may_skip=None if self._iter_included_towers else self._frozen_towers.__contains__,
        )


def _format_snd_diag(version: int, records: Sequence[tuple[str, int, int, float, float, float, float, float]]) -> str:
    """Summarize per-socket and per-host maxes for snd/ew/de/gloo/ws_d2h (no overhead when PROF=0)."""

    def _max_group(rows: Sequence[tuple[str, int, int, float, float, float, float, float]]) -> str:
        if not rows:
            return "none"
        s = max(rows, key=lambda r: r[3])
        e = max(rows, key=lambda r: r[4])
        d = max(rows, key=lambda r: r[5])
        g = max(rows, key=lambda r: r[6])
        w = max(rows, key=lambda r: r[7])
        return (
            f"snd={s[3]:.3f}/r{s[2]} ew={e[4]:.3f}/r{e[2]} "
            f"de={d[5]:.3f}/r{d[2]} gloo={g[6]:.3f}/r{g[2]} ws={w[7]:.3f}/r{w[2]}"
        )

    r0 = next((r for r in records if r[2] == 0), None)
    r0_str = (
        f"snd={r0[3]:.3f} ew={r0[4]:.3f} de={r0[5]:.3f} gloo={r0[6]:.3f} ws={r0[7]:.3f}" if r0 is not None else "none"
    )
    n0 = [r for r in records if r[1] == 0]
    n1 = [r for r in records if r[1] == 1]
    by_host: dict[str, list[tuple[str, int, int, float, float, float, float, float]]] = defaultdict(list)
    for r in records:
        by_host[r[0]].append(r)
    host_parts = [f"h{idx}={host}({_max_group(by_host[host])})" for idx, host in enumerate(sorted(by_host))]
    return (
        f"[tpu-delta-snd-diag] v={version} r0=({r0_str}) "
        f"N0_max=({_max_group(n0)}) N1_max=({_max_group(n1)}) "
        f"hosts=[{' '.join(host_parts)}]"
    )


def _format_prof_summary(p: dict[str, float]) -> str:
    return (
        f"pre={p['pre_sync_s']:.3f}s sm={p['shard_meta_s']:.3f}s "
        f"gqkv={p['gather_qkv_s']:.3f}s gsm={p['gather_small_s']:.3f}s "
        f"bg={p['batch_gather_s']:.3f}s ng={int(p['n_gathers'])} "
        f"ctg={p['contig_copy_s']:.3f}s/{p['contig_bytes'] / 1e6:.1f}MB "
        f"pin={p['pin_alloc_s']:.3f}s "
        f"d2h_e={p['d2h_experts_s']:.3f}s d2h_t={p['d2h_towers_s']:.3f}s d2h_o={p['d2h_other_s']:.3f}s "
        f"dsync={p['d2h_sync_s']:.3f}s rd2h={p['raw_d2h_s']:.3f}s/{int(p['n_raw_d2h'])} "
        f"fb_d2h={int(p['n_fb_d2h'])} "
        f"ws_d2h={p['ws_d2h_s']:.3f}s ws_bind={p['ws_d2h_bind_s']:.3f}s "
        f"ws_unbind={p['ws_d2h_unbind_s']:.3f}s ws_chunks={int(p['ws_d2h_chunks'])} "
        f"ws_fb={int(p['n_ws_d2h_fb'])} pt_n={int(p['pt_n'])} pt_d2h={p['pt_d2h_s']:.3f}s "
        f"pt_mb={p['pt_bytes'] / 1e6:.1f} sort={p['sort_s']:.3f}s man={p['manifest_s']:.3f}s "
        f"col={p['collect_s']:.3f}s ew={p['enc_wait_s']:.3f}s hdr={p['hdr_s']:.3f}s "
        f"snd={p['send_call_s']:.3f}s done={p['done_send_s']:.3f}s pj={p['pool_join_s']:.3f}s "
        f"gloo={p['gloo_s']:.3f}s wr={int(p['n_write_calls'])} mr={int(p['max_routes_per_key'])} "
        f"sl={p['slice_copy_s']:.3f}s co={p['codec_s']:.3f}s "
        f"(de={p['diff_emit_s']:.3f}s zc={p['zstd_comp_s']:.3f}s su={p['snap_upd_s']:.3f}s) "
        f"ad={p['adler_s']:.3f}s "
        f"u/f/d={int(p['n_unchanged'])}/{int(p['n_full_raw'])}/{int(p['n_delta'])}"
    )


def _assert_engines_serve_bf16(cell_updaters_of_cell_id: dict) -> None:
    for cell_id, updater in cell_updaters_of_cell_id.items():
        server_info = updater.submit_client_call("get_server_info").result()
        if server_info is None:
            raise RuntimeError(f"tpu-delta could not read get_server_info() from cell {cell_id}")
        quantization = server_info.get("quantization")
        if quantization is not None:
            raise ValueError(
                f"tpu-delta requires unquantized BF16 rollout engines, but cell {cell_id} serves "
                f"--quantization {quantization!r}"
            )
        # The receiver checks the resolved model dtype when the server reports "auto".
        dtype = server_info.get("dtype")
        if dtype not in (None, "auto", "bfloat16", "bf16", "torch.bfloat16"):
            raise ValueError(f"tpu-delta requires a BF16 rollout model, but cell {cell_id} serves --dtype {dtype!r}")
