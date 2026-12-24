"""Cross-slice BF16-to-BF16 gap-byteplane delta weight transfer protocol (TBD1 v1).

Each trainer rank D2Hs its local FSDP/EP shards into host DRAM, encodes changed BF16
elements as idempotent ``GAP_BP_ZSTD1`` frames (falling back to ``FULL_RAW`` for sync 0,
non-BF16 tensors such as FP32 GDN ``A_log``/``dt_bias``, or when compressed bytes are not
smaller), and streams each unique encoded shard once over direct TCP to every rollout
engine rank whose mirror holds an overlapping slice. Control orchestration reuses
``/plugin_weight_update`` (``tpu_delta.init_receiver`` / ``begin_receive`` / ``install``).
"""

from __future__ import annotations

import ctypes
import hmac
import importlib.util
import json
import logging
import math
import os
import platform
import queue
import random
import re
import socket
import threading
import time
import urllib.error
import urllib.request
import uuid
import weakref
import zlib
from argparse import Namespace
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate

from miles.backends.fsdp_utils.dtensor import gather_full_param
from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.protocols.tpu_sync import (
    _call_engines,
    _engine_job_name,
    _fsdp_shard_block,
    _full_shape,
    _gather_and_validate_manifest,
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
from miles.utils.disk_delta import NUM_WORKERS
from miles.utils.distributed_utils import agree_on_failure_context, get_gloo_group
from miles.utils.gap_byteplane import (
    ENCODING_FULL_RAW,
    ENCODING_UNCHANGED,
    FULL_BASE_VERSION,
    MSG_RELAY_DONE,
    MSG_RELAY_SHARD,
    MSG_SHARD,
    MSG_SYNC_DONE,
    RELAY_HOPS_STRUCT,
    SYNC_DONE_STRUCT,
    adler32_u32,
    encode_gap_byteplane_zstd,
    encode_gap_byteplane_zstd_fused_ptr,
    encode_shard_header,
    is_equal_u8,
    pack_frame_prefix,
    prewarm_c_codec,
    stream_id_to_bytes,
    write_frame,
    write_frame_prepacked,
)
from miles.utils.misc import NodeProbeMixin

logger = logging.getLogger(__name__)

_GROUPED_EXPERT_RE = re.compile(r"\.experts\.(gate_up_proj|down_proj)$")
_GROUPED_EXPERT_BIAS_RE = re.compile(r"\.experts\.(gate_up_proj_bias|down_proj_bias)$")
# Must match sglang_tpu.rl.weight_sync.tpu_sync_receiver._MIN_TP_SHARD_BYTES.
_MIN_TP_SHARD_BYTES = 1024 * 1024
_UNSUPPORTED_QUANT_DTYPES = tuple(
    dt
    for name in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz")
    if (dt := getattr(torch, name, None)) is not None  # config-access-exempt: runtime torch dtype probe
)

_MAX_REG_BODY_BYTES = 1 << 20
_SMALL_GATHER_MAX_BYTES = 1 << 20
_DEFAULT_ENC_WORKERS = int(os.environ.get("TPU_DELTA_ENCODE_WORKERS") or str(min(16, NUM_WORKERS)))
_DEFAULT_INFLIGHT = int(os.environ.get("TPU_DELTA_INFLIGHT") or str(max(_DEFAULT_ENC_WORKERS * 2, 32)))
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
)


_WS_D2H_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")
_TOWER_KEY_PARTS = ("visual", "audio")
_DEFAULT_WS_CHUNK_BYTES = 4 << 30
_EXPERT_LAYOUT_ROW_MAJOR = "row_major"
_EXPERT_LAYOUT_TILED = "tiled_8x128_2x1"
_VALID_EXPERT_LAYOUTS = (_EXPERT_LAYOUT_ROW_MAJOR, _EXPERT_LAYOUT_TILED)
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


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0") == "1"


def _env_flag_default(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip() == "1"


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


def _env_opt_positive_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    value = int(raw)
    if value <= 0:
        raise ValueError(f"[tpu-delta] {name} must be a positive integer, got {raw!r}")
    return value


def _env_nonneg_int(name: str, default: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    value = int(raw)
    if value < 0:
        raise ValueError(f"[tpu-delta] {name} must be a non-negative integer, got {raw!r}")
    return value


_MPOL_PREFERRED = 1
_SYS_SET_MEMPOLICY_BY_ARCH = {
    "x86_64": 238,
    "amd64": 238,
    "aarch64": 237,
    "arm64": 237,
}
_NUMA_TLS = threading.local()


class _NumaPinConfig:
    __slots__ = ("node", "node_cpus", "enc_cpus", "phys_only")

    def __init__(self, node: int, node_cpus: frozenset[int], enc_cpus: frozenset[int], phys_only: bool) -> None:
        self.node = node
        self.node_cpus = node_cpus
        self.enc_cpus = enc_cpus
        self.phys_only = phys_only


def _parse_cpulist(spec: str) -> list[int]:
    cpus: list[int] = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"[tpu-delta-numa] invalid cpulist range {part!r}")
            cpus.extend(range(lo, hi + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def _discover_numa_nodes(sys_node_root: str = "/sys/devices/system/node") -> list[int]:
    online_path = os.path.join(sys_node_root, "online")
    if os.path.exists(online_path):
        with open(online_path, encoding="utf-8") as f:
            nodes = _parse_cpulist(f.read())
        if nodes:
            return nodes
    if os.path.isdir(sys_node_root):
        found = [int(name[4:]) for name in os.listdir(sys_node_root) if name.startswith("node") and name[4:].isdigit()]
        if found:
            return sorted(found)
    return []


def _select_physical_cpus(cpus: frozenset[int], sys_cpu_root: str = "/sys/devices/system/cpu") -> frozenset[int]:
    seen_groups: set[tuple[int, ...]] = set()
    phys: list[int] = []
    for cpu in sorted(cpus):
        sib_path = os.path.join(sys_cpu_root, f"cpu{cpu}", "topology", "thread_siblings_list")
        try:
            with open(sib_path, encoding="utf-8") as f:
                sibs = tuple(_parse_cpulist(f.read()))
        except OSError:
            return cpus
        if not sibs:
            return cpus
        if sibs not in seen_groups:
            seen_groups.add(sibs)
            phys.append(cpu)
    return frozenset(phys) if phys else cpus


def _resolve_numa_node(rank: int) -> tuple[int, int, int]:
    """Return ``(node, local_rank, local_world_size)`` for ``rank``."""
    raw_map = os.environ.get("TPU_DELTA_NUMA_MAP", "").strip()
    if raw_map:
        node_map = [int(x.strip()) for x in raw_map.split(",") if x.strip()]
        if not node_map or any(n < 0 for n in node_map):
            raise ValueError(f"[tpu-delta-numa] invalid TPU_DELTA_NUMA_MAP={raw_map!r}")
        local_world = len(node_map)
        raw_lr = os.environ.get("LOCAL_RANK", "").strip()
        local_rank = int(raw_lr) if raw_lr else (rank % local_world)
        if not 0 <= local_rank < local_world:
            raise ValueError(
                f"[tpu-delta-numa] local_rank={local_rank} out of bounds for TPU_DELTA_NUMA_MAP len={local_world}"
            )
        return node_map[local_rank], local_rank, local_world
    nodes = _discover_numa_nodes()
    if not nodes:
        raise RuntimeError("[tpu-delta-numa] no NUMA nodes found under /sys/devices/system/node")
    local_world = _env_opt_positive_int("LOCAL_WORLD_SIZE") or 8
    raw_lr = os.environ.get("LOCAL_RANK", "").strip()
    local_rank = int(raw_lr) if raw_lr else (rank % local_world)
    if local_rank < 0:
        raise ValueError(f"[tpu-delta-numa] invalid local_rank={local_rank}")
    local_idx = local_rank % local_world
    node_idx = min((local_idx * len(nodes)) // local_world, len(nodes) - 1)
    return nodes[node_idx], local_rank, local_world


def _build_numa_pin_config(rank: int, enc_workers: int) -> tuple[_NumaPinConfig, int, int] | None:
    if not _env_flag("TPU_DELTA_NUMA_PIN"):
        return None
    node, local_rank, local_world = _resolve_numa_node(rank)
    cpulist_path = f"/sys/devices/system/node/node{node}/cpulist"
    with open(cpulist_path, encoding="utf-8") as f:
        raw_cpus = frozenset(_parse_cpulist(f.read()))
    if hasattr(os, "sched_getaffinity"):  # config-access-exempt: Linux-only affinity API absent on macOS dev hosts
        allowed = os.sched_getaffinity(0)
        node_cpus = raw_cpus & allowed
    else:
        node_cpus = raw_cpus
    if not node_cpus:
        raise RuntimeError(f"[tpu-delta-numa] NUMA node {node} has no allowed CPUs (raw={len(raw_cpus)})")
    phys_cpus = _select_physical_cpus(node_cpus)
    phys_only = len(phys_cpus) >= max(1, enc_workers)
    enc_cpus = phys_cpus if phys_only else node_cpus
    return (
        _NumaPinConfig(node=node, node_cpus=node_cpus, enc_cpus=enc_cpus, phys_only=phys_only),
        local_rank,
        local_world,
    )


def _set_mempolicy_preferred(node: int) -> tuple[bool, str]:
    """Best-effort per-thread ``set_mempolicy(MPOL_PREFERRED, {node})`` (fail-soft if blocked)."""
    if os.uname().sysname != "Linux":
        return False, f"unsupported_os:{os.uname().sysname}"
    word_bits = ctypes.sizeof(ctypes.c_ulong) * 8
    n_words = (node // word_bits) + 1
    mask = (ctypes.c_ulong * n_words)()
    mask[node // word_bits] = 1 << (node % word_bits)
    maxnode = ctypes.c_ulong(n_words * word_bits + 1)
    try:
        libnuma = ctypes.CDLL("libnuma.so.1", use_errno=True)
        ctypes.set_errno(0)
        rc = libnuma.set_mempolicy(_MPOL_PREFERRED, mask, maxnode)
        if rc == 0:
            return True, "libnuma"
        err = ctypes.get_errno()
        return False, f"libnuma_errno={err}({os.strerror(err)})"
    except OSError:
        pass
    arch = platform.machine().lower()
    sys_nr = _SYS_SET_MEMPOLICY_BY_ARCH.get(arch)
    if sys_nr is None:
        return False, f"unsupported_arch:{arch}"
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        ctypes.set_errno(0)
        rc = libc.syscall(ctypes.c_long(sys_nr), ctypes.c_int(_MPOL_PREFERRED), mask, maxnode)
        if rc == 0:
            return True, f"syscall({sys_nr})"
        err = ctypes.get_errno()
        return False, f"syscall_errno={err}({os.strerror(err)})"
    except OSError as exc:
        return False, f"libc_error:{exc}"


def _apply_numa_to_thread(cfg: _NumaPinConfig, is_encoder: bool) -> tuple[bool, bool, str]:
    """Apply NUMA CPU affinity and MPOL_PREFERRED to the calling thread once per config."""
    target_cpus = cfg.enc_cpus if is_encoder else cfg.node_cpus
    state = (cfg.node, target_cpus)
    prev = getattr(_NUMA_TLS, "applied", None)  # config-access-exempt: threading.local lazy slot initialization
    if prev == state:
        return True, True, "cached"
    aff_ok = False
    aff_detail = "unavailable"
    if hasattr(os, "sched_setaffinity"):  # config-access-exempt: Linux-only affinity API absent on macOS dev hosts
        try:
            os.sched_setaffinity(0, target_cpus)
            aff_ok = True
            aff_detail = "ok"
        except OSError as exc:
            aff_detail = f"errno={exc.errno}({exc.strerror})"
    mp_ok, mp_detail = _set_mempolicy_preferred(cfg.node)
    if aff_ok and mp_ok:
        _NUMA_TLS.applied = state
    return aff_ok, mp_ok, f"aff={aff_detail},mp={mp_detail}"


def _install_payload(target_version: int, timeout_s: float) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "target_version": target_version,
        "timeout_s": timeout_s,
    }
    h2d_chunk_bytes = _env_opt_positive_int("TPU_DELTA_H2D_CHUNK_BYTES")
    if h2d_chunk_bytes is not None:
        payload["h2d_chunk_bytes"] = h2d_chunk_bytes
    return payload


def _new_prof_dict() -> dict[str, float]:
    return {k: 0.0 for k in _PROF_KEYS}


def _d2h_bucket_key(name: str, global_shape: list[int]) -> str:
    if _is_grouped_expert(name, global_shape) or ".experts." in name:
        return "d2h_experts_s"
    if _is_tower_key(name):
        return "d2h_towers_s"
    return "d2h_other_s"


def _replicated_owner(name: str, world_size: int) -> int:
    """Deterministically spread unsharded/replicated tensors across trainer ranks."""
    return (zlib.crc32(name.encode("utf-8")) & 0xFFFFFFFF) % world_size


_SliceKey = tuple[str, tuple[int, int, int] | None]
_EncodeKey = tuple[str, tuple[int, int, int] | None, tuple[int, int, int] | None]
_EncodedShard = tuple[_EncodeKey, _SliceKey, np.ndarray, int, bytes | None, int, int]


def _is_grouped_expert(name: str, global_shape: list[int]) -> bool:
    ndim = len(global_shape)
    return (ndim == 3 and _GROUPED_EXPERT_RE.search(name) is not None) or (
        ndim == 2 and _GROUPED_EXPERT_BIAS_RE.search(name) is not None
    )


def _is_tp_sharded_non_expert(
    name: str,
    global_shape: list[int],
    dtype_nbytes: int,
    tp_size: int,
) -> bool:
    return (
        not _is_grouped_expert(name, global_shape)
        and tp_size > 1
        and len(global_shape) >= 1
        and global_shape[0] % tp_size == 0
        and math.prod(global_shape) * dtype_nbytes >= _MIN_TP_SHARD_BYTES
    )


def _require_non_bool_int(body: dict[str, Any], field: str, *, min_value: int = 0) -> int:
    value = body.get(field)
    if type(value) is not int or value < min_value:
        raise ValueError(f"[tpu-delta] registration field {field!r} must be an int >= {min_value}, got {value!r}")
    return value


class _EngineSession:
    """One weight-update session owned by UpdateWeightTpuDelta when return-after-d2h is enabled."""

    def __init__(self, cells: list[_RolloutCellUpdater]) -> None:
        self.cells = cells
        self.begin_attempted = False
        self.install_issued = False
        self.closed = False
        self.abandoned = False


class _RegistryHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    # Avoid Python <3.15's default listen backlog of 5 dropping /bg_done bursts at large trainer counts.
    request_queue_size = max(socket.SOMAXCONN, 1024)


def _parse_host_port(addr: str) -> tuple[str, int]:
    """Parse ``host:port`` or ``[ipv6]:port`` with strict decimal port bounds."""
    if not isinstance(addr, str) or ":" not in addr:
        raise ValueError(f"[tpu-delta] invalid data_addr={addr!r}")
    if addr.startswith("["):
        end_bracket = addr.find("]:")
        if end_bracket < 0:
            raise ValueError(f"[tpu-delta] invalid data_addr={addr!r}")
        host = addr[1:end_bracket]
        port_s = addr[end_bracket + 2 :]
    else:
        host, port_s = addr.rsplit(":", 1)
        if ":" in host:
            raise ValueError(f"[tpu-delta] invalid data_addr={addr!r}")
    if not host or host.strip() != host or any(ch.isspace() or ch in "[]" for ch in host):
        raise ValueError(f"[tpu-delta] invalid host in data_addr={addr!r}")
    if not port_s.isascii() or not port_s.isdigit():
        raise ValueError(f"[tpu-delta] invalid port in data_addr={addr!r}")
    port = int(port_s)
    if not 1 <= port <= 65535:
        raise ValueError(f"[tpu-delta] invalid port in data_addr={addr!r}")
    return host, port


def _format_host_port(host: str, port: int) -> str:
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def _post_bg_json(
    controller_address: str,
    path: str,
    payload: dict[str, Any],
    *,
    timeout_s: float,
    max_attempts: int = 5,
) -> dict[str, Any]:
    url = f"http://{controller_address}{path}"
    data = json.dumps(payload).encode("utf-8")
    deadline = time.monotonic() + timeout_s
    last_exc: BaseException | None = None
    for attempt in range(max_attempts):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=remaining) as resp:
                raw = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"[tpu-delta] POST {url} returned HTTP {resp.status}")
                return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError:
            raise
        except (OSError, TimeoutError, urllib.error.URLError) as exc:
            last_exc = exc
            remaining = deadline - time.monotonic()
            if attempt + 1 >= max_attempts or remaining <= 0:
                break
            delay = min(2.0, 0.1 * (2**attempt)) + random.uniform(0.0, 0.1)
            time.sleep(min(delay, remaining))
    if last_exc is not None:
        raise last_exc
    raise TimeoutError(f"[tpu-delta] POST {url} timed out after {timeout_s}s")


class _RegistrationServer:
    """Rank-0 HTTP registry where rollout TP/EP ranks register and background senders report completion."""

    def __init__(self, bind_ip: str, *, stream_id: str) -> None:
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._stream_id = stream_id
        self._lock = threading.Lock()
        self._bg_cond = threading.Condition(self._lock)
        self._closing = False
        self._endpoints: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
        self._errors: dict[str, ValueError] = {}
        self._bg_done: dict[int, dict[int, tuple[bool, str | None]]] = defaultdict(dict)
        registry_ref = weakref.ref(self)

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                if self.path not in ("/register", "/bg_done"):
                    self.send_response(404)
                    self.end_headers()
                    return
                registry = registry_ref()
                if registry is None:
                    self.send_response(503)
                    self.end_headers()
                    return
                authenticated = False
                job_key = "__unknown__"
                try:
                    raw_len = self.headers.get("Content-Length", "")
                    length = int(raw_len)
                    if not 0 <= length <= _MAX_REG_BODY_BYTES:
                        raise ValueError(f"[tpu-delta] invalid Content-Length={length}")
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    if not isinstance(body, dict):
                        raise ValueError("[tpu-delta] registration body must be a JSON object")
                    registry._verify_stream_id(body)
                    authenticated = True
                    if self.path == "/register":
                        raw_job = body.get("job_name")
                        if isinstance(raw_job, str) and raw_job:
                            job_key = raw_job
                        registry.record(body)
                    elif self.path == "/bg_done":
                        registry.record_bg_done(body)
                except ValueError as exc:
                    # Only authenticated /register errors abort wait_for_engines(); stray POSTs return 400.
                    if authenticated and self.path == "/register":
                        registry._set_error(job_key, exc)
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(str(exc).encode("utf-8"))
                    return
                self.send_response(200)
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        bind_host = bind_ip.strip("[]")
        server_cls = (
            type("_IPv6RegistryHTTPServer", (_RegistryHTTPServer,), {"address_family": socket.AF_INET6})
            if ":" in bind_host
            else _RegistryHTTPServer
        )
        self._server = server_cls((bind_host, 0), _Handler)
        host, port = self._server.server_address[:2]
        self.address = _format_host_port(host, port)
        self._thread = threading.Thread(target=self._server.serve_forever, name="tpu-delta-registry", daemon=True)
        self._thread.start()

    def _verify_stream_id(self, body: dict[str, Any]) -> None:
        raw_sid = body.get("stream_id")
        if not isinstance(raw_sid, str) or not hmac.compare_digest(
            raw_sid.encode("utf-8", "surrogatepass"),
            self._stream_id.encode("utf-8", "surrogatepass"),
        ):
            raise ValueError("[tpu-delta] registration stream_id mismatch")

    def _set_error(self, job_name: str, exc: ValueError) -> None:
        with self._lock:
            self._errors.setdefault(job_name, exc)

    def record(self, body: dict[str, Any]) -> None:
        self._verify_stream_id(body)
        job_name = body.get("job_name")
        data_addr = body.get("data_addr")
        if not isinstance(job_name, str) or not job_name:
            raise ValueError(f"[tpu-delta] invalid registration job_name={job_name!r}")
        _parse_host_port(data_addr)
        tp_size = _require_non_bool_int(body, "tp_size", min_value=1)
        tp_rank = _require_non_bool_int(body, "tp_rank", min_value=0)
        ep_size = _require_non_bool_int(body, "ep_size", min_value=1)
        ep_rank = _require_non_bool_int(body, "ep_rank", min_value=0)
        tp_shard_non_expert = body.get("tp_shard_non_expert", False)
        if not isinstance(tp_shard_non_expert, bool):
            raise ValueError(
                f"[tpu-delta] registration field 'tp_shard_non_expert' must be a bool, got {tp_shard_non_expert!r}"
            )
        supports_relay = body.get("supports_relay", False)
        if not isinstance(supports_relay, bool):
            raise ValueError(f"[tpu-delta] registration field 'supports_relay' must be a bool, got {supports_relay!r}")
        expert_layout = body.get("expert_layout", _EXPERT_LAYOUT_ROW_MAJOR)
        if not isinstance(expert_layout, str) or expert_layout not in _VALID_EXPERT_LAYOUTS:
            raise ValueError(
                f"[tpu-delta] registration field 'expert_layout' must be one of {_VALID_EXPERT_LAYOUTS}, "
                f"got {expert_layout!r}"
            )
        if tp_rank >= tp_size:
            raise ValueError(f"[tpu-delta] invalid tp_rank={tp_rank} for tp_size={tp_size} in {job_name}")
        if ep_rank >= ep_size:
            raise ValueError(f"[tpu-delta] invalid ep_rank={ep_rank} for ep_size={ep_size} in {job_name}")
        entry = {
            "data_addr": data_addr,
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "ep_rank": ep_rank,
            "ep_size": ep_size,
            "tp_shard_non_expert": tp_shard_non_expert,
            "supports_relay": supports_relay,
            "expert_layout": expert_layout,
        }
        with self._lock:
            existing = self._endpoints[job_name].get(tp_rank)
            if existing is not None and existing != entry:
                raise ValueError(
                    f"[tpu-delta] conflicting re-registration for {job_name} tp_rank={tp_rank}: "
                    f"existing={existing} new={entry}"
                )
            if ep_size > 1:
                for other_tp, other in self._endpoints[job_name].items():
                    if other_tp != tp_rank and other["ep_rank"] == ep_rank:
                        raise ValueError(
                            f"[tpu-delta] duplicate ep_rank={ep_rank} in {job_name} (tp_rank {other_tp} and {tp_rank})"
                        )
            self._endpoints[job_name][tp_rank] = entry

    def wait_for_engines(
        self,
        expected_tp_sizes: dict[str, int],
        *,
        timeout_s: float,
    ) -> dict[str, list[dict[str, Any]]]:
        deadline = time.perf_counter() + timeout_s
        while True:
            with self._lock:
                for job in expected_tp_sizes:
                    if job in self._errors:
                        raise self._errors[job]
                if "__unknown__" in self._errors:
                    raise self._errors.pop("__unknown__")
                for job, expected_tp in expected_tp_sizes.items():
                    entries = self._endpoints.get(job, {})
                    for tp_rank, entry in entries.items():
                        if entry["tp_size"] != expected_tp:
                            raise ValueError(
                                f"[tpu-delta] job {job} tp_rank={tp_rank} registered tp_size={entry['tp_size']}, "
                                f"expected {expected_tp}"
                            )
                missing = [
                    job
                    for job, expected_tp in expected_tp_sizes.items()
                    if set(self._endpoints.get(job, {}).keys()) != set(range(expected_tp))
                ]
                if not missing:
                    return {
                        job: [self._endpoints[job][r] for r in range(expected_tp)]
                        for job, expected_tp in expected_tp_sizes.items()
                    }
            if time.perf_counter() > deadline:
                raise TimeoutError(f"[tpu-delta] rollout endpoints failed to register in {timeout_s}s: {missing}")
            time.sleep(0.05)

    def record_bg_done(self, body: dict[str, Any]) -> None:
        self._verify_stream_id(body)
        bg_sync_id = _require_non_bool_int(body, "bg_sync_id", min_value=1)
        _require_non_bool_int(body, "target_version", min_value=1)
        rank = _require_non_bool_int(body, "rank", min_value=0)
        ok = body.get("ok")
        if not isinstance(ok, bool):
            raise ValueError(f"[tpu-delta] bg_done field 'ok' must be a bool, got {ok!r}")
        error = body.get("error")
        if error is not None and not isinstance(error, str):
            raise ValueError(f"[tpu-delta] bg_done field 'error' must be str or None, got {error!r}")
        entry = (ok, error)
        with self._lock:
            existing = self._bg_done[bg_sync_id].get(rank)
            if existing is not None and existing != entry:
                raise ValueError(
                    f"[tpu-delta] conflicting bg_done for bg_sync_id={bg_sync_id} rank={rank}: "
                    f"existing={existing} new={entry}"
                )
            self._bg_done[bg_sync_id][rank] = entry
            self._bg_cond.notify_all()

    def wait_for_bg_done(
        self,
        bg_sync_id: int,
        expected_ranks: set[int],
        *,
        timeout_s: float,
        target_version: int | None = None,
    ) -> None:
        label = f"v={target_version}" if target_version is not None else f"bg_sync_id={bg_sync_id}"
        deadline = time.monotonic() + timeout_s
        with self._lock:
            while True:
                reports = self._bg_done.get(bg_sync_id, {})
                for r, (ok, err) in reports.items():
                    if not ok:
                        raise RuntimeError(f"[tpu-delta] background sender rank {r} failed for {label}: {err}")
                if reports.keys() >= expected_ranks:
                    return
                if self._closing:
                    raise RuntimeError(f"[tpu-delta] registry closed while waiting for bg_done {label}")
                rem = deadline - time.monotonic()
                if rem <= 0:
                    missing = sorted(expected_ranks - reports.keys())
                    raise TimeoutError(
                        f"[tpu-delta] timed out after {timeout_s}s waiting for bg_done {label} "
                        f"from ranks {missing[:8]}"
                    )
                self._bg_cond.wait(timeout=rem)

    def clear_bg_sync(self, bg_sync_id: int) -> None:
        with self._lock:
            self._bg_done.pop(bg_sync_id, None)

    def drop_job(self, job_name: str) -> None:
        with self._lock:
            self._endpoints.pop(job_name, None)
            self._errors.pop(job_name, None)

    def shutdown(self) -> None:
        with self._lock:
            self._closing = True
            self._bg_cond.notify_all()
        server, self._server = self._server, None
        if server is None:
            return
        if threading.current_thread() is not self._thread:
            try:
                server.shutdown()
            except Exception:
                pass
        try:
            server.server_close()
        except Exception:
            pass


def _owns_shard(tensor: DTensor) -> bool:
    """Select one copy of each shard, independent of mesh dimension order and global rank order."""
    coordinate = tensor.device_mesh.get_coordinate()
    assert coordinate is not None
    return all(
        index == 0
        for index, placement in zip(coordinate, tensor.placements, strict=True)
        if isinstance(placement, Replicate)
    )


def _route_dim0_target(
    *,
    name: str,
    local_tensor: torch.Tensor,
    block: _ShardBlock | None,
    global_shape: list[int],
    ep: dict[str, Any],
    size_key: str,
    rank_key: str,
    label: str,
) -> tuple[str, tuple[int, int, int] | None, tuple[int, int, int] | None] | None:
    if block is not None and block.dim != 0:
        raise ValueError(
            f"[tpu-delta] {label} {name!r} is sharded on dim={block.dim}, "
            f"but {size_key} rollout receivers require dim=0 sharding"
        )
    group_size = int(ep[size_key])
    group_rank = int(ep[rank_key])
    if global_shape[0] % group_size != 0:
        raise ValueError(
            f"[tpu-delta] {label} {name!r} dim 0 = {global_shape[0]} not divisible by {size_key} = {group_size}"
        )
    src_len = int(local_tensor.shape[0])
    src_lo = 0 if block is None else block.index * src_len
    src_hi = src_lo + src_len
    dst_len = global_shape[0] // group_size
    dst_lo = group_rank * dst_len
    dst_hi = dst_lo + dst_len
    ov_lo = max(src_lo, dst_lo)
    ov_hi = min(src_hi, dst_hi)
    if ov_lo >= ov_hi:
        return None
    ov_len = ov_hi - ov_lo
    src_slice = None if (ov_lo == src_lo and ov_len == src_len) else (0, ov_lo - src_lo, ov_len)
    dst_slice = None if (ov_lo == dst_lo and ov_len == dst_len) else (0, ov_lo - dst_lo, ov_len)
    return (ep["data_addr"], src_slice, dst_slice)


def _route_shard(
    *,
    name: str,
    local_tensor: torch.Tensor,
    block: _ShardBlock | None,
    global_shape: list[int],
    rank: int,
    endpoints: Sequence[dict[str, Any]],
    world_size: int = 1,
) -> list[tuple[str, tuple[int, int, int] | None, tuple[int, int, int] | None]]:
    """Return ``(data_addr, src_dim0_slice, dst_slice)`` targets for this rank's shard."""
    if (
        local_tensor.is_meta
        or (block is None and rank != _replicated_owner(name, world_size))
        or local_tensor.numel() == 0
    ):
        return []
    grouped = _is_grouped_expert(name, global_shape)
    replicated_dst = (
        None
        if block is None
        else (block.dim, block.index * int(local_tensor.shape[block.dim]), int(local_tensor.shape[block.dim]))
    )
    dtype_nbytes = local_tensor.element_size()
    routes = []
    for ep in endpoints:
        if grouped and int(ep["ep_size"]) > 1:
            target = _route_dim0_target(
                name=name,
                local_tensor=local_tensor,
                block=block,
                global_shape=global_shape,
                ep=ep,
                size_key="ep_size",
                rank_key="ep_rank",
                label="grouped expert tensor",
            )
            if target is not None:
                routes.append(target)
        elif ep["tp_shard_non_expert"] and _is_tp_sharded_non_expert(
            name, global_shape, dtype_nbytes, int(ep["tp_size"])
        ):
            target = _route_dim0_target(
                name=name,
                local_tensor=local_tensor,
                block=block,
                global_shape=global_shape,
                ep=ep,
                size_key="tp_size",
                rank_key="tp_rank",
                label="TP-sharded non-expert tensor",
            )
            if target is not None:
                routes.append(target)
        else:
            routes.append((ep["data_addr"], None, replicated_dst))
    return routes


def _slice_to_u8(tensor: torch.Tensor, src_slice: tuple[int, int, int] | None) -> np.ndarray:
    view = tensor if src_slice is None else tensor.narrow(*src_slice)
    contig = view.contiguous()
    # Keep an owned copy so previous-step snapshots never alias reusable staging buffers.
    return contig.reshape(-1).view(torch.uint8).numpy().copy()


def _view_bf16_strided_args(view: torch.Tensor) -> tuple[torch.Tensor, int, int, int, int]:
    """Return ``(keepalive_tensor, base_ptr, n_rows, row_elems, row_stride_bytes)`` without unnecessary copy."""
    if view.is_contiguous():
        row_elems = int(view.numel())
        return view, view.data_ptr(), 1, row_elems, row_elems * 2
    if view.ndim == 2 and view.stride(1) == 1 and view.stride(0) >= view.shape[1]:
        return view, view.data_ptr(), int(view.shape[0]), int(view.shape[1]), int(view.stride(0)) * 2
    if (
        view.ndim == 3
        and view.stride(2) == 1
        and view.stride(1) == view.shape[2]
        and view.stride(0) >= view.shape[1] * view.shape[2]
    ):
        row_elems = int(view.shape[1]) * int(view.shape[2])
        return view, view.data_ptr(), int(view.shape[0]), row_elems, int(view.stride(0)) * 2
    contig = view.contiguous()
    row_elems = int(contig.numel())
    return contig, contig.data_ptr(), 1, row_elems, row_elems * 2


def _encode_one_task(
    *,
    name: str,
    dtype_name: str,
    global_shape: list[int],
    local_tensor: torch.Tensor,
    src_slice: tuple[int, int, int] | None,
    dst_slice: tuple[int, int, int] | None,
    old_u8: np.ndarray | None,
    is_full: bool,
    skip_unchanged_copy: bool = False,
    fused_encode: bool = False,
    prof: bool = False,
) -> tuple[
    _SliceKey, np.ndarray, int, bytes | None, int, int, tuple[float, float, float, float, float, float, str] | None
]:
    """Encode one unique ``(name, src_slice)`` chunk without eagerly copying ``FULL_RAW`` payloads."""
    if (
        fused_encode
        and not is_full
        and old_u8 is not None
        and old_u8.flags.writeable
        and local_tensor.dtype == torch.bfloat16
        and local_tensor.device.type == "cpu"
        and dtype_name.removeprefix("torch.") == "bfloat16"
    ):
        t0 = time.perf_counter() if prof else 0.0
        view = local_tensor if src_slice is None else local_tensor.narrow(*src_slice)
        keepalive, base_ptr, n_rows, row_elems, row_stride_bytes = _view_bf16_strided_args(view)
        t_prep = time.perf_counter() if prof else 0.0
        nbytes = n_rows * row_elems * 2
        prof_times = [0.0, 0.0, 0.0] if prof else None
        fused_used = False
        try:
            encoding, body = encode_gap_byteplane_zstd_fused_ptr(
                old_u8,
                base_ptr,
                n_rows=n_rows,
                row_elems=row_elems,
                new_row_stride_bytes=row_stride_bytes,
                dtype_name=dtype_name,
                update_old=True,
                allow_empty_raw=True,
                prof_times=prof_times,
            )
            fused_used = True
        except RuntimeError:
            # C codec unavailable (no mutation happened); fall through to non-fused path.
            fused_used = False
        if fused_used:
            del keepalive
            t_after = time.perf_counter() if prof else 0.0
            sl_s = (t_prep - t0) if prof else 0.0
            de_s, zc_s, su_s = prof_times if prof_times is not None else (0.0, 0.0, 0.0)
            co_s = (t_after - t_prep) if prof else 0.0
            if encoding == ENCODING_UNCHANGED:
                enc_prof = (sl_s, co_s, de_s, zc_s, su_s, 0.0, "unchanged") if prof else None
                return (name, src_slice), old_u8, ENCODING_UNCHANGED, None, 0, nbytes, enc_prof
            if encoding == ENCODING_FULL_RAW:
                # old_u8 was updated in place to match the new tensor bytes.
                checksum = adler32_u32(old_u8)
                enc_prof = (sl_s, co_s, de_s, zc_s, su_s, time.perf_counter() - t_after, "full_raw") if prof else None
                return (name, src_slice), old_u8, ENCODING_FULL_RAW, None, checksum, nbytes, enc_prof
            checksum = adler32_u32(body)
            enc_prof = (sl_s, co_s, de_s, zc_s, su_s, time.perf_counter() - t_after, "delta") if prof else None
            return (name, src_slice), old_u8, encoding, body, checksum, nbytes, enc_prof

    if skip_unchanged_copy and not is_full and old_u8 is not None:
        t0 = time.perf_counter() if prof else 0.0
        view = local_tensor if src_slice is None else local_tensor.narrow(*src_slice)
        if view.is_contiguous():
            view_u8 = view.reshape(-1).view(torch.uint8).numpy()
            if is_equal_u8(old_u8, view_u8):
                # Return old_u8 (owned snapshot), never view_u8 which aliases reusable _d2h_buffers.
                enc_prof = (0.0, time.perf_counter() - t0, 0.0, 0.0, 0.0, 0.0, "unchanged") if prof else None
                return (name, src_slice), old_u8, ENCODING_UNCHANGED, None, 0, int(view_u8.size), enc_prof

    t0 = time.perf_counter() if prof else 0.0
    new_u8 = _slice_to_u8(local_tensor, src_slice)
    t1 = time.perf_counter() if prof else 0.0
    nbytes = int(new_u8.size)
    if is_full or old_u8 is None:
        # Defer FULL_RAW payload framing to _send_shards so peak DRAM avoids duplicating every shard.
        checksum = adler32_u32(new_u8)
        enc_prof = (t1 - t0, 0.0, 0.0, 0.0, 0.0, time.perf_counter() - t1, "full_raw") if prof else None
        return (name, src_slice), new_u8, ENCODING_FULL_RAW, None, checksum, nbytes, enc_prof
    encoding, body = encode_gap_byteplane_zstd(old_u8, new_u8, dtype_name=dtype_name, allow_empty_raw=True)
    t2 = time.perf_counter() if prof else 0.0
    if encoding == ENCODING_UNCHANGED:
        enc_prof = (t1 - t0, t2 - t1, t2 - t1, 0.0, 0.0, 0.0, "unchanged") if prof else None
        return (name, src_slice), old_u8, ENCODING_UNCHANGED, None, 0, nbytes, enc_prof
    if encoding == ENCODING_FULL_RAW:
        checksum = adler32_u32(new_u8)
        enc_prof = (t1 - t0, t2 - t1, t2 - t1, 0.0, 0.0, time.perf_counter() - t2, "full_raw") if prof else None
        return (name, src_slice), new_u8, ENCODING_FULL_RAW, None, checksum, nbytes, enc_prof
    checksum = adler32_u32(body)
    enc_prof = (t1 - t0, t2 - t1, t2 - t1, 0.0, 0.0, time.perf_counter() - t2, "delta") if prof else None
    return (name, src_slice), new_u8, encoding, body, checksum, nbytes, enc_prof


class UpdateWeightTpuDelta(WeightTransferProtocol):
    """Cross-slice BF16-to-BF16 delta weight transfer protocol (TBD1 v1 over TCP)."""

    supports_sender_failover = False
    supports_background_sync = True
    required_placement = WeightUpdatePlacement(gather_pp=False, gather_ep=False, gather_fsdp=False)

    def __init__(self, args: Namespace) -> None:
        super().__init__(args)
        self._registration_timeout_s = args.tpu_sync_registration_timeout
        self._return_after_d2h = bool(args.tpu_sync_return_after_d2h)
        self.use_weight_update_session = not self._return_after_d2h
        self._selector = "all"
        self._current_weight_version = 0
        self._engine_tp_sizes: dict[str, int] = {}
        self._registrar: _RegistrationServer | None = None
        self._stream_id: str = uuid.uuid4().hex
        self._committed_version: int | None = None
        self._registered_cells: set[str] = set()
        self._endpoint_table: dict[str, list[dict[str, Any]]] = {}
        self._prev_slices: dict[_SliceKey, np.ndarray] = {}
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
        self._conns: dict[str, socket.socket] = {}
        self._conns_lock = threading.Lock()
        self._collected_weights: list[_LocalWeight] = []
        self._seen_names: set[str] = set()
        self._shard_meta_cache: dict[tuple[Any, ...], tuple[_ShardBlock | None, bool]] = {}
        self._meta_placeholders: dict[tuple[tuple[int, ...], torch.dtype], torch.Tensor] = {}
        self._pending_small_gathers: list[tuple[str, torch.Tensor, list[int], bool]] = []
        self._iter_included_towers = True
        self._agreed_include_towers: bool | None = None
        self._iter_t0: float | None = None
        self._prof: dict[str, float] | None = None
        self._has_pending_sync = False
        self._bg_thread: threading.Thread | None = None
        self._bg_cancel_event: threading.Event | None = None
        self._bg_error: BaseException | None = None
        self._bg_new_snapshots: dict[_SliceKey, np.ndarray] | None = None
        self._bg_target_version: int | None = None
        self._bg_sync_id: int | None = None
        self._bg_sync_seq = 0
        self._bg_counts: tuple[int, int, int] = (0, 0, 0)
        self._bg_timings: dict[str, float] = {}
        self._bg_prof: dict[str, float] | None = None
        self._last_wait_prev_s = 0.0
        self._numa_cfg: _NumaPinConfig | None = None
        self._sndbuf_logged = False

    @property
    def include_checkpoint_towers(self) -> bool:
        if not _env_flag("TPU_DELTA_SKIP_TOWERS"):
            return True
        if self._agreed_include_towers is not None:
            return self._agreed_include_towers
        return self._committed_version is None or any(
            not u.is_errored and u.cell_id not in self._registered_cells
            for u in getattr(
                self, "cell_updaters_of_cell_id", {}
            ).values()  # config-access-exempt: optional base-class attribute in partial unit-test instances
        )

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
        self._reset_sync_state(reinit_engines=True)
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
        self._agreed_include_towers = None
        self._numa_cfg = None
        self._sndbuf_logged = False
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
        prewarm_c_codec()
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
        registrar, self._registrar = self._registrar, None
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
            self._close_conns()

    def begin_sync(
        self,
        weight_version: int,
        iter_buckets: Callable[..., Iterator[list[tuple[str, torch.Tensor]]]],
    ) -> bool:
        self.wait_pending_sync()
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
        if _env_flag("TPU_DELTA_SKIP_TOWERS"):
            rank = dist.get_rank()
            need_towers = [
                rank == 0
                and (
                    self._committed_version is None
                    or any(
                        not u.is_errored and u.cell_id not in self._registered_cells
                        for u in self.cell_updaters_of_cell_id.values()
                    )
                )
            ]
            dist.broadcast_object_list(need_towers, src=0, group=get_gloo_group())
            self._agreed_include_towers = bool(need_towers[0])
            self._iter_included_towers = self._agreed_include_towers
        else:
            self._agreed_include_towers = None
            self._iter_included_towers = True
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
        new_snapshots, self._bg_new_snapshots = self._bg_new_snapshots, None
        target_version, self._bg_target_version = self._bg_target_version, None
        bg_sync_id, self._bg_sync_id = self._bg_sync_id, None
        raw_bytes, wire_bytes, dirty_shards = self._bg_counts
        self._bg_counts = (0, 0, 0)
        timings, self._bg_timings = self._bg_timings, {}
        bg_prof, self._bg_prof = self._bg_prof, None
        try:
            with agree_on_failure_context(context="[tpu-delta] background transfer"):
                if err is not None:
                    raise err if isinstance(err, Exception) else RuntimeError(f"{type(err).__name__}: {err}") from err
            assert new_snapshots is not None and target_version is not None
            self._prev_slices = new_snapshots
            self._committed_version = target_version
            counts = torch.tensor([raw_bytes, wire_bytes, dirty_shards], dtype=torch.int64)
            dist.all_reduce(counts, group=get_gloo_group())
            tot_raw, tot_wire, tot_dirty = counts.tolist()
            dist.barrier(group=get_gloo_group())
        except BaseException:
            self._reset_sync_state(reinit_engines=True)
            raise
        finally:
            self._has_pending_sync = False
            if rank == 0 and self._registrar is not None and bg_sync_id is not None:
                self._registrar.clear_bg_sync(bg_sync_id)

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

    def _ensure_registrar(self) -> str:
        if self._registrar is None:
            self._registrar = _RegistrationServer(NodeProbeMixin._get_node_ip(), stream_id=self._stream_id)
        return self._registrar.address

    def _close_conns(self) -> None:
        with self._conns_lock:
            socks = list(self._conns.values())
            self._conns.clear()
        for sock in socks:
            try:
                sock.close()
            except Exception:
                pass

    def _reset_sync_state(self, *, reinit_engines: bool) -> None:
        self._committed_version = None
        self._prev_slices.clear()
        self._close_conns()
        if reinit_engines:
            self._registered_cells.clear()
            self._endpoint_table.clear()
            self._agreed_include_towers = None
            self._iter_included_towers = True
            self._stream_id = uuid.uuid4().hex
            # Recycle the registrar on re-init so stray bad POSTs cannot poison retries.
            registrar, self._registrar = self._registrar, None
            if registrar is not None:
                registrar.shutdown()

    def _get_conn(self, data_addr: str) -> socket.socket:
        with self._conns_lock:
            sock = self._conns.get(data_addr)
        if sock is not None:
            return sock
        host, port = _parse_host_port(data_addr)
        new_sock = socket.create_connection((host, port), timeout=self.args.update_weight_engine_request_timeout)
        new_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        req_sndbuf = _env_opt_positive_int("TPU_DELTA_SO_SNDBUF")
        if req_sndbuf is not None:
            new_sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, req_sndbuf)
            if not self._sndbuf_logged:
                self._sndbuf_logged = True
                eff_sndbuf = new_sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
                logger.info(
                    "[tpu-delta-numa] requested SO_SNDBUF=%d effective=%d (kernel doubles & caps at 2*wmem_max)",
                    req_sndbuf,
                    eff_sndbuf,
                )
        new_sock.settimeout(self.args.update_weight_engine_request_timeout)
        with self._conns_lock:
            existing = self._conns.get(data_addr)
            if existing is not None:
                stale = new_sock
                sock = existing
            else:
                self._conns[data_addr] = new_sock
                stale = None
                sock = new_sock
        if stale is not None:
            try:
                stale.close()
            except Exception:
                pass
        return sock

    def _validate_endpoint_modes(self, endpoints: Sequence[dict[str, Any]]) -> None:
        ep_sizes = {int(ep["ep_size"]) for ep in endpoints}
        if len(ep_sizes) > 1:
            raise ValueError(f"[tpu-delta] mixed rollout ep_size values are not supported: {sorted(ep_sizes)}")
        tp_shard_modes = {ep["tp_shard_non_expert"] for ep in endpoints if int(ep["tp_size"]) > 1}
        if len(tp_shard_modes) > 1:
            raise ValueError(
                f"[tpu-delta] mixed rollout tp_shard_non_expert values are not supported: {sorted(tp_shard_modes)}"
            )
        layouts = {ep.get("expert_layout", _EXPERT_LAYOUT_ROW_MAJOR) for ep in endpoints}
        if len(layouts) > 1:
            raise ValueError(f"[tpu-delta] mixed rollout expert_layout values are not supported: {sorted(layouts)}")
        if layouts and next(iter(layouts)) != self._expert_layout:
            raise ValueError(
                f"[tpu-delta] expert_layout mismatch: trainer={self._expert_layout!r} vs engines={sorted(layouts)}"
            )

    def _collect_encode_jobs(
        self,
        local_weights: list[_LocalWeight],
        *,
        rank: int,
        all_endpoints: Sequence[dict[str, Any]],
    ) -> tuple[
        dict[
            _EncodeKey,
            tuple[str, str, list[int], torch.Tensor, tuple[int, int, int] | None, tuple[int, int, int] | None],
        ],
        dict[_EncodeKey, tuple[str, list[int]]],
        dict[_EncodeKey, list[str]],
    ]:
        self._validate_endpoint_modes(all_endpoints)
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        encode_jobs: dict[
            _EncodeKey,
            tuple[str, str, list[int], torch.Tensor, tuple[int, int, int] | None, tuple[int, int, int] | None],
        ] = {}
        meta_by_key: dict[_EncodeKey, tuple[str, list[int]]] = {}
        routes_by_key: dict[_EncodeKey, list[str]] = defaultdict(list)
        for name, local_tensor, block in local_weights:
            gshape = _full_shape(local_tensor, block)
            dtype_name = str(local_tensor.dtype).removeprefix("torch.")
            for addr, src_slice, dst_slice in _route_shard(
                name=name,
                local_tensor=local_tensor,
                block=block,
                global_shape=gshape,
                rank=rank,
                endpoints=all_endpoints,
                world_size=world_size,
            ):
                key = (name, src_slice, dst_slice)
                routes_by_key[key].append(addr)
                if key not in encode_jobs:
                    encode_jobs[key] = (name, dtype_name, gshape, local_tensor, src_slice, dst_slice)
                    meta_by_key[key] = (dtype_name, gshape)
        return encode_jobs, meta_by_key, routes_by_key

    def _encode_and_send_no_gloo(
        self,
        local_weights: list[_LocalWeight],
        *,
        rank: int,
        all_endpoints: Sequence[dict[str, Any]],
        all_addrs: Sequence[str],
        is_full: bool,
        stream_bytes: bytes,
        base_version: int,
        target_version: int,
        relay_hops: int = 0,
        cancel_event: threading.Event | None = None,
        addr_to_group: dict[str, int] | None = None,
        prof_out: dict[str, float] | None = None,
    ) -> tuple[dict[_SliceKey, np.ndarray], int, int, int]:
        """Stream shards over TCP as bounded-in-flight encode jobs finish (zero-copy FULL_RAW)."""
        t_col0 = time.perf_counter() if prof_out is not None else 0.0
        encode_jobs, meta_by_key, routes_by_key = self._collect_encode_jobs(
            local_weights, rank=rank, all_endpoints=all_endpoints
        )
        if prof_out is not None:
            prof_out["collect_s"] += time.perf_counter() - t_col0
            prof_out["max_routes_per_key"] = float(max((len(v) for v in routes_by_key.values()), default=0))
        new_snapshots: dict[_SliceKey, np.ndarray] = {}
        sent_counts = {addr: 0 for addr in all_addrs}
        raw_bytes = 0
        wire_bytes = 0
        dirty_shards = 0
        hops_prefix = RELAY_HOPS_STRUCT.pack(relay_hops) if relay_hops > 0 else b""
        shard_msg_type = MSG_RELAY_SHARD if relay_hops > 0 else MSG_SHARD
        done_msg_type = MSG_RELAY_DONE if relay_hops > 0 else MSG_SYNC_DONE
        skip_unchanged_copy = _env_flag("TPU_DELTA_SKIP_UNCHANGED_COPY")
        fused_encode = _env_flag_default("TPU_DELTA_FUSED_ENCODE", True)
        # Only allow in-place snapshot update when a single encode job reads each (name, src_slice).
        slice_refcounts: dict[_SliceKey, int] = defaultdict(int)
        for _jname, _jdtype, _jgshape, _jtensor, jsrc, _jdst in encode_jobs.values():
            slice_refcounts[(_jname, jsrc)] += 1
        sender_threads = _env_nonneg_int("TPU_DELTA_SENDER_THREADS")
        hoist_hdr = _env_flag("TPU_DELTA_HOIST_HDR") or sender_threads > 0
        use_prof = prof_out is not None

        unique_addrs = sorted(set(all_addrs))
        n_sender_workers = min(sender_threads, len(unique_addrs)) if (sender_threads > 0 and unique_addrs) else 0
        addr_worker: dict[str, int] = {}
        sender_queues: list[queue.Queue[Any]] = []
        sender_pool: list[threading.Thread] = []
        sender_abort = threading.Event()
        sender_error_lock = threading.Lock()
        sender_error: list[BaseException | None] = [None]
        sender_stats: list[list[float]] = []

        def _set_sender_error(exc: BaseException) -> None:
            with sender_error_lock:
                if sender_error[0] is None:
                    sender_error[0] = exc
            sender_abort.set()

        def _check_sender_abort() -> None:
            if cancel_event is not None and cancel_event.is_set():
                return
            with sender_error_lock:
                err = sender_error[0]
            if err is not None:
                raise err

        def _enqueue_sender(wid: int, item: Any) -> bool:
            q = sender_queues[wid]
            while True:
                _check_sender_abort()
                if cancel_event is not None and cancel_event.is_set():
                    return False
                try:
                    q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue

        def _start_sender_workers() -> None:
            # Round-robin each distinct data_addr (socket) across all sender threads so a single
            # engine group never pins all of its rank sockets to one writer thread, while still
            # guaranteeing strict single-thread ownership per TCP socket.
            for idx, addr in enumerate(unique_addrs):
                addr_worker[addr] = idx % n_sender_workers
            qcap = max(16, _DEFAULT_INFLIGHT)
            for wid in range(n_sender_workers):
                q: queue.Queue[Any] = queue.Queue(maxsize=qcap)
                stats = [0.0, 0.0, 0.0]  # [send_call_s, done_send_s, n_write_calls]
                sender_queues.append(q)
                sender_stats.append(stats)

                def _sender_loop(my_q: queue.Queue[Any] = q, my_stats: list[float] = stats) -> None:
                    try:
                        if self._numa_cfg is not None:
                            _apply_numa_to_thread(self._numa_cfg, False)
                        while True:
                            if sender_abort.is_set() or (cancel_event is not None and cancel_event.is_set()):
                                return
                            try:
                                item = my_q.get(timeout=0.1)
                            except queue.Empty:
                                continue
                            if item is None:
                                return
                            kind, addr, head, payload_view, body = item
                            sock = self._get_conn(addr)
                            t_w0 = time.perf_counter() if use_prof else 0.0
                            write_frame_prepacked(sock, head, payload_view, body)
                            if use_prof:
                                dt = time.perf_counter() - t_w0
                                if kind == "shard":
                                    my_stats[0] += dt
                                else:
                                    my_stats[1] += dt
                                my_stats[2] += 1.0
                    except BaseException as exc:  # noqa: BLE001
                        _set_sender_error(exc)

                th = threading.Thread(target=_sender_loop, name=f"tpu-delta-send-{wid}", daemon=True)
                th.start()
                sender_pool.append(th)

        def _stop_sender_workers(*, drain: bool) -> None:
            if not sender_pool:
                return
            if not drain:
                sender_abort.set()
            else:
                for wid in range(len(sender_queues)):
                    if not _enqueue_sender(wid, None):
                        sender_abort.set()
                        break
            for th in sender_pool:
                th.join()
            sender_pool.clear()
            if prof_out is not None and sender_stats:
                prof_out["send_call_s"] += max(s[0] for s in sender_stats)
                prof_out["done_send_s"] += max(s[1] for s in sender_stats)
                prof_out["n_write_calls"] += sum(s[2] for s in sender_stats)

        jobs_iter = iter(encode_jobs.items())
        pending: dict[Any, _EncodeKey] = {}
        numa_cfg = self._numa_cfg
        pool = (
            ThreadPoolExecutor(
                max_workers=_DEFAULT_ENC_WORKERS,
                initializer=_apply_numa_to_thread,
                initargs=(numa_cfg, True),
            )
            if numa_cfg is not None
            else ThreadPoolExecutor(max_workers=_DEFAULT_ENC_WORKERS)
        )
        try:
            if n_sender_workers > 0:
                _start_sender_workers()

            def _fill() -> None:
                while len(pending) < _DEFAULT_INFLIGHT:
                    try:
                        key, (name, dtype_name, gshape, local_tensor, src_slice, dst_slice) = next(jobs_iter)
                    except StopIteration:
                        return
                    fut = pool.submit(
                        _encode_one_task,
                        name=name,
                        dtype_name=dtype_name,
                        global_shape=gshape,
                        local_tensor=local_tensor,
                        src_slice=src_slice,
                        dst_slice=dst_slice,
                        old_u8=self._prev_slices.get((name, src_slice)),
                        is_full=is_full,
                        skip_unchanged_copy=skip_unchanged_copy,
                        fused_encode=fused_encode and slice_refcounts[(name, src_slice)] == 1,
                        prof=use_prof,
                    )
                    pending[fut] = key

            _fill()
            while pending:
                _check_sender_abort()
                if cancel_event is not None and cancel_event.is_set():
                    _stop_sender_workers(drain=False)
                    pool.shutdown(wait=True, cancel_futures=True)
                    return new_snapshots, raw_bytes, wire_bytes, dirty_shards
                t_ew0 = time.perf_counter() if use_prof else 0.0
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                if prof_out is not None:
                    prof_out["enc_wait_s"] += time.perf_counter() - t_ew0
                for fut in done:
                    key = pending.pop(fut)
                    prev_key, new_u8, encoding, body, checksum, nbytes, enc_prof = fut.result()
                    if prof_out is not None and enc_prof is not None:
                        sl_s, co_s, de_s, zc_s, su_s, ad_s, enc_kind = enc_prof
                        prof_out["slice_copy_s"] += sl_s
                        prof_out["codec_s"] += co_s
                        prof_out["diff_emit_s"] += de_s
                        prof_out["zstd_comp_s"] += zc_s
                        prof_out["snap_upd_s"] += su_s
                        prof_out["adler_s"] += ad_s
                        if enc_kind == "unchanged":
                            prof_out["n_unchanged"] += 1.0
                        elif enc_kind == "full_raw":
                            prof_out["n_full_raw"] += 1.0
                        else:
                            prof_out["n_delta"] += 1.0
                    if prev_key not in new_snapshots:
                        new_snapshots[prev_key] = new_u8
                        raw_bytes += nbytes
                    if encoding == ENCODING_UNCHANGED:
                        continue
                    name, _src_slice, dst_slice = key
                    dtype_name, gshape = meta_by_key[key]
                    meta = {
                        "name": name,
                        "dtype": dtype_name,
                        "global_shape": gshape,
                        "slice": list(dst_slice) if dst_slice is not None else None,
                        "encoding": encoding,
                        "adler32": checksum,
                    }
                    shard_body: bytes | memoryview = memoryview(new_u8) if body is None else body
                    body_len = shard_body.nbytes if isinstance(shard_body, memoryview) else len(shard_body)
                    t_h0 = time.perf_counter() if use_prof else 0.0
                    shard_header = encode_shard_header(meta, prefix=hops_prefix)
                    if hoist_hdr:
                        head, payload_view = pack_frame_prefix(
                            msg_type=shard_msg_type,
                            stream_id_bytes=stream_bytes,
                            base_version=base_version,
                            target_version=target_version,
                            payload=shard_header,
                            body_len=body_len,
                        )
                    else:
                        head, payload_view = b"", None
                    if prof_out is not None:
                        prof_out["hdr_s"] += time.perf_counter() - t_h0
                    dirty_shards += 1
                    wire_bytes += len(shard_header) + body_len
                    for addr in routes_by_key[key]:
                        if n_sender_workers > 0:
                            if not _enqueue_sender(
                                addr_worker[addr],
                                ("shard", addr, head, payload_view, shard_body),
                            ):
                                _stop_sender_workers(drain=False)
                                pool.shutdown(wait=True, cancel_futures=True)
                                return new_snapshots, raw_bytes, wire_bytes, dirty_shards
                        else:
                            sock = self._get_conn(addr)
                            t_w0 = time.perf_counter() if use_prof else 0.0
                            if hoist_hdr:
                                write_frame_prepacked(sock, head, payload_view, shard_body)
                            else:
                                write_frame(
                                    sock,
                                    msg_type=shard_msg_type,
                                    stream_id_bytes=stream_bytes,
                                    base_version=base_version,
                                    target_version=target_version,
                                    payload=shard_header,
                                    body=shard_body,
                                )
                            if prof_out is not None:
                                prof_out["send_call_s"] += time.perf_counter() - t_w0
                                prof_out["n_write_calls"] += 1.0
                        sent_counts[addr] += 1
                    del shard_header, shard_body
                _fill()

            for addr, count in sent_counts.items():
                done_payload = SYNC_DONE_STRUCT.pack(rank, count)
                done_bytes = hops_prefix + done_payload if hops_prefix else done_payload
                if n_sender_workers > 0:
                    head, payload_view = pack_frame_prefix(
                        msg_type=done_msg_type,
                        stream_id_bytes=stream_bytes,
                        base_version=base_version,
                        target_version=target_version,
                        payload=done_bytes,
                        body_len=0,
                    )
                    if not _enqueue_sender(
                        addr_worker[addr],
                        ("done", addr, head, payload_view, b""),
                    ):
                        _stop_sender_workers(drain=False)
                        pool.shutdown(wait=True, cancel_futures=True)
                        return new_snapshots, raw_bytes, wire_bytes, dirty_shards
                else:
                    t_d0 = time.perf_counter() if use_prof else 0.0
                    write_frame(
                        self._get_conn(addr),
                        msg_type=done_msg_type,
                        stream_id_bytes=stream_bytes,
                        base_version=base_version,
                        target_version=target_version,
                        payload=done_bytes,
                    )
                    if prof_out is not None:
                        prof_out["done_send_s"] += time.perf_counter() - t_d0
                        prof_out["n_write_calls"] += 1.0
            if n_sender_workers > 0:
                _stop_sender_workers(drain=True)
                _check_sender_abort()
            t_pj0 = time.perf_counter() if use_prof else 0.0
            pool.shutdown(wait=True)
            if prof_out is not None:
                prof_out["pool_join_s"] += time.perf_counter() - t_pj0
        except BaseException:
            _stop_sender_workers(drain=False)
            pool.shutdown(wait=True, cancel_futures=True)
            self._close_conns()
            raise
        return new_snapshots, raw_bytes, wire_bytes, dirty_shards

    def _encode_and_send(
        self,
        local_weights: list[_LocalWeight],
        *,
        rank: int,
        all_endpoints: Sequence[dict[str, Any]],
        all_addrs: Sequence[str],
        is_full: bool,
        stream_bytes: bytes,
        base_version: int,
        target_version: int,
        relay_hops: int = 0,
        addr_to_group: dict[str, int] | None = None,
        prof_out: dict[str, float] | None = None,
    ) -> tuple[dict[_SliceKey, np.ndarray], int, int, int]:
        send_error: BaseException | None = None
        result: tuple[dict[_SliceKey, np.ndarray], int, int, int] | None = None
        try:
            result = self._encode_and_send_no_gloo(
                local_weights,
                rank=rank,
                all_endpoints=all_endpoints,
                all_addrs=all_addrs,
                is_full=is_full,
                stream_bytes=stream_bytes,
                base_version=base_version,
                target_version=target_version,
                relay_hops=relay_hops,
                addr_to_group=addr_to_group,
                prof_out=prof_out,
            )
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
        counts = torch.tensor([raw_bytes, wire_bytes, dirty_shards], dtype=torch.int64)
        dist.all_reduce(counts, group=get_gloo_group())
        tot_raw, tot_wire, tot_dirty = counts.tolist()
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
        try:
            maybe_pause_engines(self.args, session.cells)
            session.begin_attempted = True
            begin_weight_update(session.cells, self._selector, sync_base=True)
        except BaseException:
            self._abandon_engine_session(session)
            raise

    def _close_engine_session(self, session: _EngineSession, *, weight_version: int) -> None:
        updated = [u for u in session.cells if not u.is_errored]
        if not updated:
            raise RuntimeError("[tpu-delta] the weight sync reached no rollout engine")
        end_weight_update(updated)
        set_weight_version(updated, weight_version)
        maybe_resume_engines(self.args, updated)
        session.closed = True

    def _abandon_engine_session(self, session: _EngineSession) -> None:
        if session.abandoned or session.closed:
            return
        session.abandoned = True
        if not session.install_issued:
            if session.begin_attempted:
                try:
                    end_weight_update([u for u in session.cells if not u.is_errored])
                except Exception:
                    logger.warning(
                        "[tpu-delta] best-effort end_weight_update failed while unwinding an earlier error",
                        exc_info=True,
                    )
            try:
                maybe_resume_engines(self.args, session.cells)
            except Exception:
                logger.warning("[tpu-delta] best-effort resume failed while unwinding an earlier error", exc_info=True)
            return
        error = RuntimeError(
            "[tpu-delta] sync failed after install was issued: engines may hold mixed weights and stay paused"
        )
        for updater in session.cells:
            if updater.is_errored:
                continue
            try:
                updater.mark_errored(error)
            except RuntimeError:
                pass

    def _begin_receive_on_engines(
        self,
        updaters: list[_RolloutCellUpdater],
        *,
        base_version: int,
        target_version: int,
        is_full: bool,
        relay_enabled: bool,
    ) -> list[_RolloutCellUpdater]:
        expected_senders = list(range(dist.get_world_size()))
        next_by_cell: dict[str, list[str]] = {}
        if relay_enabled:
            n_eng = len(updaters)
            for idx, u in enumerate(updaters):
                next_eps = self._endpoint_table[updaters[(idx + 1) % n_eng].cell_id]
                next_by_cell[u.cell_id] = [ep["data_addr"] for ep in next_eps]
        return _call_engines(
            updaters,
            "tpu_delta.begin_receive",
            lambda u: {
                "stream_id": self._stream_id,
                "base_version": base_version,
                "target_version": target_version,
                "is_full": is_full,
                "expected_senders": expected_senders,
                "expert_layout": self._expert_layout,
                **({"relay_next_by_tp": next_by_cell[u.cell_id]} if relay_enabled else {}),
            },
            flush_cache=False,
        )

    def _engine_lanes(self, cell_id: str) -> list[tuple[int, int, int, int]]:
        return [
            (int(ep["tp_rank"]), int(ep["tp_size"]), int(ep["ep_rank"]), int(ep["ep_size"]))
            for ep in self._endpoint_table[cell_id]
        ]

    def _can_relay_full(self, updaters: list[_RolloutCellUpdater]) -> bool:
        if len(updaters) < 2:
            return False
        if not all(ep["supports_relay"] for u in updaters for ep in self._endpoint_table[u.cell_id]):
            return False
        ref_lanes = self._engine_lanes(updaters[0].cell_id)
        return all(self._engine_lanes(u.cell_id) == ref_lanes for u in updaters[1:])

    def _start_bg_delta(
        self,
        *,
        local_weights: list[_LocalWeight],
        rank: int,
        sync_meta: dict[str, Any],
        session: _EngineSession | None,
        t0: float,
        t_iter: float,
        t_prep: float,
    ) -> None:
        stream_id = sync_meta["stream_id"]
        stream_bytes = stream_id_to_bytes(stream_id)
        base_version: int = sync_meta["base_version"]
        target_version: int = sync_meta["target_version"]
        bg_sync_id: int = sync_meta["bg_sync_id"]
        endpoint_table: dict[str, list[dict[str, Any]]] = sync_meta["endpoints"]
        controller_address: str = sync_meta["controller_address"]
        all_endpoints = [ep for eps in endpoint_table.values() for ep in eps]
        all_addrs = [ep["data_addr"] for ep in all_endpoints]
        world_size = dist.get_world_size()
        timeout_s = float(self.args.update_weight_engine_request_timeout)
        install_payload = _install_payload(target_version, timeout_s)
        weight_version = self._current_weight_version or target_version
        registrar = self._registrar if rank == 0 else None
        cancel_event = threading.Event()
        bg_prof = dict(self._prof) if self._prof is not None else None

        self._bg_error = None
        self._bg_new_snapshots = None
        self._bg_target_version = target_version
        self._bg_sync_id = bg_sync_id
        self._bg_counts = (0, 0, 0)
        self._bg_timings = {}
        self._bg_prof = None

        def _worker() -> None:
            t_bg0 = time.perf_counter()
            reported = False
            try:
                t_enc0 = time.perf_counter()
                new_snapshots, raw_bytes, wire_bytes, dirty_shards = self._encode_and_send_no_gloo(
                    local_weights,
                    rank=rank,
                    all_endpoints=all_endpoints,
                    all_addrs=all_addrs,
                    is_full=False,
                    stream_bytes=stream_bytes,
                    base_version=base_version,
                    target_version=target_version,
                    cancel_event=cancel_event,
                    prof_out=bg_prof,
                )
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
                    install_updaters = [self.cell_updaters_of_cell_id[cid] for cid in endpoint_table]
                    _call_engines(
                        install_updaters,
                        "tpu_delta.install",
                        lambda _u: dict(install_payload),
                        flush_cache=False,
                    )
                    t_inst = time.perf_counter()
                    self._close_engine_session(session, weight_version=weight_version)
                    t_fin = time.perf_counter()

                self._bg_new_snapshots = new_snapshots
                self._bg_counts = (raw_bytes, wire_bytes, dirty_shards)
                if rank == 0:
                    self._bg_timings = {
                        "tpu_delta/bg_encode_s": t_enc - t_enc0,
                        "tpu_delta/bg_send_s": t_send - t_enc,
                        "tpu_delta/bg_install_s": t_inst - t_send,
                        "tpu_delta/bg_finalize_s": t_fin - t_inst,
                        "tpu_delta/bg_total_s": t_fin - t_bg0,
                    }
                    self._bg_prof = bg_prof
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
            weight_shapes, weight_dtypes = _gather_and_validate_manifest(local_weights)
            if prof is not None:
                prof["manifest_s"] = time.perf_counter() - t_iter

            meta_obj: list[dict[str, Any] | None] = [None]
            begun = True
            with agree_on_failure_context(context="[tpu-delta] prepare engines"):
                if rank == 0:
                    if self._return_after_d2h:
                        session = _EngineSession(
                            cells=[u for u in self.cell_updaters_of_cell_id.values() if not u.is_errored]
                        )
                        if not session.cells:
                            raise RuntimeError("[tpu-delta] no healthy rollout engines available for weight sync")
                        self._open_engine_session(session)
                    meta_obj[0] = self._prepare_engines(weight_shapes=weight_shapes, weight_dtypes=weight_dtypes)
            dist.broadcast_object_list(meta_obj, src=0, group=get_gloo_group())
            sync_meta = meta_obj[0]
            assert sync_meta is not None
            stream_bytes = stream_id_to_bytes(sync_meta["stream_id"])
            base_version: int = sync_meta["base_version"]
            target_version: int = sync_meta["target_version"]
            is_full: bool = sync_meta["is_full"]
            if is_full and not self._iter_included_towers:
                raise RuntimeError(
                    "[tpu-delta] full re-anchor requested on a sync that skipped checkpoint towers "
                    "(TPU_DELTA_SKIP_TOWERS=1); retry sync with include_checkpoint_towers=True"
                )
            endpoint_table: dict[str, list[dict[str, Any]]] = sync_meta["endpoints"]
            relay_root_cell_ids: list[str] | None = sync_meta["relay_root_cell_ids"]
            relay_hops = len(relay_root_cell_ids) - 1 if relay_root_cell_ids is not None else 0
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
            if relay_root_cell_ids is not None:
                root_cell = relay_root_cell_ids[rank % len(relay_root_cell_ids)]
                target_endpoints = endpoint_table[root_cell]
            else:
                target_endpoints = [ep for eps in endpoint_table.values() for ep in eps]
            target_addrs = [ep["data_addr"] for ep in target_endpoints]

            install_payload = _install_payload(target_version, self.args.update_weight_engine_request_timeout)
            if is_full:
                # Drop previous snapshots before full-sync encoding to avoid 4x DRAM peak on re-anchor.
                self._prev_slices.clear()
            t_enc = time.perf_counter()
            new_snapshots, raw_bytes, wire_bytes, dirty_shards = self._encode_and_send(
                local_weights,
                rank=rank,
                all_endpoints=target_endpoints,
                all_addrs=target_addrs,
                is_full=is_full,
                stream_bytes=stream_bytes,
                base_version=base_version,
                target_version=target_version,
                relay_hops=relay_hops,
                prof_out=prof,
            )
            t_send = time.perf_counter()

            with agree_on_failure_context(context="[tpu-delta] install"):
                if rank == 0:
                    if session is not None:
                        session.install_issued = True
                    updaters = [self.cell_updaters_of_cell_id[cell_id] for cell_id in endpoint_table]
                    _call_engines(
                        updaters,
                        "tpu_delta.install",
                        lambda _u: dict(install_payload),
                        flush_cache=False,
                    )
                    if session is not None:
                        self._close_engine_session(
                            session, weight_version=self._current_weight_version or target_version
                        )
            t_inst = time.perf_counter()
            self._prev_slices = new_snapshots
            self._committed_version = target_version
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
            self._bg_new_snapshots = None
            self._bg_target_version = None
            self._bg_sync_id = None
            self._bg_counts = (0, 0, 0)
            self._bg_timings = {}
            self._bg_prof = None
            self._has_pending_sync = False
            if session is not None:
                self._abandon_engine_session(session)
            if begun:
                # Re-init receivers on retry so any stuck _active_sync is discarded cleanly.
                self._reset_sync_state(reinit_engines=True)
            raise
        finally:
            self._d2h_sources.clear()
            self._pending_raw_d2h.clear()
            self._pending_pretiled_d2h.clear()
            self._collected_weights.clear()
            self._pending_small_gathers.clear()
            self._seen_names.clear()
            self._agreed_include_towers = None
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

    def _prepare_engines(
        self,
        *,
        weight_shapes: dict[str, list[int]],
        weight_dtypes: dict[str, str],
    ) -> dict[str, Any]:
        updaters = [u for u in self.cell_updaters_of_cell_id.values() if not u.is_errored]
        if not updaters:
            raise RuntimeError("[tpu-delta] no rollout engines available for weight sync")
        controller_address = self._ensure_registrar()
        need_init = [u for u in updaters if u.cell_id not in self._registered_cells]
        if need_init:
            assert self._registrar is not None
            for u in need_init:
                self._registrar.drop_job(_engine_job_name(u.cell_id))
            need_init = _call_engines(
                need_init,
                "tpu_delta.init_receiver",
                lambda u: {
                    "controller_address": controller_address,
                    "job_name": _engine_job_name(u.cell_id),
                    "stream_id": self._stream_id,
                    "weight_shapes": weight_shapes,
                    "weight_dtypes": weight_dtypes,
                    "tp_shard_non_expert": True,
                    "transfer_timeout_s": self.args.update_weight_engine_request_timeout,
                },
                flush_cache=False,
            )
            expected = {_engine_job_name(u.cell_id): self._engine_tp_sizes[u.cell_id] for u in need_init}
            registered = self._registrar.wait_for_engines(expected, timeout_s=self._registration_timeout_s)
            all_eps = [ep for eps in (*self._endpoint_table.values(), *registered.values()) for ep in eps]
            self._validate_endpoint_modes(all_eps)
            for u in need_init:
                self._endpoint_table[u.cell_id] = registered[_engine_job_name(u.cell_id)]
                self._registered_cells.add(u.cell_id)
            # Drop any engine marked errored by init_receiver before _can_relay_full reads _endpoint_table.
            updaters = [u for u in updaters if not u.is_errored]
            if not updaters:
                raise RuntimeError("[tpu-delta] no rollout engines available for weight sync")
            # Re-anchor all participating engines together when a fresh receiver joins.
            self._committed_version = None

        is_full = self._committed_version is None
        if is_full and not self._iter_included_towers:
            raise RuntimeError(
                "[tpu-delta] full re-anchor requested on a sync that skipped checkpoint towers "
                "(TPU_DELTA_SKIP_TOWERS=1); retry sync with include_checkpoint_towers=True"
            )
        base_version = FULL_BASE_VERSION if is_full else self._committed_version
        target_version = 1 if is_full else self._committed_version + 1
        relay_enabled = is_full and self._can_relay_full(updaters)
        initial_count = len(updaters)
        updaters = self._begin_receive_on_engines(
            updaters,
            base_version=base_version,
            target_version=target_version,
            is_full=is_full,
            relay_enabled=relay_enabled,
        )
        # If begin_receive dropped an engine, fall back to direct fanout (receivers ignore relay_next_addr on MSG_SHARD).
        if relay_enabled and len(updaters) != initial_count:
            relay_enabled = False
        self._bg_sync_seq += 1
        return {
            "controller_address": controller_address,
            "stream_id": self._stream_id,
            "bg_sync_id": self._bg_sync_seq,
            "base_version": base_version,
            "target_version": target_version,
            "is_full": is_full,
            "endpoints": {u.cell_id: self._endpoint_table[u.cell_id] for u in updaters},
            "relay_root_cell_ids": [u.cell_id for u in updaters] if relay_enabled else None,
        }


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
        f"ctg={p['contig_copy_s']:.3f}s/{p['contig_bytes']/1e6:.1f}MB "
        f"pin={p['pin_alloc_s']:.3f}s "
        f"d2h_e={p['d2h_experts_s']:.3f}s d2h_t={p['d2h_towers_s']:.3f}s d2h_o={p['d2h_other_s']:.3f}s "
        f"dsync={p['d2h_sync_s']:.3f}s rd2h={p['raw_d2h_s']:.3f}s/{int(p['n_raw_d2h'])} "
        f"fb_d2h={int(p['n_fb_d2h'])} "
        f"ws_d2h={p['ws_d2h_s']:.3f}s ws_bind={p['ws_d2h_bind_s']:.3f}s "
        f"ws_unbind={p['ws_d2h_unbind_s']:.3f}s ws_chunks={int(p['ws_d2h_chunks'])} "
        f"ws_fb={int(p['n_ws_d2h_fb'])} pt_n={int(p['pt_n'])} pt_d2h={p['pt_d2h_s']:.3f}s "
        f"pt_mb={p['pt_bytes']/1e6:.1f} sort={p['sort_s']:.3f}s man={p['manifest_s']:.3f}s "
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
