"""Cross-slice BF16-to-BF16 gap-byteplane delta weight transfer protocol (TBD1 v1).

Each trainer rank D2Hs its local FSDP/EP shards into host DRAM, encodes changed BF16
elements as idempotent ``GAP_BP_ZSTD1`` frames (falling back to ``FULL_RAW`` for sync 0,
non-BF16 tensors such as FP32 GDN ``A_log``/``dt_bias``, or when compressed bytes are not
smaller), and streams each unique encoded shard once over direct TCP to every rollout
engine rank whose mirror holds an overlapping slice. Control orchestration reuses
``/plugin_weight_update`` (``tpu_delta.init_receiver`` / ``begin_receive`` / ``install``).
"""

from __future__ import annotations

import hmac
import importlib.util
import json
import logging
import math
import random
import re
import socket
import threading
import time
import urllib.error
import urllib.request
import uuid
import weakref
from argparse import Namespace
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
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
    encode_shard_header,
    stream_id_to_bytes,
    write_frame,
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
) -> list[tuple[str, tuple[int, int, int] | None, tuple[int, int, int] | None]]:
    """Return ``(data_addr, src_dim0_slice, dst_slice)`` targets for this rank's shard."""
    if local_tensor.is_meta or (block is None and rank != 0) or local_tensor.numel() == 0:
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
) -> tuple[_SliceKey, np.ndarray, int, bytes | None, int, int]:
    """Encode one unique ``(name, src_slice)`` chunk without eagerly copying ``FULL_RAW`` payloads."""
    new_u8 = _slice_to_u8(local_tensor, src_slice)
    nbytes = int(new_u8.size)
    if is_full or old_u8 is None:
        # Defer FULL_RAW payload framing to _send_shards so peak DRAM avoids duplicating every shard.
        return (name, src_slice), new_u8, ENCODING_FULL_RAW, None, adler32_u32(new_u8), nbytes
    encoding, body = encode_gap_byteplane_zstd(old_u8, new_u8, dtype_name=dtype_name, zstd_level=1)
    if encoding == ENCODING_UNCHANGED:
        return (name, src_slice), old_u8, ENCODING_UNCHANGED, None, 0, nbytes
    if encoding == ENCODING_FULL_RAW:
        return (name, src_slice), new_u8, ENCODING_FULL_RAW, None, adler32_u32(new_u8), nbytes
    return (name, src_slice), new_u8, encoding, body, adler32_u32(body), nbytes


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
        self._d2h_sources: list[torch.Tensor] = []
        self._conns: dict[str, socket.socket] = {}
        self._collected_weights: list[_LocalWeight] = []
        self._seen_names: set[str] = set()
        self._iter_t0: float | None = None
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
        self._last_wait_prev_s = 0.0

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
        self._d2h_sources.clear()
        self._seen_names.clear()
        with agree_on_failure_context(context="[tpu-delta] check engine dtype"):
            if dist.get_rank() == 0:
                _assert_engines_serve_bf16(self.cell_updaters_of_cell_id)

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
            self._close_conns()

    def begin_sync(
        self,
        weight_version: int,
        iter_buckets: Callable[..., Iterator[list[tuple[str, torch.Tensor]]]],
    ) -> bool:
        self.wait_pending_sync()
        self._current_weight_version = weight_version
        self._d2h_sources.clear()
        self._collected_weights = []
        self._seen_names.clear()
        self._iter_t0 = None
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

    def send_bucket(self, bucket: list[tuple[str, torch.Tensor]]) -> None:
        if self._iter_t0 is None:
            self._iter_t0 = time.perf_counter()
        rank = dist.get_rank()
        for name, tensor in bucket:
            if name in self._seen_names:
                raise ValueError(f"[tpu-delta] duplicate weight name {name!r} emitted within one sync")
            self._seen_names.add(name)
            if tensor.dtype in _UNSUPPORTED_QUANT_DTYPES:
                raise ValueError(f"[tpu-delta] unsupported quantized tensor dtype {tensor.dtype} for {name!r}")
            block = _fsdp_shard_block(tensor)
            global_shape = list(tensor.shape)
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
            raw = tensor.to_local() if block is not None else gather_full_param(tensor)
            src = raw.detach()
            # All ranks participate in manifest validation and send DONE, including replicas with no data.
            owns_data = _owns_shard(tensor) if block is not None else rank == 0
            if not owns_data:
                self._collected_weights.append((name, torch.empty_like(src, device="meta"), block))
                continue
            if block is None or _has_oversized_base(raw) or src.storage_offset() != 0:
                src = src.contiguous()
            use_pinned = src.device.type != "cpu"
            buf = self._d2h_buffers.get(name)
            if buf is None or tuple(buf.shape) != tuple(src.shape) or buf.dtype != src.dtype:
                buf = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=use_pinned)
                self._d2h_buffers[name] = buf
            buf.copy_(src, non_blocking=use_pinned)
            if use_pinned:
                # Keep device source alive until the single synchronize() in after_base_weights().
                self._d2h_sources.append(src)
            self._collected_weights.append((name, buf, block))

    def _ensure_registrar(self) -> str:
        if self._registrar is None:
            self._registrar = _RegistrationServer(NodeProbeMixin._get_node_ip(), stream_id=self._stream_id)
        return self._registrar.address

    def _close_conns(self) -> None:
        for sock in self._conns.values():
            try:
                sock.close()
            except Exception:
                pass
        self._conns.clear()

    def _reset_sync_state(self, *, reinit_engines: bool) -> None:
        self._committed_version = None
        self._prev_slices.clear()
        self._close_conns()
        if reinit_engines:
            self._registered_cells.clear()
            self._endpoint_table.clear()
            self._stream_id = uuid.uuid4().hex
            # Recycle the registrar on re-init so stray bad POSTs cannot poison retries.
            registrar, self._registrar = self._registrar, None
            if registrar is not None:
                registrar.shutdown()

    def _get_conn(self, data_addr: str) -> socket.socket:
        sock = self._conns.get(data_addr)
        if sock is not None:
            return sock
        host, port = _parse_host_port(data_addr)
        sock = socket.create_connection((host, port), timeout=self.args.update_weight_engine_request_timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(self.args.update_weight_engine_request_timeout)
        self._conns[data_addr] = sock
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

    def _build_routes_and_encode(
        self,
        local_weights: list[_LocalWeight],
        *,
        rank: int,
        all_endpoints: Sequence[dict[str, Any]],
        is_full: bool,
    ) -> tuple[list[_EncodedShard], dict[_EncodeKey, tuple[str, list[int]]], dict[_EncodeKey, list[str]]]:
        self._validate_endpoint_modes(all_endpoints)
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
            ):
                key = (name, src_slice, dst_slice)
                routes_by_key[key].append(addr)
                if key not in encode_jobs:
                    encode_jobs[key] = (name, dtype_name, gshape, local_tensor, src_slice, dst_slice)
                    meta_by_key[key] = (dtype_name, gshape)

        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            encoded_list = list(
                pool.map(
                    lambda item: (
                        item[0],
                        *_encode_one_task(
                            name=item[1][0],
                            dtype_name=item[1][1],
                            global_shape=item[1][2],
                            local_tensor=item[1][3],
                            src_slice=item[1][4],
                            dst_slice=item[1][5],
                            old_u8=self._prev_slices.get((item[1][0], item[1][4])),
                            is_full=is_full,
                        ),
                    ),
                    encode_jobs.items(),
                )
            )
        return encoded_list, meta_by_key, routes_by_key

    def _send_shards_no_gloo(
        self,
        encoded_list: list[_EncodedShard],
        meta_by_key: dict[_EncodeKey, tuple[str, list[int]]],
        routes_by_key: dict[_EncodeKey, list[str]],
        *,
        rank: int,
        all_addrs: Sequence[str],
        stream_bytes: bytes,
        base_version: int,
        target_version: int,
        relay_hops: int = 0,
    ) -> tuple[dict[_SliceKey, np.ndarray], int, int, int]:
        new_snapshots: dict[_SliceKey, np.ndarray] = {}
        sent_counts = {addr: 0 for addr in all_addrs}
        raw_bytes = 0
        wire_bytes = 0
        dirty_shards = 0
        hops_prefix = RELAY_HOPS_STRUCT.pack(relay_hops) if relay_hops > 0 else b""
        shard_msg_type = MSG_RELAY_SHARD if relay_hops > 0 else MSG_SHARD
        done_msg_type = MSG_RELAY_DONE if relay_hops > 0 else MSG_SYNC_DONE
        try:
            for key, prev_key, new_u8, encoding, body, checksum, nbytes in encoded_list:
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
                shard_body = new_u8.tobytes() if body is None else body
                shard_header = encode_shard_header(meta, prefix=hops_prefix)
                dirty_shards += 1
                wire_bytes += len(shard_header) + len(shard_body)
                for addr in routes_by_key[key]:
                    sock = self._get_conn(addr)
                    write_frame(
                        sock,
                        msg_type=shard_msg_type,
                        stream_id_bytes=stream_bytes,
                        base_version=base_version,
                        target_version=target_version,
                        payload=shard_header,
                        body=shard_body,
                    )
                    sent_counts[addr] += 1
                del shard_header, shard_body
            for addr, count in sent_counts.items():
                done_payload = SYNC_DONE_STRUCT.pack(rank, count)
                write_frame(
                    self._get_conn(addr),
                    msg_type=done_msg_type,
                    stream_id_bytes=stream_bytes,
                    base_version=base_version,
                    target_version=target_version,
                    payload=hops_prefix + done_payload if hops_prefix else done_payload,
                )
        except BaseException:
            self._close_conns()
            raise
        return new_snapshots, raw_bytes, wire_bytes, dirty_shards

    def _send_shards(
        self,
        encoded_list: list[_EncodedShard],
        meta_by_key: dict[_EncodeKey, tuple[str, list[int]]],
        routes_by_key: dict[_EncodeKey, list[str]],
        *,
        rank: int,
        all_addrs: Sequence[str],
        stream_bytes: bytes,
        base_version: int,
        target_version: int,
        relay_hops: int = 0,
    ) -> tuple[dict[_SliceKey, np.ndarray], int, int, int]:
        send_error: BaseException | None = None
        result: tuple[dict[_SliceKey, np.ndarray], int, int, int] | None = None
        try:
            result = self._send_shards_no_gloo(
                encoded_list,
                meta_by_key,
                routes_by_key,
                rank=rank,
                all_addrs=all_addrs,
                stream_bytes=stream_bytes,
                base_version=base_version,
                target_version=target_version,
                relay_hops=relay_hops,
            )
        except BaseException as exc:  # noqa: BLE001
            send_error = exc

        # Agree across all ranks before rank 0 triggers install().
        send_ok = torch.tensor([int(send_error is None)], dtype=torch.int32)
        dist.all_reduce(send_ok, op=dist.ReduceOp.MIN, group=get_gloo_group())
        if not send_ok.item():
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
    ) -> None:
        counts = torch.tensor([raw_bytes, wire_bytes, dirty_shards], dtype=torch.int64)
        dist.all_reduce(counts, group=get_gloo_group())
        tot_raw, tot_wire, tot_dirty = counts.tolist()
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
        weight_version = self._current_weight_version or target_version
        registrar = self._registrar if rank == 0 else None
        cancel_event = threading.Event()

        self._bg_error = None
        self._bg_new_snapshots = None
        self._bg_target_version = target_version
        self._bg_sync_id = bg_sync_id
        self._bg_counts = (0, 0, 0)
        self._bg_timings = {}

        def _worker() -> None:
            t_bg0 = time.perf_counter()
            reported = False
            try:
                t_enc0 = time.perf_counter()
                encoded_list, meta_by_key, routes_by_key = self._build_routes_and_encode(
                    local_weights, rank=rank, all_endpoints=all_endpoints, is_full=False
                )
                if cancel_event.is_set():
                    return
                t_enc = time.perf_counter()
                new_snapshots, raw_bytes, wire_bytes, dirty_shards = self._send_shards_no_gloo(
                    encoded_list,
                    meta_by_key,
                    routes_by_key,
                    rank=rank,
                    all_addrs=all_addrs,
                    stream_bytes=stream_bytes,
                    base_version=base_version,
                    target_version=target_version,
                )
                if cancel_event.is_set():
                    return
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
                        lambda _u: {"target_version": target_version, "timeout_s": timeout_s},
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
        t0 = self._iter_t0 if self._iter_t0 is not None else time.perf_counter()
        rank = dist.get_rank()
        begun = False
        session: _EngineSession | None = None
        try:
            with agree_on_failure_context(context="[tpu-delta] d2h sync"):
                if self._d2h_sources and torch.accelerator.is_available():
                    torch.accelerator.synchronize()
            self._d2h_sources.clear()
            local_weights = sorted(self._collected_weights, key=lambda item: item[0])
            t_iter = time.perf_counter()
            weight_shapes, weight_dtypes = _gather_and_validate_manifest(local_weights)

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

            if is_full:
                # Drop previous snapshots before full-sync encoding to avoid 4x DRAM peak on re-anchor.
                self._prev_slices.clear()
            with agree_on_failure_context(context="[tpu-delta] encode shards"):
                encoded_list, meta_by_key, routes_by_key = self._build_routes_and_encode(
                    local_weights,
                    rank=rank,
                    all_endpoints=target_endpoints,
                    is_full=is_full,
                )
            t_enc = time.perf_counter()

            new_snapshots, raw_bytes, wire_bytes, dirty_shards = self._send_shards(
                encoded_list,
                meta_by_key,
                routes_by_key,
                rank=rank,
                all_addrs=target_addrs,
                stream_bytes=stream_bytes,
                base_version=base_version,
                target_version=target_version,
                relay_hops=relay_hops,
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
                        lambda _u: {
                            "target_version": target_version,
                            "timeout_s": self.args.update_weight_engine_request_timeout,
                        },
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
            self._has_pending_sync = False
            if session is not None:
                self._abandon_engine_session(session)
            if begun:
                # Re-init receivers on retry so any stuck _active_sync is discarded cleanly.
                self._reset_sync_state(reinit_engines=True)
            raise
        finally:
            self._d2h_sources.clear()
            self._collected_weights.clear()
            self._seen_names.clear()
            self._iter_t0 = None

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
