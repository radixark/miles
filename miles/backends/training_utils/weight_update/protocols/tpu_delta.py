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
import json
import logging
import re
import socket
import threading
import time
import uuid
from argparse import Namespace
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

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
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.utils.disk_delta import NUM_WORKERS
from miles.utils.distributed_utils import agree_on_failure_context, get_gloo_group
from miles.utils.gap_byteplane import (
    ENCODING_FULL_RAW,
    ENCODING_UNCHANGED,
    FULL_BASE_VERSION,
    MSG_SHARD,
    MSG_SYNC_DONE,
    SYNC_DONE_STRUCT,
    adler32_u32,
    encode_gap_byteplane_zstd,
    encode_shard_payload,
    stream_id_to_bytes,
    write_frame,
)
from miles.utils.misc import NodeProbeMixin

logger = logging.getLogger(__name__)

_GROUPED_EXPERT_RE = re.compile(r"\.experts\.(gate_up_proj|down_proj)$")
_GROUPED_EXPERT_BIAS_RE = re.compile(r"\.experts\.(gate_up_proj_bias|down_proj_bias)$")
_UNSUPPORTED_QUANT_DTYPES = tuple(
    dt
    for name in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz")
    if (dt := getattr(torch, name, None)) is not None  # config-access-exempt: runtime torch dtype probe
)


def _is_grouped_expert(name: str, global_shape: list[int]) -> bool:
    ndim = len(global_shape)
    return (ndim == 3 and _GROUPED_EXPERT_RE.search(name) is not None) or (
        ndim == 2 and _GROUPED_EXPERT_BIAS_RE.search(name) is not None
    )


class _RegistrationServer:
    """Rank-0 HTTP registry where rollout TP/EP ranks advertise their TCP data endpoints."""

    def __init__(self, bind_ip: str) -> None:
        self._lock = threading.Lock()
        self._endpoints: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
        registry = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/register":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                registry.record(body)
                self.send_response(200)
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer((bind_ip, 0), _Handler)
        self._server.daemon_threads = True
        host, port = self._server.server_address[:2]
        self.address = f"{host}:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, name="tpu-delta-registry", daemon=True)
        self._thread.start()

    def record(self, body: dict[str, Any]) -> None:
        job_name = str(body["job_name"])
        tp_rank = int(body["tp_rank"])
        entry = {
            "data_addr": str(body["data_addr"]),
            "tp_rank": tp_rank,
            "tp_size": int(body["tp_size"]),
            "ep_rank": int(body["ep_rank"]),
            "ep_size": int(body["ep_size"]),
        }
        with self._lock:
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
                missing = [
                    job for job, tp_size in expected_tp_sizes.items() if len(self._endpoints.get(job, {})) < tp_size
                ]
                if not missing:
                    return {
                        job: [self._endpoints[job][r] for r in range(tp_size)]
                        for job, tp_size in expected_tp_sizes.items()
                    }
            if time.perf_counter() > deadline:
                raise TimeoutError(f"[tpu-delta] rollout endpoints failed to register in {timeout_s}s: {missing}")
            time.sleep(0.05)

    def drop_job(self, job_name: str) -> None:
        with self._lock:
            self._endpoints.pop(job_name, None)

    def shutdown(self) -> None:
        try:
            self._server.shutdown()
        except Exception:
            pass
        try:
            self._server.server_close()
        except Exception:
            pass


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
    if block is None and rank != 0:
        return []
    grouped = _is_grouped_expert(name, global_shape)
    if grouped and any(ep["ep_size"] > 1 for ep in endpoints):
        if block is not None and block.dim != 0:
            raise ValueError(
                f"[tpu-delta] grouped expert tensor {name!r} is sharded on dim={block.dim}, "
                "but EP rollout receivers require dim=0 sharding"
            )
        src_len = int(local_tensor.shape[0])
        src_lo = 0 if block is None else block.index * src_len
        src_hi = src_lo + src_len
        routes = []
        for ep in endpoints:
            ep_size = int(ep["ep_size"])
            ep_rank = int(ep["ep_rank"])
            if global_shape[0] % ep_size != 0:
                raise ValueError(
                    f"[tpu-delta] grouped expert tensor {name!r} dim 0 = {global_shape[0]} "
                    f"not divisible by ep_size = {ep_size}"
                )
            dst_len = global_shape[0] // ep_size
            dst_lo = ep_rank * dst_len
            dst_hi = dst_lo + dst_len
            ov_lo = max(src_lo, dst_lo)
            ov_hi = min(src_hi, dst_hi)
            if ov_lo >= ov_hi:
                continue
            ov_len = ov_hi - ov_lo
            src_slice = None if (ov_lo == src_lo and ov_len == src_len) else (0, ov_lo - src_lo, ov_len)
            dst_slice = None if (ov_lo == dst_lo and ov_len == dst_len) else (0, ov_lo - dst_lo, ov_len)
            routes.append((ep["data_addr"], src_slice, dst_slice))
        return routes

    dst_slice = (
        None
        if block is None
        else (block.dim, block.index * int(local_tensor.shape[block.dim]), int(local_tensor.shape[block.dim]))
    )
    return [(ep["data_addr"], None, dst_slice) for ep in endpoints]


def _encode_one_task(
    *,
    name: str,
    dtype_name: str,
    global_shape: list[int],
    src_slice: tuple[int, int, int] | None,
    dst_slice: tuple[int, int, int] | None,
    new_u8: np.ndarray,
    old_u8: np.ndarray | None,
    is_full: bool,
) -> tuple[tuple[str, tuple[int, int, int] | None], np.ndarray, bytes | None, int]:
    """Encode one unique ``(name, src_slice)`` chunk; returns ``(key, new_u8, payload_or_None, raw_bytes)``."""
    nbytes = int(new_u8.size)
    if is_full or old_u8 is None:
        encoding, body = ENCODING_FULL_RAW, new_u8.tobytes()
    else:
        encoding, body = encode_gap_byteplane_zstd(old_u8, new_u8, dtype_name=dtype_name, zstd_level=1)
        if encoding == ENCODING_UNCHANGED:
            return (name, src_slice), new_u8, None, nbytes
    meta = {
        "name": name,
        "dtype": dtype_name,
        "global_shape": global_shape,
        "slice": list(dst_slice) if dst_slice is not None else None,
        "encoding": encoding,
        "adler32": adler32_u32(body),
    }
    return (name, src_slice), new_u8, encode_shard_payload(meta, body), nbytes


def _slice_to_u8(tensor: torch.Tensor, src_slice: tuple[int, int, int] | None) -> np.ndarray:
    view = tensor if src_slice is None else tensor.narrow(*src_slice)
    contig = view.contiguous()
    # Keep an owned copy so previous-step snapshots never alias reusable staging buffers.
    return contig.reshape(-1).view(torch.uint8).numpy().copy()


class UpdateWeightTpuDelta(WeightTransferProtocol):
    """Cross-slice BF16-to-BF16 delta weight transfer protocol (TBD1 v1 over TCP)."""

    supports_sender_failover = False
    required_placement = WeightUpdatePlacement(gather_pp=False, gather_ep=False, gather_fsdp=False)

    def __init__(self, args: Namespace) -> None:
        super().__init__(args)
        self._registration_timeout_s = args.tpu_sync_registration_timeout
        self._registrar: _RegistrationServer | None = None
        self._stream_id: str = uuid.uuid4().hex
        self._committed_version: int | None = None
        self._registered_cells: set[str] = set()
        self._endpoint_table: dict[str, list[dict[str, Any]]] = {}
        self._prev_slices: dict[tuple[str, tuple[int, int, int] | None], np.ndarray] = {}
        self._d2h_buffers: dict[str, torch.Tensor] = {}
        self._d2h_sources: list[torch.Tensor] = []
        self._conns: dict[str, socket.socket] = {}
        self._collected_weights: list[_LocalWeight] = []
        self._iter_t0: float | None = None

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
        assert (
            not args.sglang_speculative_algorithm and not args.enable_mtp_training
        ), "tpu-delta weight transfer does not support speculative decoding / MTP yet."
        if args.titan_fp8_recipe is not None:
            raise ValueError(
                "tpu-delta supports BF16-to-BF16 weight sync only; disable --titan-fp8-recipe or use tpu-sync"
            )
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
        self._close_conns()
        self.rollout_engines = rollout_engines
        self.cell_updaters_of_cell_id = create_rollout_cell_updaters(self.args, rollout_engines, engine_cell_ids)
        self.group_name = "miles-tpu-delta"
        self.is_sender = True
        self._engine_tp_sizes = dict(zip(engine_cell_ids, engine_gpu_counts or (), strict=True))
        self._registered_cells.clear()
        self._endpoint_table.clear()
        # Re-anchor every connected engine with a full sync after connect/reconnect.
        self._committed_version = None
        self._prev_slices.clear()
        self._d2h_buffers.clear()
        self._d2h_sources.clear()
        if dist.get_rank() == 0:
            _assert_engines_serve_bf16(self.cell_updaters_of_cell_id)

    def begin_sync(
        self,
        weight_version: int,
        iter_buckets: Callable[..., Iterator[list[tuple[str, torch.Tensor]]]],
    ) -> bool:
        self._collected_weights = []
        self._iter_t0 = None
        return True

    def send_bucket(self, bucket: list[tuple[str, torch.Tensor]]) -> None:
        if self._iter_t0 is None:
            self._iter_t0 = time.perf_counter()
        for name, tensor in bucket:
            if tensor.dtype in _UNSUPPORTED_QUANT_DTYPES:
                raise ValueError(f"[tpu-delta] unsupported quantized tensor dtype {tensor.dtype} for {name!r}")
            block = _fsdp_shard_block(tensor)
            raw = tensor.to_local() if block is not None else gather_full_param(tensor)
            src = raw.detach()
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
            self._registrar = _RegistrationServer(NodeProbeMixin._get_node_ip())
        return self._registrar.address

    def _close_conns(self) -> None:
        for sock in self._conns.values():
            try:
                sock.close()
            except Exception:
                pass
        self._conns.clear()

    def _get_conn(self, data_addr: str) -> socket.socket:
        sock = self._conns.get(data_addr)
        if sock is not None:
            return sock
        host, port_s = data_addr.rsplit(":", 1)
        sock = socket.create_connection((host, int(port_s)), timeout=self.args.update_weight_engine_request_timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(self.args.update_weight_engine_request_timeout)
        self._conns[data_addr] = sock
        return sock

    def after_base_weights(self) -> None:
        t0 = self._iter_t0 if self._iter_t0 is not None else time.perf_counter()
        try:
            if self._d2h_sources and torch.accelerator.is_available():
                torch.accelerator.synchronize()
            self._d2h_sources.clear()
            local_weights = sorted(self._collected_weights, key=lambda item: item[0])
            t_iter = time.perf_counter()
            weight_shapes, weight_dtypes = _gather_and_validate_manifest(local_weights)

            rank = dist.get_rank()
            meta_obj: list[dict[str, Any] | None] = [None]
            with agree_on_failure_context(context="[tpu-delta] prepare engines"):
                if rank == 0:
                    meta_obj[0] = self._prepare_engines(weight_shapes=weight_shapes, weight_dtypes=weight_dtypes)
            dist.broadcast_object_list(meta_obj, src=0, group=get_gloo_group())
            sync_meta = meta_obj[0]
            assert sync_meta is not None
            stream_id: str = sync_meta["stream_id"]
            stream_bytes = stream_id_to_bytes(stream_id)
            base_version: int = sync_meta["base_version"]
            target_version: int = sync_meta["target_version"]
            is_full: bool = sync_meta["is_full"]
            endpoint_table: dict[str, list[dict[str, Any]]] = sync_meta["endpoints"]
            all_endpoints = [ep for eps in endpoint_table.values() for ep in eps]
            all_addrs = [ep["data_addr"] for ep in all_endpoints]

            t_prep = time.perf_counter()
            # Encode each unique (name, src_slice, dst_slice) frame once and fan out to target endpoints.
            encode_jobs: dict[
                tuple[str, tuple[int, int, int] | None, tuple[int, int, int] | None],
                tuple[
                    str,
                    str,
                    list[int],
                    tuple[int, int, int] | None,
                    tuple[int, int, int] | None,
                    np.ndarray,
                    np.ndarray | None,
                ],
            ] = {}
            routes_by_key: dict[tuple[str, tuple[int, int, int] | None, tuple[int, int, int] | None], list[str]] = (
                defaultdict(list)
            )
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
                        encode_jobs[key] = (
                            name,
                            dtype_name,
                            gshape,
                            src_slice,
                            dst_slice,
                            _slice_to_u8(local_tensor, src_slice),
                            self._prev_slices.get((name, src_slice)),
                        )

            with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
                encoded_list = list(
                    pool.map(
                        lambda item: (
                            item[0],
                            *_encode_one_task(
                                name=item[1][0],
                                dtype_name=item[1][1],
                                global_shape=item[1][2],
                                src_slice=item[1][3],
                                dst_slice=item[1][4],
                                new_u8=item[1][5],
                                old_u8=item[1][6],
                                is_full=is_full,
                            ),
                        ),
                        encode_jobs.items(),
                    )
                )
            t_enc = time.perf_counter()

            new_snapshots: dict[tuple[str, tuple[int, int, int] | None], np.ndarray] = {}
            sent_counts = {addr: 0 for addr in all_addrs}
            raw_bytes = 0
            wire_bytes = 0
            dirty_shards = 0
            send_error: BaseException | None = None
            try:
                for key, prev_key, new_u8, payload, nbytes in encoded_list:
                    if prev_key not in new_snapshots:
                        new_snapshots[prev_key] = new_u8
                        raw_bytes += nbytes
                    if payload is None:
                        continue
                    dirty_shards += 1
                    wire_bytes += len(payload)
                    for addr in routes_by_key[key]:
                        sock = self._get_conn(addr)
                        write_frame(
                            sock,
                            msg_type=MSG_SHARD,
                            stream_id_bytes=stream_bytes,
                            base_version=base_version,
                            target_version=target_version,
                            payload=payload,
                        )
                        sent_counts[addr] += 1
                for addr, count in sent_counts.items():
                    sock = self._get_conn(addr)
                    write_frame(
                        sock,
                        msg_type=MSG_SYNC_DONE,
                        stream_id_bytes=stream_bytes,
                        base_version=base_version,
                        target_version=target_version,
                        payload=SYNC_DONE_STRUCT.pack(rank, count),
                    )
            except BaseException as exc:  # noqa: BLE001
                send_error = exc
                self._close_conns()
            t_send = time.perf_counter()

            # Agree across all ranks before rank 0 triggers install().
            send_ok = torch.tensor([int(send_error is None)], dtype=torch.int32)
            dist.all_reduce(send_ok, op=dist.ReduceOp.MIN, group=get_gloo_group())
            if not send_ok.item():
                self._committed_version = None
                self._prev_slices.clear()
                self._close_conns()
                if send_error is not None:
                    raise send_error
                raise RuntimeError("[tpu-delta] a peer trainer rank failed while sending TBD1 shards")

            install_ok = [False]
            with agree_on_failure_context(context="[tpu-delta] install"):
                if rank == 0:
                    updaters = [
                        self.cell_updaters_of_cell_id[cell_id]
                        for cell_id in endpoint_table
                        if not self.cell_updaters_of_cell_id[cell_id].is_errored
                    ]
                    _call_engines(
                        updaters,
                        "tpu_delta.install",
                        lambda _u: {
                            "target_version": target_version,
                            "timeout_s": self.args.update_weight_engine_request_timeout,
                        },
                        flush_cache=False,
                    )
                    install_ok[0] = True
            dist.broadcast_object_list(install_ok, src=0, group=get_gloo_group())
            t_inst = time.perf_counter()

            if install_ok[0]:
                self._prev_slices = new_snapshots
                self._committed_version = target_version
            else:
                self._committed_version = None
                self._prev_slices.clear()
                self._close_conns()
        finally:
            self._d2h_sources.clear()
            self._collected_weights.clear()
            self._iter_t0 = None

        counts = torch.tensor([raw_bytes, wire_bytes, dirty_shards], dtype=torch.int64)
        dist.all_reduce(counts, group=get_gloo_group())
        tot_raw, tot_wire, tot_dirty = counts.tolist()
        if rank == 0:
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

    def _prepare_engines(
        self,
        *,
        weight_shapes: dict[str, list[int]],
        weight_dtypes: dict[str, str],
    ) -> dict[str, Any]:
        updaters = [u for u in self.cell_updaters_of_cell_id.values() if not u.is_errored]
        if not updaters:
            raise RuntimeError("[tpu-delta] no healthy rollout engines available for weight sync")
        need_init = [u for u in updaters if u.cell_id not in self._registered_cells]
        if need_init:
            controller_address = self._ensure_registrar()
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
                    "transfer_timeout_s": self.args.update_weight_engine_request_timeout,
                },
                flush_cache=False,
            )
            expected = {_engine_job_name(u.cell_id): self._engine_tp_sizes[u.cell_id] for u in need_init}
            registered = self._registrar.wait_for_engines(expected, timeout_s=self._registration_timeout_s)
            for u in need_init:
                self._endpoint_table[u.cell_id] = registered[_engine_job_name(u.cell_id)]
                self._registered_cells.add(u.cell_id)
            updaters = [u for u in updaters if not u.is_errored]
            if not updaters:
                raise RuntimeError("[tpu-delta] no healthy rollout engines left after init_receiver")
            # Re-anchor all participating engines together when a fresh receiver joins.
            self._committed_version = None

        is_full = self._committed_version is None
        base_version = FULL_BASE_VERSION if is_full else self._committed_version
        target_version = 1 if is_full else self._committed_version + 1
        expected_senders = list(range(dist.get_world_size()))
        updaters = _call_engines(
            updaters,
            "tpu_delta.begin_receive",
            lambda _u: {
                "stream_id": self._stream_id,
                "base_version": base_version,
                "target_version": target_version,
                "is_full": is_full,
                "expected_senders": expected_senders,
            },
            flush_cache=False,
        )
        return {
            "stream_id": self._stream_id,
            "base_version": base_version,
            "target_version": target_version,
            "is_full": is_full,
            "endpoints": {u.cell_id: self._endpoint_table[u.cell_id] for u in updaters},
        }


def _assert_engines_serve_bf16(cell_updaters_of_cell_id: dict) -> None:
    for cell_id, updater in cell_updaters_of_cell_id.items():
        server_info = updater.submit_client_call("get_server_info").result()
        quantization = None if server_info is None else server_info.get("quantization")
        if quantization is not None:
            raise ValueError(
                f"tpu-delta requires unquantized BF16 rollout engines, but cell {cell_id} serves "
                f"--quantization {quantization!r}"
            )
