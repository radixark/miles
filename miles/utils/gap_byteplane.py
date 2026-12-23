"""Lossless BF16-to-BF16 gap-byteplane + zstd-1 wire codec (TBD1 v1).

Wire format matches ``sglang_tpu/rl/weight_sync/gap_byteplane.py`` byte for byte:
  - Fixed frame header (little-endian): magic(4s) msg_type(u8) stream_id(16s)
    base_version(u32) target_version(u32) payload_len(u64).
  - MSG_SHARD payload: meta_len(u32) + UTF-8 JSON meta + raw body bytes.
  - MSG_SYNC_DONE payload: sender_rank(u32) + shard_count(u32).
  - MSG_RELAY_SHARD payload: hops_left(u16) + MSG_SHARD payload (full syncs only).
  - MSG_RELAY_DONE payload: hops_left(u16) + MSG_SYNC_DONE payload (full syncs only).
  - GAP_BP_ZSTD1 body: zstd-1(<IB(count, gap_bytes) + LE gap byte planes + <u2 new values).
    Carries new BF16 bit patterns (not XOR), so shard applies are idempotent and
    receivers never need a separate XOR reference snapshot.
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import uuid
import zlib
from typing import Any

import numpy as np

MAGIC = b"TBD1"
MSG_SHARD = 1
MSG_SYNC_DONE = 2
MSG_RELAY_SHARD = 3
MSG_RELAY_DONE = 4
FULL_BASE_VERSION = 0xFFFFFFFF

ENCODING_UNCHANGED = 0
ENCODING_FULL_RAW = 1
ENCODING_GAP_BP_ZSTD1 = 2

HEADER_STRUCT = struct.Struct("<4sB16sIIQ")
META_LEN_STRUCT = struct.Struct("<I")
SYNC_DONE_STRUCT = struct.Struct("<II")
RELAY_HOPS_STRUCT = struct.Struct("<H")
GAP_HEADER_STRUCT = struct.Struct("<IB")
_MAX_U32 = 0xFFFFFFFF
_MAX_META_BYTES = 1 << 20
DEFAULT_MAX_PAYLOAD_BYTES = 4 << 30


def stream_id_to_bytes(stream_id: str) -> bytes:
    return uuid.UUID(hex=stream_id).bytes


def stream_id_from_bytes(raw: bytes) -> str:
    return uuid.UUID(bytes=raw).hex


def adler32_u32(data: Any) -> int:
    return zlib.adler32(data) & _MAX_U32


class _ZstdContextCache(threading.local):
    def __init__(self) -> None:
        self.compressors: dict[int, Any] = {}
        self.decompressor: Any = None


# reuse zstd C contexts per thread
_TLS = _ZstdContextCache()


def _require_zstandard():
    import zstandard

    return zstandard


def _get_compressor(level: int):
    cctx = _TLS.compressors.get(level)
    if cctx is None:
        cctx = _require_zstandard().ZstdCompressor(level=level)
        _TLS.compressors[level] = cctx
    return cctx


def _get_decompressor():
    if _TLS.decompressor is None:
        _TLS.decompressor = _require_zstandard().ZstdDecompressor()
    return _TLS.decompressor


def _check_u8_1d_contiguous(arr: np.ndarray, label: str) -> None:
    if not isinstance(arr, np.ndarray) or arr.dtype != np.uint8 or arr.ndim != 1 or not arr.flags.c_contiguous:
        raise ValueError(f"{label} must be a 1D C-contiguous uint8 numpy array")


def encode_gap_byteplane_zstd(
    old_u8: np.ndarray,
    new_u8: np.ndarray,
    *,
    dtype_name: str,
    zstd_level: int = 1,
) -> tuple[int, bytes]:
    """Encode the diff from ``old_u8`` to ``new_u8``; returns ``(encoding, body)``.

    Falls back to ``ENCODING_FULL_RAW`` for non-BF16 tensors or when compressed delta
    is not smaller than the raw bytes.
    """
    _check_u8_1d_contiguous(old_u8, "old_u8")
    _check_u8_1d_contiguous(new_u8, "new_u8")
    if old_u8.size != new_u8.size:
        raise ValueError(f"Mismatched shard byte sizes: old={old_u8.size} new={new_u8.size}")
    nbytes = new_u8.size
    norm_dtype = dtype_name.removeprefix("torch.")
    if norm_dtype != "bfloat16" or nbytes % 2 != 0:
        if np.array_equal(old_u8, new_u8):
            return ENCODING_UNCHANGED, b""
        return ENCODING_FULL_RAW, new_u8.tobytes()

    old_u16 = old_u8.view("<u2")
    new_u16 = new_u8.view("<u2")
    nelems = new_u16.size
    if nelems > _MAX_U32:
        raise ValueError(f"Shard element count {nelems} exceeds uint32 gap limit {_MAX_U32}")

    changed_mask = new_u16 != old_u16
    if not np.any(changed_mask):
        return ENCODING_UNCHANGED, b""

    pos = np.flatnonzero(changed_mask).astype(np.uint32)
    vals_u16 = new_u16[changed_mask]
    gaps = np.empty_like(pos)
    gaps[0] = pos[0]
    if pos.size > 1:
        gaps[1:] = pos[1:] - pos[:-1]

    max_gap = int(gaps.max())
    gap_bytes = 1 if max_gap < 256 else (2 if max_gap < 65536 else (3 if max_gap < (1 << 24) else 4))
    raw_gap = gaps.astype("<u4").view(np.uint8).reshape(-1, 4)
    planes = np.concatenate([raw_gap[:, b] for b in range(gap_bytes)])
    packed = GAP_HEADER_STRUCT.pack(int(pos.size), gap_bytes) + planes.tobytes() + vals_u16.astype("<u2").tobytes()

    compressed = _get_compressor(zstd_level).compress(packed)
    if len(compressed) >= nbytes:
        return ENCODING_FULL_RAW, new_u8.tobytes()
    return ENCODING_GAP_BP_ZSTD1, compressed


def apply_gap_byteplane_zstd(
    dst_u8: np.ndarray,
    body: bytes | memoryview,
    *,
    dtype_name: str,
) -> int:
    """Decompress ``GAP_BP_ZSTD1`` body and overwrite changed BF16 elements in ``dst_u8``."""
    _check_u8_1d_contiguous(dst_u8, "dst_u8")
    norm_dtype = dtype_name.removeprefix("torch.")
    if norm_dtype != "bfloat16" or dst_u8.size % 2 != 0:
        raise ValueError(
            f"GAP_BP_ZSTD1 requires bfloat16 even-byte shard, got dtype={dtype_name!r} bytes={dst_u8.size}"
        )
    dst_u16 = dst_u8.view("<u2")
    nelems = dst_u16.size
    if nelems > _MAX_U32:
        raise ValueError(f"Shard element count {nelems} exceeds uint32 gap limit {_MAX_U32}")

    max_output_size = GAP_HEADER_STRUCT.size + nelems * 6
    zstd = _require_zstandard()
    params = zstd.get_frame_parameters(body)
    # Require embedded content size so python-zstandard validates exact size, truncation, and trailing bytes.
    if params.content_size == zstd.CONTENTSIZE_UNKNOWN:
        raise ValueError("GAP_BP_ZSTD1 frame must embed content size")
    if params.content_size > max_output_size:
        raise ValueError(f"GAP_BP_ZSTD1 decompressed size {params.content_size} exceeds limit {max_output_size}")
    raw = _get_decompressor().decompress(body, allow_extra_data=False)
    if len(raw) < GAP_HEADER_STRUCT.size:
        raise ValueError(f"Truncated GAP_BP_ZSTD1 header: {len(raw)} bytes")
    count, gap_bytes = GAP_HEADER_STRUCT.unpack_from(raw, 0)
    if count == 0 or not 1 <= gap_bytes <= 4:
        raise ValueError(f"Invalid GAP_BP_ZSTD1 header: count={count} gap_bytes={gap_bytes}")
    expected_len = GAP_HEADER_STRUCT.size + count * (gap_bytes + 2)
    if len(raw) != expected_len:
        raise ValueError(f"GAP_BP_ZSTD1 length mismatch: got {len(raw)}, expected {expected_len}")

    planes_end = GAP_HEADER_STRUCT.size + count * gap_bytes
    planes = np.frombuffer(raw, dtype=np.uint8, count=count * gap_bytes, offset=GAP_HEADER_STRUCT.size).reshape(
        gap_bytes, count
    )
    raw_gap = np.zeros((count, 4), dtype=np.uint8)
    for b in range(gap_bytes):
        raw_gap[:, b] = planes[b]
    gaps = raw_gap.view("<u4").reshape(-1)
    if count > 1 and np.any(gaps[1:] == 0):
        raise ValueError("GAP_BP_ZSTD1 contains non-monotonic zero gap")

    # Accumulate in uint64 to reject wrap-around corruption before indexing.
    pos = np.cumsum(gaps, dtype=np.uint64)
    if int(pos[-1]) >= nelems:
        raise ValueError(f"GAP_BP_ZSTD1 index {int(pos[-1])} out of bounds for {nelems} elements")
    vals = np.frombuffer(raw, dtype="<u2", count=count, offset=planes_end)
    dst_u16[pos] = vals
    return count


def encode_shard_header(meta: dict[str, Any], *, prefix: bytes = b"") -> bytes:
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    return prefix + META_LEN_STRUCT.pack(len(meta_bytes)) + meta_bytes


def encode_shard_payload(meta: dict[str, Any], body: bytes, *, prefix: bytes = b"") -> bytes:
    return encode_shard_header(meta, prefix=prefix) + body


def decode_shard_payload(payload: memoryview | bytes) -> tuple[dict[str, Any], memoryview]:
    view = memoryview(payload)
    if len(view) < META_LEN_STRUCT.size:
        raise ValueError(f"Truncated shard metadata length: {len(view)} bytes")
    (meta_len,) = META_LEN_STRUCT.unpack_from(view, 0)
    if meta_len > _MAX_META_BYTES or META_LEN_STRUCT.size + meta_len > len(view):
        raise ValueError(f"Invalid shard metadata length {meta_len} for payload of {len(view)} bytes")
    meta_end = META_LEN_STRUCT.size + meta_len
    meta = json.loads(view[META_LEN_STRUCT.size : meta_end].tobytes().decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"Shard metadata must be a JSON object, got {type(meta).__name__}")
    return meta, view[meta_end:]


def write_frame(
    sock: socket.socket,
    *,
    msg_type: int,
    stream_id_bytes: bytes,
    base_version: int,
    target_version: int,
    payload: bytes | bytearray | memoryview,
    body: bytes | bytearray | memoryview = b"",
) -> None:
    payload_len = payload.nbytes if isinstance(payload, memoryview) else len(payload)
    body_len = body.nbytes if isinstance(body, memoryview) else len(body)
    total_len = payload_len + body_len
    header = HEADER_STRUCT.pack(MAGIC, msg_type, stream_id_bytes, base_version, target_version, total_len)
    sock.sendall(header)
    if payload:
        sock.sendall(payload)
    if body:
        sock.sendall(body)


def read_exact_into(sock: socket.socket, buf: bytearray) -> bool:
    """Read exactly ``len(buf)`` bytes into ``buf``. Returns False on clean EOF at offset 0."""
    view = memoryview(buf)
    offset = 0
    total = len(buf)
    while offset < total:
        n = sock.recv_into(view[offset:])
        if n == 0:
            if offset == 0:
                return False
            raise EOFError(f"Unexpected EOF after {offset}/{total} bytes")
        offset += n
    return True


def read_frame(
    sock: socket.socket,
    *,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
) -> tuple[int, str, int, int, bytearray] | None:
    header_buf = bytearray(HEADER_STRUCT.size)
    if not read_exact_into(sock, header_buf):
        return None
    magic, msg_type, stream_raw, base_version, target_version, payload_len = HEADER_STRUCT.unpack(header_buf)
    if magic != MAGIC:
        raise ValueError(f"Bad frame magic {magic!r}, expected {MAGIC!r}")
    if payload_len > max_payload_bytes:
        raise ValueError(f"TBD1 frame payload_len {payload_len} exceeds max_payload_bytes {max_payload_bytes}")
    payload = bytearray(payload_len)
    if payload_len and not read_exact_into(sock, payload):
        raise EOFError(f"Unexpected EOF reading payload of {payload_len} bytes")
    return msg_type, stream_id_from_bytes(stream_raw), base_version, target_version, payload
