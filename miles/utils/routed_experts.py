"""Decode SGLang's routed-experts payloads for rollout routing replay (R3).

SGLang returns raw int32 rows by default and, with ``--sglang-routed-experts-encoding zstd``,
its compressed payload (``sglang.srt.state_capturer.routed_experts_codec``), whose rows
arrive in the capturer's narrow host dtype; rollout keeps them that narrow and the
trainer widens them before padding. The codec is imported only for a zstd payload, so
Miles also runs on SGLang builds without it.
"""

import numpy as np
import pybase64

# Every dtype rollout routed-experts rows may hold: the zstd payload's host dtypes
# (``routed_experts_codec.ROUTED_EXPERTS_DTYPES``), which include the default int32.
ROUTED_EXPERTS_DTYPES = (np.dtype("|u1"), np.dtype("<i2"), np.dtype("<i4"))
# The zstd payload's magic; a base64 int32 payload cannot start with it.
_ZSTD_MAGIC = b"SGRE"


def narrow_routed_experts(rows: np.ndarray) -> np.ndarray:
    """Losslessly narrow an ``int32`` routed-experts array to ``uint8`` or ``int16`` when its values fit.

    Matches the narrow dtypes already stored by the ``zstd`` codec (``ROUTED_EXPERTS_DTYPES``); non-``int32`` and
    empty arrays are returned unchanged.
    """
    if rows.dtype != np.dtype(np.int32) or rows.size == 0:
        return rows
    lo = int(rows.min())
    hi = int(rows.max())
    if lo >= 0 and hi <= np.iinfo(np.uint8).max:
        return rows.astype(np.uint8)
    if np.iinfo(np.int16).min <= lo and hi <= np.iinfo(np.int16).max:
        return rows.astype(np.int16)
    return rows


def num_forwarded_rows(rows: np.ndarray | None) -> int:
    """Rows a forward produced, leaving out the trailing -1 rows of tokens no forward ran yet.

    ``append_observation_tokens`` pads a tool observation with -1 rows; an incremental fetch starts
    at the first of them, so the next forward's rows replace them.
    """
    if rows is None or len(rows) == 0:
        return 0
    forwarded = np.flatnonzero(~(rows.reshape(len(rows), -1) == -1).all(axis=1))
    return int(forwarded[-1]) + 1 if forwarded.size else 0


def decode_routed_experts(
    payload: str, num_tokens: int, num_layers: int, *, allow_extra_tail_row: bool = False
) -> np.ndarray:
    """``[num_tokens, num_layers, topk]`` rows of a response's ``meta_info["routed_experts"]``.

    ``allow_extra_tail_row``: SGLang may also forward the final token at a stop edge;
    that row feeds no training position and is dropped.
    """
    if pybase64.b64decode(payload[:8])[:4] == _ZSTD_MAGIC:
        from sglang.srt.state_capturer.routed_experts_codec import decode_routed_experts as decode_zstd

        rows = decode_zstd(payload)
    else:
        rows = _decode_int32(payload, num_tokens, num_layers)
    if allow_extra_tail_row and rows.shape[0] == num_tokens + 1:
        rows = rows[:num_tokens]
    if rows.shape[:2] != (num_tokens, num_layers):
        raise ValueError(f"routed_experts rows {rows.shape} do not match ({num_tokens}, {num_layers}, topk)")
    assert rows.size == 0 or rows.any(), (
        "routed_experts payload is all zeros: the sglang engine did not capture routed experts "
        "(topk-bypassing --moe-runner-backend such as flashinfer_trtllm?)."
    )
    return rows


def _decode_int32(payload: str, num_tokens: int, num_layers: int) -> np.ndarray:
    """Raw int32 rows, whose topk is recovered from the payload length."""
    flat = np.frombuffer(pybase64.b64decode(payload, validate=True), dtype=np.int32)
    if flat.size == 0:  # no rows, so no topk to recover
        return flat.reshape(0, num_layers, 0)
    return flat.reshape(-1, num_layers, flat.size // (num_tokens * num_layers))
