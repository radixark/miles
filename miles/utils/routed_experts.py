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


def uses_addition_r3(pause_generation_mode: str) -> bool:
    """Whether R3 may fetch only the rows a sample does not hold yet.

    ``retract`` may recompute (and re-route) earlier rows on a weight update, so it
    fetches every row; the other pause modes keep prior rows.
    """
    return pause_generation_mode != "retract"


def decode_routed_experts(
    meta_info: dict, num_tokens: int, num_layers: int, *, allow_extra_tail_row: bool = False
) -> np.ndarray | None:
    """``[num_tokens, num_layers, topk]`` rows, or None if the response carries none.

    ``allow_extra_tail_row``: SGLang may also forward the final token at a stop edge;
    that row feeds no training position and is dropped.
    """
    payload = meta_info.get("routed_experts")
    if payload is None:
        return None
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
    if flat.size == 0:
        return flat.reshape(0, num_layers, 0)
    topk = flat.size // max(1, num_tokens * num_layers)
    if topk == 0 or flat.size % (num_layers * topk):
        raise ValueError(f"routed_experts payload of {flat.size} ids does not fit ({num_tokens}, {num_layers}, topk)")
    return flat.reshape(-1, num_layers, topk)
