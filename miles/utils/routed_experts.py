"""Decode SGLang's routed-experts payloads for rollout routing replay (R3).

SGLang returns raw int32 rows by default and, with ``--sglang-routed-experts-encoding zstd``,
its compressed payload (``sglang.srt.state_capturer.routed_experts_codec``), whose rows
arrive in the capturer's narrow host dtype; rollout keeps them that narrow and the
trainer widens them before padding.
"""

import numpy as np
import pybase64
from sglang.srt.state_capturer.routed_experts_codec import decode_routed_experts as _decode_zstd
from sglang.srt.state_capturer.routed_experts_codec import is_zstd_routed_experts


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
    if is_zstd_routed_experts(payload):
        rows = _decode_zstd(payload)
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
