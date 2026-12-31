from types import SimpleNamespace

import numpy as np
import pybase64
import pytest
from sglang.srt.state_capturer import routed_experts_codec
from sglang.srt.state_capturer.routed_experts_codec import RoutedExpertsEncoder

from miles.rollout.generate_utils.generate_endpoint_utils import _merge_routed_experts
from miles.utils.routed_experts import (
    ROUTED_EXPERTS_DTYPES,
    decode_routed_experts,
    narrow_routed_experts,
    num_forwarded_rows,
)
from miles.utils.types import Sample

_ENCODER = RoutedExpertsEncoder()


def _routing(num_tokens, num_layers=3, topk=4, num_experts=128, dtype=np.uint8, seed=0):
    rng = np.random.default_rng(seed)
    rows = np.argsort(rng.random((num_tokens, num_layers, num_experts)), axis=-1)[..., :topk]
    return np.sort(rows, axis=-1).astype(dtype)


def _payload(rows):
    return _ENCODER.encode(rows)


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.int32])
def test_decode_keeps_the_captured_dtype(dtype):
    rows = _routing(9, dtype=dtype)
    out = decode_routed_experts(_payload(rows), 9, 3)
    assert out.dtype == dtype
    np.testing.assert_array_equal(out, rows)


def _int32_payload(rows):
    return pybase64.b64encode(rows.astype(np.int32).tobytes()).decode()


def test_decode_reads_the_default_int32_payload():
    rows = _routing(9, dtype=np.int32)
    out = decode_routed_experts(_int32_payload(rows), 9, 3)
    assert out.dtype == np.int32
    np.testing.assert_array_equal(out, rows)
    np.testing.assert_array_equal(
        decode_routed_experts(_int32_payload(rows), 8, 3, allow_extra_tail_row=True), rows[:8]
    )
    with pytest.raises(ValueError):
        decode_routed_experts(_int32_payload(rows[:, :2]), 9, 3)
    assert decode_routed_experts(_int32_payload(rows[:0]), 0, 3).shape == (0, 3, 0)


def test_decode_drops_only_an_allowed_stop_edge_tail_row():
    rows = _routing(6)
    np.testing.assert_array_equal(decode_routed_experts(_payload(rows), 5, 3, allow_extra_tail_row=True), rows[:5])
    with pytest.raises(ValueError, match="do not match"):
        decode_routed_experts(_payload(rows), 5, 3)


def test_decode_rejects_wrong_layer_count():
    with pytest.raises(ValueError, match="do not match"):
        decode_routed_experts(_payload(_routing(4, num_layers=2)), 4, 3)


def test_dtypes_match_the_sglang_codec():
    assert ROUTED_EXPERTS_DTYPES == routed_experts_codec.ROUTED_EXPERTS_DTYPES


def test_decode_empty_payload():
    assert decode_routed_experts(_payload(_routing(0)), 0, 3).shape == (0, 3, 4)


def test_decode_rejects_all_zero_payload():
    with pytest.raises(AssertionError, match="all zeros"):
        decode_routed_experts(_payload(np.zeros((2, 3, 4), np.uint8)), 2, 3)


def test_additional_r3_appends_only_new_rows():
    rows = _routing(10)
    sample = Sample(tokens=list(range(7)), rollout_routed_experts=rows[:6])
    payload = {"input_ids": list(range(8)), "return_routed_experts": True, "routed_experts_start_len": 6}

    sample.tokens = list(range(11))  # input (8) + 3 generated tokens -> 10 rows
    meta_info = {"routed_experts": _payload(rows[6:]), "prompt_tokens": 8, "completion_tokens": 3}
    merged = _merge_routed_experts(SimpleNamespace(num_layers=3), sample, payload, {"meta_info": meta_info})
    np.testing.assert_array_equal(merged, rows)


def test_additional_r3_replaces_the_padded_rows_of_a_tool_observation():
    rows = _routing(10)
    # rows 6-7 pad a tool observation no forward ran (signed, as append_observation_tokens leaves them)
    padded = np.concatenate((rows[:6], np.full((2, *rows.shape[1:]), -1))).astype(np.int16)
    assert num_forwarded_rows(padded) == 6
    sample = Sample(tokens=list(range(9)), rollout_routed_experts=padded)
    payload = {"input_ids": list(range(8)), "return_routed_experts": True, "routed_experts_start_len": 6}

    sample.tokens = list(range(11))  # input (8) + 3 generated tokens -> 10 rows
    meta_info = {"routed_experts": _payload(rows[6:]), "prompt_tokens": 8, "completion_tokens": 3}
    merged = _merge_routed_experts(SimpleNamespace(num_layers=3), sample, payload, {"meta_info": meta_info})
    np.testing.assert_array_equal(merged, rows)
    assert merged.dtype == rows.dtype  # the padding's signed dtype does not outlive the padding


def test_num_forwarded_rows_leaves_out_only_trailing_padding():
    rows = _routing(4, dtype=np.int16)
    pad = np.full((2, *rows.shape[1:]), -1, dtype=np.int16)
    assert num_forwarded_rows(None) == 0
    assert num_forwarded_rows(rows) == 4
    assert num_forwarded_rows(rows.astype(np.uint8)) == 4
    assert num_forwarded_rows(np.concatenate((rows, pad))) == 4
    assert num_forwarded_rows(pad) == 0


@pytest.mark.parametrize(
    ("values", "expected_dtype"),
    [
        ([0, 7, 255], np.uint8),
        ([0, 256, 32767], np.int16),
        ([-1, 0, 255], np.int16),
        ([-32768, 32767], np.int16),
        ([0, 32768], np.int32),
        ([-32769, 0], np.int32),
    ],
)
def test_narrow_routed_experts_selects_narrowest_lossless_dtype(values, expected_dtype):
    rows = np.array(values, dtype=np.int32).reshape(-1, 1, 1)
    out = narrow_routed_experts(rows)
    assert out.dtype == expected_dtype
    assert out.dtype in ROUTED_EXPERTS_DTYPES
    np.testing.assert_array_equal(out.astype(np.int32), rows)


def test_narrow_routed_experts_leaves_non_int32_and_empty_unchanged():
    empty = np.empty((0, 2, 4), dtype=np.int32)
    assert narrow_routed_experts(empty) is empty
    u8 = np.array([1, 2], dtype=np.uint8)
    assert narrow_routed_experts(u8) is u8
    i16 = np.array([1, 2], dtype=np.int16)
    assert narrow_routed_experts(i16) is i16


def test_merge_routed_experts_promotes_when_earlier_turn_exceeds_patch_dtype():
    # Turn 1 holds expert id 300 (int16); turn 2 holds only ids < 256 (narrowed to uint8).
    turn1 = np.array([[[300, 1]], [[2, 3]]], dtype=np.int16)
    turn2 = np.array([[[4, 5]]], dtype=np.int32)
    sample = Sample(tokens=[0, 1, 2, 3], rollout_routed_experts=turn1)
    payload = {"input_ids": [0, 1, 2], "return_routed_experts": True, "routed_experts_start_len": 2}
    meta_info = {"routed_experts": _int32_payload(turn2), "prompt_tokens": 3, "completion_tokens": 1}
    merged = _merge_routed_experts(SimpleNamespace(num_layers=1), sample, payload, {"meta_info": meta_info})
    assert merged.dtype == np.int16
    assert int(merged[0, 0, 0]) == 300
