"""Unit tests for O(T) ChunkedReplayBuffers, RolloutSamplingMask.from_forced_tokens, and rollback safety."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pybase64
import pytest
import torch
from examples.geo3k_vlm.multi_turn import rollout as geo3k_rollout

from miles.rollout.base_types import GenerateFnInput
from miles.rollout.generate_utils.chunked_replay import ChunkedReplayBuffers
from miles.rollout.generate_utils.generate_endpoint_utils import update_sample_from_response
from miles.rollout.generate_utils.sampling_mask import append_forced_sampling_tokens
from miles.rollout.generate_utils.tool_call_utils import append_observation_tokens
from miles.utils.routed_experts import num_forwarded_rows
from miles.utils.sampling_mask import RolloutSamplingMask
from miles.utils.types import Sample


class _StubTokenizer:
    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return " ".join(str(x) for x in ids)


def _b64(arr: np.ndarray) -> tuple[str, str]:
    c = np.ascontiguousarray(arr)
    return pybase64.b64encode(c.tobytes()).decode("ascii"), str(c.dtype)


def _make_turn_reply(
    *,
    prompt_ids: list[int],
    gen_tokens: list[int],
    gen_logprobs: list[float],
    routed_experts_rows: np.ndarray | None = None,
    topk_ids: np.ndarray | None = None,
    topk_lps: np.ndarray | None = None,
    support_rows: list[list[int]] | None = None,
    indexer_rows: np.ndarray | None = None,
    finish_type: str = "stop",
) -> dict:
    meta: dict = {
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": len(gen_tokens),
        "finish_reason": {"type": finish_type},
        "weight_version": "0",
        "output_token_logprobs": [[lp, tok, None] for tok, lp in zip(gen_tokens, gen_logprobs, strict=True)],
    }
    if routed_experts_rows is not None:
        meta["routed_experts"] = _b64(routed_experts_rows)[0]
    if topk_ids is not None and topk_lps is not None:
        idx_b64, idx_dt = _b64(topk_ids.astype(np.int32))
        val_b64, val_dt = _b64(topk_lps.astype(np.float32))
        meta["output_top_logprobs_idx_flat_b64"] = idx_b64
        meta["output_top_logprobs_idx_flat_b64_dtype"] = idx_dt
        meta["output_top_logprobs_val_flat_b64"] = val_b64
        meta["output_top_logprobs_val_flat_b64_dtype"] = val_dt
        meta["output_top_logprobs_shape"] = list(topk_ids.shape)
        meta["output_top_logprobs_null_prefix"] = 0
    if support_rows is not None:
        flat_ids = np.asarray([t for row in support_rows for t in row], dtype=np.int32)
        row_lens = np.asarray([len(row) for row in support_rows], dtype=np.int32)
        sel_lps = np.asarray(gen_logprobs, dtype=np.float32)
        b_ids, d_ids = _b64(flat_ids)
        b_len, d_len = _b64(row_lens)
        b_lp, d_lp = _b64(sel_lps)
        meta["output_token_sampling_mask_flat_b64"] = b_ids
        meta["output_token_sampling_mask_flat_b64_dtype"] = d_ids
        meta["output_token_sampling_mask_row_lengths_b64"] = b_len
        meta["output_token_sampling_mask_row_lengths_b64_dtype"] = d_len
        meta["output_token_sampling_logprobs_flat_b64"] = b_lp
        meta["output_token_sampling_logprobs_flat_b64_dtype"] = d_lp
    if indexer_rows is not None:
        meta["indexer_topk"] = _b64(indexer_rows.astype(np.int32))[0]
        meta["indexer_topk_num_layers"] = indexer_rows.shape[1]
    return {
        "text": " ".join(str(t) for t in gen_tokens),
        "prompt_token_ids": list(prompt_ids),
        "meta_info": meta,
    }


def _make_args(*, k: int = 4, num_layers: int = 2, max_seq_len: int | None = None):
    return SimpleNamespace(
        num_layers=num_layers,
        rollout_top_logprobs_num=k,
        rollout_indexer_topk_num_streams=None,
        max_seq_len=max_seq_len,
        use_rollout_routing_replay=True,
        sglang=SimpleNamespace(common_value=lambda _k: None),
    )


def test_from_forced_tokens_matches_from_mask_list_and_owns_storage():
    tokens = [11, 22, 33, 44, 55]
    fast = RolloutSamplingMask.from_forced_tokens(tokens)
    legacy = RolloutSamplingMask.from_mask_list([[t] for t in tokens])
    assert torch.equal(fast._as_tensors()[0], legacy._as_tensors()[0])
    assert torch.equal(fast._as_tensors()[1], legacy._as_tensors()[1])

    # Mutating a source tensor must not mutate the owned mask storage.
    src = torch.tensor([7, 8, 9], dtype=torch.int32)
    mask = RolloutSamplingMask.from_forced_tokens(src)
    src[0] = 999
    assert mask._as_tensors()[0].tolist() == [7, 8, 9]

    # Empty input matches empty mask list.
    empty = RolloutSamplingMask.from_forced_tokens([])
    assert len(empty) == 0
    assert empty._as_tensors()[0].numel() == 0
    assert empty._as_tensors()[1].tolist() == [0]

    # prefix() owns its own storage (does not alias parent buffer).
    pref = fast.prefix(2)
    assert pref._as_tensors()[0].tolist() == [11, 22]
    assert pref._as_tensors()[1].tolist() == [0, 1, 2]
    assert pref._as_tensors()[0].data_ptr() != fast._as_tensors()[0].data_ptr()


@pytest.mark.parametrize("end_with_obs", [False, True], ids=["end-on-gen", "end-on-obs"])
def test_chunked_replay_matches_eager_update_and_observation_bit_for_bit(end_with_obs: bool):
    """Multi-turn update_sample_from_response + append_observation_tokens matches eager bit-for-bit."""
    rng = np.random.default_rng(123)
    args = _make_args(k=4, num_layers=2)
    tok = _StubTokenizer()
    prompt_ids = [1, 2, 3, 4, 5]

    turns_spec = [
        ([10, 11, 12, 13], [-0.1, -0.2, -0.3, -0.4], [100, 101, 102]),
        ([20, 21, 22], [-0.5, -0.6, -0.7], [200, 201]),
        ([30, 31, 32, 33, 34], [-0.2, -0.3, -0.4, -0.5, -0.6], [300, 301, 302, 303]),
    ]

    async def _run(*, chunked: bool) -> Sample:
        sample = Sample(prompt="p", tokens=list(prompt_ids))
        bufs = ChunkedReplayBuffers.from_sample(sample) if chunked else None
        local_rng = np.random.default_rng(123)
        for idx, (gen_toks, gen_lps, obs_toks) in enumerate(turns_spec):
            start = (
                bufs.routed_experts_forwarded_rows
                if bufs is not None
                else num_forwarded_rows(sample.rollout_routed_experts)
            )
            new_re_rows = len(sample.tokens) + len(gen_toks) - 1 - start
            re_arr = local_rng.integers(1, 16, size=(new_re_rows, 2, 2), dtype=np.int32)
            topk_ids = np.array([[t, t + 1000, t + 2000, t + 3000] for t in gen_toks], dtype=np.int32)
            topk_lps = np.array([[lp, lp - 1.0, lp - 2.0, lp - 3.0] for lp in gen_lps], dtype=np.float32)
            support = [[t, t + 1000] for t in gen_toks]
            indexer = local_rng.integers(0, 64, size=(len(sample.tokens) + len(gen_toks) - 1, 2, 4), dtype=np.int32)
            payload = {
                "input_ids": list(sample.tokens),
                "return_sampling_mask": True,
                "top_logprobs_num": 4,
                "routed_experts_start_len": start,
                "sampling_logprobs_mode": "selected",
            }
            output = _make_turn_reply(
                prompt_ids=sample.tokens,
                gen_tokens=gen_toks,
                gen_logprobs=gen_lps,
                routed_experts_rows=re_arr,
                topk_ids=topk_ids,
                topk_lps=topk_lps,
                support_rows=support,
                indexer_rows=indexer,
            )
            await update_sample_from_response(
                args,
                sample,
                payload=payload,
                output=output,
                update_loss_mask=True,
                tokenizer=tok,
                replay_buffers=bufs,
            )
            if idx < len(turns_spec) - 1 or end_with_obs:
                append_observation_tokens(sample, obs_toks, tokenizer=tok, replay_buffers=bufs)
        if bufs is not None:
            bufs.materialize(sample)
        return sample

    _ = rng
    s_eager = asyncio.run(_run(chunked=False))
    s_chunk = asyncio.run(_run(chunked=True))

    assert s_chunk.tokens == s_eager.tokens
    assert s_chunk.response == s_eager.response
    assert s_chunk.response_length == s_eager.response_length
    assert s_chunk.loss_mask == s_eager.loss_mask
    assert s_chunk.rollout_log_probs == s_eager.rollout_log_probs
    assert np.array_equal(s_chunk.rollout_routed_experts, s_eager.rollout_routed_experts)
    assert s_chunk.rollout_routed_experts.dtype == s_eager.rollout_routed_experts.dtype
    assert np.array_equal(s_chunk.rollout_topk_token_ids, s_eager.rollout_topk_token_ids)
    assert np.array_equal(s_chunk.rollout_topk_log_probs, s_eager.rollout_topk_log_probs)
    assert np.array_equal(s_chunk.rollout_indexer_topk, s_eager.rollout_indexer_topk)
    assert s_chunk.rollout_indexer_topk.dtype == s_eager.rollout_indexer_topk.dtype
    e_ids, e_off = s_eager.rollout_sampling_mask._as_tensors()
    c_ids, c_off = s_chunk.rollout_sampling_mask._as_tensors()
    assert torch.equal(c_ids, e_ids) and torch.equal(c_off, e_off)


def test_chunked_replay_preserves_narrow_uint8_routed_experts_dtype_and_widens_only_when_padded():
    """Matches zstd narrow uint8 routed experts: stays uint8 when forwarded, widens to int16 only on trailing -1 pad."""
    patch1 = np.full((4, 2, 2), 3, dtype=np.uint8)
    patch2 = np.full((5, 2, 2), 7, dtype=np.uint8)

    # Case 1: observation padding replaced by next turn's forward -> stays uint8.
    s1 = Sample(prompt="p", tokens=list(range(10)))
    bufs1 = ChunkedReplayBuffers()
    bufs1.append_routed_experts(patch1, start=0)
    bufs1.pad_routed_experts(2)
    assert bufs1.routed_experts_forwarded_rows == 4
    bufs1.append_routed_experts(patch2, start=4)
    bufs1.materialize(s1)
    assert s1.rollout_routed_experts.dtype == np.uint8
    assert s1.rollout_routed_experts.shape == (9, 2, 2)

    # Case 2: episode ends right after an observation -> widens uint8 -> int16 for -1 padding.
    s2 = Sample(prompt="p", tokens=list(range(7)))
    bufs2 = ChunkedReplayBuffers()
    bufs2.append_routed_experts(patch1, start=0)
    bufs2.pad_routed_experts(2)
    bufs2.materialize(s2)
    assert s2.rollout_routed_experts.dtype == np.int16
    assert s2.rollout_routed_experts.shape == (6, 2, 2)
    assert np.all(s2.rollout_routed_experts[:4] == 3)
    assert np.all(s2.rollout_routed_experts[4:] == -1)


def test_chunked_replay_from_sample_resumes_padded_routed_experts():
    """Resuming a sample that already holds routed_experts with trailing -1 padding preserves forwarded prefix."""
    held = np.concatenate(
        [np.full((4, 2, 2), 5, dtype=np.int16), np.full((3, 2, 2), -1, dtype=np.int16)],
        axis=0,
    )
    sample = Sample(prompt="p", tokens=list(range(11)), rollout_routed_experts=held)
    bufs = ChunkedReplayBuffers.from_sample(sample)
    assert sample.rollout_routed_experts is None
    assert bufs.routed_experts_forwarded_rows == 4

    patch = np.full((6, 2, 2), 9, dtype=np.uint8)
    bufs.append_routed_experts(patch, start=4)
    bufs.materialize(sample)
    assert sample.rollout_routed_experts.dtype == np.uint8
    assert sample.rollout_routed_experts.shape == (10, 2, 2)
    assert np.all(sample.rollout_routed_experts[:4] == 5)
    assert np.all(sample.rollout_routed_experts[4:] == 9)


def test_strip_last_output_tokens_does_not_underflow_when_unexpanded_obs_was_not_in_replay():
    """Rolling back an observation not yet appended to replay arrays clips cleanly without underflowing."""
    tok = _StubTokenizer()
    # Turn 1: 4 prompt tokens + 4 generated tokens -> 7 routed_experts rows, 4 topk/mask rows.
    sample = Sample(
        prompt="p",
        tokens=[1, 2, 3, 4, 10, 11, 12, 13],
        response_length=4,
        loss_mask=[1, 1, 1, 1],
        rollout_log_probs=[-0.1, -0.2, -0.3, -0.4],
        rollout_routed_experts=np.arange(7 * 2 * 2, dtype=np.int32).reshape(7, 2, 2),
        rollout_topk_token_ids=np.full((4, 2), 10, dtype=np.int32),
        rollout_topk_log_probs=np.full((4, 2), -0.5, dtype=np.float32),
        rollout_sampling_mask=RolloutSamplingMask.from_forced_tokens([10, 11, 12, 13]),
    )
    # Simulate appending a 6-token unexpanded observation before next forward (not yet in replay arrays).
    obs = [50, 51, 52, 53, 54, 55]
    sample.tokens.extend(obs)
    sample.response_length += len(obs)
    sample.loss_mask.extend([0] * len(obs))
    sample.rollout_log_probs.extend([0.0] * len(obs))

    # Roll back those 6 observation tokens: replay arrays must keep all 4 turn-1 rows (not underflow!).
    sample.strip_last_output_tokens(len(obs), tok)
    assert sample.response_length == 4
    assert len(sample.tokens) == 8
    assert sample.rollout_routed_experts.shape == (7, 2, 2)
    assert sample.rollout_topk_token_ids.shape == (4, 2)
    assert sample.rollout_topk_log_probs.shape == (4, 2)
    assert len(sample.rollout_sampling_mask) == 4


def test_chunked_replay_truncation_and_rollback_match_eager():
    """Truncating via update_sample_from_response + max_seq_len matches eager bit-for-bit."""
    args = _make_args(k=3, num_layers=2, max_seq_len=10)
    tok = _StubTokenizer()

    async def _run(*, chunked: bool) -> Sample:
        sample = Sample(prompt="p", tokens=[1, 2, 3, 4])
        bufs = ChunkedReplayBuffers.from_sample(sample) if chunked else None
        expanded_prompt = [1, 2, 99, 99, 99, 3, 4]  # 7 tokens after expansion
        gen_toks = [10, 11, 12, 13, 14]  # 12 total -> trimmed by 2 to max_seq_len=10
        gen_lps = [-0.1, -0.2, -0.3, -0.4, -0.5]
        re_arr = np.arange((len(expanded_prompt) + len(gen_toks) - 1) * 2 * 2, dtype=np.int32).reshape(-1, 2, 2)
        topk_ids = np.array([[t, t + 100, t + 200] for t in gen_toks], dtype=np.int32)
        topk_lps = np.array([[lp, lp - 1.0, lp - 2.0] for lp in gen_lps], dtype=np.float32)
        support = [[t, t + 100] for t in gen_toks]
        payload = {
            "input_ids": list(sample.tokens),
            "return_prompt_token_ids": True,
            "return_sampling_mask": True,
            "top_logprobs_num": 3,
            "routed_experts_start_len": 0,
            "sampling_logprobs_mode": "selected",
        }
        output = _make_turn_reply(
            prompt_ids=expanded_prompt,
            gen_tokens=gen_toks,
            gen_logprobs=gen_lps,
            routed_experts_rows=re_arr,
            topk_ids=topk_ids,
            topk_lps=topk_lps,
            support_rows=support,
        )
        await update_sample_from_response(
            args,
            sample,
            payload=payload,
            output=output,
            update_loss_mask=True,
            tokenizer=tok,
            replay_buffers=bufs,
        )
        if bufs is not None:
            bufs.materialize(sample)
        return sample

    s_eager = asyncio.run(_run(chunked=False))
    s_chunk = asyncio.run(_run(chunked=True))

    assert s_chunk.status == Sample.Status.TRUNCATED
    assert len(s_chunk.tokens) == 10
    assert s_chunk.tokens == s_eager.tokens
    assert s_chunk.response_length == s_eager.response_length == 3
    assert np.array_equal(s_chunk.rollout_routed_experts, s_eager.rollout_routed_experts)
    assert np.array_equal(s_chunk.rollout_topk_token_ids, s_eager.rollout_topk_token_ids)
    assert np.array_equal(s_chunk.rollout_topk_log_probs, s_eager.rollout_topk_log_probs)
    assert torch.equal(
        s_chunk.rollout_sampling_mask._as_tensors()[0],
        s_eager.rollout_sampling_mask._as_tensors()[0],
    )


def test_geo3k_multiturn_chunked_routed_experts_end_to_end(monkeypatch: pytest.MonkeyPatch):
    """examples/geo3k_vlm/multi_turn/rollout.generate uses ChunkedReplayBuffers and materializes exact R3 rows."""
    layers, topk = 2, 2
    env = SimpleNamespace(reset=Mock(), close=Mock())
    sample = Sample(prompt="q", tokens=[1, -101, 2], loss_mask=[], rollout_log_probs=[])
    state = SimpleNamespace(
        args=SimpleNamespace(
            partial_rollout=False,
            multimodal_token_space_processing=True,
            max_seq_len=100,
            use_rollout_routing_replay=True,
            num_layers=layers,
        ),
        tokenizer=_StubTokenizer(),
        processor=None,
    )

    turn = {"n": 0}
    expected_re = []

    async def fake_post(url, payload):
        turn["n"] += 1
        t = turn["n"]
        start = payload["routed_experts_start_len"]
        prompt_ids = list(payload["input_ids"])
        if t == 1:
            prompt_ids = [1, 9, 9, 9, 2]  # expand -101 -> 3 tokens
        gen = [20 + t, 30 + t]
        n_rows = len(prompt_ids) + len(gen) - 1 - start
        patch = np.full((n_rows, layers, topk), t, dtype=np.int32)
        expected_re.append(patch)
        return _make_turn_reply(
            prompt_ids=prompt_ids,
            gen_tokens=gen,
            gen_logprobs=[-0.1, -0.2],
            routed_experts_rows=patch,
        )

    obs_calls = {"n": 0}

    def fake_env_step(*_args, **_kwargs):
        obs_calls["n"] += 1
        if obs_calls["n"] == 1:
            return [50, 51], [], None, None, False
        return None, None, None, None, True

    monkeypatch.setattr(geo3k_rollout, "post", fake_post)
    monkeypatch.setattr(
        geo3k_rollout, "_initialize_resources", lambda args, s: (env, None, {"max_turns": 4}, "http://fake")
    )
    monkeypatch.setattr(geo3k_rollout, "_prepare_start_state", Mock(return_value=(None, [], 90, [])))
    monkeypatch.setattr(geo3k_rollout, "_process_env_step", fake_env_step)

    out = asyncio.run(
        geo3k_rollout.generate(
            GenerateFnInput(state=state, sample=sample, sampling_params={"max_new_tokens": 20}, evaluation=False)
        )
    )
    res = out.samples
    assert res.status == Sample.Status.COMPLETED
    expected = np.concatenate(expected_re, axis=0)
    assert np.array_equal(res.rollout_routed_experts, expected)
    assert len(res.rollout_routed_experts) == len(res.tokens) - 1


def test_append_forced_sampling_tokens_fast_path():
    sample = Sample(
        prompt="p",
        tokens=[1, 2, 10, 11],
        response_length=2,
        rollout_sampling_mask=RolloutSamplingMask.from_mask_list([[10, 12], [11]]),
    )
    append_forced_sampling_tokens(sample, [50, 51, 52])
    ids, offsets = sample.rollout_sampling_mask._as_tensors()
    assert ids.tolist() == [10, 12, 11, 50, 51, 52]
    assert offsets.tolist() == [0, 2, 3, 4, 5, 6]


def test_chunked_replay_30_turn_accumulation_scales_linearly():
    """Sanity check that 30-turn accumulation produces exact shapes and values via single final concat."""
    sample = Sample(prompt="p", tokens=list(range(200)))
    bufs = ChunkedReplayBuffers()
    turns = 30
    gen_per_turn = 128
    obs_per_turn = 64
    k = 16
    for t in range(turns):
        re_rows = (200 if t == 0 else obs_per_turn) + gen_per_turn - (1 if t == 0 else 0)
        bufs.append_routed_experts(
            np.full((re_rows, 2, 2), t + 1, dtype=np.int32), start=bufs.routed_experts_forwarded_rows
        )
        bufs.append_topk(
            np.full((gen_per_turn, k), t, dtype=np.int32),
            np.full((gen_per_turn, k), -0.5, dtype=np.float32),
            k,
        )
        bufs.append_mask(RolloutSamplingMask.from_forced_tokens(range(gen_per_turn)))
        sample.tokens.extend(range(gen_per_turn))
        sample.response_length += gen_per_turn
        if t < turns - 1:
            bufs.pad_routed_experts(obs_per_turn)
            bufs.pad_topk(obs_per_turn)
            bufs.pad_mask(range(obs_per_turn))
            sample.tokens.extend(range(obs_per_turn))
            sample.response_length += obs_per_turn

    bufs.materialize(sample)
    assert sample.rollout_routed_experts.shape == (len(sample.tokens) - 1, 2, 2)
    assert sample.rollout_topk_token_ids.shape == (sample.response_length, k)
    assert sample.rollout_topk_log_probs.shape == (sample.response_length, k)
    assert len(sample.rollout_sampling_mask) == sample.response_length
