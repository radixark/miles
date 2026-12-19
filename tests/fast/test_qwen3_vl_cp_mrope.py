"""CPU unit test for the Qwen3-VL CP+THD packed mRoPE reconstruction (issue #1296).

Under context parallelism each rank's THD row holds only its zigzag chunks of every packed
segment. `_reassemble_full_row` de-interleaves the all-gathered per-rank rows back to the
full natural-order row so per-segment MRoPE positions can be rebuilt and re-sliced. This
test checks that reconstruction is the exact inverse of `slice_with_cp` (the function miles
uses to shard the tokens), and that re-slicing with `_natural_to_zigzag_slice` round-trips.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from miles_plugins.models.qwen3_vl import _natural_to_zigzag_slice, _reassemble_full_row, _segment_positions


def _slice_with_cp(tokens, cp_size, cp_rank, pad_value=0):
    """Reference copy of cp_utils.slice_with_cp's THD zigzag slicing (per sample)."""
    token_len = len(tokens)
    chunk = (token_len + 2 * cp_size - 1) // (2 * cp_size)
    pad = 2 * cp_size * chunk - token_len
    if pad:
        tokens = F.pad(tokens, (0, pad), value=pad_value)
    s1, e1 = chunk * cp_rank, chunk * (cp_rank + 1)
    s2, e2 = chunk * (2 * cp_size - cp_rank - 1), chunk * (2 * cp_size - cp_rank)
    return torch.cat([tokens[s1:e1], tokens[s2:e2]])


def _build_like_get_batch(sample_lens, cp_size, pad_size=8):
    """Mimic miles get_batch THD+CP packing: per-sample zigzag slice, concat, pad, cu*cp."""
    samples = []
    base = 1
    for L in sample_lens:
        samples.append(torch.arange(base, base + L))  # unique nonzero ids
        base += L
    per_rank = []
    for r in range(cp_size):
        row = torch.cat([_slice_with_cp(t, cp_size, r) for t in samples])
        per_rank.append(row)
    cu = [0]
    for t in samples:
        cu.append(cu[-1] + _slice_with_cp(t, cp_size, 0).size(0))
    final_pad = (pad_size - per_rank[0].size(0) % pad_size) % pad_size
    if final_pad:
        per_rank = [F.pad(row, (0, final_pad), value=0) for row in per_rank]
        cu.append(cu[-1] + final_pad)
    cu = [x * cp_size for x in cu]
    return samples, per_rank, cu


@pytest.mark.parametrize(
    "cp_size,sample_lens",
    [(2, [10, 7, 13]), (2, [16, 16]), (4, [20, 9, 30, 5]), (2, [3]), (4, [40, 17])],
)
def test_reassemble_is_inverse_of_slice_with_cp(cp_size, sample_lens):
    samples, per_rank, cu = _build_like_get_batch(sample_lens, cp_size)
    local_len = per_rank[0].size(0)
    assert cu[-1] == cp_size * local_len

    full = _reassemble_full_row(per_rank, cu, cp_size)
    assert full is not None and full.numel() == cu[-1]

    # Each real sample's tokens reappear (in order) at the start of its segment.
    for i, t in enumerate(samples):
        seg = full[cu[i] : cu[i + 1]]
        assert torch.equal(seg[: t.numel()], t)

    # Re-slicing the full row per segment recovers exactly each rank's local chunks.
    for r in range(cp_size):
        recon = []
        for i in range(len(cu) - 1):
            recon.append(_natural_to_zigzag_slice(full[cu[i] : cu[i + 1]], cp_size, r, dim=0))
        assert torch.equal(torch.cat(recon), per_rank[r])


def test_reassemble_bails_on_indivisible_segment():
    # A segment length not divisible by 2*cp -> None (caller falls back to dense path).
    cu = [0, 6]  # 6 not divisible by 2*cp=4
    gathered = [torch.zeros(3, dtype=torch.long), torch.zeros(3, dtype=torch.long)]
    assert _reassemble_full_row(gathered, cu, cp_size=2) is None


IMAGE, VIDEO, VISION_START, VISION_END, STAMP = 11, 12, 13, 14, 15


def _clip_tokens(grid_t: int, frame_tokens: int) -> list[int]:
    # SGLang's token-space expansion: every frame has its own timestamp and vision start.
    frames = sum(([STAMP, VISION_START] + [VIDEO] * frame_tokens + [VISION_END] for _ in range(grid_t)), [])
    return [VISION_START] + frames + [VISION_END]


def _bridge_get_rope_index(merge, image_id, video_id, vision_start, input_ids, *, image_grid_thw, video_grid_thw, **_):
    """Megatron-Bridge's contract: each video row is split into one row per frame, then every vision start followed
    by a video token takes the next row, which must cover that frame's tokens."""
    frames = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
    ids = input_ids[0].tolist()
    starts = [i for i in range(len(ids) - 1) if ids[i] == vision_start and ids[i + 1] == video_id]
    assert len(starts) == frames.shape[0], f"{len(starts)} frames in the segment, {frames.shape[0]} grid rows"
    for start, (_, h, w) in zip(starts, frames.tolist(), strict=True):
        run = next(i for i in range(start + 1, len(ids)) if ids[i] != video_id) - start - 1
        assert run == h * w // merge**2
    return torch.zeros(3, 1, len(ids), dtype=torch.long), None


def test_packed_clip_segments_each_get_their_own_frames_grid_rows():
    model = SimpleNamespace(
        config=SimpleNamespace(spatial_merge_size=2),
        image_token_id=IMAGE,
        video_token_id=VIDEO,
        vision_start_token_id=VISION_START,
    )
    first = [1, 2] + _clip_tokens(grid_t=2, frame_tokens=4) + [3]
    second = [4] + _clip_tokens(grid_t=3, frame_tokens=8) + [5, 6]
    flat = torch.tensor(first + second)
    cu = [0, len(first), len(first) + len(second)]
    segments = _segment_positions(
        model,
        flat,
        cu,
        torch.tensor(cu),
        {"video_grid_thw": torch.tensor([[2, 4, 4], [3, 4, 8]])},
        _bridge_get_rope_index,
    )
    assert [segment.shape[-1] for segment in segments] == [len(first), len(second)]
