"""Gap frames on CUDA: compressed bytes against a CPU reference, fused GpuBatchEncoder path,
dense fallback decoding, descriptor-aware direct sparse scatter across all CUDA layouts
(contiguous, TP col-sharded, 2D transpose, NVFP4 blocked_2d scales, multi-destination), and
corrupt or truncated frame refusal.

python -m pytest tests/manual/gpu_delta/test_gap.py -q
Requires CUDA; no model is loaded.
"""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from miles_gpu_delta.receiver.receiver import PreparedDelta, _PreparedBatch
from miles_gpu_delta.utils.apply import apply_geometry, prepare_status_check
from miles_gpu_delta.utils.codec import GapDecoder
from miles_gpu_delta.utils.encoder import GpuBatchEncoder
from miles_gpu_delta.utils.gap import (
    DESC_MODE_2D_STRIDED_TO_CONTIG,
    DESC_MODE_AFFINE,
    DESC_MODE_CONTIG_TO_2D_INNER,
    DESC_MODE_CONTIGUOUS,
    DESC_MODE_CONTIGUOUS_SRC,
    GapCompressor,
    gap_bytes_for_frame,
    pack_direct_descriptors,
)

MIB = 1 << 20
TILE, BLOCK = 1 << 16, 1 << 12
# Reference frame: changes 0x11, 0x22, 0x33 at 0, 300 and 70300.
GOLDEN = bytes.fromhex("002c70" "000111" "000001" "112233")
POISON = 0xA5


def _changed(nbytes, positions, seed):
    frame = np.zeros(nbytes, dtype=np.uint8)
    frame[positions] = np.random.default_rng(seed).integers(1, 256, len(positions), dtype=np.uint8)
    return frame


def _scattered(nbytes, density, seed):
    rng = np.random.default_rng(seed)
    frame = rng.integers(1, 256, nbytes, dtype=np.uint8)
    frame[rng.random(nbytes) >= density] = 0
    return frame


FRAMES = {
    "a change at 0": _changed(MIB, [0], 0),
    "around block edges": _changed(MIB, [BLOCK - 1, BLOCK, 2 * BLOCK - 1, 2 * BLOCK], 1),
    "around tile edges": _changed(MIB, [TILE - 1, TILE, 2 * TILE - 1, 2 * TILE, MIB - TILE], 2),
    "empty tiles between changes": _changed(MIB, [10, 3 * TILE + 5], 3),
    "a gap past 64 KiB in 4 MiB": _changed(4 * MIB, [5, 3 * MIB + 12], 4),
    "the last byte": _changed(MIB, [MIB - 1], 5),
    "every byte": _changed(3 * TILE + 100, np.arange(3 * TILE + 100), 6),
    "one byte": _changed(1, [0], 7),
    "an odd tail": _changed(139, [0, 1, 2, 137, 138], 8),
    "every byte of 7": _changed(7, np.arange(7), 9),
    "unchanged": np.zeros(MIB, dtype=np.uint8),
    "an unchanged tail": np.zeros(37, dtype=np.uint8),
    **{
        f"{density:.2%} scattered": _scattered(MIB, density, 10 + i)
        for i, density in enumerate((1e-4, 1e-3, 1e-2, 0.1, 0.25, 0.5))
    },
}


def _reference(frame, gap_bytes=3):
    positions = np.flatnonzero(frame)
    gaps = np.diff(positions, prepend=0)
    planes = [((gaps >> (8 * plane)) & 0xFF).astype(np.uint8) for plane in range(gap_bytes)]
    return np.concatenate([*planes, frame[positions]]).tobytes()


def _compress(frames, frame_bytes=None):
    device = torch.device("cuda", torch.cuda.current_device())
    if frame_bytes is None:
        frame_bytes = max(MIB, max((len(f) for f in frames), default=MIB))
    starts = np.cumsum([0] + [-(-len(frame) // 16) * 16 for frame in frames])
    host = np.full(int(starts[-1]), POISON, dtype=np.uint8)
    for start, frame in zip(starts, frames, strict=False):
        host[start : start + len(frame)] = frame
    buffer = torch.from_numpy(host).to(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        batch = GapCompressor(device, frame_bytes=frame_bytes).compress(
            [buffer[start : start + len(frame)] for start, frame in zip(starts, frames, strict=False)], stream
        )
    stream.synchronize()
    return batch


def test_the_old_pipelines_golden_frame():
    frame = np.zeros(MIB, dtype=np.uint8)
    frame[[0, 300, 70300]] = [0x11, 0x22, 0x33]
    batch = _compress([frame])
    assert batch.sizes.tolist() == [12] and batch.statuses.tolist() == [0]
    assert batch.outputs[0].cpu().numpy().tobytes() == GOLDEN


def test_compressed_frames_match_the_reference_at_every_edge_and_density():
    frames = list(FRAMES.values())
    batch = _compress(frames)
    assert batch.statuses.tolist() == [0] * len(frames)
    spans = []
    for name, frame, output, size in zip(FRAMES, frames, batch.outputs, batch.sizes.tolist(), strict=True):
        reference = _reference(frame)
        assert size == output.numel() == len(reference) == 4 * np.count_nonzero(frame), name
        assert output.cpu().numpy().tobytes() == reference, name
        if size:
            assert output.data_ptr() % 16 == 0, name
            spans.append((output.data_ptr(), output.data_ptr() + size))
    assert all(end <= start for (_, end), (start, _) in zip(spans, spans[1:], strict=False))


def test_fused_encoder_matches_reference_and_skips_unchanged_tensors():
    device = torch.device("cuda", torch.cuda.current_device())
    rng = np.random.default_rng(123)
    specs = [
        (MIB + 37, 0.0),  # completely unchanged
        (2 * MIB + 139, 0.002),  # multi-frame sparse
        (65537, 0.05),  # tile-boundary + 1
        (17, 1.0),  # tiny dense
        (3 * MIB, 0.0005),  # 3 frames, some tiles unchanged
    ]
    pairs = []
    expected_deltas = []
    for nbytes, density in specs:
        prev = rng.integers(0, 256, nbytes, dtype=np.uint8)
        delta = _scattered(nbytes, density, nbytes) if density > 0 else np.zeros(nbytes, dtype=np.uint8)
        curr = np.bitwise_xor(prev, delta)
        pairs.append((torch.from_numpy(prev).pin_memory(), torch.from_numpy(curr).to(device)))
        expected_deltas.append(delta)

    for codec in ("gap", "gap-zstd"):
        encoder = GpuBatchEncoder(device, codec=codec, frame_bytes=MIB)
        dev_encoded = encoder.encode_device(pairs)
        finalized = encoder.finish_device(dev_encoded, reuse_host_slab=True)
        for idx, (delta, (frame_descs, wire_view, outer, changed_cnt, _)) in enumerate(
            zip(expected_deltas, finalized, strict=True)
        ):
            assert changed_cnt == int(np.count_nonzero(delta)), (codec, idx)
            if changed_cnt == 0:
                assert frame_descs == [] and len(wire_view) == 0
                continue
            if codec == "gap":
                raw_bytes = bytes(wire_view)
                prev_end = 0
                for desc in frame_descs:
                    off = desc["decoded_offset"]
                    n = desc["decoded_bytes"]
                    enc_off = desc["encoded_offset"]
                    enc_n = desc["encoded_bytes"]
                    # Inter-frame 16-byte alignment gaps must be deterministic zeros.
                    assert raw_bytes[prev_end:enc_off] == bytes(enc_off - prev_end)
                    assert raw_bytes[enc_off : enc_off + enc_n] == _reference(delta[off : off + n])
                    prev_end = enc_off + enc_n
            else:
                assert outer is not None and outer["encoded_bytes"] == len(wire_view)


@pytest.mark.parametrize("frame_bytes", [256, 65536, MIB])
def test_dynamic_gap_width_roundtrips_for_1_2_and_3_byte_planes(frame_bytes):
    device = torch.device("cuda", torch.cuda.current_device())
    gap_bytes = gap_bytes_for_frame(frame_bytes)
    change_bytes = gap_bytes + 1
    frames = [
        _changed(frame_bytes, [0, frame_bytes - 1], 31),
        _scattered(frame_bytes, 0.05, 32),
        _changed(frame_bytes, np.arange(frame_bytes), 33),  # 100%-dense frame
        np.zeros(frame_bytes, dtype=np.uint8),
    ]
    batch = _compress(frames, frame_bytes=frame_bytes)
    assert batch.statuses.tolist() == [0] * len(frames)
    for frame, out, size in zip(frames, batch.outputs, batch.sizes.tolist(), strict=True):
        ref = _reference(frame, gap_bytes=gap_bytes)
        assert size == len(ref) == change_bytes * np.count_nonzero(frame)
        assert out.cpu().numpy().tobytes() == ref

    # Roundtrip through GapDecoder dense fallback and direct scatter.
    nonempty = [f for f in frames if np.any(f)]
    host, rows = _arena(frames, batch)
    offsets = np.cumsum([0] + [-(-len(f) // 16) * 16 for f in nonempty[:-1]])
    table = np.asarray(
        [[r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], offsets.tolist()],
        dtype=np.int64,
    )
    decoder = GapDecoder(device, frame_bytes=frame_bytes)
    stream = torch.cuda.Stream(device=device)
    plan = decoder.prepare_batches(table, [len(rows)], host, stream)
    out_slot = torch.full((plan.output_bounds[0],), POISON, dtype=torch.uint8, device=device)
    (prepared,) = plan.bind_outputs([out_slot])
    error = torch.zeros(1, dtype=torch.int32, device=device)
    check = prepare_status_check(prepared, error)
    with torch.cuda.stream(stream):
        prepared.copy_input(stream)
        prepared.enqueue()
        check()
    stream.synchronize()
    assert error.item() == 0
    out_cpu = out_slot.cpu().numpy()
    for frame, off in zip(nonempty, offsets.tolist(), strict=True):
        assert np.array_equal(out_cpu[off : off + len(frame)], frame)

    # Also verify direct scatter with this gap width.
    targets = [torch.full((len(f),), 0x5A, dtype=torch.uint8, device=device) for f in nonempty]
    direct_table = np.asarray(
        [[r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], [0] * len(rows)],
        dtype=np.int64,
    )
    dplan = decoder.prepare_batches(direct_table, [len(rows)], host, stream, direct_counts=[len(rows)])
    assert dplan.output_bounds == [0]
    (dprep,) = dplan.bind_outputs([torch.empty(0, dtype=torch.uint8, device=device)])
    desc = torch.tensor(
        [DESC_MODE_CONTIGUOUS, frame_bytes, frame_bytes, 1, 1, frame_bytes, 1, frame_bytes, 1],
        dtype=torch.int64,
        device=device,
    )
    jobs = torch.tensor(
        [list(range(len(rows))), [0] * len(rows), [0] * len(rows), [t.data_ptr() for t in targets]],
        dtype=torch.int64,
        device=device,
    )
    error.zero_()
    dcheck = prepare_status_check(dprep, error)
    with torch.cuda.stream(stream):
        dprep.copy_input(stream)
        dprep.enqueue()
        dcheck()
        dprep.direct_apply(jobs, desc, error)
    stream.synchronize()
    assert error.item() == 0
    for frame, target in zip(nonempty, targets, strict=True):
        np.testing.assert_array_equal(target.cpu().numpy(), frame ^ np.uint8(0x5A))


def test_the_compressor_refuses_frames_it_cannot_encode():
    device = torch.device("cuda", torch.cuda.current_device())
    compressor, stream = GapCompressor(device), torch.cuda.Stream(device=device)
    buffer = torch.zeros(MIB + 32, dtype=torch.uint8, device=device)
    for frames in ([buffer[1:17]], [buffer[: MIB + 1]], [buffer[:0]], [buffer.cpu()[:16]]):
        with pytest.raises(ValueError, match="16-byte aligned contiguous CUDA uint8"):
            compressor.compress(frames, stream)
    assert compressor.compress([], stream).outputs == []


def _arena(frames, batch):
    payload, rows = bytearray(), []
    for frame, output, size in zip(frames, batch.outputs, batch.sizes.tolist(), strict=True):
        if size == 0:
            continue
        start = -(-len(payload) // 16) * 16
        payload.extend(bytes(start - len(payload)))
        payload.extend(output.cpu().numpy().tobytes())
        rows.append((start, size, len(frame)))
    host = torch.empty(len(payload), dtype=torch.uint8, pin_memory=True)
    if payload:
        host.numpy()[:] = np.frombuffer(payload, dtype=np.uint8)
    return host, rows


def test_dense_fallback_decode_matches_exact_frames_and_rejects_corruption():
    device = torch.device("cuda", torch.cuda.current_device())
    frames = [FRAMES["around block edges"], FRAMES["an odd tail"], FRAMES["1.00% scattered"], FRAMES["one byte"]]
    batch = _compress(frames)
    host, rows = _arena(frames, batch)
    offsets = np.cumsum([0] + [-(-len(f) // 16) * 16 for f in frames[:-1]])
    table = np.asarray(
        [
            [r[0] for r in rows],
            [r[1] for r in rows],
            [r[2] for r in rows],
            offsets.tolist(),
        ],
        dtype=np.int64,
    )
    decoder = GapDecoder(device)
    stream = torch.cuda.Stream(device=device)
    plan = decoder.prepare_batches(table, [len(rows)], host, stream)
    out_slot = torch.full((plan.output_bounds[0],), POISON, dtype=torch.uint8, device=device)
    (prepared,) = plan.bind_outputs([out_slot])
    error = torch.zeros(1, dtype=torch.int32, device=device)
    check = prepare_status_check(prepared, error)
    with torch.cuda.stream(stream):
        prepared.copy_input(stream)
        prepared.enqueue()
        check()
    stream.synchronize()
    assert error.item() == 0
    out_cpu = out_slot.cpu().numpy()
    for frame, off in zip(frames, offsets.tolist(), strict=True):
        assert np.array_equal(out_cpu[off : off + len(frame)], frame)

    # Pre-pause geometry validation rejects truncated (% 4 != 0) or oversized (> 4 * decoded) frames.
    for bad_len, dec_len in ((3, MIB), (4 * 64 + 4, 64)):
        bad_host = torch.zeros(max(16, bad_len), dtype=torch.uint8, pin_memory=True)
        bad_table = np.asarray([[0], [bad_len], [dec_len], [0]], dtype=np.int64)
        with pytest.raises(ValueError, match="4 bytes per change|at most one change per decoded byte"):
            decoder.prepare_batches(bad_table, [1], bad_host, stream)

    # Corrupt cases that pass length checks trip the GPU status gate: OOB position, repeated position, zero value.
    for kind, bad_bytes in (
        ("oob", bytes.fromhex("ffffff" "01")),  # gap = 0xFFFFFF >= 1 MiB
        ("duplicate", bytes.fromhex("0500" "0000" "0000" "1122")),  # second gap == 0
        ("zero_val", bytes.fromhex("05" "00" "00" "00")),  # value == 0
    ):
        bad_host = torch.empty(16, dtype=torch.uint8, pin_memory=True)
        bad_host.numpy()[: len(bad_bytes)] = np.frombuffer(bad_bytes, dtype=np.uint8)
        bad_table = np.asarray([[0], [len(bad_bytes)], [MIB], [0]], dtype=np.int64)
        bad_plan = decoder.prepare_batches(bad_table, [1], bad_host, stream)
        bad_out = torch.zeros(MIB, dtype=torch.uint8, device=device)
        (bad_prep,) = bad_plan.bind_outputs([bad_out])
        err = torch.zeros(1, dtype=torch.int32, device=device)
        chk = prepare_status_check(bad_prep, err)
        with torch.cuda.stream(stream):
            bad_prep.copy_input(stream)
            bad_prep.enqueue()
            chk()
        stream.synchronize()
        assert err.item() == 1, f"expected corrupt status for {kind}"


def _run_direct_scatter_case(device, canonical_shape, dtype, segments_fn, density=0.01, seed=0):
    """Verify descriptor-aware direct gap scatter produces bit-exact live weights with 0 decoded scratch."""
    rng = np.random.default_rng(seed)
    elem_size = torch.tensor([], dtype=dtype).element_size()
    nbytes = int(np.prod(canonical_shape)) * elem_size
    base_bytes = rng.integers(0, 256, nbytes, dtype=np.uint8)
    delta_bytes = _scattered(nbytes, density, seed + 100)
    target_bytes = np.bitwise_xor(base_bytes, delta_bytes)

    # Build live targets initialized from base_bytes, and expected targets from target_bytes.
    live_targets, expected_targets, view = segments_fn(base_bytes, target_bytes, device)
    pieces = apply_geometry((view,), nbytes, {})
    eligible, desc_np, binding_pieces = pack_direct_descriptors([pieces])
    assert eligible.tolist() == [True]

    # Split canonical delta into 1 MiB frames (testing multi-frame + partial tail).
    frame_bytes = MIB
    frames = [delta_bytes[off : min(off + frame_bytes, nbytes)] for off in range(0, nbytes, frame_bytes)]
    frame_offs = [off for off in range(0, nbytes, frame_bytes)]
    comp = _compress(frames)

    # Build pinned host arena and direct frame table + direct jobs.
    payload = bytearray()
    in_offs, enc_sizes, dec_sizes, dec_offs = [], [], [], []
    for f, out, sz, f_off in zip(frames, comp.outputs, comp.sizes.tolist(), frame_offs, strict=True):
        if sz == 0:
            continue
        start = -(-len(payload) // 16) * 16
        payload.extend(bytes(start - len(payload)))
        payload.extend(out.cpu().numpy().tobytes())
        in_offs.append(start)
        enc_sizes.append(sz)
        dec_sizes.append(len(f))
        dec_offs.append(f_off)
    host = torch.empty(len(payload), dtype=torch.uint8, pin_memory=True)
    host.numpy()[:] = np.frombuffer(payload, dtype=np.uint8)
    ndir = len(in_offs)
    table = np.asarray([in_offs, enc_sizes, dec_sizes, dec_offs], dtype=np.int64)

    job_f, job_rel, job_desc, job_tgt = [], [], [], []
    for fi, (foff, flen) in enumerate(zip(dec_offs, dec_sizes, strict=True)):
        for src_off, src_span, d_off, tgt_ptr in binding_pieces[0]:
            if foff + flen > src_off and foff < src_off + src_span:
                job_f.append(fi)
                job_rel.append(foff - src_off)
                job_desc.append(d_off)
                job_tgt.append(tgt_ptr)

    decoder = GapDecoder(device)
    stream = torch.cuda.Stream(device=device)
    plan = decoder.prepare_batches(table, [ndir], host, stream, direct_counts=[ndir])
    assert plan.output_bounds == [0], "direct-only batch must require 0 bytes of decoded scratch"
    (prepared,) = plan.bind_outputs([torch.empty(0, dtype=torch.uint8, device=device)])
    desc_gpu = torch.from_numpy(desc_np).to(device)
    jobs_gpu = torch.tensor([job_f, job_rel, job_desc, job_tgt], dtype=torch.int64, device=device)
    error = torch.zeros(1, dtype=torch.int32, device=device)
    check = prepare_status_check(prepared, error)

    with torch.cuda.stream(stream):
        prepared.copy_input(stream)
        prepared.enqueue()
        check()
        prepared.direct_apply(jobs_gpu, desc_gpu, error)
    stream.synchronize()
    assert error.item() == 0
    for live, exp in zip(live_targets, expected_targets, strict=True):
        assert torch.equal(live.view(torch.uint8).cpu(), exp.view(torch.uint8).cpu())


def test_direct_scatter_contiguous_and_tp_row_sharded():
    device = torch.device("cuda", torch.cuda.current_device())
    shape = (1024, 1536)  # 3 MiB BF16 -> 3 frames

    def make_row_shard(base_b, tgt_b, dev):
        base = torch.from_numpy(base_b.copy()).view(torch.bfloat16).reshape(shape)
        tgt = torch.from_numpy(tgt_b.copy()).view(torch.bfloat16).reshape(shape)
        # TP rank taking middle rows [256:768] across frame boundaries.
        live = base[256:768].contiguous().to(dev)
        exp = tgt[256:768].contiguous().to(dev)
        view = SimpleNamespace(
            shape=shape,
            torch_dtype=torch.bfloat16,
            slices=((256, 768), (0, 1536)),
            destinations=(live.view(torch.uint8),),
        )
        return [live], [exp], view

    _run_direct_scatter_case(device, shape, torch.bfloat16, make_row_shard, density=0.005, seed=1)


def test_direct_scatter_tp_column_sharded_strided_source():
    device = torch.device("cuda", torch.cuda.current_device())
    shape = (1024, 1536)  # 3 MiB BF16

    def make_col_shard(base_b, tgt_b, dev):
        base = torch.from_numpy(base_b.copy()).view(torch.bfloat16).reshape(shape)
        tgt = torch.from_numpy(tgt_b.copy()).view(torch.bfloat16).reshape(shape)
        live = base[:, 384:1152].contiguous().to(dev)
        exp = tgt[:, 384:1152].contiguous().to(dev)
        view = SimpleNamespace(
            shape=shape,
            torch_dtype=torch.bfloat16,
            slices=((0, 1024), (384, 1152)),
            destinations=(live.view(torch.uint8),),
        )
        pieces = apply_geometry((view,), 1024 * 1536 * 2, {})
        _, descs, bp = pack_direct_descriptors([pieces])
        assert int(descs[bp[0][0][2]]) == DESC_MODE_2D_STRIDED_TO_CONTIG
        return [live], [exp], view

    _run_direct_scatter_case(device, shape, torch.bfloat16, make_col_shard, density=0.005, seed=2)


def test_direct_scatter_transposed_and_nvfp4_blocked_2d_scales():
    device = torch.device("cuda", torch.cuda.current_device())
    # Mimics FlashInfer NVFP4 [128, 4] block-scale swizzle:
    # canonical (rows=256, cols=64) -> physical (rows//128, cols//4, 32, 4, 4) transposed.
    shape = (256, 64)

    def make_blocked_2d(base_b, tgt_b, dev):
        def swizzle(arr):
            t = torch.from_numpy(arr.copy()).reshape(2, 4, 32, 16, 4)
            return t.permute(0, 3, 2, 1, 4).contiguous()

        live_phys = swizzle(base_b).to(dev)
        exp_phys = swizzle(tgt_b).to(dev)
        # Destination byte view inverted back to canonical logical shape (2, 4, 32, 16, 4) -> (256, 64)
        dst_view = live_phys.permute(0, 3, 2, 1, 4)
        view = SimpleNamespace(
            shape=(2, 4, 32, 16, 4),
            torch_dtype=torch.uint8,
            slices=((0, 2), (0, 4), (0, 32), (0, 16), (0, 4)),
            destinations=(dst_view,),
        )
        pieces = apply_geometry((view,), 256 * 64, {})
        _, descs, bp = pack_direct_descriptors([pieces])
        assert int(descs[bp[0][0][2]]) == DESC_MODE_CONTIGUOUS_SRC
        return [live_phys], [exp_phys], view

    _run_direct_scatter_case(device, shape, torch.uint8, make_blocked_2d, density=0.05, seed=3)


def test_direct_scatter_multi_destination_and_corrupt_gate_leaves_weights_untouched():
    device = torch.device("cuda", torch.cuda.current_device())
    shape = (512, 512)

    def make_multi_dst(base_b, tgt_b, dev):
        base = torch.from_numpy(base_b.copy()).view(torch.bfloat16).reshape(shape)
        tgt = torch.from_numpy(tgt_b.copy()).view(torch.bfloat16).reshape(shape)
        live1 = base.contiguous().to(dev)
        live2 = base.t().contiguous().to(dev)
        exp1 = tgt.contiguous().to(dev)
        exp2 = tgt.t().contiguous().to(dev)
        # Second destination is stored transposed on GPU; its view presents canonical (512, 512, 2) bytes.
        live2_view = live2.view(torch.uint8).reshape(512, 512, 2).permute(1, 0, 2)
        view = SimpleNamespace(
            shape=shape,
            torch_dtype=torch.bfloat16,
            slices=((0, 512), (0, 512)),
            destinations=(live1.view(torch.uint8).reshape(512, 512, 2), live2_view),
        )
        return [live1, live2], [exp1, exp2], view

    _run_direct_scatter_case(device, shape, torch.bfloat16, make_multi_dst, density=0.01, seed=4)

    # Verify sticky error gate prevents ANY mutation on a batch containing one valid + one corrupt frame.
    good = _changed(MIB, [10, 200, 50000], 99)
    comp = _compress([good])
    good_bytes = comp.outputs[0].cpu().numpy().tobytes()
    bad_bytes = bytes.fromhex("0500" "0000" "0000" "1122")  # duplicate pos
    host = torch.zeros(64, dtype=torch.uint8, pin_memory=True)
    host.numpy()[: len(good_bytes)] = np.frombuffer(good_bytes, dtype=np.uint8)
    host.numpy()[32 : 32 + len(bad_bytes)] = np.frombuffer(bad_bytes, dtype=np.uint8)
    table = np.asarray([[0, 32], [len(good_bytes), len(bad_bytes)], [MIB, MIB], [0, 0]], dtype=np.int64)

    target = torch.full((MIB,), 0x3C, dtype=torch.uint8, device=device)
    before = target.clone()
    decoder = GapDecoder(device)
    stream = torch.cuda.Stream(device=device)
    plan = decoder.prepare_batches(table, [2], host, stream, direct_counts=[2])
    (prepared,) = plan.bind_outputs([torch.empty(0, dtype=torch.uint8, device=device)])
    desc = torch.tensor([1, MIB, MIB, 1, 1, MIB, 1, MIB, 1], dtype=torch.int64, device=device)
    jobs = torch.tensor(
        [[0, 1], [0, 0], [0, 0], [target.data_ptr(), target.data_ptr()]], dtype=torch.int64, device=device
    )
    error = torch.zeros(1, dtype=torch.int32, device=device)
    check = prepare_status_check(prepared, error)
    with torch.cuda.stream(stream):
        prepared.copy_input(stream)
        prepared.enqueue()
        check()
        prepared.direct_apply(jobs, desc, error)
    stream.synchronize()
    assert error.item() == 1
    assert torch.equal(target, before), "corrupt frame in batch must leave live target untouched"


def test_direct_scatter_specialized_2d_inner_and_nested_nd_strided_modes():
    device = torch.device("cuda", torch.cuda.current_device())

    # 1. DESC_MODE_CONTIG_TO_2D_INNER (e.g. FlashInfer MoE swap-AB interleaved destination).
    def make_swap_ab(base_b, tgt_b, dev):
        live_full = torch.zeros((8, 16, 256), dtype=torch.uint8, device=dev)
        live_full[1::2] = torch.from_numpy(base_b.copy()).reshape(128, 256)[32:96].reshape(4, 16, 256).to(dev)
        exp_full = live_full.clone()
        exp_full[1::2] = torch.from_numpy(tgt_b.copy()).reshape(128, 256)[32:96].reshape(4, 16, 256).to(dev)
        view = SimpleNamespace(
            shape=(128, 256),
            torch_dtype=torch.uint8,
            slices=((32, 96), (0, 256)),
            destinations=(live_full[1::2],),
        )
        pieces = apply_geometry((view,), 128 * 256, {})
        _, descs, bp = pack_direct_descriptors([pieces])
        assert int(descs[bp[0][0][2]]) == DESC_MODE_CONTIG_TO_2D_INNER
        return [live_full], [exp_full], view

    _run_direct_scatter_case(device, (128, 256), torch.uint8, make_swap_ab, density=0.05, seed=11)

    # 2. DESC_MODE_AFFINE with 2D col-strided source -> 4D swizzled NVFP4 scale destination.
    def make_2d_strided_to_nd(base_b, tgt_b, dev):
        base_2d = base_b.reshape(128, 32)[:, 16:24]
        tgt_2d = tgt_b.reshape(128, 32)[:, 16:24]
        live = torch.zeros((4, 32, 2, 4), dtype=torch.uint8, device=dev)
        exp = torch.zeros_like(live)
        for r in range(128):
            for c in range(8):
                live[r // 32, r % 32, c // 4, c % 4] = int(base_2d[r, c])
                exp[r // 32, r % 32, c // 4, c % 4] = int(tgt_2d[r, c])
        # Permuted destination view in canonical (128, 8) logical order:
        dst_view = live.permute(0, 1, 2, 3).reshape(128, 8)
        # Swap axes so physical destination is genuinely non-contiguous ND affine:
        live_perm = live.permute(2, 1, 0, 3).contiguous()
        exp_perm = exp.permute(2, 1, 0, 3).contiguous()
        dst_view = live_perm.permute(2, 1, 0, 3)  # shape (4, 32, 2, 4) -> matches (128, 8)
        view = SimpleNamespace(
            shape=(128, 32),
            torch_dtype=torch.uint8,
            slices=((0, 128), (16, 24)),
            destinations=(dst_view,),
        )
        pieces = apply_geometry((view,), 128 * 32, {})
        _, descs, bp = pack_direct_descriptors([pieces])
        assert int(descs[bp[0][0][2]]) == DESC_MODE_AFFINE
        return [live_perm], [exp_perm], view

    _run_direct_scatter_case(device, (128, 32), torch.uint8, make_2d_strided_to_nd, density=0.1, seed=12)

    # 3. DESC_MODE_AFFINE with 3D strictly nested strided source -> 1D contiguous destination.
    def make_3d_nested(base_b, tgt_b, dev):
        live = torch.from_numpy(base_b.copy()).reshape(4, 16, 32)[:, 4:12, 8:24].contiguous().to(dev)
        exp = torch.from_numpy(tgt_b.copy()).reshape(4, 16, 32)[:, 4:12, 8:24].contiguous().to(dev)
        view = SimpleNamespace(
            shape=(4, 16, 32),
            torch_dtype=torch.uint8,
            slices=((0, 4), (4, 12), (8, 24)),
            destinations=(live,),
        )
        pieces = apply_geometry((view,), 4 * 16 * 32, {})
        _, descs, bp = pack_direct_descriptors([pieces])
        assert int(descs[bp[0][0][2]]) == DESC_MODE_AFFINE
        return [live], [exp], view

    _run_direct_scatter_case(device, (4, 16, 32), torch.uint8, make_3d_nested, density=0.1, seed=13)


def test_gap_kernels_prewarm_and_zero_recompilation_under_irregular_rl_updates():
    """Verify all gap sender/receiver Triton kernels prewarm cleanly and never recompile on irregular RL steps."""
    import zstandard

    from miles_gpu_delta.utils import apply, encoder, gap, transfer

    dev = torch.cuda.current_device()
    device = torch.device("cuda", dev)
    frame_bytes = MIB
    gap_bytes = gap_bytes_for_frame(frame_bytes)
    assert gap_bytes == 3

    batch_encoder = encoder.GpuBatchEncoder(device, codec="gap-zstd", frame_bytes=frame_bytes)
    decoder = GapDecoder(device, frame_bytes=frame_bytes)
    apply._compiled_status(dev)

    # Guard TTIR signatures: runtime counts stay unspecialized i32 and raw address pointers lower as unaligned i64.
    count_sig = [line for line in gap.compiled_count_changes(dev).asm["ttir"].splitlines() if "tt.func" in line][0]
    assert "%nframes: i32" in count_sig
    for tiles_pow2 in (1, 16):
        enc_sig = [
            line
            for line in gap.compiled_encode_active(dev, gap_bytes, tiles_pow2).asm["ttir"].splitlines()
            if "tt.func" in line
        ][0]
        assert "%nactive: i32" in enc_sig and "%tiles: i32" in enc_sig
    for kernel, expected_i64 in (
        (gap.compiled_decode(dev, gap_bytes), 6),
        (gap.compiled_validate(dev, gap_bytes), 5),
        (gap.compiled_scatter(dev, gap_bytes), 8),
    ):
        sig = [line for line in kernel.asm["ttir"].splitlines() if "tt.func" in line][0]
        assert sig.count(": i64") == expected_i64, sig
        assert "tt.divisibility" not in sig, sig

    lru_caches = (
        gap.compiled_count_changes,
        gap.compiled_encode_active,
        gap.compiled_decode,
        gap.compiled_validate,
        gap.compiled_scatter,
        encoder._compiled_xor_count,
        transfer.compiled_gather_h2d,
        transfer.compiled_pack_gpu,
        apply._compiled_status,
    )
    jit_fns = (
        gap._count_changes,
        gap._encode_active_frames,
        gap._decode_frames,
        gap._validate_gap_frames,
        gap._scatter_xor_gap_frames,
        encoder._xor_count_kernel,
        transfer._gather_h2d_kernel,
        transfer._pack_gpu_slices_kernel,
        apply._check_decode,
    )
    misses_before = [fn.cache_info().misses for fn in lru_caches]
    jit_before = [len(fn.device_caches[dev][0]) for fn in jit_fns]

    compressor = batch_encoder.compressor
    stream = torch.cuda.Stream(device=device)

    # 1. Standalone GapCompressor.compress across irregular counts, 0-delta batches, single-tile and non-pow2 multi-tile.
    standalone_batches = [
        [_changed(17, [0, 16], 201)],
        [np.zeros(4096, dtype=np.uint8), _scattered(4096, 0.05, 202), _changed(TILE, [0, TILE - 1], 203)],
        [
            _scattered(96 * 1024, 0.02, 204),
            _scattered(192 * 1024, 0.01, 205),
            _scattered(300 * 1024, 0.01, 206),
            np.zeros(192 * 1024, dtype=np.uint8),
            _changed(139, [0, 138], 207),
        ],
        [
            *(
                (
                    _scattered(MIB if i == 0 else 4096 + i * 1024, 0.005, 210 + i)
                    if i % 3
                    else np.zeros(4096 + i * 512, dtype=np.uint8)
                )
                for i in range(17)
            )
        ],
        [np.zeros(4096, dtype=np.uint8), np.zeros(192 * 1024, dtype=np.uint8), np.zeros(17, dtype=np.uint8)],
    ]
    for frames in standalone_batches:
        starts = np.cumsum([0] + [-(-len(f) // 16) * 16 for f in frames])
        host_buf = np.full(int(starts[-1]), POISON, dtype=np.uint8)
        for start, frame in zip(starts, frames, strict=False):
            host_buf[start : start + len(frame)] = frame
        dev_buf = torch.from_numpy(host_buf).to(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            views = [dev_buf[start : start + len(f)] for start, f in zip(starts, frames, strict=False)]
            batch = compressor.compress(views, stream)
        stream.synchronize()
        assert batch.statuses.tolist() == [0] * len(frames)
        for frame, out, size in zip(frames, batch.outputs, batch.sizes.tolist(), strict=True):
            ref = _reference(frame, gap_bytes=gap_bytes)
            assert size == len(ref) and out.cpu().numpy().tobytes() == ref

    # 2. Fused GpuBatchEncoder (gap-zstd) across irregular tensor counts crossing H2D gather (>8) and pack (>16).
    rng = np.random.default_rng(303)
    decomp = zstandard.ZstdDecompressor()
    tensor_sizes = [0, 17, 4096, TILE, 96 * 1024, 192 * 1024, MIB + 139]
    for n_tensors in (1, 2, 3, 5, 17, 24):
        pairs, expected = [], []
        for idx in range(n_tensors):
            nbytes = tensor_sizes[(idx + n_tensors) % len(tensor_sizes)]
            before = torch.empty(nbytes, dtype=torch.uint8, pin_memory=bool(nbytes))
            after = torch.empty(nbytes, dtype=torch.uint8, pin_memory=bool(nbytes))
            b_np = rng.integers(0, 256, size=nbytes, dtype=np.uint8) if nbytes else np.empty(0, dtype=np.uint8)
            d_np = np.zeros(nbytes, dtype=np.uint8)
            if nbytes and idx % 3 != 0:
                n_mut = max(1, min(nbytes, nbytes // 128))
                pos = rng.choice(nbytes, size=n_mut, replace=False)
                d_np[pos] = rng.integers(1, 256, size=n_mut, dtype=np.uint8)
            if nbytes:
                before.numpy()[:] = b_np
                after.numpy()[:] = b_np ^ d_np
            pairs.append((before, after))
            expected.append(d_np)
        finalized = batch_encoder.finish_device(batch_encoder.encode_device(pairs))
        for (frame_descs, payload, outer, count, _), exp_delta in zip(finalized, expected, strict=True):
            assert count == int(np.count_nonzero(exp_delta))
            if count == 0:
                assert frame_descs == [] and outer is None
                continue
            raw_inner = b"".join(
                decomp.decompress(bytes(payload[of["encoded_offset"] : of["encoded_offset"] + of["encoded_bytes"]]))
                for of in outer["frames"]
            )
            reconstructed = np.zeros(len(exp_delta), dtype=np.uint8)
            for fd in frame_descs:
                enc = raw_inner[fd["encoded_offset"] : fd["encoded_offset"] + fd["encoded_bytes"]]
                begin, length = fd["decoded_offset"], fd["decoded_bytes"]
                assert enc == _reference(exp_delta[begin : begin + length], gap_bytes=gap_bytes)
                reconstructed[begin : begin + length] = exp_delta[begin : begin + length]
            np.testing.assert_array_equal(reconstructed, exp_delta)

    # 3. Receiver GapDecoder: mixed fallback + direct across all 5 scatter modes with >4 disjoint unaligned spans.
    compute, h2d = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
    frame_defs = [
        _scattered(4096, 0.05, 400),
        _scattered(128 * 256, 0.04, 401),
        _scattered(256 * 512, 0.03, 402),
        _scattered(128 * 32, 0.08, 403),
        *[_scattered(16384 + i * 2048, 0.03, 410 + i) for i in range(8)],
    ]
    comp_batch = _compress(frame_defs, frame_bytes=frame_bytes)
    parts, encoded_rows, cursor = [], [], 0
    for idx, (frame, out) in enumerate(zip(frame_defs, comp_batch.outputs, strict=True)):
        pad = 256 + (3 if idx % 2 else 0)
        parts.append(np.zeros(pad, dtype=np.uint8))
        cursor += pad
        raw_enc = out.cpu().numpy()
        parts.append(raw_enc)
        encoded_rows.append((cursor, int(raw_enc.size), len(frame)))
        cursor += int(raw_enc.size)
    host_np = np.concatenate(parts)
    host_arena = torch.empty(host_np.size, dtype=torch.uint8, pin_memory=True)
    host_arena.numpy()[:] = host_np

    pieces_list = [
        (((4096, (4096,), (1,), (4096,), (1,)), 0, 1, None),),
        (((64 * 256, (64 * 256,), (1,), (4, 16 * 256), (32 * 256, 1)), 32 * 256, 1, None),),
        (((256 * 128, (256, 128), (512, 1), (256 * 128,), (1,)), 128, 1, None),),
        (((128 * 8, (128, 8), (32, 1), (4, 32, 2, 4), (4, 16, 512, 1)), 16, 1, None),),
        *[
            (((len(frame_defs[4 + i]), (len(frame_defs[4 + i]),), (1,), (len(frame_defs[4 + i]),), (1,)), 0, 1, None),)
            for i in range(4)
        ],
    ]
    eligible, descs_arr, bp = pack_direct_descriptors(pieces_list)
    assert eligible.all()
    assert int(descs_arr[bp[0][0][2]]) == DESC_MODE_CONTIGUOUS
    assert int(descs_arr[bp[1][0][2]]) == DESC_MODE_CONTIG_TO_2D_INNER
    assert int(descs_arr[bp[2][0][2]]) == DESC_MODE_2D_STRIDED_TO_CONTIG
    assert int(descs_arr[bp[3][0][2]]) == DESC_MODE_AFFINE
    desc_offs = [entries[0][2] for entries in bp]
    src_offs = [entries[0][0] for entries in bp]

    for _step in range(2):
        t0_orig = rng.integers(0, 256, 4096, dtype=np.uint8)
        t1_orig = rng.integers(0, 256, (8, 16, 256), dtype=np.uint8)
        t2_orig = rng.integers(0, 256, (256, 128), dtype=np.uint8)
        t3_orig = rng.integers(0, 256, 128 * 8, dtype=np.uint8)
        t_small_origs = [rng.integers(0, 256, len(frame_defs[4 + i]), dtype=np.uint8) for i in range(4)]

        t0 = torch.from_numpy(t0_orig).to(device)
        t1 = torch.from_numpy(t1_orig).to(device)
        t2 = torch.from_numpy(t2_orig).to(device)
        t3a = torch.from_numpy(t3_orig).to(device)
        t3b = torch.from_numpy(t3_orig.copy()).to(device)
        t_small = [torch.from_numpy(orig).to(device) for orig in t_small_origs]

        b0 = [(*encoded_rows[8], 0), (*encoded_rows[0], 0), (*encoded_rows[1], 0), (*encoded_rows[2], 0)]
        fb2_off0 = 0
        fb2_off1 = -(-len(frame_defs[9]) // 16) * 16
        fb2_off2 = fb2_off1 + -(-len(frame_defs[10]) // 16) * 16
        b2 = [
            (*encoded_rows[9], fb2_off0),
            (*encoded_rows[10], fb2_off1),
            (*encoded_rows[11], fb2_off2),
            (*encoded_rows[3], 0),
            (*encoded_rows[4], 0),
            (*encoded_rows[5], 0),
            (*encoded_rows[6], 0),
            (*encoded_rows[7], 0),
        ]
        step_batches = [b0, [], b2]
        direct_counts = [3, 0, 5]
        direct_job_counts = [3, 0, 6]
        direct_jobs = np.array(
            [
                [0, 1, 2, 0, 0, 1, 2, 3, 4],
                [-src_offs[0], -src_offs[1], -src_offs[2], -src_offs[3], -src_offs[3], 0, 0, 0, 0],
                [
                    desc_offs[0],
                    desc_offs[1],
                    desc_offs[2],
                    desc_offs[3],
                    desc_offs[3],
                    desc_offs[4],
                    desc_offs[5],
                    desc_offs[6],
                    desc_offs[7],
                ],
                [
                    t0.data_ptr(),
                    t1.data_ptr() + 16 * 256,
                    t2.data_ptr(),
                    t3a.data_ptr(),
                    t3b.data_ptr(),
                    t_small[0].data_ptr(),
                    t_small[1].data_ptr(),
                    t_small[2].data_ptr(),
                    t_small[3].data_ptr(),
                ],
            ],
            dtype=np.int64,
        )
        table = np.asarray([row for b in step_batches for row in b], dtype=np.int64).reshape(-1, 4).T.copy()
        plan = decoder.prepare_batches(
            table, [len(b) for b in step_batches], host_arena, compute, direct_counts=direct_counts
        )
        jobs_dev = torch.as_tensor(direct_jobs, dtype=torch.int64, device=device)
        desc_dev = torch.as_tensor(descs_arr, dtype=torch.int64, device=device)
        slot_bytes = max(
            (
                max((row[3] + row[2] for row in b[: len(b) - dc]), default=0)
                for b, dc in zip(step_batches, direct_counts, strict=True)
            ),
            default=0,
        )
        prepared = PreparedDelta(SimpleNamespace(device=device))
        prepared.stream, prepared.io_stream = compute, h2d
        prepared.decoded_ready = [torch.cuda.Event() for _ in range(2)]
        prepared.decoded_free = [torch.cuda.Event() for _ in range(2)]
        snapshots = {}
        with torch.cuda.stream(compute):
            slots = [torch.full((slot_bytes,), POISON, dtype=torch.uint8, device=device)]
            error = torch.zeros(1, dtype=torch.int32, device=device)
            plans = plan.bind_outputs(slots)
            job_off = 0
            prepared.batches = []
            for idx, (batch, dc, njobs) in enumerate(zip(plans, direct_counts, direct_job_counts, strict=True)):
                fb = len(step_batches[idx]) - dc

                def _snap(batch_idx=idx, snaps=snapshots, out_slots=slots):
                    snaps[batch_idx] = out_slots[0].clone()
                    out_slots[0].fill_(POISON)

                direct_call = None
                if njobs:
                    job_slice = jobs_dev[:, job_off : job_off + njobs]
                    job_off += njobs
                    direct_call = partial(batch.direct_apply, job_slice, desc_dev, error)
                prepared.batches.append(
                    _PreparedBatch(
                        decoder=batch,
                        apply=_snap if fb else None,
                        zero_ranges=[],
                        check_status=prepare_status_check(batch, error),
                        direct_apply=direct_call,
                    )
                )
            h2d.wait_stream(compute)
            prepared._copy_decoder(prepared.batches[0].decoder, 0)
            prepared._apply_cuda_batches()
        compute.synchronize()
        h2d.synchronize()
        assert error.item() == 0
        for batch in plans:
            assert batch.statuses.tolist() == [0] * batch.statuses.numel()
        np.testing.assert_array_equal(snapshots[0][: len(frame_defs[8])].cpu().numpy(), frame_defs[8])
        np.testing.assert_array_equal(
            snapshots[2][fb2_off0 : fb2_off0 + len(frame_defs[9])].cpu().numpy(), frame_defs[9]
        )
        np.testing.assert_array_equal(
            snapshots[2][fb2_off1 : fb2_off1 + len(frame_defs[10])].cpu().numpy(), frame_defs[10]
        )
        np.testing.assert_array_equal(
            snapshots[2][fb2_off2 : fb2_off2 + len(frame_defs[11])].cpu().numpy(), frame_defs[11]
        )
        np.testing.assert_array_equal(t0.cpu().numpy(), t0_orig ^ frame_defs[0])
        exp1 = t1_orig.copy()
        exp1[1::2] ^= frame_defs[1].reshape(128, 256)[32:96].reshape(4, 16, 256)
        np.testing.assert_array_equal(t1.cpu().numpy(), exp1)
        np.testing.assert_array_equal(t2.cpu().numpy(), t2_orig ^ frame_defs[2].reshape(256, 512)[:, 128:256])
        exp3 = t3_orig.copy()
        f3_slice = frame_defs[3].reshape(128, 32)[:, 16:24]
        for r in range(128):
            for c in range(8):
                exp3[(r // 32) * 4 + (r % 32) * 16 + (c // 4) * 512 + (c % 4)] ^= f3_slice[r, c]
        np.testing.assert_array_equal(t3a.cpu().numpy(), exp3)
        np.testing.assert_array_equal(t3b.cpu().numpy(), exp3)
        for i in range(4):
            np.testing.assert_array_equal(t_small[i].cpu().numpy(), t_small_origs[i] ^ frame_defs[4 + i])

    assert [fn.cache_info().misses for fn in lru_caches] == misses_before
    assert [len(fn.device_caches[dev][0]) for fn in jit_fns] == jit_before
