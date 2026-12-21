"""Gap frames on CUDA: compressed bytes against a CPU reference, fused GpuBatchEncoder path,
dense fallback decoding, descriptor-aware direct sparse scatter across all CUDA layouts
(contiguous, TP col-sharded, 2D transpose, NVFP4 blocked_2d scales, multi-destination), and
corrupt or truncated frame refusal.

python -m pytest tests/manual/gpu_delta/test_gap.py -q
Requires CUDA; no model is loaded.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from miles_gpu_delta.utils.apply import apply_geometry, prepare_status_check
from miles_gpu_delta.utils.codec import GapDecoder
from miles_gpu_delta.utils.encoder import GpuBatchEncoder
from miles_gpu_delta.utils.gap import MAX_FRAME_BYTES, GapCompressor, pack_direct_descriptors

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


def _reference(frame):
    positions = np.flatnonzero(frame)
    gaps = np.diff(positions, prepend=0)
    planes = [((gaps >> (8 * plane)) & 0xFF).astype(np.uint8) for plane in range(3)]
    return np.concatenate([*planes, frame[positions]]).tobytes()


def _compress(frames):
    device = torch.device("cuda", torch.cuda.current_device())
    starts = np.cumsum([0] + [-(-len(frame) // 16) * 16 for frame in frames])
    host = np.full(int(starts[-1]), POISON, dtype=np.uint8)
    for start, frame in zip(starts, frames, strict=False):
        host[start : start + len(frame)] = frame
    buffer = torch.from_numpy(host).to(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        batch = GapCompressor(device).compress(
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


def test_the_compressor_refuses_frames_it_cannot_encode():
    device = torch.device("cuda", torch.cuda.current_device())
    compressor, stream = GapCompressor(device), torch.cuda.Stream(device=device)
    buffer = torch.zeros(MAX_FRAME_BYTES + 32, dtype=torch.uint8, device=device)
    for frames in ([buffer[1:17]], [buffer[: MAX_FRAME_BYTES + 1]], [buffer[:0]], [buffer.cpu()[:16]]):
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
        with pytest.raises(ValueError, match="Gap encoded frame size"):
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
