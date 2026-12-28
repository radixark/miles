"""tpu-delta from a trainer whose FSDP shards routed experts by matrix rows (row_regroup.py).

8 gloo ranks, mesh (edp_shard=4, ep=2), 4 experts: the layout torchtitan makes when ranks outnumber experts. Runs the
weight iterator's regroup and the delta sender's own send_bucket / manifest / routing / encoding for a full sync
and a delta sync, applies the frames to simulated engine EP ranks on rank 0, and checks bit-exact equality with the
true tensors and with the frames a whole-expert-per-rank trainer produces through the same code.
"""

import functools
import os

import numpy as np
import torch
import torch.distributed as dist
from tests.fast.dist_utils import init_gloo, run_multiprocess
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

E, F, D, LAYERS, WORLD = 4, 8, 4, 2, 8
PREFIX = "model.language_model"


class Adapter:
    """The Qwen3.5 / 3.8 adapter's expert conversion (w13 [E, 2, F, D] -> gate_up_proj [E, 2F, D]; w2 unchanged)."""

    from_hf_map: dict = {}

    def to_hf(self, sd):
        out = {}
        for k, v in sd.items():
            n = k.split(".")[1]
            if k.endswith("routed_experts.w13.weight"):
                out[f"{PREFIX}.layers.{n}.mlp.experts.gate_up_proj"] = v.flatten(1, 2)
            elif k.endswith("routed_experts.w2.weight"):
                out[f"{PREFIX}.layers.{n}.mlp.experts.down_proj"] = v
            else:
                out[k] = v
        return out


def truth(version: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(7)
    sd = {}
    for n in range(LAYERS):
        sd[f"layers.{n}.feed_forward.routed_experts.w13.weight"] = torch.randn(E, 2, F, D, generator=g).to(
            torch.bfloat16
        )
        sd[f"layers.{n}.feed_forward.routed_experts.w2.weight"] = torch.randn(E, D, F, generator=g).to(torch.bfloat16)
    if version:
        g2 = torch.Generator().manual_seed(100 + version)
        for k, v in sd.items():
            # a small update of ~1/3 of the values, and layer 1's w2 left untouched (ENCODING_UNCHANGED path)
            if k == "layers.1.feed_forward.routed_experts.w2.weight":
                continue
            mask = torch.rand(v.shape, generator=g2) < 0.33
            sd[k] = torch.where(mask, (v.float() * 1.001 + 1e-3).to(torch.bfloat16), v)
    return sd


def endpoints(ep_size: int) -> list[dict]:
    return [
        {"data_addr": f"eng{ep_size}:{r}", "ep_size": ep_size, "ep_rank": r, "tp_size": ep_size, "tp_rank": r}
        for r in range(ep_size)
    ]


def frames_for(D_, local_weights, rank, eps, prev, is_full):
    """What _build_routes_and_encode sends: (addr, name, dst_slice, encoding, payload bytes), and the new snapshots."""
    from miles.backends.training_utils.weight_update.protocols.tpu_sync import _full_shape
    from miles.utils.gap_byteplane import ENCODING_FULL_RAW, ENCODING_UNCHANGED

    out, snaps = [], {}
    for name, local, block in local_weights:
        gshape = _full_shape(local, block)
        for addr, src_slice, dst_slice in D_._route_shard(
            name=name, local_tensor=local, block=block, global_shape=gshape, rank=rank, endpoints=eps
        ):
            key, new_u8, enc, body, _, nbytes = D_._encode_one_task(
                name=name,
                dtype_name="bfloat16",
                global_shape=gshape,
                local_tensor=local,
                src_slice=src_slice,
                dst_slice=dst_slice,
                old_u8=prev.get((name, src_slice)),
                is_full=is_full,
            )
            snaps[key] = new_u8
            payload = (
                new_u8.tobytes() if enc == ENCODING_FULL_RAW else (b"" if enc == ENCODING_UNCHANGED else bytes(body))
            )
            out.append((addr, name, dst_slice, int(enc), payload, gshape))
    return out, snaps


def _frame_set(frames):
    return sorted((a, n, s, e, p) for a, n, s, e, p, _ in frames)


def apply_frames(frames, ep_size, buffers, counts):
    from miles.utils.gap_byteplane import ENCODING_FULL_RAW, ENCODING_UNCHANGED, apply_gap_byteplane_zstd

    for addr, name, dst_slice, enc, payload, gshape in frames:
        shape = [gshape[0] // ep_size, *gshape[1:]]
        buf = buffers.setdefault((addr, name), torch.zeros(shape, dtype=torch.bfloat16))
        cnt = counts.setdefault((addr, name), torch.zeros(shape[0], dtype=torch.int32))
        assert dst_slice is None or dst_slice[0] == 0, f"expert frames must be dim-0 slices, got {dst_slice}"
        lo, n = (0, shape[0]) if dst_slice is None else dst_slice[1:]
        view = buf.narrow(0, lo, n)
        u8 = view.reshape(-1).view(torch.uint8).numpy()  # contiguous dim-0 slice: aliases buf
        if enc == ENCODING_FULL_RAW:
            assert len(payload) == u8.size, (len(payload), u8.size)
            u8[:] = np.frombuffer(payload, dtype=np.uint8)
        elif enc != ENCODING_UNCHANGED:
            apply_gap_byteplane_zstd(u8, payload, dtype_name="bfloat16")
        cnt[lo : lo + n] += 1


def _worker(rank: int, world_size: int, port: int, out_dir: str) -> None:
    init_gloo(rank, world_size, port=port)
    from miles.backends.torchtitan_utils import hf_weight_iterator as H
    from miles.backends.training_utils.weight_update.protocols import tpu_delta as D_
    from miles.backends.training_utils.weight_update.protocols import tpu_sync as S_
    from miles.backends.training_utils.weight_update.protocols.tpu_sync import (
        _gather_and_validate_manifest,
        _ShardBlock,
    )

    S_.get_gloo_group = lambda: dist.group.WORLD  # the manifest gather's group (the trainer makes its own)
    mesh = init_device_mesh("cpu", (4, 2), mesh_dim_names=("edp_shard", "ep"))
    prev: dict = {}
    result = {}
    for version in (0, 1):
        sd = truth(version)
        state = {k: distribute_tensor(v, mesh, [Shard(v.ndim - 2), Shard(0)]) for k, v in sd.items()}
        for k, v in state.items():  # the layout under test: a rank holds E/2 experts x 1/4 of the rows
            assert v.to_local().shape[0] == E // 2 and v.to_local().shape[v.ndim - 2] == sd[k].shape[v.ndim - 2] // 4
        pairs = list(H._row_sharded_experts(Adapter(), state, sorted(state), device=torch.device("cpu")))
        # the sender's own send_bucket (blocks, placeholders, host staging buffers)
        sender = object.__new__(D_.UpdateWeightTpuDelta)
        sender._iter_t0, sender._seen_names, sender._collected_weights = None, set(), []
        sender._d2h_sources, sender._d2h_buffers = [], {}
        sender.send_bucket(pairs)
        local_weights = sorted(sender._collected_weights, key=lambda item: item[0])
        shapes, dtypes = _gather_and_validate_manifest(local_weights)  # raises unless every rank agrees
        hf_truth = Adapter().to_hf(sd)
        assert shapes == {k: list(v.shape) for k, v in hf_truth.items()}, shapes
        group_rank, ep_rank = mesh.get_local_rank(0), mesh.get_local_rank(1)
        for name, local, block in local_weights:
            want = ep_rank * (E // 2) + group_rank if group_rank < E // 2 else -1
            assert (block.dim, block.count, block.index) == (0, E, want), (rank, name, block)
            if want >= 0:
                assert local.device.type == "cpu" and torch.equal(local, hf_truth[name][want : want + 1]), (rank, name)
            else:
                assert local.device.type == "meta" and tuple(local.shape) == (1, *hf_truth[name].shape[1:])
        frames = {}
        for ep_size in (1, 2, 4):
            frames[ep_size], snaps = frames_for(
                D_, local_weights, rank, endpoints(ep_size), prev.get(ep_size, {}), is_full=version == 0
            )
            prev[ep_size] = snaps
        # reference: a trainer with one whole expert per rank (ranks 0..E-1), through the same routing + encoding
        ref = {}
        if rank < E:
            ref_weights = [
                (n, hf_truth[n][rank : rank + 1].clone(), _ShardBlock(dim=0, count=E, index=rank))
                for n in sorted(hf_truth)
            ]
            for ep_size in (1, 2, 4):
                ref[ep_size], snaps = frames_for(
                    D_, ref_weights, rank, endpoints(ep_size), prev.get(("ref", ep_size), {}), is_full=version == 0
                )
                prev[("ref", ep_size)] = snaps
        result[version] = (frames, ref)
    gathered = [None] * WORLD
    dist.all_gather_object(gathered, result)
    if rank == 0:
        from miles.utils.gap_byteplane import ENCODING_FULL_RAW, ENCODING_UNCHANGED

        stats = {}
        for ep_size in (1, 2, 4):
            bufs, ref_bufs = {}, {}
            for version in (0, 1):
                counts, ref_counts = {}, {}
                got = [f for r in range(WORLD) for f in gathered[r][version][0][ep_size]]
                want = [f for r in range(WORLD) for f in gathered[r][version][1].get(ep_size, [])]
                apply_frames(got, ep_size, bufs, counts)
                apply_frames(want, ep_size, ref_bufs, ref_counts)
                hf_truth = Adapter().to_hf(truth(version))
                per = E // ep_size
                for r in range(ep_size):
                    for name, full in hf_truth.items():
                        key = (f"eng{ep_size}:{r}", name)
                        assert torch.equal(
                            bufs[key].view(torch.int16), full[r * per : (r + 1) * per].view(torch.int16)
                        ), (ep_size, version, key)
                        assert torch.equal(bufs[key].view(torch.int16), ref_bufs[key].view(torch.int16))
                        assert bool((counts[key] == 1).all()), f"every expert must arrive exactly once: {counts[key]}"
                # the same frames as the whole-expert trainer, whichever rank sent them
                assert _frame_set(got) == _frame_set(want), (ep_size, version)
                encs = [f[3] for f in got]
                stats[(ep_size, version)] = (
                    len(got),
                    sum(e == ENCODING_FULL_RAW for e in encs),
                    sum(e == ENCODING_UNCHANGED for e in encs),
                )
        assert stats[(2, 0)][1] == stats[(2, 0)][0], "the first sync is all FULL_RAW"
        assert (
            stats[(2, 1)][2] > 0 and stats[(2, 1)][1] < stats[(2, 1)][0]
        ), f"delta sync must use delta/unchanged frames: {stats[(2, 1)]}"
        senders = sorted({r for r in range(WORLD) if gathered[r][0][0][2]})
        torch.save((stats, senders), os.path.join(out_dir, "result.pt"))
    dist.destroy_process_group()


def test_row_sharded_trainer_syncs_bit_exactly_full_and_delta(tmp_path):
    run_multiprocess(functools.partial(_worker, out_dir=str(tmp_path)), world_size=WORLD)
    stats, senders = torch.load(tmp_path / "result.pt")
    assert senders == [0, 1, 2, 3]  # one whole expert per sending rank of the (4, 2) mesh
    assert stats[(2, 0)] == (16, 16, 0) and stats[(2, 1)][2] == 4
