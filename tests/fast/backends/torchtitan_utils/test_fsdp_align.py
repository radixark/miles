"""Unit tests for FSDP2 TPU collective buffer alignment."""

from __future__ import annotations

import gc
import logging
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.distributed.fsdp._fully_shard import _fsdp_collectives, _fsdp_param_group
from torch.distributed.fsdp._fully_shard._fsdp_api import AllGather, ReduceScatter
from torch.distributed.fsdp._fully_shard._fsdp_param import ShardedState
from torch.distributed.tensor import Shard

from miles import platforms
from miles.backends.torchtitan_utils import compat, fsdp_align

_REQUIRES_AG_HOOK = pytest.mark.skipif(
    fsdp_align._positional_or_keyword_params(_fsdp_collectives.foreach_all_gather)
    != fsdp_align._EXPECTED_FOREACH_ALL_GATHER_PARAMS,
    reason="installed torch foreach_all_gather signature is outside the patched hook contract",
)
_REQUIRES_RS_HOOK = pytest.mark.skipif(
    fsdp_align._positional_or_keyword_params(_fsdp_collectives.foreach_reduce)
    != fsdp_align._EXPECTED_FOREACH_REDUCE_PARAMS,
    reason="installed torch foreach_reduce signature is outside the patched hook contract",
)


class _FakeEvent:
    pass


class _FakeStream:
    def wait_stream(self, other) -> None:
        pass

    def record_event(self) -> _FakeEvent:
        return _FakeEvent()

    def wait_event(self, event) -> None:
        pass


class _FakeStreamCtx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args) -> None:
        return None


class _FakeDeviceHandle:
    def __init__(self) -> None:
        self._stream = _FakeStream()

    def stream(self, s) -> _FakeStreamCtx:
        return _FakeStreamCtx()

    def current_stream(self) -> _FakeStream:
        return self._stream


class _FakeGroup:
    def __init__(self, rank: int, world_size: int) -> None:
        self._rank = rank
        self._world_size = world_size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._world_size


class _FakeAllGather(AllGather):
    """Records shapes and simulates an all-gather by filling peer shards with rank-tagged values."""

    def __init__(self, peer_inputs: list[torch.Tensor]) -> None:
        self.peer_inputs = peer_inputs
        self.calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def allocate(self, size, *, dtype, device) -> torch.Tensor:
        return torch.empty(*size, dtype=dtype, device=device)

    def __call__(self, output_tensor, input_tensor, group, async_op=False):
        self.calls.append((tuple(output_tensor.shape), tuple(input_tensor.shape)))
        chunk = input_tensor.numel()
        rank = group.rank()
        for r, peer in enumerate(self.peer_inputs):
            dst = output_tensor.narrow(0, r * chunk, chunk)
            if r == rank:
                dst.copy_(input_tensor)
            else:
                dst.zero_()
                dst[: peer.numel()].copy_(peer)
        return None


class _FakeReduceScatter(ReduceScatter):
    """Captures input/output shapes and returns a deterministic reduction of a single rank's slice."""

    def __init__(self, rank_inputs: dict[int, torch.Tensor] | None = None) -> None:
        self.calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        self.rank_inputs = rank_inputs if rank_inputs is not None else {}

    def allocate(self, size, *, dtype, device) -> torch.Tensor:
        return torch.empty(*size, dtype=dtype, device=device)

    def __call__(self, output_tensor, input_tensor, group, op, async_op=False):
        self.calls.append((tuple(output_tensor.shape), tuple(input_tensor.shape)))
        rank = group.rank()
        world_size = group.size()
        self.rank_inputs[rank] = input_tensor.detach().clone().reshape(world_size, -1)
        if len(self.rank_inputs) == world_size:
            summed = sum(t[rank] for t in self.rank_inputs.values())
            output_tensor.reshape(-1).copy_(summed)
        return None


class _FakeFSDPParam:
    def __init__(self, full_shape: tuple[int, ...], rank: int, world_size: int, shard_dim: int = 0) -> None:
        self.fsdp_placement = Shard(shard_dim)
        self.sharded_state = ShardedState.SHARDED
        self.param_dtype = None
        self.offload_to_cpu = False
        self.pin_memory = False
        self._sharded_local_tensor = torch.empty(0)
        self.all_gather_inputs: list[torch.Tensor] = []
        self.all_gather_outputs: list[torch.Tensor] = []

        if shard_dim == 0:
            chunk_rows = (full_shape[0] + world_size - 1) // world_size
            start = min(rank * chunk_rows, full_shape[0])
            end = min(start + chunk_rows, full_shape[0])
            sharded_shape = (end - start, *full_shape[1:])
        else:
            assert full_shape[shard_dim] % world_size == 0
            sharded_shape = (
                *full_shape[:shard_dim],
                full_shape[shard_dim] // world_size,
                *full_shape[shard_dim + 1 :],
            )
        self.sharded_size = torch.Size(sharded_shape)
        # torch 2.16 copy-out reads one layout per all-gather output.
        self.all_gather_output_layouts = (SimpleNamespace(outer_size=self.sharded_size[:shard_dim].numel()),)
        self.contiguous_sharded_stride = torch.empty(sharded_shape).stride()
        self.sharded_param = SimpleNamespace(grad=None)
        self.padded_sharded_param_size = self.sharded_size

    def init_all_gather_outputs(self, numels, dtypes, world_size, device, **_kwargs) -> None:
        self._out_specs = [(n * world_size, dt, device) for n, dt in zip(numels, dtypes, strict=True)]

    def alloc_all_gather_outputs(self) -> None:
        self.all_gather_outputs = [torch.empty((n,), dtype=dt, device=dev) for n, dt, dev in self._out_specs]

    def to_sharded_dtensor(self, tensor: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(_local_tensor=tensor.clone())


@pytest.fixture
def cpu_align_installed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(fsdp_align, "_get_device_handle", lambda _dev: _FakeDeviceHandle())
    monkeypatch.setattr(_fsdp_collectives, "_get_device_handle", lambda _dev: _FakeDeviceHandle())
    orig_ag = _fsdp_collectives.foreach_all_gather
    orig_rs = _fsdp_collectives.foreach_reduce
    orig_pg_ag = _fsdp_param_group.foreach_all_gather
    orig_pg_rs = _fsdp_param_group.foreach_reduce
    fsdp_align._install_for_device(device_type="cpu", dispatch_key="CPU")
    try:
        yield orig_ag, orig_rs
    finally:
        _fsdp_collectives.foreach_all_gather = orig_ag
        _fsdp_collectives.foreach_reduce = orig_rs
        _fsdp_param_group.foreach_all_gather = orig_pg_ag
        _fsdp_param_group.foreach_reduce = orig_pg_rs
        fsdp_align._orig_foreach_all_gather = None
        fsdp_align._orig_foreach_reduce = None
        fsdp_align._installed_device = None
        fsdp_align._fsdp_impl_lib = None
        gc.collect()


@pytest.mark.parametrize(
    ("shape", "world_size", "expected_shape"),
    [
        ((2048,), 32, (32 * 1024,)),
        ((2048, 1, 4), 32, (32 * 1024,)),
        ((1, 2048), 32, (32, 2048)),
        ((33, 4), 32, (32 * 1024,)),
    ],
)
def test_prepad_grad_matches_unpadded_chunk_layout(shape, world_size, expected_shape):
    grad = torch.arange(1, torch.Size(shape).numel() + 1, dtype=torch.float32).reshape(shape)
    d0 = shape[0]
    row_numel = grad.numel() // d0
    orig_chunk = ((d0 + world_size - 1) // world_size) * row_numel
    aligned_chunk = fsdp_align._align_up(orig_chunk, fsdp_align.PER_RANK_ALIGN)

    padded = fsdp_align._prepad_grad(grad, world_size, orig_chunk, aligned_chunk)
    assert tuple(padded.shape) == expected_shape

    ref = torch._chunk_cat([grad], dim=0, num_chunks=world_size)
    got = padded.reshape(world_size, aligned_chunk)
    assert torch.equal(got[:, :orig_chunk], ref)
    assert torch.count_nonzero(got[:, orig_chunk:]) == 0


def test_prepad_grad_handles_non_contiguous_input():
    base = torch.arange(32, dtype=torch.float32).reshape(4, 8).t()
    assert not base.is_contiguous()
    padded = fsdp_align._prepad_grad(base, world_size=4, orig_chunk=8, aligned_chunk=1024)
    ref = torch._chunk_cat([base], dim=0, num_chunks=4)
    assert torch.equal(padded.reshape(4, 1024)[:, :8], ref)


def test_split_with_sizes_copy_strip_tail_and_errors():
    x = torch.arange(40, dtype=torch.float32).reshape(4, 10)
    o1, o2 = torch.empty(4, 3), torch.empty(4, 4)
    fsdp_align._split_with_sizes_copy_strip_tail(x, [3, 4], dim=-1, out=[o1, o2])
    assert torch.equal(o1, x[:, :3])
    assert torch.equal(o2, x[:, 3:7])

    o3 = torch.empty(4, 3)
    fsdp_align._split_with_sizes_copy_strip_tail(x, [3, 4, 3], dim=1, out=[o1, o2, o3])
    assert torch.equal(o3, x[:, 7:10])

    with pytest.raises(ValueError, match="exceeding dim"):
        fsdp_align._split_with_sizes_copy_strip_tail(x, [6, 6], dim=1, out=[torch.empty(4, 6), torch.empty(4, 6)])


@_REQUIRES_AG_HOOK
def test_foreach_all_gather_pads_and_copy_out_strips_tail(cpu_align_installed):
    world_size = 4
    sizes = [13, 1029, 7]  # sum = 1049 -> padded to 2048
    peer_flat = [
        torch.cat([torch.full((s,), float(r * 100 + i + 1), dtype=torch.bfloat16) for i, s in enumerate(sizes)])
        for r in range(world_size)
    ]
    for rank in range(world_size):
        params = []
        offset = 0
        for s in sizes:
            p = _FakeFSDPParam((world_size * s,), rank, world_size)
            p.all_gather_inputs = [peer_flat[rank][offset : offset + s].clone()]
            offset += s
            params.append(p)
        comm = _FakeAllGather(peer_flat)
        group = _FakeGroup(rank, world_size)
        result = _fsdp_param_group.foreach_all_gather(
            params, group, False, _FakeStream(), _FakeStream(), torch.device("cpu"), comm
        )
        assert comm.calls == [((2048 * world_size,), (2048,))]
        assert result.all_gather_input_split_sizes == sizes

        _fsdp_collectives.foreach_all_gather_copy_out(result, params, group)
        for i, (p, s) in enumerate(zip(params, sizes, strict=True)):
            expected = torch.cat(
                [torch.full((s,), float(r * 100 + i + 1), dtype=torch.bfloat16) for r in range(world_size)]
            )
            assert torch.equal(p.all_gather_outputs[0], expected)


@_REQUIRES_AG_HOOK
def test_foreach_all_gather_skips_padding_when_aligned_or_uint8(cpu_align_installed):
    world_size = 2
    p_aligned = _FakeFSDPParam((2048,), 0, world_size)
    p_aligned.all_gather_inputs = [torch.ones(1024, dtype=torch.bfloat16)]
    comm = _FakeAllGather([torch.ones(1024, dtype=torch.bfloat16)] * world_size)
    _fsdp_param_group.foreach_all_gather(
        [p_aligned], _FakeGroup(0, world_size), False, _FakeStream(), _FakeStream(), torch.device("cpu"), comm
    )
    assert comm.calls == [((2048,), (1024,))]

    p_u8 = _FakeFSDPParam((20,), 0, world_size)
    p_u8.all_gather_inputs = [torch.ones(10, dtype=torch.uint8)]
    comm_u8 = _FakeAllGather([torch.ones(10, dtype=torch.uint8)] * world_size)
    _fsdp_param_group.foreach_all_gather(
        [p_u8], _FakeGroup(0, world_size), False, _FakeStream(), _FakeStream(), torch.device("cpu"), comm_u8
    )
    assert comm_u8.calls == [((20,), (10,))]


@_REQUIRES_AG_HOOK
@pytest.mark.parametrize("state", [ShardedState.SHARDED, ShardedState.SHARDED_POST_FORWARD])
@pytest.mark.parametrize("mixed_src_dtypes", [False, True])
def test_foreach_all_gather_fast_cast_cats_and_casts_once(cpu_align_installed, state, mixed_src_dtypes):
    world_size = 2
    t0 = torch.linspace(-1.0, 1.0, 17, dtype=torch.float32)
    t1 = torch.linspace(2.0, 3.0, 1020, dtype=torch.bfloat16 if mixed_src_dtypes else torch.float32)
    p0 = _FakeFSDPParam((34,), 0, world_size)
    p1 = _FakeFSDPParam((2040,), 0, world_size)
    for p, t in ((p0, t0), (p1, t1)):
        p.param_dtype = torch.bfloat16
        p.sharded_state = state
        if state == ShardedState.SHARDED:
            p._sharded_param_data = t
        else:
            p._sharded_post_forward_param_data = t

    expected_local = torch.cat(
        [t0.to(torch.bfloat16), t1.to(torch.bfloat16), torch.zeros(2048 - 1037, dtype=torch.bfloat16)]
    )
    comm = _FakeAllGather([expected_local, torch.zeros_like(expected_local)])
    with (
        patch.object(_fsdp_collectives, "_get_param_all_gather_inputs", side_effect=AssertionError("should bypass")),
        patch.object(torch.ops.fsdp, "all_gather_copy_in", side_effect=AssertionError("should bypass")),
    ):
        result = _fsdp_param_group.foreach_all_gather(
            [p0, p1], _FakeGroup(0, world_size), False, _FakeStream(), _FakeStream(), torch.device("cpu"), comm
        )
    assert comm.calls == [((4096,), (2048,))]
    assert result.param_all_gather_input_dtypes == [[torch.bfloat16], [torch.bfloat16]]
    assert result.param_all_gather_input_numels == [[17], [1020]]
    assert result.all_gather_input_split_sizes == [17, 1020]
    assert torch.equal(result.all_gather_output[:2048], expected_local)


def test_pack_all_gather_input_preserves_uneven_shard1_row_padding():
    # Shard(1) of [512, 5] on two ranks. Without per-row padding, the short rank would send only 1024 elements.
    weight = torch.arange(512 * 5, dtype=torch.float32).view(512, 5)
    for shard in weight.chunk(2, dim=1):
        local = shard.contiguous()
        needs_padding = local.size(1) < 3
        param = SimpleNamespace(
            param_dtype=torch.bfloat16,
            offload_to_cpu=False,
            sharded_state=ShardedState.SHARDED,
            _sharded_local_tensor=local,
            _sharded_param_data=local.flatten(),
            needs_nonzero_dim_padding=needs_padding,
        )
        expected = torch.zeros(512, 3, dtype=torch.bfloat16)
        expected[:, : local.size(1)].copy_(local)
        # Simulate torch 2.16's FSDPParam.all_gather_inputs on older torch versions too.
        inputs = [[expected.flatten()]]
        with patch.object(_fsdp_collectives, "_get_param_all_gather_inputs", return_value=inputs) as get_inputs:
            packed, numel, _, _, _, splits = fsdp_align._pack_all_gather_input([param], torch.device("cpu"))
        assert get_inputs.called == needs_padding
        assert numel == packed.numel() == 2048
        assert splits == [1536]
        assert torch.equal(packed[:1536], expected.flatten())
        assert torch.count_nonzero(packed[1536:]) == 0


@_REQUIRES_AG_HOOK
@pytest.mark.parametrize(
    "reason", ["no_param_dtype", "mixed_param_dtype", "offload", "pre_hook", "uint8", "unsharded", "compiling"]
)
def test_foreach_all_gather_fast_cast_falls_back(cpu_align_installed, reason, monkeypatch):
    p0 = _FakeFSDPParam((32,), 0, 2)
    p1 = _FakeFSDPParam((32,), 0, 2)
    for p in (p0, p1):
        p.param_dtype = torch.bfloat16
        p._sharded_param_data = torch.ones(16, dtype=torch.float32)
        p.all_gather_inputs = [torch.ones(16, dtype=torch.bfloat16)]
    if reason == "no_param_dtype":
        p0.param_dtype = None
        p1.param_dtype = None
    elif reason == "mixed_param_dtype":
        p1.param_dtype = torch.float32
        p1.all_gather_inputs = [torch.ones(16, dtype=torch.float32)]
    elif reason == "offload":
        p0.offload_to_cpu = True
    elif reason == "pre_hook":
        p0._sharded_local_tensor = SimpleNamespace(fsdp_pre_all_gather=lambda *a: None)
    elif reason == "uint8":
        p0.param_dtype = torch.uint8
        p1.param_dtype = torch.uint8
        p0.all_gather_inputs = [torch.ones(16, dtype=torch.uint8)]
        p1.all_gather_inputs = [torch.ones(16, dtype=torch.uint8)]
    elif reason == "unsharded":
        p0.sharded_state = ShardedState.UNSHARDED if hasattr(ShardedState, "UNSHARDED") else "other"
    elif reason == "compiling":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    assert not fsdp_align._can_fast_cast_all_gather([p0, p1])
    if reason in ("no_param_dtype", "offload", "pre_hook", "uint8", "compiling"):
        peer_dt = torch.uint8 if reason == "uint8" else torch.bfloat16
        comm = _FakeAllGather([torch.ones(32, dtype=peer_dt)] * 2)
        with patch.object(
            _fsdp_collectives,
            "_get_param_all_gather_inputs",
            return_value=[p0.all_gather_inputs, p1.all_gather_inputs],
        ) as spy:
            _fsdp_param_group.foreach_all_gather(
                [p0, p1], _FakeGroup(0, 2), False, _FakeStream(), _FakeStream(), torch.device("cpu"), comm
            )
            spy.assert_called_once()


@_REQUIRES_RS_HOOK
@pytest.mark.parametrize(
    ("shapes", "expected_tail_align"),
    [
        # Small unit (< 16,384 elems/rank): stays aligned to 1024.
        ([(2048,), (32,), (1, 2048), (33, 4)], 1024),
        # Large unit (>= 16,384 elems/rank): tail aligned to 49,152.
        ([(64, 16384), (2048, 1, 4), (128,), (1, 2048)], 49152),
    ],
)
def test_foreach_reduce_parity_and_alignment_shapes(cpu_align_installed, shapes, expected_tail_align, monkeypatch):
    _, orig_rs = cpu_align_installed
    world_size = 32
    gen = torch.Generator().manual_seed(7)
    grads_per_rank = [[torch.randn(s, generator=gen, dtype=torch.float32) for s in shapes] for _ in range(world_size)]

    seen_cc_inputs: list[list[tuple[int, ...]]] = []
    orig_cc = _fsdp_collectives.foreach_reduce_scatter_copy_in

    def spy_cc(tensors, out, num_chunks):
        seen_cc_inputs.append([tuple(t.shape) for t in tensors])
        return orig_cc(tensors, out, num_chunks)

    # Exercise exact parity across all ranks via a two-phase FakeReduceScatter holding every rank's input.
    with patch.object(_fsdp_collectives, "foreach_reduce_scatter_copy_in", side_effect=spy_cc):
        # Compute per-rank full reduction with a two-phase FakeReduceScatter that already holds all ranks.
        def _collect_all_ranks(reduce_fn):
            buffers: dict[int, torch.Tensor] = {}
            for r in range(world_size):
                params = [_FakeFSDPParam(s, r, world_size) for s in shapes]
                g_list = [g.clone() for g in grads_per_rank[r]]
                reduce_fn(
                    params,
                    g_list,
                    _FakeGroup(r, world_size),
                    _FakeStream(),
                    _FakeReduceScatter(buffers),
                    None,
                    None,
                    torch.device("cpu"),
                    None,
                    None,
                    _FakeStream(),
                    False,
                    None,
                    None,
                    True,
                )
            results = []
            calls = []
            for r in range(world_size):
                params = [_FakeFSDPParam(s, r, world_size) for s in shapes]
                g_list = [g.clone() for g in grads_per_rank[r]]
                comm = _FakeReduceScatter(dict(buffers))
                reduce_fn(
                    params,
                    g_list,
                    _FakeGroup(r, world_size),
                    _FakeStream(),
                    comm,
                    None,
                    None,
                    torch.device("cpu"),
                    None,
                    None,
                    _FakeStream(),
                    False,
                    None,
                    None,
                    True,
                )
                assert g_list == []
                results.append([p.sharded_param.grad._local_tensor for p in params])
                calls.extend(comm.calls)
            return results, calls

        got_all, got_calls = _collect_all_ranks(_fsdp_param_group.foreach_reduce)

    ref_all = []
    # Reference: original foreach_reduce without our wrapper.
    ref_buffers: dict[int, torch.Tensor] = {}
    for r in range(world_size):
        params = [_FakeFSDPParam(s, r, world_size) for s in shapes]
        orig_rs(
            params,
            [g.clone() for g in grads_per_rank[r]],
            _FakeGroup(r, world_size),
            _FakeStream(),
            _FakeReduceScatter(ref_buffers),
            None,
            None,
            torch.device("cpu"),
            None,
            None,
            _FakeStream(),
            False,
            None,
            None,
            True,
        )
    for r in range(world_size):
        params = [_FakeFSDPParam(s, r, world_size) for s in shapes]
        orig_rs(
            params,
            [g.clone() for g in grads_per_rank[r]],
            _FakeGroup(r, world_size),
            _FakeStream(),
            _FakeReduceScatter(dict(ref_buffers)),
            None,
            None,
            torch.device("cpu"),
            None,
            None,
            _FakeStream(),
            False,
            None,
            None,
            True,
        )
        ref_all.append([p.sharded_param.grad._local_tensor for p in params])

    for r in range(world_size):
        for p_idx in range(len(shapes)):
            assert torch.equal(got_all[r][p_idx], ref_all[r][p_idx]), f"mismatch at rank={r} param={p_idx}"

    assert seen_cc_inputs
    for tensor_shapes in seen_cc_inputs:
        for s in tensor_shapes:
            assert s[0] % world_size == 0, f"unaligned dim0 in chunk_cat input {s}"
            assert (torch.Size(s).numel() // world_size) % fsdp_align.PER_RANK_ALIGN == 0

    # Verify every reduce-scatter call is 2D (-1, 128) and per-rank total matches expected_tail_align.
    for out_shape, in_shape in got_calls:
        assert len(out_shape) == 2 and out_shape[1] == 128
        assert len(in_shape) == 2 and in_shape[1] == 128
        per_rank = out_shape[0] * out_shape[1]
        assert per_rank % expected_tail_align == 0
        assert in_shape[0] * in_shape[1] == per_rank * world_size


@_REQUIRES_RS_HOOK
def test_foreach_reduce_already_aligned_still_uses_2d_view(cpu_align_installed):
    world_size = 2
    shapes = [(64, 1536)]  # 49,152 elems/rank (already aligned)
    params = [_FakeFSDPParam(shapes[0], 0, world_size)]
    comm = _FakeReduceScatter()
    _fsdp_param_group.foreach_reduce(
        params,
        [torch.ones(shapes[0])],
        _FakeGroup(0, world_size),
        _FakeStream(),
        comm,
        None,
        None,
        torch.device("cpu"),
        None,
        None,
        _FakeStream(),
        False,
        None,
        None,
        True,
    )
    assert comm.calls == [((49152 // 128, 128), ((2 * 49152) // 128, 128))]


@_REQUIRES_RS_HOOK
def test_foreach_reduce_accumulation_and_shard_dim_nonzero(cpu_align_installed):
    world_size = 4
    shapes = [(1024, 8)]  # Shard(1): chunk = 2048 (% 1024 == 0)
    params = [_FakeFSDPParam(shapes[0], 0, world_size, shard_dim=1)]
    g = torch.arange(1, 8193, dtype=torch.float32).reshape(1024, 8)
    # Build reference pre-populated inputs from two ranks summing identical grads.
    first_bufs: dict[int, torch.Tensor] = {}
    for r in range(world_size):
        _fsdp_param_group.foreach_reduce(
            [_FakeFSDPParam(shapes[0], r, world_size, shard_dim=1)],
            [g.clone()],
            _FakeGroup(r, world_size),
            _FakeStream(),
            _FakeReduceScatter(first_bufs),
            None,
            None,
            torch.device("cpu"),
            None,
            None,
            _FakeStream(),
            False,
            None,
            None,
            True,
        )
    # Wrap _local_tensor with a DTensor subclass stub isn't needed; test first step + Shard(1) parity directly.
    comm = _FakeReduceScatter(dict(first_bufs))
    _fsdp_param_group.foreach_reduce(
        params,
        [g.clone()],
        _FakeGroup(0, world_size),
        _FakeStream(),
        comm,
        None,
        None,
        torch.device("cpu"),
        None,
        None,
        _FakeStream(),
        False,
        None,
        None,
        True,
    )
    assert torch.equal(params[0].sharded_param.grad._local_tensor, g[:, :2])
    assert comm.calls == [((16, 128), (64, 128))]

    # Accumulate second step using isinstance(grad, DTensor) check.
    class _FakeDTensor:
        def __init__(self, local: torch.Tensor) -> None:
            self._local_tensor = local

    accum = _FakeDTensor(params[0].sharded_param.grad._local_tensor.clone())
    params[0].sharded_param.grad = accum
    with patch.object(_fsdp_collectives, "DTensor", _FakeDTensor):
        _fsdp_param_group.foreach_reduce(
            params,
            [g.clone()],
            _FakeGroup(0, world_size),
            _FakeStream(),
            _FakeReduceScatter(dict(first_bufs)),
            None,
            None,
            torch.device("cpu"),
            None,
            None,
            _FakeStream(),
            False,
            None,
            None,
            True,
        )
    assert torch.equal(accum._local_tensor, g[:, :2] * 2)


@pytest.mark.parametrize("case", ["hook", "misaligned_shard1", "scalar", "world1", "wrong_device", "mixed_dtype"])
def test_foreach_reduce_fallbacks_preserve_inputs_and_return_tuple(case):
    seen = {}

    def fake_orig(*args):
        seen["grads"] = list(args[1])
        seen["comm"] = args[4]
        return ("a", "b", "c", "d", "e", "f", "g") if case == "hook" else ("a", "b", "c", "d", "e", "f")

    wrapped = fsdp_align._make_foreach_reduce(fake_orig, "cpu")
    comm = _FakeReduceScatter()
    p0 = _FakeFSDPParam((16,), 0, 2)
    g0 = torch.ones(16)
    params = [p0]
    grads = [g0]
    group = _FakeGroup(0, 1 if case == "world1" else 2)
    device = torch.device("meta" if case == "wrong_device" else "cpu")
    hook = (lambda t: None) if case == "hook" else None
    if case == "misaligned_shard1":
        params = [_FakeFSDPParam((8, 6), 0, 2, shard_dim=1)]
        grads = [torch.ones(8, 6)]
    elif case == "scalar":
        grads = [torch.tensor(1.0)]
    elif case == "mixed_dtype":
        params = [_FakeFSDPParam((16,), 0, 2), _FakeFSDPParam((16,), 0, 2)]
        grads = [torch.ones(16, dtype=torch.float32), torch.ones(16, dtype=torch.bfloat16)]

    ret = wrapped(
        params, grads, group, _FakeStream(), comm, None, None, device, None, None, _FakeStream(), False, None, hook
    )
    assert seen["comm"] is comm
    assert [tuple(t.shape) for t in seen["grads"]] == [tuple(t.shape) for t in grads]
    assert len(ret) == (7 if case == "hook" else 6)


def test_foreach_reduce_drops_aligned_list_before_orig_clears():
    ref_alive_after_clear: list[bool] = []

    def fake_orig(fsdp_params, unsharded_grads, *_rest):
        ref = weakref.ref(unsharded_grads[0])
        unsharded_grads.clear()
        gc.collect()
        ref_alive_after_clear.append(ref() is not None)
        return ("ok",)

    wrapped = fsdp_align._make_foreach_reduce(fake_orig, "cpu")
    params = [_FakeFSDPParam((16,), 0, 2)]
    grads = [torch.ones(16)]
    wrapped(
        params,
        grads,
        _FakeGroup(0, 2),
        _FakeStream(),
        _FakeReduceScatter(),
        None,
        None,
        torch.device("cpu"),
        None,
        None,
        _FakeStream(),
        False,
        None,
        None,
    )
    assert ref_alive_after_clear == [False]


def test_install_skips_incompatible_signatures_with_warning(monkeypatch, caplog):
    def torch215_foreach_reduce(
        fsdp_params,
        unsharded_grads,
        reduce_scatter_group,
        reduce_scatter_stream,
        reduce_scatter_comm,
        reduce_dtype,
        device,
        gradient_divide_factor,
        all_reduce_group,
        all_reduce_stream,
        all_reduce_grads,
        partial_reduce_output,
        all_reduce_hook,
        force_sum_reduction_for_comms=False,
        prepare_reduce_scatter_inputs=None,
    ):
        return None

    def changed_foreach_all_gather(fsdp_params, group, async_op):
        return None

    orig_ag = _fsdp_collectives.foreach_all_gather
    orig_rs = _fsdp_collectives.foreach_reduce
    orig_pg_ag = _fsdp_param_group.foreach_all_gather
    orig_pg_rs = _fsdp_param_group.foreach_reduce

    def _reset():
        _fsdp_collectives.foreach_all_gather = orig_ag
        _fsdp_collectives.foreach_reduce = orig_rs
        _fsdp_param_group.foreach_all_gather = orig_pg_ag
        _fsdp_param_group.foreach_reduce = orig_pg_rs
        fsdp_align._orig_foreach_all_gather = None
        fsdp_align._orig_foreach_reduce = None
        fsdp_align._installed_device = None
        fsdp_align._fsdp_impl_lib = None
        gc.collect()

    try:
        # Incompatible foreach_reduce (e.g. torch 2.15) leaves reduce unpatched while still patching all_gather.
        monkeypatch.setattr(_fsdp_collectives, "foreach_reduce", torch215_foreach_reduce)
        monkeypatch.setattr(_fsdp_param_group, "foreach_reduce", torch215_foreach_reduce)
        with caplog.at_level(logging.WARNING, logger=fsdp_align.__name__):
            fsdp_align._install_for_device(device_type="cpu", dispatch_key="CPU")
        assert _fsdp_collectives.foreach_reduce is torch215_foreach_reduce
        assert _fsdp_param_group.foreach_reduce is torch215_foreach_reduce
        assert "Skipping FSDP2 foreach_reduce alignment" in caplog.text
        if fsdp_align._positional_or_keyword_params(orig_ag) == fsdp_align._EXPECTED_FOREACH_ALL_GATHER_PARAMS:
            assert _fsdp_collectives.foreach_all_gather is not orig_ag
            assert fsdp_align._fsdp_impl_lib is not None
    finally:
        _reset()

    caplog.clear()
    try:
        # Incompatible foreach_all_gather also skips registering the split_with_sizes_copy override.
        monkeypatch.setattr(_fsdp_collectives, "foreach_all_gather", changed_foreach_all_gather)
        monkeypatch.setattr(_fsdp_param_group, "foreach_all_gather", changed_foreach_all_gather)
        monkeypatch.setattr(_fsdp_collectives, "foreach_reduce", torch215_foreach_reduce)
        monkeypatch.setattr(_fsdp_param_group, "foreach_reduce", torch215_foreach_reduce)
        with caplog.at_level(logging.WARNING, logger=fsdp_align.__name__):
            fsdp_align._install_for_device(device_type="cpu", dispatch_key="CPU")
        assert _fsdp_collectives.foreach_all_gather is changed_foreach_all_gather
        assert _fsdp_param_group.foreach_all_gather is changed_foreach_all_gather
        assert fsdp_align._fsdp_impl_lib is None
        assert "Skipping FSDP2 foreach_all_gather alignment" in caplog.text
        # Subsequent install() for the same device remains an idempotent no-op.
        caplog.clear()
        fsdp_align._install_for_device(device_type="cpu", dispatch_key="CPU")
        assert caplog.text == ""
    finally:
        _reset()


def test_install_idempotent_and_compat_gated(cpu_align_installed, monkeypatch):
    wrapped_ag = _fsdp_collectives.foreach_all_gather
    fsdp_align._install_for_device(device_type="cpu", dispatch_key="CPU")
    assert _fsdp_collectives.foreach_all_gather is wrapped_ag
    assert _fsdp_param_group.foreach_all_gather is wrapped_ag

    with pytest.raises(RuntimeError, match="already installed"):
        fsdp_align._install_for_device(device_type="tpu", dispatch_key="PrivateUse1")

    with (
        patch.object(compat, "_patch_fsdp2_grad_accumulation_attr_error"),
        patch.object(fsdp_align, "install") as mock_install,
    ):
        monkeypatch.setattr(platforms.current_platform, "fsdp_comm_align", False)
        compat.install()
        mock_install.assert_not_called()

        monkeypatch.setattr(platforms.current_platform, "fsdp_comm_align", True)
        compat.install()
        mock_install.assert_called_once_with()
