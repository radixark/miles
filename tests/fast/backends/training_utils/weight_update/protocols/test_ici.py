"""The ICI sender's wire contract with sglang_tpu's shared-slice receiver: layout, names, tags, senders."""

import importlib.util
import json
import math
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from miles.backends.training_utils.weight_update.protocols.ici import UpdateWeightFromIci
from miles.platforms import tpu_shared_slice

_SHARED = tpu_shared_slice.SharedSlice(rank_offset=0, size=8, store_host="localhost", store_port=29600)


def _pinned_receiver_contract() -> SimpleNamespace:
    """sglang_tpu.shared_slice's contract at the pinned commit, for runners without sglang_tpu installed."""

    def packed_regions(numels, dtypes):
        regions, offset = [], 0
        for numel, dtype in zip(numels, dtypes, strict=True):
            size = max(1, math.ceil(numel * dtype.itemsize / 4096)) * 4096
            regions.append((offset, size))
            offset += size
        return regions

    return SimpleNamespace(
        BACKEND_NAME="tpu_shared_slice",
        packed_regions=packed_regions,
        bucket_names_key=lambda src, dst, tag: f"bucket_names:{src}:{dst}:{tag}",
        source_rank_key=lambda dst: f"source_rank:{dst}",
    )


@pytest.fixture(autouse=True)
def receiver_contract():
    """The real receiver module where sglang_tpu is installed (TPU image), else its pinned contract."""
    if importlib.util.find_spec("sglang_tpu") is not None:
        yield tpu_shared_slice.receiver_contract()
        return
    contract = _pinned_receiver_contract()
    with patch.object(tpu_shared_slice, "receiver_contract", return_value=contract):
        yield contract


class _Store:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def set(self, key: str, value: str) -> None:
        self.values[key] = value


class _Backend:
    def __init__(self) -> None:
        self.sends: list[tuple[torch.Tensor, int, int]] = []

    def send(self, tensors, dst, tag):
        [tensor] = tensors
        self.sends.append((tensor, dst, tag))
        return self

    def wait(self) -> None:
        pass


class _Engine:
    def __init__(self, quantization: str | None = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.quantization = quantization

    async def get_server_info(self) -> dict:
        return {"quantization": self.quantization}

    async def init_weights_update_group(self, **kwargs) -> dict:
        self.calls.append(("init_weights_update_group", kwargs))
        return {"success": True}

    async def update_weights_from_distributed(self, **kwargs) -> dict:
        self.calls.append(("update_weights_from_distributed", kwargs))
        return {"success": True}


def _unpack(packed: torch.Tensor, dtypes: list[torch.dtype], shapes: list[torch.Size]) -> list[torch.Tensor]:
    """What the engine does with a received buffer."""
    numels = [shape.numel() for shape in shapes]
    regions = tpu_shared_slice.receiver_contract().packed_regions(numels, dtypes)
    return [
        packed[offset // 2 : (offset + numel * dtype.itemsize) // 2].view(dtype).view(shape)
        for (offset, _), dtype, shape, numel in zip(regions, dtypes, shapes, numels, strict=True)
    ]


@pytest.fixture
def membership():
    membership = tpu_shared_slice._Membership(backend=_Backend(), store=_Store(), slice_rank=1)
    with patch.object(tpu_shared_slice, "_membership", membership):
        yield membership


def _connected_protocol(
    engine: _Engine,
    *,
    rank: int,
    shared=_SHARED,
    titan_fp8_recipe: str | None = None,
    trainer_size: int = 4,
    engine_gpu_counts: tuple[int, ...] = (4,),
    engine_gpu_offsets: tuple[int, ...] | None = None,
    sglang_ep_size: int = 1,
    dp_replicate_size: int = 1,
) -> UpdateWeightFromIci:
    protocol = UpdateWeightFromIci(
        Namespace(
            update_weight_engine_request_timeout=10,
            ft_components=(),
            backend=SimpleNamespace(titan_fp8_recipe=titan_fp8_recipe, dp_replicate_size=dp_replicate_size),
            sglang=SimpleNamespace(actor_value={"ep_size": sglang_ep_size}.__getitem__),
        )
    )
    with (
        patch.object(tpu_shared_slice, "spec", return_value=shared),
        patch("torch.distributed.get_world_size", return_value=trainer_size),
        patch("torch.distributed.get_rank", return_value=rank),
    ):
        engines = [engine] * len(engine_gpu_counts)
        cell_ids = [f"cell-{index}" for index in range(len(engine_gpu_counts))]
        if engine_gpu_offsets is None:
            engine_gpu_offsets = tuple(sum(engine_gpu_counts[:index]) for index in range(len(engine_gpu_counts)))
        protocol.connect(engines, list(engine_gpu_counts), list(engine_gpu_offsets), cell_ids, None, None, "all")
    return protocol


def test_regions_are_whole_aligned_blocks(receiver_contract):
    regions = receiver_contract.packed_regions(
        [1, 2048, 2049, 0], [torch.float32, torch.bfloat16, torch.bfloat16, torch.float32]
    )
    # 4 B -> one block, 4096 B -> one block, 4098 B -> two blocks, empty -> still one block
    assert regions == [(0, 4096), (4096, 4096), (8192, 8192), (16384, 4096)]


def test_a_packed_bucket_views_back_bitwise():
    tensors = [torch.randn(3, 5, dtype=torch.bfloat16), torch.randn(7, dtype=torch.float32), torch.randn(2, 4096)]
    packed = tpu_shared_slice.pack(tensors)
    assert packed.dtype == torch.int16
    for got, want in zip(
        _unpack(packed, [t.dtype for t in tensors], [t.shape for t in tensors]), tensors, strict=True
    ):
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_pack_skips_zero_pads_and_cat_for_single_aligned_tensor():
    aligned_a = torch.randn(2, 2048, dtype=torch.bfloat16)  # 8192 B, exact multiple of 4096 B
    aligned_b = torch.randn(2, 2048, dtype=torch.bfloat16)
    offset_view = torch.randn(4, 2048, dtype=torch.bfloat16)[2:]
    assert offset_view.storage_offset() > 0
    with patch("torch.cat", wraps=torch.cat) as cat:
        single = tpu_shared_slice.pack([aligned_a])
        assert cat.call_count == 0
        assert torch.equal(single.view(torch.bfloat16).view(aligned_a.shape), aligned_a)
        shifted = tpu_shared_slice.pack([offset_view])
        assert cat.call_count == 1
        assert torch.equal(shifted.view(torch.bfloat16).view(offset_view.shape), offset_view)
        both = tpu_shared_slice.pack([aligned_a, aligned_b])
        assert cat.call_count == 2
        assert len(cat.call_args.args[0]) == 2  # no zero-length pad pieces
        assert both.numel() == aligned_a.numel() + aligned_b.numel()


def test_group_local_expert_units_keeps_layers_intact_within_budget():
    from miles.backends.torchtitan_utils.hf_weight_iterator import _group_local_expert_units
    from miles.backends.training_utils.weight_update.hf_weight_iterator.bucketing import pack_units_by_size

    def _t():
        return torch.zeros(4, dtype=torch.bfloat16)  # 8 bytes each

    units = [
        [("model.layers.0.self_attn.q_proj.weight", _t())],
        [("model.layers.0.mlp.experts.0.gate_proj.weight", _t())],
        [("model.layers.0.mlp.experts.0.up_proj.weight", _t())],
        [("model.layers.0.mlp.experts.1.gate_proj.weight", _t())],
        [("model.layers.0.mlp.experts.1.up_proj.weight", _t())],
        [("model.layers.1.mlp.experts.0.gate_proj.weight", _t())],
        [("model.layers.1.mlp.experts.0.up_proj.weight", _t())],
        [("model.layers.0.mlp.experts.0.down_proj.weight", _t())],
        [("model.layers.0.mlp.experts.1.down_proj.weight", _t())],
        [("model.layers.0.mlp.experts.2.down_proj.weight", _t())],
    ]
    grouped = [[n for n, _ in g] for g in _group_local_expert_units(iter(units), max_bytes=24)]
    assert grouped == [
        ["model.layers.0.self_attn.q_proj.weight"],
        ["model.layers.0.mlp.experts.0.gate_proj.weight", "model.layers.0.mlp.experts.0.up_proj.weight"],
        ["model.layers.0.mlp.experts.1.gate_proj.weight", "model.layers.0.mlp.experts.1.up_proj.weight"],
        ["model.layers.1.mlp.experts.0.gate_proj.weight", "model.layers.1.mlp.experts.0.up_proj.weight"],
        ["model.layers.0.mlp.experts.0.down_proj.weight", "model.layers.0.mlp.experts.1.down_proj.weight"],
        ["model.layers.0.mlp.experts.2.down_proj.weight"],
    ]
    full_layers = list(_group_local_expert_units(iter(units), max_bytes=64))
    assert [len(g) for g in full_layers] == [1, 4, 2, 3]
    packed_buckets = [[n for n, _ in b] for b in pack_units_by_size(full_layers, max_bytes=64)]
    assert [len(b) for b in packed_buckets] == [7, 3]


def test_each_send_posts_its_own_names_under_a_fresh_tag(membership, receiver_contract):
    """Ranks hold different experts, so each posts its own names, keyed by the tag of its send."""
    tpu_shared_slice.send(torch.zeros(2048, dtype=torch.int16), 5, names=["a", "b"])
    tpu_shared_slice.send(torch.zeros(2048, dtype=torch.int16), 5, names=["c"])
    tpu_shared_slice.send(torch.zeros(2048, dtype=torch.int16), 7, names=["d"])
    # each engine rank numbers its own receives, so tags count per destination
    assert [(dst, tag) for _, dst, tag in membership.backend.sends] == [(5, 1), (5, 2), (7, 1)]
    assert membership.store.values == {
        receiver_contract.bucket_names_key(1, 5, 1): json.dumps(["a", "b"]),
        receiver_contract.bucket_names_key(1, 5, 2): json.dumps(["c"]),
        receiver_contract.bucket_names_key(1, 7, 1): json.dumps(["d"]),
    }


def _no_gloo():
    """One trainer rank in the test: the all-reduce of the load flag leaves it as is."""
    return (
        patch("miles.backends.training_utils.weight_update.protocols.ici.get_gloo_group", return_value=None),
        patch("torch.distributed.all_reduce"),
    )


def test_trainer_rank_i_sends_to_engine_tp_rank_i(membership):
    engine = _Engine()
    protocol = _connected_protocol(engine, rank=1)
    assert [name for name, _ in engine.calls] == []  # only rank 0 talks to the engine
    bucket = [("model.layers.0.mlp.experts.4.down_proj.weight", torch.randn(3, 5, dtype=torch.bfloat16))]
    gloo, all_reduce = _no_gloo()
    with patch("torch.distributed.get_rank", return_value=1), gloo, all_reduce:
        protocol.send_bucket(bucket)
    [(packed, dst, _)] = membership.backend.sends
    assert dst == 5  # the engine's TP ranks follow the trainer's 4 in the slice
    [got] = _unpack(packed, [torch.bfloat16], [torch.Size([3, 5])])
    assert torch.equal(got, bucket[0][1])


def test_rank_0_opens_the_group_and_posts_each_bucket(membership, receiver_contract):
    engine = _Engine()
    protocol = _connected_protocol(engine, rank=0)
    gloo, all_reduce = _no_gloo()
    with patch("torch.distributed.get_rank", return_value=0), gloo, all_reduce:
        protocol.send_bucket([("lm_head.weight", torch.zeros(2, 3, dtype=torch.bfloat16))])
    [(init, init_kwargs), (update, update_kwargs)] = engine.calls
    assert (init, init_kwargs["backend"], init_kwargs["world_size"]) == (
        "init_weights_update_group",
        receiver_contract.BACKEND_NAME,
        8,
    )
    assert (update, update_kwargs["names"], update_kwargs["group_name"]) == (
        "update_weights_from_distributed",
        ["lm_head.weight"],
        "miles-ici",
    )


def test_an_fp8_trainer_refuses_a_bf16_engine(membership):
    """An FP8 trainer must not sample from a BF16 engine, whose forward differs from the one it trains."""
    with pytest.raises(ValueError, match="serves --quantization None"):
        _connected_protocol(_Engine(), rank=0, titan_fp8_recipe="rowwise")
    _connected_protocol(_Engine(quantization="fp8"), rank=0, titan_fp8_recipe="rowwise")
    _connected_protocol(_Engine(quantization="fp8"), rank=0)


def test_engines_that_overflow_the_slice_are_rejected():
    with pytest.raises(ValueError, match="engines right after"):
        _connected_protocol(_Engine(), rank=0, engine_gpu_counts=(4, 2))


@pytest.mark.parametrize(
    "trainer_size, engine_gpu_counts, expected",
    [
        # one engine as large as the trainer: rank i -> TP rank i
        (4, (4,), {0: [4], 1: [5], 2: [6], 3: [7]}),
        # a 2-rank trainer feeding a TP4 engine: each rank feeds two engine ranks
        (2, (4,), {0: [2, 4], 1: [3, 5]}),
        # a 4-rank trainer feeding one TP2 engine: ranks 2-3 send nothing
        (4, (2,), {0: [4], 1: [5], 2: [], 3: []}),
        # data-parallel rollout: four TP1 engines behind a 2-rank trainer
        (2, (1, 1, 1, 1), {0: [2, 4], 1: [3, 5]}),
    ],
)
def test_each_engine_rank_gets_one_sender_spread_over_the_trainer(
    membership, receiver_contract, trainer_size, engine_gpu_counts, expected
):
    shared = tpu_shared_slice.SharedSlice(0, trainer_size + sum(engine_gpu_counts), "localhost", 29600)
    for rank, dst_slice_ranks in expected.items():
        protocol = _connected_protocol(
            _Engine(), rank=rank, shared=shared, trainer_size=trainer_size, engine_gpu_counts=engine_gpu_counts
        )
        assert protocol._dst_slice_ranks == dst_slice_ranks
    # rank 0 posted every engine rank's sender, and each is the rank that sends to it
    posted = {
        dst: int(membership.store.values[receiver_contract.source_rank_key(dst)])
        for dst in range(trainer_size, shared.size)
    }
    assert posted == {dst: src for src, dsts in expected.items() for dst in dsts}


def test_one_rank_sends_each_bucket_to_all_its_engine_ranks(membership):
    shared = tpu_shared_slice.SharedSlice(0, 6, "localhost", 29600)
    protocol = _connected_protocol(_Engine(), rank=1, shared=shared, trainer_size=2, engine_gpu_counts=(4,))
    bucket = [("lm_head.weight", torch.randn(2, 3, dtype=torch.bfloat16))]
    gloo, all_reduce = _no_gloo()
    with patch("torch.distributed.get_rank", return_value=1), gloo, all_reduce:
        protocol.send_bucket(bucket)
        protocol.send_bucket(bucket)
    assert [(dst, tag) for _, dst, tag in membership.backend.sends] == [(3, 1), (5, 1), (3, 2), (5, 2)]


def test_a_rank_with_no_engine_rank_packs_nothing(membership):
    """Ranks 2-3 of a 4-rank trainer feeding a TP2 engine have nothing to send; rank 0 packs to vet the dtypes."""
    shared = tpu_shared_slice.SharedSlice(0, 6, "localhost", 29600)
    bucket = [("lm_head.weight", torch.randn(2, 3, dtype=torch.bfloat16))]
    gloo, all_reduce = _no_gloo()
    for rank, packs in [(0, 1), (2, 0)]:
        protocol = _connected_protocol(_Engine(), rank=rank, shared=shared, engine_gpu_counts=(2,))
        with (
            patch("torch.distributed.get_rank", return_value=rank),
            patch.object(tpu_shared_slice, "pack", wraps=tpu_shared_slice.pack) as pack,
            gloo,
            all_reduce,
        ):
            protocol.send_bucket(bucket)
        assert pack.call_count == packs


def test_a_moe_engine_not_as_large_as_the_trainer_is_refused(membership):
    """Each trainer rank sends only its own experts, so a smaller or larger engine would keep stale ones."""
    shared = tpu_shared_slice.SharedSlice(0, 12, "localhost", 29600)
    with pytest.raises(ValueError, match="every engine to have 4 devices"):
        _connected_protocol(_Engine(), rank=0, shared=shared, engine_gpu_counts=(4, 2), sglang_ep_size=4)
    _connected_protocol(_Engine(), rank=0, shared=shared, engine_gpu_counts=(4, 4), sglang_ep_size=4)


@pytest.mark.parametrize(
    "engine_gpu_counts, engine_gpu_offsets, accepted",
    [
        # HSDP 2 x 4 behind two EP4 engines: shard s of replica j feeds EP rank s of engine j
        ((4, 4), (0, 4), True),
        # a third engine fans out from replica 0, which holds the same experts in the same order
        ((4, 4, 4), (0, 4, 8), True),
        # one engine as large as the trainer would get each EP rank's experts from a 4-way split of 8
        ((8,), (0,), False),
        # an engine off the shard-group boundary pairs EP rank s with shard s + 2
        ((4,), (2,), False),
    ],
)
def test_a_moe_engine_under_hsdp_is_one_shard_group(membership, engine_gpu_counts, engine_gpu_offsets, accepted):
    """Under HSDP each replica's shard group holds every expert once, so an engine of the shard group's size, starting
    on a multiple of it, gets shard s's experts at EP rank s; anything else would keep experts stale."""
    shared = tpu_shared_slice.SharedSlice(0, 20, "localhost", 29600)
    connect = dict(
        rank=0,
        shared=shared,
        trainer_size=8,
        engine_gpu_counts=engine_gpu_counts,
        engine_gpu_offsets=engine_gpu_offsets,
        sglang_ep_size=4,
        dp_replicate_size=2,
    )
    if accepted:
        _connected_protocol(_Engine(), **connect)
        return
    with pytest.raises(ValueError, match="needs every engine to have 4 devices"):
        _connected_protocol(_Engine(), **connect)


def test_an_errored_engine_leaves_the_live_engines_on_their_slice_ranks(membership, receiver_contract):
    """Four TP1 engines behind a 2-rank trainer lose the one at slice rank 3; the rest keep their senders."""
    shared = tpu_shared_slice.SharedSlice(0, 6, "localhost", 29600)
    live = dict(trainer_size=2, engine_gpu_counts=(1, 1, 1), engine_gpu_offsets=(0, 2, 3))
    assert _connected_protocol(_Engine(), rank=0, shared=shared, **live)._dst_slice_ranks == [2, 4]
    assert _connected_protocol(_Engine(), rank=1, shared=shared, **live)._dst_slice_ranks == [5]
    assert receiver_contract.source_rank_key(3) not in membership.store.values


def test_slice_ranks_past_the_engines_receive_nothing(membership):
    """An OPD teacher can join the slice after the engines; nobody sends to it."""
    shared = tpu_shared_slice.SharedSlice(0, 8, "localhost", 29600)
    for rank in range(2):
        protocol = _connected_protocol(_Engine(), rank=rank, shared=shared, trainer_size=2, engine_gpu_counts=(4,))
        assert max(protocol._dst_slice_ranks) < 6


def test_a_trainer_not_at_slice_rank_0_is_rejected():
    """The engines find the store at slice rank 0, so the trainer must hold it."""
    shifted = tpu_shared_slice.SharedSlice(rank_offset=4, size=12, store_host="localhost", store_port=29600)
    with pytest.raises(ValueError, match="slice rank offset 4"):
        _connected_protocol(_Engine(), rank=0, shared=shifted)


def test_reconnecting_restarts_the_tags(membership):
    """The engine numbers its receives from 1 for every weight-update group it opens."""
    membership.next_tags[5] = 7
    _connected_protocol(_Engine(), rank=1)
    tpu_shared_slice.send(torch.zeros(2048, dtype=torch.int16), 5, names=["a"])
    assert [tag for _, _, tag in membership.backend.sends] == [1]


class _FailingEngine(_Engine):
    async def update_weights_from_distributed(self, **kwargs) -> dict:
        return {"success": False, "message": "refused"}


def test_an_engine_failure_on_rank_0_stops_every_rank(membership):
    """Ranks 1-3 learn it through the load flag's all-reduce instead of blocking in the next bucket's send."""
    bucket = [("lm_head.weight", torch.zeros(2, 3, dtype=torch.bfloat16))]

    def other_rank_failed(flag, **kwargs):
        if membership.backend.sends:
            flag[0] = 0

    rank_1 = _connected_protocol(_Engine(), rank=1)
    with (
        patch("torch.distributed.get_rank", return_value=1),
        patch("miles.backends.training_utils.weight_update.protocols.ici.get_gloo_group", return_value=None),
        patch("torch.distributed.all_reduce", side_effect=other_rank_failed),
        pytest.raises(RuntimeError, match="see trainer rank 0"),
    ):
        rank_1.send_bucket(bucket)

    rank_0 = _connected_protocol(_FailingEngine(), rank=0)
    gloo, all_reduce = _no_gloo()
    with patch("torch.distributed.get_rank", return_value=0), gloo, all_reduce as reduced, pytest.raises(RuntimeError):
        rank_0.send_bucket(bucket)
    [(flag,), _] = reduced.call_args
    assert flag.tolist() == [0, 1]


def test_ici_pipeline_prepares_one_bucket_ahead_and_drains_before_finalize(membership):
    engine = _Engine()
    protocol = _connected_protocol(engine, rank=0)
    bucket = [("head.weight", torch.ones(2, 3, dtype=torch.bfloat16))]
    gloo, all_reduce = _no_gloo()
    with patch("torch.distributed.get_rank", return_value=0), gloo, all_reduce as reduced:
        assert protocol.begin_sync(1, iter_buckets=None)
        protocol.send_bucket(bucket)
        reduced.assert_called_once()  # first pack, no engine result yet
        protocol.send_bucket(bucket)
        assert reduced.call_count == 2
        protocol.after_base_weights()
        assert reduced.call_count == 3
        assert protocol.begin_sync(2, iter_buckets=None)
        protocol.after_base_weights()
        assert reduced.call_count == 3


@pytest.mark.parametrize("last_bucket", [False, True])
def test_ici_pipeline_checks_failed_load_before_sending_more_or_finishing(membership, last_bucket):
    engine = _FailingEngine()
    protocol = _connected_protocol(engine, rank=0)
    bucket = [("head.weight", torch.ones(2, 3, dtype=torch.bfloat16))]
    gloo, all_reduce = _no_gloo()
    with patch("torch.distributed.get_rank", return_value=0), gloo, all_reduce as reduced:
        protocol.begin_sync(1, iter_buckets=None)
        protocol.send_bucket(bucket)
        with pytest.raises(RuntimeError):
            if last_bucket:
                protocol.after_base_weights()
            else:
                protocol.send_bucket(bucket)
        assert len(membership.backend.sends) == 1
        assert reduced.call_count == 2


def test_ici_pipeline_drains_the_previous_load_if_packing_fails(membership):
    protocol = _connected_protocol(_Engine(), rank=0)
    bucket = [("head.weight", torch.ones(2, 3, dtype=torch.bfloat16))]
    gloo, all_reduce = _no_gloo()
    with patch("torch.distributed.get_rank", return_value=0), gloo, all_reduce as reduced:
        protocol.begin_sync(1, iter_buckets=None)
        protocol.send_bucket(bucket)
        with pytest.raises(RuntimeError, match="Previous ICI bucket"):
            protocol.begin_sync(2, iter_buckets=None)
        with patch.object(tpu_shared_slice, "pack", side_effect=ValueError("bad dtype")):
            with pytest.raises(ValueError, match="bad dtype"):
                protocol.send_bucket(bucket)
        assert len(membership.backend.sends) == 1
        assert reduced.call_args.args[0].tolist() == [1, 0]
        assert protocol.begin_sync(2, iter_buckets=None)
        protocol.after_base_weights()


@pytest.mark.parametrize("sent", [0, 1])
def test_ici_pipeline_stops_before_posting_a_receive_if_a_peer_cannot_pack(membership, sent):
    engine = _Engine()
    protocol = _connected_protocol(engine, rank=0)
    bucket = [("head.weight", torch.ones(2, 3, dtype=torch.bfloat16))]
    gloo, all_reduce = _no_gloo()
    with patch("torch.distributed.get_rank", return_value=0), gloo, all_reduce as reduced:
        protocol.begin_sync(1, iter_buckets=None)
        if sent:
            protocol.send_bucket(bucket)
        reduced.side_effect = lambda status, **kwargs: status[1].zero_()
        with pytest.raises(RuntimeError, match="another trainer rank failed to pack"):
            protocol.send_bucket(bucket)
        assert len(membership.backend.sends) == sent
        assert sum(method == "update_weights_from_distributed" for method, _ in engine.calls) == sent
        assert protocol.begin_sync(2, iter_buckets=None)
