"""Rank-local export from a trainer whose FSDP shards routed experts by matrix rows (row_regroup.py).

8 gloo ranks, mesh (edp_shard=4, ep=2), 4 experts: the layout torchtitan makes when ranks outnumber experts. Every
rank yields one whole expert or none under the grouped HF names and records ``(num_experts, expert or None)`` in the
iterator's ``regrouped_expert_blocks``; across the ranks every expert goes out exactly once. The single-process tests
hold the refusals: a protocol that does not accept regrouped experts, a mixed split, a per-rank-split adapter, and
row layouts the regroup cannot read."""

import functools
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from tests.ci.ci_register import register_cpu_ci
from tests.fast.dist_utils import init_gloo, run_multiprocess
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.testing._internal.distributed.fake_pg import FakeStore

from miles.backends.torchtitan_utils import hf_weight_iterator, row_regroup
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement

register_cpu_ci(est_time=60, suite="stage-b-cpu", labels=["torchtitan", "weight-update"])

E, F, D, LAYERS, WORLD = 4, 8, 4, 2, 8
PREFIX = "model.language_model"


class _Adapter:
    """The Qwen3.5 adapter's expert conversion: w13 [E, 2, F, D] -> gate_up_proj [E, 2F, D]; w2 unchanged."""

    from_hf_map: dict = {}

    def to_hf(self, state):
        out = {}
        for key, value in state.items():
            layer = key.split(".")[1]
            if key.endswith("routed_experts.w13.weight"):
                out[f"{PREFIX}.layers.{layer}.mlp.experts.gate_up_proj"] = value.flatten(1, 2)
            elif key.endswith("routed_experts.w2.weight"):
                out[f"{PREFIX}.layers.{layer}.mlp.experts.down_proj"] = value
            else:
                out[key] = value
        return out


class _SplittingAdapter(_Adapter):
    """DeepSeek-V3 style: converts the grouped weight into per-expert HF keys, which differ per rank."""

    from_hf_map = {"model.layers.{}.mlp.experts.{}.w1_EFD": "layers.{}.feed_forward.routed_experts.w13.weight"}


def _truth() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    state = {}
    for layer in range(LAYERS):
        state[f"layers.{layer}.feed_forward.routed_experts.w13.weight"] = torch.randn(
            E, 2, F, D, generator=generator
        ).to(torch.bfloat16)
        state[f"layers.{layer}.feed_forward.routed_experts.w2.weight"] = torch.randn(E, D, F, generator=generator).to(
            torch.bfloat16
        )
    return state


def _row_sharded(mesh, state: dict[str, torch.Tensor]) -> dict[str, DTensor]:
    """torchtitan's layout when edp_shard x ep > E: EP splits the experts, edp_shard splits every expert's rows."""
    return {k: distribute_tensor(v, mesh, [Shard(v.ndim - 2), Shard(0)]) for k, v in state.items()}


def _fake_trainer(state: dict[str, torch.Tensor], adapter=None):
    class _Part(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._p = torch.nn.Parameter(torch.zeros(1))

        def state_dict(self, *args, **kwargs):
            return dict(state)

    return SimpleNamespace(
        # enable_cpu_offload=True keeps hf_weights from moving the parts to the device, which has no accelerator here
        config=SimpleNamespace(training=SimpleNamespace(enable_cpu_offload=True)),
        model_parts=[_Part()],
        parallelism=SimpleNamespace(get_optional_mesh=lambda axis: None),
        engine=SimpleNamespace(state_dict_adapter=adapter or _Adapter()),
    )


def _worker(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    try:
        hf_weight_iterator.current_platform = SimpleNamespace(current_device=lambda: torch.device("cpu"))
        mesh = init_device_mesh("cpu", (4, 2), mesh_dim_names=("edp_shard", "ep"))
        truth = _truth()
        state = _row_sharded(mesh, truth)
        for key, value in state.items():  # the layout under test: a rank holds E/2 experts x 1/4 of their rows
            assert value.to_local().shape[0] == E // 2
            assert value.to_local().shape[value.ndim - 2] == truth[key].shape[value.ndim - 2] // 4
        blocks: dict[str, tuple[int, int | None]] = {}
        exported = dict(
            hf_weight_iterator.hf_weights(_fake_trainer(state), gather_fsdp=False, regrouped_expert_blocks=blocks)
        )
        hf_truth = _Adapter().to_hf(truth)
        assert sorted(exported) == sorted(hf_truth)
        group_rank, ep_rank = mesh.get_local_rank(0), mesh.get_local_rank(1)
        expert = ep_rank * (E // 2) + group_rank if group_rank < E // 2 else None
        assert blocks == {name: (E, expert) for name in hf_truth}, (rank, blocks)
        for name, tensor in exported.items():
            assert not isinstance(tensor, DTensor)
            if expert is None:
                assert tuple(tensor.shape) == (0, *hf_truth[name].shape[1:]), (rank, name, tensor.shape)
            else:
                assert torch.equal(tensor, hf_truth[name][expert : expert + 1]), (rank, name)
        everyone: list = [None] * world_size
        dist.all_gather_object(everyone, blocks)
        for name in hf_truth:
            owned = sorted(other[name][1] for other in everyone if other[name][1] is not None)
            assert owned == list(range(E)), f"{name}: experts {owned} went out, each must go out exactly once"
    finally:
        dist.destroy_process_group()


def test_every_expert_goes_out_whole_exactly_once_with_its_block():
    run_multiprocess(functools.partial(_worker), world_size=WORLD)


@pytest.fixture
def rank_1_of_8(monkeypatch):
    monkeypatch.setattr(
        hf_weight_iterator, "current_platform", SimpleNamespace(current_device=lambda: torch.device("cpu"))
    )
    dist.init_process_group("fake", rank=1, world_size=8, store=FakeStore())
    try:
        yield init_device_mesh("cpu", (4, 2), mesh_dim_names=("edp_shard", "ep"))
    finally:
        dist.destroy_process_group()


def test_a_protocol_that_does_not_accept_regrouped_experts_is_refused(rank_1_of_8):
    """Without the blocks mapping the protocol would read a rank's whole expert as a replicated tensor."""
    state = _row_sharded(rank_1_of_8, _truth())
    with pytest.raises(NotImplementedError, match="accepts_regrouped_experts"):
        list(hf_weight_iterator.hf_weights(_fake_trainer(state), gather_fsdp=False, regrouped_expert_blocks=None))


def test_a_mix_of_row_sharded_and_whole_experts_is_refused(rank_1_of_8):
    truth = _truth()
    state = _row_sharded(rank_1_of_8, truth)
    whole_key = "layers.1.feed_forward.routed_experts.w2.weight"
    state[whole_key] = distribute_tensor(truth[whole_key], rank_1_of_8, [Replicate(), Shard(0)])
    with pytest.raises(NotImplementedError, match="is not row-sharded while other expert weights are"):
        list(hf_weight_iterator.hf_weights(_fake_trainer(state), gather_fsdp=False, regrouped_expert_blocks={}))


def test_a_per_rank_split_adapter_is_refused(rank_1_of_8):
    """An adapter that names experts by the rank's split cannot name the one expert the regroup keeps."""
    state = _row_sharded(rank_1_of_8, _truth())
    with pytest.raises(NotImplementedError, match="splits routed experts per rank"):
        list(
            hf_weight_iterator.hf_weights(
                _fake_trainer(state, _SplittingAdapter()), gather_fsdp=False, regrouped_expert_blocks={}
            )
        )


def test_row_layouts_the_regroup_cannot_read_are_refused(rank_1_of_8):
    w2 = torch.zeros(E, D, F, dtype=torch.bfloat16)
    # rows split along both mesh axes: no expert axis to keep one expert from
    with pytest.raises(NotImplementedError, match="expected exactly one"):
        row_regroup.whole_experts(distribute_tensor(w2, rank_1_of_8, [Shard(1), Shard(1)]))
    # replicated over a size-4 axis next to the row axis: which rank of the replicas keeps an expert is undefined
    with pytest.raises(NotImplementedError, match="only whole-expert Shard\\(0\\) axes"):
        row_regroup.whole_experts(distribute_tensor(w2, rank_1_of_8, [Replicate(), Shard(1)]))
    # more experts per group than ranks in it: torchtitan would have sharded dim 0 instead
    many = torch.zeros(16, D, F, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="torchtitan shards rows only when"):
        row_regroup.whole_experts(distribute_tensor(many, rank_1_of_8, [Shard(1), Shard(0)]))
    # whole experts are not row-sharded, nor is a plain tensor
    assert not row_regroup.is_row_sharded(distribute_tensor(w2, rank_1_of_8, [Replicate(), Shard(0)]))
    assert not row_regroup.is_row_sharded(w2)


def test_the_iterator_clears_its_blocks_in_place_when_the_base_weights_start(rank_1_of_8, tmp_path):
    """The protocol keeps the reference it took in iteration_options, so the mapping is emptied, never rebound; a
    protocol that does not accept regrouped experts gets a refusal rather than the mapping."""
    truth = _truth()
    state = {k: distribute_tensor(v, rank_1_of_8, [Replicate(), Shard(0)]) for k, v in truth.items()}
    iterator = hf_weight_iterator.TitanHfWeightIterator.__new__(hf_weight_iterator.TitanHfWeightIterator)
    iterator.args = Namespace(hf_checkpoint=str(tmp_path), update_weight_buffer_size=1 << 30)
    iterator.model = _fake_trainer(state)
    iterator.placement = WeightUpdatePlacement(gather_pp=False, gather_ep=False, gather_fsdp=False)
    iterator.model_name = "qwen3_5"
    iterator._q_lora_rank = None
    iterator._engine_dtypes = {}
    iterator._owned_towers = None
    iterator.yields_rank_local_experts = False
    iterator.accepts_regrouped_experts = True
    blocks = iterator.regrouped_expert_blocks = {"stale": (1, 0)}
    with patch.object(hf_weight_iterator, "has_checkpoint_towers", return_value=False):
        names = [name for bucket in iterator.iter_hf_weights(None) for name, _ in bucket]
    assert sorted(names) == sorted(_Adapter().to_hf(truth))
    assert iterator.regrouped_expert_blocks is blocks and blocks == {}

    iterator.model = _fake_trainer(_row_sharded(rank_1_of_8, truth))
    iterator.accepts_regrouped_experts = False
    with patch.object(hf_weight_iterator, "has_checkpoint_towers", return_value=False):
        with pytest.raises(NotImplementedError, match="accepts_regrouped_experts"):
            list(iterator.iter_hf_weights(None))
