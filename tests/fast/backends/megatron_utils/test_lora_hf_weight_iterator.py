"""Unit tests for the megatron hf-weight-iterator factory: mode routing and
placement resolution against each implementation's forced placement."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["lora", "weight-update"])


from argparse import Namespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
from tests.fast.dist_utils import init_gloo, run_multiprocess

from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement


class TestHfWeightIteratorFactory:
    def _make_args(self, mode="bridge"):
        return Namespace(
            megatron_to_hf_mode=mode,
            hf_checkpoint="/fake/path",
            update_weight_buffer_size=1,
        )

    def _create(self, mode, required_placement=None):
        from miles.backends.megatron_utils.update_weight import hf_weight_iterator_direct
        from miles.backends.megatron_utils.update_weight.hf_weight_iterator import get_hf_weight_iterator

        if required_placement is None:
            required_placement = WeightUpdatePlacement(gather_pp=True)
        # the direct iterator's build reads the expert-TP and PP sizes
        with patch.object(
            hf_weight_iterator_direct,
            "get_parallel_state",
            return_value=Namespace(etp=Namespace(size=1), pp=Namespace(size=1)),
        ):
            return get_hf_weight_iterator(
                self._make_args(mode),
                [MagicMock()],
                required_placement=required_placement,
                model_name="qwen",
                quantization_config=None,
            )

    def test_bridge_mode_creates_bridge_iterator(self):
        from miles.backends.megatron_utils.update_weight.hf_weight_iterator_bridge import HfWeightIteratorBridge

        with patch.object(HfWeightIteratorBridge, "__init__", return_value=None):
            iterator = self._create("bridge")
            assert isinstance(iterator, HfWeightIteratorBridge)

    def test_raw_mode_creates_direct_iterator(self):
        from miles.backends.megatron_utils.update_weight.hf_weight_iterator_direct import HfWeightIteratorDirect

        with patch.object(HfWeightIteratorDirect, "__init__", return_value=None):
            iterator = self._create("raw")
            assert isinstance(iterator, HfWeightIteratorDirect)

    def test_dsv4_bridge_uses_canonical_atomic_groups(self):
        from miles.backends.megatron_utils.update_weight.hf_weight_iterator_bridge import HfWeightIteratorBridge

        iterator = object.__new__(HfWeightIteratorBridge)
        iterator.model_name = "deepseekv4"
        iterator.placement = WeightUpdatePlacement(gather_pp=True)
        iterator.args = Namespace(backend=Namespace(q_lora_rank=None))

        groups = {group.key: group.suffixes for group in iterator._hf_atomic_update_groups()}
        assert groups["wqkv_a"] == (".self_attn.wq_a.weight", ".self_attn.wkv.weight")
        assert groups["compressor_wkv_gate"] == (
            ".self_attn.compressor.wkv.weight",
            ".self_attn.compressor.wgate.weight",
        )

    def test_invalid_mode_raises(self):
        with pytest.raises(KeyError):
            self._create("invalid_mode")

    def test_forced_placement_resolves_by_implementation(self):
        """Bridge forces a full gather; the direct iterator can keep PP local,
        so resolution joins the requirement with each implementation's floor."""
        from miles.backends.megatron_utils.update_weight.hf_weight_iterator_bridge import HfWeightIteratorBridge
        from miles.backends.megatron_utils.update_weight.hf_weight_iterator_direct import HfWeightIteratorDirect

        full = WeightUpdatePlacement(gather_pp=True)
        keep_pp = WeightUpdatePlacement(gather_pp=False)
        assert HfWeightIteratorBridge.forced_placement == full
        assert HfWeightIteratorDirect.forced_placement == WeightUpdatePlacement(
            gather_pp=False, gather_ep=False, spread_across_replicas=True
        )

        captured = {}

        def _capture_init(
            self, args, model, *, placement, model_name, quantization_config, yields_rank_local_experts=False
        ):
            captured["placement"] = placement

        with patch.object(HfWeightIteratorBridge, "__init__", _capture_init):
            self._create("bridge", required_placement=keep_pp)
        assert captured["placement"] == full

        with patch.object(HfWeightIteratorDirect, "__init__", _capture_init):
            self._create("raw", required_placement=keep_pp)
        assert captured["placement"] == keep_pp


class TestPpLocalAdapterUnits:
    def _iter_stage(self, stage_tensors, peer_counts):
        from miles.backends.megatron_utils.update_weight import hf_weight_iterator as module

        class _Stage(module.MegatronHfWeightIteratorBase):
            def _iter_hf_param_units(self, weights, *, materialize):
                yield from ()

            def _iter_pp_local_lora(self, adapter):
                return [list(stage_tensors)]

        iterator = object.__new__(_Stage)
        iterator.placement = WeightUpdatePlacement(gather_pp=False)

        def _all_reduce(counts_tensor, group):
            counts_tensor += torch.tensor(peer_counts)

        pp = Namespace(size=2, group=None)
        with (
            patch.object(module, "get_parallel_state", return_value=Namespace(pp=pp)),
            patch.object(module.dist, "all_reduce", _all_reduce),
            patch.object(module.torch.cuda, "current_device", return_value="cpu"),
        ):
            return list(iterator._iter_hf_adapter_units(None, materialize=True))

    def test_a_stage_without_adapted_layers_sends_nothing(self):
        assert self._iter_stage([], peer_counts=[2, 2]) == []

    def test_an_adapter_empty_on_every_stage_raises(self):
        with pytest.raises(RuntimeError, match="zero tensors"):
            self._iter_stage([], peer_counts=[0, 0])

    def test_bridge_export_does_not_repeat_pp_gather(self):
        """Bridge's export_adapter_weights already broadcasts across PP; re-running _stream_pp_full_adapter would duplicate."""
        from miles.backends.megatron_utils.update_weight import hf_weight_iterator as module
        from miles.backends.megatron_utils.update_weight.hf_weight_iterator_bridge import HfWeightIteratorBridge

        iterator = object.__new__(HfWeightIteratorBridge)
        iterator.placement = WeightUpdatePlacement(gather_pp=True)
        tensors = [("model.layers.0.self_attn.q_proj.lora_A.weight", torch.ones(2, 4))]

        def _fail_stream(*_args, **_kwargs):
            raise AssertionError("Bridge export must not re-stream over PP")

        pp = Namespace(size=2, rank=0, group=None)
        with (
            patch.object(iterator, "_iter_pp_local_lora", return_value=[tensors]),
            patch.object(module, "_stream_pp_full_adapter", _fail_stream),
            patch.object(module, "get_parallel_state", return_value=Namespace(pp=pp)),
        ):
            out = list(iterator.iter_adapter_tensors(None, materialize=True))
        assert [name for name, _ in out] == ["model.layers.0.self_attn.q_proj.lora_A.weight"]

    def test_iter_adapter_tensors_streams_lazily(self):
        """Checkpoint export moves each yielded tensor to CPU before the next chunk is produced."""
        from miles.backends.megatron_utils.update_weight import hf_weight_iterator as module

        produced = []

        class _Streaming(module.MegatronHfWeightIteratorBase):
            def _iter_hf_param_units(self, weights, *, materialize):
                yield from ()

            def _iter_pp_local_lora(self, adapter):
                for idx in range(2):
                    produced.append(idx)
                    yield [(f"model.layers.{idx}.mlp.down_proj.lora_A.weight", torch.zeros(2, 4))]

        iterator = object.__new__(_Streaming)
        iterator.placement = WeightUpdatePlacement(gather_pp=False)
        pp = Namespace(size=1, rank=0, group=None)
        with patch.object(module, "get_parallel_state", return_value=Namespace(pp=pp)):
            stream = iterator.iter_adapter_tensors(None, materialize=True)
            first_name, _ = next(stream)
            assert first_name == "model.layers.0.mlp.down_proj.lora_A.weight"
            assert produced == [0]
            rest = list(stream)
            assert [name for name, _ in rest] == ["model.layers.1.mlp.down_proj.lora_A.weight"]
            assert produced == [0, 1]

    def test_bridge_iter_adapter_tensors_streams_lazily_and_drains_non_writer(self):
        """Real HfWeightIteratorBridge streams tensors lazily and joins collectives when materialize=False."""
        from miles.backends.megatron_utils.update_weight import hf_weight_iterator as module
        from miles.backends.megatron_utils.update_weight.hf_weight_iterator_bridge import HfWeightIteratorBridge

        produced = []

        def _fake_iter_current_adapter():
            for idx in range(3):
                produced.append(idx)
                yield (f"model.layers.{idx}.self_attn.q_proj.lora_A.weight", torch.ones(2, 4))

        iterator = object.__new__(HfWeightIteratorBridge)
        iterator.placement = WeightUpdatePlacement(gather_pp=True)
        pp = Namespace(size=2, rank=0, group=None)
        with (
            patch.object(iterator, "iter_current_adapter", side_effect=_fake_iter_current_adapter),
            patch.object(module, "get_parallel_state", return_value=Namespace(pp=pp)),
        ):
            stream = iterator.iter_adapter_tensors(None, materialize=True)
            first_name, _ = next(stream)
            assert first_name == "model.layers.0.self_attn.q_proj.lora_A.weight"
            assert produced == [0]
            assert len(list(stream)) == 2
            assert produced == [0, 1, 2]

        produced.clear()
        with (
            patch.object(iterator, "iter_current_adapter", side_effect=_fake_iter_current_adapter),
            patch.object(module, "get_parallel_state", return_value=Namespace(pp=pp)),
        ):
            assert list(iterator.iter_adapter_tensors(None, materialize=False)) == []
            assert produced == [0, 1, 2]

    def test_stream_pp_full_adapter_broadcasts_chunks_across_pp_ranks(self):
        """Real 2-rank PP streaming broadcasts mixed-dtype chunks lazily and handles empty stages."""
        run_multiprocess(_stream_pp_adapter_worker, world_size=2)


def _stream_pp_adapter_worker(rank: int, world_size: int, port: int) -> None:
    from miles.backends.megatron_utils.update_weight import hf_weight_iterator as module

    init_gloo(rank, world_size, port=port)
    try:
        stage0_chunks = [
            [
                ("model.layers.0.self_attn.q_proj.lora_A.weight", torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)),
                ("model.layers.0.mlp.experts.lora_B.weight", torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)),
            ],
            [
                (
                    "model.layers.0.self_attn.q_proj.lora_B.weight",
                    torch.arange(6, dtype=torch.bfloat16).reshape(3, 2) - 2,
                ),
            ],
        ]
        stage1_chunks = [
            [
                (
                    "model.layers.1.self_attn.v_proj.lora_A.weight",
                    torch.arange(10, dtype=torch.bfloat16).reshape(2, 5) + 1,
                ),
            ],
        ]
        expected_full = [item for chunk in (*stage0_chunks, *stage1_chunks) for item in chunk]

        produced: list[int] = []

        class _PpStreaming(module.MegatronHfWeightIteratorBase):
            def __init__(self, my_chunks):
                self.placement = WeightUpdatePlacement(gather_pp=True)
                self._my_chunks = my_chunks

            def _iter_hf_param_units(self, weights, *, materialize):
                yield from ()

            def _iter_pp_local_lora(self, adapter):
                for idx, chunk in enumerate(self._my_chunks):
                    produced.append(idx)
                    yield chunk

        pp = Namespace(size=world_size, rank=rank, group=dist.group.WORLD)
        iterator = _PpStreaming(stage0_chunks if rank == 0 else stage1_chunks)
        with (
            patch.object(module, "get_parallel_state", return_value=Namespace(pp=pp)),
            patch.object(module.torch.cuda, "current_device", return_value="cpu"),
        ):
            if rank == 0:
                stream = iterator.iter_adapter_tensors(None, materialize=True)
                first = next(stream)
                assert first[0] == expected_full[0][0]
                assert produced == [0]
                second = next(stream)
                assert second[0] == expected_full[1][0]
                assert produced == [0]
                received = [first, second, *list(stream)]
                assert produced == [0, 1]
                assert [name for name, _ in received] == [name for name, _ in expected_full]
                for (_, got), (_, want) in zip(received, expected_full, strict=True):
                    assert got.dtype == want.dtype
                    assert got.shape == want.shape
                    assert torch.equal(got, want)
            else:
                assert list(iterator.iter_adapter_tensors(None, materialize=False)) == []
                assert produced == [0]

        # Empty stage 0 with non-empty stage 1 must still stream cleanly to rank 0.
        produced.clear()
        iterator_empty_s0 = _PpStreaming([] if rank == 0 else stage1_chunks)
        with (
            patch.object(module, "get_parallel_state", return_value=Namespace(pp=pp)),
            patch.object(module.torch.cuda, "current_device", return_value="cpu"),
        ):
            out = list(iterator_empty_s0.iter_adapter_tensors(None, materialize=(rank == 0)))
            if rank == 0:
                assert len(out) == 1
                assert out[0][0] == stage1_chunks[0][0][0]
                assert torch.equal(out[0][1], stage1_chunks[0][0][1])
                assert produced == []
            else:
                assert out == []
                assert produced == [0]
    finally:
        dist.destroy_process_group()
