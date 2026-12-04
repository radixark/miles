"""Unit tests for the megatron hf-weight-iterator factory: mode routing and
placement resolution against each implementation's forced placement."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["lora", "weight-update"])


from argparse import Namespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement


class TestHfWeightIteratorFactory:
    def _make_args(self, mode="bridge"):
        return Namespace(
            megatron_to_hf_mode=mode,
            hf_checkpoint="/fake/path",
            update_weight_buffer_size=1,
        )

    def _create(self, mode, required_placement=None):
        from miles.backends.megatron_utils.update_weight.hf_weight_iterator import get_hf_weight_iterator

        if required_placement is None:
            required_placement = WeightUpdatePlacement(gather_pp=True)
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
        assert HfWeightIteratorDirect.forced_placement == keep_pp

        captured = {}

        def _capture_init(self, args, model, *, placement, model_name, quantization_config):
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

    def test_write_bf16_export_drains_stream_on_rank0_cpu_copy_error(self, tmp_path):
        """If rank 0 fails while copying a chunk to CPU, remaining collective chunks still drain before raising."""
        from contextlib import nullcontext

        from miles.backends.training_utils.checkpoint.adapter import adapter_dir as module

        drained = []

        class _ExplodingTensor:
            def __init__(self, idx):
                self.idx = idx

            def cpu(self):
                if self.idx == 0:
                    raise MemoryError("simulated host OOM on chunk 0")
                return torch.zeros(1)

        def _collective_stream(_slot):
            for idx in range(3):
                drained.append(idx)
                yield (f"k{idx}", _ExplodingTensor(idx))

        members = Namespace(export_bf16_adapter=_collective_stream)
        with (
            patch.object(module, "agree_on_failure_context", nullcontext),
            patch.object(module, "is_rank0", return_value=True),
        ):
            with pytest.raises(MemoryError, match="simulated host OOM"):
                module._write_bf16_export(tmp_path, members, 0, None, None, lambda *_a, **_kw: None)
        assert drained == [0, 1, 2]
