"""Unit tests for the backend-neutral HF weight iterator base.

Covers WeightUpdatePlacement / resolve_placement and the iter_hf_weights
template method (adapter units in the bucketed stream), which every backend
shares.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["weight-update"])


from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from miles.backends.training_utils.weight_update.hf_weight_iterator import (
    HfWeightIteratorBase,
    WeightUpdatePlacement,
    resolve_placement,
)

SAMPLE_LORA_WEIGHTS = [
    ("model.layers.0.self_attn.q_proj.lora_A.weight", torch.randn(4, 2)),
    ("model.layers.0.self_attn.q_proj.lora_B.weight", torch.randn(2, 4)),
]

SAMPLE_BASE_ONLY_WEIGHTS = [
    ("model.layers.0.self_attn.q_proj.weight", torch.randn(4, 4)),
]


class TestWeightUpdatePlacement:
    def test_resolve_without_forced_returns_required(self):
        required = WeightUpdatePlacement(gather_pp=False)
        assert resolve_placement(required, None) == required

    def test_resolve_joins_gathered_dims(self):
        keep_pp = WeightUpdatePlacement(gather_pp=False)
        full = WeightUpdatePlacement(gather_pp=True)
        assert resolve_placement(keep_pp, full) == full
        assert resolve_placement(full, keep_pp) == full

    @pytest.mark.parametrize(
        "forced,spreads",
        [
            (WeightUpdatePlacement(gather_pp=False, spread_across_replicas=True), True),
            (WeightUpdatePlacement(gather_pp=False), False),
            (None, False),
        ],
    )
    def test_gathered_tensors_are_spread_only_by_an_iterator_that_can(self, forced, spreads):
        required = WeightUpdatePlacement(gather_pp=False, spread_across_replicas=True)

        assert resolve_placement(required, forced).spread_across_replicas is spreads

    def test_an_iterator_that_can_spread_does_not_unless_required(self):
        forced = WeightUpdatePlacement(gather_pp=False, spread_across_replicas=True)

        assert not resolve_placement(WeightUpdatePlacement(gather_pp=False), forced).spread_across_replicas

    def test_resolve_joins_gather_fsdp_and_updates_is_full_gather(self):
        local_fsdp = WeightUpdatePlacement(gather_pp=False, gather_ep=False, gather_fsdp=False)
        assert not local_fsdp.is_full_gather
        assert not WeightUpdatePlacement(gather_pp=True, gather_fsdp=False).is_full_gather
        full = WeightUpdatePlacement(gather_pp=True)
        assert full.is_full_gather
        assert resolve_placement(local_fsdp, full) == full
        assert resolve_placement(local_fsdp, WeightUpdatePlacement(gather_pp=False)) == WeightUpdatePlacement(
            gather_pp=False
        )


class _StubIterator(HfWeightIteratorBase):
    """Concrete subclass with canned base and adapter unit streams."""

    def __init__(self, exported, base=()):
        super().__init__(
            Namespace(update_weight_buffer_size=1 << 30),
            [],
            placement=WeightUpdatePlacement(gather_pp=True),
            model_name="stub",
            quantization_config=None,
        )
        self._exported = exported
        self._base = base
        self.export_calls = []

    def _iter_hf_param_units(self, weights, *, materialize, route=None):
        for pair in self._base:
            yield [pair]

    def _iter_hf_adapter_units(self, adapter, *, materialize):
        self.export_calls.append(adapter)
        for name, tensor in self._exported:
            yield [(name, tensor)]


class TestIterHfWeightsTemplate:
    @staticmethod
    def _names(buckets):
        return [name for bucket in buckets for name, _ in bucket]

    def test_adapter_units_join_the_stream_prefixed(self):
        iterator = _StubIterator(SAMPLE_LORA_WEIGHTS, base=SAMPLE_BASE_ONLY_WEIGHTS)
        names = self._names(iterator.iter_hf_weights(None, adapters=[("miles_lora", None)]))
        assert names == [SAMPLE_BASE_ONLY_WEIGHTS[0][0]] + [f"miles_lora:{n}" for n, _ in SAMPLE_LORA_WEIGHTS]

    def test_adapter_argument_reaches_the_hook(self):
        iterator = _StubIterator(SAMPLE_LORA_WEIGHTS)
        adapter = SimpleNamespace(slot=3)
        list(iterator.iter_hf_weights(None, adapters=[("__miles_slot_3", adapter)]))
        assert iterator.export_calls == [adapter]

    def test_include_base_false_streams_adapters_only(self):
        iterator = _StubIterator(SAMPLE_LORA_WEIGHTS, base=SAMPLE_BASE_ONLY_WEIGHTS)
        names = self._names(iterator.iter_hf_weights(None, include_base=False, adapters=[("miles_lora", None)]))
        assert names == [f"miles_lora:{n}" for n, _ in SAMPLE_LORA_WEIGHTS]

    def test_include_checkpoint_towers_false_requires_iterator_opt_in(self):
        iterator = _StubIterator(SAMPLE_LORA_WEIGHTS, base=SAMPLE_BASE_ONLY_WEIGHTS)
        with pytest.raises(NotImplementedError, match="include_checkpoint_towers=False"):
            list(iterator.iter_hf_weights(None, include_checkpoint_towers=False))

    def test_each_adapter_keeps_its_own_prefix(self):
        """A genexp in the chaining loop late-binds the name and stamps every adapter with the last one."""
        iterator = _StubIterator(SAMPLE_LORA_WEIGHTS)
        names = self._names(
            iterator.iter_hf_weights(None, include_base=False, adapters=[("run_a@1", None), ("run_b@2", None)])
        )
        expected = [f"run_a@1:{n}" for n, _ in SAMPLE_LORA_WEIGHTS] + [f"run_b@2:{n}" for n, _ in SAMPLE_LORA_WEIGHTS]
        assert names == expected

    def test_no_adapters_matches_base_stream(self):
        iterator = _StubIterator([], base=SAMPLE_BASE_ONLY_WEIGHTS)
        names = self._names(iterator.iter_hf_weights(None))
        assert names == [SAMPLE_BASE_ONLY_WEIGHTS[0][0]]
        assert iterator.export_calls == []


import json

from safetensors.torch import save_file

from miles.backends.training_utils.weight_update.hf_weight_iterator import checkpoint_towers

_TOWERS_MODULE = "miles.backends.training_utils.weight_update.hf_weight_iterator.checkpoint_towers"


def _tower_checkpoint(tmp_path, *, indexed: bool):
    tensors = {
        "model.layers.0.weight": torch.ones(2),
        "visual.blocks.0.norm1.weight": torch.full((3,), 2.0),
        "model.visual.merger.bias": torch.full((1,), 3.0),
        "audio.encoder.weight": torch.full((2,), 4.0),
        # DeepSeek-V4.1: the tower, the aligner, the span vectors, and the per-layer image routing bias are frozen;
        # the text routing bias is trained and owned by Megatron.
        "vision.blocks.0.attn.wqkv.weight": torch.full((2,), 5.0),
        "aligner.w1.bias": torch.full((2,), 6.0),
        "image_start": torch.full((2,), 7.0),
        "layers.0.ffn.gate.bias_vl": torch.full((2,), 8.0),
        "layers.0.ffn.gate.bias": torch.full((2,), 9.0),
    }
    save_file(tensors, str(tmp_path / "model-00001-of-00001.safetensors"))
    if indexed:
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}})
        )
    return str(tmp_path)


def _tower_names(units):
    return sorted(name for unit in units for name, _ in unit)


def test_only_tower_keys_stream_with_or_without_an_index(tmp_path):
    for indexed in (True, False):
        root = tmp_path / ("indexed" if indexed else "flat")
        root.mkdir()
        ckpt = _tower_checkpoint(root, indexed=indexed)
        with patch(f"{_TOWERS_MODULE}.current_platform.current_device", return_value=torch.device("cpu")):
            units = list(checkpoint_towers.iter_checkpoint_tower_units(ckpt, materialize=True))
        assert _tower_names(units) == [
            "aligner.w1.bias",
            "audio.encoder.weight",
            "image_start",
            "layers.0.ffn.gate.bias_vl",
            "model.visual.merger.bias",
            "vision.blocks.0.attn.wqkv.weight",
            "visual.blocks.0.norm1.weight",
        ]
        assert torch.equal(
            dict(u for unit in units for u in unit)["visual.blocks.0.norm1.weight"], torch.full((3,), 2.0)
        )


def test_non_materializing_ranks_yield_nothing_and_read_nothing(tmp_path):
    ckpt = _tower_checkpoint(tmp_path, indexed=True)
    with patch(f"{_TOWERS_MODULE}.safe_open") as opened:
        assert list(checkpoint_towers.iter_checkpoint_tower_units(ckpt, materialize=False)) == []
    opened.assert_not_called()


def test_the_checkpoint_is_read_once_per_path(tmp_path):
    ckpt = _tower_checkpoint(tmp_path, indexed=True)
    checkpoint_towers.load_checkpoint_towers.cache_clear()
    with patch(f"{_TOWERS_MODULE}.current_platform.current_device", return_value=torch.device("cpu")):
        list(checkpoint_towers.iter_checkpoint_tower_units(ckpt, materialize=True))
        with patch(f"{_TOWERS_MODULE}.safe_open") as opened:
            list(checkpoint_towers.iter_checkpoint_tower_units(ckpt, materialize=True))
    opened.assert_not_called()
