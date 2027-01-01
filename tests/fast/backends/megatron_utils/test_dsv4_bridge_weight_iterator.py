import json
from argparse import Namespace
from contextlib import nullcontext
from dataclasses import dataclass
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from miles.backends.megatron_utils.update_weight import hf_weight_iterator_bridge as bridge_iterator
from miles.backends.megatron_utils.update_weight.hf_weight_iterator_bridge import (
    HfWeightIteratorBridge,
    _load_checkpoint_name_remap,
    _process_conversion_tasks,
    _select_bridge_checkpoint,
)


def test_bridge_uses_direct_hf_trainer_seed_for_export_mappings(tmp_path):
    trainer_seed = tmp_path / "trainer"
    trainer_seed.mkdir()
    (trainer_seed / "model.safetensors.index.json").write_text("{}")
    rollout_schema = tmp_path / "rollout-schema"
    rollout_schema.mkdir()

    selected = _select_bridge_checkpoint(
        Namespace(load=str(trainer_seed), ref_load=str(trainer_seed), hf_checkpoint=str(rollout_schema))
    )

    assert selected == str(trainer_seed)


def test_bridge_uses_hf_reference_after_resume(tmp_path):
    training_checkpoint = tmp_path / "torch-dist"
    training_checkpoint.mkdir()
    (training_checkpoint / "latest_checkpointed_iteration.txt").write_text("1")
    trainer_seed = tmp_path / "trainer"
    trainer_seed.mkdir()
    (trainer_seed / "model.safetensors.index.json").write_text("{}")

    selected = _select_bridge_checkpoint(
        Namespace(
            load=str(training_checkpoint),
            ref_load=str(trainer_seed),
            hf_checkpoint=str(tmp_path / "rollout-schema"),
        )
    )

    assert selected == str(trainer_seed)


@pytest.mark.parametrize("indexed", [True, False])
def test_bridge_resolves_name_remap_from_checkpoint_metadata(tmp_path, monkeypatch, indexed):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"architectures": ["DeepseekV4ForCausalLM"]}))
    weight_map = {"embed.weight": "model.safetensors"}
    if indexed:
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    else:
        save_file({"embed.weight": torch.zeros(2, 2)}, tmp_path / "model.safetensors")
    remap = Mock()
    resolve = Mock(return_value=remap)
    monkeypatch.setattr(bridge_iterator, "get_param_name_remap_for_checkpoint", resolve)

    assert _load_checkpoint_name_remap(str(tmp_path)) is remap
    resolve.assert_called_once_with(tmp_path)


def test_bridge_preserves_names_without_checkpoint_metadata(tmp_path, caplog):
    name = "model.layers.0.self_attn.q_proj.weight"
    assert _load_checkpoint_name_remap(str(tmp_path))(name) == name
    assert "preserving Bridge export names" in caplog.text


@pytest.mark.parametrize("native_names", [True, False])
@pytest.mark.parametrize("plain_export", [True, False])
def test_bridge_canonicalizes_names_before_postprocessing(native_names, plain_export, monkeypatch):
    weight = object()
    megatron_name = "decoder.layers.0.self_attention.linear_q_down_proj.weight"
    hf_name = "model.layers.0.self_attn.wq_a.weight"
    source_name = "layers.0.attn.wq_a.weight" if native_names else hf_name
    iterator = object.__new__(HfWeightIteratorBridge)
    iterator.args = Namespace(params_dtype=torch.bfloat16)
    iterator.quantization_config = None
    iterator.model = []
    iterator._export_dtypes = None
    iterator._bridge = Mock()
    iterator._bridge.get_conversion_tasks.return_value = []
    iterator._bridge.export_hf_weights.return_value = iter([(source_name, weight, megatron_name)])
    if plain_export:
        iterator._bridge.get_conversion_tasks.return_value = [
            _ExportTask(param_weight=torch.empty(2, dtype=torch.bfloat16))
        ]
        monkeypatch.setattr(bridge_iterator, "get_parallel_state", lambda: Namespace(pp=Namespace(size=1)))

        def export_hf_weights(model, *, conversion_tasks, weight_dtype=None, **kwargs):
            assert weight_dtype is None
            assert all(task.weight_dtype == torch.bfloat16 for task in conversion_tasks)
            return iter([(source_name, weight, megatron_name)])

        iterator._bridge.export_hf_weights = export_hf_weights
    iterator._remap_hf_name = Mock(return_value=hf_name)
    received = []

    def postprocess(*, args, megatron_param_name, hf_param_name, param):
        received.append((hf_param_name, param, megatron_param_name))
        return param

    monkeypatch.setattr(bridge_iterator, "postprocess_hf_param", postprocess)
    monkeypatch.setattr(bridge_iterator.megatron_bridge_utils, "patch_megatron_model", lambda model: nullcontext())
    monkeypatch.setattr(bridge_iterator, "_iter_mm_tower_units", lambda *args, **kwargs: iter(()))

    assert list(iterator._iter_hf_param_units({}, materialize=True)) == [[(hf_name, weight)]]
    assert received == [(hf_name, weight, megatron_name)]
    iterator._remap_hf_name.assert_called_once_with(source_name)


def test_bridge_canonicalizes_adapter_names_before_postprocessing(monkeypatch):
    weight = object()
    source_name = "layers.0.attn.wq_a.lora_A.weight"
    hf_name = "model.layers.0.self_attn.wq_a.lora_A.weight"
    iterator = object.__new__(HfWeightIteratorBridge)
    iterator.args = Namespace()
    iterator.model = []
    iterator._bridge = Mock()
    iterator._bridge.export_adapter_weights.return_value = iter([(source_name, weight)])
    iterator._remap_hf_name = Mock(return_value=hf_name)
    postprocess = Mock(return_value=weight)
    monkeypatch.setattr(bridge_iterator, "postprocess_hf_param", postprocess)
    monkeypatch.setattr(bridge_iterator.megatron_bridge_utils, "patch_megatron_model", lambda model: nullcontext())

    assert list(iterator.iter_current_adapter()) == [(hf_name, weight)]
    iterator._remap_hf_name.assert_called_once_with(source_name)
    postprocess.assert_called_once_with(
        args=iterator.args, megatron_param_name=None, hf_param_name=hf_name, param=weight
    )


@dataclass
class _ExportTask:
    param_weight: object
    param_name: str = "weight"
    vp_stage: int | None = 0
    weight_dtype: torch.dtype | None = None
    global_param_name: str = "decoder.layers.0.weight"


def test_plain_export_dtype_preserves_owner_and_receiver_tasks():
    original_weight = object()
    replacement_weight = Mock()
    replacement_weight.cuda.return_value = replacement_weight
    owner = _ExportTask(param_weight=original_weight)
    receiver = _ExportTask(param_weight=None, vp_stage=None)
    tasks = list(
        _process_conversion_tasks(
            [owner, receiver],
            {"vp_stages.0.weight": replacement_weight},
            weight_dtypes={owner.global_param_name: torch.bfloat16},
        )
    )

    assert all(task.weight_dtype == torch.bfloat16 for task in tasks)
    assert tasks[0].param_weight is replacement_weight
    assert tasks[1].param_weight is None
    assert owner.param_weight is original_weight
    assert owner.weight_dtype is receiver.weight_dtype is None


class _HostSourceStub:
    """Mimics a host-backup tensor whose .detach().to(device='cuda', dtype=...) returns a distinct copy."""

    def __init__(self, tensor: torch.Tensor, *, fail_with: Exception | None = None) -> None:
        self._tensor = tensor
        self._fail_with = fail_with
        self.to_calls: list[tuple[str, torch.dtype]] = []

    def detach(self) -> "_HostSourceStub":
        return self

    def to(self, *, device: str, dtype: torch.dtype) -> torch.Tensor:
        self.to_calls.append((device, dtype))
        if self._fail_with is not None:
            raise self._fail_with
        return self._tensor.to(dtype=dtype).clone()


class _FakeHcModelChunk(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.decoder = torch.nn.Module()
        self.decoder.hyper_connection = torch.nn.Module()
        self.decoder.hyper_connection.alpha_pre = torch.nn.Parameter(torch.full((4,), 1.0, dtype=torch.bfloat16))
        self.decoder.hc_head = torch.nn.Module()
        self.decoder.hc_head.weight = torch.nn.Parameter(torch.full((4,), 2.0, dtype=torch.float32))
        self.decoder.self_attention = torch.nn.Module()
        self.decoder.self_attention.weight = torch.nn.Parameter(torch.full((4,), 3.0, dtype=torch.bfloat16))


def _make_hc_iterator(monkeypatch, *, export_fn):
    chunk = _FakeHcModelChunk()
    iterator = object.__new__(HfWeightIteratorBridge)
    iterator.args = Namespace(params_dtype=torch.bfloat16)
    iterator.quantization_config = None
    iterator.model = [chunk]
    iterator._export_dtypes = None
    iterator._bridge = Mock()
    iterator._bridge.get_conversion_tasks.return_value = []
    iterator._bridge.export_hf_weights = export_fn
    iterator._remap_hf_name = lambda name: name
    monkeypatch.setattr(bridge_iterator, "postprocess_hf_param", lambda *, param, **kwargs: param)
    monkeypatch.setattr(bridge_iterator.megatron_bridge_utils, "patch_megatron_model", lambda model: nullcontext())
    monkeypatch.setattr(bridge_iterator, "_iter_mm_tower_units", lambda *args, **kwargs: iter(()))
    return iterator, chunk


@pytest.mark.parametrize("materialize", [True, False], ids=["sender", "non-sender"])
def test_bridge_restores_swapped_hc_params_for_sender_and_non_sender(monkeypatch, materialize):
    """Non-sender ranks (materialize=False) return early after draining collectives and must still
    restore hyper_connection.alpha / hc_head param.data back to the original storage."""
    observed_during_export: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def export_hf_weights(model, **_kwargs):
        chunk = model[0]
        observed_during_export.append(
            (
                chunk.decoder.hyper_connection.alpha_pre.data,
                chunk.decoder.hc_head.weight.data,
                chunk.decoder.self_attention.weight.data,
            )
        )
        yield ("model.layers.0.hc.alpha_pre", torch.zeros(4), "decoder.hyper_connection.alpha_pre")

    iterator, chunk = _make_hc_iterator(monkeypatch, export_fn=export_hf_weights)
    orig_alpha_ptr = chunk.decoder.hyper_connection.alpha_pre.data.data_ptr()
    orig_head_ptr = chunk.decoder.hc_head.weight.data.data_ptr()
    orig_attn_ptr = chunk.decoder.self_attention.weight.data.data_ptr()

    alpha_src = _HostSourceStub(torch.full((4,), 10.0))
    head_src = _HostSourceStub(torch.full((4,), 20.0))
    weights = {
        "vp_stages.0.decoder.hyper_connection.alpha_pre": alpha_src,
        "vp_stages.0.decoder.hc_head.weight": head_src,
    }

    units = list(iterator._iter_hf_param_units(weights, materialize=materialize))

    assert len(observed_during_export) == 1
    seen_alpha, seen_head, seen_attn = observed_during_export[0]
    assert seen_alpha.data_ptr() != orig_alpha_ptr
    assert torch.equal(seen_alpha, torch.full((4,), 10.0, dtype=torch.bfloat16))
    assert seen_head.data_ptr() != orig_head_ptr
    assert torch.equal(seen_head, torch.full((4,), 20.0, dtype=torch.float32))
    assert seen_attn.data_ptr() == orig_attn_ptr
    assert alpha_src.to_calls == [("cuda", torch.bfloat16)]
    assert head_src.to_calls == [("cuda", torch.float32)]

    # Both sender and non-sender must restore the exact original storage backing param.data.
    assert chunk.decoder.hyper_connection.alpha_pre.data.data_ptr() == orig_alpha_ptr
    assert chunk.decoder.hc_head.weight.data.data_ptr() == orig_head_ptr
    assert chunk.decoder.self_attention.weight.data.data_ptr() == orig_attn_ptr
    assert torch.equal(chunk.decoder.hyper_connection.alpha_pre.data, torch.full((4,), 1.0, dtype=torch.bfloat16))
    assert torch.equal(chunk.decoder.hc_head.weight.data, torch.full((4,), 2.0, dtype=torch.float32))
    assert len(units) == (1 if materialize else 0)

    # A second sync (including a missing source key) must still swap cleanly and restore again.
    units_second = list(
        iterator._iter_hf_param_units(
            {"vp_stages.0.decoder.hyper_connection.alpha_pre": _HostSourceStub(torch.full((4,), 30.0))},
            materialize=materialize,
        )
    )
    assert len(observed_during_export) == 2
    seen_alpha2, seen_head2, _ = observed_during_export[1]
    assert seen_alpha2.data_ptr() != orig_alpha_ptr
    assert torch.equal(seen_alpha2, torch.full((4,), 30.0, dtype=torch.bfloat16))
    assert seen_head2.data_ptr() == orig_head_ptr
    assert chunk.decoder.hyper_connection.alpha_pre.data.data_ptr() == orig_alpha_ptr
    assert chunk.decoder.hc_head.weight.data.data_ptr() == orig_head_ptr
    assert len(units_second) == (1 if materialize else 0)


def test_bridge_restores_swapped_hc_params_on_early_close_and_errors(monkeypatch):
    """Generator close (GeneratorExit), export exceptions, and mid-swap failures must all restore param.data."""

    def two_unit_export(model, **_kwargs):
        yield ("model.layers.0.a", torch.zeros(2), "decoder.a")
        yield ("model.layers.0.b", torch.zeros(2), "decoder.b")

    iterator, chunk = _make_hc_iterator(monkeypatch, export_fn=two_unit_export)
    orig_alpha_ptr = chunk.decoder.hyper_connection.alpha_pre.data.data_ptr()
    orig_head_ptr = chunk.decoder.hc_head.weight.data.data_ptr()
    weights = {
        "vp_stages.0.decoder.hyper_connection.alpha_pre": _HostSourceStub(torch.full((4,), 10.0)),
        "vp_stages.0.decoder.hc_head.weight": _HostSourceStub(torch.full((4,), 20.0)),
    }

    # 1. Early close (GeneratorExit)
    gen = iterator._iter_hf_param_units(weights, materialize=True)
    first_unit = next(gen)
    assert len(first_unit) == 1
    assert chunk.decoder.hyper_connection.alpha_pre.data.data_ptr() != orig_alpha_ptr
    gen.close()
    assert chunk.decoder.hyper_connection.alpha_pre.data.data_ptr() == orig_alpha_ptr
    assert chunk.decoder.hc_head.weight.data.data_ptr() == orig_head_ptr

    # 2. Exception raised during export iteration
    def failing_export(model, **_kwargs):
        raise RuntimeError("export failed")
        yield  # pragma: no cover

    iterator._bridge.export_hf_weights = failing_export
    with pytest.raises(RuntimeError, match="export failed"):
        list(iterator._iter_hf_param_units(weights, materialize=False))
    assert chunk.decoder.hyper_connection.alpha_pre.data.data_ptr() == orig_alpha_ptr
    assert chunk.decoder.hc_head.weight.data.data_ptr() == orig_head_ptr

    # 3. Partial swap failure (first param swapped, second fails during .to())
    partial_weights = {
        "vp_stages.0.decoder.hyper_connection.alpha_pre": _HostSourceStub(torch.full((4,), 10.0)),
        "vp_stages.0.decoder.hc_head.weight": _HostSourceStub(torch.zeros(4), fail_with=RuntimeError("swap oom")),
    }
    with pytest.raises(RuntimeError, match="swap oom"):
        list(iterator._iter_hf_param_units(partial_weights, materialize=True))
    assert chunk.decoder.hyper_connection.alpha_pre.data.data_ptr() == orig_alpha_ptr
    assert chunk.decoder.hc_head.weight.data.data_ptr() == orig_head_ptr
