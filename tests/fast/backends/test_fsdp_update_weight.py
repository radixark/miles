"""FSDP's HF weight iterator."""

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import safetensors.torch
import torch

from miles.backends.fsdp_utils import hf_weight_iterator as iterator_module
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.protocol_registry import CUSTOM_MODE, WEIGHT_TRANSFER_MODES
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.function_registry import function_registry

_ITERATOR_MODULE = "miles.backends.fsdp_utils.hf_weight_iterator"


def _model(state: dict, *, model_type: str = "", sync_dtypes: dict | None = None):
    model = SimpleNamespace(config=SimpleNamespace(model_type=model_type), state_dict=lambda: state)
    if sync_dtypes is not None:
        model._fsdp_sync_dtypes = sync_dtypes
    return model


def _iterator(
    model,
    *,
    model_name: str = "qwen3forcausallm",
    transfer_mode: str = "broadcast",
    colocate: bool = False,
    custom_protocol: CustomFunctionConfig | None = None,
    hf_checkpoint=None,
):
    return iterator_module.FSDPHfWeightIterator.build(
        Namespace(
            update_weight_buffer_size=1 << 30,
            update_weight_transfer_mode=transfer_mode,
            colocate=colocate,
            custom_weight_transfer_protocol_path=custom_protocol,
            http_lora_ship="path",
            hf_checkpoint=str(hf_checkpoint),
        ),
        model,
        required_placement=WeightUpdatePlacement(gather_pp=True),
        model_name=model_name,
        quantization_config=None,
    )


def _units(iterator, *, materialize=True):
    with patch(f"{_ITERATOR_MODULE}.gather_full_param", side_effect=lambda p, async_op=False: p):
        return [dict(bucket) for bucket in iterator.iter_hf_weights(None, materialize=materialize)]


def test_every_parameter_streams_under_its_hf_name():
    state = {"model.embed_tokens.weight": torch.zeros(2), "lm_head.weight": torch.ones(2)}
    buckets = _units(_iterator(_model(state)))
    assert {name for bucket in buckets for name in bucket} == set(state)


def test_fp32_master_weights_are_cast_to_the_rollout_contract_dtype():
    value = torch.tensor([1.0 + 2**-20], dtype=torch.float32)
    state = {"fp32_weight": value, "bf16_weight": value.clone()}
    buckets = _units(
        _iterator(_model(state, sync_dtypes={"fp32_weight": torch.float32, "bf16_weight": torch.bfloat16}))
    )
    synced = {name: tensor for bucket in buckets for name, tensor in bucket.items()}
    assert synced["fp32_weight"].dtype is torch.float32 and torch.equal(synced["fp32_weight"], value)
    assert synced["bf16_weight"].dtype is torch.bfloat16
    assert not torch.equal(synced["bf16_weight"].to(torch.float32), value)


def test_non_materializing_ranks_join_every_gather_but_yield_nothing():
    state = {"a": torch.zeros(1), "b": torch.zeros(1)}
    with patch(f"{_ITERATOR_MODULE}.gather_full_param", side_effect=lambda p, async_op=False: p) as gather:
        buckets = list(_iterator(_model(state)).iter_hf_weights(None, materialize=False))
    assert buckets == []
    assert gather.call_count == 2


def test_batched_experts_are_unfused_through_the_arch_adapter_transform():
    """qwen3_moe keeps experts batched as [E, ...]; the engine wants one tensor per expert."""
    gate_up = torch.arange(2 * 4 * 2, dtype=torch.float32).reshape(2, 2, 4)
    state = {"model.layers.0.mlp.experts.gate_up_proj": gate_up}
    model = _model(state, model_type="qwen3_moe")
    adapter = SimpleNamespace(
        param_transform=lambda name, param: lambda name, full, model: (
            (f"expert.{i}", full[i]) for i in range(full.shape[0])
        )
    )
    with (
        patch(f"{_ITERATOR_MODULE}.gather_full_param", side_effect=lambda p, async_op=False: p),
        patch(f"{_ITERATOR_MODULE}.resolve_arch_adapter", return_value=adapter),
    ):
        buckets = list(_iterator(model).iter_hf_weights(None))
    names = [name for bucket in buckets for name, _ in bucket]
    assert names == ["expert.0", "expert.1"]


def test_lora_adapters_are_refused():
    with pytest.raises(NotImplementedError, match="LoRA"):
        list(_iterator(_model({}))._iter_hf_adapter_units("lora", None, materialize=True))


class _HeadModel(torch.nn.Module):
    """An embedding and an output head; ``tied`` makes them one parameter, as ``tie_word_embeddings`` does."""

    def __init__(self, *, tied: bool) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="")
        self.embed_tokens = torch.nn.Embedding(4, 2)
        self.lm_head = torch.nn.Linear(2, 4, bias=False)
        if tied:
            self.lm_head.weight = self.embed_tokens.weight


def _checkpoint(tmp_path, *names: str):
    safetensors.torch.save_file({name: torch.zeros(4, 2) for name in names}, tmp_path / "model.safetensors")
    return tmp_path


def _streamed_names(iterator) -> list[str]:
    return [name for bucket in _units(iterator) for name in bucket]


def test_disk_delta_leaves_out_a_tied_name_the_checkpoint_does_not_store(tmp_path):
    """The checkpoint holds a tied weight once, under the embedding's name."""
    iterator = _iterator(
        _HeadModel(tied=True), transfer_mode="disk-delta", hf_checkpoint=_checkpoint(tmp_path, "embed_tokens.weight")
    )
    assert _streamed_names(iterator) == ["embed_tokens.weight"]


@pytest.mark.parametrize("materialize", [True, False])
def test_a_name_left_out_is_still_gathered_on_every_rank(tmp_path, materialize):
    iterator = _iterator(
        _HeadModel(tied=True), transfer_mode="disk-delta", hf_checkpoint=_checkpoint(tmp_path, "embed_tokens.weight")
    )
    with patch(f"{_ITERATOR_MODULE}.gather_full_param", side_effect=lambda p, async_op=False: p) as gather:
        list(iterator.iter_hf_weights(None, materialize=materialize))
    assert gather.call_count == 2


def test_disk_delta_streams_a_tied_name_the_checkpoint_stores(tmp_path):
    """A tied head stored beside the embedding has bytes of its own in the file, so it is streamed."""
    iterator = _iterator(
        _HeadModel(tied=True),
        transfer_mode="disk-delta",
        hf_checkpoint=_checkpoint(tmp_path, "embed_tokens.weight", "lm_head.weight"),
    )
    assert _streamed_names(iterator) == ["embed_tokens.weight", "lm_head.weight"]


def test_disk_delta_streams_an_untied_name_the_checkpoint_does_not_store(tmp_path):
    """An untied head missing from the checkpoint is a real mismatch, so it still reaches the protocol."""
    iterator = _iterator(
        _HeadModel(tied=False), transfer_mode="disk-delta", hf_checkpoint=_checkpoint(tmp_path, "embed_tokens.weight")
    )
    assert _streamed_names(iterator) == ["embed_tokens.weight", "lm_head.weight"]


def test_disk_delta_streams_tied_names_when_the_checkpoint_stores_none_of_them(tmp_path):
    """With no stored name to carry the weight, no name is left out."""
    iterator = _iterator(
        _HeadModel(tied=True), transfer_mode="disk-delta", hf_checkpoint=_checkpoint(tmp_path, "unrelated.weight")
    )
    assert _streamed_names(iterator) == ["embed_tokens.weight", "lm_head.weight"]


@pytest.mark.parametrize(
    "transfer_mode", [mode for mode in WEIGHT_TRANSFER_MODES if mode not in ("disk-delta", CUSTOM_MODE)]
)
def test_every_other_transfer_mode_streams_a_tied_name_the_checkpoint_does_not_store(tmp_path, transfer_mode):
    """A protocol that does not set the attribute gets every state-dict name."""
    iterator = _iterator(
        _HeadModel(tied=True), transfer_mode=transfer_mode, hf_checkpoint=_checkpoint(tmp_path, "embed_tokens.weight")
    )
    assert _streamed_names(iterator) == ["embed_tokens.weight", "lm_head.weight"]


def test_the_protocol_class_decides_and_the_transfer_mode_name_plays_no_part(tmp_path):
    """Argument validation refuses this pair; built by hand, it gives the name disk-delta another protocol class."""
    iterator = _iterator(
        _HeadModel(tied=True),
        transfer_mode="disk-delta",
        colocate=True,
        hf_checkpoint=_checkpoint(tmp_path, "embed_tokens.weight"),
    )
    assert _streamed_names(iterator) == ["embed_tokens.weight", "lm_head.weight"]


class _CustomProtocol(WeightTransferProtocol):
    def connect(self, *args, **kwargs):
        raise NotImplementedError

    def send_bucket(self, bucket):
        raise NotImplementedError


class _CustomProtocolOverTheCheckpoint(_CustomProtocol):
    requires_checkpoint_tensor_names = True


@pytest.mark.parametrize(
    ("protocol_class", "streamed"),
    [
        (_CustomProtocol, ["embed_tokens.weight", "lm_head.weight"]),
        (_CustomProtocolOverTheCheckpoint, ["embed_tokens.weight"]),
    ],
)
def test_a_custom_protocol_keeps_every_name_unless_it_requires_the_checkpoint_names(
    tmp_path, protocol_class, streamed
):
    path = "test_plugins.CustomProtocol"
    with function_registry.temporary(path, protocol_class):
        iterator = _iterator(
            _HeadModel(tied=True),
            transfer_mode=CUSTOM_MODE,
            custom_protocol=CustomFunctionConfig(path=path),
            hf_checkpoint=_checkpoint(tmp_path, "embed_tokens.weight"),
        )
    assert _streamed_names(iterator) == streamed
