from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.utils import MultiprocessingSerializer

from miles.backends.training_utils.weight_update.protocols import cuda_ipc, lora_reload
from miles.backends.training_utils.weight_update.protocols.cuda_ipc import FlattenedTensorBucket
from miles.backends.training_utils.weight_update.protocols.lora_reload import UpdateLoraFromTensorsReload
from miles.utils.lora.utils import LORA_ADAPTER_NAME, lora_sync_sends_base


class _Engine:
    """Records the LoRA calls one engine receives."""

    def __init__(self):
        self.calls = []

    async def unload_lora_adapter(self, *, lora_name):
        self.calls.append(("unload", lora_name))
        return {"success": True}

    async def load_lora_adapter_from_tensors(self, **kwargs):
        self.calls.append(("load", kwargs))
        return {"success": True}


@pytest.fixture
def reload_protocol(monkeypatch):
    for module in (cuda_ipc, lora_reload):
        monkeypatch.setattr(module.dist, "get_world_size", lambda group=None: 1)
        monkeypatch.setattr(module.dist, "get_rank", lambda group=None: 0)
        monkeypatch.setattr(module.dist, "new_group", lambda ranks, backend: object())
    monkeypatch.setattr(lora_reload.dist, "barrier", lambda group=None: None)

    def gather_object(obj, object_gather_list, dst, group):
        object_gather_list[0] = obj

    monkeypatch.setattr(lora_reload.dist, "gather_object", gather_object)
    versions = []
    monkeypatch.setattr(lora_reload, "maybe_pause_engines", lambda args, updaters: None)
    monkeypatch.setattr(lora_reload, "maybe_resume_engines", lambda args, updaters: None)
    monkeypatch.setattr(lora_reload, "set_weight_version", lambda updaters, version: versions.append(version))

    args = Namespace(
        rollout_num_gpus_per_engine=1,
        lora_rank=16,
        lora_alpha=32,
        lora_dropout=0.0,
        lora_adapter_targets=["qkvr"],
        lora_adapter_path=None,
        lora_base_cpu_backup=True,
        lora_train_only=False,
        colocate=True,
        offload_rollout=True,
        check_weight_update_equal=False,
        check_lora_weight_equal=True,
        debug_rollout_only=False,
        debug_skip_weight_update=False,
    )
    args.lora_sync_sends_base = lora_sync_sends_base(args)
    protocol = UpdateLoraFromTensorsReload(args)
    engine = _Engine()
    protocol.connect(
        rollout_engines=[engine],
        engine_gpu_counts=[1],
        engine_gpu_offsets=[0],
        engine_cell_ids=["engine"],
        parallel_state=SimpleNamespace(),
        placement=protocol.required_placement,
        selector="all",
    )
    return protocol, engine, versions


def _adapter(seed):
    gen = torch.Generator().manual_seed(seed)
    return [
        ("base_model.model.layers.0.attn.wq_du.lora_A.weight", torch.randn(16, 32, generator=gen)),
        ("base_model.model.layers.0.attn.wq_du.lora_B.weight", torch.randn(64, 16, generator=gen)),
    ]


def _sync(protocol, adapter, version):
    protocol.send_bucket([(f"{LORA_ADAPTER_NAME}:{name}", tensor) for name, tensor in adapter])
    protocol.finalize(version)


def test_first_sync_loads_and_later_syncs_replace_the_adapter(reload_protocol):
    protocol, engine, versions = reload_protocol
    first, second = _adapter(0), _adapter(1)
    _sync(protocol, first, 1)
    _sync(protocol, second, 2)

    assert [call[0] for call in engine.calls] == ["load", "unload", "load"]
    assert engine.calls[1] == ("unload", LORA_ADAPTER_NAME)
    assert versions == [1, 2]

    load = engine.calls[2][1]
    assert load["lora_name"] == LORA_ADAPTER_NAME and load["load_format"] == "flattened_bucket"
    assert load["config_dict"]["r"] == 16 and load["config_dict"]["lora_alpha"] == 32
    # one serialized bucket per engine rank, holding the second adapter exactly
    (blob,) = load["serialized_named_tensors"]
    data = MultiprocessingSerializer.deserialize(blob)
    bucket = FlattenedTensorBucket(flattened_tensor=data["flattened_tensor"], metadata=data["metadata"])
    received = dict(bucket.reconstruct_tensors())
    assert received.keys() == dict(second).keys()
    assert all(torch.equal(received[name], tensor) for name, tensor in second)
    assert load["expected_checksums"].keys() == received.keys()


def test_ipc_source_controls_only_its_own_engine(reload_protocol, monkeypatch):
    protocol, engine, _ = reload_protocol
    peer = _Engine()
    monkeypatch.setattr(lora_reload.dist, "get_world_size", lambda group=None: 2 if group is None else 1)
    protocol.connect(
        rollout_engines=[engine, peer],
        engine_gpu_counts=[1, 1],
        engine_gpu_offsets=[0, 1],
        engine_cell_ids=["engine", "peer"],
        parallel_state=SimpleNamespace(),
        placement=protocol.required_placement,
        selector="all",
    )
    events = []

    def record(event, updaters):
        events.append((event, [u.cell_id for u in updaters]))

    monkeypatch.setattr(lora_reload, "maybe_pause_engines", lambda args, us: record("pause", us))
    monkeypatch.setattr(lora_reload, "maybe_resume_engines", lambda args, us: record("resume", us))
    monkeypatch.setattr(lora_reload, "set_weight_version", lambda us, version: record(version, us))

    _sync(protocol, _adapter(0), 7)

    assert events == [("pause", ["engine"]), (7, ["engine"]), ("resume", ["engine"])]
    assert [call[0] for call in engine.calls] == ["load"]
    assert not peer.calls


def test_a_base_tensor_is_rejected(reload_protocol):
    protocol, _, _ = reload_protocol
    with pytest.raises(AssertionError, match="non-adapter"):
        protocol.send_bucket([("model.llm.layers.0.attn.wo_ud.weight", torch.zeros(2, 2))])


def test_a_failed_load_raises(reload_protocol):
    protocol, engine, _ = reload_protocol

    async def fail(**kwargs):
        return {"success": False, "error_message": "rank too large"}

    engine.load_lora_adapter_from_tensors = fail
    with pytest.raises(RuntimeError, match="rank too large"):
        _sync(protocol, _adapter(0), 1)


@pytest.mark.parametrize("in_place", [True, False])
def test_only_upstream_sglang_colocated_lora_reloads_the_adapter(monkeypatch, in_place):
    """sglang-miles refreshes a served adapter in place (register_lora_adapter); upstream SGLang cannot, so a
    colocated LoRA run there must take the reload sync, and every other run keeps its sync."""
    from miles.backends.training_utils.weight_update.protocol import get_weight_transfer_protocol_class
    from miles.utils.lora import utils as lora_utils

    monkeypatch.setattr(lora_utils, "_sglang_updates_adapters_in_place", lambda: in_place)
    lora = dict(lora_rank=16, lora_adapter_path=None, lora_train_only=False)
    assert lora_utils.lora_sync_reloads_adapter(Namespace(colocate=True, **lora)) is not in_place
    assert not lora_utils.lora_sync_reloads_adapter(Namespace(colocate=False, **lora))
    assert not lora_utils.lora_sync_reloads_adapter(Namespace(colocate=True, **{**lora, "lora_train_only": True}))

    args = Namespace(
        update_weight_transfer_mode="broadcast", custom_weight_transfer_protocol_path=None, colocate=True, **lora
    )
    chosen = get_weight_transfer_protocol_class(args)
    assert chosen is (cuda_ipc.UpdateWeightFromTensor if in_place else UpdateLoraFromTensorsReload)


@pytest.mark.parametrize("in_place", [True, False])
def test_a_non_colocated_adapter_sync_needs_sglang_miles(monkeypatch, in_place):
    """Outside --colocate the adapter sync opens with register_lora_adapter, which upstream SGLang lacks; runs
    whose trainer pushes no adapter are not affected."""
    from miles.utils.lora import utils as lora_utils

    monkeypatch.setattr(lora_utils, "_sglang_updates_adapters_in_place", lambda: in_place)
    run = dict(
        lora_rank=16,
        lora_adapter_path=None,
        lora_train_only=False,
        colocate=False,
        debug_rollout_only=False,
        debug_train_only=False,
        debug_skip_weight_update=False,
    )
    assert lora_utils.lora_sync_needs_sglang_miles(Namespace(**run)) is not in_place
    for other in (
        dict(colocate=True),
        dict(lora_train_only=True),
        dict(debug_rollout_only=True),
        dict(debug_train_only=True),
        dict(debug_skip_weight_update=True),
        dict(lora_rank=0),
    ):
        assert not lora_utils.lora_sync_needs_sglang_miles(Namespace(**{**run, **other}))
