import pytest

from miles.backends.training_utils.weight_update.protocol import (
    WeightTransferProtocol,
    get_weight_transfer_protocol,
    get_weight_transfer_protocol_class,
)
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.args.custom_view import ImmutableNamespace
from miles.utils.args.schema import BaseConfig
from miles.utils.function_registry import function_registry

_PLUGIN_PATH = "test_plugins.PluginProtocol"


class _PluginProtocol(WeightTransferProtocol):
    def connect(self, *args, **kwargs):
        raise NotImplementedError

    def send_bucket(self, bucket):
        raise NotImplementedError


class _ColocatedPluginProtocol(_PluginProtocol):
    supports_colocate = True


def _args(mode, *, colocate=False, http_lora_ship="path", plugin=None):
    return ImmutableNamespace(
        train_backend="megatron",
        colocate=colocate,
        update_weight_transfer_mode=mode,
        http_lora_ship=http_lora_ship,
        custom_weight_transfer_protocol_path=plugin,
    )


@pytest.mark.parametrize(
    "mode,colocate,http_lora_ship,expected",
    [
        ("broadcast", False, "path", "broadcast.UpdateWeightFromDistributed"),
        ("broadcast_packed", False, "path", "broadcast.UpdateWeightFromDistributed"),
        ("p2p", False, "path", "p2p.UpdateWeightP2P"),
        ("disk-delta", False, "path", "delta.UpdateWeightFromDiskDelta"),
        ("ici", False, "path", "ici.UpdateWeightFromIci"),
        ("tpu-sync", False, "path", "tpu_sync.UpdateWeightTpuSync"),
        ("http-lora", False, "path", "http_lora.UpdateWeightHttpLoraPath"),
        ("http-lora", False, "tensors", "http_lora.UpdateWeightHttpLoraTensors"),
        ("broadcast", True, "path", "cuda_ipc.UpdateWeightFromTensor"),
        ("p2p", True, "path", "cuda_ipc.UpdateWeightFromTensor"),
        ("disk-delta", True, "tensors", "cuda_ipc.UpdateWeightFromTensor"),
    ],
)
def test_each_mode_selects_the_protocol_it_selected_before_the_registry(mode, colocate, http_lora_ship, expected):
    protocol_class = get_weight_transfer_protocol_class(_args(mode, colocate=colocate, http_lora_ship=http_lora_ship))

    assert issubclass(protocol_class, WeightTransferProtocol)
    assert f"{protocol_class.__module__.rpartition('.')[2]}.{protocol_class.__name__}" == expected


def test_custom_mode_builds_the_class_the_path_names():
    args = _args("custom", plugin=CustomFunctionConfig(path=_PLUGIN_PATH))

    with function_registry.temporary(_PLUGIN_PATH, _PluginProtocol):
        protocol = get_weight_transfer_protocol(args)

    assert type(protocol) is _PluginProtocol
    assert protocol.args.update_weight_transfer_mode == "custom"


def test_a_custom_protocol_reads_the_flags_its_config_class_declared():
    """Argument resolution moves those flags off args, so the protocol must get them back with the run's args."""

    class PluginConfig(BaseConfig):
        plugin_frame_bytes: int = 4

    plugin = CustomFunctionConfig(path=_PLUGIN_PATH, config=PluginConfig(plugin_frame_bytes=8))

    with function_registry.temporary(_PLUGIN_PATH, _PluginProtocol):
        protocol = get_weight_transfer_protocol(_args("custom", plugin=plugin))

    assert protocol.args.plugin_frame_bytes == 8
    assert protocol.args.train_backend == "megatron"


@pytest.mark.parametrize(
    "mode,plugin",
    [("custom", None), ("broadcast", CustomFunctionConfig(path=_PLUGIN_PATH))],
)
def test_custom_mode_and_the_protocol_path_are_rejected_without_each_other(mode, plugin):
    with pytest.raises(ValueError, match="must be set together"):
        get_weight_transfer_protocol_class(_args(mode, plugin=plugin))


def test_a_custom_protocol_without_colocate_support_is_rejected():
    args = _args("custom", colocate=True, plugin=CustomFunctionConfig(path=_PLUGIN_PATH))

    with function_registry.temporary(_PLUGIN_PATH, _PluginProtocol), pytest.raises(
        ValueError, match="does not support --colocate"
    ):
        get_weight_transfer_protocol_class(args)


def test_a_custom_protocol_declaring_colocate_support_runs_under_colocate():
    args = _args("custom", colocate=True, plugin=CustomFunctionConfig(path=_PLUGIN_PATH))

    with function_registry.temporary(_PLUGIN_PATH, _ColocatedPluginProtocol):
        protocol = get_weight_transfer_protocol(args)

    assert type(protocol) is _ColocatedPluginProtocol
    assert protocol.args.colocate is True


def test_a_path_that_is_not_a_protocol_class_is_rejected():
    args = _args("custom", plugin=CustomFunctionConfig(path=_PLUGIN_PATH))

    with function_registry.temporary(_PLUGIN_PATH, dict), pytest.raises(AssertionError, match="not a WeightTransfer"):
        get_weight_transfer_protocol_class(args)


def test_tpu_sync_does_not_resend_a_failed_sync_from_another_cell():
    """Its receivers cannot continue under a new sender, so the controller must not retry elsewhere."""
    assert get_weight_transfer_protocol_class(_args("tpu-sync")).supports_sender_failover is False
