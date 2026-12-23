"""gpu-delta is reached through the custom mode and declares what core reads from it."""

from miles_gpu_delta.trainer.protocol import UpdateWeightFromGpuDelta

from miles.backends.training_utils.weight_update.protocol import get_weight_transfer_protocol_class
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.args.custom_view import ImmutableNamespace
from miles.utils.arguments import supports_partial_target_weight_update

_PATH = "miles_gpu_delta.trainer.protocol.UpdateWeightFromGpuDelta"


def _args():
    return ImmutableNamespace(
        train_backend="megatron",
        colocate=False,
        update_weight_transfer_mode="custom",
        http_lora_ship="path",
        custom_weight_transfer_protocol_path=CustomFunctionConfig(path=_PATH),
    )


def test_the_custom_path_resolves_to_the_gpu_delta_protocol():
    assert get_weight_transfer_protocol_class(_args()) is UpdateWeightFromGpuDelta


def test_core_retries_no_failed_sync_and_dispatches_partial_targets():
    assert UpdateWeightFromGpuDelta.supports_sender_failover is False
    assert supports_partial_target_weight_update(_args())
