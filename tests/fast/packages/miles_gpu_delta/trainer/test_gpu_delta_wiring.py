"""gpu-delta is reached through the custom mode and declares what core reads from it."""

import pytest
from miles_gpu_delta.trainer.protocol import UpdateWeightFromGpuDelta

from miles.backends.training_utils.weight_update.protocol import (
    get_weight_transfer_protocol_class,
    protocol_preserves_rollout_weights,
)
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.args.custom_view import ImmutableNamespace
from miles.utils.arguments import supports_partial_target_weight_update

_PATH = "miles_gpu_delta.trainer.protocol.UpdateWeightFromGpuDelta"


def _args(colocate=False):
    return ImmutableNamespace(
        train_backend="megatron",
        colocate=colocate,
        update_weight_transfer_mode="custom",
        http_lora_ship="path",
        custom_weight_transfer_protocol_path=CustomFunctionConfig(path=_PATH),
    )


@pytest.mark.parametrize("colocate", [False, True])
def test_the_custom_path_resolves_to_the_gpu_delta_protocol(colocate):
    args = _args(colocate=colocate)
    assert get_weight_transfer_protocol_class(args) is UpdateWeightFromGpuDelta
    assert protocol_preserves_rollout_weights(args) is True


def test_core_retries_no_failed_sync_and_dispatches_partial_targets():
    assert UpdateWeightFromGpuDelta.supports_sender_failover is False
    assert UpdateWeightFromGpuDelta.supports_colocate is True
    assert UpdateWeightFromGpuDelta.preserves_rollout_weights is True
    assert supports_partial_target_weight_update(_args())
