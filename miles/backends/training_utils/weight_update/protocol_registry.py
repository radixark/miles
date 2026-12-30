"""The one place a ``--update-weight-transfer-mode`` name becomes a protocol class path.

Paths, not classes: a protocol module imports its transport's dependencies, and argument
parsing must not.
"""

from argparse import Namespace
from collections.abc import Callable

from miles.backends.training_utils.weight_update.protocols.modelexpress import UpdateWeightFromModelExpress
from miles.utils.args.custom_function import CustomFunctionConfig

_PROTOCOLS = "miles.backends.training_utils.weight_update.protocols"

_PROTOCOL_PATH_OF_MODE: dict[str, str | Callable[[Namespace], str]] = {
    "broadcast": f"{_PROTOCOLS}.broadcast.UpdateWeightFromDistributed",
    "broadcast_packed": f"{_PROTOCOLS}.broadcast.UpdateWeightFromDistributed",
    "p2p": f"{_PROTOCOLS}.p2p.UpdateWeightP2P",
    "modelexpress": UpdateWeightFromModelExpress.protocol_path,
    "disk-delta": f"{_PROTOCOLS}.delta.UpdateWeightFromDiskDelta",
    "ici": f"{_PROTOCOLS}.ici.UpdateWeightFromIci",
    "tpu-sync": f"{_PROTOCOLS}.tpu_sync.UpdateWeightTpuSync",
    "http-lora": f"{_PROTOCOLS}.http_lora.UpdateWeightHttpLoraPath",
}
_HTTP_LORA_TENSORS_PROTOCOL_PATH = f"{_PROTOCOLS}.http_lora.UpdateWeightHttpLoraTensors"
_COLOCATED_PROTOCOL_PATH = f"{_PROTOCOLS}.cuda_ipc.UpdateWeightFromTensor"

CUSTOM_MODE = "custom"
WEIGHT_TRANSFER_MODES = (*_PROTOCOL_PATH_OF_MODE, CUSTOM_MODE)


def validate_weight_transfer_mode(args: Namespace) -> None:
    mode = args.update_weight_transfer_mode
    if mode not in WEIGHT_TRANSFER_MODES:
        raise ValueError(f"Unknown --update-weight-transfer-mode {mode!r}")
    if mode in ("broadcast_packed", "modelexpress") and args.colocate:
        raise ValueError(f"{mode} is a non-colocated weight transfer; drop --colocate or pick another mode")
    if (mode == CUSTOM_MODE) != (args.custom_weight_transfer_protocol_path is not None):
        raise ValueError(
            f"--update-weight-transfer-mode {CUSTOM_MODE} and --custom-weight-transfer-protocol-path "
            "must be set together"
        )
    if mode == CUSTOM_MODE and args.colocate:
        raise ValueError("--colocate transfers weights over CUDA IPC; a custom weight transfer protocol would not run")


def get_weight_transfer_protocol_path(args: Namespace) -> str | CustomFunctionConfig:
    validate_weight_transfer_mode(args)
    mode = args.update_weight_transfer_mode
    if args.colocate:
        return _COLOCATED_PROTOCOL_PATH
    if mode == CUSTOM_MODE:
        # still the raw path string while arguments are being validated
        return args.custom_weight_transfer_protocol_path
    if mode == "http-lora" and args.http_lora_ship == "tensors":
        return _HTTP_LORA_TENSORS_PROTOCOL_PATH
    path = _PROTOCOL_PATH_OF_MODE[mode]
    return path(args) if callable(path) else path
