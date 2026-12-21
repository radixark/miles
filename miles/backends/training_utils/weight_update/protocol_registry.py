"""The one place a ``--update-weight-transfer-mode`` name becomes a protocol class path.

Paths, not classes: a protocol module imports its transport's dependencies, and argument
parsing must not.
"""

from argparse import Namespace

from miles.utils.args.custom_function import CustomFunctionConfig

_PROTOCOLS = "miles.backends.training_utils.weight_update.protocols"

EP_LOCAL_MODE = "ipc-ep-local"

_PROTOCOL_PATH_OF_MODE = {
    EP_LOCAL_MODE: f"{_PROTOCOLS}.cuda_ipc.UpdateWeightFromLocalExperts",
    "broadcast": f"{_PROTOCOLS}.broadcast.UpdateWeightFromDistributed",
    "broadcast_packed": f"{_PROTOCOLS}.broadcast.UpdateWeightFromDistributed",
    "p2p": f"{_PROTOCOLS}.p2p.UpdateWeightP2P",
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
    if mode == EP_LOCAL_MODE and not args.colocate:
        raise ValueError(f"{EP_LOCAL_MODE} requires --colocate")
    if mode == "broadcast_packed" and args.colocate:
        raise ValueError("broadcast_packed is a non-colocated weight transfer; drop --colocate or pick another mode")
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
    if args.colocate and mode != EP_LOCAL_MODE:
        return _COLOCATED_PROTOCOL_PATH
    if mode == CUSTOM_MODE:
        # still the raw path string while arguments are being validated
        return args.custom_weight_transfer_protocol_path
    if mode == "http-lora" and args.http_lora_ship == "tensors":
        return _HTTP_LORA_TENSORS_PROTOCOL_PATH
    return _PROTOCOL_PATH_OF_MODE[mode]
