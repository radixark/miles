"""Hand a colocated trainer pod's GPUs to the inference pods paired with it, in the trainer's own order.

CUDA-only: the chart wraps a command in it only for the trainer and the gated inference pods of a Kubernetes
``--colocate`` run, which needs CUDA IPC between them.

The device plugin may give the trainer pod any cards of its node, e.g. host cards 1 and 5. The inference pod holds
no GPUs and sees the whole node, so its ``cuda:i`` is that card only if it limits CUDA to the trainer's cards in the
trainer's order, since a CUDA IPC handle names its card by ordinal. ``publish`` runs in the trainer pod before its
command: it waits until the previous tenant of its cards has left them, then writes their UUIDs in CUDA order to the
node's shared ``/dev/shm``, which both pods mount for CUDA IPC anyway. ``attach`` runs in the inference pod before its
command: it reads that file, sets ``CUDA_VISIBLE_DEVICES`` to the cards' host indices, and checks that CUDA now sees
exactly them, in order. Both then exec the command.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType

from miles.utils.workers.env_vars import PAIRED_TRAINER_UID_ENV_VAR, POD_UID_ENV_VAR

_DEVICES_DIR = Path("/dev/shm/miles-colocate")

# An idle H200 reports about 0.6 GiB used before any process opens a context on it; one CUDA context adds about
# 0.6 GiB more, so a card above this still holds the previous tenant's process.
IDLE_USED_BYTES = 1 << 30
_FREE_TIMEOUT_SECONDS = 300.0
_PUBLISH_TIMEOUT_SECONDS = 3600.0
_POLL_SECONDS = 1.0


def devices_file(*, trainer_pod_uid: str) -> Path:
    return _DEVICES_DIR / f"{trainer_pod_uid}.json"


def publish(*, trainer_pod_uid: str) -> list[str]:
    _wait_until_idle(_used_bytes_of_visible_cards, timeout=_FREE_TIMEOUT_SECONDS)
    uuids = _cuda_uuids()
    path = devices_file(trainer_pod_uid=trainer_pod_uid)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(f".{os.getpid()}.tmp")
    staged.write_text(json.dumps(uuids))
    os.replace(staged, path)
    _log(f"published {uuids} to {path}")
    return uuids


def attach(*, trainer_pod_uid: str) -> dict[str, str]:
    path = devices_file(trainer_pod_uid=trainer_pod_uid)
    uuids = json.loads(_wait_for_file(path, timeout=_PUBLISH_TIMEOUT_SECONDS).read_text())
    env = visible_devices_env(uuids, host_index_of=_host_index_of)
    os.environ.update(env)
    seen = _cuda_uuids()
    assert seen == uuids, (
        f"CUDA in this pod sees {seen} under {env}, not the paired trainer's cards {uuids} in its order; a CUDA IPC "
        f"handle the trainer sends would open on another card, possibly another job's"
    )
    _log(f"attached to {uuids} as {env}")
    return env


def visible_devices_env(uuids: Sequence[str], *, host_index_of: Callable[[str], int]) -> dict[str, str]:
    # SGLang reads CUDA_VISIBLE_DEVICES as NVML indices in PCI bus order, so it gets integers, not UUIDs.
    return {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": ",".join(str(host_index_of(uuid)) for uuid in uuids),
    }


def _wait_until_idle(used_bytes: Callable[[], list[int]], *, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while max(current := used_bytes()) > IDLE_USED_BYTES:
        assert time.monotonic() < deadline, (
            f"this pod's cards still hold {[used >> 20 for used in current]} MiB after {timeout:.0f}s: a process "
            f"of the job that held them before, likely an inference pod that has not exited, is still on them"
        )
        time.sleep(_POLL_SECONDS)


def _wait_for_file(path: Path, *, timeout: float) -> Path:
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert time.monotonic() < deadline, (
            f"the paired trainer pod published no cards at {path} within {timeout:.0f}s; it is not running on "
            f"this node, or its prepare command has not finished"
        )
        time.sleep(_POLL_SECONDS)
    return path


def _nvml() -> ModuleType:
    import pynvml  # deferred like miles' other NVML readers: not a dependency the CPU-only paths install

    pynvml.nvmlInit()
    return pynvml


def _used_bytes_of_visible_cards() -> list[int]:
    nvml = _nvml()
    return [
        nvml.nvmlDeviceGetMemoryInfo(nvml.nvmlDeviceGetHandleByIndex(index)).used
        for index in range(nvml.nvmlDeviceGetCount())
    ]


def _host_index_of(uuid: str) -> int:
    nvml = _nvml()
    return nvml.nvmlDeviceGetIndex(nvml.nvmlDeviceGetHandleByUUID(uuid))


def _cuda_uuids() -> list[str]:
    import torch  # deferred: CUDA must not start before attach sets CUDA_VISIBLE_DEVICES

    return [_as_nvml_uuid(torch.cuda.get_device_properties(index).uuid) for index in range(torch.cuda.device_count())]


def _as_nvml_uuid(uuid: object) -> str:
    text = str(uuid)
    return text if text.startswith("GPU-") else f"GPU-{text}"


def _log(message: str) -> None:
    print(f"[colocate-devices] {message}", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["publish", "attach"])
    parser.add_argument("command", nargs=argparse.REMAINDER, help="the command to exec afterwards, after --")
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    assert command, "nothing to exec after the devices step"

    if args.action == "publish":
        publish(trainer_pod_uid=os.environ[POD_UID_ENV_VAR])
    else:
        attach(trainer_pod_uid=os.environ[PAIRED_TRAINER_UID_ENV_VAR])
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
