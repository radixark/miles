from argparse import Namespace
from collections.abc import Callable, Iterator
from unittest.mock import patch

import pytest
import torch

from miles.backends.training_utils.weight_update.protocols import cuda_ipc
from miles.backends.training_utils.weight_update.protocols.cuda_ipc import UpdateWeightFromTensor
from miles.utils.lora.utils import lora_sync_sends_base


@pytest.fixture
def colocated_protocol(monkeypatch: pytest.MonkeyPatch) -> Callable[..., UpdateWeightFromTensor]:
    monkeypatch.setattr(cuda_ipc.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(cuda_ipc.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(cuda_ipc.dist, "new_group", lambda ranks, backend: object())

    def create(*, backup: bool, checker: bool, offload: bool) -> UpdateWeightFromTensor:
        args = Namespace(
            rollout_num_gpus_per_engine=1,
            lora_rank=8,
            lora_adapter_path=None,
            lora_base_cpu_backup=backup,
            lora_train_only=False,
            colocate=True,
            offload_rollout=offload,
            check_weight_update_equal=checker,
        )
        args.lora_sync_sends_base = lora_sync_sends_base(args)
        return UpdateWeightFromTensor(args)

    return create


@pytest.fixture
def allocator_settings() -> Iterator[list[str]]:
    """Every allocator settings string the process is given, the last one current. Stands in for torch's
    binding, which the older torch of CPU CI lacks, and keeps a test off this process's real allocator."""
    applied = [""]
    with (
        patch.object(torch._C, "_accelerator_getAllocatorSettings", lambda: applied[-1], create=True),
        patch.object(torch._C, "_accelerator_setAllocatorSettings", applied.append, create=True),
    ):
        yield applied
