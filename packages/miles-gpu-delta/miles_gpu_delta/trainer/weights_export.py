"""The gpu-delta engine weights format: a step's weights as one XOR publication against --hf-checkpoint."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from miles.backends.training_utils.weight_update.weights_export import EngineWeightsWriter, WeightsExport

if TYPE_CHECKING:
    from miles_gpu_delta.trainer.protocol import UpdateWeightFromGpuDelta

GPU_DELTA_FORMAT = "gpu-delta"
_ROOT_FILES = ("manifest.json", "READY.json")


class GpuDeltaWeightsWriter(EngineWeightsWriter):
    """Encodes the weights the update committed against the anchor when the update ends, from the snapshot the
    protocol already holds, so no bucket is needed and no second export runs."""

    consumes_buckets = False

    def __init__(self, protocol: UpdateWeightFromGpuDelta, path: Path) -> None:
        self.path = path
        self._protocol = protocol
        self._export: WeightsExport | None = None

    def add(self, index: int, bucket: Sequence[tuple[str, torch.Tensor]]) -> None:
        pass

    def close(self, *, failed: BaseException | None = None) -> None:
        if failed is not None:
            self._export = _failed(failed)
            return
        try:
            self._protocol.publish_committed_weights(self.path)
        # every rank raises together (each phase gathers its errors), and the engines already took this update
        except Exception as error:
            self._export = _failed(error)
            return
        files = {name: name for name in _ROOT_FILES} if dist.get_rank() == 0 else {}
        self._export = WeightsExport(state="saved", files=files, error=None, format=GPU_DELTA_FORMAT)

    def poll(self, *, wait: bool) -> WeightsExport:
        assert self._export is not None, "polled before the update closed its writer"
        return self._export


def _failed(error: BaseException) -> WeightsExport:
    return WeightsExport(state="failed", files={}, error=repr(error), format=GPU_DELTA_FORMAT)
