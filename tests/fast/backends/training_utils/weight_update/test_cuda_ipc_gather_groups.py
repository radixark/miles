from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from tests.ci.ci_register import register_cpu_ci
from tests.fast.dist_utils import init_gloo, run_multiprocess

from miles.backends.training_utils.weight_update.protocols import cuda_ipc

register_cpu_ci(est_time=30, suite="stage-b-cpu", labels=["weight-update"])

_WORLD_SIZE = 3


class _RecordingEngine:
    def __init__(self) -> None:
        self.payloads: list[list[str]] = []

    async def update_weights_from_tensor(self, *, serialized_named_tensors: list[str], **kwargs) -> dict:
        self.payloads.append(serialized_named_tensors)
        return {"success": True}


class _FakeFlattenedTensorBucket:
    supports_multi_dtypes = True

    def __init__(self, named_tensors: list[tuple[str, torch.Tensor]]) -> None:
        pass

    def get_flattened_tensor(self) -> None:
        return None

    def get_metadata(self) -> None:
        return None


def _update_every_layout(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    args = Namespace(rollout_num_gpus_per_engine=2, check_weight_update_equal=False, lora_sync_sends_base=False)
    parallel_state = SimpleNamespace(
        intra_dp_cp=SimpleNamespace(rank=0), tp=SimpleNamespace(rank=rank), pp=SimpleNamespace(rank=0)
    )
    protocol = cuda_ipc.UpdateWeightFromTensor(args)
    with (
        patch.object(cuda_ipc, "lora_rollout_enabled", return_value=False),
        patch.object(cuda_ipc, "create_rollout_cell_updaters", return_value={}),
        patch.object(cuda_ipc, "FlattenedTensorBucket", _FakeFlattenedTensorBucket),
        patch.object(cuda_ipc.MultiprocessingSerializer, "serialize", lambda data, output_str: f"rank{rank}"),
    ):
        # (GPU offset, GPU count) of each engine: two sizes, a leading placeholder, then one engine on every GPU.
        for layout in ([(0, 1), (1, 2)], [(1, 2)], [(0, 3)]):
            engines = [_RecordingEngine() for _ in layout]
            protocol.connect(
                engines,
                engine_gpu_counts=[count for _, count in layout],
                engine_gpu_offsets=[offset for offset, _ in layout],
                engine_cell_ids=[f"cell-{i}" for i in range(len(layout))],
                parallel_state=parallel_state,
                placement=cuda_ipc.UpdateWeightFromTensor.required_placement,
                selector="all",
            )
            if protocol.is_sender:
                protocol.send_bucket([("weight", torch.zeros(1))])

            for engine, (offset, count) in zip(engines, layout, strict=True):
                expected = [[f"rank{r}" for r in range(offset, offset + count)]] if rank == offset else []
                assert engine.payloads == expected, f"{layout=} {rank=}"
            # The world group, plus this rank's gather group if an engine covers it.
            assert len(dist.distributed_c10d._world.pg_map) == 1 + protocol.is_sender, f"{layout=} {rank=}"
    dist.destroy_process_group()


def test_each_engine_gets_one_payload_from_each_of_its_gpus() -> None:
    """SGLang refuses an update that does not hold one payload per engine rank."""
    run_multiprocess(_update_every_layout, world_size=_WORLD_SIZE)
