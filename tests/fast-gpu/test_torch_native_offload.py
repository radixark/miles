import torch
import torch.distributed as dist
import torch.nn as nn
from tests.ci.ci_register import register_cuda_ci, register_rocm_ci
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

from miles.backends.training_utils.torch_native.offload import move_train_state

register_cuda_ci(
    est_time=60, suite="stage-b-2-gpu-h200", labels=["fsdp", "torchtitan"], hardware=["hopper"], num_gpus=2
)
register_rocm_ci(est_time=60, suite="stage-c-2-gpu-mi350", labels=["fsdp", "torchtitan"])


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _train_state(model: nn.Module, optimizer: torch.optim.Optimizer) -> list[torch.Tensor]:
    tensors = [_local(param) for param in model.parameters()]
    for state in optimizer.state.values():
        tensors += [_local(value) for value in state.values() if isinstance(value, torch.Tensor) and value.dim() > 0]
    return tensors


def test_offload_round_trips_fsdp_state_through_pinned_host_memory(monkeypatch):
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29541")
    dist.init_process_group("nccl", rank=0, world_size=1)
    try:
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(64, 64, bias=False), nn.Linear(64, 64, bias=False)).cuda()
        fully_shard(model, mesh=init_device_mesh("cuda", (1,)))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        inputs = torch.randn(4, 64, device="cuda")
        model(inputs).pow(2).mean().backward()
        optimizer.step()
        before = [tensor.detach().cpu().clone() for tensor in _train_state(model, optimizer)]

        move_train_state([model], [optimizer], to_host=True)
        offloaded = _train_state(model, optimizer)
        assert all(tensor.device.type == "cpu" and tensor.is_pinned() for tensor in offloaded)
        assert all(isinstance(param, DTensor) for param in model.parameters())

        move_train_state([model], [optimizer], to_host=False)
        restored = _train_state(model, optimizer)
        assert all(tensor.device.type == "cuda" for tensor in restored)
        assert all(torch.equal(a, b.cpu()) for a, b in zip(before, restored, strict=True))

        model(inputs).pow(2).mean().backward()
        optimizer.step()
    finally:
        dist.destroy_process_group()


def _uneven_round_trip(rank: int, port: int) -> None:
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    try:
        torch.cuda.set_device(rank)
        torch.manual_seed(0)
        # 3 rows over 2 ranks: rank 1 holds 1 row of a 2-row padded shard, which FSDP2's _apply re-pads on the host
        model = nn.Linear(64, 3, bias=False).cuda()
        fully_shard(model, mesh=init_device_mesh("cuda", (2,)))
        before = model.weight.full_tensor().cpu()

        # queue GPU work ahead of the device-to-host copy, so a non-blocking copy is still pending when _apply
        # re-pads from the pinned buffer
        busy = torch.randn(4096, 4096, device="cuda")
        for _ in range(50):
            busy = busy @ busy
            busy = busy / busy.norm()
        move_train_state([model], [], to_host=True)
        move_train_state([model], [], to_host=False)

        assert torch.equal(model.weight.full_tensor().cpu(), before)
    finally:
        dist.destroy_process_group()


def test_offload_round_trips_unevenly_sharded_fsdp_params():
    import torch.multiprocessing as mp

    mp.spawn(_uneven_round_trip, args=(29542,), nprocs=2, join=True)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
