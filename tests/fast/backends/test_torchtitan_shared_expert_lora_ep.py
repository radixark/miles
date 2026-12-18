"""Two EP ranks hold one copy each of the shared-outer expert LoRA factors (torchtitan's FSDP puts every routed-expert
param on the expert-FSDP mesh, which spans no EP peers); the trainer must keep the copies equal."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("torchtitan")

_WORLD = 2


def _worker(rank: int, directory: str) -> None:
    from tests.fast.backends.test_torchtitan_inkling2_lora import _lora_config

    from miles.backends.torchtitan_utils.lora_experts import (
        SharedOuterLoRAGroupedLinear,
        all_reduce_shared_factor_grads,
        broadcast_shared_factors,
        shared_factors,
    )

    dist.init_process_group("gloo", init_method=f"file://{directory}/store", rank=rank, world_size=_WORLD)
    try:
        group = dist.group.WORLD
        # each EP rank initializes its own copy from its own RNG, as the trainer does
        torch.manual_seed(rank)
        model = _lora_config(Path(directory)).build()
        model.init_states()
        shared = shared_factors([model])
        per_expert = [
            (m.lora_b if m.num_linears > 1 else m.lora_a).weight.detach().clone()
            for m in model.modules()
            if isinstance(m, SharedOuterLoRAGroupedLinear)
        ]
        assert shared and len(shared) == len(per_expert)

        def rank0_equal(tensors) -> bool:
            gathered = [None] * _WORLD
            dist.all_gather_object(gathered, [t.detach().clone() for t in tensors])
            return all(torch.equal(a, b) for a, b in zip(gathered[0], gathered[1], strict=True))

        # gate/up lora_a is random at init, so the two copies start different
        assert not rank0_equal(shared)
        broadcast_shared_factors([model], group)
        assert rank0_equal(shared)
        after = [
            (m.lora_b if m.num_linears > 1 else m.lora_a).weight
            for m in model.modules()
            if isinstance(m, SharedOuterLoRAGroupedLinear)
        ]
        # per-expert factors belong to this rank's experts and are left alone
        assert all(torch.equal(a, b) for a, b in zip(per_expert, after, strict=True))

        # each rank's gradient covers only its own experts; the factor's gradient is their sum
        for param in shared:
            param.grad = torch.full_like(param, float(rank + 1))
        all_reduce_shared_factor_grads([model], group)
        assert all(torch.all(param.grad == 3.0) for param in shared)
        if rank == 0:
            print("PASS", flush=True)
    finally:
        dist.destroy_process_group()


def test_ep_ranks_share_one_copy_of_the_shared_expert_factors(tmp_path: Path) -> None:
    env = os.environ.copy()
    root = str(Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, __file__, "--worker", str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        mp.spawn(_worker, args=(sys.argv[2],), nprocs=_WORLD, join=True)
    else:
        raise SystemExit(pytest.main([__file__, "-v"]))
