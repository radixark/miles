import torch
import torch.distributed as dist
from tests.fast.dist_utils import init_gloo, run_multiprocess

from miles.utils.distributed_utils import distributed_masked_whiten


def _worker_whiten(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    try:
        # Unequal numbers of valid tokens across ranks, with a masked outlier.
        mask = torch.tensor([True] * 7 + [False])
        for last, dtype in (
            (0.9, torch.float32),
            (0.9001, torch.float32),
            (0.901, torch.float16),
            (0.9, torch.float16),
        ):
            values = torch.tensor([0.9] * 6 + [last, 10.0], dtype=dtype)
            local_mask = mask.chunk(world_size)[rank]
            actual = distributed_masked_whiten(values.chunk(world_size)[rank], local_mask)

            valid = values[mask].double()
            expected = (values.double() - valid.mean()) * torch.rsqrt(valid.var() + 1e-8)
            limit = torch.finfo(dtype).max
            torch.testing.assert_close(actual, expected.chunk(world_size)[rank].clamp(-limit, limit).to(dtype))
    finally:
        dist.destroy_process_group()


def test_distributed_whitening_of_nearly_constant_advantages() -> None:
    run_multiprocess(_worker_whiten)
