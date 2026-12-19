"""Qwen3.8-Next PLE under sequence parallelism: the full-sequence op's grads match a single-rank run.

Two gloo ranks on CPU. The op stands in for the PLE increment: a causal depthwise conv over the token axis with the
model's shape (kernel 4, dilation 3, so a row reads 9 rows back) plus the residual, with a trainable conv weight
marked ``sequence_parallel`` like ple.py's. Each rank holds a 12-row shard of a 24-row sequence.

Checked against one full-sequence run in the same process:
  - apply_full_sequence: every rank's input grad equals the reference rows, and the TP sum of the conv weight grads
    (what Megatron does for ``sequence_parallel`` params) equals the reference weight grad;
  - the old shape (gather with tensor_parallel_output_grad=False + slice) drops rank 0's cross-boundary grad;
  - the scatter-on-output shape gets the input grad right but doubles the summed weight grad at TP 2.
"""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tests.fast.dist_utils import init_gloo, run_multiprocess

WORLD = 2
LOCAL, HIDDEN, KERNEL, DILATION = 12, 4, 4, 3


def _op(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Causal depthwise conv over dim 0 of ``x`` [T, 1, H] with ``w`` [H, 1, K], plus the residual."""
    t = x.permute(1, 2, 0)  # [1, H, T]
    pad = (KERNEL - 1) * DILATION
    y = F.conv1d(F.pad(t, (pad, 0)), w, dilation=DILATION, groups=HIDDEN)
    return x + y.permute(2, 0, 1)


def _inputs():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(WORLD * LOCAL, 1, HIDDEN, generator=g, dtype=torch.float64)
    w = torch.randn(HIDDEN, 1, KERNEL, generator=g, dtype=torch.float64)
    up = torch.randn(WORLD * LOCAL, 1, HIDDEN, generator=g, dtype=torch.float64)  # d_loss / d_out
    return x, w, up


def _reference():
    x, w, up = _inputs()
    x, w = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    (_op(x, w) * up).sum().backward()
    return x.grad, w.grad


def _sharded(rank: int, shape: str):
    from megatron.core.tensor_parallel.mappings import (
        gather_from_sequence_parallel_region,
        scatter_to_sequence_parallel_region,
    )

    from miles_plugins.models.qwen3_8_next.ops.sp_full_seq import apply_full_sequence

    group = dist.group.WORLD
    x, w, up = _inputs()
    rows = slice(rank * LOCAL, (rank + 1) * LOCAL)
    x_local = x[rows].clone().requires_grad_(True)
    w = w.clone().requires_grad_(True)
    if shape == "fixed":
        out = apply_full_sequence(x_local, lambda full: _op(full, w), rank=rank, group=group)
    elif shape == "old":
        full = gather_from_sequence_parallel_region(x_local, tensor_parallel_output_grad=False, group=group)
        out = _op(full, w)[rows]
    elif shape == "scatter":
        full = gather_from_sequence_parallel_region(x_local, tensor_parallel_output_grad=False, group=group)
        out = scatter_to_sequence_parallel_region(_op(full, w), group=group)
    else:
        raise ValueError(shape)
    (out * up[rows]).sum().backward()
    w_sum = w.grad.clone()
    dist.all_reduce(w_sum, group=group)  # Megatron's TP all-reduce of sequence_parallel param grads
    return x_local.grad, w_sum, rows


def _worker(rank: int, world_size: int, port: int) -> None:
    # CPU only: megatron.core mappings allocate their outputs on torch.cuda.current_device(); point it at the CPU
    torch.cuda.current_device = lambda: "cpu"
    init_gloo(rank, world_size, port=port)
    try:
        ref_x, ref_w = _reference()

        gx, gw, rows = _sharded(rank, "fixed")
        torch.testing.assert_close(gx, ref_x[rows], rtol=0, atol=1e-12)
        torch.testing.assert_close(gw, ref_w, rtol=0, atol=1e-12)

        gx, gw, rows = _sharded(rank, "old")
        torch.testing.assert_close(gw, ref_w, rtol=0, atol=1e-12)  # param grads were right
        if rank == 0:  # its last 9 rows miss the grad of rank 1's first 9 outputs
            lost = (KERNEL - 1) * DILATION
            assert not torch.allclose(gx[-lost:], ref_x[rows][-lost:])
            torch.testing.assert_close(gx[:-lost], ref_x[rows][:-lost], rtol=0, atol=1e-12)
        else:
            torch.testing.assert_close(gx, ref_x[rows], rtol=0, atol=1e-12)

        gx, gw, rows = _sharded(rank, "scatter")
        torch.testing.assert_close(gx, ref_x[rows], rtol=0, atol=1e-12)
        torch.testing.assert_close(gw, world_size * ref_w, rtol=0, atol=1e-12)
    finally:
        dist.destroy_process_group()


def test_ple_sp_full_sequence_grads_match_single_rank():
    run_multiprocess(_worker, world_size=WORLD)
