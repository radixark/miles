"""Apply a token-mixing op to the full sequence under sequence parallelism and keep this rank's rows.

The PLE increment mixes tokens: a causal depthwise conv over the token axis (ple.py, kernel
``ple_conv_kernel_size`` = 4, dilation ``ple_conv_dilation`` or the n-gram size = 3), so each output row reads its own
row and the rows 3, 6 and 9 positions back. Under SP the first 9 rows of rank r's shard depend on the last 9 rows of
rank r-1's shard.

Forward: all-gather the sequence, apply the op, keep this rank's rows. Backward: each rank's input rows need the grad
from EVERY rank's output rows, so the gather's backward must be a reduce-scatter (``tensor_parallel_output_grad=True``).
With ``tensor_parallel_output_grad=False`` the backward is a plain split: each rank keeps only the grad of its own
outputs for its own rows, and the cross-boundary terms (rank r+1's outputs -> rank r's last 9 rows) are dropped.

Why not ``gather(tensor_parallel_output_grad=False)`` + ``scatter_to_sequence_parallel_region`` on the output: that
scatter's backward all-gathers d_out, so every rank backprops the FULL sequence and every trainable parameter inside
the op gets the full-sequence grad on every rank. The PLE parameters are marked ``sequence_parallel`` (ple.py sets it
on the norms and the conv weight; Megatron's ``TELinear`` sets it on ``parallel_mode="duplicated"`` weights such as
the key / value projections), and Megatron all-reduces those grads over the TP group expecting per-rank partial
grads, so that shape would scale them by the TP size. The reduce-scatter shape keeps per-rank partial parameter grads
(their TP sum is the full grad) and gives every rank the full input grad.
"""

from collections.abc import Callable

import torch
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region


def apply_full_sequence(
    hidden_states: torch.Tensor,
    fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    rank: int,
    group,
) -> torch.Tensor:
    """``fn`` on the SP-gathered sequence (dim 0), sliced back to this rank's ``hidden_states.shape[0]`` rows."""
    local = hidden_states.shape[0]
    full = gather_from_sequence_parallel_region(hidden_states, tensor_parallel_output_grad=True, group=group)
    out = fn(full)
    if out.shape[0] != full.shape[0]:
        raise RuntimeError(f"full-sequence op changed the token count: {full.shape[0]} -> {out.shape[0]}")
    return out[rank * local : (rank + 1) * local]
