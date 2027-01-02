"""The EP dispatcher's per-token row sum as a one-hot matmul, for a platform whose scatter serializes the rows.

AllGatherTokenDispatcher sums the C buffer rows of a microbatch onto the ep*T all-gathered tokens twice per MoE
block: the score-weighted expert outputs in the combine's forward and the gathered tokens' gradient in the dispatch's
backward. The stock sum is `zeros + index_add_` in f32. XLA on TPU lowers that index_add_ to one scatter that applies
the update rows one after another, so its time follows the row count, not the bytes (tpu7x, 2.4T trainer:
0.545 us per row, 20,480 rows = 10.65 ms per call, 8 calls a layer, 16 % of the pass).

`out = onehot[ep*T, C] @ rows[C, D]` is the same sum on the MXU: f32 accumulation, one rounding to `rows.dtype`,
every row of `out` written (a token without a buffer row is exactly +0.0), no scatter. The values differ from the
sequential f32 sum by f32 reassociation only. Cost: 2 * ep*T * C * D flop and a [ep*T, C] one-hot in `rows.dtype`
live for the call (5.5 TFLOP and 671 MB at the trace shape).

Plain torch, so it imports and tests on CPU; `Platform.moe_combine_onehot` decides where the dispatcher uses it.
"""

import torch


def onehot_sum(rows_CD: torch.Tensor, token_indices_C: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """`out[t] = sum of rows_CD[i] over i with token_indices_C[i] == t`: [num_tokens, D] in `rows_CD.dtype`."""
    every_M = torch.arange(num_tokens, dtype=token_indices_C.dtype, device=token_indices_C.device)
    # bf16 x bf16 -> bf16 accumulates in f32 on the MXU (and in torch's CPU and CUDA GEMMs) and rounds once
    onehot_MC = (every_M.unsqueeze(1) == token_indices_C.unsqueeze(0)).to(rows_CD.dtype)
    return onehot_MC @ rows_CD
