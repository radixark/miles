"""Compare DSV4.1 candidate mask storage and application on one CUDA device.

Run python -m tests.manual.bench_dsv41_candidate_mask [seq_len ...].
Peak includes the resident mask and masking temporaries, excluding the shared
score tile. Timings cover one query chunk, excluding candidate selection.
"""

import sys

import torch

from miles_plugins.models.deepseek_v4_1.ops.indexer import INDEXER_QUERY_CHUNK, _mask_candidate_blocks_


def measure(scores, flags, block_size, *, expanded):
    baseline = torch.cuda.memory_allocated()
    mask = flags.repeat_interleave(block_size, dim=-1)[..., : scores.size(-1)] if expanded else flags
    chunk = mask[:, : scores.size(1)]

    def apply():
        if expanded:
            scores.masked_fill_(~chunk, -torch.inf)
        else:
            _mask_candidate_blocks_(scores, chunk, block_size)

    for _ in range(3):
        apply()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(10):
        apply()
    end.record()
    end.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline + (0 if expanded else flags.nbytes)
    return mask.untyped_storage().nbytes(), peak, start.elapsed_time(end) / 10


if __name__ == "__main__":
    torch.manual_seed(0)
    block_size = 8
    print("tokens mode mask_MiB peak_MiB ms_per_chunk")
    for length in map(int, sys.argv[1:] or [16384, 32768, 65536, 131072]):
        flags = torch.empty(1, length, -(-length // block_size), device="cuda", dtype=torch.bool).bernoulli_(0.5)
        scores = torch.zeros(1, min(length, INDEXER_QUERY_CHUNK), length, device="cuda", dtype=torch.float32)
        for expanded in (True, False):
            scores.zero_()
            size, peak, ms = measure(scores, flags, block_size, expanded=expanded)
            print(length, "expanded" if expanded else "block", size / 2**20, peak / 2**20, f"{ms:.3f}")
        del scores, flags
