import importlib

import pytest
import torch

from miles.kernels.attention.dsa.indexer import causal_ranges
from miles_plugins.models.cp_utils import zigzag_gather_layout

sparse_attention_module = importlib.import_module("miles.kernels.attention.dsa.sparse_attention")


def _zigzag_shard(segments, cp_rank, cp_size):
    """Rank ``cp_rank``'s rows of the packed stream ``arange(sum(segments))``: per segment, chunks ``r`` and
    ``2 * cp_size - 1 - r`` of ``2 * cp_size``, or its contiguous ``1 / cp_size`` when not divisible by that."""
    rows, start = [], 0
    for length in segments:
        if length % (2 * cp_size) == 0:
            half = length // (2 * cp_size)
            back = 2 * cp_size - 1 - cp_rank
            rows += [*range(start + cp_rank * half, start + (cp_rank + 1) * half)]
            rows += [*range(start + back * half, start + (back + 1) * half)]
        else:
            part = length // cp_size
            rows += [*range(start + cp_rank * part, start + (cp_rank + 1) * part)]
        start += length
    return torch.tensor(rows)


@pytest.mark.parametrize("cp_size,segments", [(2, [8, 4, 12, 2]), (4, [16, 8, 4]), (2, [4])])
def test_gathered_shards_reassemble_the_packed_stream(cp_size, segments):
    cu_seqlens = torch.tensor([0, *torch.tensor(segments).cumsum(0).tolist()], dtype=torch.int32)
    shards = [_zigzag_shard(segments, rank, cp_size) for rank in range(cp_size)]
    gathered = torch.cat(shards)
    full_starts, full_ends = causal_ranges(cu_seqlens)
    for rank, shard in enumerate(shards):
        gather_order, positions = zigzag_gather_layout(cu_seqlens, rank, cp_size, shard.numel())
        assert torch.equal(gathered.index_select(0, gather_order), torch.arange(sum(segments)))
        assert torch.equal(positions, shard)
        starts, ends = causal_ranges(cu_seqlens, positions)
        assert torch.equal(starts, full_starts.index_select(0, positions))
        assert torch.equal(ends, full_ends.index_select(0, positions))


@pytest.mark.parametrize(
    "has_legacy,arch_major,expected",
    [(True, 9, {"use_legacy": True}), (True, 10, {}), (False, 9, {})],
)
def test_flash_mla_legacy_kwargs_gates_on_hopper_and_wheel_support(monkeypatch, has_legacy, arch_major, expected):
    monkeypatch.setattr(sparse_attention_module, "_FLASH_MLA_HAS_LEGACY", has_legacy)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (arch_major, 0))
    assert sparse_attention_module._flash_mla_legacy_kwargs(torch.device("cpu")) == expected
