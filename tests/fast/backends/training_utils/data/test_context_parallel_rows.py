import torch

from miles.backends.training_utils.data.context_parallel import (
    allgather_cp_rows,
    natural_to_local_cp_rows,
    scatter_cp_rows,
)


def test_rows_on_another_context_parallel_rank_are_skipped():
    """natural_to_local_cp_rows marks a row held elsewhere with -1; indexing with it would overwrite the last token."""
    decoder_input = torch.zeros(4, 1, 2)
    rows = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])

    merged = scatter_cp_rows(decoder_input, rows, torch.tensor([-1, 2, -1]), sp_rank=0)

    assert merged[:, 0, 0].tolist() == [0.0, 0.0, 2.0, 0.0]
    assert decoder_input.abs().sum() == 0


def test_only_the_rows_in_this_sequence_parallel_window_are_written():
    """Rank 1 of a sequence-parallel pair holds packed tokens 4..7; the other rows belong to rank 0."""
    decoder_input = torch.zeros(4, 1, 2)
    rows = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])

    merged = scatter_cp_rows(decoder_input, rows, torch.tensor([3, 4, 6]), sp_rank=1)

    assert merged[:, 0, 0].tolist() == [2.0, 0.0, 3.0, 0.0]


def test_the_producer_and_the_consumer_agree_on_the_sentinel():
    """A token on the other CP rank comes out of natural_to_local_cp_rows as -1 and never reaches decoder_input."""
    positions = natural_to_local_cp_rows(torch.arange(8), sample_start=0, sample_end=8, cp_size=2, cp_rank=0)
    rows = torch.arange(8, dtype=torch.float).view(8, 1) + 1

    merged = scatter_cp_rows(torch.zeros(4, 1, 1), rows, positions, sp_rank=0)

    # Rank 0 holds chunks 0 and 3 of the zigzag layout: tokens 0, 1, 6, 7.
    assert positions.tolist() == [0, 1, -1, -1, -1, -1, 2, 3]
    assert merged[:, 0, 0].tolist() == [1.0, 2.0, 7.0, 8.0]


def test_allgather_ranks_together_write_what_one_unsharded_stream_writes():
    """Each allgather CP rank keeps the rows of its own chunk; stacked, they equal the unsharded placement."""
    hidden = 2
    # Sample 0 holds tokens 0..4 with image rows at 2..4; sample 1 starts at token 5 with image rows at 0..1.
    # Seven tokens pad to eight, so two ranks hold four rows each and the image at 2..4 spans both of them.
    samples = [(0, [2, 3, 4]), (5, [0, 1])]
    padded_len, cp_size = 8, 2
    local_len = padded_len // cp_size
    rows = torch.arange(1, 6, dtype=torch.float).view(5, 1).expand(5, hidden).clone()
    global_positions = torch.cat([sample_offset + torch.tensor(positions) for sample_offset, positions in samples])
    golden = scatter_cp_rows(torch.zeros(padded_len, 1, hidden), rows, global_positions, sp_rank=0)

    shards = []
    for cp_rank in range(cp_size):
        local_positions = torch.cat(
            [
                allgather_cp_rows(
                    torch.tensor(positions), sample_offset=sample_offset, cp_rank=cp_rank, local_len=local_len
                )
                for sample_offset, positions in samples
            ]
        )
        shards.append(scatter_cp_rows(torch.zeros(local_len, 1, hidden), rows, local_positions, sp_rank=0))

    assert torch.equal(torch.cat(shards), golden)


def test_one_allgather_rank_keeps_every_row_at_its_packed_position():
    """With one context-parallel rank the offset is only the sample's start in the packed stream."""
    positions = allgather_cp_rows(torch.tensor([3, 4]), sample_offset=5, cp_rank=0, local_len=12)

    assert positions.tolist() == [8, 9]


def test_rows_left_in_global_coordinates_fail_the_oracle():
    """The bug allgather_cp_rows fixes: global stream rows land only in rank 0's window, so the ranks diverge."""
    rows = torch.arange(1, 6, dtype=torch.float).view(5, 1).expand(5, 2).clone()
    global_positions = torch.tensor([2, 3, 4, 5, 6])
    golden = scatter_cp_rows(torch.zeros(8, 1, 2), rows, global_positions, sp_rank=0)

    shards = [scatter_cp_rows(torch.zeros(4, 1, 2), rows, global_positions, sp_rank=0) for _ in range(2)]

    assert not torch.equal(torch.cat(shards), golden)
    # Both ranks see identical inputs, so they diverge into the same wrong copy of rank 0's window.
    assert torch.equal(shards[0], shards[1])
