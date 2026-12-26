import pytest
import torch

from miles.kernels.attention.dsa import indexer
from miles.kernels.attention.dsa.topk import torch_dsa_topk


@pytest.mark.parametrize("chunk", [None, 1, 3, 8])
def test_query_chunks_keep_global_key_bounds_and_batch_order(monkeypatch, chunk):
    q = torch.arange(14).reshape(7, 2, 1, 1).float()
    k = torch.arange(10).reshape(5, 2, 1).float()
    weights = torch.ones(7, 2, 1)
    starts = torch.tensor([0, 0, 1, 1, 2, 0, 3])
    ends = torch.tensor([0, 2, 4, 4, 5, 4, 5])
    sizes = []

    def score(query, keys, w, lo, hi, *, clean_logits):
        assert keys is k and clean_logits
        sizes.append(len(query))
        positions = torch.arange(len(keys))
        scores = query[:, :, 0, 0].T.unsqueeze(-1) + keys[:, :, 0].T.unsqueeze(1)
        return scores.masked_fill((positions < lo[:, None]) | (positions >= hi[:, None]), -torch.inf)

    monkeypatch.setattr(indexer, "indexer_logits_sbhd", score)
    actual = indexer.select_topk_sbhd(
        q, k, weights, starts, ends, index_topk=2, topk_fn=torch_dsa_topk, clean_logits=True, query_chunk_size=chunk
    )
    assert sum(sizes) == 7 and max(sizes) <= (chunk or 7)
    expected = torch.tensor([[-1, -1], [1, 0], [3, 2], [3, 2], [4, 3], [3, 2], [4, 3]], dtype=torch.int32)
    torch.testing.assert_close(actual, expected.expand(2, -1, -1))
