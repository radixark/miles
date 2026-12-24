"""kpool_select_topk scores and selects in chunks of queries; the selection must not depend on the chunk — no GPU."""

import pytest

torch = pytest.importorskip("torch")

import miles.kernels.attention.dsa as dsa_kernels  # noqa: E402
from miles.kernels.attention.dsa.kpool import pool_boundaries  # noqa: E402
from miles_plugins.models.glm5_next.ops import kpool_indexer  # noqa: E402

KPOOL = 4
TOPK = 8
SEQ_LENS = [37, 13, 22]  # none is a multiple of KPOOL
HEADS, DIM = 2, 3


def _inputs(seq_lens=SEQ_LENS):
    torch.manual_seed(0)
    cu_seqlens = torch.tensor([0, *seq_lens]).cumsum(0).to(torch.int32)
    pool_cu_seqlens = pool_boundaries(cu_seqlens, KPOOL)
    num_tokens, num_pools = int(cu_seqlens[-1]), int(pool_cu_seqlens[-1])
    return {
        "index_q": torch.randn(num_tokens, HEADS, DIM),
        "pooled_k": torch.randn(num_pools, DIM),
        "head_weights": torch.rand(num_tokens, HEADS),
        "cu_seqlens": cu_seqlens,
        "pool_cu_seqlens": pool_cu_seqlens,
        "index_topk": TOPK,
        "kpool": KPOOL,
    }


@pytest.fixture
def kernels(monkeypatch):
    """CPU stand-ins for the two GPU kernels; every per-query input reaches the result, so a chunk that pairs
    one query's rows with another's inputs changes it. Returns the row count of each scoring call."""
    calls = []

    def indexer_logits(q, k, weights, cu_seqlen_ks, cu_seqlen_ke):
        calls.append(q.shape[0])
        scores = (torch.einsum("thd,pd->thp", q, k).relu() * weights[:, :, None]).sum(1)
        pools = torch.arange(k.shape[0])[None, :]
        return scores.masked_fill((pools < cu_seqlen_ks[:, None]) | (pools >= cu_seqlen_ke[:, None]), float("-inf"))

    def select_expand_tail(pool_logits, seq_token_base, pool_base, local_positions, topk, kpool):
        picked = torch.topk(pool_logits, min(topk // kpool, pool_logits.shape[1]), dim=-1).indices.to(torch.int32)
        return torch.cat([picked, torch.stack([seq_token_base, pool_base, local_positions], dim=1)], dim=1)

    monkeypatch.setattr(dsa_kernels, "indexer_logits", indexer_logits)
    monkeypatch.setattr(kpool_indexer, "select_expand_tail", select_expand_tail)
    return calls


def _select(monkeypatch, chunk, **inputs):
    monkeypatch.setattr(kpool_indexer, "INDEXER_QUERY_CHUNK", chunk)
    return kpool_indexer.kpool_select_topk(**inputs)


@pytest.mark.parametrize("chunk", [1, 5, 16, 71])
def test_the_selection_does_not_depend_on_the_query_chunk(monkeypatch, kernels, chunk):
    inputs = _inputs()
    num_tokens = inputs["index_q"].shape[0]

    whole = _select(monkeypatch, num_tokens, **inputs)
    assert kernels == [num_tokens]
    kernels.clear()

    chunked = _select(monkeypatch, chunk, **inputs)
    torch.testing.assert_close(chunked, whole)
    assert sum(kernels) == num_tokens and max(kernels) <= chunk and len(kernels) == -(-num_tokens // chunk)


def test_chunks_keep_the_global_token_ids_of_the_queries(monkeypatch, kernels):
    """Under context parallelism the queries are one rank's slice of the stream, named by query_token_ids."""
    inputs = _inputs()
    rows = slice(30, 60)  # crosses the first two sequence boundaries
    local = {**inputs, "index_q": inputs["index_q"][rows], "head_weights": inputs["head_weights"][rows]}
    token_ids = torch.arange(rows.start, rows.stop)

    whole = _select(monkeypatch, 10**6, **local, query_token_ids=token_ids)
    chunked = _select(monkeypatch, 7, **local, query_token_ids=token_ids)
    torch.testing.assert_close(chunked, whole)
    torch.testing.assert_close(whole, _select(monkeypatch, 10**6, **inputs)[rows])


def test_sequences_shorter_than_one_pool_are_chunked_too(monkeypatch, kernels):
    inputs = _inputs(seq_lens=[3, 2, 3])  # no pool at all: the scores are a single -inf column
    assert inputs["pooled_k"].shape[0] == 0

    whole = _select(monkeypatch, 10**6, **inputs)
    torch.testing.assert_close(_select(monkeypatch, 3, **inputs), whole)
    assert kernels == [] and whole.shape[0] == 8


def test_replay_scores_every_query_in_one_call(monkeypatch, kernels):
    """Replay records one top-k call per layer forward, so chunking must not split it."""

    class Replay:
        enabled = True

        @staticmethod
        def get_topk_fn(topk_fn, return_probs):
            return lambda pool_logits, topk: torch.zeros(pool_logits.shape[0], topk, dtype=torch.int32)

    monkeypatch.setattr(kpool_indexer, "indexer_replay_manager", Replay)
    monkeypatch.setattr(kpool_indexer, "pool_topk_to_token_fn", lambda *args: None)
    monkeypatch.setattr(kpool_indexer, "append_tail_and_pad", lambda tokens, *args: tokens)
    inputs = _inputs()

    _select(monkeypatch, 5, **inputs)
    assert kernels == [inputs["index_q"].shape[0]]
