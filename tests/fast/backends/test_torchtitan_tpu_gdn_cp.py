"""Head-parallel CP for the TPU gated delta-net (real plain-torch kernel) and for attention with fewer key/value heads
than CP ranks (dense stand-in for the flash kernel), on gloo ranks.

The CP ranks hold contiguous token shards; outputs and token-input gradients must equal one rank over the whole packed
sequence shard for shard, and parameter gradients after the sum over ranks that the data-parallel reduction applies.
"""

import functools

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tests.ci.ci_register import register_cpu_ci
from tests.fast.backends.test_torchtitan_tpu_ulysses import use_dense_kernel
from tests.fast.dist_utils import init_gloo, run_multiprocess

register_cpu_ci(est_time=90, suite="stage-b-cpu", labels=["torchtitan"])

pytest.importorskip("torchtitan")

# three packed sequences and a padding tail; with 2 and 4 ranks the shard boundaries fall inside sequences
_LENGTHS = (20, 26, 10, 8)
_KEY_HEADS, _VALUE_HEADS, _KEY_DIM, _VALUE_DIM = 4, 8, 8, 8
_TOKEN_INPUTS = ("query_TC", "key_TC", "value_TC", "a_TH", "b_TH")
_PARAMS = ("conv_q_weight_C1W", "conv_k_weight_C1W", "conv_v_weight_C1W", "A_log_H", "dt_bias_H")


def _positions() -> torch.Tensor:
    return torch.cat([torch.arange(n) for n in _LENGTHS])


def _shard(rank: int, world_size: int, num_tokens: int) -> slice:
    return slice(rank * num_tokens // world_size, (rank + 1) * num_tokens // world_size)


def _gdn_inputs() -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    num_tokens = sum(_LENGTHS)

    def randn(*shape):
        return torch.randn(*shape, generator=generator)

    tensors = dict(
        query_TC=randn(num_tokens, _KEY_HEADS * _KEY_DIM),
        key_TC=randn(num_tokens, _KEY_HEADS * _KEY_DIM),
        value_TC=randn(num_tokens, _VALUE_HEADS * _VALUE_DIM),
        a_TH=randn(num_tokens, _VALUE_HEADS),
        b_TH=randn(num_tokens, _VALUE_HEADS),
        conv_q_weight_C1W=randn(_KEY_HEADS * _KEY_DIM, 1, 4),
        conv_k_weight_C1W=randn(_KEY_HEADS * _KEY_DIM, 1, 4),
        conv_v_weight_C1W=randn(_VALUE_HEADS * _VALUE_DIM, 1, 4),
        A_log_H=randn(_VALUE_HEADS),
        dt_bias_H=randn(_VALUE_HEADS),
    )
    return tensors, randn(num_tokens, _VALUE_HEADS, _VALUE_DIM)


def _gdn_forward_backward(attention, tensors, grad_out, segment_ids, token_shard):
    leaves = {
        name: (t[token_shard] if name in _TOKEN_INPUTS else t).clone().requires_grad_() for name, t in tensors.items()
    }
    out = attention(**leaves, key_head_dim=_KEY_DIM, value_head_dim=_VALUE_DIM, attention_metadata=segment_ids)
    out.backward(grad_out[token_shard])
    return out.detach(), {name: leaf.grad for name, leaf in leaves.items()}


def _summed_over_ranks(grad: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
    grad = torch.zeros_like(like) if grad is None else grad.clone()
    dist.all_reduce(grad)
    return grad


def _gdn_worker(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    from miles.backends.torchtitan_utils import config

    config.spmd_mesh_group = lambda axis: dist.group.WORLD
    config.set_cp_rank(rank, torch.device("cpu"))
    tensors, grad_out = _gdn_inputs()
    segment_ids = config.TpuGatedDeltaInnerAttention.Config().build_attention_metadata(_positions())
    whole = config.TpuGatedDeltaInnerAttention.Config().build()
    expected_out, expected_grads = _gdn_forward_backward(whole, tensors, grad_out, segment_ids, slice(None))

    shard = _shard(rank, world_size, len(segment_ids))
    head_parallel = config.UlyssesTpuGatedDeltaInnerAttention.Config().build()
    assert head_parallel.prepare_cp_metadata(segment_ids, permutation=None) is segment_ids
    out, grads = _gdn_forward_backward(head_parallel, tensors, grad_out, segment_ids, shard)

    torch.testing.assert_close(out, expected_out[shard], atol=1e-5, rtol=1e-4)
    for name in _TOKEN_INPUTS:
        torch.testing.assert_close(
            grads[name], expected_grads[name][shard], atol=1e-5, rtol=1e-4, msg=lambda m, name=name: f"{name}: {m}"
        )
    for name in _PARAMS:
        torch.testing.assert_close(
            _summed_over_ranks(grads[name], tensors[name]),
            expected_grads[name],
            atol=1e-5,
            rtol=1e-4,
            msg=lambda m, name=name: f"{name}: {m}",
        )


@pytest.mark.parametrize("world_size", [2, 4])
def test_head_parallel_gated_delta_net_equals_one_rank_over_the_whole_sequence(world_size):
    run_multiprocess(_gdn_worker, world_size=world_size)


# grouped-query attention: 8 query heads read 2 key/value heads, repeated at 4 ranks
_HEADS, _KV_HEADS, _DIM = 8, 2, 8


def _attention_inputs():
    generator = torch.Generator().manual_seed(0)
    num_tokens = sum(_LENGTHS)
    q, grad_out = (torch.randn(num_tokens, _HEADS, _DIM, generator=generator) for _ in range(2))
    k, v = (torch.randn(num_tokens, _KV_HEADS, _DIM, generator=generator) for _ in range(2))
    return q, k, v, grad_out, _positions()


def _attention_forward_backward(attention, q, k, v, grad_out, segment_ids):
    q, k, v = (t.clone().requires_grad_() for t in (q, k, v))
    out = attention(q, k, v, attention_metadata=segment_ids)
    out.backward(grad_out)
    return out.detach(), q.grad, k.grad, v.grad


def _kv_repeat_worker(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    from miles.backends.torchtitan_utils import config

    use_dense_kernel(config)
    q, k, v, grad_out, positions = _attention_inputs()
    segment_ids = config.TpuFlashInnerAttention.Config().build_attention_metadata(positions)
    expected = _attention_forward_backward(config.TpuFlashInnerAttention(None), q, k, v, grad_out, segment_ids)

    shard = _shard(rank, world_size, len(positions))
    repeated = config.KVRepeatUlyssesTpuFlashInnerAttention.Config().build()
    assert repeated.prepare_cp_metadata(segment_ids, permutation=None) is segment_ids
    got = _attention_forward_backward(repeated, q[shard], k[shard], v[shard], grad_out[shard], segment_ids)

    for name, actual, full in zip(("out", "dq", "dk", "dv"), got, expected, strict=True):
        # not bitwise: a key/value head's gradient sums its copies' on the ranks that read them
        torch.testing.assert_close(actual, full[shard], atol=1e-5, rtol=1e-4, msg=lambda m, name=name: f"{name}: {m}")


def test_ulysses_repeats_key_value_heads_that_do_not_divide_across_the_ranks():
    run_multiprocess(_kv_repeat_worker, world_size=4)


class _TinyHybrid(torch.nn.Module):
    """Embedding, a gated delta-net layer, a grouped-query attention layer and an output head, with residuals: the
    whole-sequence and the CP model differ only in their two inner attentions."""

    def __init__(self, config, *, context_parallel: bool, all_gather: bool) -> None:
        super().__init__()
        dim, vocab = 16, 32

        def linear(n_in, n_out):
            return torch.nn.Linear(n_in, n_out, bias=False)

        self.embed = torch.nn.Embedding(vocab, dim)
        self.in_proj_q, self.in_proj_k = (linear(dim, _KEY_HEADS * _KEY_DIM) for _ in range(2))
        self.in_proj_v = linear(dim, _VALUE_HEADS * _VALUE_DIM)
        self.in_proj_a, self.in_proj_b = (linear(dim, _VALUE_HEADS) for _ in range(2))
        self.conv_q, self.conv_k = (torch.nn.Parameter(torch.randn(_KEY_HEADS * _KEY_DIM, 1, 4)) for _ in range(2))
        self.conv_v = torch.nn.Parameter(torch.randn(_VALUE_HEADS * _VALUE_DIM, 1, 4))
        self.A_log, self.dt_bias = (torch.nn.Parameter(torch.randn(_VALUE_HEADS)) for _ in range(2))
        self.gdn_out = linear(_VALUE_HEADS * _VALUE_DIM, dim)
        self.wq = linear(dim, _HEADS * _DIM)
        self.wk, self.wv = (linear(dim, _KV_HEADS * _DIM) for _ in range(2))
        self.wo = linear(_HEADS * _DIM, dim)
        self.head = linear(dim, vocab)
        if context_parallel:
            self.gated_delta = config.UlyssesTpuGatedDeltaInnerAttention.Config(all_gather_exchange=all_gather).build()
            self.attention = config.KVRepeatUlyssesTpuFlashInnerAttention.Config(
                all_gather_exchange=all_gather
            ).build()
        else:
            self.gated_delta = config.TpuGatedDeltaInnerAttention.Config().build()
            self.attention = config.TpuFlashInnerAttention(None)

    def forward(self, tokens: torch.Tensor, segment_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        mixed = self.gated_delta(
            self.in_proj_q(x),
            self.in_proj_k(x),
            self.in_proj_v(x),
            self.in_proj_a(x),
            self.in_proj_b(x),
            self.conv_q,
            self.conv_k,
            self.conv_v,
            self.A_log,
            self.dt_bias,
            key_head_dim=_KEY_DIM,
            value_head_dim=_VALUE_DIM,
            attention_metadata=segment_ids,
        )
        x = x + self.gdn_out(mixed.reshape(len(tokens), -1))
        attended = self.attention(
            self.wq(x).reshape(len(tokens), _HEADS, _DIM),
            self.wk(x).reshape(len(tokens), _KV_HEADS, _DIM),
            self.wv(x).reshape(len(tokens), _KV_HEADS, _DIM),
            attention_metadata=segment_ids,
        )
        x = x + self.wo(attended.reshape(len(tokens), -1))
        return self.head(x)


def _hybrid_worker(rank: int, world_size: int, port: int, *, all_gather: bool) -> None:
    init_gloo(rank, world_size, port=port)
    from miles.backends.torchtitan_utils import config

    use_dense_kernel(config)
    generator = torch.Generator().manual_seed(1)
    positions = _positions()
    tokens, labels = (torch.randint(0, 32, (len(positions),), generator=generator) for _ in range(2))
    segment_ids = config.TpuFlashInnerAttention.Config().build_attention_metadata(positions)

    def loss_and_grads(*, context_parallel: bool, token_shard: slice):
        torch.manual_seed(2)  # every rank and both models start from the same parameters
        model = _TinyHybrid(config, context_parallel=context_parallel, all_gather=all_gather)
        logits = model(tokens[token_shard], segment_ids)
        loss = F.cross_entropy(logits, labels[token_shard], reduction="sum")
        loss.backward()
        return logits.detach(), loss.detach(), {name: p.grad for name, p in model.named_parameters()}

    expected_logits, expected_loss, expected_grads = loss_and_grads(context_parallel=False, token_shard=slice(None))
    shard = _shard(rank, world_size, len(positions))
    logits, loss, grads = loss_and_grads(context_parallel=True, token_shard=shard)

    torch.testing.assert_close(logits, expected_logits[shard], atol=1e-4, rtol=1e-4)
    dist.all_reduce(loss)
    torch.testing.assert_close(loss, expected_loss, atol=1e-3, rtol=1e-5)
    for name, expected in expected_grads.items():
        torch.testing.assert_close(
            _summed_over_ranks(grads[name], expected), expected, atol=1e-4, rtol=1e-3, msg=lambda m, name=name: name
        )


@pytest.mark.parametrize("world_size, all_gather", [(2, False), (4, False), (4, True)])
def test_a_hybrid_model_under_context_parallelism_matches_one_rank_in_loss_and_gradients(world_size, all_gather):
    run_multiprocess(functools.partial(_hybrid_worker, all_gather=all_gather), world_size=world_size)


def test_a_cp_forward_without_set_cp_rank_names_the_missing_call(monkeypatch):
    from types import SimpleNamespace

    from miles.backends.torchtitan_utils import config

    monkeypatch.setattr(config, "_cp_rank_I", None)
    with pytest.raises(RuntimeError, match="set_cp_rank"):
        config._cp_local_share(torch.zeros(4, 3), SimpleNamespace(size=lambda: 2))
