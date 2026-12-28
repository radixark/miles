from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from miles.backends.torchtitan_utils import tiled_lm_head
from miles.backends.training_utils.loss.hub.response_layout import PaddedRows
from miles.backends.training_utils.loss.hub.row_log_prob import RowLogProb


@pytest.mark.parametrize("tokens, columns", [(8192, 32768), (8193, 16384), (16384, 16384), (65536, 4096)])
def test_backward_tile_budget(tokens, columns):
    assert tiled_lm_head._vocab_tile(tokens) == columns
    assert tokens * columns * 4 <= 2**30


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("temperature, with_entropy", [(0.0, False), (0.75, True), (1.0, True)])
def test_tiled_head_matches_whole_vocabulary(monkeypatch, dtype, temperature, with_entropy):
    torch.manual_seed(7)
    monkeypatch.setattr(tiled_lm_head, "_VOCAB_TILE", 5)
    model = SimpleNamespace(lm_head=nn.Linear(16, 13, bias=False, dtype=dtype))
    hidden = torch.randn(11, 16, dtype=dtype, requires_grad=True)
    labels = torch.tensor([0, 4, 5, 6, 9, 10, 12, 9, 3, 5, 1])
    upstream = torch.randn(11)
    weight = model.lm_head.weight
    expected, entropy = RowLogProb.apply(model.lm_head(hidden), labels, temperature, with_entropy)
    dx, dw = torch.autograd.grad(expected, (hidden, weight), upstream)

    head = tiled_lm_head.install_tiled_lm_head(model)
    assert model._skip_lm_head and head.weight is weight
    actual, observed = head(hidden, labels, temperature, 4, with_entropy)
    torch.testing.assert_close(actual, expected)
    if with_entropy:
        torch.testing.assert_close(observed, entropy)
        assert not observed.requires_grad
    else:
        assert observed is None
    grad_hidden, grad_weight = torch.autograd.grad(actual, (hidden, weight), upstream)
    # Each BF16 partial product rounds before the FP32 sum across vocabulary blocks.
    tolerance = 0.01 if dtype == torch.bfloat16 else 1e-5
    assert (grad_hidden - dx).float().norm() <= tolerance * dx.float().norm()
    torch.testing.assert_close(grad_weight, dw)


@pytest.mark.parametrize("training", [True, False])
def test_padded_targets_and_module_hooks(training):
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.loss import RLLossAdapter

    adapter = RLLossAdapter(RLLossAdapter.Config())
    head = tiled_lm_head.install_tiled_lm_head(SimpleNamespace(lm_head=nn.Linear(4, 12, bias=False)))
    calls = []
    head.register_forward_pre_hook(lambda module, args: calls.append(args[1]))
    batch = {
        "response_lengths": [2, 0, 1],
        "cu_seqlens_host": [0, 4, 6, 9, 12],
        "unconcat_tokens": [torch.tensor([1, 2, 3, 4]), torch.tensor([5, 6]), torch.tensor([7, 8, 9])],
    }
    args = Namespace(
        true_on_policy_mode=False, log_probs_backend="fused_lm_head", log_probs_chunk_size=-1, rollout_temperature=1.0
    )
    hidden = torch.randn(1, 12, 4, requires_grad=True)
    adapter.lm_head = head

    def score(pred, local):
        layout = PaddedRows.build(args, local, pred)
        scores, _ = layout.score(pred, with_entropy=False, entropy_requires_grad=False)
        selected = scores[layout.row_index]
        return (selected.sum(), selected.detach()) if training else selected

    adapter.arm([batch], score, is_training=training)
    with torch.set_grad_enabled(training):
        loss, _ = adapter(hidden.squeeze(0), torch.zeros(1, dtype=torch.long))
    assert "lm_head" not in batch
    assert len(calls) == 1
    assert calls[0].tolist() == [0, 3, 4, 0, 0, 0, 0, 9, 0, 0, 0, 0]
    rows = [1, 2, 7]
    logits = hidden[0, rows] @ head.weight.T
    expected = logits.log_softmax(-1)[torch.arange(3), [3, 4, 9]]
    torch.testing.assert_close(adapter.collect()[0], expected)
    if training:
        loss.backward()
        assert hidden.grad[0].any(dim=-1).nonzero().flatten().tolist() == rows
    else:
        assert loss.item() == 0 and not adapter.collect()[0].requires_grad


@pytest.mark.parametrize("cap", [None, 30.0])
def test_tiled_head_preserves_tied_weight_and_softcap(monkeypatch, cap):
    torch.manual_seed(18)
    monkeypatch.setattr(tiled_lm_head, "_VOCAB_TILE", 11)
    embedding = nn.Embedding(31, 8)
    projection = nn.Linear(8, 31, bias=False)
    projection.weight = embedding.weight
    model = SimpleNamespace(lm_head=projection, lm_head_softcap=cap)
    tokens = torch.arange(16)
    targets = tokens + 1
    hidden = embedding(tokens) * 15
    logits = projection(hidden)
    if cap:
        logits = torch.tanh(logits / cap) * cap
    expected, entropy = RowLogProb.apply(logits, targets, 0.7, True)
    (reference_grad,) = torch.autograd.grad(expected.sum(), embedding.weight)

    head = tiled_lm_head.install_tiled_lm_head(model)
    scores, observed = head(embedding(tokens) * 15, targets, 0.7, 6, True)
    scores.sum().backward()
    assert head.weight is embedding.weight
    torch.testing.assert_close(scores, expected, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(observed, entropy, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(embedding.weight.grad, reference_grad, atol=5e-5, rtol=1e-5)
