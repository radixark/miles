from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from miles.backends.fsdp_utils.actor import FSDPTrainRayActor


class _StubModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace()


class _RecordingModelCls:
    def __init__(self):
        self.kwargs = None

    def from_pretrained(self, checkpoint_path, **kwargs):
        self.kwargs = dict(kwargs, checkpoint_path=checkpoint_path)
        return _StubModel()


def _actor(attn_implementation, model_cls):
    actor = object.__new__(FSDPTrainRayActor)
    actor.args = SimpleNamespace(backend=SimpleNamespace(attn_implementation=attn_implementation), trie_packing=False)
    actor._get_model_cls = lambda: model_cls
    return actor


def test_non_triton_attn_implementation_is_passed_through_unchanged():
    model_cls = _RecordingModelCls()
    actor = _actor("flash_attention_2", model_cls)

    _, patched = actor._build_model_with_attn_bridge("/ckpt", nullcontext)

    assert model_cls.kwargs["checkpoint_path"] == "/ckpt"
    assert model_cls.kwargs["attn_implementation"] == "flash_attention_2"
    assert patched == 0


def test_triton_is_ignored_off_rocm(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    model_cls = _RecordingModelCls()
    actor = _actor("triton", model_cls)

    _, patched = actor._build_model_with_attn_bridge("/ckpt", nullcontext)

    # Handed to from_pretrained unchanged, which rejects it — the behaviour a non-ROCm build
    # had before the bridge existed.
    assert model_cls.kwargs["attn_implementation"] == "triton"
    assert patched == 0


def test_triton_on_rocm_loads_eager_then_activates_the_bridge(monkeypatch):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    monkeypatch.setattr(torch.version, "hip", "6.0.0")
    previous = ALL_ATTENTION_FUNCTIONS.pop("triton", None)
    try:
        model_cls = _RecordingModelCls()
        actor = _actor("triton", model_cls)

        model, _ = actor._build_model_with_attn_bridge("/ckpt", nullcontext)

        # HF cannot construct with an implementation it does not know yet, so the model is
        # built eager and the bridge is registered and selected afterwards.
        assert model_cls.kwargs["attn_implementation"] == "eager"
        assert "triton" in ALL_ATTENTION_FUNCTIONS
        assert model.config._attn_implementation == "triton"
    finally:
        if previous is None:
            ALL_ATTENTION_FUNCTIONS.pop("triton", None)
        else:
            ALL_ATTENTION_FUNCTIONS["triton"] = previous


def _causal_attention(q, k, v):
    """Reference causal attention for one sequence; q [L, H, D], k / v [L, H_kv, D], computed in fp32."""
    group = q.shape[1] // k.shape[1]
    q, k, v = q.float(), k.float().repeat_interleave(group, dim=1), v.float().repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, k) / q.shape[-1] ** 0.5
    causal = torch.ones(q.shape[0], q.shape[0], dtype=torch.bool).tril()
    probs = scores.masked_fill(~causal, float("-inf")).softmax(dim=-1)
    return torch.einsum("hqk,khd->qhd", probs, v)


def _fake_extend_attention_fwd_unified(q, o, k_buffer, v_buffer, *, qo_indptr, max_len_extend, **_):
    """Stands in for the SGLang kernel on CPU: each request attends causally within its own qo_indptr span."""
    bounds = qo_indptr.tolist()
    for start, end in zip(bounds[:-1], bounds[1:], strict=True):
        assert end - start <= max_len_extend
        o[start:end] = _causal_attention(q[start:end], k_buffer[start:end], v_buffer[start:end]).to(o.dtype)


def _fake_dense_attention_backward(q, k, v, o, do, B, S):
    """Stands in for the Triton backward on CPU: the gradient of causal attention over each of the B rows."""
    grads = []
    for row in range(B):
        seg = slice(row * S, (row + 1) * S)
        leaves = [t[seg].detach().float().requires_grad_() for t in (q, k, v)]
        with torch.enable_grad():  # autograd runs backward with grad mode off
            _causal_attention(*leaves).backward(do[seg].float())
        grads.append([leaf.grad for leaf in leaves])
    return tuple(torch.cat(parts).to(t.dtype) for parts, t in zip(zip(*grads, strict=True), (q, k, v), strict=True))


@pytest.fixture
def reference_kernels(monkeypatch):
    import sglang.kernels.ops.attention.extend_attention as sglang_extend_attention

    import miles.kernels.attention.dense.backward as dense_backward

    monkeypatch.setattr(sglang_extend_attention, "extend_attention_fwd_unified", _fake_extend_attention_fwd_unified)
    monkeypatch.setattr(dense_backward, "dense_attention_backward", _fake_dense_attention_backward)


@pytest.mark.parametrize("boundaries_from", ["cu_seq_lens_q", "position_ids"])
def test_triton_bridge_keeps_packed_documents_apart(reference_kernels, boundaries_from):
    from miles.backends.fsdp_utils.sglang_attn_bridge.hf_sglang_triton_patch import _sglang_triton_attention

    num_heads, num_kv_heads, head_dim = 4, 2, 8
    doc_lens = [3, 5, 4]
    num_pad = 2
    # Miles' packing: one segment per document, then one single-token segment per pad position
    boundaries = [0]
    for length in doc_lens + [1] * num_pad:
        boundaries.append(boundaries[-1] + length)
    total = boundaries[-1]

    generator = torch.Generator().manual_seed(0)
    query = torch.randn(1, num_heads, total, head_dim, generator=generator)
    key = torch.randn(1, num_kv_heads, total, head_dim, generator=generator)
    value = torch.randn(1, num_kv_heads, total, head_dim, generator=generator)
    upstream_grad = torch.randn(1, total, num_heads, head_dim, generator=generator)

    def run(q, k, v, grad, **packing_kwargs):
        leaves = [t.clone().requires_grad_() for t in (q, k, v)]
        out, _ = _sglang_triton_attention(None, *leaves, attention_mask=None, scaling=head_dim**-0.5, **packing_kwargs)
        out.backward(grad.to(out.dtype))
        return out, *(leaf.grad for leaf in leaves)

    if boundaries_from == "cu_seq_lens_q":  # what the arch adapters pass
        packing_kwargs = {"cu_seq_lens_q": torch.tensor(boundaries, dtype=torch.int32), "max_length_q": max(doc_lens)}
    else:  # what every HF decoder layer that forwards its kwargs passes; Miles' pad positions are 0
        positions = [torch.arange(length) for length in doc_lens] + [torch.zeros(num_pad, dtype=torch.long)]
        packing_kwargs = {"position_ids": torch.cat(positions).unsqueeze(0)}
    packed = run(query, key, value, upstream_grad, **packing_kwargs)

    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        alone = run(
            query[:, :, start:end],
            key[:, :, start:end],
            value[:, :, start:end],
            upstream_grad[:, start:end],
        )
        # the output is [B, S, H, D]; q / k / v and their gradients are [B, H, S, D]
        torch.testing.assert_close(packed[0][:, start:end], alone[0])
        for packed_grad, alone_grad in zip(packed[1:], alone[1:], strict=True):
            torch.testing.assert_close(packed_grad[:, :, start:end], alone_grad)


def test_triton_bridge_rejects_boundaries_that_stop_short_of_the_row():
    from miles.backends.fsdp_utils.sglang_attn_bridge.hf_sglang_triton_patch import _sglang_triton_attention

    q = torch.randn(1, 4, 6, 8)
    kv = torch.randn(1, 2, 6, 8)
    with pytest.raises(ValueError, match="row length 6"):
        _sglang_triton_attention(
            None, q, kv, kv, attention_mask=None, scaling=1.0, cu_seq_lens_q=torch.tensor([0, 2, 5]), max_length_q=3
        )


@pytest.mark.parametrize("expected_documents", [1, 3])
def test_triton_bridge_refuses_a_packed_row_it_cannot_split(reference_kernels, expected_documents):
    from miles.backends.fsdp_utils.sglang_attn_bridge.hf_sglang_triton_patch import (
        _sglang_triton_attention,
        expected_packed_documents,
    )

    q = torch.randn(1, 4, 6, 8)
    kv = torch.randn(1, 2, 6, 8)
    # mRoPE-style position_ids the bridge cannot read, as from a model without an arch adapter
    unreadable_positions = torch.zeros(3, 1, 6, dtype=torch.long)
    with expected_packed_documents(expected_documents):
        if expected_documents == 1:  # one document: the whole row is one sequence, as before
            _sglang_triton_attention(None, q, kv, kv, attention_mask=None, scaling=1.0)
            _sglang_triton_attention(
                None, q, kv, kv, attention_mask=None, scaling=1.0, position_ids=unreadable_positions
            )
        else:
            with pytest.raises(RuntimeError, match="packs 3 documents"):
                _sglang_triton_attention(None, q, kv, kv, attention_mask=None, scaling=1.0)
            with pytest.raises(RuntimeError, match="packs 3 documents"):
                _sglang_triton_attention(
                    None, q, kv, kv, attention_mask=None, scaling=1.0, position_ids=unreadable_positions
                )


def test_actor_forwards_tell_the_bridge_how_many_documents_they_pack():
    from miles.backends.fsdp_utils.adaptations.arch_adapter import ArchAdapter
    from miles.backends.fsdp_utils.adaptations.precision import PrecisionPolicy
    from miles.backends.fsdp_utils.sglang_attn_bridge import hf_sglang_triton_patch

    seen = []

    class _RecordingModel(torch.nn.Module):
        def forward(self, **_):
            seen.append(hf_sglang_triton_patch._expected_documents.get())
            return SimpleNamespace(logits=None)

    actor = object.__new__(FSDPTrainRayActor)
    actor.arch_adapter = ArchAdapter()
    actor.precision_policy = PrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    actor.model = _RecordingModel()
    batch = {
        "tokens": torch.zeros(1, 8, dtype=torch.long),
        "position_ids": torch.zeros(1, 8, dtype=torch.long),
        "cu_seqlens": torch.tensor([0, 3, 8], dtype=torch.int32),
        "cu_seqlens_host": (0, 3, 8),
        "max_seqlen": 5,
        "unconcat_tokens": [torch.zeros(3), torch.zeros(5)],
    }

    actor._forward(batch)  # training
    actor._logprob_forward(actor.model, batch)  # ref model and log-prob recompute

    assert seen == [2, 2]
    assert hf_sglang_triton_patch._expected_documents.get() is None
