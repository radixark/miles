"""Ergo's routed experts hand the combine their bf16 rows, and ErgoMoELayer upcasts them after the all-to-all.
Neither the expert norm nor the fp32 combine keeps or builds an fp32 copy of every routed row, the layer frees the
dispatch buffers it has consumed, the combine and the dispatch's backward sum each token's rows in a fixed order, and
outputs and gradients stay bitwise equal to the fp32-copy computation."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

pytest.importorskip("megatron.core.transformer.moe.moe_layer")
import megatron.core.transformer.moe.token_dispatcher as token_dispatcher  # noqa: E402
from megatron.core.transformer.moe.moe_layer import MoELayer  # noqa: E402
from megatron.core.transformer.moe.moe_utils import permute, sort_chunks_by_idxs, unpermute  # noqa: E402
from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher  # noqa: E402

from miles_plugins.models.ergo import layers, ops  # noqa: E402
from miles_plugins.models.ergo.layers import ErgoMoELayer  # noqa: E402
from miles_plugins.models.ergo.ops import ErgoExpertOutputNorm, ErgoRMSNorm, upcast_combine  # noqa: E402

TOKENS, TOPK, EXPERTS, HIDDEN, EPS = 512, 4, 8, 256, 1e-6
ROWS = TOKENS * TOPK
CONFIG = SimpleNamespace(num_moe_experts=EXPERTS, hidden_size=HIDDEN, layernorm_epsilon=EPS, sequence_parallel=False)


class _Combine:
    """One rank's alltoall combine: the local-expert unsort and the all-to-all only reorder rows, then Megatron's
    unpermute applies the fp32 routing probs (moe_combine_in_fp32)."""

    config = SimpleNamespace(
        moe_combine_in_fp32=True, moe_permute_fusion=False, moe_permute_accumulation_in_fp32=False
    )
    shared_experts = None
    hidden_shape = hidden_shape_before_permute = torch.Size((TOKENS, HIDDEN))

    def __init__(self, generator: torch.Generator) -> None:
        logits = torch.randn(TOKENS, EXPERTS, generator=generator)
        self.routing_map = torch.zeros(TOKENS, EXPERTS, dtype=torch.bool)
        self.routing_map.scatter_(1, logits.topk(TOPK, dim=1).indices, True)
        self.probs = torch.rand(TOKENS, EXPERTS, generator=generator).requires_grad_()
        _, _, self.reversed_local_input_permutation_mapping, _, _ = permute(
            torch.zeros(TOKENS, HIDDEN), self.routing_map, num_out_tokens=ROWS
        )
        self.tokens_per_expert = self.routing_map.sum(dim=0).tolist()
        self.unsort = torch.randperm(ROWS, generator=generator)
        self.all_to_all = torch.randperm(ROWS, generator=generator)

    def reorder(self, rows: torch.Tensor) -> torch.Tensor:
        return rows.index_select(0, self.unsort).index_select(0, self.all_to_all)

    def combine_postprocess(self, rows: torch.Tensor) -> torch.Tensor:
        indices = self.reversed_local_input_permutation_mapping
        return unpermute(rows, indices, self.hidden_shape, probs=self.probs, routing_map=self.routing_map)

    def _release_routing_tensors(self) -> None:
        """Kept: these tests combine twice on one routing."""


@pytest.fixture
def layer():
    generator = torch.Generator().manual_seed(0)
    norm = ErgoExpertOutputNorm(CONFIG)
    shared_norm = ErgoRMSNorm(CONFIG, HIDDEN, EPS)
    with torch.no_grad():
        norm.weight.add_(0.1 * torch.randn(norm.weight.shape, generator=generator))
        shared_norm.weight.add_(0.1 * torch.randn(shared_norm.weight.shape, generator=generator))
    expert_output = (3 * torch.randn(ROWS, HIDDEN, generator=generator)).to(torch.bfloat16)
    shared_output = torch.randn(TOKENS, HIDDEN, generator=generator).to(torch.bfloat16)
    grad = torch.randn(TOKENS, HIDDEN, generator=generator).to(torch.bfloat16)
    combine = _Combine(generator)
    moe = SimpleNamespace(token_dispatcher=combine, shared_expert_output_norm=shared_norm)
    return SimpleNamespace(
        norm=norm,
        moe=moe,
        combine=combine,
        expert_output=expert_output.requires_grad_(),
        shared_output=shared_output.requires_grad_(),
        grad=grad,
        leaves=(expert_output, norm.weight, shared_norm.weight, shared_output, combine.probs),
    )


def _expert_rows(layer) -> torch.Tensor:
    rows = layer.expert_output.clone()  # the norm's backward overwrites the rows it is given
    return layer.norm(rows, layer.combine.tokens_per_expert, list(range(EXPERTS)), torch.arange(ROWS))


def _run(layer, upcast_in_expert: bool):
    for leaf in layer.leaves:
        leaf.grad = None
    rows = _expert_rows(layer)
    if upcast_in_expert:
        rows = rows.float()
    out = ErgoMoELayer.postprocess(layer.moe, layer.combine.reorder(rows), layer.shared_output)
    out.backward(layer.grad)
    return out.detach(), [leaf.grad.clone() for leaf in layer.leaves]


def _assert_bitwise(names, actual, expected) -> None:
    for name, a, e in zip(names, actual, expected, strict=True):
        torch.testing.assert_close(a, e.view_as(a), rtol=0, atol=0, msg=f"{name} differs")


class _ExpertsOutput(torch.autograd.Function):
    """Returns a view made inside a custom Function, as Transformer Engine's GroupedLinear does."""

    @staticmethod
    def forward(ctx, rows):
        return rows.clone().view(-1, HIDDEN)

    @staticmethod
    def backward(ctx, grad):
        return grad


class _Allocations(TorchDispatchMode):
    """The row count of the largest [rows, HIDDEN] tensor allocated under it."""

    def __init__(self) -> None:
        super().__init__()
        self.rows = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        inputs = {a.untyped_storage().data_ptr() for a in args if isinstance(a, torch.Tensor)}
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor) and out.dim() == 2 and out.shape[1] == HIDDEN:
            if out.untyped_storage().data_ptr() not in inputs:
                self.rows = max(self.rows, out.shape[0])
        return out


class _Upcasts(TorchDispatchMode):
    """Row counts of the 2-D fp32 copies made under it."""

    def __init__(self) -> None:
        super().__init__()
        self.rows = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func is torch.ops.aten._to_copy.default and out.dtype == torch.float32 and out.dim() == 2:
            self.rows.append(out.shape[0])
        return out


def _dispatcher(seed: int) -> MoEAlltoAllTokenDispatcher:
    """Megatron's alltoall dispatcher holding one layer's routing, as dispatch_preprocess leaves it."""
    generator = torch.Generator().manual_seed(seed)
    routing_map = torch.zeros(TOKENS, EXPERTS, dtype=torch.bool)
    routing_map.scatter_(1, torch.randn(TOKENS, EXPERTS, generator=generator).topk(TOPK, dim=1).indices, True)
    dispatcher = MoEAlltoAllTokenDispatcher.__new__(MoEAlltoAllTokenDispatcher)
    dispatcher.config = _Combine.config
    dispatcher.drop_and_pad, dispatcher.shared_experts = False, None
    dispatcher.hidden_shape, dispatcher.hidden_shape_before_permute = (TOKENS, 1, HIDDEN), (TOKENS, HIDDEN)
    dispatcher.routing_map = routing_map
    _, _, dispatcher.reversed_local_input_permutation_mapping, _, _ = permute(
        torch.zeros(TOKENS, 1), routing_map, num_out_tokens=ROWS
    )
    # a non-leaf, like the router's probs
    dispatcher.probs = torch.rand(TOKENS, EXPERTS, generator=generator).requires_grad_() * 1.0
    return dispatcher


def _combine(seed: int, combine_fn):
    dispatcher = _dispatcher(seed)
    generator = torch.Generator().manual_seed(seed + 100)
    rows = (3 * torch.randn(ROWS, HIDDEN, generator=generator)).to(torch.bfloat16).requires_grad_()
    grad = torch.randn(TOKENS, 1, HIDDEN, generator=generator)
    probs = dispatcher.probs
    probs.retain_grad()
    saved = []
    with _Upcasts() as upcasts, torch.autograd.graph.saved_tensors_hooks(
        lambda t: saved.append((t.dtype, t.shape)) or t, lambda t: t
    ):
        out = combine_fn(dispatcher, rows)
    out.backward(grad)
    return (out.detach(), rows.grad, probs.grad), saved, max(upcasts.rows, default=0)


@pytest.fixture
def megatron_combine(monkeypatch):
    # releasing the routing tensors records them on the current CUDA stream; these CPU tensors need none
    monkeypatch.setattr(token_dispatcher, "_record_current_stream", lambda *tensors: None)
    return _combine


def _reference_combine(dispatcher, rows):
    return dispatcher.combine_postprocess(rows.float())


def _postprocess(dispatcher, rows):
    moe = SimpleNamespace(token_dispatcher=dispatcher, shared_expert_output_norm=torch.zeros_like)
    return ErgoMoELayer.postprocess(moe, rows, torch.zeros(dispatcher.hidden_shape))


COMBINE_FNS = pytest.mark.parametrize(
    "combine_fn", [upcast_combine, _postprocess], ids=["upcast_combine", "postprocess"]
)


def test_the_experts_hand_the_combine_bf16_rows(layer) -> None:
    assert _expert_rows(layer).dtype == torch.bfloat16, "the experts must not build an fp32 copy of every routed row"


def test_upcasting_after_the_all_to_all_matches_upcasting_in_the_expert(layer) -> None:
    before_out, before_grads = _run(layer, upcast_in_expert=True)
    after_out, after_grads = _run(layer, upcast_in_expert=False)
    torch.testing.assert_close(after_out, before_out, rtol=0, atol=0)
    names = ("expert output", "expert norm weight", "shared norm weight", "shared output", "probs")
    for name, after, before in zip(names, after_grads, before_grads, strict=True):
        torch.testing.assert_close(after, before, rtol=0, atol=0, msg=f"{name} grad differs")


def test_combining_the_bf16_rows_without_the_upcast_rounds_the_routed_sum(layer) -> None:
    rows = layer.combine.reorder(_expert_rows(layer).detach())
    rounded = layer.combine.combine_postprocess(rows)
    assert rounded.dtype == torch.bfloat16
    assert not torch.equal(rounded.float(), layer.combine.combine_postprocess(rows.float()))


@COMBINE_FNS
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("forward_chunk,backward_chunk", [(16384, 16384), (700, 300), (1000, 1000)])
def test_the_combine_matches_megatron_on_the_fp32_copy(
    megatron_combine, monkeypatch, seed, forward_chunk, backward_chunk, combine_fn
) -> None:
    monkeypatch.setattr(ops, "COMBINE_FORWARD_CHUNK_ROWS", forward_chunk)
    monkeypatch.setattr(ops, "COMBINE_BACKWARD_CHUNK_ROWS", backward_chunk)
    expected, _, _ = megatron_combine(seed, _reference_combine)
    actual, _, _ = megatron_combine(seed, combine_fn)
    assert actual[1].dtype == torch.bfloat16
    _assert_bitwise(("output", "rows grad", "probs grad"), actual, expected)


@COMBINE_FNS
def test_the_combine_keeps_the_bf16_rows_for_backward_not_their_fp32_copy(megatron_combine, combine_fn) -> None:
    _, saved, _ = megatron_combine(0, _reference_combine)
    assert (torch.float32, (ROWS, HIDDEN)) in saved, "autograd through rows.float() keeps the fp32 copy"
    _, saved, _ = megatron_combine(0, combine_fn)
    assert (torch.bfloat16, (ROWS, HIDDEN)) in saved and (torch.float32, (ROWS, HIDDEN)) not in saved


@COMBINE_FNS
@pytest.mark.parametrize("chunk", [512, 700, 1000])
def test_the_combine_upcasts_one_chunk_of_rows_at_a_time(megatron_combine, monkeypatch, chunk, combine_fn) -> None:
    _, _, upcast_rows = megatron_combine(0, _reference_combine)
    assert upcast_rows == ROWS, "combine_postprocess(rows.float()) upcasts every row at once"
    monkeypatch.setattr(ops, "COMBINE_FORWARD_CHUNK_ROWS", chunk)
    _, _, upcast_rows = megatron_combine(0, combine_fn)
    assert upcast_rows == max(end - start for start, end in ops._row_chunks(ROWS, chunk))


class _OpNames(TorchDispatchMode):
    """Names of the aten ops run under it."""

    def __init__(self) -> None:
        super().__init__()
        self.names = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.add(func.__name__.split(".")[0])
        return func(*args, **(kwargs or {}))


# aten ops that may accumulate rows with CUDA atomics, whose order changes from run to run
_ATOMIC_ACCUMULATIONS = {
    "scatter_add",
    "scatter_add_",
    "index_add",
    "index_add_",
    "index_put",
    "index_put_",
    "scatter_reduce",
    "scatter_reduce_",
}


@COMBINE_FNS
def test_the_combine_sums_each_tokens_rows_without_atomics(megatron_combine, combine_fn) -> None:
    """A recompute or a rerun repeats the combine's sums bit for bit."""
    with _OpNames() as reference_ops:
        megatron_combine(0, _reference_combine)
    assert reference_ops.names & _ATOMIC_ACCUMULATIONS, "Megatron's unpermute scatter-adds the rows"
    with _OpNames() as combine_ops:
        megatron_combine(0, combine_fn)
    assert not combine_ops.names & _ATOMIC_ACCUMULATIONS, combine_ops.names & _ATOMIC_ACCUMULATIONS


def _dispatch_permute(seed: int):
    """The alltoall dispatcher's permute of one layer's fp32 tokens, and the tokens' gradient from its backward."""
    generator = torch.Generator().manual_seed(seed + 200)
    routing_map = torch.zeros(TOKENS, EXPERTS, dtype=torch.bool)
    routing_map.scatter_(1, torch.randn(TOKENS, EXPERTS, generator=generator).topk(TOPK, dim=1).indices, True)
    tokens = torch.randn(TOKENS, HIDDEN, generator=generator).requires_grad_()
    probs = torch.rand(TOKENS, EXPERTS, generator=generator)
    grad = torch.randn(ROWS, HIDDEN, generator=generator)
    rows, permuted_probs, indices, _, _ = token_dispatcher.permute(
        tokens, routing_map, probs=probs, num_out_tokens=ROWS, fused=False, drop_and_pad=False
    )
    rows.backward(grad)
    return rows.detach(), permuted_probs, indices, tokens.grad


@pytest.mark.parametrize("seed", [0, 1])
def test_the_dispatch_backward_sums_each_tokens_row_grads_without_atomics(seed) -> None:
    """The dispatch backward runs no atomic accumulation and the rows do not change. In fp32 the CPU index_add and
    embedding_bag both add each token's rows in row order, so the tokens gradient is Megatron's bit for bit on any
    torch build; the bf16 sum is checked on CUDA in tests/fast-gpu/test_ergo_dispatch_backward.py."""
    with _OpNames() as reference_ops:
        expected = _dispatch_permute(seed)
    assert reference_ops.names & _ATOMIC_ACCUMULATIONS, "index_select's backward index-adds the rows"
    with _OpNames() as ordered_ops, ops.ordered_dispatch_gather():
        actual = _dispatch_permute(seed)
    assert not ordered_ops.names & _ATOMIC_ACCUMULATIONS, ordered_ops.names & _ATOMIC_ACCUMULATIONS
    _assert_bitwise(("rows", "permuted probs", "indices", "tokens grad"), actual, expected)
    assert token_dispatcher.permute is permute, "the dispatcher's permute is restored on exit"


def test_the_moe_layer_dispatches_through_the_ordered_gather(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(MoELayer, "preprocess", lambda self, *args: seen.append(token_dispatcher.permute))
    moe = ErgoMoELayer.__new__(ErgoMoELayer)
    torch.nn.Module.__init__(moe)
    moe.preprocess(None, None, None)
    assert seen[0].func is ops._ordered_gather_permute
    assert token_dispatcher.permute is permute


def _norm_reference(norm, rows, split, experts):
    weights = norm.weight.view(EXPERTS, -1)[experts]
    normed = [
        F.rms_norm(r.float(), w.shape, w, norm.eps).to(r.dtype)
        for r, w in zip(rows.split(split), weights, strict=True)
    ]
    return torch.cat(normed)


def _norm(norm, rows, split, experts):
    return norm(rows, split, experts, torch.arange(len(rows)))


def _run_norm(split, norm_fn):
    generator = torch.Generator().manual_seed(2)
    norm = ErgoExpertOutputNorm(CONFIG)
    with torch.no_grad():
        norm.weight.add_(0.1 * torch.randn(norm.weight.shape, generator=generator))
    rows = (3 * torch.randn(sum(split), HIDDEN, generator=generator)).to(torch.bfloat16).requires_grad_()
    grad = torch.randn(sum(split), HIDDEN, generator=generator).to(torch.bfloat16)
    # local experts in another order than their weights
    experts = list(range(EXPERTS))[::-1]
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: saved.append((t.dtype, t.dim(), t.numel())) or t, lambda t: t
    ):
        out = norm_fn(norm, rows, split, experts)
    out.backward(grad)
    # the norm weights are fp32 [local experts, hidden]; only a copy of the rows is larger
    kept_fp32_rows = any(dtype == torch.float32 and dim == 2 and n > EXPERTS * HIDDEN for dtype, dim, n in saved)
    return (out.detach(), rows.grad, norm.weight.grad), kept_fp32_rows


NORM_SPLITS = pytest.mark.parametrize(
    "split", [[ROWS // EXPERTS] * EXPERTS, [0, 300, 1, 700, 0, 500, 47, 500]], ids=["even", "uneven"]
)


@NORM_SPLITS
def test_the_expert_norm_matches_autograd_through_the_fp32_copy(split) -> None:
    expected, _ = _run_norm(split, _norm_reference)
    actual, _ = _run_norm(split, _norm)
    assert actual[0].dtype == actual[1].dtype == torch.bfloat16
    _assert_bitwise(("output", "rows grad", "weight grad"), actual, expected)


@NORM_SPLITS
def test_the_expert_norm_keeps_the_bf16_rows_for_backward_not_their_fp32_copy(split) -> None:
    _, keeps_fp32_rows = _run_norm(split, _norm_reference)
    assert keeps_fp32_rows, "autograd through rows.float() keeps the fp32 copy"
    _, keeps_fp32_rows = _run_norm(split, _norm)
    assert not keeps_fp32_rows


class _Send(torch.autograd.Function):
    """An all-to-all that copies and saves nothing, as Megatron's _AllToAll does across ranks."""

    @staticmethod
    def forward(ctx, rows):
        return rows.flip(0).contiguous()

    @staticmethod
    def backward(ctx, grad):
        return grad.flip(0)


class _Dispatch:
    """The alltoall dispatcher's all-to-all and sort into expert order around the routed experts."""

    split_sizes = torch.tensor([ROWS // 4] * 4)
    order = torch.tensor([2, 0, 3, 1])

    def token_dispatch(self, permuted, probs):
        return _Send.apply(permuted), probs

    def dispatch_postprocess(self, received, probs):
        rows, _ = sort_chunks_by_idxs(received, self.split_sizes, self.order)
        return rows, torch.tensor([rows.shape[0]]), probs

    def combine_preprocess(self, rows):
        return rows


def _dispatch_and_compute():
    generator = torch.Generator().manual_seed(3)
    tokens = torch.randn(TOKENS, HIDDEN, generator=generator).to(torch.bfloat16).requires_grad_()
    routing_map = torch.zeros(TOKENS, EXPERTS, dtype=torch.bool)
    routing_map.scatter_(1, torch.randn(TOKENS, EXPERTS, generator=generator).topk(TOPK, dim=1).indices, True)
    moe = ErgoMoELayer.__new__(ErgoMoELayer)
    torch.nn.Module.__init__(moe)
    moe.config = SimpleNamespace(overlap_dispatch_backward_with_experts_wgrad=False)
    moe.token_dispatcher = _Dispatch()
    moe.local_expert_indices = [0]
    moe.experts = lambda rows, tokens_per_expert, probs: (rows.float() * 1.5, None)
    moe.expert_output_norm = lambda rows, tokens_per_expert, experts, send_order: rows * 2.0
    permuted, _, _, _, _ = permute(tokens, routing_map, num_out_tokens=ROWS)
    received, probs = moe.dispatch(permuted, torch.ones(ROWS))
    out, _ = moe.routed_experts_compute(received, probs)
    out.backward(torch.linspace(-1, 1, out.numel()).view_as(out))
    return (out.detach(), tokens.grad), (permuted.numel(), received.numel())


def test_the_moe_layer_frees_the_dispatch_buffers_it_has_consumed(monkeypatch) -> None:
    release = layers._release_if_copied
    monkeypatch.setattr(layers, "_release_if_copied", lambda consumed, result: None)
    expected, sizes = _dispatch_and_compute()
    assert sizes == (ROWS * HIDDEN, ROWS * HIDDEN), "without the release both buffers stay allocated"
    monkeypatch.setattr(layers, "_release_if_copied", release)
    actual, sizes = _dispatch_and_compute()
    assert sizes == (1, 1)
    _assert_bitwise(("output", "tokens grad"), actual, expected)


def test_a_buffer_the_result_still_shares_is_kept() -> None:
    rows = torch.randn(4, 2)
    layers._release_if_copied(rows, rows)
    assert rows.numel() == 8, "a one-rank all-to-all returns its input"


def _moe_layer_config(**flags) -> SimpleNamespace:
    fields = dict(
        vars(CONFIG),
        moe_combine_in_fp32=True,
        moe_token_dispatcher_type="alltoall",
        moe_permute_fusion=False,
        moe_pad_expert_input_to_capacity=False,
        expert_tensor_parallel_size=1,
        moe_shared_expert_overlap=False,
        log_moe_overload_factor=False,
        overlap_dispatch_backward_with_experts_wgrad=False,
    )
    return SimpleNamespace(**{**fields, **flags})


@pytest.mark.parametrize("flag", ["moe_permute_fusion", "moe_pad_expert_input_to_capacity"])
def test_the_moe_layer_rejects_a_fused_or_padded_dispatcher_when_built(monkeypatch, flag) -> None:
    monkeypatch.setattr(MoELayer, "__init__", lambda self, config: torch.nn.Module.__init__(self))
    ErgoMoELayer(_moe_layer_config())
    with pytest.raises(AssertionError, match="unfused, dropless"):
        ErgoMoELayer(_moe_layer_config(**{flag: True}))


def test_row_chunks_cover_every_row_once_and_fold_a_short_tail() -> None:
    assert list(ops._row_chunks(0, 100)) == []
    assert list(ops._row_chunks(90, 100)) == [(0, 90)]
    assert list(ops._row_chunks(250, 100)) == [(0, 100), (100, 200), (200, 250)]
    assert list(ops._row_chunks(210, 100)) == [(0, 100), (100, 210)]


@pytest.mark.parametrize("split", [[256] * EXPERTS, [0, 1200, 1, 128, 0, 135, 47, 537]])
def test_the_expert_norm_upcasts_one_chunk_at_a_time(monkeypatch, split):
    """The busiest expert must not decide how many rows are fp32 at once, in the forward or the backward."""
    chunk = 128
    monkeypatch.setattr(ops, "EXPERT_NORM_CHUNK_ROWS", chunk, raising=False)
    generator = torch.Generator().manual_seed(0)
    norm = ErgoExpertOutputNorm(CONFIG)
    with torch.no_grad():
        norm.weight.add_(0.1 * torch.randn(norm.weight.shape, generator=generator))
    rows = (3 * torch.randn(sum(split), HIDDEN, generator=generator)).to(torch.bfloat16).requires_grad_()
    grad = torch.randn(sum(split), HIDDEN, generator=generator).to(torch.bfloat16)
    experts = list(range(EXPERTS))[::-1]
    weights = norm.weight.view(EXPERTS, -1)[experts]
    expected = torch.cat(
        [
            F.rms_norm(part.float(), weight.shape, weight, EPS).to(part.dtype)
            for part, weight in zip(rows.split(split), weights, strict=True)
        ]
    )
    expected_grads = torch.autograd.grad(expected, (rows, norm.weight), grad)

    with _Upcasts() as upcasts:
        out = norm(rows, split, experts, torch.arange(len(rows)))
        grads = torch.autograd.grad(out, (rows, norm.weight), grad)

    _assert_bitwise(("output", "rows grad"), (out, grads[0]), (expected, expected_grads[0]))
    # summed chunk by chunk, so it rounds differently from one sum over all of an expert's rows
    torch.testing.assert_close(grads[1], expected_grads[1], rtol=1e-5, atol=1e-6)
    assert upcasts.rows and max(upcasts.rows) <= chunk + chunk // 4


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_the_expert_norm_writes_its_rows_in_the_order_the_dispatcher_sends_them(monkeypatch, dtype) -> None:
    """It replaces the dispatcher's sort of the normed rows, and its backward needs no second tensor of every row."""
    monkeypatch.setattr(ops, "EXPERT_NORM_CHUNK_ROWS", 64)
    generator = torch.Generator().manual_seed(4)
    sent = torch.randint(0, 40, (EXPERTS, 6), generator=generator)
    order = torch.arange(sent.numel()).view(EXPERTS, 6).T.flatten()
    tokens_per_expert, total = sent.sum(1).tolist(), int(sent.sum())
    dispatcher = SimpleNamespace(combine_preprocess=lambda rows: sort_chunks_by_idxs(rows, sent.flatten(), order)[0])
    leaf = torch.randn(total, HIDDEN, generator=generator).to(dtype).requires_grad_()
    grad = torch.randn(total, HIDDEN, generator=generator).to(dtype)
    norm = ErgoExpertOutputNorm(CONFIG)
    moe = ErgoMoELayer.__new__(ErgoMoELayer)
    torch.nn.Module.__init__(moe)
    moe.token_dispatcher, moe.expert_output_norm = dispatcher, norm
    moe.local_expert_indices = list(range(EXPERTS))
    moe.experts = lambda rows, tokens_per_expert, probs: (_ExpertsOutput.apply(rows), None)
    dispatcher.dispatch_postprocess = lambda rows, probs: (rows, torch.tensor(tokens_per_expert), probs)

    expected = dispatcher.combine_preprocess(_norm_reference(norm, leaf, tokens_per_expert, list(range(EXPERTS))))
    expected_grads = torch.autograd.grad(expected, (leaf, norm.weight), grad)
    actual, _ = moe.routed_experts_compute(leaf, None)
    with _Allocations() as backward:
        actual_grads = torch.autograd.grad(actual, (leaf, norm.weight), grad)

    _assert_bitwise(("output", "rows grad"), (actual, actual_grads[0]), (expected, expected_grads[0]))
    torch.testing.assert_close(actual_grads[1], expected_grads[1], rtol=1e-5, atol=1e-6)
    assert total > 4 * 64 and backward.rows <= 64 + 64 // 4


def test_the_expert_norm_refuses_a_second_backward_over_its_overwritten_rows() -> None:
    norm = ErgoExpertOutputNorm(CONFIG)
    rows = torch.randn(EXPERTS, HIDDEN).requires_grad_() * 1.0
    out = norm(rows, [1] * EXPERTS, list(range(EXPERTS)), torch.arange(EXPERTS)).sum()
    out.backward(retain_graph=True)
    with pytest.raises(AssertionError, match="once per forward"):
        out.backward()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
