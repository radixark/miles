"""``--log-probs-backend fused_lm_head`` switches the output layer only when asked, and only on models with the hook.
The MTP loss is tiled only where Megatron asks the output layer for it and has no kernel of its own to answer."""

from types import SimpleNamespace

import pytest
import torch
from megatron.core.fusions import fused_linear_cross_entropy
from megatron.core.tensor_parallel import ColumnParallelLinear
from megatron.core.transformer.linear_cross_entropy import LinearCrossEntropyModule

from miles.backends.megatron_utils.lm_head import (
    LMHeadContext,
    check_model_takes_output_processor,
    hidden_states_output_processor,
    lm_head_forward_kwargs,
    tile_mtp_loss,
    tile_output_layer_cross_entropy,
)


class _ModelWithHook(torch.nn.Module):
    def forward(self, input_ids, *, output_processor=None, output_processor_context=None):
        raise NotImplementedError


class _OutputLayer(torch.nn.Module):  # ColumnParallelLinear's call signature, on one rank
    sequence_parallel = False

    def __init__(self, hidden, vocab):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(vocab, hidden))

    def forward(self, x, weight=None, runtime_gather_output=None):
        return x @ (self.weight if weight is None else weight).t(), None


class _ModelWithoutHook(torch.nn.Module):  # stands for HybridModel, whose forward has no output_processor
    def forward(self, input_ids):
        raise NotImplementedError


def _model(role):
    chunk = _ModelWithHook()
    chunk.role = role
    return [chunk]


@pytest.mark.parametrize(
    ("backend", "role"),
    [("fused", "actor"), ("torch", "actor"), ("fused_lm_head", "critic")],
    ids=["fused", "torch", "critic"],
)
def test_the_model_keeps_its_output_unless_fused_lm_head_on_the_actor(backend, role):
    assert lm_head_forward_kwargs(SimpleNamespace(log_probs_backend=backend), _model(role)) == ({}, None)


def test_other_backends_never_read_the_role():
    assert lm_head_forward_kwargs(SimpleNamespace(log_probs_backend="fused"), [_ModelWithHook()]) == ({}, None)


def test_fused_lm_head_on_the_actor_passes_the_processor_and_its_context():
    kwargs, context = lm_head_forward_kwargs(SimpleNamespace(log_probs_backend="fused_lm_head"), _model("actor"))
    assert kwargs["output_processor"] is hidden_states_output_processor
    assert kwargs["output_processor_context"] is context
    assert isinstance(context, LMHeadContext) and context.output_layer is None


@pytest.mark.parametrize("scale", [None, 0.5], ids=["megatron_without_mup", "mup"])
def test_project_scales_the_logits_as_the_model_would(scale):
    layer, context = _OutputLayer(hidden=8, vocab=16), LMHeadContext()
    hidden = hidden_states_output_processor(
        hidden_states=torch.randn(4, 1, 8),
        output_layer=layer,
        output_weight=None,
        context=context,
        **({} if scale is None else {"scale_logits": lambda logits: logits * scale}),
    )
    rows = hidden.squeeze(0)
    logits = rows @ layer.weight.t()
    torch.testing.assert_close(context.project(rows), logits if scale is None else logits * scale)


def test_a_model_with_the_hook_is_accepted():
    check_model_takes_output_processor([_ModelWithHook(), _ModelWithHook()])


def test_a_bridge_model_whose_instance_forward_is_wrapped_is_accepted():
    model = _ModelWithHook()
    model.forward = lambda *args, **kwargs: None  # miles' bridge-mode logits-only wrapper
    check_model_takes_output_processor([model])


def test_a_model_without_the_hook_is_rejected_before_the_forward():
    with pytest.raises(ValueError, match="_ModelWithoutHook does not"):
        check_model_takes_output_processor([_ModelWithHook(), _ModelWithoutHook()])


class _HybridOutputLayer(ColumnParallelLinear):  # HybridModel's layer, without Megatron's parallel state
    sequence_parallel = False

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.weight = torch.nn.Parameter(torch.randn(16, 8))


class _GptOutputLayer(LinearCrossEntropyModule, _HybridOutputLayer):  # GPTModel's layer
    pass


class _MtpModel(torch.nn.Module):  # the model attributes that tile_mtp_loss reads
    def __init__(
        self,
        *,
        post_process=True,
        mtp_num_layers=1,
        fusion=True,
        impl="linear",
        defer_wgrad=False,
        output_layer=_GptOutputLayer,
    ):
        super().__init__()
        self.post_process = post_process
        self.config = SimpleNamespace(
            mtp_num_layers=mtp_num_layers,
            cross_entropy_loss_fusion=fusion,
            cross_entropy_fusion_impl=impl,
            defer_embedding_wgrad_compute=defer_wgrad,
        )
        self.output_layer = output_layer()
        self.role = "actor"

    def _scale_logits(self, logits):
        return logits


_TILE_ARGS = SimpleNamespace(backend=SimpleNamespace(vocab_size=None), log_probs_chunk_size=-1)


@pytest.fixture
def megatron_kernel(monkeypatch):
    """Whether Megatron has a linear cross entropy kernel for the GPU. Off unless the test turns it on."""

    def set_supported(supported: bool):
        def platform():
            if not supported:
                raise ValueError("Unsupported architecture: 9")

        monkeypatch.setattr(fused_linear_cross_entropy, "Platform", platform)

    set_supported(False)
    return set_supported


def _tiled(model) -> bool:
    return "forward" in vars(model.output_layer)


@pytest.mark.parametrize(
    "model",
    [
        _MtpModel(post_process=False),
        _MtpModel(mtp_num_layers=None),
        _MtpModel(fusion=False),
        _MtpModel(impl="native"),
    ],
    ids=["not_the_last_stage", "no_mtp", "no_fusion", "native_fusion"],
)
def test_the_mtp_loss_keeps_megatrons_path_unless_it_asks_the_output_layer(megatron_kernel, model):
    tile_mtp_loss(_TILE_ARGS, [model])
    assert not _tiled(model)


def test_the_critics_value_head_is_left_alone(megatron_kernel):
    model = _MtpModel()
    model.role = "critic"
    tile_mtp_loss(_TILE_ARGS, [model])
    assert not _tiled(model)


def test_every_actor_chunk_that_computes_the_mtp_loss_is_tiled(megatron_kernel):
    chunks = [_MtpModel(post_process=False), _MtpModel()]
    tile_mtp_loss(_TILE_ARGS, chunks)
    assert [_tiled(chunk) for chunk in chunks] == [False, True]


@pytest.mark.parametrize(
    ("supported", "output_layer", "tiled"),
    [(True, _GptOutputLayer, False), (True, _HybridOutputLayer, True), (False, _GptOutputLayer, True)],
    ids=["megatrons_kernel", "hybrid_model", "gpu_without_kernel"],
)
def test_megatrons_kernel_stays_where_it_runs(megatron_kernel, supported, output_layer, tiled):
    megatron_kernel(supported)
    model = _MtpModel(output_layer=output_layer)
    tile_mtp_loss(_TILE_ARGS, [model])
    assert _tiled(model) == tiled


@pytest.mark.parametrize("supported", [False, True], ids=["tiled", "megatrons_kernel"])
def test_deferred_embedding_wgrad_is_rejected_only_on_the_tiled_path(megatron_kernel, supported):
    """Megatron stashes the output layer's input on each call, and the tiles' replay would stash it twice."""
    megatron_kernel(supported)
    model = _MtpModel(defer_wgrad=True)
    if supported:
        tile_mtp_loss(_TILE_ARGS, [model])
    else:
        with pytest.raises(ValueError, match="does not support --defer-embedding-wgrad-compute"):
            tile_mtp_loss(_TILE_ARGS, [model])


def _replaced_by_lora(model):
    model.output_layer = _OutputLayer(hidden=8, vocab=16)


def _forward_wrapped_by_lora(model):
    model.output_layer.forward = model.output_layer.forward


@pytest.mark.parametrize("adapt", [_replaced_by_lora, _forward_wrapped_by_lora])
def test_the_tiled_mtp_loss_rejects_lora_on_the_output_layer(megatron_kernel, adapt):
    model = _MtpModel()
    adapt(model)
    with pytest.raises(ValueError, match="does not support LoRA on the output layer"):
        tile_mtp_loss(_TILE_ARGS, [model])


def test_the_tiled_layer_still_returns_logits_when_not_asked_for_the_loss():
    layer = _OutputLayer(hidden=8, vocab=16)
    hidden, weight = torch.randn(4, 1, 8), torch.randn(16, 8)
    expected = [layer(hidden)[0], layer(hidden, weight=weight)[0]]
    tile_output_layer_cross_entropy(layer, vocab_size=None, tile_rows=2)
    torch.testing.assert_close(layer(hidden)[0], expected[0])
    torch.testing.assert_close(layer(hidden, weight=weight, runtime_gather_output=False)[0], expected[1])


def test_the_tiled_loss_is_per_token_only():
    layer = _OutputLayer(hidden=8, vocab=16)
    tile_output_layer_cross_entropy(layer, vocab_size=None, tile_rows=2)
    with pytest.raises(ValueError, match="per-token losses"):
        layer(torch.randn(4, 1, 8), output_cross_entropy_loss=True, labels=torch.zeros(1, 4), reduction="mean")
