"""Inkling parameters that are replicated on every TP rank but fed TP-local data must opt into a TP gradient sum.

``q_norm`` / ``k_norm`` normalise only the rank's own ``nh // tp`` (``nkv // tp``) heads, and the router's
``shared_gate`` / ``global_scale`` and the model's ``embedding.embed_norm`` see only the rank's sequence-parallel token
shard. Their per-rank gradients are partial sums, so Megatron's ``_allreduce_non_tensor_model_parallel_grads`` has to
SUM them over the TP group.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn as nn


class _StubRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5, params_dtype: torch.dtype | None = None, **kwargs) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=params_dtype))


class _StubModule(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()


def _base_init(self: nn.Module, config=None, *args, **kwargs) -> None:
    nn.Module.__init__(self)
    self.config = config


@pytest.fixture
def inkling_layers(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    # Import Megatron before stubbing Transformer Engine so Megatron itself loads without TE.
    for name in (
        "megatron.core.parallel_state",
        "megatron.core.tensor_parallel.mappings",
        "megatron.core.transformer.attention",
        "megatron.core.transformer.mlp",
        "megatron.core.transformer.module",
        "megatron.core.transformer.moe.moe_layer",
        "megatron.core.transformer.moe.router",
    ):
        importlib.import_module(name)
    engine = ModuleType("transformer_engine")
    engine.pytorch = ModuleType("transformer_engine.pytorch")
    engine.pytorch.RMSNorm = _StubRMSNorm
    engine.pytorch.DotProductAttention = _StubModule
    te_ext = ModuleType("megatron.core.extensions.transformer_engine")
    te_ext.TELayerNormColumnParallelLinear = _StubModule
    te_ext.TERowParallelLinear = _StubModule
    monkeypatch.setitem(sys.modules, "transformer_engine", engine)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch", engine.pytorch)
    monkeypatch.setitem(sys.modules, "megatron.core.extensions.transformer_engine", te_ext)

    path = Path(__file__).resolve().parents[5] / "miles_plugins/models/inkling/layers.py"
    spec = importlib.util.spec_from_file_location("_test_inkling_layers", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Build the Inkling modules without Megatron's GPU base-class construction.
    monkeypatch.setattr(module.SelfAttention, "__init__", _base_init)
    monkeypatch.setattr(module.TopKRouter, "__init__", _base_init)
    monkeypatch.setattr(module.ps, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(module.ps, "get_tensor_model_parallel_group", lambda: None)
    return module


def _config(sequence_parallel: bool) -> SimpleNamespace:
    inkling = SimpleNamespace(
        local_layer_ids=[],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        d_rel=4,
        rel_extent=8,
        sliding_window_size=8,
        attn_backend="sdpa",
        rms_norm_eps=1e-6,
        use_sconv=False,
        n_shared_experts=1,
    )
    return SimpleNamespace(
        hidden_size=16,
        params_dtype=torch.float32,
        sequence_parallel=sequence_parallel,
        init_method=None,
        output_layer_init_method=None,
        inkling=inkling,
    )


@pytest.mark.parametrize("sequence_parallel", [True, False])
def test_qk_norm_sums_gradients_across_tp(inkling_layers: ModuleType, sequence_parallel: bool) -> None:
    """q_norm/k_norm see only the rank's own heads (with or without SP): their grads must be summed, not averaged."""
    attention = inkling_layers.InklingSelfAttention(_config(sequence_parallel), submodules=None, layer_number=1)

    for name in ("q_norm.weight", "k_norm.weight"):
        parameter = dict(attention.named_parameters())[name]
        assert getattr(parameter, "sum_gradients_across_tp_domain", False) is True, name
        assert getattr(parameter, "average_gradients_across_tp_domain", False) is False, name


def _gpt_model_init(self: nn.Module, config=None, *args, **kwargs) -> None:
    nn.Module.__init__(self)
    self.config = config
    self.pre_process, self.post_process = True, False
    self.embedding = nn.Module()


@pytest.mark.parametrize("sequence_parallel", [True, False])
def test_embed_norm_follows_sequence_parallel(
    inkling_model: ModuleType, monkeypatch: pytest.MonkeyPatch, sequence_parallel: bool
) -> None:
    """embed_norm runs on the SP-scattered embedding output: summed over TP only under SP."""
    monkeypatch.setattr(inkling_model.te, "RMSNorm", _StubRMSNorm, raising=False)
    monkeypatch.setattr(inkling_model.GPTModel, "__init__", _gpt_model_init)
    config = _config(sequence_parallel)
    config.fp32_residual_connection = False
    config.inkling.use_embed_norm = True

    model = inkling_model.InklingGPTModel(config)

    parameter = model.embedding.embed_norm.weight
    assert getattr(parameter, "sequence_parallel", None) is sequence_parallel
    assert getattr(parameter, "sum_gradients_across_tp_domain", False) is False
    assert getattr(parameter, "average_gradients_across_tp_domain", False) is False


@pytest.mark.parametrize("sequence_parallel", [True, False])
def test_router_shared_gate_follows_sequence_parallel(inkling_layers: ModuleType, sequence_parallel: bool) -> None:
    """shared_gate/global_scale consume the SP token shard, like TopKRouter.weight: summed over TP only under SP."""
    router = inkling_layers.InklingRouter(config=_config(sequence_parallel))

    for name in ("shared_gate", "global_scale"):
        parameter = getattr(router, name)
        assert getattr(parameter, "sequence_parallel", None) is sequence_parallel, name
        assert getattr(parameter, "sum_gradients_across_tp_domain", False) is False, name
        assert getattr(parameter, "average_gradients_across_tp_domain", False) is False, name
