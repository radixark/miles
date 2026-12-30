"""Glimmer attention, MLP and PEFT interoperability on CPU."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.hf_adapter import export_lora_hf_named, load_lora_adapter_hf
from miles.backends.megatron_utils.lora.native.modules.linear import iter_adapters
from miles.backends.megatron_utils.lora.native.naming import ConverterNaming
from miles.backends.megatron_utils.lora.native.registry import attention_target_modules_csv, resolve_config_spec
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext
from miles.backends.megatron_utils.megatron_to_hf import convert_to_hf
from miles.utils.lora.hf_lora_targets import get_hf_lora_targets
from miles_plugins.models.muse_glimmer.provider import _validate_geometry

_HF = {"model_type": "muse_glimmer", "text_config": {"vocab_size": 24}}
_CONFIG = SimpleNamespace(
    num_layers=1,
    num_attention_heads=4,
    num_query_groups=2,
    hidden_size=8,
    ffn_hidden_size=12,
    kv_channels=2,
    vocab_size=24,
    sequence_parallel=False,
    attention_output_gate=True,
    gated_linear_unit=True,
)
_LAYER = "model.language_model.layers.0"


def _attach(targets, tp_size=1, tp_rank=0):
    layer = nn.Module()
    layer.layer_number = 1
    layer.self_attention = nn.Module()
    attention = layer.self_attention
    attention.num_attention_heads_per_partition = 4 // tp_size
    attention.num_query_groups_per_partition = 2 // tp_size
    attention.hidden_size_per_attention_head = 2

    def linear(cols, rows, partition_dim):
        host = nn.Linear(cols, rows, bias=False)
        host.weight.tensor_model_parallel = True
        host.weight.partition_dim = partition_dim
        return host

    attention.linear_qkv = linear(8, 24 // tp_size, 0)
    attention.linear_proj = linear(8 // tp_size, 8, 1)
    layer.mlp = nn.Module()
    layer.mlp.linear_fc1 = linear(8, 24 // tp_size, 0)
    layer.mlp.linear_fc2 = linear(12 // tp_size, 8, 1)
    context = AttachContext(
        lora=LoRAConfig(rank=2, alpha=2, dropout=0, target_modules=targets),
        transformer_config=_CONFIG,
        tp_size=tp_size,
        tp_rank=tp_rank,
        naming=ConverterNaming(
            SimpleNamespace(backend=_CONFIG), "museglimmerconfig", tp_size, lambda name: name.startswith(_LAYER)
        ),
    )
    _, spec = resolve_config_spec(_HF)
    spec.validate(context)
    spec.attention.attach(attention, layer, context)
    spec.mlp.attach(layer.mlp, layer, context)
    return layer


def test_glimmer_peft_round_trip_and_grouped_gate(tmp_path):
    targets = get_hf_lora_targets(_HF)
    layer = _attach(targets.attention + targets.mlp)
    weights = {}
    for i, (leaf, rows, cols) in enumerate(
        (
            ("self_attn.q_proj", 8, 8),
            ("self_attn.gate_proj", 8, 8),
            ("self_attn.k_proj", 4, 8),
            ("self_attn.v_proj", 4, 8),
            ("self_attn.o_proj", 8, 8),
            ("mlp.gate_proj", 12, 8),
            ("mlp.up_proj", 12, 8),
            ("mlp.down_proj", 8, 12),
        )
    ):
        weights[f"{_LAYER}.{leaf}.lora_A.weight"] = torch.full((2, cols), float(i + 1))
        weights[f"{_LAYER}.{leaf}.lora_B.weight"] = (
            torch.arange(rows * 2, dtype=torch.float32).reshape(rows, 2) + 32 * i
        )
    save_file(
        {f"base_model.model.{key}": value for key, value in weights.items()}, tmp_path / "adapter_model.safetensors"
    )
    assert load_lora_adapter_hf([layer], str(tmp_path)) == len(weights)
    exported = dict(export_lora_hf_named(iter_adapters([layer]), dtype=torch.float32))
    torch.testing.assert_close(exported, weights, rtol=0, atol=0)
    adapter = layer.self_attention.lora_qkv_adapter
    x = torch.ones(3, 8)
    actual = adapter.project_up(adapter.project_down(x))
    projections = []
    for leaf in ("q", "gate", "k", "v"):
        prefix = f"{_LAYER}.self_attn.{leaf}_proj"
        projections.append((weights[f"{prefix}.lora_B.weight"] @ weights[f"{prefix}.lora_A.weight"]).chunk(2))
    packed = torch.cat([projection[group] for group in range(2) for projection in projections])
    torch.testing.assert_close(actual, x @ packed.T, rtol=0, atol=0)


def test_glimmer_attention_only_targets_exclude_mlp_gate():
    layer = _attach(tuple(attention_target_modules_csv(_HF).split(",")))
    assert not list(iter_adapters([layer.mlp]))
    assert len(dict(export_lora_hf_named(iter_adapters([layer])))) == 10


def test_glimmer_raw_weights():
    args = SimpleNamespace(backend=_CONFIG)
    fused = torch.arange(24 * 8).reshape(24, 8)
    name = "module.module.decoder.layers.0.self_attention.linear_qkv.weight"
    converted = dict(convert_to_hf(args, "MuseGlimmerConfig", name, fused))
    for leaf, indices in {
        "q": [0, 1, 2, 3, 12, 13, 14, 15],
        "gate": [4, 5, 6, 7, 16, 17, 18, 19],
        "k": [8, 9, 20, 21],
        "v": [10, 11, 22, 23],
    }.items():
        assert torch.equal(converted[f"{_LAYER}.self_attn.{leaf}_proj.weight"], fused[indices])
    norm = torch.arange(8, dtype=torch.float32)
    assert torch.equal(
        dict(convert_to_hf(args, "muse_glimmer", "decoder.final_norm.weight", norm))[
            "model.language_model.norm.weight"
        ],
        norm,
    )
    with pytest.raises((ValueError, RuntimeError)):
        convert_to_hf(args, "muse_glimmer", name, fused[:-1])


@pytest.mark.parametrize("rank", [0, 1])
def test_tp2_qkvo_adapter_leaves_gate_zero(tmp_path, rank):
    modules = ("q_proj", "k_proj", "v_proj", "o_proj")
    layer = _attach(modules, tp_size=2, tp_rank=rank)
    weights = {}
    for i, leaf in enumerate(modules):
        rows = 4 if leaf in ("k_proj", "v_proj") else 8
        weights[f"{_LAYER}.self_attn.{leaf}.lora_A.weight"] = torch.full((2, 8), float(i + 1))
        weights[f"{_LAYER}.self_attn.{leaf}.lora_B.weight"] = (
            torch.arange(rows, dtype=torch.float32).view(-1, 1).repeat(1, 2)
        )
    save_file(weights, tmp_path / "adapter_model.safetensors")
    assert load_lora_adapter_hf([layer], str(tmp_path)) == len(weights)
    adapter = layer.self_attention.lora_qkv_adapter
    x = torch.ones(1, 8)
    actual = adapter.project_up(adapter.project_down(x))
    q = torch.arange(8).chunk(2)[rank] * 16
    kv = torch.arange(4).chunk(2)[rank] * 16
    expected = torch.cat((q, torch.zeros(4), 2 * kv, 3 * kv))
    torch.testing.assert_close(actual[0], expected, atol=0, rtol=0)


def test_provider_checks_raw_export_geometry():
    text = SimpleNamespace(
        num_hidden_layers=1,
        hidden_size=8,
        intermediate_size=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=2,
        vocab_size=24,
    )
    _validate_geometry(_CONFIG, text)
    text.num_key_value_heads = 1
    with pytest.raises(ValueError, match="num_query_groups"):
        _validate_geometry(_CONFIG, text)


@pytest.mark.parametrize("fail", [False, True])
def test_raw_glimmer_base_load_hides_and_restores_adapters(monkeypatch, fail):
    from contextlib import nullcontext

    from miles.backends.megatron_utils import checkpoint
    from miles_plugins.models.muse_glimmer import MODEL_PROVIDER

    layer = _attach(get_hf_lora_targets(_HF).attention)
    layer.config = SimpleNamespace(share_embeddings_and_output_weights=False)
    before = dict(layer.named_parameters())
    args = SimpleNamespace(
        custom_model_provider_path=SimpleNamespace(path=MODEL_PROVIDER),
        megatron_to_hf_mode="raw",
        backend=SimpleNamespace(fp16=False, bf16=True),
    )

    def load_base(model):
        assert not list(iter_adapters(model))
        assert set(dict(model[0].named_parameters())) == {
            "self_attention.linear_qkv.weight",
            "self_attention.linear_proj.weight",
            "mlp.linear_fc1.weight",
            "mlp.linear_fc2.weight",
        }
        if fail:
            raise ValueError("missing checkpoint tensor")
        with torch.no_grad():
            model[0].self_attention.linear_qkv.weight.fill_(3)

    bridge = SimpleNamespace(load_hf_weights=load_base)
    monkeypatch.setattr(checkpoint.megatron_bridge_utils, "load_auto_bridge", lambda path: bridge)
    with pytest.raises(ValueError, match="missing checkpoint") if fail else nullcontext():
        checkpoint._load_checkpoint_hf([layer], None, args, "/unused")
    assert dict(layer.named_parameters()) == before
    if not fail:
        assert torch.all(layer.self_attention.linear_qkv.weight == 3)


def test_provider_rejects_bridge_without_absolute_final_norm(monkeypatch):
    import sys

    from miles_plugins.models.muse_glimmer.provider import _require_glimmer_bridge

    legacy = SimpleNamespace(MuseGlimmerTransformerConfig=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "megatron.bridge.models.muse_glimmer", legacy)
    with pytest.raises(RuntimeError, match="absolute final RMSNorm.*docs/advanced/lora.md"):
        _require_glimmer_bridge()
