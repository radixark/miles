"""Qwen4 (qwen4_moe) native LoRA: the TP-replicated GDN adapters, the HF target layout, served targets — no GPU."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from tests.fast.backends.megatron_utils.lora.native.naming_stub import named

from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.hf_adapter import export_lora_hf_named
from miles.backends.megatron_utils.lora.native.merge import merge_lora_into_weights
from miles.backends.megatron_utils.lora.native.modules.linear import iter_adapters
from miles.backends.megatron_utils.lora.native.registry import MODEL_SPECS, resolve_adapter_targets
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext
from miles.backends.megatron_utils.lora.native.spec.gdn import ReplicatedGDNSpec
from miles.utils.lora.hf_lora_targets import get_hf_lora_targets, resolve_hf_lora_targets

HIDDEN, KEY_DIM, VALUE_DIM, V_HEADS, RANK = 8, 4, 6, 3, 2
GDN = "model.language_model.layers.0.linear_attn."
IN_PROJ_HOSTS = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
QWEN4_CONFIG = {
    "model_type": "qwen4_moe",
    "text_config": {
        "model_type": "qwen4_moe_text",
        "num_hidden_layers": 2,
        # as load_hf_config(...).to_dict() returns it: the HF config relabels full_attention indexed_attention
        "layer_types": ["linear_attention", "indexed_attention"],
        "num_experts": 4,
        "shared_expert_intermediate_size": 16,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 2,
        "linear_num_value_heads": 3,
        "linear_value_head_dim": 2,
    },
}


def _gdn_block():
    gdn = nn.Module()
    gdn.key_dim, gdn.value_dim = KEY_DIM, VALUE_DIM
    gdn.in_proj_qkv = nn.Linear(HIDDEN, 2 * KEY_DIM + VALUE_DIM, bias=False)
    gdn.in_proj_z = nn.Linear(HIDDEN, VALUE_DIM, bias=False)
    gdn.in_proj_b = nn.Linear(HIDDEN, V_HEADS, bias=False)
    gdn.in_proj_a = nn.Linear(HIDDEN, V_HEADS, bias=False)
    gdn.out_proj = nn.Linear(VALUE_DIM, HIDDEN, bias=False)
    block = nn.Module()
    block.linear_attn = gdn
    return block


def _attach(*, targets=None, tp_size=1, tp_rank=0, sequence_parallel=False):
    block = _gdn_block()
    context = AttachContext(
        lora=LoRAConfig(rank=RANK, alpha=4, dropout=0.0, target_modules=targets),
        transformer_config=SimpleNamespace(
            hidden_size=HIDDEN, sequence_parallel=sequence_parallel, context_parallel_size=1
        ),
        tp_size=tp_size,
        tp_rank=tp_rank,
        naming=None,
    )
    attached = ReplicatedGDNSpec().attach(block, None, named(context, GDN))
    return block, attached


def _lora_parameters(block):
    return {name: parameter for name, parameter in block.named_parameters() if "lora" in name}


def test_registry_resolves_qwen4_to_the_replicated_gdn_spec():
    spec = MODEL_SPECS["qwen4_moe"]
    assert isinstance(spec.linear_attention, ReplicatedGDNSpec)
    assert spec.experts is not None and spec.experts.packed_targets


def test_every_gdn_projection_attaches_and_exports_full_width_components():
    block, attached = _attach()
    exported = dict(export_lora_hf_named(iter_adapters([block])))

    assert attached == 5
    rows = {"in_proj_q": KEY_DIM, "in_proj_k": KEY_DIM, "in_proj_v": VALUE_DIM, "in_proj_z": VALUE_DIM}
    rows |= {"in_proj_b": V_HEADS, "in_proj_a": V_HEADS, "out_proj": HIDDEN}
    for leaf, out_rows in rows.items():
        in_features = VALUE_DIM if leaf == "out_proj" else HIDDEN
        assert exported[f"{GDN}{leaf}.lora_A.weight"].shape == (RANK, in_features)
        assert exported[f"{GDN}{leaf}.lora_B.weight"].shape == (out_rows, RANK)
    assert f"{GDN}in_proj_qkv.lora_A.weight" not in exported


def test_adapters_are_replicated_across_tp_on_the_full_sequence():
    """Every rank runs the whole GDN on the gathered sequence: identical A draws, whole B, no TP grad sum."""
    rank0, _ = _attach(tp_size=2, tp_rank=0, sequence_parallel=True)
    rank1, _ = _attach(tp_size=2, tp_rank=1, sequence_parallel=True)
    params0, params1 = _lora_parameters(rank0), _lora_parameters(rank1)

    assert params0.keys() == params1.keys() and params0
    for name, parameter in params0.items():
        torch.testing.assert_close(parameter, params1[name], msg=name)
        assert not parameter.tensor_model_parallel, name
        assert not hasattr(parameter, "_lora_grad_sum_group"), name
    assert params0["linear_attn.lora_qkv_adapter.q_B"].shape == (KEY_DIM, RANK)


def test_merged_weights_reproduce_the_adapted_forward():
    block, _ = _attach()
    torch.manual_seed(1)
    with torch.no_grad():
        for parameter in _lora_parameters(block).values():
            parameter.normal_()
    weights = {name: parameter for name, parameter in block.named_parameters() if "lora" not in name}
    merged = merge_lora_into_weights([block], weights)

    gdn = block.linear_attn
    for host in (*IN_PROJ_HOSTS, "out_proj"):
        linear = getattr(gdn, host)
        x = torch.randn(5, linear.weight.shape[1])
        torch.testing.assert_close(
            linear(x), F.linear(x, merged[f"linear_attn.{host}.weight"]), rtol=1e-4, atol=1e-4, msg=host
        )


def test_partial_in_proj_selection_attaches_only_the_selected_hosts():
    block, attached = _attach(targets=(f"{GDN}in_proj_qkv", f"{GDN}in_proj_z"))
    assert attached == 2
    assert {name.split(".")[1] for name in _lora_parameters(block)} == {"lora_qkv_adapter", "lora_z_adapter"}


def test_default_layout_covers_attention_gdn_and_experts_but_not_the_indexer():
    layout = get_hf_lora_targets(QWEN4_CONFIG)
    leaves = {target.removeprefix("model.language_model.layers.*.") for target in layout.attention + layout.mlp}
    assert leaves == {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
    }
    assert layout.unembed == ("lm_head",)


def test_served_targets_name_the_gdn_components():
    targets = resolve_hf_lora_targets(QWEN4_CONFIG, target_modules=["attn", "mlp"])
    served = resolve_adapter_targets(
        QWEN4_CONFIG, targets, hf_modules=[], lora_type="canonical_lora", experts_shared_outer_loras=True
    )
    prefix = "model.language_model.layers.*.linear_attn."
    assert {f"{prefix}in_proj_q", f"{prefix}in_proj_k", f"{prefix}in_proj_v", f"{prefix}in_proj_z"} <= set(served)
    assert f"{prefix}in_proj_qkv" not in served
    with pytest.raises(AssertionError, match="pass --experts-shared-outer-loras"):
        resolve_adapter_targets(
            QWEN4_CONFIG, targets, hf_modules=[], lora_type="canonical_lora", experts_shared_outer_loras=False
        )


def test_the_qsa_indexer_is_not_attachable():
    """Qwen38NextAttention runs the indexer under no_grad, so an adapter there would never train."""
    with pytest.raises(AssertionError, match="does not implement adapters"):
        resolve_adapter_targets(
            QWEN4_CONFIG,
            ["model.language_model.layers.*.self_attn.indexer.index_qk_proj"],
            hf_modules=[],
            lora_type="canonical_lora",
            experts_shared_outer_loras=True,
        )
