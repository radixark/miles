"""LoRA projection groups in the HF model namespace; backend layouts are resolved separately."""

import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from miles.utils.lora.utils import matches_lora_target

logger = logging.getLogger(__name__)

LORA_TARGET_GROUPS = ("attn", "mlp", "unembed")


@dataclass(frozen=True)
class HfLoraTargets:
    attention: tuple[str, ...]
    mlp: tuple[str, ...]
    unembed: tuple[str, ...]
    default_train_unembed: bool = False
    # attention targets added when the backend shares one lora_A across a fused projection (--lora-type lora)
    whole_fused_attention: tuple[str, ...] = ()
    # (official Tinker name fragment, HF fragment) pairs; empty when no official export of the family was checked
    tinker_name_renames: tuple[tuple[str, str], ...] = ()
    # HF-fused module leaf -> its components' output rows, in HF row order
    component_rows_by_fused_module: tuple[tuple[str, tuple[int, ...]], ...] = ()
    # set when the family's adapters name routed experts packed and stacked (experts.gate_up_proj / down_proj, 3D);
    # the value is how gate and up rows share gate_up_proj
    packed_expert_gate_up_layout: str | None = None
    # the HF vocab: the most head lora_B rows an HF-shaped source may hold
    vocab_size: int | None = None


@dataclass(frozen=True)
class _HfLoraModelSpec:
    build_groups: Callable[[dict], tuple[tuple[str, ...], tuple[str, ...]]]
    layer_prefix: str = "model.layers.*"
    unembed: str = "lm_head"
    unwrap_text_config: bool = False
    default_train_unembed: bool = False
    # MLP projections the engines cannot serve as adapters: part of the layout only when the rollout gets the
    # base merged with the adapter (--lora-merge-for-rollout)
    served_merged_only: tuple[str, ...] = ()
    build_whole_fused_attention: Callable[[dict], tuple[str, ...]] = lambda config: ()
    tinker_name_renames: tuple[tuple[str, str], ...] = ()
    component_rows_by_fused_module: Callable[[dict], tuple[tuple[str, tuple[int, ...]], ...]] = lambda config: ()
    packed_expert_gate_up_layout: str | None = None
    # set when the trainer cannot adapt the output layer as SGLang serves it; the value is the reason
    unembed_refusal: str | None = None


# official Tinker exports (checked against SDK 0.36 exports): HF names except the head and the stacked 3D experts
_TINKER_RENAMES = (
    (".experts.w1", ".experts.gate_proj"),
    (".experts.w3", ".experts.up_proj"),
    (".experts.w2", ".experts.down_proj"),
)
_GPT_OSS_TINKER_RENAMES = (*_TINKER_RENAMES, (".attn.", ".self_attn."))


_EXPERT_INDEX = re.compile(r"\.experts\.\d+\.")


def collapse_hf_expert_modules(modules: Iterable[str]) -> list[str]:
    """The expert-agnostic HF module names of routed-expert projections, in first-seen order.

    An adapter shared across experts is one tensor with the expert axis inside it, so its name drops the
    expert index (``experts.3.gate_proj`` -> ``experts.gate_proj``), and a gate/up pair of one fused
    projection folds into the packed ``gate_up_proj`` the engine's expert buffers use.
    """
    collapsed = list(dict.fromkeys(_EXPERT_INDEX.sub(".experts.", module) for module in modules))
    folded = []
    for module in collapsed:
        prefix, _, leaf = module.rpartition(".")
        if leaf in ("gate_proj", "up_proj") and {f"{prefix}.gate_proj", f"{prefix}.up_proj"} <= set(collapsed):
            module = f"{prefix}.gate_up_proj"
        if module not in folded:
            folded.append(module)
    return folded


def _prefix_paths(prefix, *paths):
    return tuple(f"{prefix}.{path}" for path in paths)


_QKVO_ATTENTION = _prefix_paths("self_attn", "q_proj", "k_proj", "v_proj", "o_proj")
_DENSE_MLP = _prefix_paths("mlp", "gate_proj", "up_proj", "down_proj")
_ROUTED_EXPERTS = _prefix_paths("mlp.experts.*", "gate_proj", "up_proj", "down_proj")
_SHARED_EXPERTS = _prefix_paths("mlp.shared_experts", "gate_proj", "up_proj", "down_proj")
_QWEN_SHARED_EXPERT = _prefix_paths("mlp.shared_expert", "gate_proj", "up_proj", "down_proj")
_PACKED_EXPERTS = _prefix_paths("mlp.experts", "gate_up_proj", "down_proj")
_GDN_NEXT = _prefix_paths("linear_attn", "in_proj_qkvz", "in_proj_ba", "out_proj")
# official Tinker adapts no in_proj_b / in_proj_a; they stay targetable by name
_GDN_35 = _prefix_paths("linear_attn", "in_proj_qkv", "in_proj_z", "out_proj")
# a fused adapter takes the GDN in_proj whole, so it adapts in_proj_b / in_proj_a with in_proj_qkv / in_proj_z
_GDN_35_WHOLE_FUSED = _prefix_paths("linear_attn", "in_proj_b", "in_proj_a")
# GDN in_proj HF module -> the components a canonical adapter exports; official Tinker trains q / k / v / z apart
GDN_IN_PROJ_COMPONENTS_BY_MODULE = {
    "in_proj_qkv": ("in_proj_q", "in_proj_k", "in_proj_v"),
    "in_proj_z": ("in_proj_z",),
    "in_proj_b": ("in_proj_b",),
    "in_proj_a": ("in_proj_a",),
}
# SGLang stacks the components into in_proj_qkvz and in_proj_ba only as complete groups
GDN_IN_PROJ_SERVED_GROUPS = (frozenset({"in_proj_qkv", "in_proj_z"}), frozenset({"in_proj_b", "in_proj_a"}))
_KDA = _prefix_paths(
    "self_attn",
    "q_proj",
    "k_proj",
    "v_proj",
    "b_proj",
    "forget_gate.f_a_proj",
    "forget_gate.f_b_proj",
    "g_a_proj",
    "g_b_proj",
    "o_proj",
)


def _dense_targets(config):
    return _QKVO_ATTENTION, _DENSE_MLP


def _gpt_oss_targets(config):
    return _QKVO_ATTENTION, _PACKED_EXPERTS


def _deepseek_mlp_targets(config):
    mlp = []
    if config["first_k_dense_replace"] > 0:
        mlp.extend(_DENSE_MLP)
    if config["first_k_dense_replace"] < config["num_hidden_layers"]:
        mlp.extend(_PACKED_EXPERTS)
        if config["n_shared_experts"]:
            mlp.extend(_SHARED_EXPERTS)
    return tuple(mlp)


def _mla_attention_targets(config):
    query = ("q_proj",) if config["q_lora_rank"] is None else ("q_a_proj", "q_b_proj")
    return _prefix_paths("self_attn", *query, "kv_a_proj_with_mqa", "kv_b_proj", "o_proj")


def _deepseek_targets(config):
    return _mla_attention_targets(config), _deepseek_mlp_targets(config)


def _deepseek_v41_targets(config):
    # every V4.1 layer is MoE
    mlp = list(_prefix_paths("ffn.experts.*", "w1", "w2", "w3"))
    if config["n_shared_experts"]:
        mlp.extend(_prefix_paths("ffn.shared_experts", "w1", "w2", "w3"))
    return _prefix_paths("attn", "wq_a", "wq_b", "wkv", "wo_a", "wo_b"), tuple(mlp)


def _kimi_targets(config):
    # Kimi's custom HF implementation retains per-expert modules and interleaved dense layers.
    num_moe_layers = sum(
        bool(config["n_routed_experts"])
        and layer_id >= config["first_k_dense_replace"]
        and layer_id % config.get("moe_layer_freq", 1) == 0
        for layer_id in range(config["num_hidden_layers"])
    )
    mlp = []
    if num_moe_layers < config["num_hidden_layers"]:
        mlp.extend(_DENSE_MLP)
    if num_moe_layers:
        mlp.extend(_ROUTED_EXPERTS)
        if config["n_shared_experts"]:
            mlp.extend(_SHARED_EXPERTS)
    return _mla_attention_targets(config), tuple(mlp)


def _kimi_k3_targets(config):
    attention = _prefix_paths("self_attn", "o_proj", "q_a_proj", "kv_a_proj_with_mqa")
    num_moe_layers = sum(
        config["num_experts"] is not None
        and layer >= config["first_k_dense_replace"]
        and layer % config["moe_layer_freq"] == 0
        for layer in range(config["num_hidden_layers"])
    )
    mlp = list(_DENSE_MLP) if num_moe_layers < config["num_hidden_layers"] else []
    if num_moe_layers:
        mlp.extend(_prefix_paths("block_sparse_moe.experts.*", "w1", "w2", "w3"))
        if config["num_shared_experts"] is not None:
            mlp.extend(_prefix_paths("block_sparse_moe.shared_experts", "gate_proj", "up_proj", "down_proj"))
    return attention, tuple(mlp)


def _glm4_targets(config):
    # HF GLM-4 keeps gate / up fused in one dense gate_up_proj
    return _QKVO_ATTENTION, _prefix_paths("mlp", "gate_up_proj", "down_proj")


def _glm4_moe_targets(config):
    return _QKVO_ATTENTION, _deepseek_mlp_targets(config)


def _glm_dsa_targets(config):
    mlp = []
    if "dense" in config["mlp_layer_types"]:
        mlp.extend(_DENSE_MLP)
    if "sparse" in config["mlp_layer_types"]:
        mlp.extend(_PACKED_EXPERTS)
        if config["n_shared_experts"]:
            mlp.extend(_SHARED_EXPERTS)
    return _mla_attention_targets(config), tuple(mlp)


def _glm5_targets(config):
    # SGLang's DSA prefill rejects a kv_b_proj adapter (sgl-project/sglang#49848)
    attention, mlp = _glm_dsa_targets(config)
    return tuple(target for target in attention if target != "self_attn.kv_b_proj"), mlp


def _glm5_next_targets(config):
    # GLM-5.3-Flash interleaves KDA layers into the GLM-5 DSA stack
    dsa_attention, mlp = _glm_dsa_targets(config)
    attention = []
    if "linear_attention" in config["layer_types"]:
        attention.extend(_KDA)
    if "indexed_attention" in config["layer_types"]:
        attention.extend(dsa_attention)
    return tuple(dict.fromkeys(attention)), mlp


def _qwen_moe_mlp_targets(config, *, shared_expert=False):
    # Qwen3MoE serializes its num_experts alias as num_local_experts.
    num_experts = config["num_experts"] if "num_experts" in config else config["num_local_experts"]
    # These optional HF fields allow dense layers inside an otherwise MoE model.
    num_moe_layers = sum(
        bool(num_experts)
        and layer_id not in config.get("mlp_only_layers", [])
        and (layer_id + 1) % config.get("decoder_sparse_step", 1) == 0
        for layer_id in range(config["num_hidden_layers"])
    )
    mlp = []
    if num_moe_layers < config["num_hidden_layers"]:
        mlp.extend(_DENSE_MLP)
    if num_moe_layers:
        mlp.extend(_PACKED_EXPERTS)
        if shared_expert and config["shared_expert_intermediate_size"]:
            mlp.extend(_QWEN_SHARED_EXPERT)
    return tuple(mlp)


def _hybrid_attention_targets(config, linear_attention):
    attention = []
    if "full_attention" in config["layer_types"]:
        attention.extend(_QKVO_ATTENTION)
    if "linear_attention" in config["layer_types"]:
        attention.extend(linear_attention)
    return tuple(attention)


def _qwen3_moe_targets(config):
    return _QKVO_ATTENTION, _qwen_moe_mlp_targets(config)


def _qwen3_next_targets(config):
    return _hybrid_attention_targets(config, _GDN_NEXT), _qwen_moe_mlp_targets(config, shared_expert=True)


def _qwen3_5_targets(config):
    return _hybrid_attention_targets(config, _GDN_35), _DENSE_MLP


def _qwen3_5_whole_fused_attention(config):
    return _GDN_35_WHOLE_FUSED if "linear_attention" in config["layer_types"] else ()


def _gdn_35_component_rows(config):
    qk = config["linear_num_key_heads"] * config["linear_key_head_dim"]
    return (("in_proj_qkv", (qk, qk, config["linear_num_value_heads"] * config["linear_value_head_dim"])),)


def _qwen3_5_moe_targets(config):
    mlp = _PACKED_EXPERTS
    if config["shared_expert_intermediate_size"]:
        mlp += _QWEN_SHARED_EXPERT
    return _hybrid_attention_targets(config, _GDN_35), mlp


def _qwen4_moe_targets(config):
    # Qwen4ExpTextConfig relabels the checkpoint's QSA full-attention layers indexed_attention
    attention = []
    if "indexed_attention" in config["layer_types"]:
        attention.extend(_QKVO_ATTENTION)
    if "linear_attention" in config["layer_types"]:
        attention.extend(_GDN_35)
    return tuple(attention), _qwen3_5_moe_targets(config)[1]


def _inkling2_targets(config):
    # TML's Inkling schema: no adapter on attn_sink_proj; every layer is MoE without shared experts.
    assert config["n_shared_experts"] == 0, config["n_shared_experts"]
    attention = _prefix_paths("attn", "wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud")
    return attention, _PACKED_EXPERTS


def _inkling_targets(config):
    attention = _prefix_paths("self_attn", "q_proj", "k_proj", "v_proj", "r_proj", "o_proj")
    # Older Inkling configs encode leading dense layers instead of mlp_layer_types.
    layer_types = config.get("mlp_layer_types")
    if layer_types is None:
        layer_types = [
            "dense" if layer < config["dense_mlp_idx"] else "sparse" for layer in range(config["num_hidden_layers"])
        ]
    mlp = []
    if "dense" in layer_types:
        mlp.extend(_DENSE_MLP)
    if "sparse" in layer_types:
        mlp.extend(_PACKED_EXPERTS)
        if config["n_shared_experts"]:
            mlp.extend(_SHARED_EXPERTS)
    return attention, tuple(mlp)


def _ergo_targets(config):
    # the leading dense FFN has no adapter; routed experts are named stacked, one tensor per factor
    mlp = (
        _prefix_paths("feed_forward", "shared_up_proj", "shared_down_proj", "experts.up_proj", "experts.down_proj")
        if config["num_experts"]
        else ()
    )
    return _prefix_paths("attention", "wqkv", "wo"), mlp


def _mimo_v2_targets(config):
    # moe_layer_freq lists every layer's MLP: 1 for routed experts (per-expert modules), 0 for dense.
    mlp = []
    if not all(config["moe_layer_freq"]):
        mlp.extend(_DENSE_MLP)
    if any(config["moe_layer_freq"]):
        mlp.extend(_ROUTED_EXPERTS)
    return _QKVO_ATTENTION, tuple(mlp)


def _beam_targets(config):
    # The attention output gate is a separate HF projection, fused with q/k/v in Megatron's linear_qkv.
    attention = _prefix_paths("self_attn", "q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")
    mlp = []
    if "dense" in config["mlp_layer_types"]:
        mlp.extend(_DENSE_MLP)
    if "sparse" in config["mlp_layer_types"]:
        mlp.extend(_ROUTED_EXPERTS)
    return attention, tuple(mlp)


_HF_LORA_MODELS = {
    "llama": _HfLoraModelSpec(_dense_targets),
    "qwen2": _HfLoraModelSpec(_dense_targets),
    # MiMo-7B: a Qwen2 body; its MTP layers sit under model.mtp_layers
    "mimo": _HfLoraModelSpec(_dense_targets),
    "qwen3": _HfLoraModelSpec(_dense_targets, tinker_name_renames=_TINKER_RENAMES),
    "qwen3_moe": _HfLoraModelSpec(_qwen3_moe_targets, tinker_name_renames=_TINKER_RENAMES),
    "qwen3_next": _HfLoraModelSpec(_qwen3_next_targets),
    "qwen3_5_text": _HfLoraModelSpec(
        _qwen3_5_targets,
        build_whole_fused_attention=_qwen3_5_whole_fused_attention,
        tinker_name_renames=_TINKER_RENAMES,
        component_rows_by_fused_module=_gdn_35_component_rows,
    ),
    "qwen3_5_moe_text": _HfLoraModelSpec(
        _qwen3_5_moe_targets,
        build_whole_fused_attention=_qwen3_5_whole_fused_attention,
        tinker_name_renames=_TINKER_RENAMES,
        component_rows_by_fused_module=_gdn_35_component_rows,
    ),
    "qwen3_5": _HfLoraModelSpec(
        _qwen3_5_targets,
        layer_prefix="model.language_model.layers.*",
        unwrap_text_config=True,
        build_whole_fused_attention=_qwen3_5_whole_fused_attention,
        tinker_name_renames=_TINKER_RENAMES,
        component_rows_by_fused_module=_gdn_35_component_rows,
    ),
    "qwen3_5_moe": _HfLoraModelSpec(
        _qwen3_5_moe_targets,
        layer_prefix="model.language_model.layers.*",
        unwrap_text_config=True,
        build_whole_fused_attention=_qwen3_5_whole_fused_attention,
        tinker_name_renames=_TINKER_RENAMES,
        component_rows_by_fused_module=_gdn_35_component_rows,
    ),
    # Qwen4 keeps Qwen3.5-MoE's projection names; the QSA indexer runs without grad and is never a target
    "qwen4_moe": _HfLoraModelSpec(
        _qwen4_moe_targets,
        layer_prefix="model.language_model.layers.*",
        unwrap_text_config=True,
        build_whole_fused_attention=_qwen3_5_whole_fused_attention,
        component_rows_by_fused_module=_gdn_35_component_rows,
    ),
    "gpt_oss": _HfLoraModelSpec(
        _gpt_oss_targets, tinker_name_renames=_GPT_OSS_TINKER_RENAMES, packed_expert_gate_up_layout="interleaved"
    ),
    "deepseek_v2": _HfLoraModelSpec(_deepseek_targets),
    "deepseek_v3": _HfLoraModelSpec(_deepseek_targets),
    "deepseek_v32": _HfLoraModelSpec(_deepseek_targets),
    "deepseek_v41": _HfLoraModelSpec(_deepseek_v41_targets, layer_prefix="layers.*", unembed="head"),
    "kimi_k2": _HfLoraModelSpec(_kimi_targets),
    # JoyAI-LLM-Flash ships the remote DeepSeek-V3 code Kimi K2 does: per-expert modules, a leading dense layer
    "joyai_llm_flash": _HfLoraModelSpec(_kimi_targets),
    "kimi_k25": _HfLoraModelSpec(
        _kimi_targets,
        layer_prefix="language_model.model.layers.*",
        unembed="language_model.lm_head",
        unwrap_text_config=True,
    ),
    "kimi_k3": _HfLoraModelSpec(
        _kimi_k3_targets,
        layer_prefix="language_model.model.layers.*",
        unembed="language_model.lm_head",
        unwrap_text_config=True,
    ),
    "kimi_k31": _HfLoraModelSpec(
        _kimi_k3_targets,
        layer_prefix="language_model.model.layers.*",
        unembed="language_model.lm_head",
        unwrap_text_config=True,
    ),
    "glm4": _HfLoraModelSpec(_glm4_targets),
    "glm4_moe": _HfLoraModelSpec(_glm4_moe_targets),
    # GLM-4.7-Flash: MLA attention with dense / sparse MLPs chosen per layer, as GLM-5's DSA stack
    "glm4_moe_lite": _HfLoraModelSpec(_glm_dsa_targets),
    "glm_moe_dsa": _HfLoraModelSpec(_glm5_targets),
    "glm5_next": _HfLoraModelSpec(
        _glm5_next_targets, layer_prefix="model.language_model.layers.*", unwrap_text_config=True
    ),
    # dense; the attention output gate (self_attn.gate_proj) stays out until sglang's LoRA serves it
    "muse_glimmer": _HfLoraModelSpec(
        _dense_targets, layer_prefix="model.language_model.layers.*", unwrap_text_config=True
    ),
    # every layer is MoE without dense or shared experts; sglang has no LoRA for the compressed routed
    # experts, so they train only when the rollout gets the base merged with the adapter
    "muse_spark": _HfLoraModelSpec(
        lambda config: (_QKVO_ATTENTION, ()),
        layer_prefix="model.language_model.layers.*",
        unwrap_text_config=True,
        served_merged_only=_PACKED_EXPERTS,
    ),
    "mimo_v2": _HfLoraModelSpec(_mimo_v2_targets),
    "ergo": _HfLoraModelSpec(_ergo_targets, unembed="output"),
    "beam": _HfLoraModelSpec(
        _beam_targets,
        unembed_refusal="the trainer softcaps the logits inside the output layer, so its adapter would be added "
        "after the cap, while SGLang caps after the adapter",
    ),
    "inkling_text": _HfLoraModelSpec(_inkling_targets, default_train_unembed=True),
    "inkling_model": _HfLoraModelSpec(_inkling_targets, default_train_unembed=True),
    "inkling_mm_model": _HfLoraModelSpec(
        _inkling_targets,
        layer_prefix="model.language_model.layers.*",
        unwrap_text_config=True,
        default_train_unembed=True,
    ),
    "inkling2": _HfLoraModelSpec(
        _inkling2_targets,
        layer_prefix="model.llm.layers.*",
        unembed="model.llm.unembed",
        unwrap_text_config=True,
        default_train_unembed=True,
    ),
    "inkling2_mm_model": _HfLoraModelSpec(
        _inkling2_targets,
        layer_prefix="model.llm.layers.*",
        unembed="model.llm.unembed",
        unwrap_text_config=True,
        default_train_unembed=True,
    ),
}


def has_hf_lora_targets(hf_config: dict) -> bool:
    """Explicit --target-modules train any family; the adapter checkpoint and export need its layout."""
    return hf_config["model_type"] in _HF_LORA_MODELS


def get_hf_lora_targets(hf_config: dict, *, merged_rollout: bool = False) -> HfLoraTargets:
    model_type = hf_config["model_type"]
    assert model_type in _HF_LORA_MODELS, f"HF LoRA target layout is not defined for model_type={model_type!r}"
    spec = _HF_LORA_MODELS[model_type]
    text_config = hf_config["text_config"] if spec.unwrap_text_config else hf_config
    attention, mlp = spec.build_groups(text_config)
    if merged_rollout:
        mlp = (*mlp, *spec.served_merged_only)
    return HfLoraTargets(
        attention=_prefix_paths(spec.layer_prefix, *attention),
        mlp=_prefix_paths(spec.layer_prefix, *mlp),
        unembed=(spec.unembed,),
        default_train_unembed=spec.default_train_unembed,
        whole_fused_attention=_prefix_paths(spec.layer_prefix, *spec.build_whole_fused_attention(text_config)),
        tinker_name_renames=spec.tinker_name_renames,
        component_rows_by_fused_module=spec.component_rows_by_fused_module(text_config),
        vocab_size=text_config.get("vocab_size"),
        packed_expert_gate_up_layout=spec.packed_expert_gate_up_layout,
    )


def resolve_hf_lora_layout(hf_config: dict, *, merged_rollout: bool = False) -> list[str] | None:
    """Every HF projection the model's LoRA layout serves; None for a model without a layout table, which
    only takes explicit targets."""
    if hf_config["model_type"] not in _HF_LORA_MODELS:
        return None
    return resolve_hf_lora_targets(hf_config, target_modules=list(LORA_TARGET_GROUPS), merged_rollout=merged_rollout)


def unembed_lora_targets(targets: list[str], hf_config: dict) -> list[str]:
    """The resolved HF targets that adapt the output layer."""
    spec = _HF_LORA_MODELS.get(hf_config["model_type"])
    unembed = spec.unembed if spec is not None else _HfLoraModelSpec.unembed
    return [target for target in targets if matches_lora_target(unembed, target)]


def assert_unembed_lora_is_supported(targets: list[str], hf_config: dict) -> None:
    spec = _HF_LORA_MODELS.get(hf_config["model_type"])
    adapted = unembed_lora_targets(targets, hf_config)
    if adapted and spec is not None and spec.unembed_refusal is not None:
        raise ValueError(
            f"LoRA on the output layer ({adapted}) is not supported for {hf_config['model_type']}: "
            f"{spec.unembed_refusal}; leave it out of --target-modules, e.g. --target-modules attn,mlp"
        )


def resolve_hf_lora_targets(
    hf_config: dict,
    *,
    target_modules: list[str] | None = None,
    whole_fused: bool = False,
    merged_rollout: bool = False,
) -> list[str]:
    """`whole_fused`: the backend shares one lora_A across a fused projection (--lora-type lora), so the attn
    group adapts a Qwen3.5 GDN in_proj whole, in_proj_b / in_proj_a included."""
    if target_modules is None or target_modules == ["all-linear"]:
        layout = get_hf_lora_targets(hf_config, merged_rollout=merged_rollout)
        target_modules = ["attn", "mlp", *(["unembed"] if layout.default_train_unembed else [])]
    assert target_modules and "all-linear" not in target_modules, "Use all-linear alone or provide explicit targets"
    if not any(target in LORA_TARGET_GROUPS for target in target_modules):
        return list(target_modules)

    layout = get_hf_lora_targets(hf_config, merged_rollout=merged_rollout)
    attention = layout.attention + (layout.whole_fused_attention if whole_fused else ())
    groups = dict(zip(LORA_TARGET_GROUPS, (attention, layout.mlp, layout.unembed), strict=True))
    targets = [module for target in target_modules for module in groups.get(target, (target,))]
    assert targets, "At least one trainable LoRA module group is required"
    return list(dict.fromkeys(targets))


def expand_packed_hf_lora_targets(targets: list[str], modules: list[str]) -> list[str]:
    added, replaced = [], set()
    for gate in targets:
        if gate.rsplit(".", 1)[-1] != "gate_proj":
            continue
        prefix = gate.removesuffix("gate_proj")
        up, packed = prefix + "up_proj", prefix + "gate_up_proj"
        if up not in targets or not any(matches_lora_target(module, packed) for module in modules):
            continue
        if not any(matches_lora_target(packed, target) for target in targets):
            added.append(packed)
        replaced.update(
            target for target in (gate, up) if not any(matches_lora_target(module, target) for module in modules)
        )
    if added:
        logger.warning("Expanding paired gate_proj/up_proj LoRA targets to packed HF targets: %s", added)
    return list(dict.fromkeys([target for target in targets if target not in replaced] + added))


def parse_lora_targets(value: str | list[str] | None) -> list[str] | None:
    if value is None:
        return None
    targets = value.split(",") if isinstance(value, str) else value
    targets = [target.strip() for target in targets]
    assert targets and all(targets), "LoRA target lists must not contain empty entries"
    return list(dict.fromkeys(targets))


_INDEX_SEGMENT_PATTERN = re.compile(r"(?<=\.)(?:\d|\?|\[!?\]?[^\]]*\]|\*)+(?=\.|$)")


def _covers_wildcard_template(template: str, pattern: str) -> bool:
    if "." not in pattern:
        return matches_lora_target(template, pattern)
    # Two-char NUL sentinel ensures single-char globs (?, [...]) cannot match a multi-digit index segment.
    return all(matches_lora_target(template.replace("*", sample), pattern) for sample in ("0", "1", "\x00\x00"))


def exclude_hf_lora_targets(targets: list[str], exclusions: list[str], *, reject_partial: bool = False) -> list[str]:
    selected: list[str] = []
    partial: list[tuple[str, str]] = []
    for target in targets:
        if "*" not in target:
            if not any(matches_lora_target(target, pattern) for pattern in exclusions):
                selected.append(target)
            continue
        if any(_covers_wildcard_template(target, pattern) for pattern in exclusions):
            continue
        selected.append(target)
        if reject_partial:
            for pattern in exclusions:
                if "." in pattern and matches_lora_target(target, _INDEX_SEGMENT_PATTERN.sub("*", pattern)):
                    partial.append((pattern, target))

    assert not partial, (
        f"--exclude-modules {sorted({pattern for pattern, _ in partial})} partially matches wildcard targets "
        f"{sorted({target for _, target in partial})[:4]}, which cannot be excluded per layer or per expert "
        "without a concrete HF module list; exclude the whole wildcard target instead"
    )
    assert selected, "LoRA target selection is empty after --exclude-modules"
    return selected


def expand_hf_lora_targets(targets: list[str], layout: HfLoraTargets) -> list[str]:
    available = layout.attention + layout.mlp + layout.unembed
    for target in targets:
        assert any(
            matches_lora_target(module, target) for module in available
        ), f"LoRA target {target!r} is not an HF target of this model"
    return [module for module in available if any(matches_lora_target(module, target) for target in targets)]


def gdn_in_proj_served_targets(modules: list[str], hf_targets: list[str], hf_block: str = "linear_attn") -> list[str]:
    """Check the GDN in_proj selection of canonical adapters and name its targets after the exported components.

    ``modules`` are the HF modules the targets select (the targets themselves when the model lists none).
    """
    leaves_by_block: dict[str, set[str]] = {}
    for module in modules:
        block, _, leaf = module.rpartition(".")
        if block.endswith(hf_block) or not block:
            leaves_by_block.setdefault(block, set()).add(leaf)
    for block, leaves in leaves_by_block.items():
        for group in GDN_IN_PROJ_SERVED_GROUPS:
            assert leaves & group in (set(), group), (
                f"GDN LoRA needs {sorted(group)} selected together in {block or hf_block} "
                f"(got {sorted(leaves & group)}): SGLang serves the components only as a stacked group"
            )
    gdn_modules = [module for module in modules if module.rpartition(".")[0].endswith(hf_block)]
    served = []
    for target in hf_targets:
        block, dot, leaf = target.rpartition(".")
        # a wildcard block (``*.in_proj_qkv``) is a GDN target when it reaches a GDN module
        in_gdn = any(matches_lora_target(module, target) for module in gdn_modules) or block.endswith(hf_block)
        if leaf in GDN_IN_PROJ_COMPONENTS_BY_MODULE and (in_gdn or not block):
            served.extend(f"{block}{dot}{component}" for component in GDN_IN_PROJ_COMPONENTS_BY_MODULE[leaf])
        else:
            served.append(target)
    return served
