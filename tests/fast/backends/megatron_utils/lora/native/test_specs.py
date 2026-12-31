"""Unit tests for the native-LoRA architecture specs and HF target contract — no GPU."""

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from tests.fast.backends.megatron_utils.lora.native.naming_stub import named

from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.registry import MODEL_SPECS
from miles.backends.megatron_utils.lora.native.registry import resolve_adapter_targets as _resolve_adapter_targets
from miles.backends.megatron_utils.lora.native.registry import validate_native_lora_args
from miles.backends.megatron_utils.lora.native.spec.attention import GQAAttentionSpec, MLAAttentionSpec
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext
from miles.utils.lora.hf_lora_targets import resolve_hf_lora_targets


def _assert_supported_architecture(config, tp_size: int = 1) -> None:
    spec = MLAAttentionSpec() if bool(getattr(config, "multi_latent_attention", False)) else GQAAttentionSpec()
    spec.validate(config, tp_size=tp_size)


def _config(*, mla=False, num_query_groups=8, q_lora_rank=1536):
    return SimpleNamespace(multi_latent_attention=mla, num_query_groups=num_query_groups, q_lora_rank=q_lora_rank)


class TestArchitectureGuards:
    def test_plain_gqa_passes(self):
        _assert_supported_architecture(_config())

    def test_mla_ignores_the_query_group_bound(self):
        _assert_supported_architecture(_config(mla=True, num_query_groups=2), tp_size=4)

    def test_query_groups_below_tp_size_rejected(self):
        with pytest.raises(AssertionError, match="num_query_groups.*--megatron-to-hf-mode bridge"):
            _assert_supported_architecture(_config(num_query_groups=2), tp_size=4)

    def test_query_groups_equal_to_tp_size_passes(self):
        _assert_supported_architecture(_config(num_query_groups=4), tp_size=4)

    def test_mla_without_q_lora_rank_rejected(self):
        """An uncompressed query path exports an unfused q_proj SGLang's qkv_a loader cannot ingest."""
        with pytest.raises(AssertionError, match="q_lora_rank"):
            _assert_supported_architecture(_config(mla=True, q_lora_rank=None))


def resolve_adapter_targets(hf_config, targets, *, hf_modules):
    return _resolve_adapter_targets(
        hf_config, targets, hf_modules=hf_modules, lora_type="canonical_lora", experts_shared_outer_loras=True
    )


def _qwen3_modules(num_layers=2):
    return [
        f"model.layers.{layer}.{module}"
        for layer in range(num_layers)
        for module in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
    ]


class TestResolveAdapterTargets:
    """Arg-time contract: HF targets from #3318's resolution, validated against the native spec."""

    def test_complete_fused_families_pass_through(self):
        targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
        assert resolve_adapter_targets({"model_type": "qwen3"}, targets, hf_modules=_qwen3_modules()) == targets

    def test_a_partial_fused_selection_is_served_as_selected(self):
        """SGLang zero-fills the absent members of a fused qkv / MLA qkv_a buffer itself."""
        for model_type, targets in [
            ("qwen3", ["model.layers.*.self_attn.q_proj", "model.layers.*.mlp.gate_proj"]),
            ("deepseek_v3", ["model.layers.*.self_attn.q_a_proj"]),
        ]:
            assert resolve_adapter_targets({"model_type": model_type}, targets, hf_modules=[]) == targets

    def test_a_dense_lone_up_proj_is_served_as_selected(self):
        """SGLang loads a dense MLP's up_proj into its own slot of the fused gate_up buffer."""
        targets = ["up_proj"]
        assert resolve_adapter_targets({"model_type": "qwen3"}, targets, hf_modules=_qwen3_modules()) == targets

    def test_a_shared_expert_lone_up_proj_is_rejected(self):
        """SGLang stacks a shared expert's gate/up adapter and drops an up_proj without its gate_proj."""
        modules = ["model.layers.1.mlp.shared_experts.gate_proj", "model.layers.1.mlp.shared_experts.up_proj"]
        with pytest.raises(AssertionError, match=r"\['model.layers.1.mlp.shared_experts.up_proj'\]"):
            resolve_adapter_targets({"model_type": "glm4_moe"}, ["up_proj"], hf_modules=modules)

    def test_shared_experts_are_attachable(self):
        targets = [f"model.layers.*.mlp.shared_experts.{leaf}" for leaf in ("gate_proj", "up_proj", "down_proj")]
        assert resolve_adapter_targets({"model_type": "glm4_moe"}, targets, hf_modules=[]) == targets

    @pytest.mark.parametrize(
        "model_type,target",
        [
            ("qwen3_moe", "model.layers.*.mlp.experts.gate_up_proj"),
            ("kimi_k2", "model.layers.*.mlp.experts.*.gate_proj"),
            ("qwen3_next", "model.layers.*.linear_attn.in_proj_qkvz"),
        ],
    )
    def test_unimplemented_projections_fail_closed(self, model_type, target):
        with pytest.raises(AssertionError, match="does not implement adapters"):
            resolve_adapter_targets({"model_type": model_type}, [target], hf_modules=[])

    def test_leaf_selectors_are_checked_against_the_modules_they_select(self):
        modules = [*_qwen3_modules(1), "model.layers.1.mlp.experts.3.gate_proj"]
        with pytest.raises(AssertionError, match=r"layers\.1\.mlp\.experts\.3\.gate_proj"):
            resolve_adapter_targets({"model_type": "qwen3"}, ["gate_proj", "up_proj"], hf_modules=modules)

    def test_shared_a_lora_is_refused(self):
        """Native gives every HF projection its own lora_A, so a request for Bridge's shared-A lora is refused."""
        with pytest.raises(AssertionError, match="--lora-type lora shares one lora_A"):
            _resolve_adapter_targets(
                {"model_type": "qwen3"},
                ["q_proj"],
                hf_modules=_qwen3_modules(),
                lora_type="lora",
                experts_shared_outer_loras=False,
            )

    def test_unregistered_model_type_fails_closed(self):
        with pytest.raises(AssertionError, match="no spec registered"):
            resolve_adapter_targets({"model_type": "gpt_oss"}, ["q_proj"], hf_modules=[])


class TestInklingSpec:
    @pytest.mark.parametrize("multimodal", [False, True], ids=["text", "multimodal"])
    def test_complete_layout_is_served_through_sglang_auto_detection(self, multimodal):
        config = dict(model_type="inkling_text", mlp_layer_types=["dense", "sparse"], n_shared_experts=0)
        if multimodal:
            config = dict(model_type="inkling_mm_model", text_config=config)
        hf_targets = resolve_hf_lora_targets(config)
        assert resolve_adapter_targets(config, hf_targets, hf_modules=[]) == "all-linear"
        with pytest.raises(AssertionError, match="verified adapter layout"):
            resolve_adapter_targets(config, [t for t in hf_targets if not t.endswith(".up_proj")], hf_modules=[])

    def test_legacy_config_uses_the_same_layout(self):
        legacy = dict(model_type="inkling_model", dense_mlp_idx=1, num_hidden_layers=2, n_shared_experts=1)
        assert resolve_adapter_targets(legacy, resolve_hf_lora_targets(legacy), hf_modules=[]) == "all-linear"

    def test_spec_carries_tml_naming_and_custom_hooks(self):
        spec = MODEL_SPECS["inkling_mm_model"]
        assert spec.fixed_targets.select_all
        assert spec.attention.hf_block == "attn"
        assert spec.attention.supported_targets == {"wq_du", "wk_dv", "wv_dv", "wr_du", "wo_ud"}
        assert spec.mlp.supported_targets == {"gate_up_proj", "down_proj"}
        assert spec.experts is not None and spec.lm_head is not None


# Newer checkpoints declare model_type inkling2; older ones inkling2_mm_model.
@pytest.mark.parametrize("model_type", ["inkling2", "inkling2_mm_model"])
class TestInkling2Spec:
    @staticmethod
    def _config(model_type):
        return dict(model_type=model_type, text_config=dict(model_type="inkling2_text", n_shared_experts=0))

    def test_serves_tmls_inkling_schema(self, model_type):
        """TML's schema: attention without the sink, shared-outer routed experts, the unembed.
        SGLang resolves "all-linear" to embed too, so the targets are explicit."""
        config = self._config(model_type)
        served = resolve_adapter_targets(config, resolve_hf_lora_targets(config), hf_modules=[])
        assert sorted(served) == sorted(
            [
                *(
                    f"model.llm.layers.*.attn.{leaf}"
                    for leaf in ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud")
                ),
                "model.llm.layers.*.mlp.experts.gate_up_proj",
                "model.llm.layers.*.mlp.experts.down_proj",
                "lm_head",
            ]
        )
        with pytest.raises(AssertionError, match="verified adapter layout"):
            resolve_adapter_targets(
                config, resolve_hf_lora_targets(config, target_modules=["attn", "mlp"]), hf_modules=[]
            )

    def test_spec_attaches_the_schema(self, model_type):
        spec = MODEL_SPECS[model_type]
        assert spec.fixed_targets.select_all
        assert spec.attention.supported_targets == {"wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud"}
        assert spec.experts is not None
        assert spec.adapts_head("model.llm.unembed")


class TestLoRAConfigSelection:
    def test_scoped_and_leaf_selectors(self):
        config = LoRAConfig(rank=2, alpha=4, dropout=0.0, target_modules=("model.layers.0.self_attn.o_proj", "q_proj"))
        assert config.selects("model.layers.0.self_attn.o_proj")
        assert not config.selects("model.layers.1.self_attn.o_proj")
        assert config.selects("model.layers.7.self_attn.q_proj")

    def test_complete_layout_selects_everything(self):
        assert LoRAConfig(rank=2, alpha=4, dropout=0.0, target_modules=None).selects(
            "language_model.layers.0.attn.wq_du"
        )


class _Linear(nn.Module):
    def __init__(self, out_features, in_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))

    def forward(self, x):
        return x @ self.weight.t(), None


def _gqa_attention(hidden=8, heads=2, head_dim=4):
    attention = nn.Module()
    attention.linear_qkv = _Linear(3 * heads * head_dim, hidden)
    attention.linear_proj = _Linear(hidden, heads * head_dim)
    attention.num_attention_heads_per_partition = heads
    attention.num_query_groups_per_partition = heads
    attention.hidden_size_per_attention_head = head_dim
    return attention


class TestAttachWalk:
    """The attach walk selects projections by their full HF path."""

    @staticmethod
    def _context(targets):
        return AttachContext(
            lora=LoRAConfig(rank=2, alpha=4, dropout=0.0, target_modules=targets),
            transformer_config=SimpleNamespace(hidden_size=8, sequence_parallel=False, layernorm_epsilon=1e-5),
            tp_size=1,
            tp_rank=0,
            naming=None,
        )

    def test_layer_scoped_target_attaches_only_that_layer(self):
        context = self._context(("model.layers.0.self_attn.o_proj",))
        layer0, layer1 = _gqa_attention(), _gqa_attention()
        assert GQAAttentionSpec().attach(layer0, None, named(context, "model.layers.0.self_attn.")) == 1
        assert GQAAttentionSpec().attach(layer1, None, named(context, "model.layers.1.self_attn.")) == 0
        assert hasattr(layer0, "lora_o_adapter") and not hasattr(layer0, "lora_qkv_adapter")
        assert not hasattr(layer1, "lora_o_adapter")

    def test_partial_fused_selection_builds_a_split_adapter_for_the_selected_rows(self):
        attention = _gqa_attention()
        GQAAttentionSpec().attach(attention, None, named(self._context(("q_proj",)), "model.layers.0.self_attn."))
        assert [projection.hf_leaf for projection in attention.lora_qkv_adapter.projection_specs] == ["q_proj"]

    def test_a_renamed_host_in_an_applicable_block_fails_instead_of_dropping_its_adapter(self):
        """A model change that renames a projection must not silently train without its adapter."""
        attention = _gqa_attention()
        attention.linear_out = attention.linear_proj
        del attention.linear_proj

        with pytest.raises(AttributeError, match="linear_proj"):
            GQAAttentionSpec().attach(attention, None, named(self._context(None), "model.layers.0.self_attn."))

    def test_a_block_the_layout_does_not_apply_to_attaches_nothing(self):
        """A hybrid model's mixer layer has no fused qkv; the GQA layout does not apply to it."""
        mixer = nn.Module()
        mixer.out_proj = _Linear(8, 8)

        assert GQAAttentionSpec().attach(mixer, None, named(self._context(None), "model.layers.0.self_attn.")) == 0


# a glob target such as ``*head`` reaches the head only through the HF module list
_HF_MODULES = ["model.embed_tokens", "model.layers.0.self_attn.q_proj", "lm_head"]


def _native_run_args(tmp_path, model_type, **overrides):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    defaults = dict(
        hf_checkpoint=str(tmp_path),
        lora_rank=8,
        lora_train_only=False,
        multi_lora=False,
        colocate=True,
        overlap_param_gather=False,
        moe_shared_expert_overlap=False,
        overlap_grad_reduce=False,
        expert_tensor_parallel_size=1,
        moe_token_dispatcher_type="alltoall",
        moe_permute_fusion=False,
        moe_expert_capacity_factor=None,
        moe_router_padding_for_quantization=False,
        fp8=None,
        fp4=None,
        hf_lora_targets=[],
        enable_mtp_training=False,
        untie_embeddings_and_output_weights=False,
        save_hf=None,
        eval_uses_snapshots=False,
        check_weight_update_replay_dir=None,
        eval_hf_dir=None,
        vocab_size=32,
    )
    return SimpleNamespace(**(defaults | overrides))


@pytest.mark.parametrize(
    "override, message",
    [
        ({"overlap_param_gather": True}, "overlap-param-gather"),
        ({"moe_shared_expert_overlap": True}, "moe-shared-expert-overlap"),
        ({"overlap_grad_reduce": True}, "overlap-grad-reduce"),
        ({"expert_tensor_parallel_size": 2}, "expert-tensor-parallel-size"),
    ],
)
def test_native_run_contract_rejects_unvalidated_configs(tmp_path, override, message):
    with pytest.raises(AssertionError, match=message):
        validate_native_lora_args(_native_run_args(tmp_path, "kimi_k3", **override), _HF_MODULES)


def test_native_run_contract_accepts_its_validated_configs(tmp_path):
    validate_native_lora_args(_native_run_args(tmp_path, "kimi_k3"), _HF_MODULES)
    validate_native_lora_args(_native_run_args(tmp_path, "kimi_k3", colocate=False), _HF_MODULES)
    validate_native_lora_args(_native_run_args(tmp_path, "kimi_k3", colocate=False, lora_train_only=True), _HF_MODULES)
    # expert TP only matters for specs whose routed experts carry adapters
    validate_native_lora_args(_native_run_args(tmp_path, "qwen3_moe", expert_tensor_parallel_size=2), _HF_MODULES)


def test_expert_tensor_parallelism_matters_only_once_the_targets_reach_the_routed_experts(tmp_path):
    attention = ["model.language_model.layers.*.self_attn.q_proj"]
    experts = [*attention, "model.language_model.layers.*.mlp.experts.gate_up_proj"]
    validate_native_lora_args(
        _native_run_args(tmp_path, "qwen3_6_moe", hf_lora_targets=attention, expert_tensor_parallel_size=2),
        _HF_MODULES,
    )
    with pytest.raises(AssertionError, match="expert-tensor-parallel-size"):
        validate_native_lora_args(
            _native_run_args(tmp_path, "qwen3_6_moe", hf_lora_targets=experts, expert_tensor_parallel_size=2),
            _HF_MODULES,
        )


@pytest.mark.parametrize(
    "override, message",
    [
        ({"moe_token_dispatcher_type": "flex"}, "moe-token-dispatcher-type alltoall"),
        ({"moe_permute_fusion": True}, "moe_permute_fusion=False"),
        ({"moe_expert_capacity_factor": 1.25}, "moe-expert-capacity-factor"),
        ({"moe_router_padding_for_quantization": True}, "moe-router-padding-for-quantization"),
        ({"fp8": "hybrid"}, "no fp8/fp4"),
        ({"fp4": "e2m1"}, "no fp8/fp4"),
    ],
)
def test_multi_lora_expert_cli_constraints_fail_at_arg_validation(tmp_path, override, message):
    experts = ["model.language_model.layers.*.mlp.experts.gate_up_proj"]
    # Single LoRA and attention-only multi-LoRA are unaffected by routed-expert slot constraints.
    validate_native_lora_args(
        _native_run_args(tmp_path, "qwen3_6_moe", hf_lora_targets=experts, multi_lora=False, **override),
        _HF_MODULES,
    )
    validate_native_lora_args(
        _native_run_args(
            tmp_path,
            "qwen3_6_moe",
            hf_lora_targets=["model.language_model.layers.*.self_attn.q_proj"],
            multi_lora=True,
            **override,
        ),
        _HF_MODULES,
    )
    with pytest.raises(AssertionError, match=message):
        validate_native_lora_args(
            _native_run_args(tmp_path, "qwen3_6_moe", hf_lora_targets=experts, multi_lora=True, **override),
            _HF_MODULES,
        )


@pytest.mark.parametrize(
    "override, message",
    [
        ({"enable_mtp_training": True}, "enable-mtp-training"),
        ({"save_hf": "/out/{rollout_id}"}, "tied lm_head adapter cannot be merged"),
        ({"eval_uses_snapshots": True, "eval_hf_dir": "/eval"}, "tied lm_head adapter cannot be merged"),
        ({"vocab_size": None}, "--vocab-size"),
    ],
)
@pytest.mark.parametrize("head_target", ["lm_head", "*head"])
def test_native_run_contract_rejects_head_adapter_configs(tmp_path, override, message, head_target):
    with pytest.raises(AssertionError, match=message):
        validate_native_lora_args(
            _native_run_args(tmp_path, "qwen3", hf_lora_targets=[head_target], **override), _HF_MODULES
        )


def test_native_run_contract_accepts_merged_export_without_a_tied_head(tmp_path):
    validate_native_lora_args(
        _native_run_args(tmp_path, "qwen3", hf_lora_targets=["q_proj"], save_hf="/out"), _HF_MODULES
    )
    validate_native_lora_args(
        _native_run_args(
            tmp_path, "qwen3", hf_lora_targets=["lm_head"], save_hf="/out", untie_embeddings_and_output_weights=True
        ),
        _HF_MODULES,
    )


def test_inkling_head_export_rows_follow_sglangs_served_vocab(tmp_path):
    """A missing or unreadable config must fail, not export the padded head SGLang cannot load."""
    from miles.backends.megatron_utils.lora.native.spec.lm_head import _read_unpadded_vocab_size

    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"vocab_size": 16, "unpadded_vocab_size": 12}}))
    assert _read_unpadded_vocab_size(str(tmp_path)) == 12
    (tmp_path / "config.json").write_text(json.dumps({"vocab_size": 16}))
    assert _read_unpadded_vocab_size(str(tmp_path)) is None
    with pytest.raises(FileNotFoundError):
        _read_unpadded_vocab_size(str(tmp_path / "missing"))


_GDN35 = "model.language_model.layers.*.linear_attn."


def _qwen3_5_resolve(targets):
    return _resolve_adapter_targets(
        {"model_type": "qwen3_5"}, targets, hf_modules=[], lora_type="canonical_lora", experts_shared_outer_loras=False
    )


class TestQwen35GDNTargets:
    def test_canonical_serves_the_in_proj_components(self):
        """SGLang stacks in_proj_q/k/v/z and in_proj_b/a, each with its own A."""
        targets = [f"{_GDN35}{leaf}" for leaf in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")]
        assert _qwen3_5_resolve(targets) == [
            f"{_GDN35}{leaf}"
            for leaf in ("in_proj_q", "in_proj_k", "in_proj_v", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
        ]

    def test_the_attn_group_is_attachable(self):
        """The attn group covers the GDN layers too."""
        text_config = {
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 2,
        }
        targets = resolve_hf_lora_targets(
            {"model_type": "qwen3_5", "text_config": text_config}, target_modules=["attn"]
        )
        served = _qwen3_5_resolve(targets)
        assert f"{_GDN35}in_proj_q" in served and f"{_GDN35}in_proj_qkv" not in served

    def test_concrete_modules_are_checked_per_layer(self):
        """With the model's module list, groups are checked on each layer's selected modules, not per selector."""
        modules = [
            f"model.language_model.layers.{layer}.linear_attn.{leaf}"
            for layer in range(2)
            for leaf in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
        ]

        def resolve(targets):
            return _resolve_adapter_targets(
                {"model_type": "qwen3_5"},
                targets,
                hf_modules=modules,
                lora_type="canonical_lora",
                experts_shared_outer_loras=False,
            )

        # a leaf selector and a scoped one complete the group only once both reach the same layer
        assert resolve(["in_proj_qkv", f"{_GDN35}in_proj_z"]) == [
            "in_proj_q",
            "in_proj_k",
            "in_proj_v",
            f"{_GDN35}in_proj_z",
        ]
        with pytest.raises(
            AssertionError, match=r"selected together in model\.language_model\.layers\.0\.linear_attn "
        ):
            resolve(["model.language_model.layers.0.linear_attn.in_proj_qkv", f"{_GDN35}in_proj_z".replace("*", "1")])

    @pytest.mark.parametrize(
        "leaves", [("in_proj_qkv",), ("in_proj_z",), ("in_proj_b",), ("in_proj_qkv", "in_proj_z", "in_proj_a")]
    )
    def test_a_partial_stacked_group_is_rejected(self, leaves):
        """SGLang stacks the components only as complete q/k/v/z and b/a groups."""
        with pytest.raises(AssertionError, match="selected together"):
            _qwen3_5_resolve([f"{_GDN35}{leaf}" for leaf in leaves])
