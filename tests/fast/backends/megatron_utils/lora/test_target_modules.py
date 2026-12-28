import json
from types import SimpleNamespace

import pytest

from miles.backends.megatron_utils.lora.target_modules import check_fused_lora_selection, resolve_megatron_lora_targets
from miles.utils.hf_utils.weight_mapping import HfWeightMapping
from miles.utils.lora.hf_lora_targets import resolve_hf_lora_targets


class _Mapping(SimpleNamespace):
    def resolve(self, captures):
        def expand(name):
            for value in captures:
                name = name.replace("*", value, 1)
            return name

        hf = [self.hf_param] if isinstance(self.hf_param, str) else self.hf_param.values()
        return _mapping(expand(self.megatron_param), *(expand(name) for name in hf))


def _mapping(megatron, *hf):
    return _Mapping(megatron_param=megatron, hf_param=hf[0] if len(hf) == 1 else dict(enumerate(hf)))


def _resolve(targets, mappings, parameter_names, *, canonical=False, hf_mapping=None):
    return resolve_megatron_lora_targets(
        targets,
        mappings,
        parameter_names=set(parameter_names),
        hf_mapping=hf_mapping or HfWeightMapping(frozenset()),
        canonical=canonical,
    )


_QKV = _mapping(
    "decoder.layers.*.self_attention.linear_qkv.weight",
    *(f"model.layers.*.self_attn.{p}_proj.weight" for p in ("q", "k", "v")),
)
_BEAM_QGKV = _mapping(_QKV.megatron_param, *_QKV.hf_param.values(), "model.layers.*.self_attn.gate_proj.weight")


@pytest.mark.parametrize(
    "mtp_source",
    ["mtp.layers.0.self_attn.o_proj.weight", "model.layers.1.self_attn.o_proj.weight"],
    ids=["separate-namespace", "appended-layer"],
)
def test_scoped_attention_excludes_mtp(mtp_source):
    targets = resolve_hf_lora_targets({"model_type": "qwen3"}, target_modules=["attn"])
    output = _mapping("decoder.layers.*.self_attention.linear_proj.weight", "model.layers.*.self_attn.o_proj.weight")
    mtp = _mapping("mtp.layers.*.self_attention.linear_proj.weight", mtp_source)
    megatron_parameters = [
        "decoder.layers.0.self_attention.linear_qkv.weight",
        "decoder.layers.0.self_attention.linear_proj.weight",
        "mtp.layers.0.self_attention.linear_proj.weight",
    ]
    hf_mapping = HfWeightMapping(frozenset(f"model.layers.0.self_attn.{p}_proj.weight" for p in ("q", "k", "v", "o")))
    selected = _resolve(targets, [_QKV, output, mtp], megatron_parameters, hf_mapping=hf_mapping)
    assert set(selected) == {
        "decoder.layers.*.self_attention.linear_qkv",
        "decoder.layers.*.self_attention.linear_proj",
    }


def test_fused_selection_cannot_silently_expand():
    targets = ["model.layers.*.self_attn.q_proj"]
    with pytest.raises(AssertionError, match="requires all HF targets"):
        _resolve(targets, [_QKV], ["decoder.layers.0.self_attention.linear_qkv.weight"])
    adapter_targets = _resolve(targets, [_QKV], ["decoder.layers.0.self_attention.linear_qkv.weight"], canonical=True)
    assert adapter_targets == ["decoder.layers.*.self_attention.linear_q"]


def test_canonical_lora_refuses_a_projection_its_fused_module_cannot_split():
    """An attention gate_proj fused into linear_qkv would otherwise be named as the MLP's linear_fc1_gate, a
    module the attention block does not have, and train with no adapter."""
    targets = [name.removesuffix(".weight") for name in _BEAM_QGKV.hf_param.values()]
    with pytest.raises(AssertionError, match="no split adapter for .*gate_proj.* in linear_qkv"):
        _resolve(targets, [_BEAM_QGKV], ["decoder.layers.0.self_attention.linear_qkv.weight"], canonical=True)


@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "sequential"])
def test_expert_representations_are_alternatives(grouped):
    target = "model.layers.*.mlp.experts.*.down_proj"
    mappings = [
        _mapping("decoder.layers.*.mlp.experts.linear_fc2.weight*", target + ".weight"),
        _mapping("decoder.layers.*.mlp.experts.local_experts.*.linear_fc2.weight", target + ".weight"),
    ]
    module = "decoder.layers.0.mlp.experts." + ("linear_fc2" if grouped else "local_experts.0.linear_fc2")
    parameter = module + (".weight0" if grouped else ".weight")
    selected = _resolve([target], mappings, [parameter])
    assert len(selected) == 1
    assert ("local_experts" in next(iter(selected))) != grouped
    with pytest.raises(AssertionError, match="no Megatron modules"):
        _resolve([target], mappings, ["decoder.layers.0.mlp.linear_fc2.weight"])


def test_missing_hf_mapping_is_not_a_megatron_passthrough():
    with pytest.raises(AssertionError, match="no Megatron modules"):
        _resolve(
            ["model.layers.*.self_attn.unknown_proj"], [_QKV], ["decoder.layers.0.self_attention.linear_qkv.weight"]
        )


def test_one_to_one_mapping_keeps_bridge_module_name():
    target = "model.layers.*.self_attn.o_proj"
    mapping = _mapping("decoder.layers.*.self_attention.output_projection.weight", target + ".weight")
    adapter_targets = _resolve(
        [target], [mapping], ["decoder.layers.0.self_attention.output_projection.weight"], canonical=True
    )
    assert adapter_targets == ["decoder.layers.*.self_attention.output_projection"]


def test_absent_fused_alternative_does_not_reject_selection():
    mappings = [
        _mapping(
            "decoder.layers.*.self_attention.fused_qkv.weight",
            *(f"model.layers.*.self_attn.{p}_proj.weight" for p in ("q", "k", "v")),
        ),
        _mapping("decoder.layers.*.self_attention.linear_q.weight", "model.layers.*.self_attn.q_proj.weight"),
    ]
    selected = _resolve(["q_proj"], mappings, ["decoder.layers.0.self_attention.linear_q.weight"])
    assert set(selected) == {"decoder.layers.*.self_attention.linear_q"}


def test_canonical_selection_cannot_expand_across_layers():
    with pytest.raises(AssertionError, match="different projections"):
        _resolve(
            ["model.layers.0.self_attn.q_proj", "model.layers.1.self_attn.k_proj"],
            [_QKV],
            [f"decoder.layers.{layer}.self_attention.linear_qkv.weight" for layer in range(2)],
            canonical=True,
        )


def _gdn_in_proj(*hf_leaves):
    return _mapping(
        "decoder.layers.*.self_attention.in_proj.weight",
        *(f"model.layers.*.linear_attn.{leaf}.weight" for leaf in hf_leaves),
    )


_GDN_PARAMETER = ["decoder.layers.0.self_attention.in_proj.weight"]
_QWEN3_5_IN_PROJ = _gdn_in_proj("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")


def test_canonical_gdn_in_proj_adapts_the_selected_components():
    """Official Tinker trains in_proj_q/k/v/z with their own A and leaves b/a frozen."""
    targets = [f"model.layers.*.linear_attn.{leaf}" for leaf in ("in_proj_qkv", "in_proj_z")]
    assert set(_resolve(targets, [_QWEN3_5_IN_PROJ], _GDN_PARAMETER, canonical=True)) == {
        f"decoder.layers.*.self_attention.in_proj_{component}" for component in ("q", "k", "v", "z")
    }
    with pytest.raises(AssertionError, match="requires all HF targets"):
        _resolve(targets, [_QWEN3_5_IN_PROJ], _GDN_PARAMETER)


def test_canonical_gdn_in_proj_with_every_target_adapts_all_six_components():
    targets = [f"model.layers.*.linear_attn.{leaf}" for leaf in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")]
    assert set(_resolve(targets, [_QWEN3_5_IN_PROJ], _GDN_PARAMETER, canonical=True)) == {
        f"decoder.layers.*.self_attention.in_proj_{component}" for component in ("q", "k", "v", "z", "b", "a")
    }


def test_qwen3_next_in_proj_stays_one_fused_adapter():
    targets = [f"model.layers.*.linear_attn.{leaf}" for leaf in ("in_proj_qkvz", "in_proj_ba")]
    mapping = _gdn_in_proj("in_proj_qkvz", "in_proj_ba")
    assert _resolve(targets, [mapping], _GDN_PARAMETER, canonical=True) == ["decoder.layers.*.self_attention.in_proj"]


def _fake_bridge(monkeypatch, mappings, hf_modules):
    registry = SimpleNamespace(get_all_mappings=lambda: list(mappings))
    bridge = SimpleNamespace(
        hf_pretrained=SimpleNamespace(config=None), _model_bridge=SimpleNamespace(mapping_registry=lambda: registry)
    )
    monkeypatch.setattr("miles.utils.megatron_bridge_utils.load_auto_bridge", lambda checkpoint: bridge)
    monkeypatch.setattr(
        "miles.backends.megatron_utils.lora.target_modules.HfWeightMapping.from_config",
        lambda config: HfWeightMapping(frozenset(hf_modules)),
    )


def _normalize(monkeypatch, targets, *, canonical):
    from miles.backends.megatron_utils.lora.target_modules import normalize_lora_targets_to_hf

    _fake_bridge(monkeypatch, [_QWEN3_5_IN_PROJ], ())
    return normalize_lora_targets_to_hf("/ckpt", targets, canonical=canonical, exclude_modules=[])


def test_a_gdn_component_selector_cannot_widen_to_its_whole_hf_module(monkeypatch):
    """in_proj_q alone would train in_proj_k and in_proj_v too, since HF holds q/k/v in one in_proj_qkv."""
    with pytest.raises(AssertionError, match=r"no Bridge mapping: \['in_proj_q'\]; a GDN q/k/v selector must cover"):
        _normalize(monkeypatch, ["in_proj_q", "in_proj_z"], canonical=True)
    with pytest.raises(AssertionError, match=r"no Bridge mapping: \['in_proj_q'\]$"):
        _normalize(monkeypatch, ["in_proj_q"], canonical=False)
    assert _normalize(monkeypatch, ["in_proj_[qkv]", "in_proj_z"], canonical=True) == [
        "model.layers.*.linear_attn.in_proj_qkv",
        "model.layers.*.linear_attn.in_proj_z",
    ]


def _check_fused(monkeypatch, targets, *, canonical, mappings=(_QWEN3_5_IN_PROJ,), layers=2):
    leaves = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "in_proj_qkvz", "in_proj_ba")
    _fake_bridge(
        monkeypatch,
        mappings,
        {f"model.layers.{layer}.linear_attn.{leaf}.weight" for layer in range(layers) for leaf in leaves},
    )
    check_fused_lora_selection("/ckpt", targets, canonical=canonical)


_OFFICIAL_GDN = ["model.layers.*.linear_attn.in_proj_qkv", "model.layers.*.linear_attn.in_proj_z"]


def test_bridge_only_fused_selection_uses_the_checkpoint_index(monkeypatch, tmp_path):
    """Beam has no Transformers parameter list. Its attention gate shares a leaf name with the MLP gate."""
    _fake_bridge(monkeypatch, [_BEAM_QGKV], ())
    weights = dict.fromkeys(_BEAM_QGKV.resolve(("0",)).hf_param.values(), "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))

    with pytest.raises(AssertionError, match="linear_qkv.*--target-modules") as exc:
        check_fused_lora_selection(tmp_path, ["q_proj"], canonical=False)
    assert "--target-modules 'decoder.layers.*.self_attention.linear_qkv'" in str(exc.value)
    assert "canonical_lora" not in str(exc.value)
    targets = resolve_hf_lora_targets({"model_type": "beam", "mlp_layer_types": ["dense"]})
    check_fused_lora_selection(tmp_path, targets, canonical=False)


def test_shared_a_lora_refuses_part_of_a_fused_module_at_argument_time(monkeypatch):
    missing = r"\['in_proj_a', 'in_proj_b'\]"
    with pytest.raises(AssertionError, match=rf"add {missing} to --target-modules or pass --lora-type canonical_lora"):
        _check_fused(monkeypatch, _OFFICIAL_GDN, canonical=False)


def test_canonical_lora_adapts_part_of_a_splittable_fused_module(monkeypatch):
    _check_fused(monkeypatch, _OFFICIAL_GDN, canonical=True)


def test_a_fused_module_targeted_whole_or_not_at_all_passes(monkeypatch):
    _check_fused(monkeypatch, [*_OFFICIAL_GDN, "in_proj_b", "in_proj_a"], canonical=False)
    _check_fused(monkeypatch, ["model.layers.*.linear_attn.out_proj"], canonical=False)


def test_a_layer_scoped_selection_is_checked_per_layer(monkeypatch):
    targets = [f"model.layers.0.linear_attn.{leaf}" for leaf in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")]
    _check_fused(monkeypatch, targets, canonical=False)
    with pytest.raises(AssertionError, match=r"cannot adapt only \['model.layers.1.linear_attn.in_proj_b'\]"):
        _check_fused(monkeypatch, [*targets, "model.layers.1.linear_attn.in_proj_b"], canonical=False)


def test_canonical_lora_still_refuses_part_of_a_fused_module_it_cannot_split(monkeypatch):
    """Qwen3-Next's in_proj_qkvz / in_proj_ba stay one adapter under canonical_lora too."""
    mapping = _gdn_in_proj("in_proj_qkvz", "in_proj_ba")
    with pytest.raises(AssertionError, match=r"add \['in_proj_ba'\] to --target-modules$"):
        _check_fused(monkeypatch, ["in_proj_qkvz"], canonical=True, mappings=(mapping,))
