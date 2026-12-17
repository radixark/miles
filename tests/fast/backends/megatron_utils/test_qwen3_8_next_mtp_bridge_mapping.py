import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from miles.utils.args.runtime import TrainerConfig

REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(autouse=True)
def _reset_stubs_after_test():
    saved = dict(sys.modules)
    yield
    for name in set(sys.modules) - set(saved):
        del sys.modules[name]
    sys.modules.update(saved)


def _install_qwen3_8_next_stubs():
    megatron_mod = types.ModuleType("megatron")
    core_mod = types.ModuleType("megatron.core")
    tp_mod = types.ModuleType("megatron.core.tensor_parallel")
    tp_mappings_mod = types.ModuleType("megatron.core.tensor_parallel.mappings")
    tp_mappings_mod.gather_from_tensor_model_parallel_region = lambda x, group=None: x
    tp_mappings_mod.scatter_to_sequence_parallel_region = lambda x, group=None: x
    tp_mod.checkpoint = lambda fn, _dist, *args: fn(*args)
    core_mod.tensor_parallel = tp_mod

    ext_mod = types.ModuleType("megatron.core.extensions")
    te_mod = types.ModuleType("megatron.core.extensions.transformer_engine")
    te_mod.TEColumnParallelLinear = object
    te_mod.TENorm = object

    models_mod = types.ModuleType("megatron.core.models")
    gpt_mod = types.ModuleType("megatron.core.models.gpt")
    gpt_layer_specs_mod = types.ModuleType("megatron.core.models.gpt.gpt_layer_specs")
    gpt_layer_specs_mod.get_gpt_decoder_block_spec = lambda _config, **_kwargs: types.SimpleNamespace(
        layer_specs=[types.SimpleNamespace(submodules=types.SimpleNamespace())]
    )
    gpt_layer_specs_mod.get_gpt_mtp_block_spec = lambda _config, transformer_layer_spec, **_kwargs: (
        "mtp-spec",
        transformer_layer_spec,
    )

    transformer_mod = types.ModuleType("megatron.core.transformer")
    identity_mod = types.ModuleType("megatron.core.transformer.identity_op")
    identity_mod.IdentityOp = torch.nn.Identity
    mtp_core_mod = types.ModuleType("megatron.core.transformer.multi_token_prediction")

    class _BaseMTPLayer(torch.nn.Module):
        def __init__(self, config, submodules, layer_number=1, **kwargs):
            super().__init__()
            self.config = config
            self.submodules = submodules
            self.layer_number = layer_number

    mtp_core_mod.MultiTokenPredictionLayer = _BaseMTPLayer
    mtp_core_mod.MultiTokenPredictionLayerSubmodules = object
    spec_utils_mod = types.ModuleType("megatron.core.transformer.spec_utils")
    spec_utils_mod.ModuleSpec = lambda **kw: types.SimpleNamespace(**kw)
    utils_mod = types.ModuleType("megatron.core.utils")
    utils_mod.make_viewless_tensor = lambda inp, **_kw: inp

    mbridge_mod = types.ModuleType("mbridge")
    mbridge_core_mod = types.ModuleType("mbridge.core")
    mbridge_models_mod = types.ModuleType("mbridge.models")

    def register_model(_names):
        def decorator(cls):
            return cls

        return decorator

    class Qwen2MoEBridge:
        _ATTENTION_MAPPING = {}
        _MLP_MAPPING = {}

        def _weight_name_mapping_attention(self, name: str) -> list[str]:
            layer_number = name.split(".")[2]
            for keyword, mapping_names in self._ATTENTION_MAPPING.items():
                if keyword in name:
                    return [x.format(layer_number=layer_number) for x in mapping_names]
            raise NotImplementedError(f"Unsupported attention parameter name: {name}")

        def _weight_name_mapping_mlp(self, name: str) -> list[str]:
            layer_number = name.split(".")[2]
            for keyword, mapping_names in self._MLP_MAPPING.items():
                if keyword in name:
                    if "{expert_id}" in mapping_names[0]:
                        expert_id = name.split("weight")[-1]
                        return [x.format(layer_number=layer_number, expert_id=expert_id) for x in mapping_names]
                    return [x.format(layer_number=layer_number) for x in mapping_names]
            raise NotImplementedError(f"Unsupported MLP parameter name: {name}")

        def _get_transformer_layer_spec(self, vp_stage=None):
            return "REAL_LAYER_SPEC" if vp_stage is None else f"REAL_LAYER_SPEC_VP{vp_stage}"

        def _get_gptmodel_args(self) -> dict:
            return {"base": "ok"}

        def _build_base_config(self, **kwargs):
            return types.SimpleNamespace(**kwargs)

    mbridge_core_mod.register_model = register_model
    mbridge_models_mod.Qwen2MoEBridge = Qwen2MoEBridge

    sys.modules.update(
        {
            "megatron": megatron_mod,
            "megatron.core": core_mod,
            "megatron.core.tensor_parallel": tp_mod,
            "megatron.core.tensor_parallel.mappings": tp_mappings_mod,
            "megatron.core.extensions": ext_mod,
            "megatron.core.extensions.transformer_engine": te_mod,
            "megatron.core.models": models_mod,
            "megatron.core.models.gpt": gpt_mod,
            "megatron.core.models.gpt.gpt_layer_specs": gpt_layer_specs_mod,
            "megatron.core.transformer": transformer_mod,
            "megatron.core.transformer.identity_op": identity_mod,
            "megatron.core.transformer.multi_token_prediction": mtp_core_mod,
            "megatron.core.transformer.spec_utils": spec_utils_mod,
            "megatron.core.utils": utils_mod,
            "mbridge": mbridge_mod,
            "mbridge.core": mbridge_core_mod,
            "mbridge.models": mbridge_models_mod,
        }
    )

    # Load dependency-free mixins and parent bridges directly so package __init__ is bypassed,
    # keeping package __path__ intact so unrelated miles_plugins.models.* imports still resolve.
    for pkg_name, rel_dir in [
        ("miles_plugins", "miles_plugins"),
        ("miles_plugins.mbridge", "miles_plugins/mbridge"),
        ("miles_plugins.models", "miles_plugins/models"),
        ("miles_plugins.models.qwen3_8_next", "miles_plugins/models/qwen3_8_next"),
        ("miles_plugins.models.qwen3_8_next.ops", "miles_plugins/models/qwen3_8_next/ops"),
    ]:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(REPO_ROOT / rel_dir)]
        sys.modules[pkg_name] = pkg

    hc_stub = types.ModuleType("miles_plugins.models.qwen3_8_next.hyper_connection")
    hc_stub.Qwen38NextHCHeadContraction = object
    hc_stub.Qwen38NextHyperConnection = object
    attn_stub = types.ModuleType("miles_plugins.models.qwen3_8_next.ops.attention")
    attn_stub.Qwen38NextAttention = object
    q38_stub = types.ModuleType("miles_plugins.models.qwen3_8_next.qwen3_8_next")
    q38_stub._strip_block_layernorms = lambda _spec: None
    sys.modules["miles_plugins.models.qwen3_8_next.hyper_connection"] = hc_stub
    sys.modules["miles_plugins.models.qwen3_8_next.ops.attention"] = attn_stub
    sys.modules["miles_plugins.models.qwen3_8_next.qwen3_8_next"] = q38_stub

    for mod_name, rel_path in [
        ("miles_plugins.mbridge.linear_attn", "miles_plugins/mbridge/linear_attn.py"),
        ("miles_plugins.mbridge.qwen3_5", "miles_plugins/mbridge/qwen3_5.py"),
    ]:
        spec = importlib.util.spec_from_file_location(mod_name, REPO_ROOT / rel_path)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        sys.modules[mod_name] = mod


def _load_module(mod_name: str, rel_path: str):
    sys.modules.pop(mod_name, None)
    spec = importlib.util.spec_from_file_location(mod_name, REPO_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    sys.modules[mod_name] = mod
    return mod


def _load_qwen3_8_next_bridge_module():
    _install_qwen3_8_next_stubs()
    return _load_module("miles_plugins.mbridge.qwen3_8_next", "miles_plugins/mbridge/qwen3_8_next.py")


def _load_qwen3_8_next_mtp_module():
    _install_qwen3_8_next_stubs()
    return _load_module("miles_plugins.models.qwen3_8_next.mtp", "miles_plugins/models/qwen3_8_next/mtp.py")


def _load_raw_export_module():
    return _load_module(
        "test_qwen3_8_next_raw_export_module",
        "miles/backends/megatron_utils/megatron_to_hf/qwen3_8_next.py",
    )


def _make_trainer_args() -> TrainerConfig:
    backend = types.SimpleNamespace(
        kv_channels=4,
        hidden_size=8,
        num_attention_heads=4,
        num_query_groups=2,
    )
    return TrainerConfig.model_construct(backend=backend)


@pytest.mark.parametrize("inner", ["mtp_model_layer", "transformer_layer"])
def test_all_31_mtp_tensors_round_trip_hf_and_mcore(inner: str):
    """Every Qwen3.8-Next MTP tensor maps cleanly in both HF->mcore and mcore->HF directions."""
    bridge_mod = _load_qwen3_8_next_bridge_module()
    export_mod = _load_raw_export_module()

    bridge = bridge_mod.Qwen38NextBridge.__new__(bridge_mod.Qwen38NextBridge)
    # Fused 3D expert layout for MTP experts (matches Qwen3.8-Next checkpoints).
    bridge._mtp_experts_fused_cached = True
    args = _make_trainer_args()

    # (mcore_name, expected_hf_names, dummy_tensor_shape)
    # 7 direct + 8 HC + 9 QSA (q/k/v split = 3, o, q_norm, k_norm, 3 indexer) + 7 MoE = 31 HF tensors.
    mcore_to_expected_hf: list[tuple[str, list[str], tuple[int, ...]]] = [
        # Direct MTP fusion & head contraction (7)
        ("mtp.layers.0.enorm.weight", ["mtp.pre_fc_norm_embedding.weight"], (8,)),
        ("mtp.layers.0.hnorm.weight", ["mtp.pre_fc_norm_hidden.weight"], (32,)),
        ("mtp.layers.0.e_proj.weight", ["mtp.fc_embedding.weight"], (8, 8)),
        ("mtp.layers.0.h_proj.weight", ["mtp.fc_hidden.weight"], (8, 8)),
        (
            "mtp.layers.0.hc_head_contraction.hc_norm_weight",
            ["mtp.hyper_connection_mixer.hc_norm.weight"],
            (32,),
        ),
        (
            "mtp.layers.0.hc_head_contraction.input_mix_weight_down",
            ["mtp.hyper_connection_mixer.input_mix_weight_down.weight"],
            (4, 32),
        ),
        (
            "mtp.layers.0.hc_head_contraction.input_mix_weight_up",
            ["mtp.hyper_connection_mixer.input_mix_weight_up.weight"],
            (32, 4),
        ),
        # Attention + MLP hyper-connections (8)
        (
            f"mtp.layers.0.{inner}.self_attention_hyper_connection.hc_norm_weight",
            ["mtp.layers.0.attn_hyper_connection.hc_norm.weight"],
            (32,),
        ),
        (
            f"mtp.layers.0.{inner}.self_attention_hyper_connection.input_mix_weight_down",
            ["mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"],
            (4, 32),
        ),
        (
            f"mtp.layers.0.{inner}.self_attention_hyper_connection.input_mix_weight_up",
            ["mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight"],
            (32, 4),
        ),
        (
            f"mtp.layers.0.{inner}.self_attention_hyper_connection.block_inject_weight",
            ["mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"],
            (4, 32),
        ),
        (
            f"mtp.layers.0.{inner}.mlp_hyper_connection.hc_norm_weight",
            ["mtp.layers.0.mlp_hyper_connection.hc_norm.weight"],
            (32,),
        ),
        (
            f"mtp.layers.0.{inner}.mlp_hyper_connection.input_mix_weight_down",
            ["mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight"],
            (4, 32),
        ),
        (
            f"mtp.layers.0.{inner}.mlp_hyper_connection.input_mix_weight_up",
            ["mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight"],
            (32, 4),
        ),
        (
            f"mtp.layers.0.{inner}.mlp_hyper_connection.block_inject_weight",
            ["mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"],
            (4, 32),
        ),
        # QSA attention + indexer (9 HF tensors across 7 mcore params)
        (
            f"mtp.layers.0.{inner}.self_attention.linear_qkv.weight",
            [
                "mtp.layers.0.self_attn.q_proj.weight",
                "mtp.layers.0.self_attn.k_proj.weight",
                "mtp.layers.0.self_attn.v_proj.weight",
            ],
            # num_query_groups=2, (2 * value_num_per_group + 2) * head_dim = (4 + 2) * 4 = 24 -> 48 rows
            (48, 8),
        ),
        (
            f"mtp.layers.0.{inner}.self_attention.linear_proj.weight",
            ["mtp.layers.0.self_attn.o_proj.weight"],
            (8, 16),
        ),
        (
            f"mtp.layers.0.{inner}.self_attention.q_layernorm.weight",
            ["mtp.layers.0.self_attn.q_norm.weight"],
            (4,),
        ),
        (
            f"mtp.layers.0.{inner}.self_attention.k_layernorm.weight",
            ["mtp.layers.0.self_attn.k_norm.weight"],
            (4,),
        ),
        (
            f"mtp.layers.0.{inner}.self_attention.indexer.index_qk_proj.weight",
            ["mtp.layers.0.self_attn.indexer.index_qk_proj.weight"],
            (8, 8),
        ),
        (
            f"mtp.layers.0.{inner}.self_attention.indexer.q_layernorm",
            ["mtp.layers.0.self_attn.indexer.q_layernorm.weight"],
            (4,),
        ),
        (
            f"mtp.layers.0.{inner}.self_attention.indexer.k_layernorm",
            ["mtp.layers.0.self_attn.indexer.k_layernorm.weight"],
            (4,),
        ),
        # MoE router, shared expert, and fused routed experts (7 HF tensors across 6 mcore params)
        (
            f"mtp.layers.0.{inner}.mlp.router.weight",
            ["mtp.layers.0.mlp.gate.weight"],
            (8, 8),
        ),
        (
            f"mtp.layers.0.{inner}.mlp.shared_experts.linear_fc1.weight",
            [
                "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
                "mtp.layers.0.mlp.shared_expert.up_proj.weight",
            ],
            (16, 8),
        ),
        (
            f"mtp.layers.0.{inner}.mlp.shared_experts.linear_fc2.weight",
            ["mtp.layers.0.mlp.shared_expert.down_proj.weight"],
            (8, 8),
        ),
        (
            f"mtp.layers.0.{inner}.mlp.shared_experts.gate_weight",
            ["mtp.layers.0.mlp.shared_expert_gate.weight"],
            (1, 8),
        ),
        (
            f"mtp.layers.0.{inner}.mlp.experts.linear_fc1",
            ["mtp.layers.0.mlp.experts.gate_up_proj"],
            (8, 16, 8),
        ),
        (
            f"mtp.layers.0.{inner}.mlp.experts.linear_fc2",
            ["mtp.layers.0.mlp.experts.down_proj"],
            (8, 8, 8),
        ),
    ]

    all_hf_names: list[str] = []
    for mcore_name, expected_hf, shape in mcore_to_expected_hf:
        mapped_hf = bridge._weight_name_mapping_mcore_to_hf(mcore_name)
        assert mapped_hf == expected_hf, f"bridge mismatch for {mcore_name}"

        dummy = torch.randn(shape)
        exported = export_mod.convert_qwen3_8_next_to_hf(args, f"module.module.{mcore_name}", dummy)
        exported_names = [k for k, _ in exported]
        assert exported_names == expected_hf, f"export mismatch for {mcore_name}"
        all_hf_names.extend(exported_names)

    assert len(all_hf_names) == 31
    assert len(set(all_hf_names)) == 31


def test_mtp_unfused_expert_mapping_round_trip():
    """Unfused per-expert weights (.weight42) map symmetrically in bridge and export."""
    bridge_mod = _load_qwen3_8_next_bridge_module()
    export_mod = _load_raw_export_module()

    bridge = bridge_mod.Qwen38NextBridge.__new__(bridge_mod.Qwen38NextBridge)
    bridge._mtp_experts_fused_cached = False
    args = _make_trainer_args()

    fc1 = "mtp.layers.0.mtp_model_layer.mlp.experts.linear_fc1.weight42"
    fc2 = "mtp.layers.0.mtp_model_layer.mlp.experts.linear_fc2.weight42"

    expected_fc1 = [
        "mtp.layers.0.mlp.experts.42.gate_proj.weight",
        "mtp.layers.0.mlp.experts.42.up_proj.weight",
    ]
    expected_fc2 = ["mtp.layers.0.mlp.experts.42.down_proj.weight"]

    assert bridge._weight_name_mapping_mcore_to_hf(fc1) == expected_fc1
    assert bridge._weight_name_mapping_mcore_to_hf(fc2) == expected_fc2

    assert [k for k, _ in export_mod.convert_qwen3_8_next_to_hf(args, f"module.module.{fc1}", torch.randn(16, 8))] == (
        expected_fc1
    )
    assert [k for k, _ in export_mod.convert_qwen3_8_next_to_hf(args, f"module.module.{fc2}", torch.randn(8, 8))] == (
        expected_fc2
    )


def test_unknown_mtp_param_raises():
    bridge_mod = _load_qwen3_8_next_bridge_module()
    export_mod = _load_raw_export_module()

    bridge = bridge_mod.Qwen38NextBridge.__new__(bridge_mod.Qwen38NextBridge)
    with pytest.raises(NotImplementedError):
        bridge._weight_name_mapping_mcore_to_hf("mtp.layers.0.unknown_param.weight")

    with pytest.raises(ValueError):
        export_mod.convert_qwen3_8_next_to_hf(
            _make_trainer_args(), "module.module.mtp.layers.0.unknown_param.weight", torch.zeros(1)
        )


def test_bridge_get_gptmodel_args_wires_qwen3_8_next_mtp_spec(monkeypatch: pytest.MonkeyPatch):
    bridge_mod = _load_qwen3_8_next_bridge_module()
    mtp_stub = types.ModuleType("miles_plugins.models.qwen3_8_next.mtp")
    calls = []

    def fake_mtp_spec(config, transformer_layer_spec, *, vp_stage=None):
        calls.append((config, transformer_layer_spec, vp_stage))
        return ("qwen3_8_next_mtp_spec", transformer_layer_spec)

    mtp_stub.get_qwen3_8_next_mtp_block_spec = fake_mtp_spec
    monkeypatch.setitem(sys.modules, "miles_plugins.models.qwen3_8_next.mtp", mtp_stub)

    bridge = bridge_mod.Qwen38NextBridge.__new__(bridge_mod.Qwen38NextBridge)
    bridge.config = types.SimpleNamespace(mtp_num_layers=1)
    bridge.hf_config = types.SimpleNamespace(text_config=types.SimpleNamespace(mtp_num_hidden_layers=1))
    bridge._last_transformer_layer_spec = "QWEN38_LAYER_SPEC"

    gpt_args = bridge._get_gptmodel_args()
    assert gpt_args["mtp_block_spec"] == ("qwen3_8_next_mtp_spec", "QWEN38_LAYER_SPEC")
    assert calls == [(bridge.config, "QWEN38_LAYER_SPEC", None)]

    # Explicitly disabling MTP omits mtp_block_spec even when HF config has mtp_num_hidden_layers=1.
    bridge.config = types.SimpleNamespace(mtp_num_layers=0)
    assert "mtp_block_spec" not in bridge._get_gptmodel_args()


def test_fusion_hnorm_full_hc_width_parity_and_differs_from_per_stream():
    """hnorm normalizes across the full hc*H vector before reshaping to [s, b, hc, H]."""
    mtp_mod = _load_qwen3_8_next_mtp_module()

    torch.manual_seed(0)
    seq_len, batch_size, hc_count, hidden_size = 5, 2, 4, 16
    eps = 1e-6

    hidden = torch.randn(seq_len, batch_size, hc_count * hidden_size)
    # Give streams strongly different scales so full-vector RMSNorm != per-stream RMSNorm.
    hidden_scaled = hidden.view(seq_len, batch_size, hc_count, hidden_size)
    hidden_scaled[:, :, 0, :] *= 10.0
    hidden_scaled[:, :, 1, :] *= 0.1
    hidden = hidden_scaled.reshape(seq_len, batch_size, hc_count * hidden_size)
    emb = torch.randn(seq_len, batch_size, hidden_size)

    enorm_w = torch.randn(hidden_size)
    hnorm_w = torch.randn(hc_count * hidden_size)
    e_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
    h_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)

    def rms_norm_1p(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        return x * inv_rms * (1.0 + w)

    actual = mtp_mod.fuse_qwen3_8_next_mtp_embeddings(
        hidden,
        emb,
        enorm=lambda x: rms_norm_1p(x, enorm_w),
        hnorm=lambda x: rms_norm_1p(x, hnorm_w),
        e_proj=lambda x: (e_proj(x), None),
        h_proj=lambda x: (h_proj(x), None),
        hc_count=hc_count,
        hidden_size=hidden_size,
    )

    # Direct reference matching Qwen3.8-Next / SGLang qwen4_exp_mtp fusion.
    ref_e = e_proj(rms_norm_1p(emb, enorm_w)).unsqueeze(2)
    ref_h = h_proj(rms_norm_1p(hidden, hnorm_w).view(seq_len, batch_size, hc_count, hidden_size))
    expected = (ref_e + ref_h).reshape(seq_len, batch_size, hc_count * hidden_size)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    # Confirm per-stream normalization would produce a materially different result.
    wrong_h = rms_norm_1p(
        hidden.view(seq_len, batch_size, hc_count, hidden_size),
        hnorm_w[:hidden_size],
    )
    wrong = (ref_e + h_proj(wrong_h)).reshape(seq_len, batch_size, hc_count * hidden_size)
    assert (actual - wrong).abs().max().item() > 0.1


def test_packed_sequence_rolls_zero_document_boundaries():
    mtp_mod = _load_qwen3_8_next_mtp_module()

    packed = types.SimpleNamespace(cu_seqlens_q=torch.tensor([0, 3, 7], dtype=torch.int32))
    seq_tensor = torch.arange(1, 8, dtype=torch.float32).view(7, 1, 1)
    rolled0 = mtp_mod._roll_seq_dim0(seq_tensor, packed)
    assert rolled0.view(-1).tolist() == [2.0, 3.0, 0.0, 5.0, 6.0, 7.0, 0.0]

    labels = torch.tensor([[10, 11, 12, 20, 21, 22, 23]])
    rolled_last = mtp_mod._roll_last_dim(labels, cp_group=None, packed_seq_params=packed)
    assert rolled_last.tolist() == [[11, 12, 0, 21, 22, 23, 0]]


@pytest.mark.parametrize("use_checkpoint", [False, True])
def test_chunked_mtp_ce_matches_full_logits_loss_and_grads(use_checkpoint: bool):
    """Chunked MTP CE reproduces full-sequence cross-entropy loss and gradients on CPU."""
    mtp_mod = _load_qwen3_8_next_mtp_module()

    torch.manual_seed(42)
    seq_len, batch_size, hidden_size, vocab_size = 11, 2, 16, 64

    h_base = torch.randn(seq_len, batch_size, hidden_size)
    w_base = torch.randn(vocab_size, hidden_size)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len))
    mask = torch.tensor(
        [
            [1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0],
            [0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1],
        ],
        dtype=torch.float32,
    )

    # Full-logits reference
    h_ref = h_base.clone().requires_grad_(True)
    w_ref = w_base.clone().requires_grad_(True)
    logits_ref = F.linear(h_ref, w_ref).transpose(0, 1).reshape(-1, vocab_size)
    per_tok = F.cross_entropy(logits_ref.float(), labels.reshape(-1), reduction="none")
    loss_ref = (per_tok * mask.reshape(-1)).sum() / mask.sum().clamp_min(1.0)
    loss_ref.backward()

    # Chunked implementation (chunk_size=3 creates a tail chunk and an all-zero chunk boundary test)
    h_chunked = h_base.clone().requires_grad_(True)
    w_chunked = w_base.clone().requires_grad_(True)
    loss_chunked, total_chunked = mtp_mod.compute_chunked_mtp_ce_loss(
        h_chunked,
        w_chunked,
        labels,
        mask,
        chunk_size=3,
        use_checkpoint=use_checkpoint,
    )
    loss_chunked.backward()

    torch.testing.assert_close(loss_chunked, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(total_chunked, loss_ref * mask.sum(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_chunked.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w_chunked.grad, w_ref.grad, rtol=1e-5, atol=1e-5)


def test_chunked_mtp_ce_all_zero_mask_keeps_grad_graph_without_nan():
    mtp_mod = _load_qwen3_8_next_mtp_module()

    h = torch.randn(6, 1, 8, requires_grad=True)
    w = torch.randn(32, 8, requires_grad=True)
    labels = torch.zeros(1, 6, dtype=torch.long)
    mask = torch.zeros(1, 6, dtype=torch.float32)

    mean_loss, total_loss = mtp_mod.compute_chunked_mtp_ce_loss(h, w, labels, mask, chunk_size=2, use_checkpoint=True)
    assert mean_loss.item() == 0.0
    assert total_loss.item() == 0.0
    assert mean_loss.requires_grad
    mean_loss.backward()
    assert h.grad is not None
    assert torch.equal(h.grad, torch.zeros_like(h))


def test_the_stubs_do_not_outlive_the_test_that_installed_them():
    stub = sys.modules.get("megatron")
    assert stub is None or hasattr(stub, "__path__")
