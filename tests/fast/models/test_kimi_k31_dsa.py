from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("megatron")
from miles.utils.replay_base import indexer_replay_manager  # noqa: E402
from miles_plugins.models.kimi_k3 import model as kimi_k3_model  # noqa: E402
from miles_plugins.models.kimi_k3.model import _check_cp_layout, frozen_experts_are_mxfp4  # noqa: E402
from miles_plugins.models.kimi_k31.model import KimiK31DSAAttention, configure_kimi_k31_dsa  # noqa: E402

_FULL_DSA_LAYERS = [
    4,
    8,
    12,
    16,
    20,
    24,
    28,
    32,
    36,
    40,
    44,
    48,
    52,
    56,
    60,
    64,
    68,
    72,
    76,
    80,
    84,
    88,
    92,
    93,
]


def _dsa_config(dsa_layers):
    return {
        "dsa_layers": dsa_layers,
        "index_topk": 2048,
        "index_num_heads": 32,
        "index_head_dim": 128,
    }


def test_check_cp_layout_reads_config_cp_for_conversion_configs() -> None:
    """Conversion configs keep context_parallel_size on config, not top-level args."""
    conversion_args = SimpleNamespace(allgather_cp=False)
    _check_cp_layout(conversion_args, SimpleNamespace(context_parallel_size=1))
    _check_cp_layout(conversion_args, SimpleNamespace(context_parallel_size=2))
    _check_cp_layout(SimpleNamespace(allgather_cp=True), SimpleNamespace(context_parallel_size=1))
    with pytest.raises(AssertionError, match="zigzag CP"):
        _check_cp_layout(SimpleNamespace(allgather_cp=True), SimpleNamespace(context_parallel_size=2))


@pytest.mark.parametrize(
    ("num_layers", "dsa_layers", "expected"),
    [
        (4, [4], [4]),
        (4, _FULL_DSA_LAYERS, [4]),
        (93, _FULL_DSA_LAYERS, _FULL_DSA_LAYERS),
    ],
)
def test_configure_kimi_k31_dsa_accepts_full_and_pruned_layer_lists(num_layers, dsa_layers, expected) -> None:
    config = SimpleNamespace(num_layers=num_layers)
    configure_kimi_k31_dsa(config, _dsa_config(dsa_layers), topk_backend="canonical")
    assert config.kimi_dsa_layers == expected
    assert config.kimi_dsa_index_topk == 2048


@pytest.mark.parametrize(
    ("num_layers", "dsa_layers"),
    [
        (4, []),
        (4, [3, 4]),
        (8, [4]),
        (4, [4, 4]),
    ],
)
def test_configure_kimi_k31_dsa_rejects_mismatched_layers(num_layers, dsa_layers) -> None:
    with pytest.raises(AssertionError):
        configure_kimi_k31_dsa(SimpleNamespace(num_layers=num_layers), _dsa_config(dsa_layers), topk_backend="torch")


def test_select_topk_short_circuits_indexer_on_pure_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    layer = object.__new__(KimiK31DSAAttention)
    layer.index_topk = 4

    def _boom(*_args, **_kwargs):
        raise AssertionError("frozen indexer should not run during pure replay")

    layer.indexer = _boom
    replay = torch.tensor([[0, 1, -1, -1], [-1, -1, -1, -1]], dtype=torch.int32)
    monkeypatch.setattr(indexer_replay_manager, "enable_check_replay_result", False)
    monkeypatch.setattr(indexer_replay_manager, "get_replay_indices", lambda n_tokens, topk: replay)

    out = layer._select_topk(torch.zeros(2, 8), torch.zeros(2, 8), None, cp_layout=None, num_kv=6)
    assert out[0].tolist() == [0, 1, -1, -1]
    assert out[1].tolist() == [0, 1, 2, 3]


def test_frozen_experts_are_mxfp4_guards_conversion_peer_recovery_critic_and_snapshots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kimi_k3_model, "hf_checkpoint_has_mxfp4_experts", lambda path: path == "/mxfp4")

    # Conversion configs lack load, ref_load, and lora_rank -> keep BF16 experts without AttributeError.
    assert frozen_experts_are_mxfp4(SimpleNamespace(backend=SimpleNamespace())) is False

    def _actor_args(**overrides):
        base = dict(
            backend=SimpleNamespace(load="/mxfp4"),
            ref_load="/mxfp4",
            lora_rank=16,
            lora_adapter_path=None,
            trainer_role="actor",
            save_hf=None,
            eval_uses_snapshots=False,
            check_weight_update_replay_dir=None,
            eval_hf_dir=None,
        )
        return SimpleNamespace(**(base | overrides))

    assert frozen_experts_are_mxfp4(_actor_args()) is True
    # Peer recovery (full-param --indep-dp) clears args.backend.load; do not fall back to an MXFP4 ref_load.
    assert frozen_experts_are_mxfp4(_actor_args(backend=SimpleNamespace(load=None))) is False
    assert frozen_experts_are_mxfp4(_actor_args(backend=SimpleNamespace(load=None), lora_rank=0)) is False

    with pytest.raises(AssertionError, match="only a LoRA run"):
        frozen_experts_are_mxfp4(_actor_args(lora_rank=0))
    with pytest.raises(AssertionError, match="actor LoRA runs"):
        frozen_experts_are_mxfp4(_actor_args(trainer_role="critic"))
    with pytest.raises(AssertionError, match="cannot merge LoRA weights into HF snapshots"):
        frozen_experts_are_mxfp4(_actor_args(save_hf="/tmp/hf"))


def test_mxfp4_experts_require_expert_tensor_parallel_size_1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kimi_k3_model, "frozen_experts_are_mxfp4", lambda args: True)
    monkeypatch.setattr(kimi_k3_model, "configure_kimi_k3", lambda config: None)
    monkeypatch.setattr(kimi_k3_model, "build_kimi_k3_spec", lambda config, **kwargs: kwargs["mxfp4_experts"])
    args = SimpleNamespace(allgather_cp=False)

    config = SimpleNamespace(context_parallel_size=1, expert_tensor_parallel_size=1)
    assert kimi_k3_model.get_kimi_k3_spec(args, config, vp_stage=None) is True

    config = SimpleNamespace(context_parallel_size=1, expert_tensor_parallel_size=2)
    with pytest.raises(AssertionError, match="expert-tensor-parallel-size 1"):
        kimi_k3_model.get_kimi_k3_spec(args, config, vp_stage=None)


def test_get_kimi_k31_spec_selects_native_dsa_and_resolves_flashinfer_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from miles_plugins.models.kimi_k31 import model as kimi_k31_model

    captured = {}

    def _fake_get_kimi_k3_spec(args, config, vp_stage, mla_attention):
        captured["mla_attention"] = mla_attention
        return "built-spec"

    monkeypatch.setattr(
        kimi_k31_model,
        "load_hf_config",
        lambda _path: SimpleNamespace(text_config=SimpleNamespace(dsa_config=_dsa_config([4]))),
    )
    monkeypatch.setattr(kimi_k31_model, "get_kimi_k3_spec", _fake_get_kimi_k3_spec)
    envs = SimpleNamespace(
        SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK=SimpleNamespace(get=lambda: "small"),
        SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC=SimpleNamespace(get=lambda: False),
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.environ", SimpleNamespace(envs=envs))

    args = SimpleNamespace(hf_checkpoint="/k31", miles_dsa_topk_backend="flashinfer", dsa_impl="megatron")
    config = SimpleNamespace(num_layers=4, dsa_indexer_topk_backend="flashinfer")
    assert kimi_k31_model.get_kimi_k31_spec(args, config, vp_stage=None) == "built-spec"
    assert captured["mla_attention"] is kimi_k31_model.KimiK31NativeDSAAttention
    assert config.dsa_indexer_topk_tie_break == 1
    assert config.dsa_indexer_topk_deterministic is False


def test_build_kimi_k3_spec_routes_experimental_attention_variant_to_experimental_block_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
    from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules

    from miles_plugins.models.kimi_k31.model import KimiK31NativeDSAAttention

    calls = []

    def _make_fake_block_spec():
        fake_mlp = SimpleNamespace(keywords={"submodules": SimpleNamespace(linear_fc1=object())})
        layers = [
            ModuleSpec(
                module=TransformerLayer,
                submodules=TransformerLayerSubmodules(mlp=fake_mlp),
            )
            for _ in range(4)
        ]
        return TransformerBlockSubmodules(layer_specs=layers, layer_norm=object())

    monkeypatch.setattr(kimi_k3_model, "get_transformer_layer_offset", lambda _config, _vp_stage: 0)
    monkeypatch.setattr(
        kimi_k3_model,
        "get_transformer_block_with_experimental_attention_variant_spec",
        lambda config, vp_stage=None: (calls.append("experimental"), _make_fake_block_spec())[1],
    )
    monkeypatch.setattr(
        kimi_k3_model,
        "get_gpt_decoder_block_spec",
        lambda config, use_transformer_engine=True, vp_stage=None: (calls.append("gpt"), _make_fake_block_spec())[1],
    )

    config = SimpleNamespace(
        virtual_pipeline_model_parallel_size=None,
        experimental_attention_variant="dsa",
        kimi_kda_layers=(1, 2, 3),
        moe_layer_freq=[0, 1, 1, 1],
    )
    block_spec = kimi_k3_model.build_kimi_k3_spec(config, mla_attention=KimiK31NativeDSAAttention)
    assert calls == ["experimental"]
    assert block_spec.layer_specs[3].submodules.self_attention.module is KimiK31NativeDSAAttention
