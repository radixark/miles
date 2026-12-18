from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torchtitan")


def test_muse_fp8_checks_quantization_on_outer_config(monkeypatch):
    from miles.backends.torchtitan_utils import config

    text = SimpleNamespace(tie_word_embeddings=False, to_dict=lambda: {})
    hf = SimpleNamespace(
        get_text_config=lambda: text, to_dict=lambda: {"quantization_config": {"quant_method": "fp8"}}
    )
    monkeypatch.setattr(config, "load_hf_config", lambda path: hf)
    backend = SimpleNamespace(
        optimizer="adam", titan_params_on_device=True, titan_model_name="muse_spark", titan_fp8_recipe="rowwise"
    )
    with pytest.raises(ValueError, match="pre-quantized"):
        config.build_trainer_config(
            SimpleNamespace(backend=backend), hf_assets_path=".", lr_total_steps=1, dump_subdir="actor"
        )


def _policy(name, layout, **overrides):
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.config import _model_package

    text = SimpleNamespace(
        num_hidden_layers=len(layout),
        layer_types=layout,
        layer_rope_theta=[0 if kind == "full_attention" else 500000 for kind in layout],
        mlp_layer_types=["sparse"] * len(layout),
        num_attention_heads=128,
        num_key_value_heads=16,
        head_dim=64,
        qk_scale_factor=5.4730064863875,
        hidden_size=8192,
        num_local_experts=256,
        num_experts_per_tok=8,
        sliding_window=2048,
    )
    vars(text).update(overrides)
    return _model_package("muse_spark").build_model_config(
        name,
        parallelism=ParallelismConfig(),
        seq_len=2048,
        attn_backend="flex",
        hf_config=SimpleNamespace(get_text_config=lambda: text),
    )


@pytest.mark.parametrize("depth,name", [(4, "Muse-Spark-Open-last4-partial"), (62, "Muse-Spark-Open-816B-A42B")])
def test_spark_policy(depth, name):
    from miles.backends.torchtitan_utils.config import _disable_load_balancing
    from miles.backends.torchtitan_utils.routing_replay import router_top_k

    layout = ["sliding_attention"] * depth
    layout[(depth - 1) % 4 :: 4] = ["full_attention"] * ((depth + 3) // 4)
    config = _policy(name, layout)
    _disable_load_balancing(config)
    from torchtitan.config.transform import TokenDispatcherTransform
    from torchtitan.config.transform.apply import transform_model_config_
    from miles.backends.torchtitan_utils.allgather_token_dispatcher import AllGatherTokenDispatcher

    config = transform_model_config_(
        config, [TokenDispatcherTransform(dispatcher=AllGatherTokenDispatcher, kwargs={"capacity_factor": None})]
    )
    assert [block.attention.window_size for block in config.layers] == [
        None if kind == "full_attention" else 2048 for kind in layout
    ]
    with torch.device("meta"):
        model = config.build()
    assert router_top_k([model]) == 8
    assert model.vision_encoder is None and model.audio_encoder is None and model.vision_adapter is None
    adapter = model.state_dict_adapter_cls(config, hf_assets_path=None)
    state = model.state_dict()
    full = adapter.to_hf(state.copy())
    assert len(full) == 18 * depth + 3
    assert {k: v.shape for k, v in adapter.from_hf(full.copy()).items()} == {k: v.shape for k, v in state.items()}
    staged = {}
    for suffix in ["w13.weight", "w2.weight", None]:
        subset = {
            k: v
            for k, v in state.items()
            if (k.endswith(suffix) if suffix else not k.endswith(("w13.weight", "w2.weight")))
        }
        part = adapter.to_hf(subset)
        assert staged.keys().isdisjoint(part)
        staged.update(part)
    assert {k: v.shape for k, v in staged.items()} == {k: v.shape for k, v in full.items()}
    with pytest.raises(ValueError, match="Unexpected layer layout"):
        _policy(name, layout[::-1] if depth == 4 else layout[:-1])


@pytest.mark.parametrize(
    "overrides",
    [
        {"layer_rope_theta": [500000] * 4},
        {"mlp_layer_types": ["dense"] + ["sparse"] * 3},
        {"num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128},
        {"qk_scale_factor": 4.0},
        {"sliding_window": 1024},
    ],
)
def test_spark_rejects_incompatible_decoder_settings(overrides):
    with pytest.raises(ValueError, match="Unexpected"):
        _policy("Muse-Spark-Open-last4-partial", ["sliding_attention"] * 3 + ["full_attention"], **overrides)
