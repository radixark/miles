import json
import re
from argparse import Namespace

import pytest
import torch
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])

pytest.importorskip("torchtitan")
# the rollout engine owns this model's config class
pytest.importorskip("sglang.srt.configs.glm_loop")

# 2 prelude + 2 loop + 2 coda checkpoint layers, the loop run twice: 8 effective slots.
_INDEXER_TYPES = ["full", "shared", "full", "shared", "shared", "full"]
_MLP_TYPES = ["dense", "sparse", "sparse", "sparse", "sparse", "sparse"]
_TEXT_CONFIG = dict(
    model_type="glm_loop_text",
    hidden_size=64,
    num_hidden_layers=6,
    loop_prelude_layers=2,
    loop_layers=2,
    loop_cycles=2,
    loop_coda_layers=2,
    loop_swa_window=128,
    loop_swa_sink=0,
    num_attention_heads=64,
    num_key_value_heads=64,
    q_lora_rank=32,
    kv_lora_rank=512,
    qk_nope_head_dim=192,
    qk_rope_head_dim=64,
    qk_head_dim=256,
    v_head_dim=256,
    index_n_heads=32,
    index_head_dim=128,
    index_topk=2048,
    indexer_rope_interleave=True,
    indexer_types=_INDEXER_TYPES,
    layer_types=["indexed_attention"] * 6,
    mlp_layer_types=_MLP_TYPES,
    intermediate_size=128,
    moe_intermediate_size=32,
    n_routed_experts=8,
    n_shared_experts=1,
    num_experts_per_tok=2,
    routed_scaling_factor=2.5,
    norm_topk_prob=True,
    scoring_func="sigmoid",
    topk_method="noaux_tc",
    n_group=1,
    topk_group=1,
    rope_interleave=True,
    position_embedding_type="mrope-interleave",
    rope_parameters={"rope_type": "default", "mrope_section": [8, 12, 12], "rope_theta": 1000000},
    rms_norm_eps=1e-5,
    max_position_embeddings=262144,
    vocab_size=128,
    attention_bias=False,
    hidden_act="silu",
    tie_word_embeddings=False,
    num_nextn_predict_layers=1,
)

_ATTENTION = [
    f"self_attn.{name}.weight"
    for name in (
        "q_a_proj",
        "q_a_layernorm",
        "q_b_proj",
        "kv_a_proj_with_mqa",
        "kv_a_layernorm",
        "kv_b_proj",
        "o_proj",
    )
]
_INDEXER = [
    f"self_attn.indexer.{name}"
    for name in ("wq_b.weight", "wk.weight", "k_norm.weight", "k_norm.bias", "weights_proj.weight")
]
_NORMS = ["input_layernorm.weight", "post_attention_layernorm.weight"]
_DENSE = [f"mlp.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj")]
_MOE = [
    "mlp.gate.weight",
    "mlp.gate.e_score_correction_bias",
    *(f"mlp.shared_experts.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj")),
    *(f"mlp.experts.E.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj")),
]


def _checkpoint_keys() -> set[str]:
    """The text decoder's tensors as the checkpoint names them: one set per checkpoint layer, not per slot."""
    keys = {"lm_head.weight", "model.language_model.embed_tokens.weight", "model.language_model.norm.weight"}
    keys |= {f"loop_region_gate_1_{cycle}.{state}" for cycle in range(2) for state in ("weight", "bias")}
    for i, (indexer, mlp) in enumerate(zip(_INDEXER_TYPES, _MLP_TYPES, strict=True)):
        suffixes = _NORMS + _ATTENTION + (_INDEXER if indexer == "full" else []) + (_DENSE if mlp == "dense" else _MOE)
        keys |= {f"model.language_model.layers.{i}.{s}" for s in suffixes}
    return keys


def _model_config(tmp_path, parallelism=None, **text_overrides):
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.config import build_model_config

    config = dict(
        model_type="glm_loop",
        architectures=["GlmLoopForConditionalGeneration"],
        tie_word_embeddings=False,
        text_config={**_TEXT_CONFIG, **text_overrides},
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    return build_model_config(
        Namespace(backend=Namespace(titan_model_name="glm_loop", titan_model_flavor="tiny", seq_length=4096)),
        parallelism=parallelism or ParallelismConfig(),
        hf_assets_path=str(tmp_path),
    )


def test_each_checkpoint_layer_is_built_once(tmp_path):
    model = _model_config(tmp_path)
    assert len(model.layers) == 6
    assert (model.loop_prelude_layers, model.loop_layers, model.loop_cycles) == (2, 2, 2)
    assert len(model.loop_damp_gates) == 2
    assert [type(layer.feed_forward).__qualname__.startswith("MoE") for layer in model.layers] == [
        mlp == "sparse" for mlp in _MLP_TYPES
    ]


def test_a_shared_layer_reads_the_top_k_of_the_full_layer_before_it_in_checkpoint_order(tmp_path):
    model = _model_config(tmp_path)
    layout = [(layer.attention.topk_source, layer.attention.indexer is not None) for layer in model.layers]
    # layer 5, the first coda layer, chains to layer 3: the loop's own top-k is the first cycle's
    assert layout == [(1, True), (1, False), (3, True), (3, False), (3, False), (6, True)]


def test_an_indexer_replays_the_stream_of_its_layers_first_slot(tmp_path):
    model = _model_config(tmp_path)
    # slots: 0-1 prelude, 2-3 first cycle, 4-5 second cycle, 6-7 coda; checkpoint layer 6 runs in slot 7
    assert [layer.attention.indexer.replay_stream for layer in model.layers if layer.attention.indexer] == [0, 2, 7]


def test_every_trained_tensor_maps_onto_exactly_the_checkpoint_keys(tmp_path):
    model_config = _model_config(tmp_path)
    with torch.device("meta"):
        model = model_config.build()
    adapter = model_config._owner.state_dict_adapter_cls(model_config, str(tmp_path))
    state = {k: v for k, v in model.state_dict().items() if "tokens_per_expert" not in k}
    hf_keys = {re.sub(r"\.experts\.\d+\.", ".experts.E.", k) for k in adapter.to_hf(state)}
    assert hf_keys == _checkpoint_keys()


@pytest.mark.parametrize(
    "overrides, reason",
    [
        (dict(scoring_func="softmax"), "sigmoid"),
        (dict(hidden_act="gelu"), "silu"),
    ],
)
def test_a_checkpoint_variant_the_package_does_not_implement_is_refused(tmp_path, overrides, reason):
    with pytest.raises(ValueError, match=reason):
        _model_config(tmp_path, **overrides)


def test_pipeline_parallelism_is_refused(tmp_path):
    from torchtitan.config.parallelism import ParallelismConfig

    with pytest.raises(ValueError, match="glm_loop on torchtitan trains with FSDP, tensor, expert and context"):
        _model_config(tmp_path, parallelism=ParallelismConfig(pipeline_parallel_degree=2))


def test_damp_gate_gradients_are_reduced_across_tp_only_under_sequence_parallelism(tmp_path):
    import spmd_types as spmd
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.common.decoder_sharding import dense_param_placement, residual_activation_placement

    for enable_sp, gate_tp in ((True, spmd.R), (False, spmd.I)):
        parallelism = ParallelismConfig(
            tensor_parallel_degree=2, context_parallel_degree=2, enable_sequence_parallel=enable_sp
        )
        gate = _model_config(tmp_path, parallelism=parallelism).loop_damp_gates[0].sharding_config
        placement = dense_param_placement(tp=gate_tp)
        assert gate.state_shardings == {"weight": placement, "bias": placement}
        assert gate.in_src_shardings == {"input": residual_activation_placement(enable_sp=enable_sp)}


def test_a_config_without_position_embedding_type_is_accepted(tmp_path):
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.config import build_model_config
    from miles.backends.torchtitan_utils.models.glm_moe_dsa import unsupported_layer_variants

    text_config = {k: v for k, v in _TEXT_CONFIG.items() if k != "position_embedding_type"} | {
        "rope_parameters": {"rope_type": "default", "mrope_section": [8, 12, 12], "rope_theta": 8000000},
        "max_position_embeddings": 1048576,
    }
    config = dict(
        model_type="glm_loop",
        architectures=["GlmLoopForConditionalGeneration"],
        tie_word_embeddings=False,
        text_config=text_config,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    model_cfg = build_model_config(
        Namespace(backend=Namespace(titan_model_name="glm_loop", titan_model_flavor="tiny", seq_length=4096)),
        parallelism=ParallelismConfig(tensor_parallel_degree=2),
        hf_assets_path=str(tmp_path),
    )
    assert model_cfg.layers[0].attention.rope.theta == 8000000
    assert model_cfg.layers[0].attention.rope.mrope_section == (8, 12, 12)
    assert not any(unsupported_layer_variants(Namespace(**text_config)).values())


def test_context_parallelism_gathers_the_keys_inside_every_inner_attention(tmp_path):
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.models.glm_moe_dsa.attention import AllGatherKVDSAInnerAttention

    config = _model_config(tmp_path, parallelism=ParallelismConfig(context_parallel_degree=2))

    assert {type(layer.attention.inner_attention) for layer in config.layers} == {AllGatherKVDSAInnerAttention.Config}


def test_interleaved_mrope_config_is_selected_and_non_interleaved_is_refused(tmp_path):
    from miles.backends.torchtitan_utils.models.glm_moe_dsa import unsupported_layer_variants
    from miles.backends.torchtitan_utils.models.glm_moe_dsa.rope import InterleavedMRoPE

    config = _model_config(tmp_path)
    assert {type(layer.attention.rope) for layer in config.layers} == {InterleavedMRoPE.Config}
    assert config.layers[0].attention.rope.mrope_section == (8, 12, 12)
    assert set(config.layers[0].attention.rope.sharding_config.state_shardings) == {
        "cache",
        "mrope_axes",
        "pair_indices",
    }

    with pytest.raises(ValueError, match="interleaved MRoPE|mrope-interleave"):
        _model_config(tmp_path, position_embedding_type="mrope")

    bad_cfg = Namespace(**{**_TEXT_CONFIG, "position_embedding_type": "mrope"})
    assert unsupported_layer_variants(bad_cfg)[
        "position_embedding_type must be mrope-interleave when mrope_section is set"
    ]


def test_interleaved_mrope_matches_hf_formula_and_1d_text_positions():
    from miles.backends.torchtitan_utils.models.glm_moe_dsa.rope import InterleavedMRoPE, glm_mrope_axes

    dim, theta, section = 64, 1_000_000.0, (8, 12, 12)
    rope = InterleavedMRoPE.Config(dim=dim, max_context_length=128, theta=theta, mrope_section=section).build()
    torch.manual_seed(0)
    q = torch.randn(12, 4, dim, dtype=torch.bfloat16)
    k = torch.randn(12, 1, dim, dtype=torch.bfloat16)

    # Identical (p, p, p) axes must match 1D positions bit-for-bit.
    pos_1d = torch.arange(12)
    pos_text_3d = pos_1d[:, None].expand(12, 3).contiguous()
    q_1d, k_1d = rope(q, k, pos_1d)
    q_3d, k_3d = rope(q, k, pos_text_3d)
    assert torch.equal(q_1d, q_3d)
    assert torch.equal(k_1d, k_3d)

    # Distinct (T, H, W) positions (including repeated T=0 image patches) must match HF's interleaved formula.
    pos_3d = torch.tensor(
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [0, 1, 1],
            [0, 2, 3],
            [5, 5, 5],
            [6, 6, 6],
            [6, 7, 8],
            [9, 1, 2],
            [10, 10, 10],
            [11, 0, 4],
            [12, 3, 2],
        ],
        dtype=torch.long,
    )
    q_out, k_out = rope(q, k, pos_3d)

    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    axes = torch.tensor(glm_mrope_axes(section), dtype=torch.long)
    angles = pos_3d[:, axes].float() * inv_freq[None, :]
    cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]

    def _ref_rotate(x):
        x_f = x.float()
        x_even, x_odd = x_f[..., 0::2], x_f[..., 1::2]
        out = torch.stack([x_even * cos - x_odd * sin, x_even * sin + x_odd * cos], dim=-1).flatten(-2)
        return out.to(x.dtype)

    torch.testing.assert_close(q_out, _ref_rotate(q), atol=0, rtol=0)
    torch.testing.assert_close(k_out, _ref_rotate(k), atol=0, rtol=0)


def test_interleaved_mrope_reinitializes_buffers_after_meta_build():
    from miles.backends.torchtitan_utils.models.glm_moe_dsa.rope import InterleavedMRoPE, glm_mrope_axes

    cfg = InterleavedMRoPE.Config(dim=64, max_context_length=32, theta=10_000.0, mrope_section=(8, 12, 12))
    with torch.device("meta"):
        rope = cfg.build()
    rope = rope.to_empty(device="cpu")
    rope.init_states()
    assert rope.mrope_axes.tolist() == glm_mrope_axes((8, 12, 12))
    assert rope.pair_indices.tolist() == list(range(32))


_VISION_CONFIG = dict(
    model_type="glm5_next_vision",
    depth=2,
    hidden_size=32,
    intermediate_size=64,
    out_hidden_size=_TEXT_CONFIG["hidden_size"],
    projection_intermediate_size=64,
    num_heads=4,
    in_channels=3,
    patch_size=2,
    temporal_patch_size=2,
    spatial_merge_size=2,
    rms_norm_eps=1e-5,
    attention_bias=True,
)


def test_frozen_vision_tower_loads_from_safetensors_stays_out_of_state_dict_and_handles_cp_offsets(tmp_path):
    from safetensors.torch import save_file
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.config import build_model_config
    from miles.backends.torchtitan_utils.models.glm_loop.vision import GlmLoopVisionConfig, GlmLoopVisionModel

    config = dict(
        model_type="glm_loop",
        architectures=["GlmLoopForConditionalGeneration"],
        tie_word_embeddings=False,
        text_config=_TEXT_CONFIG,
        vision_config=_VISION_CONFIG,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    model_config = build_model_config(
        Namespace(backend=Namespace(titan_model_name="glm_loop", titan_model_flavor="tiny", seq_length=4096)),
        parallelism=ParallelismConfig(),
        hf_assets_path=str(tmp_path),
    )
    assert model_config.vision_config == GlmLoopVisionConfig.from_hf_config(_VISION_CONFIG)
    assert model_config.vision_config.swiglu_limit is None

    # Save a synthetic model.visual.* safetensors shard and load via model.load_frozen_towers().
    torch.manual_seed(0)
    ref_tower = GlmLoopVisionModel(model_config.vision_config).to(dtype=torch.bfloat16)
    assert ref_tower.rotary_pos_emb.inv_freq.dtype == torch.float32
    save_file(
        {f"model.visual.{k}": v.detach().cpu() for k, v in ref_tower.state_dict().items()},
        tmp_path / "model.safetensors",
    )

    with torch.device("meta"):
        model = model_config.build()
    model.load_frozen_towers(str(tmp_path))

    # Frozen vision tower must remain invisible to state_dict and named_parameters.
    assert not any("visual" in k or "vision" in k for k in model.state_dict())
    assert not any("visual" in k or "vision" in k for k, _ in model.named_parameters())

    tower = model.__dict__["_vision_tower"]
    assert all(not p.requires_grad for p in tower.parameters())

    # Multi-image and video encoding produce the exact expected row counts.
    patch_dim = (
        _VISION_CONFIG["in_channels"] * _VISION_CONFIG["temporal_patch_size"] * _VISION_CONFIG["patch_size"] ** 2
    )
    img_grid = torch.tensor([[1, 4, 6], [1, 6, 4]], dtype=torch.long)
    img_pv = torch.randn(int(img_grid.prod(-1).sum()), patch_dim, dtype=torch.float32)
    img_embeds = tower.encode_images(img_pv, img_grid)
    assert img_embeds.shape == (12, _TEXT_CONFIG["hidden_size"])

    vid_grid = torch.tensor([[2, 4, 4]], dtype=torch.long)
    vid_pv = torch.randn(int(vid_grid.prod(-1).sum()), patch_dim, dtype=torch.float32)
    vid_embeds = tower.encode_videos(vid_pv, vid_grid)
    flat_grid = torch.tensor([[1, 4, 4], [1, 4, 4]], dtype=torch.long)
    torch.testing.assert_close(vid_embeds, tower.encode_images(vid_pv, flat_grid), atol=0, rtol=0)

    # CP=2 offset scatter must equal the unsharded scatter split in half.
    hidden = torch.randn(20, _TEXT_CONFIG["hidden_size"], dtype=torch.bfloat16)
    mm_positions = torch.tensor([2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15], dtype=torch.long)
    mm_inputs = {"pixel_values": img_pv, "image_grid_thw": img_grid, "mm_image_positions": mm_positions}
    full = model._inject_multimodal_embeddings(hidden, mm_inputs, local_token_offset=0)
    shard0 = model._inject_multimodal_embeddings(hidden[:10], mm_inputs, local_token_offset=0)
    shard1 = model._inject_multimodal_embeddings(hidden[10:], mm_inputs, local_token_offset=10)
    assert torch.equal(torch.cat([shard0, shard1], dim=0), full)

    # Mismatched position count or missing tower must fail fast.
    with pytest.raises(ValueError, match="produces 12 vision tokens"):
        model._inject_multimodal_embeddings(
            hidden, {**mm_inputs, "mm_image_positions": mm_positions[:-1]}, local_token_offset=0
        )
    model.set_vision_tower(None)
    with pytest.raises(RuntimeError, match="without a loaded vision tower"):
        model._inject_multimodal_embeddings(hidden, mm_inputs, local_token_offset=0)
