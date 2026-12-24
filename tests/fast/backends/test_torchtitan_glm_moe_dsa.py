import json
import re
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])

pytest.importorskip("torchtitan")

# GLM-5.2's 5-layer cut: 3 dense + 2 MoE layers; layers 1-3 compute their top-k, 4-5 reuse layer 3's
_HF_CONFIG = dict(
    model_type="glm_moe_dsa",
    architectures=["GlmMoeDsaForCausalLM"],
    hidden_size=6144,
    num_hidden_layers=5,
    first_k_dense_replace=3,
    num_attention_heads=64,
    num_key_value_heads=64,
    q_lora_rank=2048,
    kv_lora_rank=512,
    qk_nope_head_dim=192,
    qk_rope_head_dim=64,
    qk_head_dim=256,
    head_dim=192,
    v_head_dim=256,
    index_n_heads=32,
    index_head_dim=128,
    index_topk=2048,
    index_topk_freq=4,
    index_skip_topk_offset=3,
    index_topk_pattern=None,
    indexer_rope_interleave=True,
    indexer_types=["full", "full", "full", "shared", "shared"],
    mlp_layer_types=["dense", "dense", "dense", "sparse", "sparse"],
    intermediate_size=12288,
    moe_intermediate_size=2048,
    n_routed_experts=256,
    n_shared_experts=1,
    num_experts_per_tok=8,
    routed_scaling_factor=2.5,
    norm_topk_prob=True,
    scoring_func="sigmoid",
    topk_method="noaux_tc",
    n_group=1,
    topk_group=1,
    rope_interleave=True,
    rope_parameters={"rope_theta": 8000000, "rope_type": "default"},
    rms_norm_eps=1e-5,
    max_position_embeddings=1048576,
    vocab_size=154880,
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
    keys = {"lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"}
    for i, (indexer, mlp) in enumerate(zip(_HF_CONFIG["indexer_types"], _HF_CONFIG["mlp_layer_types"], strict=True)):
        suffixes = _NORMS + _ATTENTION + (_INDEXER if indexer == "full" else []) + (_DENSE if mlp == "dense" else _MOE)
        keys |= {f"model.layers.{i}.{s}" for s in suffixes}
    return keys


def _model_config(tmp_path, parallelism=None, **overrides):
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.config import build_model_config

    (tmp_path / "config.json").write_text(json.dumps({**_HF_CONFIG, **overrides}))
    return build_model_config(
        Namespace(backend=Namespace(titan_model_name="glm_moe_dsa", titan_model_flavor="5layer", seq_length=4096)),
        parallelism=parallelism or ParallelismConfig(),
        hf_assets_path=str(tmp_path),
    )


def test_the_model_is_sized_from_the_checkpoint_config(tmp_path):
    from torchtitan.models.common import Sigmoid
    from torchtitan.models.common.moe import MoE

    hf = _HF_CONFIG
    model = _model_config(tmp_path)
    assert (model.dim, model.vocab_size, len(model.layers), model.mtp_layers) == (
        hf["hidden_size"],
        hf["vocab_size"],
        hf["num_hidden_layers"],
        [],
    )
    attention = model.layers[0].attention
    assert (
        attention.n_heads,
        attention.q_lora_rank,
        attention.kv_lora_rank,
        attention.qk_nope_head_dim,
        attention.qk_rope_head_dim,
        attention.v_head_dim,
    ) == (
        hf["num_attention_heads"],
        hf["q_lora_rank"],
        hf["kv_lora_rank"],
        hf["qk_nope_head_dim"],
        hf["qk_rope_head_dim"],
        hf["v_head_dim"],
    )
    assert (attention.rope.dim, attention.rope.theta, attention.rope.scaling) == (64, 8000000, "none")
    assert attention.softmax_scale == 256**-0.5
    assert (attention.q_norm.eps, attention.kv_norm.eps) == (hf["rms_norm_eps"], hf["rms_norm_eps"])
    indexer = attention.indexer
    assert (indexer.n_heads, indexer.head_dim, indexer.rope_head_dim, indexer.topk) == (
        hf["index_n_heads"],
        hf["index_head_dim"],
        hf["qk_rope_head_dim"],
        hf["index_topk"],
    )
    assert [isinstance(layer.feed_forward, MoE.Config) for layer in model.layers] == [
        mlp == "sparse" for mlp in hf["mlp_layer_types"]
    ]
    moe = model.layers[3].feed_forward
    assert (moe.num_experts, moe.routed_experts.w2.in_features) == (
        hf["n_routed_experts"],
        hf["moe_intermediate_size"],
    )
    assert (moe.router.top_k, type(moe.router.score_func), moe.router.route_scale, moe.router.route_norm) == (
        hf["num_experts_per_tok"],
        Sigmoid.Config,
        hf["routed_scaling_factor"],
        hf["norm_topk_prob"],
    )
    assert (moe.router.aux_loss, moe.freeze_expert_bias) == (None, True)


def test_skip_layers_read_the_top_k_of_the_computing_layer_before_them(tmp_path):
    model = _model_config(tmp_path)
    layout = [(layer.attention.topk_source, layer.attention.indexer is not None) for layer in model.layers]
    assert layout == [(1, True), (2, True), (3, True), (3, False), (3, False)]
    # the engine captures a top-k stream per layer, by layer index; a computing layer replays its own
    assert [layer.attention.indexer.replay_stream for layer in model.layers[:3]] == [0, 1, 2]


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
        (dict(indexer_types=["full"] * 5), "indexer_types"),
        (dict(rope_parameters={"rope_theta": 8000000, "rope_type": "yarn", "factor": 4.0}), "YaRN"),
    ],
)
def test_a_checkpoint_variant_the_package_does_not_implement_is_refused(tmp_path, overrides, reason):
    with pytest.raises(ValueError, match=reason):
        _model_config(tmp_path, **overrides)


def test_pipeline_parallelism_is_refused(tmp_path):
    from torchtitan.config.parallelism import ParallelismConfig

    with pytest.raises(ValueError, match="FSDP, tensor, expert and context parallelism only"):
        _model_config(tmp_path, parallelism=ParallelismConfig(pipeline_parallel_degree=2))


def test_tensor_parallelism_must_divide_the_attention_heads(tmp_path):
    from torchtitan.config.parallelism import ParallelismConfig

    config = _model_config(
        tmp_path, parallelism=ParallelismConfig(tensor_parallel_degree=2, context_parallel_degree=2)
    )
    assert len(config.layers) == _HF_CONFIG["num_hidden_layers"]
    with pytest.raises(ValueError, match="does not divide num_attention_heads"):
        _model_config(tmp_path, parallelism=ParallelismConfig(tensor_parallel_degree=3))


def test_context_parallelism_gathers_the_keys_inside_every_inner_attention(tmp_path):
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.models.glm_moe_dsa.attention import AllGatherKVDSAInnerAttention

    config = _model_config(tmp_path, parallelism=ParallelismConfig(context_parallel_degree=2))

    assert {type(layer.attention.inner_attention) for layer in config.layers} == {AllGatherKVDSAInnerAttention.Config}


class _Ranks:
    def __init__(self, size):
        self._size = size

    def size(self):
        return self._size


@pytest.fixture
def cp_rank(monkeypatch):
    """Stand on rank 1 of a 2-rank context-parallel group."""
    from miles.backends.torchtitan_utils.models.glm_moe_dsa import attention

    group = _Ranks(2)
    monkeypatch.setattr(attention, "spmd_mesh_group", lambda axis: group)
    monkeypatch.setattr(attention.dist, "get_rank", lambda group: 1)
    return group


def test_a_context_parallel_rank_runs_its_own_slice_of_the_queries(cp_rank):
    from miles.backends.torchtitan_utils.models.glm_moe_dsa.attention import AllGatherKVDSAInnerAttention, DSAMetadata

    whole = DSAMetadata(cu_seqlens=torch.tensor([0, 5, 8], dtype=torch.int32), num_tokens=8)
    whole.topk[1] = torch.zeros(8, 2, dtype=torch.int32)

    local = AllGatherKVDSAInnerAttention.prepare_cp_metadata(whole, permutation=None)

    assert local.query_rows == slice(4, 8)
    assert local.cp_group is cp_rank
    # the key rows stay those of the whole microbatch, and the rank computes its own top-k
    assert (local.num_tokens, local.cu_seqlens.tolist(), local.topk) == (8, [0, 5, 8], {})


def test_context_parallelism_refuses_shards_it_cannot_address_by_row(cp_rank):
    from miles.backends.torchtitan_utils.models.glm_moe_dsa.attention import AllGatherKVDSAInnerAttention, DSAMetadata

    cu_seqlens = torch.tensor([0, 7], dtype=torch.int32)
    with pytest.raises(ValueError, match="does not divide across 2"):
        AllGatherKVDSAInnerAttention.prepare_cp_metadata(
            DSAMetadata(cu_seqlens=cu_seqlens, num_tokens=7), permutation=None
        )
    with pytest.raises(ValueError, match="contiguous shards"):
        AllGatherKVDSAInnerAttention.prepare_cp_metadata(
            DSAMetadata(cu_seqlens=cu_seqlens, num_tokens=8), permutation=torch.arange(8).unsqueeze(0)
        )


def _attention_stub(*, topk_source, indexer):
    return SimpleNamespace(topk_source=topk_source, indexer=indexer, rope=None)


def test_a_layer_top_k_is_computed_at_most_once_per_forward():
    from miles.backends.torchtitan_utils.models.glm_moe_dsa.attention import DSAMetadata, DSAMLAAttention

    calls = []

    def indexer(x, q_lora, positions, metadata, rope):
        calls.append(x)
        return torch.full((x.shape[0], 2), len(calls), dtype=torch.int32)

    metadata = DSAMetadata(cu_seqlens=torch.tensor([0, 4], dtype=torch.int32), num_tokens=4)
    computing = _attention_stub(topk_source=1, indexer=indexer)
    skip = _attention_stub(topk_source=1, indexer=None)
    x = torch.zeros(4, 8)

    first = DSAMLAAttention._topk(computing, x, x, None, metadata)
    # a skip layer, and the computing layer's own activation recompute, read the table back
    assert DSAMLAAttention._topk(skip, x, x, None, metadata) is first
    assert DSAMLAAttention._topk(computing, x, x, None, metadata) is first
    assert len(calls) == 1
    # the next microbatch has its own metadata, so the indexer runs again
    next_metadata = DSAMetadata(cu_seqlens=metadata.cu_seqlens, num_tokens=4)
    assert DSAMLAAttention._topk(computing, x, x, None, next_metadata) is not first
    assert len(calls) == 2


def test_a_skip_layer_without_its_computing_layer_in_the_forward_fails():
    from miles.backends.torchtitan_utils.models.glm_moe_dsa.attention import DSAMetadata, DSAMLAAttention

    metadata = DSAMetadata(cu_seqlens=torch.tensor([0, 4], dtype=torch.int32), num_tokens=4)
    with pytest.raises(RuntimeError, match="layer 3"):
        DSAMLAAttention._topk(_attention_stub(topk_source=3, indexer=None), None, None, None, metadata)
