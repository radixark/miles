"""GLM-5.2 / GLM-5.3 (``glm_moe_dsa``) text decoder: torchtitan's DeepSeek-V3 blocks with DSA attention.

Sized from the checkpoint's config.json. Trains with FSDP, tensor, expert and context parallelism; the MTP layers are
not built.
"""

from dataclasses import dataclass, fields

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import ComplexRoPE, Embedding, LayerNorm, Linear, RMSNorm, Sigmoid
from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    pre_lm_head_norm_sharding_config,
    replicated_state_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.deepseek_v3.attention import DeepSeekMLAAttention
from torchtitan.models.deepseek_v3.flavors import _EMBEDDING_INIT, _NORM_INIT, _build_dsv3_layers, _output_linear_init

from miles.backends.torchtitan_utils.models.glm_moe_dsa.attention import (
    AllGatherKVDSAInnerAttention,
    DSAInnerAttention,
    DSAMLAAttention,
    LightningIndexer,
)
from miles.backends.torchtitan_utils.models.glm_moe_dsa.model import GlmMoeDsaModel
from miles.backends.torchtitan_utils.models.glm_moe_dsa.rope import InterleavedMRoPE
from miles_plugins.models.glm5.ops.indexer_topk import is_skip_topk_layer, source_compute_layer

__all__ = ["CP_INNER_ATTENTION", "build_model_config"]

_MODEL_NAME = "glm_moe_dsa"

# what each of this package's inner attentions becomes under context parallelism
CP_INNER_ATTENTION = {DSAInnerAttention: AllGatherKVDSAInnerAttention}

# Megatron and transformers hardcode the indexer's key LayerNorm eps; the HF config does not carry it
_INDEXER_K_NORM_EPS = 1e-6


@dataclass(frozen=True)
class Architecture:
    """The text decoder's shape, read from the checkpoint's config.json."""

    dim: int
    vocab_size: int
    norm_eps: float
    max_position_embeddings: int
    num_layers: int
    num_dense_layers: int
    n_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    rope_theta: float
    dense_hidden_dim: int
    moe_hidden_dim: int
    num_experts: int
    num_shared_experts: int
    top_k: int
    route_scale: float
    route_norm: bool
    index_heads: int
    index_head_dim: int
    index_topk: int
    mrope_section: tuple[int, int, int] | None = None

    @classmethod
    def from_hf_config(cls, hf_config) -> "Architecture":
        raw_mrope_section = hf_config.rope_parameters.get("mrope_section")
        return cls(
            dim=hf_config.hidden_size,
            vocab_size=hf_config.vocab_size,
            norm_eps=hf_config.rms_norm_eps,
            max_position_embeddings=hf_config.max_position_embeddings,
            num_layers=hf_config.num_hidden_layers,
            num_dense_layers=hf_config.first_k_dense_replace,
            n_heads=hf_config.num_attention_heads,
            q_lora_rank=hf_config.q_lora_rank,
            kv_lora_rank=hf_config.kv_lora_rank,
            qk_nope_head_dim=hf_config.qk_nope_head_dim,
            qk_rope_head_dim=hf_config.qk_rope_head_dim,
            v_head_dim=hf_config.v_head_dim,
            rope_theta=hf_config.rope_parameters["rope_theta"],
            dense_hidden_dim=hf_config.intermediate_size,
            moe_hidden_dim=hf_config.moe_intermediate_size,
            num_experts=hf_config.n_routed_experts,
            num_shared_experts=hf_config.n_shared_experts,
            top_k=hf_config.num_experts_per_tok,
            route_scale=hf_config.routed_scaling_factor,
            route_norm=hf_config.norm_topk_prob,
            index_heads=hf_config.index_n_heads,
            index_head_dim=hf_config.index_head_dim,
            index_topk=hf_config.index_topk,
            mrope_section=None if raw_mrope_section is None else tuple(raw_mrope_section),
        )


def _require_supported(hf_config) -> None:
    """The variants this package implements; anything else would build the wrong model silently."""
    num_layers, num_dense = hf_config.num_hidden_layers, hf_config.first_k_dense_replace
    index_share = [
        is_skip_topk_layer(n, hf_config.index_skip_topk_offset, hf_config.index_topk_freq)
        for n in range(1, num_layers + 1)
    ]
    unsupported = {
        **unsupported_layer_variants(hf_config),
        "index_topk_pattern must be unset": hf_config.index_topk_pattern is not None,
        "indexer_types must follow index_topk_freq / index_skip_topk_offset": [
            "shared" if skip else "full" for skip in index_share
        ]
        != list(hf_config.indexer_types),
        "mlp_layer_types must be first_k_dense_replace dense layers, then sparse": list(hf_config.mlp_layer_types)
        != ["dense"] * num_dense + ["sparse"] * (num_layers - num_dense),
    }
    failed = [reason for reason, is_unsupported in unsupported.items() if is_unsupported]
    if failed:
        raise ValueError(f"glm_moe_dsa cannot build this checkpoint: {'; '.join(failed)}")


def unsupported_layer_variants(hf_config) -> dict[str, bool]:
    """Layer variants these DSA layers do not implement, each with whether ``hf_config`` asks for it."""
    has_mrope = hf_config.rope_parameters.get("mrope_section") is not None
    pos_emb_type = getattr(
        hf_config, "position_embedding_type", None
    )  # config-access-exempt: optional in text configs
    return {
        "scoring_func must be sigmoid": hf_config.scoring_func != "sigmoid",
        "n_group / topk_group must be 1 (no group-limited routing)": (hf_config.n_group, hf_config.topk_group)
        != (1, 1),
        "rope_type must be default (no YaRN)": hf_config.rope_parameters["rope_type"] != "default",
        "rope_interleave must be true (adjacent-pair RoPE)": not hf_config.rope_interleave,
        "indexer_rope_interleave must be true": not hf_config.indexer_rope_interleave,
        "position_embedding_type must be mrope-interleave when mrope_section is set": has_mrope
        and pos_emb_type not in (None, "mrope-interleave"),
        "num_key_value_heads must equal num_attention_heads": hf_config.num_key_value_heads
        != hf_config.num_attention_heads,
        "attention_bias must be false": hf_config.attention_bias,
        "hidden_act must be silu": hf_config.hidden_act != "silu",
    }


def refuse_pipeline_parallelism(parallelism: ParallelismConfig, model_name: str) -> None:
    if parallelism.pipeline_parallel_degree > 1:
        raise ValueError(
            f"{model_name} on torchtitan trains with FSDP, tensor, expert and context parallelism only; "
            f"got pipeline parallelism ({parallelism.pipeline_parallel_degree})"
        )


def _replicated_linear(in_features: int, out_features: int) -> Linear.Config:
    return Linear.Config(
        in_features=in_features, out_features=out_features, sharding_config=replicated_state_sharding_config("weight")
    )


def _indexer(arch: Architecture, replay_stream: int) -> LightningIndexer.Config:
    return LightningIndexer.Config(
        n_heads=arch.index_heads,
        head_dim=arch.index_head_dim,
        rope_head_dim=arch.qk_rope_head_dim,
        topk=arch.index_topk,
        replay_stream=replay_stream,
        wq_b=_replicated_linear(arch.q_lora_rank, arch.index_heads * arch.index_head_dim),
        wk=_replicated_linear(arch.dim, arch.index_head_dim),
        k_norm=LayerNorm.Config(
            normalized_shape=arch.index_head_dim,
            eps=_INDEXER_K_NORM_EPS,
            sharding_config=replicated_state_sharding_config("weight", "bias"),
        ),
        weights_proj=_replicated_linear(arch.dim, arch.index_heads),
    )


def _dsa_attention(
    arch: Architecture, mla: DeepSeekMLAAttention.Config, *, topk_source: int, replay_stream: int | None
) -> DSAMLAAttention.Config:
    """``mla`` with its inner attention made sparse; a computing layer (one with a replay stream) gets the indexer."""
    inner = mla.inner_attention
    config = {
        f.name: getattr(mla, f.name) for f in fields(mla) if f.init
    }  # config-access-exempt: copies every init field of the upstream dataclass config
    config["inner_attention"] = DSAInnerAttention.Config(
        wkv_b=inner.wkv_b, packed_kv_head_dim=inner.packed_kv_head_dim, sharding_config=inner.sharding_config
    )
    # the checkpoint's q/kv latent norms use rms_norm_eps, like every other norm
    config["q_norm"].eps = arch.norm_eps
    config["kv_norm"].eps = arch.norm_eps
    if isinstance(config["rope"], InterleavedMRoPE.Config):
        # _build_dsv3_layers sets replicated_state_sharding_config("cache") on rope; include mRoPE index buffers too
        config["rope"].sharding_config = replicated_state_sharding_config("cache", "mrope_axes", "pair_indices")
    return DSAMLAAttention.Config(
        **config, topk_source=topk_source, indexer=None if replay_stream is None else _indexer(arch, replay_stream)
    )


def decoder_config_fields(
    arch: Architecture,
    *,
    parallelism: ParallelismConfig,
    seq_len: int,
    attn_backend: str,
    topk_sources: list[int],
    replay_streams: list[int | None],
) -> dict:
    """The fields of a DeepSeek-V3 decoder config whose layers attend sparsely.

    Layer ``n`` (1-indexed) attends with the top-k of layer ``topk_sources[n - 1]``; a computing layer names
    itself and ``replay_streams[n - 1]`` is its stream of the rollout's indexer top-k, ``None`` on a skip layer.
    """
    if seq_len > arch.max_position_embeddings:
        raise ValueError(f"--seq-length {seq_len} exceeds max_position_embeddings {arch.max_position_embeddings}")
    if arch.n_heads % parallelism.tensor_parallel_degree:
        raise ValueError(
            f"tensor parallelism ({parallelism.tensor_parallel_degree}) does not divide "
            f"num_attention_heads ({arch.n_heads})"
        )
    enable_sp = parallelism.enable_sequence_parallel
    rope = (
        InterleavedMRoPE.Config(
            dim=arch.qk_rope_head_dim,
            max_context_length=seq_len,
            theta=arch.rope_theta,
            mrope_section=arch.mrope_section,
        )
        if arch.mrope_section is not None
        else ComplexRoPE.Config(dim=arch.qk_rope_head_dim, max_context_length=seq_len, theta=arch.rope_theta)
    )
    layers = _build_dsv3_layers(
        n_layers=arch.num_layers,
        n_dense_layers=arch.num_dense_layers,
        dim=arch.dim,
        n_heads=arch.n_heads,
        q_lora_rank=arch.q_lora_rank,
        kv_lora_rank=arch.kv_lora_rank,
        qk_nope_head_dim=arch.qk_nope_head_dim,
        qk_rope_head_dim=arch.qk_rope_head_dim,
        v_head_dim=arch.v_head_dim,
        mscale=1.0,
        dense_hidden_dim=arch.dense_hidden_dim,
        moe_hidden_dim=arch.moe_hidden_dim,
        num_experts=arch.num_experts,
        num_shared_experts=arch.num_shared_experts,
        router_top_k=arch.top_k,
        router_score_func=Sigmoid.Config(),
        router_route_scale=arch.route_scale,
        router_route_norm=arch.route_norm,
        attn_backend=attn_backend,
        rope=rope,
        norm_eps=arch.norm_eps,
        enable_sp=enable_sp,
        enable_ep=parallelism.expert_parallel_degree > 1,
    )
    for layer, topk_source, replay_stream in zip(layers, topk_sources, replay_streams, strict=True):
        layer.attention = _dsa_attention(arch, layer.attention, topk_source=topk_source, replay_stream=replay_stream)
    return dict(
        max_context_length=seq_len,
        vocab_size=arch.vocab_size,
        dim=arch.dim,
        tok_embeddings=Embedding.Config(
            num_embeddings=arch.vocab_size,
            embedding_dim=arch.dim,
            param_init=_EMBEDDING_INIT,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=RMSNorm.Config(
            normalized_shape=arch.dim,
            eps=arch.norm_eps,
            param_init=_NORM_INIT,
            sharding_config=pre_lm_head_norm_sharding_config(enable_sp=enable_sp),
        ),
        lm_head=Linear.Config(
            in_features=arch.dim,
            out_features=arch.vocab_size,
            param_init=_output_linear_init(arch.dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
        mtp_layers=[],
    )


def build_model_config(
    flavor: str, *, parallelism: ParallelismConfig, seq_len: int, attn_backend: str = "flex", hf_config
) -> GlmMoeDsaModel.Config:
    """Sized from the checkpoint's config.json, as Megatron is; ``flavor`` only names the run."""
    refuse_pipeline_parallelism(parallelism, _MODEL_NAME)
    _require_supported(hf_config)
    arch = Architecture.from_hf_config(hf_config)
    layer_numbers = range(1, arch.num_layers + 1)
    topk_sources = [
        source_compute_layer(n, hf_config.index_skip_topk_offset, hf_config.index_topk_freq) for n in layer_numbers
    ]
    return GlmMoeDsaModel.Config(
        **decoder_config_fields(
            arch,
            parallelism=parallelism,
            seq_len=seq_len,
            attn_backend=attn_backend,
            topk_sources=topk_sources,
            # the engine captures a top-k stream per layer, by layer index
            replay_streams=[
                n - 1 if source == n else None for n, source in zip(layer_numbers, topk_sources, strict=True)
            ],
        )
    )
