"""GLM LoopLM on torchtitan: glm_moe_dsa's layers, the loop layers run once per cycle, plus an optional frozen vision tower.

Sized from the checkpoint's config.json. Trains with FSDP, tensor, expert and context parallelism; the MTP layer is not
built.
"""

from dataclasses import fields, replace

import spmd_types as spmd
from sglang.srt.configs.glm_loop import resolve_glm_loop_layout
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common import Linear
from torchtitan.models.common.decoder_sharding import dense_param_placement, residual_activation_placement

from miles.backends.torchtitan_utils.models.glm_loop.attention import GlmLoopDSAAttention
from miles.backends.torchtitan_utils.models.glm_loop.model import GlmLoopBlock, GlmLoopModel
from miles.backends.torchtitan_utils.models.glm_loop.vision import GlmLoopVisionConfig
from miles.backends.torchtitan_utils.models.glm_moe_dsa import (
    CP_INNER_ATTENTION,
    Architecture,
    decoder_config_fields,
    refuse_pipeline_parallelism,
    unsupported_layer_variants,
)
from miles_plugins.models.glm_loop.reference import topk_sources, unsupported_loop_variants

__all__ = ["CP_INNER_ATTENTION", "build_model_config"]

_MODEL_NAME = "glm_loop"


def _require_supported(text_config) -> None:
    """The variants this package implements; anything else would build the wrong model silently."""
    unsupported = {**unsupported_layer_variants(text_config), **unsupported_loop_variants(text_config)}
    failed = [reason for reason, is_unsupported in unsupported.items() if is_unsupported]
    if failed:
        raise ValueError(f"{_MODEL_NAME} cannot build this checkpoint: {'; '.join(failed)}")


def _init_fields(config) -> dict:
    return {
        f.name: getattr(config, f.name) for f in fields(config) if f.init
    }  # config-access-exempt: copies every init field of a dataclass config


def _loop_damp_gate_sharding_config(*, enable_sp: bool) -> ShardingConfig:
    """Under sequence parallelism each TP rank gates its own share of the tokens, so the gate's parameters are ``R``
    over TP and their gradients are all-reduced; without it every TP rank gates the same tokens and they are ``I``."""
    gate_tp = spmd.R if enable_sp else spmd.I
    activation = residual_activation_placement(enable_sp=enable_sp)
    return ShardingConfig(
        state_shardings={
            "weight": dense_param_placement(tp=gate_tp),
            "bias": dense_param_placement(tp=gate_tp),
        },
        in_src_shardings={"input": activation},
        out_src_shardings=activation,
    )


def build_model_config(
    flavor: str, *, parallelism: ParallelismConfig, seq_len: int, attn_backend: str = "flex", hf_config
) -> GlmLoopModel.Config:
    """Sized from the checkpoint's config.json, as Megatron is; ``flavor`` only names the run."""
    refuse_pipeline_parallelism(parallelism, _MODEL_NAME)
    text_config = hf_config.text_config
    _require_supported(text_config)
    layout = resolve_glm_loop_layout(text_config)

    # The rollout engine's config lists the per-layer fields per effective slot. A checkpoint layer's own entry is
    # that of its first slot: the later-cycle slots are marked "shared" there.
    first_slots = [layout.slots_of_physical(layer)[0] for layer in range(layout.physical_layers)]
    mlp_types = [text_config.mlp_layer_types[slot] for slot in first_slots]
    indexer_types = [text_config.indexer_types[slot] for slot in first_slots]
    arch = replace(
        Architecture.from_hf_config(text_config),
        num_layers=layout.physical_layers,
        num_dense_layers=mlp_types.count("dense"),
    )

    # 1-based layer numbers, as decoder_config_fields takes them
    source_numbers = [source + 1 for source in topk_sources(indexer_types)]

    config_fields = decoder_config_fields(
        arch,
        parallelism=parallelism,
        seq_len=seq_len,
        attn_backend=attn_backend,
        topk_sources=source_numbers,
        # the engine captures a top-k stream per effective slot; a layer's indexer runs in its first slot
        replay_streams=[
            slot if source == layer_number else None
            for layer_number, (slot, source) in enumerate(zip(first_slots, source_numbers, strict=True), start=1)
        ],
    )
    layers = []
    for layer in config_fields.pop("layers"):
        block_fields = _init_fields(layer)
        block_fields["attention"] = GlmLoopDSAAttention.Config(
            **_init_fields(layer.attention), swa_window=text_config.loop_swa_window
        )
        layers.append(GlmLoopBlock.Config(**block_fields))
    raw_vision_config = getattr(
        hf_config, "vision_config", None
    )  # config-access-exempt: text-only synthetic configs omit vision_config
    vision_config = GlmLoopVisionConfig.from_hf_config(raw_vision_config) if raw_vision_config is not None else None
    return GlmLoopModel.Config(
        **config_fields,
        layers=layers,
        loop_prelude_layers=layout.prelude_layers,
        loop_layers=layout.loop_layers,
        loop_cycles=layout.cycles,
        loop_layer_slots=[layout.slots_of_physical(layer) for layer in range(layout.physical_layers)],
        loop_damp_gates=[
            Linear.Config(
                in_features=arch.dim,
                out_features=1,
                bias=True,
                sharding_config=_loop_damp_gate_sharding_config(enable_sp=parallelism.enable_sequence_parallel),
            )
            for _ in range(layout.cycles)
        ],
        vision_config=vision_config,
    )
