"""Megatron spec for GLM LoopLM (``GlmLoopForConditionalGeneration``), text decoder only.

Megatron's ``num_layers`` is the number of effective slots, as the rollout engine counts them, so
replay streams and layer numbers line up with the engine. The later-cycle slots are aliases
(``layers.py``); the loop code lives in this plugin and Megatron is unchanged.
"""

import copy

from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import TransformerLayer
from sglang.srt.configs.glm_loop import resolve_glm_loop_layout

from miles.utils.hf_utils.config import load_hf_config
from miles_plugins.models.glm5.glm5 import DSASelfAttentionSubmodules
from miles_plugins.models.glm_loop.attention import GlmLoopDSASelfAttention
from miles_plugins.models.glm_loop.layers import GlmLoopAliasLayer, GlmLoopTransformerLayer
from miles_plugins.models.glm_loop.loop_region import GlmLoopRegion
from miles_plugins.models.glm_loop.reference import unsupported_loop_variants


def _validate_loop_training_config(config, text_config, layout, *, allgather_cp: bool) -> None:
    if config.pipeline_model_parallel_size != 1:
        raise ValueError(
            "GLM LoopLM trains without pipeline parallelism: the loop state (the first cycle's KV and "
            f"top-k, the cycle input) does not cross pipeline stages, got {config.pipeline_model_parallel_size}"
        )
    if config.context_parallel_size > 1 and not allgather_cp:
        # As GLM-5's DSA: the gathered KV must be the sequence in order, which zigzag CP does not give.
        raise ValueError("GLM LoopLM's DSA takes context parallelism with --allgather-cp only")
    if config.fp8 or config.fp4:
        raise ValueError(
            "GLM LoopLM does not support fp8/fp4 training: activation recompute then runs through "
            "Transformer Engine's checkpoint, which the loop's gradient relay has not been verified against"
        )
    if config.num_layers != layout.effective_layers:
        raise ValueError(
            f"--num-layers must be the {layout.effective_layers} effective slots "
            f"({layout.prelude_layers} + {layout.cycles} * {layout.loop_layers} + {layout.coda_layers}), "
            f"got {config.num_layers}"
        )
    moe_layers = [int(kind == "sparse") for kind in text_config.mlp_layer_types]
    if config.moe_layer_freq != moe_layers:
        raise ValueError(
            "--moe-layer-freq must list, per effective slot, the checkpoint's mlp_layer_types "
            f"(1 for sparse): expected {moe_layers}, got {config.moe_layer_freq}"
        )
    failed = [reason for reason, is_unsupported in unsupported_loop_variants(text_config).items() if is_unsupported]
    if failed:
        raise ValueError(f"GLM LoopLM cannot build this checkpoint: {'; '.join(failed)}")


def get_glm_loop_spec(args, config, vp_stage):
    text_config = load_hf_config(args.hf_checkpoint).text_config
    layout = resolve_glm_loop_layout(text_config)
    _validate_loop_training_config(config, text_config, layout, allgather_cp=args.allgather_cp)

    # A Transformer Engine module overwrites its weight gradient, instead of accumulating into it,
    # on the forward it believes is the first microbatch. A loop layer runs once per cycle in the
    # same backward, so the first cycle's overwrite would erase the later cycles' gradient.
    config.disable_parameter_transpose_cache = True

    config.index_num_attention_heads = text_config.index_n_heads
    config.index_head_dim = text_config.index_head_dim
    # As for GLM-5: the weight conversion moves the checkpoint's leading (RoPE) indexer dims to the
    # tail, which is where the plugin rotates them.
    config.indexer_rope_interleave = text_config.indexer_rope_interleave

    loop_region = GlmLoopRegion(
        layout,
        indexer_types=text_config.indexer_types,
        index_topk=text_config.index_topk,
        swa_window=text_config.loop_swa_window,
    )
    backend = TESpecProvider()
    self_attention_spec = ModuleSpec(
        module=GlmLoopDSASelfAttention,
        params={
            "attn_mask_type": AttnMaskType.causal,
            "topk_backend": args.miles_dsa_topk_backend,
            "loop_region": loop_region,
        },
        submodules=DSASelfAttentionSubmodules(
            linear_q_down_proj=backend.linear(),
            linear_q_up_proj=backend.column_parallel_layer_norm_linear(),
            linear_kv_down_proj=backend.linear(),
            linear_kv_up_proj=backend.column_parallel_layer_norm_linear(),
            core_attention=backend.core_attention(),
            linear_proj=backend.row_parallel_linear(),
            q_layernorm=IdentityOp,
            kv_layernorm=IdentityOp,
            linear_v_up_proj=IdentityOp,
            wq_b=backend.linear(),
            wk=backend.linear(),
            k_norm=backend.layer_norm(),
            weights_proj=backend.linear(),
        ),
    )

    block_spec = get_gpt_decoder_block_spec(config, use_transformer_engine=True)
    alias_slots = {alias for alias, _ in layout.alias_pairs}
    for slot in range(layout.effective_layers):
        if slot in alias_slots:
            block_spec.layer_specs[slot] = ModuleSpec(module=GlmLoopAliasLayer, params={"loop_region": loop_region})
            continue
        # Copy before attaching the region: every slot must share the one region object.
        layer_spec = copy.deepcopy(block_spec.layer_specs[slot])
        assert layer_spec.module is TransformerLayer, f"unexpected Megatron layer class {layer_spec.module}"
        layer_spec.module = GlmLoopTransformerLayer
        layer_spec.params = {**layer_spec.params, "loop_region": loop_region}
        layer_spec.submodules.self_attention = self_attention_spec
        block_spec.layer_specs[slot] = layer_spec
    return block_spec
