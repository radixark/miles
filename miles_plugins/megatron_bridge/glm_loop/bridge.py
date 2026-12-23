"""Megatron-Bridge bridge for GLM LoopLM (HF ``GlmLoopForConditionalGeneration``), text only.

GLM-5's bridge under the checkpoint's ``model.language_model.`` prefix, a provider that builds the loop
(:mod:`miles_plugins.megatron_bridge.glm_loop.loop`), and the two loop gates. The vision tower and the MTP layer are not
built. The provider refuses the layouts the loop does not run: PP > 1, an MTP head, selective or non-uniform full
recompute, fp8 compute, activation offloading, and indexer replay. Routing replay numbers each router's runs by the
rollout engine's slots.
"""

from __future__ import annotations

import bisect
import contextlib
from typing import Any

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import ReplicatedMapping
from megatron.bridge.models.glm_moe_dsa.glm5_bridge import GLM5Bridge
from megatron.bridge.models.mla_provider import MLAModelProvider
from megatron.core.models.gpt import experimental_attention_variant_module_specs as dsa_specs
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.transformer.experimental_attention_variant import dsa

from miles.utils.replay_base import indexer_replay_manager, routing_replay_manager
from miles_plugins.megatron_bridge.glm_loop.config import (
    GLM_LOOP_MODEL_TYPE,
    GlmLoopTextConfig,
    load_glm_loop_text_config,
)
from miles_plugins.megatron_bridge.glm_loop.loop import install_loop, install_routing_replay
from miles_plugins.models.glm_loop.reference import damp_gate_module_name, topk_sources, unsupported_loop_variants

HF_ARCHITECTURE = "GlmLoopForConditionalGeneration"
HF_TEXT_PREFIX = "model.language_model."
# Turns Megatron's DSA top-k sharing on; which layer each layer takes its top-k from comes from indexer_types
# (dsa_topk_sources), not from a frequency and offset, so any cut of the checkpoint loads.
INDEX_TOPK_FREQ, INDEX_SKIP_TOPK_OFFSET = 2, 0
# The indexer head-weight dtype Megatron's DSAIndexer computes (linear_weights_proj in the model dtype); the
# reference weighs the indexer heads in fp32.
INDEXER_WEIGHTS_DTYPE = "bf16"


class GlmLoopProvider(MLAModelProvider):
    """MLAModelProvider whose model gets the loop (``glm_loop_*`` fields set by :class:`GlmLoopBridge`)."""

    def provide(self, *args: Any, **kwargs: Any) -> GPTModel:
        reject_unsupported_layout(self)
        with _topk_sources(self.glm_loop_topk_sources):
            model = super().provide(*args, **kwargs)
        install_loop(
            model,
            prelude=self.glm_loop_prelude,
            span=self.glm_loop_layers,
            cycles=self.glm_loop_cycles,
            hidden_size=self.hidden_size,
            window=self.glm_loop_window,
        )
        # Decided here, where the routers registered their replays: a run without routing replay needs no engine layout.
        if routing_replay_manager.enabled:
            install_routing_replay(model.decoder, streams_by_layer=engine_slots_by_layer(self.glm_loop_text_config))
        freeze_indexers(model)
        return model


def freeze_indexers(model: GPTModel) -> None:
    """With no auxiliary objective nothing trains the DSA indexers (their top-k carries no gradient): keep them out of
    DDP and weight decay, as miles' native DSA path does."""
    for name, parameter in model.named_parameters():
        if ".self_attention.core_attention.indexer." in name:
            parameter.requires_grad_(False)


def reject_unsupported_layout(provider: Any) -> None:
    """The loop replaces the decoder's forward: one pipeline stage, no MTP head, full recompute only in uniform chunks
    (the loop runs its own checkpointed segments), bf16 compute, no activation offloading, and routing replay without
    indexer replay."""
    if provider.pipeline_model_parallel_size != 1:
        raise ValueError(
            f"GLM LoopLM needs pipeline_model_parallel_size 1, got {provider.pipeline_model_parallel_size}"
        )
    if provider.mtp_num_layers:
        raise ValueError("GLM LoopLM builds no MTP head; leave --mtp-num-layers unset")
    if provider.recompute_granularity == "selective":
        # Selective recomputes core attention after the loop's cycle state is gone, so cycle 1 would rerun as plain DSA.
        raise ValueError("GLM LoopLM recomputes whole layers only; use --recompute-granularity full or none")
    if provider.recompute_granularity == "full" and provider.recompute_method != "uniform":
        raise ValueError(
            f"GLM LoopLM supports full recompute with --recompute-method uniform, got {provider.recompute_method!r}"
        )
    if provider.fp8:
        raise ValueError("GLM LoopLM's loop does not run fp8 compute")
    if provider.cpu_offloading:
        # The loop calls its layers itself, outside TransformerBlock's offload context.
        raise ValueError("GLM LoopLM's loop does not offload activations; leave --cpu-offloading-num-layers unset")
    if indexer_replay_manager.enabled:
        raise ValueError(
            "GLM LoopLM on the Megatron-Bridge path supports routing replay only; indexer replay is not supported"
        )


def dsa_topk_sources(indexer_types: list[str], *, prelude: int, span: int) -> list[int]:
    """For each layer (1-based number), the layer whose indexer top-k it uses, as the reference picks it
    (:func:`~miles_plugins.models.glm_loop.reference.topk_sources`). The loop keeps each cycle's top-k apart from the
    other regions', so a source in another region (prelude, loop, coda) is refused."""
    region_starts = (0, prelude, prelude + span)
    sources = topk_sources(indexer_types)
    for layer, source in enumerate(sources):
        if bisect.bisect_right(region_starts, source) != bisect.bisect_right(region_starts, layer):
            raise ValueError(
                f"indexer_types[{layer}] = {indexer_types[layer]!r} has no full layer before it in its region "
                "(prelude, loop, coda)"
            )
    return [source + 1 for source in sources]


def engine_slots_by_layer(config: Any) -> list[tuple[int, ...]]:
    """For each checkpoint layer, the rollout engine's effective slots that run it, in run order: the routing replay
    stream each run of its router reads."""
    # Imported here: only routing replay needs the rollout engine's layout, so runs without it need no glm_loop config
    # in the installed sglang.
    from sglang.srt.configs.glm_loop import resolve_glm_loop_layout

    layout = resolve_glm_loop_layout(config)
    return [layout.slots_of_physical(layer) for layer in range(layout.physical_layers)]


@contextlib.contextmanager
def _topk_sources(sources: list[int]):
    """Megatron's DSA decides per layer from a frequency and offset whether it reuses a top-k and whose; make that
    decision read ``sources`` while the model is built."""

    def skips(layer_number: int, skip_topk_offset: int, topk_freq: int) -> bool:
        return sources[layer_number - 1] != layer_number

    def source(layer_number: int, skip_topk_offset: int, topk_freq: int) -> int:
        return sources[layer_number - 1]

    replacements = {"is_dsa_skip_topk_layer": skips, "source_dsa_compute_layer": source}
    originals = [
        (module, name, getattr(module, name))  # config-access-exempt: saved to restore after the build
        for module in (dsa, dsa_specs)
        for name in replacements
    ]
    for module, name, _ in originals:
        setattr(module, name, replacements[name])
    try:
        yield
    finally:
        for module, name, original in originals:
            setattr(module, name, original)


def text_name(hf_name: str) -> str:
    return HF_TEXT_PREFIX + hf_name[len("model.") :] if hf_name.startswith("model.") else hf_name


def renamed(hf_param: str | dict[str, str]) -> str | dict[str, str]:
    if isinstance(hf_param, dict):
        return {key: text_name(name) for key, name in hf_param.items()}
    return text_name(hf_param)


class _TextPretrained:
    """What GLM-5's provider bridge reads of an HF pretrained model: its (flat text) config."""

    def __init__(self, config: GlmLoopTextConfig):
        self.config = config


def _text_config(hf_config: Any) -> GlmLoopTextConfig:
    """The flat text config, with no MTP layer: the loop builds none, and GLM-5's bridge would map it."""
    config = load_glm_loop_text_config(hf_config)
    config.num_nextn_predict_layers = 0
    return config


@MegatronModelBridge.register_bridge(
    source=HF_ARCHITECTURE, target=GPTModel, provider=GlmLoopProvider, model_type=GLM_LOOP_MODEL_TYPE
)
class GlmLoopBridge(GLM5Bridge):
    """GLM-5's bridge, read through the flat text config, plus the loop."""

    def provider_bridge(self, hf_pretrained: Any) -> GlmLoopProvider:
        config = _text_config(hf_pretrained.config)
        if config.loop_prelude_layers + config.loop_layers + config.loop_coda_layers != config.num_hidden_layers:
            raise ValueError("GLM LoopLM's prelude + loop + coda layers must add up to num_hidden_layers")
        failed = [reason for reason, is_unsupported in unsupported_loop_variants(config).items() if is_unsupported]
        if failed:
            raise ValueError(f"GLM LoopLM cannot build this checkpoint: {'; '.join(failed)}")
        config.index_topk_freq, config.index_skip_topk_offset = INDEX_TOPK_FREQ, INDEX_SKIP_TOPK_OFFSET
        provider = super().provider_bridge(_TextPretrained(config))
        provider.glm_loop_prelude = config.loop_prelude_layers
        provider.glm_loop_layers = config.loop_layers
        provider.glm_loop_cycles = config.loop_cycles
        provider.glm_loop_window = config.loop_swa_window
        provider.glm_loop_topk_sources = dsa_topk_sources(
            config.indexer_types, prelude=config.loop_prelude_layers, span=config.loop_layers
        )
        provider.glm_loop_text_config = config
        # The reference routes in true fp32 (operands upcast, not only the accumulation).
        router_dtype = getattr(config, "moe_router_dtype", None)  # config-access-exempt: optional checkpoint field
        if router_dtype == "float32":
            provider.moe_router_dtype, provider.moe_router_use_torch_mm = "fp32", True
        provider.dsa_indexer_weights_proj_output_dtype = INDEXER_WEIGHTS_DTYPE
        # As the reference and the rollout engine: the indexer's key LayerNorm in fp32, and no auxiliary indexer
        # objective (GLM-5's bridge trains the indexer on one); provide() freezes the indexer.
        provider.dsa_indexer_k_norm_fp32 = True
        provider.dsa_indexer_loss_coeff = 0.0
        return provider

    def mapping_registry(self) -> MegatronMappingRegistry:
        with self._reading_text_config():
            mappings = list(super().mapping_registry().mappings)
            cycles = self.hf_config.loop_cycles
        for mapping in mappings:
            mapping.hf_param = renamed(mapping.hf_param)
        gates = [
            ReplicatedMapping(f"loop_gates.{cycle}.{leaf}", f"{damp_gate_module_name(cycle)}.{leaf}")
            for cycle in range(cycles)
            for leaf in ("weight", "bias")
        ]
        return MegatronMappingRegistry(*mappings, *gates)

    @contextlib.contextmanager
    def _reading_text_config(self):
        """GLM-5's mapping registry reads ``self.hf_config``; let it read the flat text config."""
        original = self.hf_config
        self.hf_config = _text_config(original)
        try:
            yield
        finally:
            self.hf_config = original
