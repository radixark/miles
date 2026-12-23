"""Megatron -> HF weight names for GLM LoopLM, the inverse of `miles_plugins/mbridge/glm_loop.py`.

Megatron numbers its layers by effective slot (the loop layers run once per cycle); the checkpoint,
and the rollout engine's weight update, number them by physical layer. The later-cycle slots own no
parameters, so every Megatron parameter belongs to exactly one physical layer. Inside a layer the
tensors are GLM-5's.
"""

import functools
import re

from miles.utils.hf_utils.config import load_hf_config
from miles_plugins.models.glm_loop.reference import damp_gate_module_name

from .deepseekv3 import convert_deepseekv3_to_hf

_LAYER_PATTERN = re.compile(r"^((?:module\.module\.)?decoder\.layers\.)(\d+)\.(.+)$")
_DAMP_GATE_PATTERN = re.compile(r"^loop_damp_gates\.(\d+)\.(weight|bias)$")


def resolve_loop_layout(hf_config):
    """The effective-slot layout, which the rollout engine's config module owns."""
    # Imported here: every model's weight conversion loads this module, also where the engine
    # checkout does not ship this model.
    from sglang.srt.configs.glm_loop import resolve_glm_loop_layout

    return resolve_glm_loop_layout(hf_config)


@functools.cache
def _checkpoint_loop_layout(hf_checkpoint: str):
    return resolve_loop_layout(load_hf_config(hf_checkpoint))


def damp_gate_checkpoint_name(megatron_name: str) -> str | None:
    """The checkpoint name of a damp gate parameter, or None for any other parameter."""
    layer = _LAYER_PATTERN.match(megatron_name)
    gate = layer and _DAMP_GATE_PATTERN.match(layer.group(3))
    return f"{damp_gate_module_name(int(gate.group(1)))}.{gate.group(2)}" if gate else None


def to_physical_layer_name(megatron_name: str, layout) -> str:
    """Renumber a decoder-layer parameter name from its effective slot to its physical layer."""
    layer = _LAYER_PATTERN.match(megatron_name)
    if layer is None:
        return megatron_name
    prefix, slot, rest = layer.groups()
    return f"{prefix}{layout.effective_to_physical[int(slot)]}.{rest}"


def nest_text_model_name(glm5_name: str) -> str:
    """The checkpoint keeps the text model, which GLM-5's names put under ``model.``, under ``model.language_model.``."""
    if glm5_name.startswith("model.") and not glm5_name.startswith("model.language_model."):
        return "model.language_model." + glm5_name.removeprefix("model.")
    return glm5_name


def convert_glm_loop_to_hf(args, name, param):
    gate_name = damp_gate_checkpoint_name(name)
    if gate_name is not None:
        return [(gate_name, param)]
    layout = _checkpoint_loop_layout(args.hf_checkpoint)
    converted = convert_deepseekv3_to_hf(args.backend, to_physical_layer_name(name, layout), param)
    return [(nest_text_model_name(hf_name), tensor) for hf_name, tensor in converted]
