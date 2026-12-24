"""GLM LoopLM's text config, flattened for GLM-5's Megatron-Bridge bridge.

The checkpoint's ``config.json`` nests the decoder under ``text_config``. GLM-5's bridge reads the decoder fields
(``num_hidden_layers``, ``index_topk``, ...) from the top level of a ``GlmMoeDsaConfig``, so
:class:`GlmLoopTextConfig` flattens ``text_config`` onto one, with the loop fields and the vision config kept as plain
attributes.

The bridge always rebuilds this flat config from the checkpoint's raw ``config.json``
(:func:`load_glm_loop_text_config`) instead of reading the config ``AutoConfig`` returned, because the rollout engine
registers its own ``glm_loop`` config class, which reshapes per-layer fields for its effective loop slots.
"""

from __future__ import annotations

import copy
from typing import Any

from transformers import AutoConfig, PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

from miles.utils.hf_utils.config import register_hf_config_aliases

GLM_LOOP_MODEL_TYPE = "glm_loop"
LOOP_KEYS = ("loop_prelude_layers", "loop_layers", "loop_cycles", "loop_coda_layers", "loop_swa_window")
# text_config keys GlmMoeDsaConfig does not take, or that the top level owns.
_DROPPED_TEXT_KEYS = ("model_type", "architectures", "transformers_version", "layer_types")


class GlmLoopTextConfig(GlmMoeDsaConfig):
    model_type = GLM_LOOP_MODEL_TYPE

    def __init__(self, text_config: dict | None = None, vision_config: dict | None = None, **kwargs: Any):
        text = dict(text_config or {})
        loop = {key: text.pop(key) for key in LOOP_KEYS if key in text}
        for key in _DROPPED_TEXT_KEYS:
            text.pop(key, None)
        # Text only: equal t/h/w positions make mrope plain 1-D rope.
        rope = dict(text.get("rope_parameters") or {})
        rope.pop("mrope_section", None)
        if rope:
            text["rope_parameters"] = rope
        super().__init__(**{**text, **kwargs})
        self.vision_config = vision_config
        for key, value in loop.items():
            setattr(self, key, value)


def load_glm_loop_text_config(hf_config: PretrainedConfig) -> GlmLoopTextConfig:
    """A new flat text config of the checkpoint ``hf_config`` was loaded from (its raw ``config.json``)."""
    if isinstance(hf_config, GlmLoopTextConfig):
        return copy.deepcopy(hf_config)
    path = getattr(hf_config, "_name_or_path", None)  # config-access-exempt: set only by from_pretrained
    raw = PretrainedConfig.get_config_dict(path)[0] if path else hf_config.to_dict()
    return GlmLoopTextConfig(**raw)


def register_glm_loop_config() -> None:
    """Lets ``AutoConfig`` load a glm_loop checkpoint when the rollout engine provides no config class for it.
    Idempotent; the rollout engine's class is registered first and kept."""
    register_hf_config_aliases()
    if GLM_LOOP_MODEL_TYPE not in CONFIG_MAPPING:
        AutoConfig.register(GLM_LOOP_MODEL_TYPE, GlmLoopTextConfig)
