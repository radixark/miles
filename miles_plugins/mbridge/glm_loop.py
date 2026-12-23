from mbridge.core import register_model

from miles.backends.megatron_utils.megatron_to_hf.glm_loop import (
    damp_gate_checkpoint_name,
    nest_text_model_name,
    resolve_loop_layout,
    to_physical_layer_name,
)
from miles.utils.hf_utils.config import register_hf_config_aliases
from miles_plugins.mbridge.deepseek_v32 import GlmMoeDsaBridge

# AutoBridge resolves the checkpoint's config class through transformers.
register_hf_config_aliases()


@register_model("glm_loop")
class GlmLoopBridge(GlmMoeDsaBridge):
    """GLM-5's tensors under the checkpoint's physical layer numbers, plus the loop's damp gates."""

    def __init__(self, hf_config, *args, **kwargs):
        # The text config carries the fields the GLM-5 bridge reads, such as indexer_rope_interleave.
        super().__init__(hf_config.text_config, *args, **kwargs)
        self._loop_layout = resolve_loop_layout(self.hf_config)

    def _weight_name_mapping_mcore_to_hf(self, mcore_weights_name: str) -> list[str]:
        gate_name = damp_gate_checkpoint_name(mcore_weights_name)
        if gate_name is not None:
            return [gate_name]
        names = super()._weight_name_mapping_mcore_to_hf(to_physical_layer_name(mcore_weights_name, self._loop_layout))
        return [nest_text_model_name(name) for name in names]
