from dataclasses import dataclass

from torchtitan.models.deepseek_v3 import DeepSeekV3Model
from torchtitan.models.deepseek_v3.state_dict_adapter import DeepSeekV3StateDictAdapter

_INDEXER_TENSORS = ("wq_b.weight", "wk.weight", "k_norm.weight", "k_norm.bias", "weights_proj.weight")


class GlmMoeDsaStateDictAdapter(DeepSeekV3StateDictAdapter):
    """DeepSeek-V3's HF names plus the indexer's, which only computing layers carry."""

    def __init__(self, model_config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self.from_hf_map.update(
            {
                f"model.layers.{{}}.self_attn.indexer.{name}": f"layers.{{}}.attention.indexer.{name}"
                for name in _INDEXER_TENSORS
            }
        )


class GlmMoeDsaModel(DeepSeekV3Model):
    state_dict_adapter_cls = GlmMoeDsaStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV3Model.Config):
        pass
