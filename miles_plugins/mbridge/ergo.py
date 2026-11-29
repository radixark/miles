"""HF -> Megatron loading of the Ergo export (no `model.` prefix, experts stacked [experts, in, out])."""

import json
import os

import torch
from megatron.core.activations import squared_relu
from safetensors import safe_open

from mbridge.core import LLMBridge, register_model
from mbridge.core.safetensor_io import SafeTensorIO
from miles_plugins.models.ergo import weight_mapping

_VOCAB_PADDED_NAMES = ("embedding.word_embeddings.weight", "output_layer.weight")


class _ErgoSafeTensorIO(SafeTensorIO):
    """The export indexes its one-tensor shards in ergo_export_manifest.json rather than
    model.safetensors.index.json, and a slab name `<stack>[first:end]` reads only those experts."""

    def __init__(self, hf_dir: str) -> None:
        super().__init__(hf_dir)
        with open(os.path.join(hf_dir, "ergo_export_manifest.json")) as f:
            self.index = {shard["tensor"]: shard["shard"] for shard in json.load(f)["shards"]}

    def load_some_hf_weight(self, hf_weight_names: list[str]) -> dict[str, torch.Tensor]:
        weights = {}
        for name in hf_weight_names:
            stack, slab = weight_mapping.split_slab_name(name)
            with safe_open(os.path.join(self.hf_dir, self.index[stack]), framework="pt", device="cpu") as f:
                weights[name] = f.get_tensor(stack) if slab is None else f.get_slice(stack)[slab]
        return weights


@register_model("ergo")
class ErgoBridge(LLMBridge):
    _CONFIG_MAPPING = {**LLMBridge._CONFIG_MAPPING, "attention_dropout": ("attention_dropout", 0.0)}

    def _build_config(self):
        hf_config = self.hf_config
        # only what loading reads: the EP expert offsets and the ungated linear_fc1 TP split
        return self._build_base_config(
            activation_func=squared_relu,
            gated_linear_unit=False,
            ffn_hidden_size=hf_config.first_dense_intermediate_size,
            num_moe_experts=hf_config.num_experts,
            moe_ffn_hidden_size=hf_config.moe_intermediate_size,
            moe_shared_expert_intermediate_size=hf_config.shared_intermediate_size,
            moe_router_topk=hf_config.num_experts_per_tok,
        )

    def _get_safetensor_io(self, weights_path: str):
        return _ErgoSafeTensorIO(self._get_actual_hf_path(weights_path))

    def _weight_name_mapping_mcore_to_hf(self, mcore_weights_name: str) -> list[str]:
        return [weight_mapping.hf_name(mcore_weights_name)]

    def _weight_to_mcore_format(self, mcore_weights_name: str, hf_weights: list[torch.Tensor]) -> torch.Tensor:
        if mcore_weights_name in _VOCAB_PADDED_NAMES:
            return super()._weight_to_mcore_format(mcore_weights_name, hf_weights)
        # the load casts to the param dtype, so the fp32 norms stay fp32 and the router rounds to bf16 as in sglang
        (hf_weight,) = hf_weights
        hf_config = self.hf_config
        shapes = weight_mapping.ErgoShapes(
            num_attention_heads=hf_config.num_attention_heads,
            num_query_groups=hf_config.num_key_value_heads,
            head_dim=hf_config.head_dim,
            hidden_size=hf_config.hidden_size,
        )
        return weight_mapping.to_megatron(mcore_weights_name, hf_weight, shapes)
