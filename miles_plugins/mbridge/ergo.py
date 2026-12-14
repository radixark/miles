"""HF -> Megatron loading of the Ergo checkpoint (BF16 `[experts, in, out]` or packed MXFP4 `[experts, out, in/2]`)."""

import json
import os
from collections import defaultdict

import torch
from megatron.core.activations import squared_relu
from safetensors import safe_open

from mbridge.core import LLMBridge, register_model
from mbridge.core.safetensor_io import SafeTensorIO
from miles.utils.mxfp4 import MXFP4_GROUP_SIZE, dequantize_mxfp4
from miles_plugins.models.ergo import weight_mapping

_VOCAB_PADDED_NAMES = ("embedding.word_embeddings.weight", "output_layer.weight")


class _ErgoSafeTensorIO(SafeTensorIO):
    """Reads either layout of the Ergo checkpoint: the HF release (model.safetensors.index.json, whole expert
    stacks) or the raw export (ergo_export_manifest.json, each expert stack stored as slabs `<stack>[first:end]`).
    A requested slab is read from the stored tensor that holds it, without the rest of that tensor."""

    def __init__(self, hf_dir: str) -> None:
        super().__init__(hf_dir)
        self.index = {}
        # stack -> [(first, end, stored name, shard)]; end None: the whole stack is stored as one tensor
        self.slabs = defaultdict(list)
        manifest = os.path.join(hf_dir, "ergo_export_manifest.json")
        if not os.path.exists(manifest):
            with open(os.path.join(hf_dir, "model.safetensors.index.json")) as f:
                weight_map = json.load(f)["weight_map"]
            for name, shard in weight_map.items():
                self.index[name] = shard
                self.slabs[name].append((0, None, name, shard))
            return
        with open(manifest) as f:
            shards = json.load(f)["shards"]
        for shard in shards:
            stack, slab = weight_mapping.split_slab_name(shard["tensor"])
            if slab is None:
                self.index[stack] = shard["shard"]
            else:
                self.slabs[stack].append((slab.start, slab.stop, shard["tensor"], shard["shard"]))

    def _read_slab(self, stack: str, slab: slice) -> torch.Tensor:
        (first, end, stored_name, shard), *rest = [
            (first, end, stored_name, shard)
            for first, end, stored_name, shard in self.slabs[stack]
            if first <= slab.start and (end is None or slab.stop <= end)
        ]
        assert not rest, f"{stack}[{slab.start}:{slab.stop}] lies in more than one stored slab"
        with safe_open(os.path.join(self.hf_dir, shard), framework="pt", device="cpu") as f:
            stored = f.get_slice(stored_name)
            if end is None:
                assert (
                    slab.stop <= stored.get_shape()[0]
                ), f"{stack}[{slab.start}:{slab.stop}] exceeds {stored_name} {stored.get_shape()}"
            return stored[slab.start - first : slab.stop - first]

    def load_some_hf_weight(self, hf_weight_names: list[str]) -> dict[str, torch.Tensor]:
        weights = {}
        for name in hf_weight_names:
            stack, slab = weight_mapping.split_slab_name(name)
            if slab is None:
                with safe_open(os.path.join(self.hf_dir, self.index[name]), framework="pt", device="cpu") as f:
                    weights[name] = f.get_tensor(name)
                continue
            local = self._read_slab(stack, slab)
            if local.dtype == torch.uint8:
                # The MXFP4 release packs [expert, out, in/2]. The bridge consumes [expert, in, out].
                scales = self._read_slab(stack + "_scale", slab)
                local = dequantize_mxfp4(local, scales, MXFP4_GROUP_SIZE).transpose(1, 2)
            weights[name] = local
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
        # the load casts to the param dtype, so the fp32 embedding and norms stay fp32 (mbridge's own vocab
        # padding would round them to bf16 first)
        (hf_weight,) = hf_weights
        if mcore_weights_name in _VOCAB_PADDED_NAMES:
            assert hf_weight.shape[0] == self.vocab_size
            return torch.cat(
                [hf_weight, hf_weight.new_zeros(self.padded_vocab_size - self.vocab_size, hf_weight.shape[1])]
            )
        hf_config = self.hf_config
        shapes = weight_mapping.ErgoShapes(
            num_attention_heads=hf_config.num_attention_heads,
            num_query_groups=hf_config.num_key_value_heads,
            head_dim=hf_config.head_dim,
            hidden_size=hf_config.hidden_size,
        )
        return weight_mapping.to_megatron(mcore_weights_name, hf_weight, shapes)
