"""Bridge for Qwen3.8-Next (HF ``Qwen4ExpForConditionalGeneration``).

Qwen3.5 plus two hyper-connections per layer, a model-level HC mixer, one PLE layer
and a QSA indexer on the full-attention layers. The checkpoint has no block or final
layernorms (each ``hc_norm`` is the pre-block norm), so the inherited entries are popped.
"""

import torch
from mbridge.core import register_model

from miles_plugins.mbridge.qwen3_5 import Qwen3_5Bridge


@register_model(["qwen3.8_next", "qwen3_8_next", "qwen4_exp", "qwen4_moe"])
class Qwen38NextBridge(Qwen3_5Bridge):
    """Weight mapping + Megatron config for Qwen3.8-Next."""

    # Qwen3.8-Next still runs the replicated GDN, which holds q/k/v and the conv in HF's own
    # layout rather than the head-sharded layer's group-major rows
    _GDN_GROUP_MAJOR = ()

    _DIRECT_MAPPING = Qwen3_5Bridge._DIRECT_MAPPING.copy()

    # no final norm in the checkpoint: the final mixer's hc_norm is the final norm
    _DIRECT_MAPPING.pop("decoder.final_layernorm.weight", None)

    _DIRECT_MAPPING.update(
        {
            "decoder.hc_head_contraction.hc_norm_weight": "model.language_model.hyper_connection_mixer.hc_norm.weight",
            "decoder.hc_head_contraction.input_mix_weight_down": "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            "decoder.hc_head_contraction.input_mix_weight_up": "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        }
    )

    _ATTENTION_MAPPING = Qwen3_5Bridge._ATTENTION_MAPPING.copy()

    # the spec drops the fused pre-attention norm, so nothing fills layer_norm_weight
    _ATTENTION_MAPPING.pop("self_attention.linear_qkv.layer_norm_weight", None)
    _ATTENTION_MAPPING.pop("self_attention.input_layernorm.weight", None)

    _ATTENTION_MAPPING.update(
        {
            "self_attention.indexer.index_qk_proj.weight": [
                "model.language_model.layers.{layer_number}.self_attn.indexer.index_qk_proj.weight"
            ],
            # plain nn.Parameters on the mcore side; HF wraps each in a submodule
            "self_attention.indexer.q_layernorm": [
                "model.language_model.layers.{layer_number}.self_attn.indexer.q_layernorm.weight"
            ],
            "self_attention.indexer.k_layernorm": [
                "model.language_model.layers.{layer_number}.self_attn.indexer.k_layernorm.weight"
            ],
        }
    )

    _MLP_MAPPING = Qwen3_5Bridge._MLP_MAPPING.copy()

    _MLP_MAPPING.pop("mlp.linear_fc1.layer_norm_weight", None)
    _MLP_MAPPING.pop("pre_mlp_layernorm", None)

    # mcore's self_attention_hyper_connection slot is attn_hyper_connection in HF
    _OTHER_MAPPING = {
        "self_attention_hyper_connection.hc_norm_weight": [
            "model.language_model.layers.{layer_number}.attn_hyper_connection.hc_norm.weight"
        ],
        "self_attention_hyper_connection.input_mix_weight_down": [
            "model.language_model.layers.{layer_number}.attn_hyper_connection.input_mix_weight_down.weight"
        ],
        "self_attention_hyper_connection.input_mix_weight_up": [
            "model.language_model.layers.{layer_number}.attn_hyper_connection.input_mix_weight_up.weight"
        ],
        "self_attention_hyper_connection.block_inject_weight": [
            "model.language_model.layers.{layer_number}.attn_hyper_connection.block_inject_weight.weight"
        ],
        "mlp_hyper_connection.hc_norm_weight": [
            "model.language_model.layers.{layer_number}.mlp_hyper_connection.hc_norm.weight"
        ],
        "mlp_hyper_connection.input_mix_weight_down": [
            "model.language_model.layers.{layer_number}.mlp_hyper_connection.input_mix_weight_down.weight"
        ],
        "mlp_hyper_connection.input_mix_weight_up": [
            "model.language_model.layers.{layer_number}.mlp_hyper_connection.input_mix_weight_up.weight"
        ],
        "mlp_hyper_connection.block_inject_weight": [
            "model.language_model.layers.{layer_number}.mlp_hyper_connection.block_inject_weight.weight"
        ],
        "self_attention_hyper_connection.ple.key_proj.weight": [
            "model.language_model.layers.{layer_number}.ple.key_proj.weight"
        ],
        "self_attention_hyper_connection.ple.value_proj.weight": [
            "model.language_model.layers.{layer_number}.ple.value_proj.weight"
        ],
        "self_attention_hyper_connection.ple.conv1d_weight": [
            "model.language_model.layers.{layer_number}.ple.conv1d.weight"
        ],
        "self_attention_hyper_connection.ple.norm_conv": [
            "model.language_model.layers.{layer_number}.ple.norm_conv.weight"
        ],
        "self_attention_hyper_connection.ple.norm_key": [
            "model.language_model.layers.{layer_number}.ple.norm_key.weight"
        ],
        "self_attention_hyper_connection.ple.norm_query": [
            "model.language_model.layers.{layer_number}.ple.norm_query.weight"
        ],
        # the n-gram table and its hash metadata are read from the HF safetensors on
        # first use, so they never enter the torch_dist checkpoint
    }

    _MTP_DIRECT_MAPPING = {
        "enorm.weight": "mtp.pre_fc_norm_embedding.weight",
        "hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
        "e_proj.weight": "mtp.fc_embedding.weight",
        "h_proj.weight": "mtp.fc_hidden.weight",
        "hc_head_contraction.hc_norm_weight": "mtp.hyper_connection_mixer.hc_norm.weight",
        "hc_head_contraction.input_mix_weight_down": "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "hc_head_contraction.input_mix_weight_up": "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    }

    _MTP_OTHER_MAPPING = {
        k: [t.replace("model.language_model.layers.", "mtp.layers.") for t in v]
        for k, v in _OTHER_MAPPING.items()
        if not k.startswith("self_attention_hyper_connection.ple.")
    } | {
        k: [t.replace("model.language_model.layers.", "mtp.layers.") for t in v]
        for k, v in _ATTENTION_MAPPING.items()
        if k.startswith("self_attention.indexer.")
    }

    # vision tower: resolved only for parameters the model creates, so text-only runs skip it
    _VISION_DIRECT_MAPPING = {
        "vision_model.patch_embed.proj.weight": "model.visual.patch_embed.proj.weight",
        "vision_model.patch_embed.proj.bias": "model.visual.patch_embed.proj.bias",
        "vision_model.pos_embed.weight": "model.visual.pos_embed.weight",
        "vision_model.merger.linear_fc1.weight": "model.visual.merger.linear_fc1.weight",
        "vision_model.merger.linear_fc1.bias": "model.visual.merger.linear_fc1.bias",
        "vision_model.merger.linear_fc2.weight": "model.visual.merger.linear_fc2.weight",
        "vision_model.merger.linear_fc2.bias": "model.visual.merger.linear_fc2.bias",
        "vision_model.merger.norm.weight": "model.visual.merger.norm.weight",
        "vision_model.merger.norm.bias": "model.visual.merger.norm.bias",
    }

    _VISION_LAYER_MAPPING = {
        "attn.qkv.weight": ["model.visual.blocks.{layer_number}.attn.qkv.weight"],
        "attn.qkv.bias": ["model.visual.blocks.{layer_number}.attn.qkv.bias"],
        "attn.proj.weight": ["model.visual.blocks.{layer_number}.attn.proj.weight"],
        "attn.proj.bias": ["model.visual.blocks.{layer_number}.attn.proj.bias"],
        "mlp.linear_fc1.weight": ["model.visual.blocks.{layer_number}.mlp.linear_fc1.weight"],
        "mlp.linear_fc1.bias": ["model.visual.blocks.{layer_number}.mlp.linear_fc1.bias"],
        "mlp.linear_fc2.weight": ["model.visual.blocks.{layer_number}.mlp.linear_fc2.weight"],
        "mlp.linear_fc2.bias": ["model.visual.blocks.{layer_number}.mlp.linear_fc2.bias"],
        "norm1.weight": ["model.visual.blocks.{layer_number}.norm1.weight"],
        "norm1.bias": ["model.visual.blocks.{layer_number}.norm1.bias"],
        "norm2.weight": ["model.visual.blocks.{layer_number}.norm2.weight"],
        "norm2.bias": ["model.visual.blocks.{layer_number}.norm2.bias"],
    }

    def _weight_name_mapping_vision(self, mcore_weights_name: str) -> list[str]:
        """``vision_model.*`` -> ``model.visual.*``."""
        if mcore_weights_name in self._VISION_DIRECT_MAPPING:
            return [self._VISION_DIRECT_MAPPING[mcore_weights_name]]

        prefix = "vision_model.blocks."
        if mcore_weights_name.startswith(prefix):
            rest = mcore_weights_name[len(prefix) :]
            layer_number, _, tail = rest.partition(".")
            if tail in self._VISION_LAYER_MAPPING:
                return [t.format(layer_number=int(layer_number)) for t in self._VISION_LAYER_MAPPING[tail]]

        raise NotImplementedError(f"Unsupported vision parameter name: {mcore_weights_name}")

    def _ple_layer_ids(self) -> list[int]:
        """0-based decoder layer indices carrying PLE; the native config keeps ``ple_layer_ids`` sorted and 1-based."""
        return [i - 1 for i in self._get_text_config().ple_layer_ids]

    def _ngram_rows_per_shard(self) -> int | None:
        """Height of one n-gram shard, read from the checkpoint; None when the index is unavailable."""
        layer_ids = self._ple_layer_ids()
        if not layer_ids:
            return None
        key = f"model.language_model.layers.{layer_ids[0]}.ple.ple_embedding.ngram_embedding.shard_0.weight"
        try:
            shape = self.safetensor_io.get_tensor_shape(key)
        except Exception:
            return None
        return int(shape[0]) if shape else None

    def _weight_name_mapping_other(self, mcore_weights_name: str) -> list[str]:
        """HC / indexer / PLE names."""
        layer_number = None
        name = mcore_weights_name
        # a bare TransformerBlock has no "decoder." prefix; the remaining keys are unambiguous
        if name.startswith("decoder."):
            name = name[len("decoder.") :]
        if name.startswith("layers."):
            parts = name.split(".")
            layer_number = int(parts[1])
            name = ".".join(parts[2:])

        if name in self._OTHER_MAPPING:
            if layer_number is None:
                raise NotImplementedError(f"{mcore_weights_name} needs a layer index")
            return [t.format(layer_number=layer_number) for t in self._OTHER_MAPPING[name]]

        raise NotImplementedError(f"Unsupported parameter name: {mcore_weights_name}")

    def _weight_name_mapping_mtp(self, mcore_weights_name: str) -> list[str]:
        """Map Qwen3.8-Next ``mtp.layers.{idx}.*`` parameters to HF ``mtp.*`` keys."""
        if not mcore_weights_name.startswith("mtp.layers."):
            raise NotImplementedError(f"Unsupported MTP parameter name: {mcore_weights_name}")
        parts = mcore_weights_name.split(".")
        layer_idx = int(parts[2])
        rest = ".".join(parts[3:])
        if rest in self._MTP_DIRECT_MAPPING:
            return [self._MTP_DIRECT_MAPPING[rest]]
        for inner in ("mtp_model_layer.", "transformer_layer."):
            if rest.startswith(inner):
                sub = rest[len(inner) :]
                if sub in self._MTP_OTHER_MAPPING:
                    return [t.format(layer_number=layer_idx) for t in self._MTP_OTHER_MAPPING[sub]]
                return super()._convert_mtp_param(mcore_weights_name)
        raise NotImplementedError(f"Unsupported MTP parameter name: {mcore_weights_name}")

    def _weight_name_mapping_mcore_to_hf(self, mcore_weights_name: str) -> list[str]:
        if mcore_weights_name.startswith("vision_model."):
            return self._weight_name_mapping_vision(mcore_weights_name)
        if mcore_weights_name.startswith("mtp."):
            return self._weight_name_mapping_mtp(mcore_weights_name)
        try:
            return super()._weight_name_mapping_mcore_to_hf(mcore_weights_name)
        except NotImplementedError:
            return self._weight_name_mapping_other(mcore_weights_name)

    def _get_gptmodel_args(self) -> dict:
        """Override to build the Qwen3.8-Next MTP block spec instead of the stock GPT spec."""
        ret = super(Qwen3_5Bridge, self)._get_gptmodel_args()
        text_config = self._get_text_config()
        mtp_num_layers = getattr(
            self.config, "mtp_num_layers", None
        )  # config-access-exempt: Megatron TransformerConfig sets mtp_num_layers only when enabled
        if mtp_num_layers is None:
            mtp_num_layers = getattr(
                text_config, "mtp_num_hidden_layers", None
            )  # config-access-exempt: only MTP checkpoints declare mtp_num_hidden_layers
        if mtp_num_layers:
            from miles_plugins.models.qwen3_8_next.mtp import get_qwen3_8_next_mtp_block_spec

            transformer_layer_spec = getattr(
                self, "_last_transformer_layer_spec", None
            )  # config-access-exempt: the layer spec is cached after its first construction
            if transformer_layer_spec is None:
                transformer_layer_spec = self._get_transformer_layer_spec()
            ret["mtp_block_spec"] = get_qwen3_8_next_mtp_block_spec(self.config, transformer_layer_spec)
        return ret

    # every per-expert mcore param slices the same fused HF tensor, so one upload serves
    # a layer's experts; two entries because the loop alternates gate_up and down
    _GPU_CACHE_SIZE = 2

    def _weight_to_mcore_format(self, mcore_weights_name: str, hf_weights: list[torch.Tensor]):
        """Slice on the device, reusing one upload across a layer's experts."""
        if not torch.cuda.is_available():
            return super()._weight_to_mcore_format(mcore_weights_name, hf_weights)

        cache = getattr(
            self, "_gpu_weight_cache", None
        )  # config-access-exempt: the GPU weight cache is created lazily
        if cache is None:
            cache = self._gpu_weight_cache = {}

        moved = []
        for w in hf_weights:
            # data_ptr is stable for repeated reads of one tensor from the same mmap
            key = (w.data_ptr(), tuple(w.shape), w.dtype)
            hit = cache.get(key)
            if hit is None:
                if len(cache) >= self._GPU_CACHE_SIZE:
                    cache.pop(next(iter(cache)))
                hit = w.to(torch.cuda.current_device(), non_blocking=False)
                cache[key] = hit
            moved.append(hit)
        return super()._weight_to_mcore_format(mcore_weights_name, moved)

    def load_weights(self, model, *args, **kwargs):
        """Memoise ``state_dict()`` for the load, then drop the device cache.

        mbridge calls ``state_dict()`` once per parameter, which is quadratic with
        per-expert params. Caching is safe because the load only writes into existing
        tensors in place.
        """
        chunks = model if isinstance(model, (list, tuple)) else [model]
        originals = []
        for chunk in chunks:
            cached = chunk.state_dict()
            originals.append((chunk, chunk.state_dict))
            chunk.state_dict = lambda *a, _c=cached, **k: _c
        try:
            return super().load_weights(model, *args, **kwargs)
        finally:
            for chunk, orig in originals:
                try:
                    del chunk.state_dict
                except AttributeError:
                    chunk.state_dict = orig
            self._gpu_weight_cache = {}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _build_config(self):
        text_config = self._get_text_config()
        config = super()._build_config()

        config.enable_hyper_connections = True
        config.num_residual_streams = text_config.hc_count
        config.mhc_num_residual_streams = text_config.hc_count
        config.qwen3_8_next_hc_lowrank = text_config.hc_lowrank

        config.qwen3_8_next_ple_layer_ids = self._ple_layer_ids()
        config.qwen3_8_next_ple_embed_dim = text_config.ple_embed_dim
        config.qwen3_8_next_ngram_size = text_config.ngram_size
        config.qwen3_8_next_heads_per_ngram = text_config.heads_per_ngram
        config.qwen3_8_next_ngram_vocab_size_base = text_config.ngram_vocab_size_base
        config.qwen3_8_next_split_ngram_parts = text_config.split_ngram_parts
        config.qwen3_8_next_ple_conv_kernel_size = text_config.ple_conv_kernel_size
        # the n-gram hash resets at EOS so n-grams never straddle a document
        config.qwen3_8_next_eos_token_id = text_config.eos_token_id
        # the checkpoint pads the last shard, so the height is not a ceil over the config
        config.qwen3_8_next_ngram_rows_per_shard = self._ngram_rows_per_shard()

        config.qwen3_8_next_indexer_budget = text_config.indexer_budget
        config.qwen3_8_next_indexer_compress_ratio = text_config.indexer_compress_ratio
        config.qwen3_8_next_indexer_n_heads = text_config.indexer_n_heads
        config.qwen3_8_next_indexer_head_dim = text_config.indexer_head_dim
        config.qwen3_8_next_indexer_kv_heads = text_config.indexer_kv_heads

        config.qwen3_8_next_no_block_layernorms = True
        config.qwen3_8_next_kv_fp4_quant = self.hf_config.model_type == "qwen4_moe"

        return config
