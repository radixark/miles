"""Serve the full Muse Spark text policy and the four-layer Miles CI policy."""

import json
import re
from dataclasses import dataclass, fields
from pathlib import Path

from torchtitan.models import muse_spark
from torchtitan.models.common.moe import MoE
from torchtitan.models.muse_spark.moe import MuseSparkMoE
from torchtitan.models.muse_spark.state_dict_adapter import MuseSparkStateDictAdapter

from miles.backends.torchtitan_utils.allgather_token_dispatcher import AllGatherTokenDispatcher

_DEPTHS = {"Muse-Spark-Open-last4-partial": 4, "Muse-Spark-Open-816B-A42B": 62}


class SparkAdapter(MuseSparkStateDictAdapter):
    def _validate_checkpoint_index(self):
        if self.hf_assets_path is None:
            return super()._validate_checkpoint_index()
        path = Path(self.hf_assets_path) / "model.safetensors.index.json"
        if not path.is_file():
            return super()._validate_checkpoint_index()
        weights = json.loads(path.read_text())["weight_map"]
        mapped, _, _ = self._validate_checkpoint_key_set(set(weights))
        indices = {}
        for key in mapped:
            match = re.fullmatch(r"model-(\d+)(?:-of-\d+)?\.safetensors", weights[key])
            if match is None:
                raise ValueError(f"Invalid Muse Spark shard for {key}")
            indices[key] = int(match[1])
        self.fqn_to_index_mapping = indices

    def _build_native_keys_by_pipeline_component(self):
        # The weight iterator sends dense weights, packed gate/up, and down in separate calls.
        groups = super()._build_native_keys_by_pipeline_component()
        experts = {}
        for keys in groups.values():
            for key in tuple(keys):
                if key.endswith((".w1_EFD", ".w3_EFD", ".w2.weight")) and ".routed_experts." in key:
                    projection = "down" if key.endswith(".w2.weight") else "gate_up"
                    experts.setdefault(key.split(".routed_experts.")[0] + "." + projection, set()).add(key)
                    keys.remove(key)
        return {**groups, **experts}


class SparkMoE(MuseSparkMoE):
    @dataclass(kw_only=True, slots=True)
    class Config(MuseSparkMoE.Config):
        def __post_init__(self):
            if isinstance(self.routed_experts.token_dispatcher, AllGatherTokenDispatcher.Config):
                MoE.Config.__post_init__(self)
            else:
                MuseSparkMoE.Config.__post_init__(self)


class SparkPolicy(muse_spark.MuseSparkModel):
    state_dict_adapter_cls = SparkAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(muse_spark.MuseSparkModel.Config):
        pass


def build_model_config(flavor, *, parallelism, seq_len, attn_backend, hf_config):
    kwargs = dict(parallelism=parallelism, seq_len=seq_len, attn_backend=attn_backend)
    if flavor not in _DEPTHS:
        return muse_spark.build_model_config(flavor, **kwargs)
    text = hf_config.get_text_config()
    depth = _DEPTHS[flavor]
    base = muse_spark.build_model_config("816B-A42B", **kwargs)
    layers = base.layers[-depth:]
    attention = [layer.attention for layer in layers]
    if (
        text.num_hidden_layers != depth
        or text.layer_types != ["full_attention" if a.window_size is None else "sliding_attention" for a in attention]
        or text.layer_rope_theta != [a.rope.theta if a.rope else 0 for a in attention]
        or text.mlp_layer_types != ["sparse"] * depth
    ):
        raise ValueError(f"Unexpected layer layout for {flavor}")
    if (text.hidden_size, text.num_local_experts, text.num_experts_per_tok) != (8192, 256, 8):
        raise ValueError(f"Unexpected Muse Spark dimensions for {flavor}")
    geometry = (text.num_attention_heads, text.num_key_value_heads, text.head_dim, text.qk_scale_factor)
    for a in attention:
        if geometry != (a.n_heads, a.n_kv_heads, a.head_dim, a.scale_query_by) or a.window_size not in (
            None,
            text.sliding_window,
        ):
            raise ValueError(f"Unexpected Muse Spark attention for {flavor}")
    values = {
        f.name: getattr(base, f.name) for f in fields(base) if f.init
    }  # config-access-exempt: Copy init fields from the native decoder dataclass.
    values["layers"] = layers
    for layer in layers:
        moe = layer.feed_forward
        layer.feed_forward = SparkMoE.Config(
            **{f.name: getattr(moe, f.name) for f in fields(moe) if f.init}
        )  # config-access-exempt: Copy init fields from the native MoE dataclass.
    for key in SparkPolicy.pipeline_first_stage_module_fqns:
        values[key] = None
    return SparkPolicy.Config(**values)
