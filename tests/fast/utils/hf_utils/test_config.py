"""Unit tests for miles.utils.hf_utils.config."""

import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def _write_config_json(directory: str, config_dict: dict) -> None:
    with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config_dict, f)


class TestLoadHfConfig:
    def test_overrides_apply_to_returned_config(self, tmp_path):
        from miles.utils.hf_utils.config import load_hf_config

        fake_config = SimpleNamespace(max_position_embeddings=4096, hidden_size=128)
        with patch("transformers.AutoConfig.from_pretrained", return_value=fake_config):
            cfg = load_hf_config(
                str(tmp_path),
                overrides={"max_position_embeddings": 8192, "_attn_implementation": "flash"},
            )
        assert cfg.max_position_embeddings == 8192
        assert cfg.hidden_size == 128
        assert cfg._attn_implementation == "flash"

    def test_trust_remote_code_default_is_true(self, tmp_path):
        from miles.utils.hf_utils.config import load_hf_config

        with patch("transformers.AutoConfig.from_pretrained", return_value=SimpleNamespace()) as mock_from_pretrained:
            load_hf_config(str(tmp_path))
        _, kwargs = mock_from_pretrained.call_args
        assert kwargs["trust_remote_code"] is True

    def test_extra_kwargs_forwarded_to_autoconfig(self, tmp_path):
        from miles.utils.hf_utils.config import load_hf_config

        with patch("transformers.AutoConfig.from_pretrained", return_value=SimpleNamespace()) as mock_from_pretrained:
            load_hf_config(str(tmp_path), revision="main", trust_remote_code=False)
        _, kwargs = mock_from_pretrained.call_args
        assert kwargs["revision"] == "main"
        assert kwargs["trust_remote_code"] is False

    def test_unknown_model_type_raises(self, tmp_path):
        """Unrecognized model_type must fail loud, not be silently routed elsewhere."""
        from miles.utils.hf_utils.config import load_hf_config

        _write_config_json(str(tmp_path), {"model_type": "totally_unknown_model"})
        with pytest.raises(ValueError):
            load_hf_config(str(tmp_path))

    def test_repeated_calls_are_idempotent(self, tmp_path):
        """Alias registration on every call must not raise on the second pass."""
        from miles.utils.hf_utils.config import load_hf_config

        with patch("transformers.AutoConfig.from_pretrained", return_value=SimpleNamespace()):
            load_hf_config(str(tmp_path))
            load_hf_config(str(tmp_path))

    def test_repeated_loads_preserve_registered_muse_spark_configs(self, tmp_path, monkeypatch):
        from transformers import CONFIG_MAPPING, PretrainedConfig

        from miles.utils.hf_utils.config import load_hf_config

        class ServingConfig(PretrainedConfig):
            model_type = "muse_spark"

        class ServingTextConfig(PretrainedConfig):
            model_type = "muse_spark_text"

        for cls in (ServingConfig, ServingTextConfig):
            monkeypatch.setitem(CONFIG_MAPPING._extra_content, cls.model_type, cls)
        _write_config_json(str(tmp_path), {"model_type": "muse_spark"})
        for _ in range(2):
            assert type(load_hf_config(str(tmp_path))) is ServingConfig
            assert CONFIG_MAPPING["muse_spark_text"] is ServingTextConfig

    def test_muse_spark_fallback_without_sglang(self, monkeypatch):
        from transformers import CONFIG_MAPPING

        from miles.utils.hf_utils.muse_spark_config import (
            MuseSparkConfig,
            MuseSparkTextConfig,
            register_muse_spark_configs,
        )

        monkeypatch.setitem(sys.modules, "sglang.srt.configs.muse_spark", None)
        monkeypatch.setattr(CONFIG_MAPPING, "_extra_content", {})
        register_muse_spark_configs()
        assert CONFIG_MAPPING["muse_spark"] is MuseSparkConfig
        assert CONFIG_MAPPING["muse_spark_text"] is MuseSparkTextConfig

    def test_native_support_raises_without_override(self, tmp_path):
        """If transformers ships native support for an alias, registration must fail loud."""
        from miles.utils.hf_utils import config as hf_config_module

        alias = hf_config_module._HFConfigAlias(
            model_type="fake_native_type",
            base_module="transformers.models.deepseek_v3.configuration_deepseek_v3",
            base_class="DeepseekV3Config",
            compat_class_name="FakeNativeConfig",
        )
        with (
            patch.object(hf_config_module, "_CONFIG_ALIASES", (alias,)),
            patch.object(hf_config_module, "_REGISTERED_ALIASES", set()),
            patch.object(hf_config_module, "CONFIG_MAPPING_NAMES", {"fake_native_type": "FakeConfig"}),
            pytest.raises(RuntimeError, match="natively supports"),
        ):
            hf_config_module.load_hf_config(str(tmp_path))

    def test_native_support_overridden_when_flag_set(self, tmp_path):
        """override_hf_native=True must allow registration to win over native support."""
        from miles.utils.hf_utils import config as hf_config_module

        alias = hf_config_module._HFConfigAlias(
            model_type="fake_native_type",
            base_module="transformers.models.deepseek_v3.configuration_deepseek_v3",
            base_class="DeepseekV3Config",
            compat_class_name="FakeNativeConfig",
            override_hf_native=True,
        )
        with (
            patch.object(hf_config_module, "_CONFIG_ALIASES", (alias,)),
            patch.object(hf_config_module, "_REGISTERED_ALIASES", set()),
            patch.object(hf_config_module, "CONFIG_MAPPING_NAMES", {"fake_native_type": "FakeConfig"}),
            patch("transformers.AutoConfig.register") as mock_register,
            patch("transformers.AutoConfig.from_pretrained", return_value=SimpleNamespace()),
        ):
            hf_config_module.load_hf_config(str(tmp_path))
        _, kwargs = mock_register.call_args
        assert kwargs["exist_ok"] is True


class TestDeepseekV32Alias:
    """Integration: alias registration makes AutoConfig recognize deepseek_v32."""

    def test_deepseek_v32_loads_via_alias(self, tmp_path):
        """A config.json with model_type=deepseek_v32 should load as a DeepseekV3Config subclass."""
        pytest.importorskip("transformers.models.deepseek_v3.configuration_deepseek_v3")
        from transformers.models.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config

        from miles.utils.hf_utils.config import load_hf_config

        # Use DeepseekV3Config's __init__ defaults to produce a valid config dict,
        # then re-stamp the model_type as deepseek_v32.
        base_dict = DeepseekV3Config().to_dict()
        base_dict["model_type"] = "deepseek_v32"
        _write_config_json(str(tmp_path), base_dict)

        cfg = load_hf_config(str(tmp_path))
        assert cfg.model_type == "deepseek_v32"
        assert isinstance(cfg, DeepseekV3Config)

    @pytest.mark.skip(reason="FIXME: re-enable after deepseek_v32 AutoModel alias registration is fixed.")
    def test_deepseek_v32_resolves_via_auto_model_for_causal_lm(self, tmp_path):
        """The returned config must be resolvable by AutoModelForCausalLM.from_config.

        AutoConfig.register only updates CONFIG_MAPPING. AutoModelForCausalLM looks
        up the model class by exact config type in MODEL_FOR_CAUSAL_LM_MAPPING, so
        a synthesized DeepseekV32Config subclass that isn't separately registered
        there makes `AutoModelForCausalLM.from_config(cfg)` raise
        `ValueError: Unrecognized configuration class`. tools/convert_fsdp_to_hf.py
        depends on this path working.
        """
        pytest.importorskip("transformers.models.deepseek_v3.configuration_deepseek_v3")
        from transformers import AutoModelForCausalLM
        from transformers.models.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config

        from miles.utils.hf_utils.config import load_hf_config

        base_dict = DeepseekV3Config().to_dict()
        base_dict["model_type"] = "deepseek_v32"
        _write_config_json(str(tmp_path), base_dict)

        cfg = load_hf_config(str(tmp_path))
        assert type(cfg) in AutoModelForCausalLM._model_mapping.keys(), (
            f"{type(cfg).__name__} not registered with AutoModelForCausalLM — "
            f"AutoModelForCausalLM.from_config(cfg) will raise ValueError."
        )


class TestQwen4MoeAlias:
    def test_qwen4_moe_text_config_keeps_its_fields(self, tmp_path):
        """A qwen4_moe checkpoint's nested text_config must load as Qwen4ExpTextConfig with its own sizes."""
        pytest.importorskip("transformers.models.qwen4_exp.configuration_qwen4_exp")
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig

        from miles.utils.hf_utils.config import load_hf_config

        base_dict = Qwen4ExpConfig().to_dict()
        base_dict["model_type"] = "qwen4_moe"
        base_dict["architectures"] = ["Qwen4MoeForConditionalGeneration"]
        base_dict["text_config"].update(model_type="qwen4_moe_text", hidden_size=2048, num_experts=256)
        _write_config_json(str(tmp_path), base_dict)

        cfg = load_hf_config(str(tmp_path))
        assert cfg.model_type == "qwen4_moe"
        assert isinstance(cfg.text_config, Qwen4ExpTextConfig)
        assert (cfg.text_config.hidden_size, cfg.text_config.num_experts) == (2048, 256)

    def test_qwen4_moe_per_expert_names_resolve_to_the_packed_hf_experts(self, tmp_path):
        """The converter names routed experts per expert; LoRA naming checks them against the HF model."""
        pytest.importorskip("transformers.models.qwen4_exp.configuration_qwen4_exp")
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig

        from miles.utils.hf_utils.config import load_hf_config
        from miles.utils.hf_utils.weight_mapping import HfWeightMapping

        base_dict = Qwen4ExpConfig().to_dict()
        base_dict["model_type"] = "qwen4_moe"
        base_dict["architectures"] = ["Qwen4MoeForConditionalGeneration"]
        base_dict["text_config"].update(
            model_type="qwen4_moe_text",
            num_experts=4,
            num_experts_per_tok=2,
            indexer_budget=2048,
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=128,
            indexer_compress_ratio=4,
            # the released checkpoint's partial RoPE, which keeps the rotary dims inside the index head
            partial_rotary_factor=0.25,
            rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25},
        )
        _write_config_json(str(tmp_path), base_dict)

        mapping = HfWeightMapping.from_config(load_hf_config(str(tmp_path)))
        layer = "model.language_model.layers.0.mlp.experts."
        assert mapping.model_parameter(f"{layer}1.gate_proj.weight") == f"{layer}gate_up_proj"
        assert mapping.model_parameter(f"{layer}1.down_proj.weight") == f"{layer}down_proj"
        assert f"{layer}gate_up_proj" in mapping.parameter_names


class TestDeepseekV41Alias:
    """The V4.1 alias flattens the released config: text_config holds the decoder, vision_config the tower."""

    def _released_config(self):
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            "deepseek-ai/DeepSeek-V4.1-Flash", "config.json", revision="314113f8a7dadb388215396ba5fbee2c610a04d6"
        )
        with open(path) as f:
            return json.load(f)

    def _load(self, tmp_path, config):
        from miles.utils.hf_utils.config import load_hf_config

        _write_config_json(str(tmp_path), config)
        return load_hf_config(str(tmp_path))

    def test_vision_tower_fields_reach_the_config(self, tmp_path):
        """Without them the trainer cannot build the tower, and reads the checkpoint as text-only."""
        released = self._released_config()
        vision = released["vision_config"]
        cfg = self._load(tmp_path, released)
        assert (cfg.vision_n_layers, cfg.vision_dim, cfg.vision_n_heads, cfg.vision_inter_dim) == (
            vision["num_hidden_layers"],
            vision["hidden_size"],
            vision["num_attention_heads"],
            vision["intermediate_size"],
        )
        assert (cfg.vision_patch_size, cfg.vision_rope_theta, cfg.vision_downsample_ratio) == (
            vision["patch_size"],
            vision["rope_theta"],
            vision["downsample_ratio"],
        )
        assert cfg.image_token_id == released["image_token_id"]

    def test_decoder_fields_survive_the_flattening(self, tmp_path):
        """The decoder half must arrive whole: a dropped key would configure the wrong model."""
        released = self._released_config()
        text = released["text_config"]
        cfg = self._load(tmp_path, released)
        # transformers folds rope_theta into rope_parameters; every other key arrives as an attribute.
        assert [key for key in text if key != "rope_theta" and not hasattr(cfg, key)] == []
        assert cfg.rope_parameters["rope_theta"] == text["rope_theta"]
        assert (cfg.hidden_size, cfg.num_hidden_layers, cfg.engram_layer_ids) == (
            text["hidden_size"],
            text["num_hidden_layers"],
            text["engram_layer_ids"],
        )
        assert cfg.model_type == "deepseek_v41" and cfg.architectures == released["architectures"]
        # Every V4.1 layer is MoE, unlike DeepseekV3Config's default.
        assert cfg.first_k_dense_replace == 0

    def test_text_only_checkpoint_has_no_vision_tower(self, tmp_path):
        """A checkpoint cast without its vision tensors must keep the text-only rules."""
        released = self._released_config()
        del released["vision_config"]
        assert self._load(tmp_path, released).vision_n_layers == 0
