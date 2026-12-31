import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.fast.fixtures.sglang_config_fixtures import make_sglang_config

from miles.backends.megatron_utils.megatron_to_hf.processors import quantizer_fp8
from miles.backends.megatron_utils.update_weight import hf_weight_iterator_bridge as bridge


class TestResolvedFp8ScaleFormat:
    @pytest.mark.parametrize(
        "runner,a2a,expected",
        [
            ("deep_gemm", "none", "ue8m0"),
            ("auto", "deepep", "ue8m0"),
            ("auto", "mooncake", "ue8m0"),
            ("auto", "none", None),
            ("flashinfer_trtllm", "deepep", None),
        ],
    )
    def test_expert_scale_format_uses_resolved_runner_and_communication_backend(
        self, monkeypatch: pytest.MonkeyPatch, runner: str, a2a: str, expected: str | None
    ) -> None:
        """MoE FP8 scales follow resolved SGLang runner ownership without requiring flat CLI fields."""
        monkeypatch.setattr(quantizer_fp8, "should_deepgemm_weight_requant_ue8m0", lambda **kwargs: True)
        args = SimpleNamespace(sglang=make_sglang_config(moe_runner_backend=runner, moe_a2a_backend=a2a))

        result = quantizer_fp8._get_scale_format(args, "model.layers.0.mlp.experts.0.weight", [128, 128])

        assert result == expected

    def test_grouped_moe_scales_follow_sglang_when_only_grouped_moe_requantizes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """On SM120 SGLang requantizes grouped MoE scales to UE8M0 but keeps dense fp32;
        expert weights must be sent in UE8M0 there too, or the update writes the wrong scale format."""
        monkeypatch.setattr(
            quantizer_fp8,
            "should_deepgemm_weight_requant_ue8m0",
            lambda *, weight_block_size, grouped_moe=False: grouped_moe,
        )
        args = SimpleNamespace(sglang=make_sglang_config(moe_runner_backend="deep_gemm", moe_a2a_backend="none"))

        expert = quantizer_fp8._get_scale_format(args, "model.layers.0.mlp.experts.0.weight", [128, 128])
        dense = quantizer_fp8._get_scale_format(args, "model.layers.0.self_attn.o_proj.weight", [128, 128])

        assert (expert, dense) == ("ue8m0", None)

    def test_server_group_override_controls_scale_format_instead_of_the_base_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An explicit server-group runner override controls the format used by its training weight sender."""
        monkeypatch.setattr(quantizer_fp8, "should_deepgemm_weight_requant_ue8m0", lambda **kwargs: True)
        config = make_sglang_config(moe_runner_backend="deep_gemm", moe_a2a_backend="none")
        [model] = config.models
        [group] = model.server_groups
        overridden = group.model_copy(update={"overrides": {"moe_runner_backend": "flashinfer_trtllm"}})
        config = config.model_copy(update={"models": [model.model_copy(update={"server_groups": [overridden]})]})

        result = quantizer_fp8._get_scale_format(
            SimpleNamespace(sglang=config), "model.layers.0.mlp.experts.0.weight", [128, 128]
        )

        assert result is None
        assert config.base_args["moe_runner_backend"] == "deep_gemm"

    def test_inconsistent_group_runners_are_rejected_instead_of_selecting_the_first(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A weight sender cannot choose one scale protocol for heterogeneous runner requirements."""
        monkeypatch.setattr(quantizer_fp8, "should_deepgemm_weight_requant_ue8m0", lambda **kwargs: True)
        config = make_sglang_config(moe_runner_backend="deep_gemm", moe_a2a_backend="none")
        [model] = config.models
        [first] = model.server_groups
        second = first.model_copy(update={"overrides": {"moe_runner_backend": "auto"}})
        config = config.model_copy(update={"models": [model.model_copy(update={"server_groups": [first, second]})]})

        with pytest.raises(AssertionError, match="moe_runner_backend"):
            quantizer_fp8._get_scale_format(
                SimpleNamespace(sglang=config), "model.layers.0.mlp.experts.0.weight", [128, 128]
            )


@pytest.mark.parametrize(
    "source", ["language_model.decoder.layers.0.self_attention.in_proj.weight", "other.fused.weight"]
)
def test_bridge_fp8_follows_rollout_destinations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str) -> None:
    """Sibling outputs of one fused projection may have different rollout precisions."""
    trainer = tmp_path / "trainer"
    trainer.mkdir()
    (trainer / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    (tmp_path / "config.json").write_text("{}")
    names = ["query.weight", "query.weight_scale_inv", "gate.weight"]
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(names, "model.safetensors")})
    )
    monkeypatch.setattr(bridge.megatron_bridge_utils, "load_auto_bridge", lambda checkpoint: None)
    monkeypatch.setenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "1")
    monkeypatch.setattr(quantizer_fp8, "should_deepgemm_weight_requant_ue8m0", None)
    monkeypatch.setattr(quantizer_fp8, "fp8_blockwise_cast", lambda weight, size: ("fp8", "scale"))
    config = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
    args = SimpleNamespace(ref_load=str(trainer), hf_checkpoint=str(tmp_path), backend=SimpleNamespace(vocab_size=1))
    iterator = bridge.HfWeightIteratorBridge(
        args,
        [],
        placement=bridge.HfWeightIteratorBridge.forced_placement,
        model_name="test",
        quantization_config=config,
    )
    inputs = [("query.weight", "bf16", source), ("gate.weight", "bf16", source)]
    assert list(iterator._postprocess_and_quantize(inputs, "base")) == [
        ("query.weight", "fp8", (source,)),
        ("query.weight_scale_inv", "scale", (source,)),
        ("gate.weight", "bf16", (source,)),
    ]

    # The direct converter still uses its Megatron mapping without reading a rollout checkpoint.
    raw = quantizer_fp8.quantize_params_fp8(
        args, "module.module.decoder.layers.0.mlp.linear_fc1.weight", [("gate.weight", "bf16")], config
    )
    assert raw == [("gate.weight", "fp8"), ("gate.weight_scale_inv", "scale")]


def test_bridge_block_fp8_rejects_missing_scales(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map": {"w.weight": "model.safetensors"}}')
    with pytest.raises(ValueError, match="weight_scale_inv"):
        bridge._load_block_fp8_weights(str(tmp_path))
