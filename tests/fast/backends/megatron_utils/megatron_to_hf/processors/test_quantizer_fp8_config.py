from types import SimpleNamespace

import pytest
import torch
from tests.fast.fixtures.sglang_config_fixtures import make_sglang_config

from miles.backends.megatron_utils.megatron_config import MegatronArgsNamespace
from miles.backends.megatron_utils.megatron_to_hf.processors import quantizer_fp8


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


class TestQwen3NextLinearAttentionPrecision:
    # Layer-0 GDN entries of Qwen/Qwen3-Next-80B-A3B-Instruct-FP8's modules_to_not_convert, verbatim. The release is
    # block-wise; the per-tensor format here keeps the test on CPU and does not change which weights are quantized.
    QWEN3_NEXT_FP8_CONFIG = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "activation_scheme": "dynamic",
        "modules_to_not_convert": [
            "lm_head",
            "model.layers.0.linear_attn.A_log",
            "model.layers.0.linear_attn.conv1d",
            "model.layers.0.linear_attn.dt_bias",
            "model.layers.0.linear_attn.in_proj_ba",
            "model.layers.0.linear_attn.norm",
        ],
    }

    @pytest.mark.parametrize("projection,kept_in_bf16", [("in_proj_qkvz", False), ("in_proj_ba", True)])
    def test_fused_gdn_projections_follow_rollout_checkpoint_precision(
        self, projection: str, kept_in_bf16: bool
    ) -> None:
        """Qwen3-Next's fused GDN projections are sent in FP8 exactly when the rollout checkpoint quantizes them.
        A BF16 tensor sent into SGLang's FP8 parameter is cast into it and keeps the checkpoint's stale scale."""
        config = self.QWEN3_NEXT_FP8_CONFIG
        hf_name = f"model.layers.0.linear_attn.{projection}.weight"
        weight = torch.tensor([[1.0, -2.0], [3.0, 4.0]], dtype=torch.bfloat16)
        values = [(hf_name, weight)]

        result = quantizer_fp8.quantize_params_fp8(
            args=SimpleNamespace(backend=MegatronArgsNamespace()),
            megatron_name=f"module.module.decoder.layers.0.self_attention.linear_attn.{projection}.weight",
            converted_named_params=values,
            quantization_config=config,
        )

        assert quantizer_fp8.is_kept_in_high_precision(hf_name, config) is kept_in_bf16
        if kept_in_bf16:
            assert [(name, param.dtype) for name, param in result] == [(hf_name, torch.bfloat16)]
        else:
            assert [(name, param.dtype) for name, param in result] == [
                (hf_name, torch.float8_e4m3fn),
                (hf_name.replace(".weight", ".weight_scale"), torch.float32),
            ]
            torch.testing.assert_close(result[0][1].float() * result[1][1], weight.float(), rtol=0.0625, atol=0.0)
