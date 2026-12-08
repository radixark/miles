from argparse import Namespace
from types import SimpleNamespace

import pytest

from miles.utils.arguments import validate_weightbridge_weight_dtypes


def _args(*, bf16=True, fp16=False, sglang_dtype="auto", sglang_quantization=None) -> Namespace:
    return Namespace(bf16=bf16, fp16=fp16, sglang_dtype=sglang_dtype, sglang_quantization=sglang_quantization)


def _hf_config(torch_dtype="bfloat16", quantization_config=None) -> SimpleNamespace:
    return SimpleNamespace(torch_dtype=torch_dtype, quantization_config=quantization_config)


@pytest.mark.parametrize(
    "args, hf_config",
    [
        (_args(), _hf_config()),
        (_args(sglang_dtype="bfloat16"), _hf_config()),
        (_args(sglang_dtype="float32"), _hf_config()),
        (_args(bf16=False, fp16=True, sglang_dtype="float16"), _hf_config()),
        (_args(bf16=False), _hf_config(torch_dtype="float32")),
        (_args(), _hf_config(torch_dtype="torch.bfloat16")),
        (_args(), None),
    ],
    ids=["auto-bf16", "bf16", "widen-to-fp32", "fp16", "auto-fp32-left-to-connect", "torch-prefixed", "no-config"],
)
def test_matching_or_widening_dtypes_are_accepted(args, hf_config) -> None:
    validate_weightbridge_weight_dtypes(args, hf_config)


@pytest.mark.parametrize(
    "args, hf_config, match",
    [
        (_args(sglang_quantization="fp8"), _hf_config(), "--sglang-quantization=fp8"),
        (_args(), _hf_config(quantization_config={"quant_method": "fp8"}), "quantization_config"),
        (_args(sglang_dtype="float16"), _hf_config(), "trainer holds bfloat16 weights but the rollout loads float16"),
        (_args(bf16=False), _hf_config(), "trainer holds float32 weights but the rollout loads bfloat16"),
        (_args(bf16=False, fp16=True), _hf_config(), "trainer holds float16 weights but the rollout loads bfloat16"),
    ],
    ids=["fp8-quantization-flag", "fp8-checkpoint", "bf16-to-fp16", "fp32-to-bf16", "fp16-to-bf16"],
)
def test_quantized_or_mismatched_rollouts_are_rejected(args, hf_config, match) -> None:
    with pytest.raises(AssertionError, match=match):
        validate_weightbridge_weight_dtypes(args, hf_config)
