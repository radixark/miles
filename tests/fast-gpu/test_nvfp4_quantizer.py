from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, suite="stage-c-4-gpu-b200", labels=["precision"], hardware=["blackwell"], num_gpus=2)


import gc
import json
import os
import sys
import weakref
from types import ModuleType, SimpleNamespace

import pytest
import safetensors
import safetensors.torch
import torch
import transformer_engine.pytorch as te
from tools.convert_hf_to_nvfp4 import convert_nvfp4
from tools.convert_hf_to_nvfp4 import quantize_nvfp4 as tool_quantize_nvfp4
from tools.convert_hf_to_nvfp4 import should_quantize as tool_should_quantize_nvfp4
from torch.utils._python_dispatch import TorchDispatchMode

try:
    from transformer_engine.pytorch.custom_recipes.reference_nvfp4 import NVFP4QuantizerRef
except ImportError:  # TE < 2.20
    from transformer_engine.pytorch.custom_recipes.quantization_ref_nvfp4 import NVFP4QuantizerRef

import miles.utils.nvfp4_fake_qat as nvfp4_qat
from miles.backends.megatron_utils.megatron_to_hf.processors.quantizer_nvfp4 import (
    quantize_nvfp4 as processor_quantize_nvfp4,
)
from miles.backends.megatron_utils.megatron_to_hf.processors.quantizer_nvfp4 import quantize_params_nvfp4
from miles.kernels.quant.nvfp4_qdq import (
    NVFP4QDQConfig,
    NVFP4QDQErrorMode,
    compute_nvfp4_amax,
    compute_nvfp4_amaxes,
    current_nvfp4_qdq_config,
    fake_nvfp4_quantization_ste,
    fake_nvfp4_quantization_ste_list,
    fused_nvfp4_qdq,
    fused_nvfp4_qdq_list,
)
from miles.utils.nvfp4 import (
    NVFP4_GROUP_SIZE,
    _clear_negative_zero,
    nvfp4_global_decode_scale_te,
    nvfp4_global_encode_scale_te,
    nvfp4_quantize_1d,
    nvfp4_quantize_1d_pair,
    nvfp4_weight_e4m3_max,
)

NVFP4_SHAPES = [
    (1, 64),
    (1, 1024),
    (3, 128),
    (16, 64),
    (64, 128),
    (128, 64),
    (256, 128),
    (512, 256),
    (128, 1024),
    (1024, 2048),
    (7168, 2048),
    (2048, 7168),
    (128, 16384),
]


def _make_weight(init_data: str, dtype: torch.dtype, shape: tuple[int, int], device: str) -> torch.Tensor:
    m, n = shape
    if init_data == "random":
        return torch.randn((m, n), dtype=dtype, device=device)
    if init_data == "boundary":
        base = torch.linspace(-12.0, 12.0, steps=n // 2, dtype=torch.float32, device=device)
        eps = torch.full_like(base, 1e-3)
        eps = torch.maximum(eps, 1e-4 * torch.ones_like(base))
        row = torch.empty(n, dtype=torch.float32, device=device)
        row[0::2] = base - eps
        row[1::2] = base + eps
        return row.unsqueeze(0).repeat(m, 1).to(dtype=dtype)
    if init_data == "zeros":
        return torch.zeros((m, n), dtype=dtype, device=device)
    if init_data == "maxes":
        return torch.full((m, n), torch.finfo(dtype).max, dtype=dtype, device=device)
    raise ValueError(f"Unknown init_data: {init_data}")


def _te_nvfp4_reference(
    weight: torch.Tensor,
    global_amax: torch.Tensor,
    row_scaled_nvfp4: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    weight = weight.contiguous()
    nvfp4_e4m3_max = nvfp4_weight_e4m3_max()
    qweight, block_scale = NVFP4QuantizerRef._quantize_blockwise_reference(
        weight,
        global_amax,
        NVFP4_GROUP_SIZE,
        1,
        pow_2_scales=False,
        row_scaled_nvfp4=row_scaled_nvfp4,
        nvfp4_use_4over6=os.getenv("NVTE_NVFP4_4OVER6", "").strip().lower() in ("weights", "all"),
        nvfp4_e4m3_max=nvfp4_e4m3_max,
        nvfp4_4over6_err_mode=os.getenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MAE").strip().upper(),
        eps=0.0,
    )
    return qweight, block_scale, nvfp4_global_decode_scale_te(global_amax, nvfp4_e4m3_max)


class _NoHostScalarRead(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func != torch.ops.aten._local_scalar_dense.default, "Scale conversion read a device scalar"
        assert func != torch.ops.aten.lift_fresh.default, "Scale conversion created a host scalar tensor"
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("e4m3_max", [256, 448])
@pytest.mark.parametrize("shape", [(), (1,), (8,), (2, 4)])
def test_nvfp4_global_scale_exact_without_host_scalar_read(device, e4m3_max, shape):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    # Includes overflow clamping, underflow-to-zero repair and NaN propagation.
    values = torch.tensor(
        [
            0.0,
            1.0,
            3.5,
            torch.finfo(torch.float32).tiny,
            torch.finfo(torch.float32).max,
            float("inf"),
            -float("inf"),
            float("nan"),
        ],
        dtype=torch.float32,
    )
    # Frozen legacy batched arithmetic on CPU, independent of the device helper.
    numerator = torch.tensor(float(e4m3_max), dtype=torch.float32) * torch.tensor(6.0, dtype=torch.float32)
    expected = torch.div(numerator, values)
    expected = torch.min(expected, torch.tensor(torch.finfo(torch.float32).max))
    expected = torch.where(expected == 0.0, torch.ones_like(expected), expected)

    case_size = torch.Size(shape).numel()
    for cpu_amax, expected_encode in zip(values.split(case_size), expected.split(case_size), strict=True):
        amax = cpu_amax.reshape(shape).to(device)
        expected_encode = expected_encode.reshape(shape)
        with _NoHostScalarRead():
            encoded = nvfp4_global_encode_scale_te(amax, e4m3_max)
            decoded = nvfp4_global_decode_scale_te(amax, e4m3_max)
        assert encoded.device == amax.device and encoded.shape == amax.shape
        torch.testing.assert_close(encoded.cpu(), expected_encode, rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(decoded.cpu(), torch.div(1.0, expected_encode), rtol=0, atol=0, equal_nan=True)


def _quantizer_args(
    *, extra_high_precision_layers_megatron: tuple[str, ...] | None = None, **backend_fields: object
) -> SimpleNamespace:
    return SimpleNamespace(
        backend=SimpleNamespace(**backend_fields),
        extra_high_precision_layers_megatron=extra_high_precision_layers_megatron,
    )


def test_nvfp4_quantize_params_requires_complete_gated_pair():
    weight = torch.randn((4, NVFP4_GROUP_SIZE), dtype=torch.float32)
    with pytest.raises(ValueError, match="requires gate/up tensors to be quantized together"):
        quantize_params_nvfp4(
            args=_quantizer_args(),
            megatron_name="decoder.layers.0.mlp.experts.linear_fc1.weight0",
            converted_named_params=[
                ("model.layers.0.mlp.experts.0.gate_proj.weight", weight),
            ],
            quantization_config={"quant_method": "nvfp4"},
        )


def test_nvfp4_quantize_params_respects_extra_high_precision_layers_megatron():
    weight = torch.randn((4, NVFP4_GROUP_SIZE), dtype=torch.bfloat16)
    converted_named_params = [
        ("model.layers.0.mlp.experts.0.gate_proj.weight", weight),
        ("model.layers.0.mlp.experts.0.up_proj.weight", weight),
    ]
    args = _quantizer_args(extra_high_precision_layers_megatron=("linear_fc1",))

    out = quantize_params_nvfp4(
        args=args,
        megatron_name="decoder.layers.0.mlp.experts.linear_fc1.weight0",
        converted_named_params=converted_named_params,
        quantization_config={"quant_method": "nvfp4"},
    )

    assert out is converted_named_params


@pytest.mark.parametrize("layer_idx", [0, 3])
def test_nvfp4_quantize_params_respects_first_last_layers_bf16(layer_idx):
    weight = torch.randn((4, NVFP4_GROUP_SIZE), dtype=torch.bfloat16)
    converted_named_params = [
        ("model.layers.0.mlp.experts.0.gate_proj.weight", weight),
        ("model.layers.0.mlp.experts.0.up_proj.weight", weight),
    ]
    args = _quantizer_args(
        first_last_layers_bf16=True,
        num_layers=4,
        num_layers_at_start_in_bf16=1,
        num_layers_at_end_in_bf16=1,
    )

    out = quantize_params_nvfp4(
        args=args,
        megatron_name=f"decoder.layers.{layer_idx}.mlp.experts.linear_fc1.weight0",
        converted_named_params=converted_named_params,
        quantization_config={"quant_method": "nvfp4"},
    )

    assert out is converted_named_params


def test_nvfp4_quantize_params_omits_static_input_scale(monkeypatch):
    weight = torch.randn((4, NVFP4_GROUP_SIZE), dtype=torch.bfloat16)
    qweight = torch.empty((4, NVFP4_GROUP_SIZE // 2), dtype=torch.uint8)
    block_scale = torch.empty((4, 1), dtype=torch.float8_e4m3fn)
    global_scale = torch.ones((), dtype=torch.float32)

    def fake_quantize_1d_pair(_gate, _up):
        return (qweight, block_scale, global_scale), (qweight, block_scale, global_scale)

    monkeypatch.setattr(
        "miles.backends.megatron_utils.megatron_to_hf.processors.quantizer_nvfp4.nvfp4_quantize_1d_pair",
        fake_quantize_1d_pair,
    )

    out = quantize_params_nvfp4(
        args=_quantizer_args(),
        megatron_name="decoder.layers.0.mlp.experts.linear_fc1.weight0",
        converted_named_params=[
            ("model.layers.0.mlp.experts.0.gate_proj.weight", weight),
            ("model.layers.0.mlp.experts.0.up_proj.weight", weight),
        ],
        quantization_config={"quant_method": "nvfp4"},
    )

    names = [name for name, _ in out]
    assert "model.layers.0.mlp.experts.0.gate_proj.input_scale" not in names
    assert "model.layers.0.mlp.experts.0.up_proj.input_scale" not in names


def test_nvfp4_hf_should_quantize_respects_extra_high_precision_layers_hf():
    weight = torch.randn((4, NVFP4_GROUP_SIZE), dtype=torch.bfloat16)

    assert not tool_should_quantize_nvfp4(
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        weight,
        skip_weight_substrings=("mlp.experts.0",),
    )
    assert tool_should_quantize_nvfp4(
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        weight,
        skip_weight_substrings=("mlp.experts.1",),
    )


def test_nvfp4_hf_converter_uses_compact_bf16_moe_prefixes(tmp_path):
    model_dir = tmp_path / "model"
    save_dir = tmp_path / "converted"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"num_hidden_layers": 1}')

    weights = {
        f"model.layers.0.mlp.experts.{expert_idx}.{projection}.weight": torch.ones(
            (1, NVFP4_GROUP_SIZE), dtype=torch.bfloat16
        )
        for expert_idx in range(128)
        for projection in ("gate_proj", "up_proj", "down_proj")
    }
    weights["model.layers.0.input_layernorm.weight"] = torch.ones(NVFP4_GROUP_SIZE, dtype=torch.bfloat16)
    safetensors.torch.save_file(weights, model_dir / "model.safetensors", metadata={"format": "pt"})

    convert_nvfp4(
        str(model_dir),
        str(save_dir),
        device="cpu",
        num_layers_at_end_in_bf16=1,
    )

    expected_ignore = [
        "model.layers.0.",
        "model.layers.0.input_layernorm",
        "model.layers.0.mlp.experts",
    ]
    config = json.loads((save_dir / "config.json").read_text())
    assert config["quantization_config"]["ignore"] == expected_ignore

    hf_quant_config = json.loads((save_dir / "hf_quant_config.json").read_text())
    assert hf_quant_config["quantization"]["exclude_modules"] == expected_ignore

    with safetensors.safe_open(save_dir / "model.safetensors", framework="pt", device="cpu") as f:
        assert all("weight_scale" not in key for key in f.keys())
        assert f.get_tensor("model.layers.0.mlp.experts.127.down_proj.weight").dtype == torch.bfloat16


def test_nvfp4_hf_converter_quantizes_cross_shard_gated_pair_together(tmp_path, monkeypatch):
    monkeypatch.delenv("NVTE_NVFP4_4OVER6", raising=False)
    model_dir = tmp_path / "model"
    save_dir = tmp_path / "converted"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"num_hidden_layers": 1}')

    gate_key = "model.layers.0.mlp.experts.0.gate_proj.weight"
    up_key = "model.layers.0.mlp.experts.0.up_proj.weight"
    gate = torch.randn((3, 128), dtype=torch.bfloat16)
    up = torch.randn((5, 128), dtype=torch.bfloat16)
    safetensors.torch.save_file({gate_key: gate}, model_dir / "gate.safetensors", metadata={"format": "pt"})
    safetensors.torch.save_file({up_key: up}, model_dir / "up.safetensors", metadata={"format": "pt"})

    convert_nvfp4(str(model_dir), str(save_dir), device="cuda")

    (gate_qweight, gate_block_scale, gate_global_scale), (
        up_qweight,
        up_block_scale,
        up_global_scale,
    ) = nvfp4_quantize_1d_pair(gate.cuda(), up.cuda())

    with safetensors.safe_open(save_dir / "gate.safetensors", framework="pt", device="cuda") as f:
        torch.testing.assert_close(f.get_tensor(gate_key), gate_qweight, rtol=0, atol=0)
        torch.testing.assert_close(
            f.get_tensor(gate_key.replace(".weight", ".weight_scale")).view(torch.uint8),
            gate_block_scale.view(torch.uint8),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            f.get_tensor(gate_key.replace(".weight", ".weight_scale_2")),
            gate_global_scale,
            rtol=0,
            atol=0,
        )

    with safetensors.safe_open(save_dir / "up.safetensors", framework="pt", device="cuda") as f:
        torch.testing.assert_close(f.get_tensor(up_key), up_qweight, rtol=0, atol=0)
        torch.testing.assert_close(
            f.get_tensor(up_key.replace(".weight", ".weight_scale")).view(torch.uint8),
            up_block_scale.view(torch.uint8),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            f.get_tensor(up_key.replace(".weight", ".weight_scale_2")),
            up_global_scale,
            rtol=0,
            atol=0,
        )


def test_nvfp4_hf_converter_quantizes_same_shard_gated_pair_together(tmp_path, monkeypatch):
    monkeypatch.delenv("NVTE_NVFP4_4OVER6", raising=False)
    model_dir = tmp_path / "model"
    save_dir = tmp_path / "converted"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"num_hidden_layers": 1}')

    gate_key = "model.layers.0.mlp.experts.0.gate_proj.weight"
    up_key = "model.layers.0.mlp.experts.0.up_proj.weight"
    gate = torch.randn((3, 128), dtype=torch.bfloat16)
    up = torch.randn((5, 128), dtype=torch.bfloat16)
    safetensors.torch.save_file(
        {
            gate_key: gate,
            up_key: up,
        },
        model_dir / "model.safetensors",
        metadata={"format": "pt"},
    )

    convert_nvfp4(str(model_dir), str(save_dir), device="cuda")

    with safetensors.safe_open(save_dir / "model.safetensors", framework="pt", device="cuda") as f:
        gate_global_scale = f.get_tensor(gate_key.replace(".weight", ".weight_scale_2"))
        up_global_scale = f.get_tensor(up_key.replace(".weight", ".weight_scale_2"))
        torch.testing.assert_close(gate_global_scale, up_global_scale, rtol=0, atol=0)


def test_nvfp4_quantize_pair_reuses_adjacent_storage(monkeypatch):
    base = torch.randn((32, 64), dtype=torch.bfloat16, device="cuda")
    gate, up = base.chunk(2, dim=0)

    def fail_cat(*args, **kwargs):
        raise AssertionError("adjacent gate/up pair should not be materialized with torch.cat")

    monkeypatch.setattr(torch, "cat", fail_cat)
    (gate_qweight, gate_block_scale, _), (up_qweight, up_block_scale, _) = nvfp4_quantize_1d_pair(gate, up)

    assert gate_qweight.shape == (16, 32)
    assert up_qweight.shape == (16, 32)
    assert gate_block_scale.shape == (16, 4)
    assert up_block_scale.shape == (16, 4)


def test_clear_negative_zero_rewrites_only_negative_zero_codes():
    """Each byte packs two E2M1 codes; a -0 (0x8) in either half becomes +0 and every other code stays."""
    qweight = torch.tensor([[0x08, 0x80, 0x88, 0x89, 0x98, 0x8F, 0x00, 0x11, 0xF7]], dtype=torch.uint8)
    expected = torch.tensor([[0x00, 0x00, 0x00, 0x09, 0x90, 0x0F, 0x00, 0x11, 0xF7]], dtype=torch.uint8)

    torch.testing.assert_close(_clear_negative_zero(qweight), expected, rtol=0, atol=0)


@pytest.mark.parametrize("use_4over6", [False, True], ids=["default", "4over6"])
def test_nvfp4_quantize_keeps_the_bytes_of_a_weight_crossing_zero(use_4over6, monkeypatch):
    if use_4over6:
        monkeypatch.setenv("NVTE_NVFP4_4OVER6", "all")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MSE")
    else:
        monkeypatch.delenv("NVTE_NVFP4_4OVER6", raising=False)
    torch.manual_seed(42)
    weight = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    rounds_to_zero = torch.rand(weight.shape, device="cuda") < 0.25
    weight[rounds_to_zero] = 1e-30

    qweight, _, _ = nvfp4_quantize_1d(weight)
    crossed_zero, _, _ = nvfp4_quantize_1d(torch.where(rounds_to_zero, -weight, weight))

    torch.testing.assert_close(crossed_zero, qweight, rtol=0, atol=0)


@pytest.mark.parametrize(
    "quantize_fn",
    [processor_quantize_nvfp4, tool_quantize_nvfp4],
    ids=["processor", "convert_tool"],
)
@pytest.mark.parametrize("shape", NVFP4_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("init_data", ["random", "boundary", "zeros", "maxes"])
@pytest.mark.parametrize("use_4over6", [False, True], ids=["default", "4over6"])
def test_nvfp4_quantize_matches_te_reference_bitwise(quantize_fn, shape, dtype, init_data, use_4over6, monkeypatch):
    device = "cuda"
    torch.manual_seed(42)
    if use_4over6:
        monkeypatch.setenv("NVTE_NVFP4_4OVER6", "all")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MSE")
    else:
        monkeypatch.delenv("NVTE_NVFP4_4OVER6", raising=False)

    weight = _make_weight(init_data, dtype, shape, device)
    reference_amax = torch.max(torch.abs(weight.to(torch.float32)))
    qweight, block_scale, global_scale = quantize_fn(weight)
    qweight_ref, block_scale_ref, global_scale_ref = _te_nvfp4_reference(
        weight,
        reference_amax,
        row_scaled_nvfp4=False,
    )

    # The export clears TE's negative zeros; every other byte matches TE.
    torch.testing.assert_close(qweight, _clear_negative_zero(qweight_ref), rtol=0, atol=0)
    torch.testing.assert_close(block_scale.view(torch.uint8), block_scale_ref.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(global_scale, global_scale_ref, rtol=0, atol=0)


@pytest.mark.parametrize("shape", NVFP4_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("init_data", ["random", "boundary", "zeros", "maxes"])
@pytest.mark.parametrize("use_4over6", [False, True], ids=["default", "4over6"])
def test_nvfp4_quantize_pair_matches_te_reference_bitwise(shape, dtype, init_data, use_4over6, monkeypatch):
    device = "cuda"
    torch.manual_seed(42)
    if use_4over6:
        monkeypatch.setenv("NVTE_NVFP4_4OVER6", "all")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MSE")
    else:
        monkeypatch.delenv("NVTE_NVFP4_4OVER6", raising=False)

    gate = _make_weight(init_data, dtype, shape, device)
    up = _make_weight(init_data, dtype, shape, device)
    (gate_qweight, gate_block_scale, gate_global_scale), (
        up_qweight,
        up_block_scale,
        up_global_scale,
    ) = nvfp4_quantize_1d_pair(gate, up, clear_negative_zero=False)

    combined = torch.cat((gate, up), dim=0)
    qweight_ref, block_scale_ref, global_scale_ref = _te_nvfp4_reference(
        combined,
        torch.max(torch.abs(combined.to(torch.float32))),
        row_scaled_nvfp4=False,
    )

    torch.testing.assert_close(gate_qweight, qweight_ref[: gate.shape[0]], rtol=0, atol=0)
    torch.testing.assert_close(up_qweight, qweight_ref[gate.shape[0] :], rtol=0, atol=0)
    torch.testing.assert_close(
        gate_block_scale.view(torch.uint8), block_scale_ref[: gate.shape[0]].view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(
        up_block_scale.view(torch.uint8), block_scale_ref[gate.shape[0] :].view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(gate_global_scale, global_scale_ref, rtol=0, atol=0)
    torch.testing.assert_close(up_global_scale, global_scale_ref, rtol=0, atol=0)


# Data modes and the 4over6 matrix mirror FlashInfer
# tests/utils/test_fp4_quantize.py::test_nvfp4_quantize_te_reference. The
# per-tensor oracle follows Transformer Engine's strict
# tests/pytorch/nvfp4/test_nvfp4_quantize_exact.py test and calls native
# quantize-dequantize because FlashInfer's per-tensor contract differs.
@pytest.fixture(scope="module", autouse=True)
def _select_local_cuda_device() -> None:
    """Keep torchrun workers on their assigned GPUs without initializing collectives."""
    if torch.cuda.is_available() and "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


NVFP4_QDQ_SHAPES = [
    # Minimum-K and odd-row cases absent from FlashInfer's swizzled-layout matrix.
    (1, 16),
    (1, 32),
    (3, 48),
    # FlashInfer strict-test shapes and both TE BF16 dispatch routes after M padding.
    (1, 64),
    (3, 128),
    (16, 64),
    (31, 128),
    (32, 128),
    (128, 64),
    (128, 1024),
    (256, 256),
    (1024, 2048),
]


NVFP4_QDQ_CONFIGS = [pytest.param(NVFP4QDQConfig(), id="nvfp4")]
for _error_mode in (NVFP4QDQErrorMode.MAE, NVFP4QDQErrorMode.MSE):
    for _e4m3_max in (448, 256):
        for _error_use_fast_math in (False, True):
            NVFP4_QDQ_CONFIGS.append(
                pytest.param(
                    NVFP4QDQConfig(
                        use_4over6=True,
                        e4m3_max=_e4m3_max,
                        error_mode=_error_mode,
                        error_use_fast_math=_error_use_fast_math,
                    ),
                    id=(
                        f"4over6-{_error_mode.name.lower()}-e4m3-{_e4m3_max}-"
                        f"{'fp16-error' if _error_use_fast_math else 'exact-error'}"
                    ),
                )
            )


def _make_qdq_input(shape: tuple[int, int], dtype: torch.dtype, init_data: str) -> torch.Tensor:
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    m, n = shape
    if init_data == "random":
        x = torch.randn(shape, dtype=dtype, device="cuda")
        if m > 1:
            x[0].zero_()
        return x
    if init_data == "boundary":
        base = torch.linspace(-12.0, 12.0, steps=n // 2, dtype=torch.float32, device="cuda")
        eps = torch.full_like(base, 1e-3)
        eps = torch.maximum(eps, torch.full_like(base, 1e-4))
        row = torch.empty(n, dtype=torch.float32, device="cuda")
        row[0::2] = base - eps
        row[1::2] = base + eps
        return row.unsqueeze(0).repeat(m, 1).to(dtype=dtype)
    if init_data == "zeros":
        # Alternate signed zeros so the integer-view equality below exercises
        # TE's E2M1 sign-bit contract for zero-amax blocks.
        return torch.tensor([-0.0, 0.0], dtype=torch.float32, device="cuda").repeat(m, n // 2).to(dtype=dtype)
    if init_data == "maxes":
        return torch.full(shape, torch.finfo(dtype).max, dtype=dtype, device="cuda")
    raise ValueError(f"Unknown init_data: {init_data}")


def _make_te_qdq_quantizer(config: NVFP4QDQConfig):
    return te.NVFP4Quantizer(
        rowwise=True,
        columnwise=False,
        with_amax_reduction=False,
        with_rht=False,
        with_post_rht_amax=False,
        with_2d_quantization=False,
        stochastic_rounding=False,
        row_scaled_nvfp4=False,
        nvfp4_use_4over6=config.use_4over6,
        nvfp4_e4m3_max=config.e4m3_max,
        nvfp4_4over6_err_mode=config.error_mode.name,
        with_random_sign_mask=False,
    )


def _te_qdq_reference(x: torch.Tensor, config: NVFP4QDQConfig) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    padded_m = ((m + 15) // 16) * 16
    if padded_m == m:
        x_padded = x.contiguous()
    else:
        padding = torch.zeros((padded_m - m, n), dtype=x.dtype, device=x.device)
        x_padded = torch.cat((x.contiguous(), padding), dim=0)

    quantized = _make_te_qdq_quantizer(config).quantize(x_padded)
    reference = quantized.dequantize(dtype=x.dtype)[:m, :n].contiguous()
    assert quantized._amax_rowwise is not None
    return reference, quantized._amax_rowwise.reshape(1)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("shape", NVFP4_QDQ_SHAPES, ids=lambda shape: f"{shape[0]}x{shape[1]}")
@pytest.mark.parametrize("init_data", ["random", "boundary", "zeros", "maxes"])
@pytest.mark.parametrize("config", NVFP4_QDQ_CONFIGS)
@torch.inference_mode()
def test_fused_nvfp4_qdq_is_bit_exact_with_te(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    shape: tuple[int, int],
    init_data: str,
    config: NVFP4QDQConfig,
) -> None:
    """Cover BF16/FP16 x shapes x data patterns x the full supported feature matrix."""
    monkeypatch.setenv("NVTE_USE_FAST_MATH", "0")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH", "1" if config.error_use_fast_math else "0")
    x = _make_qdq_input(shape, dtype, init_data)
    amax = compute_nvfp4_amax(x)
    expected, te_amax = _te_qdq_reference(x, config)
    actual = fused_nvfp4_qdq(x, amax, config)

    assert torch.equal(amax.reshape(1).view(torch.int32), te_amax.view(torch.int32))
    # Integer views distinguish signed zero; tolerance-zero floating comparison does not.
    actual_bits = actual.view(torch.uint16)
    expected_bits = expected.view(torch.uint16)
    assert torch.equal(
        actual_bits, expected_bits
    ), f"bit mismatch count: {torch.count_nonzero(actual_bits != expected_bits).item()}"
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_fused_nvfp4_qdq_uses_straight_through_gradient_and_preserves_main_grad() -> None:
    x = torch.randn((3, 32), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    main_grad = torch.empty_like(x)
    x.main_grad = main_grad
    output = fake_nvfp4_quantization_ste(x, NVFP4QDQConfig())
    output.backward(torch.ones_like(output))

    torch.testing.assert_close(x.grad, torch.ones_like(x), rtol=0.0, atol=0.0)
    assert output.main_grad is main_grad


@pytest.mark.parametrize(
    ("four_over_six_scope", "e4m3_256_scope", "expected_enabled", "expected_max"),
    [
        (
            four_over_six_scope,
            e4m3_256_scope,
            four_over_six_scope in ("weights", "all"),
            expected_max,
        )
        for four_over_six_scope in ("none", "activations", "weights", "all")
        for e4m3_256_scope in ("none", "activations", "weights", "all")
        for expected_max in [
            256 if four_over_six_scope in ("weights", "all") and e4m3_256_scope in ("weights", "all") else 448
        ]
    ],
)
@pytest.mark.parametrize(
    ("error_mode", "error_use_fast_math"), [("MAE", False), ("MAE", True), ("MSE", False), ("MSE", True)]
)
def test_current_nvfp4_qdq_config_maps_full_latest_te_env_contract(
    monkeypatch: pytest.MonkeyPatch,
    four_over_six_scope: str,
    e4m3_256_scope: str,
    expected_enabled: bool,
    expected_max: int,
    error_mode: str,
    error_use_fast_math: bool,
) -> None:
    monkeypatch.setenv("NVTE_USE_FAST_MATH", "0")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6", four_over_six_scope)
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_E4M3_USE_256", e4m3_256_scope)
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_MODE", error_mode)
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH", "1" if error_use_fast_math else "0")
    config = current_nvfp4_qdq_config()
    assert config.use_4over6 is expected_enabled
    assert config.e4m3_max == expected_max
    assert config.error_mode is NVFP4QDQErrorMode[error_mode]
    # The latest TE meaning is FP16-rounded candidate error, not a general
    # instruction-level fast-math toggle.
    assert config.error_use_fast_math is (expected_enabled and error_use_fast_math)


@pytest.mark.parametrize("legacy_scope", ["inputs", "gradients"])
def test_current_nvfp4_qdq_config_rejects_stale_te_scopes(monkeypatch: pytest.MonkeyPatch, legacy_scope: str) -> None:
    monkeypatch.setenv("NVTE_USE_FAST_MATH", "0")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6", legacy_scope)
    with pytest.raises(ValueError, match="activations"):
        current_nvfp4_qdq_config()


def test_current_nvfp4_qdq_config_rejects_quant_fast_math(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVTE_USE_FAST_MATH", "1")
    with pytest.raises(ValueError, match="NVTE_USE_FAST_MATH=0"):
        current_nvfp4_qdq_config()


@pytest.mark.parametrize(
    "flag_name",
    ["NVTE_USE_FAST_MATH", "NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH"],
)
def test_current_nvfp4_qdq_config_rejects_non_numeric_bool_flags(
    monkeypatch: pytest.MonkeyPatch, flag_name: str
) -> None:
    monkeypatch.setenv("NVTE_USE_FAST_MATH", "0")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6", "none")
    monkeypatch.setenv(flag_name, "true")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        current_nvfp4_qdq_config()


@pytest.mark.parametrize("fuse_wgrad", [False, True], ids=["unfused", "fused"])
def test_te_grouped_linear_real_discrete_weight_qdq_and_backward(
    monkeypatch: pytest.MonkeyPatch,
    fuse_wgrad: bool,
) -> None:
    from megatron.core.extensions import transformer_engine as te_extension
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig

    group_count, rows, columns = 3, 2, 32
    monkeypatch.setenv("NVTE_USE_FAST_MATH", "0")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6", "none")
    monkeypatch.delenv("NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM", raising=False)
    monkeypatch.setenv("OPEN_TRAINING_INT4_FAKE_QAT_FLAG", "0")
    monkeypatch.setenv("OPEN_TRAINING_NVFP4_FAKE_QAT_FLAG", "1")
    config = TransformerConfig(
        num_layers=1,
        hidden_size=columns,
        num_attention_heads=1,
        params_dtype=torch.bfloat16,
        gradient_accumulation_fusion=fuse_wgrad,
        moe_single_grouped_weight=False,
    )
    pg_collection = ProcessGroupCollection()
    pg_collection.expt_tp = None
    layer = te_extension.TEGroupedLinear(
        num_gemms=group_count,
        input_size=columns,
        output_size=rows,
        parallel_mode=None,
        config=config,
        init_method=config.init_method,
        bias=False,
        skip_bias_add=False,
        is_expert=True,
        pg_collection=pg_collection,
    )

    assert layer.fuse_wgrad_accumulation is fuse_wgrad
    assert not getattr(layer, "single_grouped_weight", False)
    assert getattr(layer, "weight", None) is None
    weights = [getattr(layer, f"weight{group_idx}") for group_idx in range(group_count)]
    assert set(dict(layer.named_parameters())) == {f"weight{group_idx}" for group_idx in range(group_count)}

    actual_weights = te_extension.TEGroupedLinear._get_weight_tensors(layer)
    qdq_config = current_nvfp4_qdq_config()
    expected_weights = [_te_qdq_reference(weight, qdq_config)[0] for weight in weights]

    assert len(actual_weights) == group_count
    assert all(weight.requires_grad for weight in actual_weights)
    assert all(
        torch.equal(actual.view(torch.uint16), expected.view(torch.uint16))
        for actual, expected in zip(actual_weights, expected_weights, strict=False)
    )

    # Native TE operating on the same rounded weights is the fused/unfused reference.
    reference = te.GroupedLinear(
        group_count, columns, rows, bias=False, params_dtype=torch.bfloat16, fuse_wgrad_accumulation=fuse_wgrad
    )
    reference_weights = list(reference.parameters())
    with torch.no_grad():
        for param, rounded in zip(reference_weights, expected_weights, strict=True):
            param.copy_(rounded)
    original_weights = [weight.detach().clone() for weight in weights]

    ready = []

    def ddp_post_hook(param):
        # Match Megatron's post-accumulate hook, including its overlap readiness requirement.
        assert param.grad is not None
        if not param.grad_added_to_main_grad or param.zero_out_wgrad:
            param.main_grad.add_(param.grad)
        param.grad = None
        ready.append(id(param))

    for index, (weight, ref_weight) in enumerate(zip(weights, reference_weights, strict=True)):
        for param in (weight, ref_weight):
            param.main_grad = torch.zeros_like(param, dtype=torch.float32)
            param.grad_added_to_main_grad = False
            param.zero_out_wgrad = index == 0
            param.register_post_accumulate_grad_hook(ddp_post_hook)

    expected_ready = sorted(id(param) for param in weights + reference_weights)
    for microbatch, m_splits in enumerate(([2, 1, 3], [1, 3, 2])):
        ready.clear()
        # Each BF16 product (129/128)^2 has bits below BF16 precision.
        inp = torch.full((sum(m_splits), columns), 129 / 128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        ref_inp = inp.detach().clone().requires_grad_()
        output, bias = layer(inp, m_splits)
        ref_output = reference(ref_inp, m_splits, is_first_microbatch=(microbatch == 0))
        assert bias is None
        assert torch.equal(output, ref_output)
        grad_output = torch.full_like(output, 129 / 128)
        output.backward(grad_output)
        ref_output.backward(grad_output)

        assert sorted(ready) == expected_ready
        assert torch.equal(inp.grad, ref_inp.grad)
        for weight, ref_weight, original in zip(weights, reference_weights, original_weights, strict=True):
            assert torch.equal(weight, original)
            assert torch.equal(weight.main_grad, ref_weight.main_grad)
        if microbatch == 0:
            expected = (129 / 128) ** 2
            if not fuse_wgrad:
                expected = torch.tensor(expected, dtype=torch.bfloat16).item()
            assert torch.all(weights[1].main_grad == expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fused_nvfp4_qdq_rejects_unsupported_input_dtype(dtype: torch.dtype) -> None:
    x = torch.randn((2, 16), dtype=dtype, device="cuda")
    with pytest.raises(TypeError, match="supports BF16 and FP16"):
        fused_nvfp4_qdq(x, x.abs().amax().float(), NVFP4QDQConfig())


def test_fused_nvfp4_qdq_rejects_non_block_aligned_k() -> None:
    x = torch.randn((2, 17), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="K divisible by 16"):
        fused_nvfp4_qdq(x, compute_nvfp4_amax(x), NVFP4QDQConfig())


def test_fused_nvfp4_qdq_rejects_misaligned_contiguous_storage() -> None:
    storage = torch.randn(33, dtype=torch.bfloat16, device="cuda")
    x = storage[1:].view(2, 16)
    assert x.is_contiguous()
    assert x.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte-aligned"):
        fused_nvfp4_qdq(x, compute_nvfp4_amax(x), NVFP4QDQConfig())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_fused_nvfp4_qdq_uses_and_restores_non_current_device() -> None:
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        pytest.skip("Run the cross-device state test in a dedicated single process")
    primary_device = torch.cuda.current_device()
    secondary_device = (primary_device + 1) % torch.cuda.device_count()
    with torch.cuda.device(primary_device):
        with torch.cuda.device(secondary_device):
            x = _make_qdq_input((3, 32), torch.bfloat16, "boundary")
            amax = compute_nvfp4_amax(x)
            expected, _ = _te_qdq_reference(x, NVFP4QDQConfig())

        assert torch.cuda.current_device() == primary_device
        actual = fused_nvfp4_qdq(x, amax, NVFP4QDQConfig())
        assert torch.cuda.current_device() == primary_device

    assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16))


class TestNVFP4FakeQATAdapter:
    def test_disabled_path_returns_original_list(self, monkeypatch: pytest.MonkeyPatch) -> None:
        weights = [torch.nn.Parameter(torch.empty(4, 16))]
        monkeypatch.setenv(nvfp4_qat.NVFP4_FAKE_QAT_FLAG, "0")

        actual = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(weights)

        assert actual is weights

    def test_enabled_path_resolves_config_once_and_maps_arbitrary_weight_count(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        weights = [torch.nn.Parameter(torch.empty(4, 16)) for _ in range(3)]
        expected = [torch.empty_like(weight) for weight in weights]
        qdq_config = object()
        config_calls = 0
        calls = []
        fake_module = ModuleType("miles.kernels.quant.nvfp4_qdq")

        def current_config():
            nonlocal config_calls
            config_calls += 1
            return qdq_config

        def fake_qdq(weight, config):
            calls.append((weight, config))
            return expected[len(calls) - 1]

        fake_module.current_nvfp4_qdq_config = current_config
        fake_module.fake_nvfp4_quantization_ste = fake_qdq
        monkeypatch.setitem(sys.modules, "miles.kernels.quant.nvfp4_qdq", fake_module)
        monkeypatch.setenv(nvfp4_qat.NVFP4_FAKE_QAT_FLAG, "1")

        actual = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(weights)

        assert config_calls == 1
        assert len(actual) == len(weights)
        assert all(value is expected_value for value, expected_value in zip(actual, expected, strict=False))
        assert all(weight is call[0] for weight, call in zip(weights, calls, strict=False))
        assert all(call[1] is qdq_config for call in calls)

    def test_amax_cache_reuses_amax_across_microbatches_invalidates_on_mutation_and_avoids_strong_refs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        weights = [torch.nn.Parameter(torch.ones(4, 16, dtype=torch.bfloat16) * (i + 1)) for i in range(3)]
        ephemeral = torch.ones(4, 16, dtype=torch.bfloat16)
        ephemeral_ref = weakref.ref(ephemeral)
        qdq_config = object()
        config_calls = 0
        amax_calls: list[list[int]] = []
        qdq_calls: list[tuple[int, object, torch.Tensor]] = []
        fake_module = ModuleType("miles.kernels.quant.nvfp4_qdq")

        def current_config():
            nonlocal config_calls
            config_calls += 1
            return qdq_config

        def compute_amaxes(xs):
            amax_calls.append([id(x) for x in xs])
            return [torch.linalg.vector_norm(x.detach(), ord=float("inf"), dtype=torch.float32) for x in xs]

        def fake_qdq(weight, config, *, amax=None):
            qdq_calls.append((id(weight), config, amax))
            return weight

        fake_module.current_nvfp4_qdq_config = current_config
        fake_module.compute_nvfp4_amaxes = compute_amaxes
        fake_module.fake_nvfp4_quantization_ste = fake_qdq
        monkeypatch.setitem(sys.modules, "miles.kernels.quant.nvfp4_qdq", fake_module)

        # Disabled flag short-circuits inside the cache context without resolving config.
        monkeypatch.setenv(nvfp4_qat.NVFP4_FAKE_QAT_FLAG, "0")
        with nvfp4_qat.nvfp4_fake_qat_amax_cache():
            assert nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(weights) is weights
            assert config_calls == 0

        monkeypatch.setenv(nvfp4_qat.NVFP4_FAKE_QAT_FLAG, "1")
        with nvfp4_qat.nvfp4_fake_qat_amax_cache():
            nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors([*weights, ephemeral])
            del ephemeral
            gc.collect()
            # Cache holds only weak references to weight tensors.
            assert ephemeral_ref() is None

            # Nested cache context reuses the enclosing pass cache and exact FP32 amax tensors.
            with nvfp4_qat.nvfp4_fake_qat_amax_cache():
                nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(weights)
            assert config_calls == 1
            assert len(amax_calls) == 1
            assert len(amax_calls[0]) == 4
            first_amaxes = [call[2] for call in qdq_calls[:3]]
            second_amaxes = [call[2] for call in qdq_calls[4:7]]
            assert all(a is b for a, b in zip(first_amaxes, second_amaxes, strict=True))

            # In-place mutation increments _version and invalidates only that tensor.
            with torch.no_grad():
                weights[1].mul_(3.0)
            nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(weights)
            assert len(amax_calls) == 2
            assert amax_calls[1] == [id(weights[1])]
            assert qdq_calls[-2][2].item() == pytest.approx(6.0)

        # Cache clears unconditionally on exception as well as normal exit.
        with pytest.raises(RuntimeError, match="boom"):
            with nvfp4_qat.nvfp4_fake_qat_amax_cache():
                nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(weights)
                raise RuntimeError("boom")
        assert nvfp4_qat._AMAX_CACHE_VAR.get() is None

        with nvfp4_qat.nvfp4_fake_qat_amax_cache():
            nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(weights)
        assert config_calls == 3
        assert len(amax_calls) == 4
        assert len(amax_calls[3]) == 3

    def test_cached_and_batched_qdq_match_uncached_bit_exactly_on_gpu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from miles.kernels.quant.nvfp4_qdq import compute_nvfp4_amaxes

        torch.manual_seed(7)
        weights = [
            torch.nn.Parameter(torch.randn(128, 256, device="cuda", dtype=torch.bfloat16) * (i + 1)) for i in range(6)
        ]
        # Verify batched foreach infinity norm matches per-tensor vector_norm bit-exactly.
        batched = compute_nvfp4_amaxes(weights)
        singles = [compute_nvfp4_amax(w) for w in weights]
        for b, s in zip(batched, singles, strict=True):
            assert b.dtype == torch.float32
            assert torch.equal(b.view(torch.int32), s.view(torch.int32))

        monkeypatch.setenv(nvfp4_qat.NVFP4_FAKE_QAT_FLAG, "1")
        for env_overrides in (
            {"NVTE_NVFP4_4OVER6": "none"},
            {
                "NVTE_NVFP4_4OVER6": "all",
                "NVTE_NVFP4_4OVER6_E4M3_USE_256": "none",
                "NVTE_NVFP4_4OVER6_ERR_MODE": "MSE",
                "NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH": "1",
            },
        ):
            for key, value in env_overrides.items():
                monkeypatch.setenv(key, value)
            uncached = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(weights)
            with nvfp4_qat.nvfp4_fake_qat_amax_cache():
                cached_first = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(weights)
                cached_second = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(weights)
                with torch.no_grad():
                    cached_no_grad = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(weights)

            for ref, c1, c2, cng in zip(uncached, cached_first, cached_second, cached_no_grad, strict=True):
                assert torch.equal(c1.detach().view(torch.uint16), ref.detach().view(torch.uint16))
                assert torch.equal(c2.detach().view(torch.uint16), ref.detach().view(torch.uint16))
                assert torch.equal(cng.view(torch.uint16), ref.detach().view(torch.uint16))
                assert c1.requires_grad and c2.requires_grad
                assert not cng.requires_grad

    def test_cached_batch_plan_invalidates_on_mutation_storage_swap_and_avoids_strong_refs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(nvfp4_qat.NVFP4_FAKE_QAT_FLAG, "1")
        monkeypatch.setenv("NVTE_USE_FAST_MATH", "0")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6", "weights")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_E4M3_USE_256", "none")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MSE")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH", "1")
        cfg = current_nvfp4_qdq_config()

        torch.manual_seed(11)
        weights = [torch.nn.Parameter(torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)) for _ in range(10)]
        ephemeral = [torch.randn(32, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        ephemeral_refs = [weakref.ref(t) for t in ephemeral]

        with nvfp4_qat.nvfp4_fake_qat_amax_cache():
            nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(ephemeral)
            del ephemeral
            gc.collect()
            assert all(ref() is None for ref in ephemeral_refs)

            # mb0 uses chunked inline; mb1 lazily materializes meta_dev; mb2 reuses meta_dev.
            out0 = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(weights)
            state = nvfp4_qat._AMAX_CACHE_VAR.get()
            group_key = tuple(map(id, weights))
            assert state is not None and group_key in state.plans
            assert state.plans[group_key].plan.meta_ptr == 0

            out1 = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(weights)
            assert state.plans[group_key].plan.meta_ptr != 0
            out2 = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(weights)

            refs = [_te_qdq_reference(w.detach(), cfg)[0] for w in weights]
            for ref, a0, a1, a2 in zip(refs, out0, out1, out2, strict=True):
                assert torch.equal(a0.detach().view(torch.uint16), ref.view(torch.uint16))
                assert torch.equal(a1.detach().view(torch.uint16), ref.view(torch.uint16))
                assert torch.equal(a2.detach().view(torch.uint16), ref.view(torch.uint16))

            # In-place mutation invalidates the cached batch plan and recomputes.
            with torch.no_grad():
                weights[3].mul_(2.5)
            out_mut = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(weights)
            ref_mut = _te_qdq_reference(weights[3].detach(), cfg)[0]
            assert torch.equal(out_mut[3].detach().view(torch.uint16), ref_mut.view(torch.uint16))

            # Replacing .data (data_ptr swap without _version bump) also invalidates.
            weights[5].data = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16) * 4.0
            out_swap = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(weights)
            ref_swap = _te_qdq_reference(weights[5].detach(), cfg)[0]
            assert torch.equal(out_swap[5].detach().view(torch.uint16), ref_swap.view(torch.uint16))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("num_experts", [1, 4, 8, 12], ids=lambda e: f"e{e}")
@pytest.mark.parametrize(
    "config",
    [
        NVFP4QDQConfig(),
        NVFP4QDQConfig(use_4over6=True, e4m3_max=448, error_mode=NVFP4QDQErrorMode.MSE, error_use_fast_math=True),
        NVFP4QDQConfig(use_4over6=True, e4m3_max=256, error_mode=NVFP4QDQErrorMode.MAE, error_use_fast_math=True),
        NVFP4QDQConfig(use_4over6=True, e4m3_max=448, error_mode=NVFP4QDQErrorMode.MSE, error_use_fast_math=False),
    ],
    ids=["nvfp4", "4over6-mse-448-fp16", "4over6-mae-256-fp16", "4over6-mse-448-exact"],
)
@torch.inference_mode()
def test_fused_nvfp4_qdq_list_matches_te_bit_exactly(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    num_experts: int,
    config: NVFP4QDQConfig,
) -> None:
    monkeypatch.setenv("NVTE_USE_FAST_MATH", "0")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH", "1" if config.error_use_fast_math else "0")
    torch.manual_seed(123)
    weights = [torch.randn((33, 64), dtype=dtype, device="cuda") * (i + 0.5) for i in range(num_experts)]
    # Exercise signed-zero preservation inside a batched launch on the last expert.
    weights[-1] = _make_qdq_input((33, 64), dtype, "zeros")
    amaxes = compute_nvfp4_amaxes(weights)
    actuals = fused_nvfp4_qdq_list(weights, amaxes, config)
    assert len(actuals) == num_experts
    for w, actual, amax in zip(weights, actuals, amaxes, strict=True):
        expected, te_amax = _te_qdq_reference(w, config)
        assert torch.equal(amax.reshape(1).view(torch.int32), te_amax.view(torch.int32))
        assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16))


@torch.inference_mode()
def test_fused_nvfp4_qdq_list_handles_heterogeneous_empty_and_length_mismatch() -> None:
    cfg = NVFP4QDQConfig(use_4over6=True, e4m3_max=448, error_mode=NVFP4QDQErrorMode.MSE, error_use_fast_math=True)
    assert fused_nvfp4_qdq_list([], [], cfg) == []
    assert fake_nvfp4_quantization_ste_list([], cfg) == []
    xs = [
        torch.randn((16, 32), dtype=torch.bfloat16, device="cuda"),
        torch.randn((32, 64), dtype=torch.bfloat16, device="cuda"),
    ]
    amaxes = compute_nvfp4_amaxes(xs)
    outs = fused_nvfp4_qdq_list(xs, amaxes, cfg)
    for x, amax, out in zip(xs, amaxes, outs, strict=True):
        assert torch.equal(out.view(torch.uint16), fused_nvfp4_qdq(x, amax, cfg).view(torch.uint16))
    with pytest.raises(ValueError, match="Expected equal counts"):
        fused_nvfp4_qdq_list(xs, amaxes[:1], cfg)
    with pytest.raises(ValueError, match="Expected equal counts"):
        fake_nvfp4_quantization_ste_list(xs, cfg, amaxes=amaxes[:1])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@torch.no_grad()
def test_fused_nvfp4_qdq_16byte_aligned_fallback_is_bit_exact(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    monkeypatch.setenv("NVTE_USE_FAST_MATH", "0")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6", "weights")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_E4M3_USE_256", "none")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MSE")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH", "1")
    monkeypatch.setenv(nvfp4_qat.NVFP4_FAKE_QAT_FLAG, "1")
    cfg = current_nvfp4_qdq_config()

    torch.manual_seed(17)
    storages = [torch.randn(16 * 32 + 8, dtype=dtype, device="cuda") for _ in range(10)]
    xs = [s[8:].view(16, 32) for s in storages]
    assert all(x.is_contiguous() and (x.data_ptr() % 16 == 0) and (x.data_ptr() % 32 == 16) for x in xs)

    amaxes = compute_nvfp4_amaxes(xs)
    refs = [_te_qdq_reference(x, cfg) for x in xs]
    # Single-tensor align32=False
    out0 = fused_nvfp4_qdq(xs[0], amaxes[0], cfg)
    assert torch.equal(out0.view(torch.uint16), refs[0][0].view(torch.uint16))
    # Batched inline (E=4) align32=False
    outs_inline = fused_nvfp4_qdq_list(xs[:4], amaxes[:4], cfg)
    for actual, (expected, te_amax), amax in zip(outs_inline, refs[:4], amaxes[:4], strict=True):
        assert torch.equal(amax.reshape(1).view(torch.int32), te_amax.view(torch.int32))
        assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16))
    # Batched meta_dev (E=10, 2nd forward) align32=False
    with nvfp4_qat.nvfp4_fake_qat_amax_cache():
        nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(xs)
        outs_meta = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(xs)
    for actual, (expected, _) in zip(outs_meta, refs, strict=True):
        assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16))
    # Inference-mode tensors safely bypass version-tracked caching without failing.
    with torch.inference_mode(), nvfp4_qat.nvfp4_fake_qat_amax_cache():
        inf_xs = [x.clone() for x in xs[:4]]
        outs_inf = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(inf_xs)
    for actual, (expected, _) in zip(outs_inf, refs[:4], strict=True):
        assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("num_experts", [1, 4, 10], ids=lambda e: f"e{e}")
@torch.inference_mode()
def test_compute_nvfp4_amaxes_matches_torch_vector_norm_including_edge_cases(
    dtype: torch.dtype, num_experts: int
) -> None:
    torch.manual_seed(99)
    # Cover single-block (<256 threads), multi-CTA atomic reduction, signed zero, subnormal, inf, and NaN.
    for shape in ((1, 16), (256, 256)):
        xs = [torch.randn(shape, dtype=dtype, device="cuda") * (i + 1) for i in range(num_experts)]
        actuals = compute_nvfp4_amaxes(xs)
        for x, actual in zip(xs, actuals, strict=True):
            ref = torch.linalg.vector_norm(x, ord=float("inf"), dtype=torch.float32)
            assert actual.dtype == torch.float32
            assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))

    # Special IEEE-754 values in one batch (0x0001 / 0x8001 are ±smallest subnormal in BF16 and FP16)
    subnormal = torch.full((16, 32), 0x0001, dtype=torch.uint16, device="cuda").view(dtype).clone()
    subnormal.view(torch.uint16)[0, 0] = 0x8001
    specials = [
        torch.full((16, 32), -0.0, dtype=dtype, device="cuda"),
        subnormal,
        torch.full((16, 32), -torch.finfo(dtype).max, dtype=dtype, device="cuda"),
        torch.full((16, 32), float("-inf"), dtype=dtype, device="cuda"),
    ]
    amaxes = compute_nvfp4_amaxes(specials)
    for x, actual in zip(specials, amaxes, strict=True):
        ref = torch.linalg.vector_norm(x, ord=float("inf"), dtype=torch.float32)
        assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))

    # NaN propagation (including negative NaN) across multiple blocks
    nan_batch = [torch.zeros((64, 64), dtype=dtype, device="cuda") for _ in range(num_experts)]
    nan_batch[-1][47, 19] = float("nan")
    nan_batch[-1][12, 3] = -float("nan")
    nan_amaxes = compute_nvfp4_amaxes(nan_batch)
    for i, actual in enumerate(nan_amaxes):
        if i == num_experts - 1:
            assert torch.isnan(actual)
        else:
            assert actual.view(torch.int32).item() == 0


def test_fake_nvfp4_quantization_ste_list_mixed_requires_grad_and_main_grad() -> None:
    cfg = NVFP4QDQConfig(use_4over6=True, e4m3_max=448, error_mode=NVFP4QDQErrorMode.MSE, error_use_fast_math=True)
    flags = [True, False, True, False]
    xs = [torch.randn((16, 32), dtype=torch.bfloat16, device="cuda", requires_grad=flag) for flag in flags]
    main_grads = {}
    for idx in (0, 2):
        mg = torch.empty_like(xs[idx])
        xs[idx].main_grad = mg
        main_grads[idx] = mg

    outs = fake_nvfp4_quantization_ste_list(xs, cfg)
    assert [o.requires_grad for o in outs] == flags
    assert outs[0].main_grad is main_grads[0]
    assert outs[2].main_grad is main_grads[2]
    assert not hasattr(outs[1], "main_grad")

    grad0 = torch.randn_like(outs[0])
    grad2 = torch.randn_like(outs[2])
    torch.autograd.backward([outs[0], outs[2]], [grad0, grad2])
    torch.testing.assert_close(xs[0].grad, grad0, rtol=0.0, atol=0.0)
    torch.testing.assert_close(xs[2].grad, grad2, rtol=0.0, atol=0.0)
    assert xs[1].grad is None and xs[3].grad is None


@pytest.mark.parametrize("fuse_wgrad", [False, True], ids=["unfused", "fused"])
def test_te_grouped_linear_with_amax_cache_4over6_across_microbatches(
    monkeypatch: pytest.MonkeyPatch,
    fuse_wgrad: bool,
) -> None:
    from megatron.core.extensions import transformer_engine as te_extension
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig

    group_count, rows, columns = 4, 16, 32
    monkeypatch.setenv("NVTE_USE_FAST_MATH", "0")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6", "weights")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_E4M3_USE_256", "none")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MSE")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH", "1")
    monkeypatch.delenv("NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM", raising=False)
    monkeypatch.setenv("OPEN_TRAINING_INT4_FAKE_QAT_FLAG", "0")
    monkeypatch.setenv("OPEN_TRAINING_NVFP4_FAKE_QAT_FLAG", "1")
    config = TransformerConfig(
        num_layers=1,
        hidden_size=columns,
        num_attention_heads=1,
        params_dtype=torch.bfloat16,
        gradient_accumulation_fusion=fuse_wgrad,
        moe_single_grouped_weight=False,
    )
    pg_collection = ProcessGroupCollection()
    pg_collection.expt_tp = None
    layer = te_extension.TEGroupedLinear(
        num_gemms=group_count,
        input_size=columns,
        output_size=rows,
        parallel_mode=None,
        config=config,
        init_method=config.init_method,
        bias=False,
        skip_bias_add=False,
        is_expert=True,
        pg_collection=pg_collection,
    )
    weights = [getattr(layer, f"weight{i}") for i in range(group_count)]
    qdq_config = current_nvfp4_qdq_config()
    expected_weights = [_te_qdq_reference(weight, qdq_config)[0] for weight in weights]

    reference = te.GroupedLinear(
        group_count, columns, rows, bias=False, params_dtype=torch.bfloat16, fuse_wgrad_accumulation=fuse_wgrad
    )
    reference_weights = list(reference.parameters())
    with torch.no_grad():
        for param, rounded in zip(reference_weights, expected_weights, strict=True):
            param.copy_(rounded)
    original_weights = [weight.detach().clone() for weight in weights]

    ready: list[int] = []

    def ddp_post_hook(param):
        assert param.grad is not None
        if not param.grad_added_to_main_grad or param.zero_out_wgrad:
            param.main_grad.add_(param.grad)
        param.grad = None
        ready.append(id(param))

    for index, (weight, ref_weight) in enumerate(zip(weights, reference_weights, strict=True)):
        for param in (weight, ref_weight):
            param.main_grad = torch.zeros_like(param, dtype=torch.float32)
            param.grad_added_to_main_grad = False
            param.zero_out_wgrad = index == 0
            param.register_post_accumulate_grad_hook(ddp_post_hook)

    expected_ready = sorted(id(param) for param in weights + reference_weights)
    with nvfp4_qat.nvfp4_fake_qat_amax_cache():
        for microbatch, m_splits in enumerate(([2, 1, 3, 2], [1, 3, 2, 1], [2, 2, 1, 2])):
            ready.clear()
            inp = torch.randn((sum(m_splits), columns), dtype=torch.bfloat16, device="cuda", requires_grad=True)
            ref_inp = inp.detach().clone().requires_grad_()
            output, bias = layer(inp, m_splits)
            ref_output = reference(ref_inp, m_splits, is_first_microbatch=(microbatch == 0))
            assert bias is None
            assert torch.equal(output, ref_output)
            grad_output = torch.randn_like(output)
            output.backward(grad_output)
            ref_output.backward(grad_output)

            assert sorted(ready) == expected_ready
            assert torch.equal(inp.grad, ref_inp.grad)
            for weight, ref_weight, original in zip(weights, reference_weights, original_weights, strict=True):
                assert torch.equal(weight, original)
                assert torch.equal(weight.main_grad, ref_weight.main_grad)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_batched_nvfp4_qdq_and_amax_restore_non_current_device(monkeypatch: pytest.MonkeyPatch) -> None:
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        pytest.skip("Run the cross-device state test in a dedicated single process")
    monkeypatch.setenv(nvfp4_qat.NVFP4_FAKE_QAT_FLAG, "1")
    monkeypatch.setenv("NVTE_USE_FAST_MATH", "0")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6", "weights")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_E4M3_USE_256", "none")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MSE")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH", "1")
    cfg = current_nvfp4_qdq_config()

    primary_device = torch.cuda.current_device()
    secondary_device = (primary_device + 1) % torch.cuda.device_count()
    with torch.cuda.device(primary_device):
        with torch.cuda.device(secondary_device):
            xs = [torch.randn((16, 32), dtype=torch.bfloat16, device=f"cuda:{secondary_device}") for _ in range(10)]
            refs = [_te_qdq_reference(x, cfg)[0] for x in xs]

        assert torch.cuda.current_device() == primary_device
        amaxes = compute_nvfp4_amaxes(xs)
        assert torch.cuda.current_device() == primary_device
        outs_list = fused_nvfp4_qdq_list(xs, amaxes, cfg)
        assert torch.cuda.current_device() == primary_device
        with nvfp4_qat.nvfp4_fake_qat_amax_cache():
            nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(xs)
            outs_cached = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(xs)
        assert torch.cuda.current_device() == primary_device

    for expected, a_list, a_cached in zip(refs, outs_list, outs_cached, strict=True):
        assert a_list.device.index == secondary_device
        assert a_cached.device.index == secondary_device
        assert torch.equal(a_list.view(torch.uint16), expected.view(torch.uint16))
        assert torch.equal(a_cached.view(torch.uint16), expected.view(torch.uint16))


@pytest.mark.parametrize(
    "num_experts,warmups", [(4, 1), (10, 1), (10, 2)], ids=["e4-inline", "e10-chunked", "e10-meta"]
)
def test_batched_nvfp4_qdq_cuda_graph_capture_safe(
    monkeypatch: pytest.MonkeyPatch, num_experts: int, warmups: int
) -> None:
    monkeypatch.setenv(nvfp4_qat.NVFP4_FAKE_QAT_FLAG, "1")
    monkeypatch.setenv("NVTE_USE_FAST_MATH", "0")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6", "weights")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_E4M3_USE_256", "none")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MSE")
    monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH", "1")
    cfg = current_nvfp4_qdq_config()

    torch.manual_seed(31)
    xs = [torch.randn((32, 64), dtype=torch.bfloat16, device="cuda") for _ in range(num_experts)]
    refs = [_te_qdq_reference(x, cfg)[0] for x in xs]

    with nvfp4_qat.nvfp4_fake_qat_amax_cache(), torch.no_grad():
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for _ in range(warmups):
                nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(xs)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured_outs = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(xs)
        graph.replay()
        torch.cuda.synchronize()

    for actual, expected in zip(captured_outs, refs, strict=True):
        assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16))


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
