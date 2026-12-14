from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("mbridge")
from miles_plugins.mbridge.kimi_k3 import KimiK3Bridge  # noqa: E402


@pytest.mark.parametrize("name", ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight", "A_log", "dt_bias"))
def test_kda_state_stays_fp32_against_the_bridge_dtype(name):
    """Losing the fp32 override silently downcasts the KDA state during conversion."""
    bridge = object.__new__(KimiK3Bridge)
    bridge.dtype = torch.bfloat16
    bridge.config = SimpleNamespace(kimi_linear_num_heads=1)
    weight = torch.tensor([0.1234567], dtype=torch.float32)

    converted = bridge._weight_to_mcore_format(f"decoder.layers.0.self_attention.linear_attn.{name}", [weight])

    assert converted.dtype == torch.float32
    torch.testing.assert_close(converted, weight, rtol=0, atol=0)

    bridge.make_vocab_size_divisible_by = None
    assert (
        bridge._weight_to_mcore_format("decoder.layers.0.self_attention.linear_attn.q_proj.weight", [weight]).dtype
        == torch.bfloat16
    )


def test_mxfp4_checkpoint_refuses_bf16_expert_target(monkeypatch: pytest.MonkeyPatch):
    """Loading an MXFP4 checkpoint into BF16 expert weights must fail explicitly instead of shape/dtype mismatching."""
    import torch.nn as nn

    from miles_plugins.mbridge import kimi_k3 as kimi_k3_bridge

    class _FakeSafeTensorIO:
        def __init__(self, _path):
            self.index = {"language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_packed": "shard-0"}

    monkeypatch.setattr(kimi_k3_bridge, "SafeTensorIO", _FakeSafeTensorIO)
    bridge = object.__new__(KimiK3Bridge)
    bridge._get_actual_hf_path = lambda p: p

    model = nn.Module()
    model.decoder = nn.Module()
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.experts = nn.Module()
    layer.mlp.experts.linear_fc1 = nn.Module()
    layer.mlp.experts.linear_fc1.register_parameter("weight0", nn.Parameter(torch.zeros(4, 8, dtype=torch.bfloat16)))
    model.decoder.layers = nn.ModuleList([layer])

    with pytest.raises(ValueError, match="convert_mxfp4_to_bf16.py"):
        bridge.load_weights([model], "/mxfp4")


def test_bf16_checkpoint_refuses_mxfp4_uint8_expert_target(monkeypatch: pytest.MonkeyPatch):
    """Loading a BF16 checkpoint into uint8 MXFP4 expert targets must also fail explicitly."""
    import torch.nn as nn

    from miles_plugins.mbridge import kimi_k3 as kimi_k3_bridge

    class _FakeSafeTensorIO:
        def __init__(self, _path):
            self.index = {"language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight": "shard-0"}

    monkeypatch.setattr(kimi_k3_bridge, "SafeTensorIO", _FakeSafeTensorIO)
    bridge = object.__new__(KimiK3Bridge)
    bridge._get_actual_hf_path = lambda p: p

    model = nn.Module()
    model.decoder = nn.Module()
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.experts = nn.Module()
    layer.mlp.experts.linear_fc1 = nn.Module()
    layer.mlp.experts.linear_fc1.register_parameter(
        "weight0", nn.Parameter(torch.zeros(4, 17, dtype=torch.uint8), requires_grad=False)
    )
    model.decoder.layers = nn.ModuleList([layer])

    with pytest.raises(ValueError, match="BF16 routed experts"):
        bridge.load_weights([model], "/bf16")


def test_quantize_params_dequantizes_mxfp4_uint8_experts_for_bf16_target():
    """Exporting packed uint8 MXFP4 experts dequantizes unless the target keeps that expert packed."""
    from miles.backends.megatron_utils.megatron_to_hf.kimi_k3 import convert_kimi_k3_to_hf
    from miles.backends.megatron_utils.megatron_to_hf.processors import quantize_params
    from miles.utils.mxfp4 import (
        MXFP4_GROUP_SIZE,
        MXFP4_PACKED_FORMAT,
        dequantize_mxfp4,
        pack_mxfp4_rows,
        quantize_mxfp4,
    )

    logical = torch.randn(8, 64, dtype=torch.bfloat16)
    weight_packed, weight_scale = quantize_mxfp4(logical, MXFP4_GROUP_SIZE)
    expected_bf16 = dequantize_mxfp4(weight_packed, weight_scale, MXFP4_GROUP_SIZE)
    packed = pack_mxfp4_rows(weight_packed, weight_scale, MXFP4_GROUP_SIZE)
    mcore_name = "module.module.decoder.layers.1.mlp.experts.linear_fc2.weight0"
    converted = convert_kimi_k3_to_hf(None, mcore_name, packed)
    exported = quantize_params(None, mcore_name, converted, quantization_config=None)
    assert len(exported) == 1
    hf_name, tensor = exported[0]
    assert hf_name == "language_model.model.layers.1.block_sparse_moe.experts.0.w2.weight"
    assert tensor.dtype == torch.bfloat16
    assert tuple(tensor.shape) == (8, 64)
    assert torch.equal(tensor, expected_bf16)

    mxfp4_qcfg = {
        "quant_method": "compressed-tensors",
        "format": MXFP4_PACKED_FORMAT,
        "config_groups": {
            "group_0": {
                "weights": {
                    "type": "float",
                    "num_bits": 4,
                    "group_size": MXFP4_GROUP_SIZE,
                    "symmetric": True,
                    "scale_dtype": "torch.uint8",
                }
            }
        },
    }
    basename = hf_name.removesuffix(".weight")
    # Packed in target -> split into contiguous weight_packed and weight_scale.
    exported_packed = quantize_params(
        None, mcore_name, converted, quantization_config=mxfp4_qcfg, packed_weight_basenames={basename}
    )
    assert [n for n, _ in exported_packed] == [f"{basename}.weight_packed", f"{basename}.weight_scale"]
    assert all(t.is_contiguous() for _, t in exported_packed)
    assert torch.equal(exported_packed[0][1], weight_packed)
    assert torch.equal(exported_packed[1][1], weight_scale)

    # Absent from packed_weight_basenames -> dequantize to BF16 rather than leaking raw uint8 bytes.
    exported_unpacked = quantize_params(
        None, mcore_name, converted, quantization_config=mxfp4_qcfg, packed_weight_basenames=set()
    )
    assert len(exported_unpacked) == 1
    assert exported_unpacked[0][0] == hf_name
    assert exported_unpacked[0][1].dtype == torch.bfloat16
    assert torch.equal(exported_unpacked[0][1], expected_bf16)


def test_kimi_k31_bridge_indexer_mapping_matches_megatron_to_hf():
    from miles.backends.megatron_utils.megatron_to_hf.kimi_k3 import convert_kimi_k3_to_hf
    from miles_plugins.mbridge.kimi_k31 import KimiK31Bridge

    bridge = object.__new__(KimiK31Bridge)
    for mcore_suffix in KimiK31Bridge._INDEXER_MAPPING:
        mcore_name = f"decoder.layers.3.{mcore_suffix}"
        from_bridge = bridge._weight_name_mapping_mcore_to_hf(mcore_name)
        from_converter = [
            name
            for name, _ in convert_kimi_k3_to_hf(SimpleNamespace(), f"module.module.{mcore_name}", torch.zeros(2, 2))
        ]
        assert from_bridge == from_converter
