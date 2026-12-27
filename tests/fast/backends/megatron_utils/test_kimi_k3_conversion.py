from types import SimpleNamespace

import torch

from miles.backends.megatron_utils.megatron_to_hf.kimi_k3 import convert_kimi_k3_to_hf


def _convert(name, shape=(4, 2)):
    param = torch.arange(torch.tensor(shape).prod()).reshape(shape)
    return convert_kimi_k3_to_hf(SimpleNamespace(), name, param)


def test_fused_fc1_splits_gate_before_up():
    """Megatron fuses gate and up into one linear_fc1; HF wants them separate.
    Which half is which is pure convention -- swapping them produces a model
    that runs and generates plausible-looking garbage, on both the dense MLP
    and the per-expert path.
    """
    dense = _convert("module.module.decoder.layers.0.mlp.linear_fc1.weight")
    assert [name for name, _param in dense] == [
        "language_model.model.layers.0.mlp.gate_proj.weight",
        "language_model.model.layers.0.mlp.up_proj.weight",
    ]
    assert dense[0][1].tolist() == [[0, 1], [2, 3]]
    assert dense[1][1].tolist() == [[4, 5], [6, 7]]

    expert = _convert("module.module.decoder.layers.2.mlp.experts.linear_fc1.weight17")
    assert [name for name, _param in expert] == [
        "language_model.model.layers.2.block_sparse_moe.experts.17.w1.weight",
        "language_model.model.layers.2.block_sparse_moe.experts.17.w3.weight",
    ]
    assert expert[0][1].tolist() == [[0, 1], [2, 3]]
    assert expert[1][1].tolist() == [[4, 5], [6, 7]]


def test_kimi_k31_indexer_parameters_map_to_hf_names():
    for leaf in ("wq_b.weight", "wk.weight", "k_norm.weight", "k_norm.bias", "weights_proj.weight"):
        converted = _convert(f"module.module.decoder.layers.3.self_attention.indexer.{leaf}", shape=(2, 2))
        assert [name for name, _param in converted] == [f"language_model.model.layers.3.self_attn.indexer.{leaf}"]
    for native_leaf, hf_leaf in (
        ("linear_wq_b.weight", "wq_b.weight"),
        ("linear_wk.weight", "wk.weight"),
        ("k_norm.weight", "k_norm.weight"),
        ("k_norm.bias", "k_norm.bias"),
        ("linear_weights_proj.weight", "weights_proj.weight"),
    ):
        converted = _convert(
            f"module.module.decoder.layers.3.self_attention.core_attention.indexer.{native_leaf}", shape=(2, 2)
        )
        assert [name for name, _param in converted] == [f"language_model.model.layers.3.self_attn.indexer.{hf_leaf}"]


def test_quantize_params_dequantizes_mxfp4_uint8_experts_for_bf16_target():
    """Exporting packed uint8 MXFP4 experts dequantizes unless the target keeps that expert packed."""
    from miles.backends.megatron_utils.megatron_to_hf.processors import quantize_params
    from miles.utils.mxfp4 import (
        MXFP4_GROUP_SIZE,
        MXFP4_PACKED_FORMAT,
        dequantize_mxfp4,
        is_mxfp4_compressed_target,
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
    assert is_mxfp4_compressed_target(mxfp4_qcfg)
    assert not is_mxfp4_compressed_target(None)
    assert not is_mxfp4_compressed_target(
        {
            "quant_method": "compressed-tensors",
            "format": MXFP4_PACKED_FORMAT,
            "config_groups": {"group_0": {"weights": {"group_size": 16}}},
        }
    )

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
