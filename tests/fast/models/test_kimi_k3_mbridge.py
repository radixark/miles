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
