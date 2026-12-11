import subprocess
import sys
from copy import deepcopy
from types import SimpleNamespace

from tests.ci.ci_register import register_cuda_ci

# CPU-only checks, on this stage because only the GPU image ships Megatron-Bridge (it imports Transformer Engine)
register_cuda_ci(est_time=60, suite="stage-b-2-gpu-h200", labels=["megatron"], hardware=["hopper"], num_gpus=2)

import pytest
import torch
from megatron.bridge import AutoBridge
from megatron.bridge.models.gemma.modules import extend_instance

from miles_plugins.megatron_bridge.beam import BeamBridge, BeamOutputLayer

BeamConfig = pytest.importorskip("sglang.srt.configs.beam").BeamConfig


def _provider(config):
    return AutoBridge.from_hf_config(config).to_megatron_provider(load_weights=False)


def test_bridge_registers_in_a_fresh_process(tmp_path):
    BeamConfig().save_pretrained(tmp_path)
    code = """
import sys
import miles_plugins.megatron_bridge
from megatron.bridge import AutoBridge
from miles.utils.hf_utils.config import load_hf_config
config = load_hf_config(sys.argv[1])
provider = AutoBridge.from_hf_config(config).to_megatron_provider(load_weights=False)
assert type(provider).__name__ == "BeamModelProvider"
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True, capture_output=True, text=True)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"quantization_config": {"quant_method": "fp8"}}, "BF16 HF checkpoint"),
        ({"attention_dropout": 0.1}, "attention_dropout=0"),
        ({"num_experts_per_tok": 4}, "grouped routing"),
    ],
)
def test_bridge_rejects_unsupported_checkpoint(overrides, message):
    config = BeamConfig(**overrides)
    before = deepcopy(config.to_dict())
    with pytest.raises(ValueError, match=message):
        _provider(config)
    assert config.to_dict() == before


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"tensor_model_parallel_size": 16}, "TP must divide"),
        ({"fp8": "hybrid"}, "requires BF16"),
        ({"bf16": False, "fp16": True}, "requires BF16"),
    ],
)
def test_provider_rejects_unsupported_config_before_build(overrides, message):
    provider = _provider(BeamConfig())
    for name, value in overrides.items():
        setattr(provider, name, value)
    before = vars(provider).copy()
    with pytest.raises(AssertionError, match=message):
        provider.provide()
    assert vars(provider) == before


def _softcap_head(cap):
    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(final_logit_softcapping=cap)

        def forward(self, logits):
            return logits, None

    head = Head()
    extend_instance(head, BeamOutputLayer)
    return head


def test_output_softcap_runs_in_fp32():
    logits = (torch.randn(4, 4096) * 20).bfloat16().requires_grad_()
    capped, bias = _softcap_head(30.0)(logits)
    expected = torch.tanh(logits.detach().double() / 30.0)
    assert capped.dtype == torch.float32 and bias is None
    torch.testing.assert_close(capped.double(), 30.0 * expected, rtol=0, atol=1e-5)
    capped.sum().backward()
    assert logits.grad.dtype == torch.bfloat16
    torch.testing.assert_close(logits.grad, (1 - expected.square()).bfloat16(), rtol=2**-7, atol=0)


def _qkvg_rows(groups=2, heads=6, head_dim=4, rank=3):
    names = ("q_proj", "gate_proj", "k_proj", "v_proj")
    sizes = (heads * head_dim, heads * head_dim, groups * head_dim, groups * head_dim)
    rows = {name: torch.randn(size, rank) for name, size in zip(names, sizes, strict=True)}
    # linear_qkv stores each query group's rows as [q, g, k, v].
    fused = torch.cat([rows[name].view(groups, -1, rank) for name in names], dim=1).reshape(-1, rank)
    config = SimpleNamespace(num_query_groups=groups, num_attention_heads=heads, kv_channels=head_dim)
    return rows, fused, config


def test_lora_export_splits_the_fused_qkvg_adapter():
    rows, fused, config = _qkvg_rows()
    names = [f"model.layers.0.self_attn.{name}.weight" for name in ("q_proj", "k_proj", "v_proj", "gate_proj")]
    slices = BeamBridge.__new__(BeamBridge)._get_fused_adapter_linear_out_slices(
        [SimpleNamespace(config=config)], names, fused
    )
    assert slices.keys() == set(names)
    for name, expected in rows.items():
        assert torch.equal(slices[f"model.layers.0.self_attn.{name}.weight"], expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
