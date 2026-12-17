import sys
from types import SimpleNamespace

from tests.ci.ci_register import register_cuda_ci

# This CPU check needs the GPU image for Megatron-Bridge, which imports Transformer Engine.
register_cuda_ci(est_time=60, suite="stage-b-2-gpu-h200", labels=["megatron"], hardware=["hopper"], num_gpus=2)

import pytest
import torch
from megatron.bridge.models.gemma.modules import extend_instance

from miles_plugins.megatron_bridge.beam import BeamOutputLayer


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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
