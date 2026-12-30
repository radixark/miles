import pytest
import torch
import torch.nn.functional as F

from miles.kernels.tpu.moe import grouped_experts


@pytest.mark.skipif(not hasattr(torch, "_grouped_mm"), reason="requires PyTorch grouped matmul")
def test_grouped_experts_match_per_slot_projection():
    torch.manual_seed(7)
    ids = torch.tensor([[2, 0], [0, 2], [0, 2], [2, 0]], dtype=torch.int32)
    x, scores, gate_up, down = inputs = [
        torch.randn(*shape, requires_grad=True) for shape in [(4, 16), (4, 2), (4, 32, 16), (4, 16, 16)]
    ]

    def activation(gate, up):
        return F.silu(gate) * up

    actual = grouped_experts(x, ids, scores, gate_up, down, activation=activation)
    projected = torch.einsum("td,tkfd->tkf", x, gate_up[ids])
    hidden = activation(*projected.chunk(2, -1))
    expected = torch.einsum("tkf,tkdf,tk->td", hidden, down[ids], scores)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad), rtol=1e-5, atol=1e-5
    )
