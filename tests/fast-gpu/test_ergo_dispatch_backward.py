"""On CUDA, Ergo's ordered dispatch backward adds each token's bf16 row gradients in fp32, in the dispatcher's row
order, and rounds the sum to bf16 once, so a rerun repeats it bit for bit."""

import sys

import pytest
import torch
from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=40, suite="stage-b-2-gpu-h200", labels=["miles-plugin"], hardware=["hopper", "blackwell"], num_gpus=1
)

import megatron.core.transformer.moe.token_dispatcher as token_dispatcher  # noqa: E402

from miles_plugins.models.ergo import ops  # noqa: E402

TOKENS, TOPK, EXPERTS, HIDDEN = 4096, 8, 64, 1024
ROWS = TOKENS * TOPK


def _layer_inputs(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One layer's top-k routing, bf16 tokens and bf16 gradient of the permuted rows."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(TOKENS, EXPERTS, generator=generator, device="cuda")
    routing_map = torch.zeros(TOKENS, EXPERTS, dtype=torch.bool, device="cuda")
    routing_map.scatter_(1, logits.topk(TOPK, dim=1).indices, True)
    tokens = torch.randn(TOKENS, HIDDEN, generator=generator, device="cuda").to(torch.bfloat16)
    grad = torch.randn(ROWS, HIDDEN, generator=generator, device="cuda").to(torch.bfloat16)
    return routing_map, tokens, grad


def _ordered_tokens_grad(routing_map, tokens, grad) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = tokens.detach().requires_grad_()
    with ops.ordered_dispatch_gather():
        rows, _, indices, _, _ = token_dispatcher.permute(tokens, routing_map, num_out_tokens=ROWS)
    rows.backward(grad)
    return tokens.grad, indices


def _row_order_fp32_sum(grad: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Each token's row gradients added one at a time in fp32, in the dispatcher's row order, then rounded once."""
    token_of_row, order = indices.sort(stable=True)
    assert torch.equal(token_of_row.view(TOKENS, TOPK)[:, 0], torch.arange(TOKENS, device=indices.device))
    rows = grad.float()[order.view(TOKENS, TOPK)]
    total = torch.zeros(TOKENS, HIDDEN, device=grad.device)
    for k in range(TOPK):
        total = total + rows[:, k]
    return total.to(grad.dtype)


@pytest.mark.parametrize("seed", [0, 1])
def test_the_dispatch_backward_sums_each_tokens_bf16_row_grads_in_fp32_and_rounds_once(seed) -> None:
    routing_map, tokens, grad = _layer_inputs(seed)
    tokens_grad, indices = _ordered_tokens_grad(routing_map, tokens, grad)
    torch.testing.assert_close(tokens_grad, _row_order_fp32_sum(grad, indices), rtol=0, atol=0)


def test_a_rerun_repeats_the_dispatch_backward_bit_for_bit() -> None:
    routing_map, tokens, grad = _layer_inputs(0)
    first, _ = _ordered_tokens_grad(routing_map, tokens, grad)
    for _ in range(4):
        torch.testing.assert_close(_ordered_tokens_grad(routing_map, tokens, grad)[0], first, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
