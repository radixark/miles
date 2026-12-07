"""Ergo's routed experts hand the combine their bf16 rows, and ErgoMoELayer upcasts them after the all-to-all.
Upcasting inside the expert gave the same output and gradients but kept an extra [rows, hidden] fp32 tensor on
the expert rank."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("megatron.core.transformer.moe.moe_layer")
from megatron.core.transformer.moe.moe_utils import permute, unpermute  # noqa: E402

from miles_plugins.models.ergo.layers import ErgoMoELayer  # noqa: E402
from miles_plugins.models.ergo.ops import ErgoExpertOutputNorm, ErgoRMSNorm  # noqa: E402

TOKENS, TOPK, EXPERTS, HIDDEN, EPS = 512, 4, 8, 256, 1e-6
CONFIG = SimpleNamespace(num_moe_experts=EXPERTS, hidden_size=HIDDEN, layernorm_epsilon=EPS, sequence_parallel=False)


class _Combine:
    """One rank's alltoall combine: the local-expert unsort and the all-to-all only reorder rows, then Megatron's
    unpermute applies the fp32 routing probs (moe_combine_in_fp32)."""

    def __init__(self, generator: torch.Generator) -> None:
        logits = torch.randn(TOKENS, EXPERTS, generator=generator)
        self.routing_map = torch.zeros(TOKENS, EXPERTS, dtype=torch.bool)
        self.routing_map.scatter_(1, logits.topk(TOPK, dim=1).indices, True)
        self.probs = torch.rand(TOKENS, EXPERTS, generator=generator).requires_grad_()
        rows = TOKENS * TOPK
        _, _, self.sorted_indices, _, _ = permute(torch.zeros(TOKENS, HIDDEN), self.routing_map, num_out_tokens=rows)
        self.tokens_per_expert = self.routing_map.sum(dim=0).tolist()
        self.unsort = torch.randperm(rows, generator=generator)
        self.all_to_all = torch.randperm(rows, generator=generator)

    def reorder(self, rows: torch.Tensor) -> torch.Tensor:
        return rows.index_select(0, self.unsort).index_select(0, self.all_to_all)

    def combine_postprocess(self, rows: torch.Tensor) -> torch.Tensor:
        restore_shape = torch.Size((TOKENS, HIDDEN))
        return unpermute(rows, self.sorted_indices, restore_shape, probs=self.probs, routing_map=self.routing_map)


@pytest.fixture
def layer():
    generator = torch.Generator().manual_seed(0)
    norm = ErgoExpertOutputNorm(CONFIG)
    shared_norm = ErgoRMSNorm(CONFIG, HIDDEN, EPS)
    with torch.no_grad():
        norm.weight.add_(0.1 * torch.randn(norm.weight.shape, generator=generator))
        shared_norm.weight.add_(0.1 * torch.randn(shared_norm.weight.shape, generator=generator))
    expert_output = (3 * torch.randn(TOKENS * TOPK, HIDDEN, generator=generator)).to(torch.bfloat16)
    shared_output = torch.randn(TOKENS, HIDDEN, generator=generator).to(torch.bfloat16)
    grad = torch.randn(TOKENS, HIDDEN, generator=generator).to(torch.bfloat16)
    combine = _Combine(generator)
    moe = SimpleNamespace(token_dispatcher=combine, shared_expert_output_norm=shared_norm)
    return SimpleNamespace(
        norm=norm,
        moe=moe,
        combine=combine,
        expert_output=expert_output.requires_grad_(),
        shared_output=shared_output.requires_grad_(),
        grad=grad,
        leaves=(expert_output, norm.weight, shared_norm.weight, shared_output, combine.probs),
    )


def _expert_rows(layer) -> torch.Tensor:
    return layer.norm(layer.expert_output, layer.combine.tokens_per_expert, list(range(EXPERTS)))


def _run(layer, upcast_in_expert: bool):
    for leaf in layer.leaves:
        leaf.grad = None
    rows = _expert_rows(layer)
    if upcast_in_expert:
        rows = rows.float()
    out = ErgoMoELayer.postprocess(layer.moe, layer.combine.reorder(rows), layer.shared_output)
    out.backward(layer.grad)
    return out.detach(), [leaf.grad.clone() for leaf in layer.leaves]


def test_the_experts_hand_the_combine_bf16_rows(layer) -> None:
    assert _expert_rows(layer).dtype == torch.bfloat16, "the experts must not build an fp32 copy of every routed row"


def test_upcasting_after_the_all_to_all_matches_upcasting_in_the_expert(layer) -> None:
    before_out, before_grads = _run(layer, upcast_in_expert=True)
    after_out, after_grads = _run(layer, upcast_in_expert=False)
    torch.testing.assert_close(after_out, before_out, rtol=0, atol=0)
    names = ("expert output", "expert norm weight", "shared norm weight", "shared output", "probs")
    for name, after, before in zip(names, after_grads, before_grads, strict=True):
        torch.testing.assert_close(after, before, rtol=0, atol=0, msg=f"{name} grad differs")


def test_combining_the_bf16_rows_without_the_upcast_rounds_the_routed_sum(layer) -> None:
    rows = layer.combine.reorder(_expert_rows(layer).detach())
    rounded = layer.combine.combine_postprocess(rows)
    assert rounded.dtype == torch.bfloat16
    assert not torch.equal(rounded.float(), layer.combine.combine_postprocess(rows.float()))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
