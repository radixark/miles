import pytest
import torch

pytest.importorskip("torchtitan")

from miles.backends.torchtitan_utils import config  # noqa: E402
from miles.kernels.tpu.moe import bind_moe  # noqa: E402


def _layer():
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models import qwen3_5

    torch.manual_seed(7)
    model = qwen3_5.build_model_config(
        "debugmodel_moe", parallelism=ParallelismConfig(), seq_len=128, attn_backend="flex"
    )
    config._disable_load_balancing(model)
    config._prepare_blocks_for_compile(model)
    moe = model.layers[0].feed_forward.build().bfloat16()
    for param in moe.parameters():
        torch.nn.init.normal_(param, std=0.03)
    return moe


@pytest.mark.parametrize("shared", [False, True])
def test_engine_and_backward_use_the_same_experts_at_a_tie(shared):
    moe = _layer()
    if not shared:
        moe.shared_experts = None
    x = torch.randn(4, moe.router.gate.weight.shape[1], dtype=torch.bfloat16, requires_grad=True)
    mask = torch.tensor([False, False, False, True])

    def matmul(x, weight):
        # Rank expert 2 first. Every other expert ties for the last slot.
        logits = x.new_zeros(len(x), len(weight))
        logits[:, 2] = 1
        return logits

    def experts(x, w13, w2, scores, ids):
        assert not torch.is_grad_enabled()
        torch.testing.assert_close(ids, torch.tensor([[2, 0]] * len(x), dtype=torch.int32))
        expected = torch.tensor([1.0, 0.0]).softmax(-1).to(x.dtype)
        torch.testing.assert_close(scores, expected.expand_as(scores))
        routed = moe.routed_experts
        torch.testing.assert_close(w13, routed.w13.weight.flatten(1, 2).mT)
        torch.testing.assert_close(w2, routed.w2.weight.mT)
        return torch.ones_like(x)

    bind_moe(moe, matmul=matmul, moe_experts=experts, shared_forward=lambda layer, x: torch.full_like(x, 2))
    y = moe(x, padding_mask_T=mask)
    torch.testing.assert_close(y, torch.full_like(x, 3 if shared else 1))
    assert moe.router.tokens_per_expert_E.tolist() == [3, 0, 3, 0, 0, 0, 0, 0]

    y.backward(torch.randn_like(y).masked_fill(mask[:, None], 0))
    assert x.grad[~mask].count_nonzero() and not x.grad[mask].count_nonzero()
    # Softmax over all experts followed by renormalization leaves rounding noise in unselected logits.
    gate_grad = moe.router.gate.weight.grad
    assert gate_grad.isfinite().all() and gate_grad[0].count_nonzero()
    torch.testing.assert_close(gate_grad[0], -gate_grad[2])
    unused = gate_grad[[1, 3, 4, 5, 6, 7]]
    torch.testing.assert_close(unused, torch.zeros_like(unused), atol=1e-6, rtol=0)
    for param in (moe.routed_experts.w13.weight, moe.routed_experts.w2.weight):
        assert param.grad.isfinite().all()
        active = param.grad.flatten(1).abs().amax(1).nonzero().flatten()
        assert active.tolist() == [0, 2]
    if shared:
        for param in moe.shared_experts.parameters():
            assert param.grad.isfinite().all() and param.grad.count_nonzero()


@torch.no_grad()
def test_scoring_skips_all_training_projections():
    moe = _layer()

    def unexpected(*args, **kwargs):
        pytest.fail("scoring ran a training projection")

    moe.router.gate.forward = moe.routed_experts.forward = moe.shared_experts.forward = unexpected
    bind_moe(
        moe,
        matmul=torch.nn.functional.linear,
        moe_experts=lambda x, *args: x,
        shared_forward=lambda layer, x: x,
    )
    x = torch.randn(4, moe.router.gate.weight.shape[1], dtype=torch.bfloat16)
    torch.testing.assert_close(moe(x), x + x)


def test_unsupported_routing_fails_before_binding():
    moe = _layer()
    moe.expert_bias_E = torch.zeros(moe.num_experts)
    with pytest.raises(ValueError, match="unbiased"):
        bind_moe(moe, matmul=None, moe_experts=None, shared_forward=None)
    moe.expert_bias_E = None
    moe.router.route_norm_epsilon = 0.01
    with pytest.raises(ValueError, match="epsilon"):
        bind_moe(moe, matmul=None, moe_experts=None, shared_forward=None)
