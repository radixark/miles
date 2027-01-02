from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["replay"])

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from tests.fast.fixtures.replay_fixtures import reset_routing_replay_manager, wire_replay
from transformers import Glm4MoeLiteConfig
from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteTopkRouter

from miles.backends.fsdp_utils.models.replay_routers import (
    install_glm4_moe_lite_router_replay,
    install_qwen3_router_replay,
)
from miles.utils.replay_base import routing_replay_manager


@pytest.fixture(autouse=True)
def _reset_manager():
    reset_routing_replay_manager(enabled=True)
    yield
    reset_routing_replay_manager(enabled=False)


class _Qwen3MoeTopKRouter(nn.Module):
    """Mirrors transformers 5.12.1 Qwen3MoeTopKRouter.forward."""

    def __init__(self, num_experts=8, hidden_dim=4, top_k=2, norm_topk_prob=True):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.norm_topk_prob = norm_topk_prob
        self.hidden_dim = hidden_dim
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_dim))

    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)
        router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        router_top_value = router_top_value.to(router_logits.dtype)
        return router_logits, router_top_value, router_indices


def _wire_qwen3(router):
    return wire_replay(router, install_qwen3_router_replay)


def _experts(top_indices):
    # replay returns the recorded experts in the order of the scores it is given
    return top_indices.cpu().sort(dim=-1).values


def test_fallthrough_matches_stock_forward():
    torch.manual_seed(0)
    router = _Qwen3MoeTopKRouter()
    x = torch.randn(6, 4)
    expected = router(x)

    _wire_qwen3(router)
    routing_replay_manager.stage = "fallthrough"
    got = router(x)

    for a, b in zip(expected, got, strict=True):
        assert torch.allclose(a, b)


def test_replay_forward_returns_the_recorded_indices():
    torch.manual_seed(0)
    router = _Qwen3MoeTopKRouter()
    _wire_qwen3(router)
    x = torch.randn(6, 4)

    routing_replay_manager.stage = "record"
    _, _, recorded = router(x)

    routing_replay_manager.clear_all_forward()
    routing_replay_manager.stage = "replay_forward"
    _, weights, replayed = router(torch.randn(6, 4))

    assert torch.equal(_experts(replayed), _experts(recorded))
    assert weights.shape == recorded.shape


def test_forward_and_backward_cursors_are_independent():
    torch.manual_seed(0)
    router = _Qwen3MoeTopKRouter()
    _wire_qwen3(router)

    routing_replay_manager.stage = "record"
    _, _, first = router(torch.randn(3, 4))
    router(torch.randn(3, 4))
    routing_replay_manager.clear_all_forward()

    routing_replay_manager.stage = "replay_forward"
    _, _, fwd0 = router(torch.randn(3, 4))
    routing_replay_manager.stage = "replay_backward"
    _, _, bwd0 = router(torch.randn(3, 4))

    assert torch.equal(_experts(fwd0), _experts(first))
    assert torch.equal(_experts(bwd0), _experts(first))


def test_weights_stay_differentiable_under_replay():
    torch.manual_seed(0)
    router = _Qwen3MoeTopKRouter()
    _wire_qwen3(router)

    routing_replay_manager.stage = "record"
    router(torch.randn(5, 4))
    routing_replay_manager.clear_all_forward()

    routing_replay_manager.stage = "replay_forward"
    _, weights, _ = router(torch.randn(5, 4))
    weights.sum().backward()

    assert router.weight.grad is not None
    assert torch.isfinite(router.weight.grad).all()


def test_qwen3_5_variant_without_norm_topk_prob_attribute():
    torch.manual_seed(0)
    router = _Qwen3MoeTopKRouter()
    del router.norm_topk_prob
    _wire_qwen3(router)

    routing_replay_manager.stage = "record"
    _, weights, _ = router(torch.randn(4, 4))

    assert torch.allclose(weights.float().sum(dim=-1), torch.ones(4), atol=1e-5)


def test_replayed_weights_are_the_probs_at_the_replayed_experts():
    torch.manual_seed(0)
    router = _Qwen3MoeTopKRouter(norm_topk_prob=False)
    _wire_qwen3(router)

    routing_replay_manager.stage = "record"
    router(torch.randn(4, 4))
    routing_replay_manager.clear_all_forward()

    x = torch.randn(4, 4)
    routing_replay_manager.stage = "replay_forward"
    logits, weights, idx = router(x)

    expected = torch.nn.functional.softmax(logits, dtype=torch.float, dim=-1).gather(1, idx)
    assert torch.allclose(weights.float(), expected, atol=1e-6)


@pytest.fixture
def glm_router():
    torch.manual_seed(0)
    config = Glm4MoeLiteConfig(
        hidden_size=4, n_routed_experts=8, n_group=2, topk_group=1, num_experts_per_tok=2, routed_scaling_factor=1.5
    )
    router = Glm4MoeLiteTopkRouter(config)
    nn.init.normal_(router.weight)
    nn.init.normal_(router.e_score_correction_bias)
    return router


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_glm_fallthrough_matches_stock_router(glm_router, dtype):
    router = glm_router.to(dtype)
    x = torch.randn(1, 5, 4, dtype=dtype)
    expected = router(x)

    wire_replay(router, install_glm4_moe_lite_router_replay)
    actual = router(x)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_glm_record_and_replay(glm_router):
    replay = wire_replay(glm_router, install_glm4_moe_lite_router_replay)
    routing_replay_manager.stage = "record"
    _, _, recorded = glm_router(torch.randn(5, 4))
    assert torch.equal(replay.recorded[0], recorded)

    for stage in ("replay_forward", "replay_backward"):
        routing_replay_manager.stage = stage
        _, _, replayed = glm_router(torch.randn(5, 4))
        assert torch.equal(_experts(replayed), _experts(recorded))


@pytest.mark.parametrize("normalize", [False, True])
def test_glm_replay_weights_use_unmasked_sigmoid_scores(glm_router, normalize):
    glm_router.norm_topk_prob = normalize
    replay = wire_replay(glm_router, install_glm4_moe_lite_router_replay)
    # Each pair spans both groups, so one expert is always masked by the local gate.
    forced = torch.tensor([[0, 7], [7, 0], [1, 6]])
    replay.staged_forward_ids = forced
    routing_replay_manager.stage = "replay_forward"
    logits, weights, idx = glm_router(torch.randn(3, 4))

    assert torch.equal(_experts(idx), _experts(forced))
    expected = logits.sigmoid().gather(1, idx)
    if normalize:
        expected = expected / expected.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(weights, expected * glm_router.routed_scaling_factor)

    # Summing all normalized weights would give a constant loss.
    weights[:, 0].sum().backward()
    grad = glm_router.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.count_nonzero() > 0
