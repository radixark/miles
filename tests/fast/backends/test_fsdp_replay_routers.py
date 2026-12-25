from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["replay"])

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from tests.fast.fixtures.replay_fixtures import reset_routing_replay_manager, wire_replay
from transformers import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM

from miles.backends.fsdp_utils.adaptations import routing_replay
from miles.backends.fsdp_utils.adaptations.specs import resolve_arch_adapter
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


def _glm_model(norm_topk_prob=True):
    torch.manual_seed(5417)
    config = Glm4MoeLiteConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=8,
        num_hidden_layers=3,
        mlp_layer_types=["dense", "sparse", "sparse"],
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_rope_head_dim=4,
        qk_nope_head_dim=4,
        v_head_dim=8,
        n_routed_experts=8,
        n_group=2,
        topk_group=1,
        num_experts_per_tok=2,
        routed_scaling_factor=1.5,
        norm_topk_prob=norm_topk_prob,
    )
    model = Glm4MoeLiteForCausalLM(config).eval()
    with torch.no_grad():
        for layer in model.model.layers[1:]:
            layer.mlp.gate.e_score_correction_bias.copy_(torch.linspace(0.1, 0.8, 8))
    return model


def _install_glm(model):
    adapter = resolve_arch_adapter(model.config).routing_replay
    assert routing_replay.install(model, adapter) == 2
    replays = routing_replay_manager.replays
    assert [replay.stream_idx for replay in replays] == [1, 2]
    return replays


@pytest.mark.parametrize("experts_implementation", ["eager", "grouped_mm"])
def test_glm_replay_dispatches_staged_experts(experts_implementation):
    model = _glm_model()
    model.set_experts_implementation(experts_implementation)
    tokens = torch.tensor([[1, 2, 3, 4]])
    blocks = [layer.mlp for layer in model.model.layers[1:]]
    dispatched = []

    def capture_dispatch(_module, args):
        dispatched.append(args[1].detach().clone())

    with torch.no_grad():
        stock = model(tokens).logits
        replays = _install_glm(model)
        torch.testing.assert_close(model(tokens).logits, stock, rtol=0, atol=0)

        for block in blocks:
            block.experts.register_forward_pre_hook(capture_dispatch)
        # Each row crosses the two routing groups, while stock can select only one group.
        forced = [torch.tensor([[0, 7], [1, 6], [2, 5], [3, 4]]), torch.tensor([[1, 5], [2, 6], [3, 7], [0, 4]])]
        for replay, indices in zip(replays, forced, strict=True):
            replay.staged_forward_ids = indices.int()
        with routing_replay.stage(routing_replay.REPLAY_FORWARD):
            replayed = model(tokens).logits

    for got, expected in zip(dispatched, forced, strict=True):
        assert got.dtype == torch.long
        torch.testing.assert_close(_experts(got), _experts(expected))
    assert not torch.equal(replayed, stock)
    for block, replay in zip(blocks, replays, strict=True):
        assert block.gate.routing_replay is replay


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_glm_fallthrough_matches_stock_router(dtype):
    model = _glm_model()
    gate = model.model.layers[1].mlp.gate.to(dtype)
    x = torch.randn(2, 2, 16, dtype=dtype)
    expected = gate(x)
    _install_glm(model)
    for got, want in zip(gate(x), expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("normalize", [True, False])
def test_glm_replay_weights_and_gradients(normalize):
    model = _glm_model(norm_topk_prob=normalize)
    gate = model.model.layers[1].mlp.gate
    replay, _ = _install_glm(model)
    x = torch.randn(2, 2, 16, requires_grad=True)
    forced = torch.tensor([[0, 7], [1, 6], [2, 5], [3, 4]])
    replay.staged_forward_ids = forced

    with routing_replay.stage(routing_replay.REPLAY_FORWARD):
        logits, weights, indices = gate(x)

    torch.testing.assert_close(_experts(indices), _experts(forced))
    expected_logits = F.linear(x.flatten(0, 1), gate.weight)
    torch.testing.assert_close(logits, expected_logits)
    expected = expected_logits.sigmoid().gather(1, indices)
    if normalize:
        expected = expected / expected.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(weights.sum(dim=-1), torch.full((4,), model.config.routed_scaling_factor))
    torch.testing.assert_close(weights, expected * model.config.routed_scaling_factor)
    weights[:, 0].sum().backward()
    for grad in (x.grad, gate.weight.grad):
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert torch.count_nonzero(grad) > 0


def test_glm_records_and_replays_real_router_choices():
    model = _glm_model()
    gate = model.model.layers[1].mlp.gate
    wire_replay(gate, install_glm4_moe_lite_router_replay)
    x = torch.randn(4, 16)

    with routing_replay.stage(routing_replay.RECORD):
        _, _, recorded = gate(x)

    gate.e_score_correction_bias.neg_()
    _, _, fresh = gate(x)
    assert not torch.equal(_experts(fresh), _experts(recorded))

    with routing_replay.stage(routing_replay.REPLAY_FORWARD):
        _, _, replayed = gate(x)
    torch.testing.assert_close(_experts(replayed), _experts(recorded))
