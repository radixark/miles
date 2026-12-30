"""Slot isolation on expert-major tokens, including empty slots, padded ranks, seeds, and runtime guards."""

import sys
from contextvars import ContextVar
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn as nn

from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.modules import expert_slots
from miles.backends.megatron_utils.lora.native.modules.moe import (
    LoRAGroupedFC1,
    LoRAGroupedFC2,
    LoRAPerExpertLinear,
)
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext
from miles.backends.megatron_utils.lora.native.spec.moe import _build_expert_adapter


def _context():
    return AttachContext(
        lora=LoRAConfig(rank=4, alpha=8, dropout=0, target_modules=None, num_slots=3, seed=17),
        transformer_config=SimpleNamespace(hidden_size=6, sequence_parallel=False),
        tp_size=1,
        tp_rank=0,
        naming=None,
    )


def _build_projection(projection: str, slot_context: AttachContext):
    reference = torch.empty(())
    if projection == "shared_outer_fc1":
        return LoRAGroupedFC1(
            hf_prefix="model.layers.0.mlp.experts.",
            hf_leaves=("gate_proj", "up_proj"),
            reference=reference,
            context=slot_context,
            num_local_experts=2,
            moe_intermediate=5,
            width=6,
            is_ep=False,
        )
    if projection == "shared_outer_fc2":
        return LoRAGroupedFC2(
            hf_prefix="model.layers.0.mlp.experts.",
            hf_leaf="down_proj",
            reference=reference,
            context=slot_context,
            num_local_experts=2,
            moe_intermediate=5,
            width=6,
            is_ep=False,
        )
    if projection == "per_expert_up":
        return LoRAPerExpertLinear(
            hf_prefix="model.layers.0.feed_forward.experts.",
            hf_leaf="up_proj",
            reference=reference,
            context=slot_context,
            num_local_experts=2,
            in_features=6,
            out_features=5,
            is_ep=False,
        )
    assert projection == "per_expert_down"
    return LoRAPerExpertLinear(
        hf_prefix="model.layers.0.feed_forward.experts.",
        hf_leaf="down_proj",
        reference=reference,
        context=slot_context,
        num_local_experts=2,
        in_features=5,
        out_features=6,
        is_ep=False,
    )


@pytest.mark.parametrize("projection", ["shared_outer_fc1", "shared_outer_fc2", "per_expert_up", "per_expert_down"])
@pytest.mark.parametrize("counts", [(3, 0, 2), (0, 0, 0)])
def test_expert_major_forward_and_gradients_match_per_token_reference(monkeypatch, projection, counts):
    context = _context()
    slotted = []
    adapter = _build_expert_adapter(
        lambda slot_context: _build_projection(projection, slot_context),
        context,
        slotted,
        ContextVar("test_routing", default=None),
    )
    assert slotted == [adapter]
    for slot in range(3):
        adapter.init_slot(slot, slot + 1, 6)
        with torch.no_grad():
            for name, parameter in adapter.adapters[slot].named_parameters():
                if name.endswith("_B"):
                    parameter.normal_()
                    parameter[..., slot + 1 :].zero_()
    slot_ids = torch.repeat_interleave(torch.arange(3), torch.tensor(counts))
    # top-2 dispatch duplicates each token once into each expert's segment.
    permutation = torch.arange(sum(counts)).repeat(2)
    dispatched_slots = slot_ids[permutation]
    per_expert = [sum(counts), sum(counts)]
    monkeypatch.setattr(expert_slots, "_co_permute_slot_ids", lambda _d, ids, _n: ids[permutation])
    dispatcher = SimpleNamespace(hidden_shape_before_permute=(sum(counts), 6))
    plan = expert_slots.build_expert_slot_routing(dispatcher, per_expert, counts, context, "cpu")
    in_width = 5 if projection in ("shared_outer_fc2", "per_expert_down") else 6
    x = torch.randn(len(permutation), in_width, requires_grad=True)
    token = adapter.routing_plan.set(plan)
    try:
        actual = adapter(x, nn.Identity())
    finally:
        adapter.routing_plan.reset(token)
    expected = []
    for row, slot, expert in zip(x, dispatched_slots.tolist(), [0] * sum(counts) + [1] * sum(counts), strict=True):
        single = adapter.adapters[slot]
        if projection == "shared_outer_fc1":
            delta = torch.cat([single.w1_B[expert] @ (single.w1_A @ row), single.w3_B[expert] @ (single.w3_A @ row)])
        elif projection == "shared_outer_fc2":
            delta = single.w2_B @ (single.w2_A[expert] @ row)
        else:
            delta = single.lora_B[expert] @ (single.lora_A[expert] @ row)
        expected.append((6 / (slot + 1)) * delta)
    reference = torch.stack(expected) if expected else actual.new_empty(actual.shape)
    torch.testing.assert_close(actual, reference)
    actual.sum().backward()
    for slot_index, single in enumerate(adapter.adapters):
        rank = adapter.lora_ranks_by_slot[slot_index]
        for name, parameter in single.named_parameters():
            assert parameter.grad is not None
            padded = parameter[..., rank:, :] if name.endswith("_A") else parameter[..., rank:]
            padded_grad = parameter.grad[..., rank:, :] if name.endswith("_A") else parameter.grad[..., rank:]
            assert torch.count_nonzero(padded) == 0
            assert torch.count_nonzero(padded_grad) == 0


@pytest.mark.parametrize("projection", ["shared_outer_fc1", "shared_outer_fc2", "per_expert_up"])
def test_expert_slots_start_distinct_and_redraw_deterministically_by_seed(projection):
    context = _context()
    adapter = _build_expert_adapter(
        lambda slot_context: _build_projection(projection, slot_context),
        context,
        [],
        ContextVar("test_seed_routing", default=None),
    )
    a_params = [
        next(param for name, param in single.named_parameters() if name.endswith("_A")).detach().clone()
        for single in adapter.adapters
    ]
    assert len({tensor.numpy().tobytes() for tensor in a_params}) == len(a_params)

    adapter.init_slot(1, 2, 6.0)
    with torch.no_grad():
        for name, param in adapter.adapters[1].named_parameters():
            if name.endswith("_B"):
                param.normal_()

    adapter.clear_slot(1, seed=101)
    assert adapter.lora_ranks_by_slot[1] == adapter.max_lora_rank
    assert adapter.lora_alphas_by_slot[1] == 0.0
    drawn_101 = {
        name: param.detach().clone() for name, param in adapter.adapters[1].named_parameters() if name.endswith("_A")
    }
    for name, param in adapter.adapters[1].named_parameters():
        if name.endswith("_B"):
            assert torch.count_nonzero(param) == 0

    adapter.redraw_slot(1, seed=202)
    for name, param in adapter.adapters[1].named_parameters():
        if name.endswith("_A"):
            assert not torch.equal(param, drawn_101[name])

    adapter.redraw_slot(1, seed=101)
    for name, param in adapter.adapters[1].named_parameters():
        if name.endswith("_A"):
            assert torch.equal(param, drawn_101[name])


def test_expert_routing_narrows_the_sequence_parallel_shard(monkeypatch):
    context = _context()
    context = replace(
        context, tp_size=2, tp_rank=1, transformer_config=SimpleNamespace(hidden_size=6, sequence_parallel=True)
    )
    seen = []

    def co_permute(_dispatcher, ids, _experts):
        seen.extend(ids.tolist())
        return ids

    monkeypatch.setattr(expert_slots, "_co_permute_slot_ids", co_permute)
    routing = expert_slots.build_expert_slot_routing(
        SimpleNamespace(hidden_shape_before_permute=(3, 6)), [3], (2, 4, 0), context, "cpu"
    )
    assert seen == [1, 1, 1]
    assert routing.counts == ((0,), (3,), (0,))


def test_routing_plan_restores_changed_width_and_gradients():
    plan = expert_slots.ExpertSlotRouting(torch.tensor([2, 0, 3, 1]), ((1, 1), (1, 1)))
    x = torch.randn(4, 3, requires_grad=True)
    first, second = plan.group_by_slot(x)
    restored = plan.restore_order(torch.cat([2 * first[:, :2], 3 * second[:, :2]]))
    scales = torch.tensor([2.0, 3.0, 2.0, 3.0])[:, None]
    torch.testing.assert_close(restored, x[:, :2] * scales)
    restored.sum().backward()
    torch.testing.assert_close(x.grad, torch.cat([scales.expand(4, 2), torch.zeros(4, 1)], dim=1))


def _patch_alltoall_dispatcher(monkeypatch, dispatcher_cls):
    try:
        from megatron.core.transformer.moe import token_dispatcher
    except ModuleNotFoundError:
        parts = ["megatron", "megatron.core", "megatron.core.transformer", "megatron.core.transformer.moe"]
        for name in parts:
            if name not in sys.modules:
                monkeypatch.setitem(sys.modules, name, ModuleType(name))
        token_dispatcher = ModuleType("megatron.core.transformer.moe.token_dispatcher")
        monkeypatch.setitem(sys.modules, "megatron.core.transformer.moe.token_dispatcher", token_dispatcher)
    monkeypatch.setattr(token_dispatcher, "MoEAlltoAllTokenDispatcher", dispatcher_cls, raising=False)


def _valid_mlp_config(**overrides):
    defaults = dict(
        moe_permute_fusion=False,
        moe_expert_capacity_factor=None,
        moe_router_padding_for_quantization=False,
        fp8=None,
        fp4=None,
    )
    return SimpleNamespace(**(defaults | overrides))


@pytest.mark.parametrize("exit_mode", ["normal", "exception", "nested"])
def test_expert_forward_scopes_one_plan_and_restores_the_previous_binding(monkeypatch, exit_mode):
    class Dispatcher:
        tp_size = 1
        hidden_shape_before_permute = (2, 6)

    _patch_alltoall_dispatcher(monkeypatch, Dispatcher)
    monkeypatch.setattr(expert_slots, "_co_permute_slot_ids", lambda _d, ids, _n: ids)
    routing_plan = ContextVar("test_layer_routing", default=None)
    previous = expert_slots.ExpertSlotRouting(torch.arange(2), ((2,),))
    binding = routing_plan.set(previous)
    seen = []

    class Experts(nn.Module):
        def forward(self, hidden, per_expert):
            plan = routing_plan.get()
            assert plan is not None and plan is not previous
            seen.append(plan)
            if exit_mode == "exception":
                raise ValueError("expert failed")
            if exit_mode == "nested" and len(seen) == 1:
                hidden = self(hidden, per_expert)
                assert routing_plan.get() is plan
            return hidden * 2

    experts = Experts()
    mlp = SimpleNamespace(
        experts=experts,
        token_dispatcher=Dispatcher(),
        config=_valid_mlp_config(),
    )
    reference = SimpleNamespace(token_counts_by_slot=(1, 1, 0), context=_context(), routing_plan=routing_plan)
    expert_slots.install_expert_slot_routing(mlp, reference)
    assert not experts._forward_pre_hooks
    try:
        if exit_mode == "exception":
            with pytest.raises(ValueError, match="expert failed"):
                experts(torch.randn(2, 6), [2])
        else:
            experts(torch.randn(2, 6), [2])
        assert routing_plan.get() is previous
        assert len(seen) == (2 if exit_mode == "nested" else 1)
        if exit_mode == "nested":
            assert seen[0] is not seen[1]
    finally:
        routing_plan.reset(binding)


@pytest.mark.parametrize(
    "dispatcher_override, config_override, message",
    [
        ("other", {}, "alltoall dispatch"),
        (None, {"moe_permute_fusion": True}, "moe_permute_fusion=False"),
        ("tp2", {}, "expert tensor parallel size 1"),
        (None, {"moe_expert_capacity_factor": 1.25}, "capacity padding"),
        (None, {"moe_router_padding_for_quantization": True}, "moe_router_padding_for_quantization"),
        (None, {"fp8": "hybrid"}, "no fp8/fp4"),
        (None, {"fp4": "e2m1"}, "no fp8/fp4"),
    ],
)
def test_install_expert_slot_routing_rejects_unsupported_configs(
    monkeypatch, dispatcher_override, config_override, message
):
    class Dispatcher:
        def __init__(self, tp_size=1):
            self.tp_size = tp_size

    _patch_alltoall_dispatcher(monkeypatch, Dispatcher)
    if dispatcher_override == "other":
        dispatcher = SimpleNamespace(tp_size=1)
    elif dispatcher_override == "tp2":
        dispatcher = Dispatcher(tp_size=2)
    else:
        dispatcher = Dispatcher(tp_size=1)
    mlp = SimpleNamespace(
        experts=nn.Identity(),
        token_dispatcher=dispatcher,
        config=_valid_mlp_config(**config_override),
    )
    reference = SimpleNamespace(token_counts_by_slot=(1, 1, 0), context=_context(), routing_plan=ContextVar("r"))
    with pytest.raises(AssertionError, match=message):
        expert_slots.install_expert_slot_routing(mlp, reference)
