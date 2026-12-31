"""Routed-expert native-LoRA specs."""

from __future__ import annotations

import functools
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import replace

import torch
import torch.nn as nn

from miles.backends.megatron_utils.lora.native.modules.expert_slots import (
    ExpertSlotRouting,
    NativeMultiLoRAExpertAdapter,
    install_expert_slot_routing,
)
from miles.backends.megatron_utils.lora.native.modules.linear import (
    NativeLoRAAdapter,
    attach_adapter_forward,
    attach_delta_forward,
)
from miles.backends.megatron_utils.lora.native.modules.moe import (
    LoRAGroupedFC1,
    LoRAGroupedFC2,
    LoRAPerExpertLinear,
    LoRASharedExpertsAdapter,
)
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext


class GroupedExpertsSpec:
    """Shared-outer routed experts (shared A / per-expert B for gate/up, the reverse for down).

    The adapter widths come from the grouped host weights, so latent MoEs need no extra
    table entry. Shared experts stored as a list of sub-experts get one adapter over all of
    them here; a plain shared-expert MLP is adapted by the architecture's MLP spec instead.
    """

    gate_up_hf_leaves = ("w1", "w3")
    down_hf_leaf = "w2"
    # targets name the HF model's packed experts.gate_up_proj and experts.down_proj, not one expert
    packed_targets = False
    shared_outer = True
    hf_block_pattern: str | None = None

    @property
    def supported_targets(self) -> frozenset[str]:
        if self.packed_targets:
            return frozenset(("gate_up_proj", "down_proj"))
        return frozenset((*self.gate_up_hf_leaves, self.down_hf_leaf))

    def attach(self, mlp: nn.Module, layer: nn.Module, context: AttachContext) -> int:
        from megatron.core import parallel_state

        if not hasattr(
            mlp, "experts"
        ):  # config-access-exempt: distinguish routed-expert MLP hosts from dense MLP hosts
            return 0
        config = mlp.config
        experts = mlp.experts
        fc1, fc2 = experts.linear_fc1, experts.linear_fc2
        common = dict(
            num_local_experts=experts.num_local_experts,
            moe_intermediate=config.moe_ffn_hidden_size,
            is_ep=parallel_state.get_expert_model_parallel_world_size() > 1,
        )
        count = 0
        slotted: list[NativeMultiLoRAExpertAdapter] = []
        routing_plan: ContextVar[ExpertSlotRouting | None] = ContextVar("expert_lora_routing", default=None)
        fc1_ref, fc2_ref = fc1.weight0, fc2.weight0
        fc1_width = fc1_ref.shape[1]
        if fc1_ref.dtype == torch.uint8:
            # The MXFP4 bytes occupy fewer columns than the logical BF16 input; copy .allreduce
            # so Megatron DDP and checkpoint export treat the expert LoRA params like the host weights.
            fc1_width = fc1.in_features
            fc1_ref = fc1_ref.new_empty((), dtype=fc1.params_dtype)
            fc2_ref = fc2_ref.new_empty((), dtype=fc2.params_dtype)
            if hasattr(
                fc1.weight0, "allreduce"
            ):  # config-access-exempt: Megatron DDP marks expert weights with .allreduce
                fc1_ref.allreduce = fc1.weight0.allreduce
            if hasattr(
                fc2.weight0, "allreduce"
            ):  # config-access-exempt: Megatron DDP marks expert weights with .allreduce
                fc2_ref.allreduce = fc2.weight0.allreduce
        fc1_prefix = context.naming.block_prefix(layer, fc1.weight0, list(self.gate_up_hf_leaves))
        # a selector names one expert ("experts.*.w1") or the packed module; shared-outer adapters cover them all
        if self.packed_targets:
            fc1_selectors = ["gate_up_proj"]
        else:
            fc1_selectors = [f"0.{leaf}" for leaf in self.gate_up_hf_leaves]
        if any(context.lora.selects(f"{fc1_prefix}{selector}") for selector in fc1_selectors):
            experts.lora_fc1_adapter = _build_expert_adapter(
                lambda slot_context: LoRAGroupedFC1(
                    hf_prefix=fc1_prefix,
                    hf_leaves=self.gate_up_hf_leaves,
                    reference=fc1_ref,
                    context=slot_context,
                    width=fc1_width,
                    **common,
                ),
                context,
                slotted,
                routing_plan,
            )
            attach_adapter_forward(fc1, experts.lora_fc1_adapter)
            count += 1
        fc2_prefix = context.naming.block_prefix(layer, fc2.weight0, [self.down_hf_leaf])
        fc2_selector = "down_proj" if self.packed_targets else f"0.{self.down_hf_leaf}"
        if context.lora.selects(f"{fc2_prefix}{fc2_selector}"):
            experts.lora_fc2_adapter = _build_expert_adapter(
                lambda slot_context: LoRAGroupedFC2(
                    hf_prefix=fc2_prefix,
                    hf_leaf=self.down_hf_leaf,
                    reference=fc2_ref,
                    context=slot_context,
                    width=fc2.weight0.shape[0],
                    **common,
                ),
                context,
                slotted,
                routing_plan,
            )
            attach_adapter_forward(fc2, experts.lora_fc2_adapter)
            count += 1

        if slotted:
            install_expert_slot_routing(mlp, slotted[0])

        shared = getattr(
            mlp, "shared_experts", None
        )  # absent on MoEs without shared experts  # config-access-exempt: MoE implementations may omit shared experts
        if shared is not None and hasattr(
            shared, "experts"
        ):  # config-access-exempt: shared experts may themselves use a grouped expert wrapper
            count += self._attach_shared(shared, layer, context)
        return count

    @staticmethod
    def _attach_shared(shared: nn.Module, layer: nn.Module, context: AttachContext) -> int:
        subs = list(shared.experts)
        local_intermediate = shared.experts[0].linear_fc1.weight.shape[0] // 2
        adapter = LoRASharedExpertsAdapter(
            hf_prefix=context.naming.block_prefix(layer, subs[0].linear_fc1.weight, ["w1", "w3", "w2"]),
            fc1_reference=subs[0].linear_fc1.weight,
            fc2_reference=subs[0].linear_fc2.weight,
            context=context,
            num_shared=len(subs),
            local_intermediate=local_intermediate,
        )
        shared.lora_adapter = adapter

        for index, sub in enumerate(subs):
            for host_attr, delta in (("linear_fc1", adapter.fc1_delta), ("linear_fc2", adapter.fc2_delta)):
                host = getattr(
                    sub, host_attr
                )  # config-access-exempt: the expert architecture selects the host projection attribute
                attach_delta_forward(host, functools.partial(_sub_expert_delta, delta, index), adapter.add_delta)
                adapter.bind_host(host)
        return 1


class PackedGroupedExpertsSpec(GroupedExpertsSpec):
    """Routed experts an HF model packs in ``experts.gate_up_proj`` and ``experts.down_proj``, exported as
    ``gate_proj``/``up_proj``/``down_proj``."""

    gate_up_hf_leaves = ("gate_proj", "up_proj")
    down_hf_leaf = "down_proj"
    packed_targets = True
    hf_block_pattern = r"mlp\.experts"


class ErgoExpertsSpec:
    """Ergo's ungated routed experts as ``feed_forward.experts.up_proj`` / ``down_proj``: per-expert A and B on each
    grouped projection. Both deltas land inside ``self.experts``, so before the plugin's per-expert output norm."""

    gate_up_hf_leaves = ("up_proj",)
    down_hf_leaf = "down_proj"
    packed_targets = False
    shared_outer = False
    hf_block_pattern = r"feed_forward\.experts"
    supported_targets = frozenset((*gate_up_hf_leaves, down_hf_leaf))

    def attach(self, mlp: nn.Module, layer: nn.Module, context: AttachContext) -> int:
        from megatron.core import parallel_state

        if not hasattr(
            mlp, "experts"
        ):  # config-access-exempt: distinguish routed-expert MLP hosts from dense MLP hosts
            return 0
        experts = mlp.experts
        is_ep = parallel_state.get_expert_model_parallel_world_size() > 1
        count = 0
        slotted: list[NativeMultiLoRAExpertAdapter] = []
        routing_plan: ContextVar[ExpertSlotRouting | None] = ContextVar("expert_lora_routing", default=None)
        for host, leaf, adapter_attr in (
            (experts.linear_fc1, "up_proj", "lora_fc1_adapter"),
            (experts.linear_fc2, "down_proj", "lora_fc2_adapter"),
        ):
            prefix = context.naming.block_prefix(layer, host.weight0, [leaf])
            if not context.lora.selects(f"{prefix}{leaf}"):
                continue
            out_features, in_features = host.weight0.shape
            adapter = _build_expert_adapter(
                lambda slot_context, host=host, leaf=leaf, prefix=prefix, out_f=out_features, in_f=in_features: (
                    LoRAPerExpertLinear(
                        hf_prefix=prefix,
                        hf_leaf=leaf,
                        reference=host.weight0,
                        context=slot_context,
                        num_local_experts=experts.num_local_experts,
                        in_features=in_f,
                        out_features=out_f,
                        is_ep=is_ep,
                    )
                ),
                context,
                slotted,
                routing_plan,
            )
            setattr(experts, adapter_attr, adapter)
            attach_adapter_forward(host, adapter)
            count += 1
        if slotted:
            install_expert_slot_routing(mlp, slotted[0])
        return count


class DeepSeekV4GroupedExpertsSpec(GroupedExpertsSpec):
    """DeepSeek-V4's routed experts under the raw converter's names, ``ffn.experts.<n>.w1``/``w3`` (gate/up) and
    ``w2``."""

    hf_block_pattern = r"ffn\.experts\.(?:\d+|\*)"


def _sub_expert_delta(delta, index: int, x: torch.Tensor, host: nn.Module, *_host_args) -> torch.Tensor:
    return delta(x, host, index)


def _build_expert_adapter(
    build: Callable[[AttachContext], NativeLoRAAdapter],
    context: AttachContext,
    slotted: list[NativeMultiLoRAExpertAdapter],
    routing_plan: ContextVar[ExpertSlotRouting | None],
) -> NativeLoRAAdapter | NativeMultiLoRAExpertAdapter:
    if context.lora.num_slots is None:
        return build(context)
    adapters = [
        build(replace(context, lora=replace(context.lora, seed=context.lora.seed + slot)))
        for slot in range(context.lora.num_slots)
    ]
    adapter = NativeMultiLoRAExpertAdapter(adapters, context, routing_plan)
    slotted.append(adapter)
    return adapter
