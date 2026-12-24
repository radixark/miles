"""The loop region of GLM LoopLM: what one slot hands to a later slot, and the damp blend.

A checkpoint stores ``P + L + C`` decoder layers and runs ``P + K * L + C`` slots: the ``L`` loop
layers run ``K`` times. Megatron builds one layer per slot; a later-cycle slot is an alias that
runs the first cycle's layer again (see ``layers.py``), so the loop weights exist once.
"""

import math
from collections.abc import Hashable
from dataclasses import dataclass, field

import torch
from sglang.srt.configs.glm_loop import GlmLoopLayout

from miles.kernels.attention.dsa import causal_ranges
from miles_plugins.models.glm_loop.reference import (
    damp_beta,
    damp_blend,
    own_bank_rows,
    topk_sources,
    window_positions,
)

_STATE_ATTR = "_glm_loop_state"


class _AddStandInGradients(torch.autograd.Function):
    """Identity whose backward adds the gradients that the consumers left on their stand-ins."""

    @staticmethod
    def forward(ctx, value, stand_ins):
        ctx.stand_ins = stand_ins
        return value.view_as(value)

    @staticmethod
    def backward(ctx, grad):
        for stand_in in ctx.stand_ins:
            if stand_in.grad is not None:
                grad = grad + stand_in.grad
        return grad, None


class CarriedTensors:
    """Tensors a slot leaves for later slots, with their gradient carried back to the slot that made them.

    A consumer never backpropagates into the producer's graph. It reads a stand-in leaf with the
    same value, its backward leaves the gradient there, and the producer adds the stand-ins'
    gradients to the tensor it published. This is the same gradient as sharing one graph, summed in
    a different order, and it also holds under activation recompute, where every chunk of layers is
    rerun on its own in reverse order: the consumer's chunk is rerun first and fills the stand-in,
    then the producer's chunk is rerun and publishes again. Entries are keyed and never dropped
    within a microbatch, because a rerun slot reads them out of forward order.
    """

    def __init__(self):
        self._values: dict[Hashable, torch.Tensor] = {}
        # Per key, one list shared by the published tensor's backward and by its consumers.
        self._stand_ins: dict[Hashable, list[torch.Tensor]] = {}

    def publish(self, key: Hashable, value: torch.Tensor) -> torch.Tensor:
        """Store ``value``; the caller must use the returned tensor, which receives the consumers' gradients."""
        if not torch.is_grad_enabled():
            # The no-grad forward of activation recompute. The value may still belong to an outer
            # graph (a chunk's own input), which a consumer must never reach.
            self._values[key] = value.detach()
            self._stand_ins[key] = []
            return value
        # The list already holds the stand-ins of consumers that were rerun before this producer,
        # and consumers that run after it append to the same list.
        value = _AddStandInGradients.apply(value, self._stand_ins.setdefault(key, []))
        self._values[key] = value
        return value

    def consume(self, key: Hashable) -> torch.Tensor:
        value = self._values[key]
        if not torch.is_grad_enabled():
            return value
        stand_in = value.detach().requires_grad_(True)
        self._stand_ins[key].append(stand_in)
        return stand_in


@dataclass
class LoopState:
    """What a slot leaves for later slots of the same microbatch."""

    # The slot that is running now; an aliased layer cannot tell it from its own layer number.
    slot: int | None = None
    # ("kv", loop offset): a first-cycle layer's KV; ("cycle_input", cycle): the input of a cycle.
    carried: CarriedTensors = field(default_factory=CarriedTensors)
    # Slot -> the top-k it attended over, for every slot outside the later cycles. Integer indices.
    topk: dict[int, torch.Tensor] = field(default_factory=dict)


def loop_state(packed_seq_params) -> LoopState:
    """The loop state of this microbatch, kept on its ``packed_seq_params`` like the DSA top-k holder."""
    state = getattr(
        packed_seq_params, _STATE_ATTR, None
    )  # config-access-exempt: the loop state is attached lazily under a dynamic key
    if state is None:
        state = LoopState()
        setattr(packed_seq_params, _STATE_ATTR, state)
    return state


def window_indices(cu_seqlens: torch.Tensor, tokens: int, swa_window: int) -> torch.Tensor:
    """Rows of a later cycle's own KV bank: each token's last ``swa_window`` positions in its own sequence.

    Returns [tokens, 1, swa_window] int32, -1 where the window reaches before the sequence start. The rows are
    offset by ``tokens``: the first cycle's bank holds rows [0, tokens).
    """
    starts, ends = causal_ranges(cu_seqlens)
    rows = own_bank_rows(window_positions(starts, ends, swa_window), tokens)
    return rows.to(torch.int32).unsqueeze(1)


class GlmLoopDampGates(torch.nn.ModuleList):
    """One ``Linear(hidden, 1)`` per cycle: how much of the cycle's output replaces its input."""

    def __init__(self, hidden_size: int, cycles: int, *, sequence_parallel: bool):
        super().__init__(torch.nn.Linear(hidden_size, 1, bias=True) for _ in range(cycles))
        # The reference initialization: every cycle starts at beta = 1 / cycles.
        for gate in self:
            torch.nn.init.zeros_(gate.weight)
            torch.nn.init.constant_(gate.bias, -math.log(cycles - 1) if cycles > 1 else 0.0)
        # Under sequence parallelism each TP rank gates its own tokens: finalize_model_grads sums the
        # gradients of parameters marked so over the TP group.
        for parameter in self.parameters():
            parameter.sequence_parallel = sequence_parallel

    def beta(self, cycle: int, cycle_input: torch.Tensor) -> torch.Tensor:
        return damp_beta(self[cycle], cycle_input)


class GlmLoopRegion:
    """Shared by every slot of one decoder block. A plain object: it registers no parameters."""

    def __init__(self, layout: GlmLoopLayout, indexer_types: list[str], index_topk: int, swa_window: int):
        self.layout = layout
        # Per slot: "full" runs the indexer, "shared" attends with another slot's top-k.
        self.indexer_types = tuple(indexer_types)
        # A checkpoint layer's own entry is that of its first slot: the later-cycle slots are marked "shared".
        first_slots = [layout.slots_of_physical(layer)[0] for layer in range(layout.physical_layers)]
        sources = topk_sources([self.indexer_types[slot] for slot in first_slots])
        # Slot outside the later cycles -> the slot whose top-k it attends with.
        self.topk_source_slots = {
            slot: first_slots[sources[layer]]
            for slot, layer in enumerate(layout.effective_to_physical)
            if self.later_cycle_offset(slot) is None
        }
        self.index_topk = index_topk
        self.swa_window = swa_window
        # Owned (registered) by the first loop slot's layer.
        self.damp_gates: GlmLoopDampGates | None = None
        # First-cycle slot -> its layer, for the later-cycle aliases.
        self.first_cycle_layers: dict[int, torch.nn.Module] = {}

    def later_cycle_offset(self, slot: int) -> int | None:
        """The loop offset of a slot that reruns a first-cycle layer, else None."""
        if self.layout.is_loop_slot(slot) and self.layout.cycle_index(slot) > 0:
            return self.layout.loop_offset(slot)
        return None

    def first_cycle_offset(self, slot: int) -> int | None:
        """The loop offset of a first-cycle slot, else None."""
        if self.layout.is_loop_slot(slot) and self.layout.cycle_index(slot) == 0:
            return self.layout.loop_offset(slot)
        return None

    def enter_slot(self, slot: int, hidden_states: torch.Tensor, packed_seq_params) -> torch.Tensor:
        """Mark ``slot`` as running; on a region boundary, commit the finished cycle and open the next."""
        state = loop_state(packed_seq_params)
        state.slot = slot
        if slot not in self.layout.region_boundaries:
            return hidden_states

        boundary = self.layout.region_boundaries.index(slot)
        if boundary > 0:
            finished_cycle = boundary - 1
            cycle_input = state.carried.consume(("cycle_input", finished_cycle))
            # beta is computed here, from the carried cycle input, so that its gradient (to the gate
            # and to the cycle input) is produced in the same recompute chunk as the blend.
            beta = self.damp_gates.beta(finished_cycle, cycle_input)
            hidden_states = damp_blend(cycle_input, beta, hidden_states)
        if boundary < self.layout.cycles:
            hidden_states = state.carried.publish(("cycle_input", boundary), hidden_states)
        return hidden_states
