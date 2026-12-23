"""What the GLM LoopLM reference computes, read by every trainer of this model here.

This spec (``loop_region.py``), torchtitan's ``glm_loop`` and the Megatron-Bridge plugin each drive the
cycles and carry the first cycle's KV their own way; the facts and the math below are the reference's,
so they are written once. Torch only: the Megatron-Bridge plugin and every model's weight conversion
import this module.
"""

from collections.abc import Sequence

import torch


def topk_sources(indexer_types: Sequence[str]) -> list[int]:
    """For each checkpoint layer, the layer whose indexer top-k it attends with: itself when "full", else the
    source of the layer before it, in checkpoint order (a later cycle writes no top-k, so the chain runs through
    the first cycle only)."""
    sources: list[int] = []
    for layer, indexer_type in enumerate(indexer_types):
        if indexer_type == "full":
            sources.append(layer)
        elif sources:
            sources.append(sources[-1])
        else:
            raise ValueError("the first GLM LoopLM layer must run the indexer: no earlier layer can share a top-k")
    return sources


def unsupported_loop_variants(text_config) -> dict[str, bool]:
    """The loop variants no trainer here implements, by reason; building one would give the wrong model silently."""
    swa_sink = getattr(text_config, "loop_swa_sink", 0)  # config-access-exempt: optional in the HF config
    return {"loop_swa_sink must be 0": swa_sink != 0}


def damp_gate_module_name(cycle: int) -> str:
    """The checkpoint's module name of cycle ``cycle``'s damp gate, a ``Linear(hidden, 1)``."""
    return f"loop_region_gate_1_{cycle}"


def damp_beta(gate: torch.nn.Module, cycle_input: torch.Tensor) -> torch.Tensor:
    """How much of a cycle's output replaces its input, from that cycle's ``Linear(hidden, 1)`` gate."""
    # Weightless RMSNorm in the residual dtype with the dtype's default eps, as the reference computes it.
    gate_input = torch.nn.functional.rms_norm(cycle_input, (cycle_input.shape[-1],))
    return torch.sigmoid(gate(gate_input))


def damp_blend(cycle_input: torch.Tensor, beta: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """The hidden states a finished cycle hands on: its input moved ``beta`` of the way to its output."""
    return cycle_input + beta * (hidden_states - cycle_input)


def window_positions(starts: torch.Tensor, ends: torch.Tensor, window: int) -> torch.Tensor:
    """A later cycle's window over its own KV: for each query row with keys ``[start, end)``, the positions
    ``end - 1, end - 2, ...``, ``window`` of them, -1 before the start. ``[..., window]`` int64."""
    positions = ends.unsqueeze(-1).to(torch.int64) - 1 - torch.arange(window, device=ends.device)
    return positions.masked_fill(positions < starts.unsqueeze(-1).to(torch.int64), -1)


def own_bank_rows(own_keys: torch.Tensor, first_bank_rows: int) -> torch.Tensor:
    """A later cycle attends over two banks in one softmax: rows ``[0, first_bank_rows)`` are the first cycle's KV,
    its own KV follows. Turns indices into its own KV (-1: none) into rows of the two banks."""
    return torch.where(own_keys >= 0, own_keys + first_bank_rows, -1)
