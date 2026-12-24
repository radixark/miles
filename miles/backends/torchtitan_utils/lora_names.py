"""HF PEFT names for the torchtitan backend's LoRA adapter params, through the model's own state-dict adapter.

A fused projection (q/k/v, gate/up) carries one ``lora_a`` for all the HF projections it holds and stacks their
``lora_b`` rows exactly like its base weight, so ``lora_b`` splits through the adapter the way the base weight does
and each HF projection gets a copy of the shared ``lora_A``.

A grouped projection (a MoE layer's routed experts) carries one adapter per expert, ``lora_a`` ``[E, r, in]`` and
``lora_b`` ``[E, ..., r]``. They are named with the experts stacked, ``...experts.gate_proj.lora_A.weight``
``[E, r, in]``: the layout miles' adapter checkpoints keep expert adapters in, and one SGLang loads.

Needs no torchtitan, so the weight iterator imports without it."""

from collections.abc import Iterator, Mapping

import torch

from miles.backends.training_utils.checkpoint.adapter.key_mapping import split_expert_index

_PEFT_FACTOR_BY_TITAN_NAME = {"lora_a": "lora_A", "lora_b": "lora_B"}


def iter_hf_adapter_tensors(sd_adapter, model_state: Mapping[str, torch.Tensor]) -> Iterator[tuple[str, torch.Tensor]]:
    """The adapter params in ``model_state`` under HF PEFT names (``...q_proj.lora_A.weight``).

    A grouped projection's params must be whole (every expert), not one rank's shard of them."""
    for key, lora_b in model_state.items():
        parts = split_adapter_key(key)
        if parts is None or parts[1] != "lora_b":
            continue
        projection = parts[0]
        lora_a = model_state[f"{projection}.lora_a.weight"]
        hf_lora_bs = sd_adapter.to_hf({f"{projection}.weight": lora_b})
        if _has_expert_axis(lora_a):
            hf_lora_bs = _stacked_by_expert(hf_lora_bs, num_experts=lora_a.shape[0])
        for hf_name, hf_lora_b in hf_lora_bs.items():
            module = hf_name.removesuffix(".weight")
            yield f"{module}.{_PEFT_FACTOR_BY_TITAN_NAME['lora_a']}.weight", lora_a
            yield f"{module}.{_PEFT_FACTOR_BY_TITAN_NAME['lora_b']}.weight", hf_lora_b


def _has_expert_axis(lora_a: torch.Tensor) -> bool:
    """A grouped projection's ``lora_a`` has the expert axis in front of ``[r, in]``."""
    return lora_a.dim() == 3


def _stacked_by_expert(per_expert: Mapping[str, torch.Tensor], *, num_experts: int) -> dict[str, torch.Tensor]:
    """``...experts.<e>.gate_proj.weight`` tensors as one ``...experts.gate_proj.weight`` ``[E, ...]`` each.

    An adapter that keeps the experts packed (``...experts.gate_up_proj``) already names them stacked."""
    experts_by_module: dict[str, dict[int, torch.Tensor]] = {}
    stacked = {}
    for hf_name, tensor in per_expert.items():
        module, expert_index = split_expert_index(hf_name.removesuffix(".weight"))
        if expert_index is None:
            stacked[hf_name] = tensor
        else:
            experts_by_module.setdefault(module, {})[expert_index] = tensor
    for module, experts in experts_by_module.items():
        assert sorted(experts) == list(
            range(num_experts)
        ), f"{module}: the adapter named experts {sorted(experts)}, not all {num_experts}"
        stacked[f"{module}.weight"] = torch.stack([experts[e] for e in range(num_experts)])
    return stacked


def is_adapter_key(key: str) -> bool:
    return split_adapter_key(key) is not None


def split_adapter_key(key: str) -> tuple[str, str] | None:
    """``(base projection FQN, factor)`` for a titan adapter param key, else None."""
    for factor in _PEFT_FACTOR_BY_TITAN_NAME:
        suffix = f".{factor}.weight"
        if key.endswith(suffix):
            return key.removesuffix(suffix), factor
    return None


def projection_weight_shape(projection) -> tuple[int, ...]:
    """The whole weight's shape of a ``Linear`` / ``GroupedLinear``, from the module or its config: a rank's own
    tensor may hold only part of it."""
    shape: tuple[int, ...] = (projection.out_features, projection.in_features)
    if projection.num_linears > 1:
        shape = (projection.num_linears, *shape)
    if hasattr(projection, "group_size"):  # config-access-exempt: no torchtitan import here to isinstance against
        shape = (projection.group_size, *shape)
    return shape


def hf_export_names(sd_adapter, projection: str, weight_shape: tuple[int, ...]) -> list[str]:
    """The HF modules a titan projection's weight exports as: several for a fused projection, and for a grouped one
    those of every expert (``...experts.<e>.gate_proj``)."""
    probe = torch.empty(weight_shape, device="meta")
    return [name.removesuffix(".weight") for name in sd_adapter.to_hf({f"{projection}.weight": probe})]
