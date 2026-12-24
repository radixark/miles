"""LoRA for the torchtitan backend: torchtitan's ``LoRATransform`` adapts exactly the projections miles' HF targets
name; ``lora_names`` names the trained adapters back as HF PEFT tensors.

A dense projection is a ``Linear``; a MoE layer's routed experts are two ``GroupedLinear`` (gate/up and down), whose
adapters hold one ``lora_A`` / ``lora_B`` pair per expert. HF targets name the experts of a layer together
(``...mlp.experts.gate_up_proj``, ``...mlp.experts.down_proj``), so a grouped projection is adapted for all of its
experts."""

import itertools

from torchtitan.config.transform import LoRATransform
from torchtitan.config.transform.apply import transform_model_config_
from torchtitan.models.base import BaseModel
from torchtitan.models.common import lora as titan_lora
from torchtitan.models.common.linear import GroupedLinear, Linear

from miles.backends.torchtitan_utils.lora_names import hf_export_names, projection_weight_shape
from miles.backends.training_utils.checkpoint.adapter.key_mapping import packed_expert_modules
from miles.utils.lora.utils import matches_lora_target


def convert_model_config(
    model_config: BaseModel.Config, *, hf_targets: list[str], rank: int, alpha: float
) -> BaseModel.Config:
    """``model_config`` with LoRA on exactly the projections ``hf_targets`` name."""
    _adapt_replicated_projections()
    sd_adapter = model_config._owner.state_dict_adapter_cls(model_config, None)
    projections = itertools.chain(model_config.traverse(Linear.Config), model_config.traverse(GroupedLinear.Config))
    hf_names_by_projection = {fqn: _hf_target_names(sd_adapter, fqn, cfg) for fqn, cfg, _, _ in projections}
    target_modules = _target_modules(hf_names_by_projection, hf_targets)
    return transform_model_config_(
        model_config, [LoRATransform(rank=rank, alpha=alpha, target_modules=sorted(target_modules))]
    )


_adapts_replicated_projections = False


def _adapt_replicated_projections() -> None:
    """Give the adapters of a projection whose weight is replicated across TP replicated weights too.

    torchtitan derives an adapter's sharding from a row- or column-parallel base weight and asserts on any other.
    MLA's q and kv down-projections keep a replicated weight, so their update ``B A`` is replicated as well.
    """
    global _adapts_replicated_projections
    if _adapts_replicated_projections:
        return
    replicated = titan_lora.dense_param_placement(tp=titan_lora.spmd.R)
    adapter_sharding = titan_lora._LoRALinearMixin._adapter_sharding

    def adapter_sharding_with_replicated(base_sharding):
        base_weight = base_sharding.state_shardings.get("weight") if base_sharding else None
        if base_weight == replicated:
            sharding = titan_lora.ShardingConfig(state_shardings={"weight": replicated})
            return sharding, sharding
        return adapter_sharding(base_sharding)

    titan_lora._LoRALinearMixin._adapter_sharding = staticmethod(adapter_sharding_with_replicated)
    _adapts_replicated_projections = True


def _hf_target_names(sd_adapter, projection: str, cfg: Linear.Config | GroupedLinear.Config) -> list[str]:
    """The HF modules LoRA targets name ``projection`` by: the ones its weight exports as, and for a grouped
    projection its experts' packed names."""
    names = hf_export_names(sd_adapter, projection, projection_weight_shape(cfg))
    return packed_expert_modules(names) if isinstance(cfg, GroupedLinear.Config) else names


def _is_targeted(hf_name: str, hf_targets: list[str]) -> bool:
    return any(matches_lora_target(hf_name, target) for target in hf_targets)


def _target_modules(hf_names_by_projection: dict[str, list[str]], hf_targets: list[str]) -> set[str]:
    """The projection FQNs whose HF projections are exactly the targeted ones.

    A fused projection shares one ``lora_A`` across the HF projections it holds, so it is adapted for all of them
    or for none; a target set that splits one fails here, before the model is built.
    """
    exported = [name for names in hf_names_by_projection.values() for name in names]
    missing = [target for target in hf_targets if not any(matches_lora_target(name, target) for name in exported)]
    if missing:
        raise ValueError(
            f"LoRA targets {missing} name no projection the torchtitan model exports (a tied lm_head has no weight "
            "of its own)"
        )

    targeted = {
        fqn: names for fqn, names in hf_names_by_projection.items() if any(_is_targeted(n, hf_targets) for n in names)
    }
    split = {
        fqn: sorted(names) for fqn, names in targeted.items() if not all(_is_targeted(n, hf_targets) for n in names)
    }
    if split:
        fqn, names = next(iter(split.items()))
        raise ValueError(
            f"torchtitan fuses {names} into {fqn}, which shares one lora_A across them, so it cannot adapt only "
            f"some of them; target all of them or none (requested {hf_targets})"
        )
    return set(targeted)
