"""Backend-neutral API for streaming training-side weights as HF-named tensors."""

import dataclasses
import itertools
from abc import ABC, abstractmethod
from argparse import Namespace
from collections.abc import Iterator, Mapping, Sequence
from typing import ClassVar

import torch

from miles.backends.training_utils.weight_update.hf_weight_iterator.bucketing import (
    AtomicUpdateGroup,
    assemble_atomic_update_groups,
    pack_units_by_size,
)


@dataclasses.dataclass(frozen=True)
class WeightUpdatePlacement:
    """Which training-side parallel dims the iterator gathers before yielding.

    A gathered dim: every yielded tensor is full along that dim on every rank
    of that dim's group. A non-gathered dim: each rank yields its own shard of
    the param set.
    """

    gather_pp: bool
    # Always gathered today unless a protocol explicitly relaxes them.
    gather_tp: bool = True
    # False: each rank yields the routed experts it holds.
    gather_ep: bool = True
    gather_fsdp: bool = True
    # True: each gathered tensor is yielded on exactly one of the ranks that hold it after the gathers (its data
    # replicas), the same one on every pass. Which one is the iterator's choice.
    spread_across_replicas: bool = False

    @property
    def is_full_gather(self) -> bool:
        return self.gather_pp and self.gather_tp and self.gather_ep and self.gather_fsdp


@dataclasses.dataclass(frozen=True)
class HfNameRoute:
    """The HF names each training rank needs, indexed by global rank: what the rollout engine rank it sends to
    loads. An iterator may then deliver a converted tensor only to the ranks that need it."""

    hf_names_by_rank: tuple[frozenset[str], ...]


def resolve_placement(required: WeightUpdatePlacement, forced: WeightUpdatePlacement | None) -> WeightUpdatePlacement:
    """Join of the protocol's required placement and the iterator's forced one:
    a dim is gathered if either side gathers it, and the gathered tensors are
    spread only if both sides spread them."""
    if forced is None:
        return dataclasses.replace(required, spread_across_replicas=False)
    return WeightUpdatePlacement(
        gather_pp=required.gather_pp or forced.gather_pp,
        gather_tp=required.gather_tp or forced.gather_tp,
        gather_ep=required.gather_ep or forced.gather_ep,
        gather_fsdp=required.gather_fsdp or forced.gather_fsdp,
        spread_across_replicas=required.spread_across_replicas and forced.spread_across_replicas,
    )


class HfWeightIteratorBase(ABC):
    """Streams a training model's weights as HF-named tensors.

    Collective: every training rank must drive the iterators in lockstep.
    Yielded tensors are freshly allocated per bucket and stay valid while the
    caller holds a reference.
    """

    # The least gathered, most spread placement this implementation can produce; None gathers what is required
    # and never spreads.
    forced_placement: ClassVar[WeightUpdatePlacement | None] = None
    supports_skip_checkpoint_towers: ClassVar[bool] = False
    # True when each rank yields only its own experts for an engine that takes them from it, whatever the
    # placement says: the ranks then stream different buckets.
    yields_rank_local_experts: bool = False
    checkpoint_tower_names: frozenset[str] = frozenset()

    def __init__(
        self,
        args: Namespace,
        model,
        *,
        placement: WeightUpdatePlacement,
        model_name: str,
        quantization_config: dict | None,
        yields_rank_local_experts: bool = False,
    ) -> None:
        self.args = args
        self.model = model
        self.placement = placement
        self.model_name = model_name
        self.quantization_config = quantization_config
        self.yields_rank_local_experts = yields_rank_local_experts

    @classmethod
    def build(
        cls,
        args: Namespace,
        model,
        *,
        required_placement: WeightUpdatePlacement,
        model_name: str,
        quantization_config: dict | None,
        yields_rank_local_experts: bool = False,
    ) -> "HfWeightIteratorBase":
        return cls(
            args,
            model,
            placement=resolve_placement(required_placement, cls.forced_placement),
            model_name=model_name,
            quantization_config=quantization_config,
            yields_rank_local_experts=yields_rank_local_experts,
        )

    def iter_hf_weights(
        self,
        weights: Mapping[str, torch.Tensor] | None,
        *,
        include_base: bool = True,
        adapters: Sequence[tuple[str, object]] = (),
        materialize: bool = True,
        route: HfNameRoute | None = None,
        include_checkpoint_towers: bool = True,
    ) -> Iterator[list[tuple[str, torch.Tensor]]]:
        """Model weights as size-bounded buckets of HF-named GPU tensors;
        atomic update groups are never split across buckets.

        ``weights``: backend-native named weights to read; None reads the live
        model parameters. ``adapters``: ``(lora_name, adapter_or_None)`` pairs
        whose tensors join the stream under ``{lora_name}:{hf_key}`` names.
        ``materialize=False`` joins every collective but yields no gathered tensor;
        a rank still yields the tensors of a non-gathered dim, which only it holds.
        Under ``spread_across_replicas`` every rank materializes and yields its share.
        ``route``: with it, a rank may receive only the tensors its route names;
        None gives every rank every tensor.
        """

        def prefixed_units(lora_name, adapter):
            for unit in self._iter_hf_adapter_units(adapter, materialize=materialize):
                yield [(f"{lora_name}:{name}", tensor) for name, tensor in unit]

        if not include_checkpoint_towers and not self.supports_skip_checkpoint_towers:
            raise NotImplementedError(f"{type(self).__name__} does not support include_checkpoint_towers=False")
        param_kwargs = {} if include_checkpoint_towers else {"include_checkpoint_towers": False}
        hf_param_units = (
            self._iter_hf_param_units(weights, materialize=materialize, route=route, **param_kwargs)
            if include_base
            else iter(())
        )
        assert not (adapters and self.placement.spread_across_replicas), "adapter tensors are not spread"
        for lora_name, adapter in adapters:
            hf_param_units = itertools.chain(hf_param_units, prefixed_units(lora_name, adapter))
        atomic_update_groups = self._hf_atomic_update_groups() if include_base and materialize else []
        if self.placement.spread_across_replicas:
            # a group arrives whole on the replica that takes it, and not at all on the others
            atomic_update_groups = [dataclasses.replace(group, optional=True) for group in atomic_update_groups]
        hf_param_units = assemble_atomic_update_groups(hf_param_units, atomic_update_groups)
        yield from pack_units_by_size(hf_param_units, self.args.update_weight_buffer_size)

    @abstractmethod
    def _iter_hf_param_units(
        self,
        weights: Mapping[str, torch.Tensor] | None,
        *,
        materialize: bool,
        route: HfNameRoute | None = None,
    ) -> Iterator[list[tuple[str, torch.Tensor]]]:
        """Backend hook: one unit per training-side parameter, holding every HF
        tensor it converted into (a weight, or weight + quant scales), honoring
        ``self.placement``. Collectives must run lockstep on every rank;
        ``materialize=False`` joins them and yields only this rank's own shard of
        a non-gathered dim. An implementation may ignore ``route`` and deliver
        every unit."""

    def _hf_atomic_update_groups(self) -> list[AtomicUpdateGroup]:
        """Backend hook: HF-namespace atomic groups for this model. Default none."""
        return []

    def iter_adapter_tensors(self, adapter, *, materialize: bool = True) -> Iterator[tuple[str, torch.Tensor]]:
        """Stream one adapter as ``(hf_key, tensor)`` pairs without buffering the full adapter on GPU.
        Collective: every rank must exhaust the iterator in lockstep; ``materialize=False`` joins the gathers and
        yields nothing."""
        for unit in self._iter_hf_adapter_units(adapter, materialize=materialize):
            yield from unit

    def materialize_adapter(self, adapter, *, materialize: bool = True) -> dict[str, torch.Tensor]:
        """One adapter as ``{hf_key: tensor}``, skipping the transport bucketing.
        Collective: ``materialize=False`` joins the gathers, returns {}."""
        return dict(self.iter_adapter_tensors(adapter, materialize=materialize))

    @abstractmethod
    def _iter_hf_adapter_units(self, adapter, *, materialize: bool) -> Iterator[list[tuple[str, torch.Tensor]]]:
        """Backend hook: this rank's slice of the adapter per ``self.placement``,
        one unit per parameter, bare ``hf_key`` names, rank-trimmed. Collectives
        must run lockstep on every rank; ``materialize=False`` joins them but
        yields nothing."""
