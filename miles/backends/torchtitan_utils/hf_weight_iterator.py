import functools
import glob
import json
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace

import safetensors
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from miles.backends.fsdp_utils.dtensor import gather_full_param
from miles.backends.torchtitan_utils import lora_names
from miles.backends.training_utils.weight_update.hf_weight_iterator import HfWeightIteratorBase
from miles.backends.training_utils.weight_update.hf_weight_iterator.atomic_groups import get_hf_atomic_update_groups
from miles.backends.training_utils.weight_update.hf_weight_iterator.checkpoint_towers import (
    has_checkpoint_towers,
    is_tower_key,
    iter_checkpoint_tower_units,
)
from miles.platforms import current_platform
from miles.utils.hf_utils.config import load_hf_config


class TitanHfWeightIterator(HfWeightIteratorBase):
    forced_placement = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._engine_dtypes = _checkpoint_dtypes(self.args.hf_checkpoint)
        self._native_target_dtypes_cache: dict[str, torch.dtype | None] = {}
        self._cast_buffer = _PinnedCastBuffer()
        hf_config = load_hf_config(self.args.hf_checkpoint)
        text_config = (
            getattr(hf_config, "text_config", None)
            or hf_config  # config-access-exempt: only multimodal checkpoints nest the decoder under text_config
        )
        self._q_lora_rank = (
            getattr(text_config, "q_lora_rank", None)
            or None  # config-access-exempt: HF models without query LoRA omit q_lora_rank
        )
        self._owned_towers: set[str] | None = None

    def _iter_hf_param_units(self, weights, *, materialize):
        # an engine sharing the slice over ICI takes each EP rank's experts from the paired trainer rank
        local_experts = self.args.update_weight_transfer_mode == "ici"
        owned_towers: set[str] | None = set() if self._owned_towers is None else None
        for name, tensor in hf_weights(
            self.model,
            complete_across_pp=self.placement.gather_pp,
            local_experts=local_experts,
            engine_dtypes=self._engine_dtypes,
            target_dtype_cache=self._native_target_dtypes_cache,
            cast_buffer=self._cast_buffer,
        ):
            if owned_towers is not None and is_tower_key(name):
                owned_towers.add(name)
            if materialize:
                yield [(name, self._to_engine_dtype(name, tensor))]
        if not has_checkpoint_towers(self.args.hf_checkpoint):
            return
        if self._owned_towers is None:
            if not self.placement.gather_pp and dist.is_initialized() and dist.get_world_size() > 1:
                gathered: list[set[str] | None] = [None] * dist.get_world_size()
                dist.all_gather_object(gathered, owned_towers)
                owned_towers = set().union(*gathered)
            self._owned_towers = owned_towers
        yield from iter_checkpoint_tower_units(
            self.args.hf_checkpoint, materialize=materialize, skip=self._owned_towers
        )

    def _to_engine_dtype(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        # experts split out of a grouped checkpoint tensor take its dtype
        target = _resolve_target_dtype(name, self._engine_dtypes)
        if target is None or tensor.dtype == target or not tensor.is_floating_point():
            return tensor
        return tensor.to(target)

    def _hf_atomic_update_groups(self):
        groups = get_hf_atomic_update_groups(self.model_name, q_lora_rank=self._q_lora_rank)
        if self.placement.gather_pp:
            return groups
        return [replace(group, optional=True) for group in groups]

    def _iter_hf_adapter_units(self, adapter, *, materialize):
        assert adapter is None, "the torchtitan backend trains a single LoRA adapter"
        for name, tensor in hf_adapter_weights(self.model, complete_across_pp=self.placement.gather_pp):
            if materialize:
                yield [(name, tensor)]


def hf_weights(
    trainer,
    *,
    complete_across_pp: bool = True,
    local_experts: bool = False,
    engine_dtypes: Mapping[str, torch.dtype] | None = None,
    target_dtype_cache: dict[str, torch.dtype | None] | None = None,
    cast_buffer: "_PinnedCastBuffer | None" = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    # FSDP2 CPU offload keeps the shards on the host; gather_full_param moves one tensor at a time
    offloaded = (
        not trainer.config.training.enable_cpu_offload
        and next(trainer.model_parts[0].parameters()).device.type == "cpu"
    )
    if offloaded:
        for part in trainer.model_parts:
            part.to(current_platform.current_device())
    try:
        yield from _hf_weights_on_device(
            trainer,
            complete_across_pp=complete_across_pp,
            local_experts=local_experts,
            engine_dtypes=engine_dtypes,
            target_dtype_cache=target_dtype_cache,
            cast_buffer=cast_buffer,
        )
    finally:
        if offloaded:
            for part in trainer.model_parts:
                part.cpu()
            torch.accelerator.empty_cache()


def hf_adapter_weights(trainer, *, complete_across_pp: bool) -> Iterator[tuple[str, torch.Tensor]]:
    """The LoRA adapter as HF PEFT tensors, gathered like the base weights. Only the adapter
    tensors visit the GPU, so an offloaded frozen base stays on the host."""
    adapter_state = {
        k: v.to(current_platform.current_device())
        for part in trainer.model_parts
        for k, v in part.state_dict().items()
        if lora_names.is_adapter_key(k)
    }
    adapter = dict(lora_names.iter_hf_adapter_tensors(_state_dict_adapter(trainer), adapter_state))
    layout = _StageLayout.from_trainer(trainer, complete_across_pp=complete_across_pp)
    yield from layout.stream(adapter)


def _state_dict_adapter(trainer):
    return trainer.engine.state_dict_adapter


@functools.cache
def _stage_process_groups(stage_ranks: tuple[tuple[int, ...], ...]) -> tuple:
    return tuple(dist.new_group(list(ranks)) for ranks in stage_ranks)


_GROUPED_EXPERTS = ".routed_experts."


def _hf_weights_on_device(
    trainer,
    *,
    complete_across_pp: bool,
    local_experts: bool,
    engine_dtypes: Mapping[str, torch.dtype] | None = None,
    target_dtype_cache: dict[str, torch.dtype | None] | None = None,
    cast_buffer: "_PinnedCastBuffer | None" = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    sd_adapter = _state_dict_adapter(trainer)
    state = {
        k: v for part in trainer.model_parts for k, v in part.state_dict().items() if not lora_names.is_adapter_key(k)
    }
    layout = _StageLayout.from_trainer(trainer, complete_across_pp=complete_across_pp)
    if target_dtype_cache is None:
        target_dtype_cache = {}
    if cast_buffer is None and layout.device.type != "cpu":
        cast_buffer = _PinnedCastBuffer()
    active_buffer = cast_buffer if layout.device.type != "cpu" else None

    dense = _precast_cpu_state(
        sd_adapter,
        {k: v for k, v in state.items() if _GROUPED_EXPERTS not in k},
        engine_dtypes,
        cache=target_dtype_cache,
    )
    yield from layout.stream(sd_adapter.to_hf(dense), engine_dtypes=engine_dtypes, cast_buffer=active_buffer)

    mine = sorted(k for k in state if _GROUPED_EXPERTS in k)
    if local_experts:
        yield from _local_experts(
            sd_adapter,
            state,
            mine,
            engine_dtypes=engine_dtypes,
            target_dtype_cache=target_dtype_cache,
            cast_buffer=active_buffer,
        )
        return
    everyone: list = [None] * layout.world
    dist.all_gather_object(everyone, mine)
    for key in sorted(set().union(*everyone)):
        if key in state:
            target = _single_key_target_dtype(sd_adapter, key, state[key], engine_dtypes, cache=target_dtype_cache)
            shard = _precast_cpu_shard(state[key], target, buffer=active_buffer)
            converted = sd_adapter.to_hf({key: gather_full_param(shard)})
        else:
            converted = {}
        yield from layout.stream(converted, engine_dtypes=engine_dtypes, cast_buffer=active_buffer)


def _local_experts(
    sd_adapter,
    state,
    keys: list[str],
    *,
    engine_dtypes: Mapping[str, torch.dtype] | None = None,
    target_dtype_cache: dict[str, torch.dtype | None] | None = None,
    cast_buffer: "_PinnedCastBuffer | None" = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """This rank's experts as whole HF tensors on its device, named by their global expert ids."""
    rank, world = dist.get_rank(), dist.get_world_size()
    device = current_platform.current_device()
    active_buffer = cast_buffer if device.type != "cpu" else None
    for key in keys:
        # under FSDP CPU offload the shards live on the host; cast to narrower checkpoint dtype on host before H2D
        target = _single_key_target_dtype(sd_adapter, key, state[key], engine_dtypes, cache=target_dtype_cache)
        shard = _precast_cpu_shard(state[key], target, buffer=active_buffer)
        converted = sd_adapter.to_hf({key: _on_device(shard, device)})
        if any(_GROUPED_EXPERT_NAME.search(name) for name in converted):
            yield from _grouped_experts_by_id(converted, titan_shape=state[key].shape, rank=rank, world=world)
            continue
        assert not any(isinstance(v, DTensor) for v in converted.values()), f"{key} is sharded within an expert"
        num_experts = state[key].shape[0]
        # the adapter records the split under the names it converts to, which may not be the grouped key's own
        # (DeepSeek-V3's splits w13 into w1_EFD and w3_EFD first)
        template = re.sub(r"(\d+)", "{}", key, count=1)
        experts_prefix = template[: template.index(_GROUPED_EXPERTS) + len(_GROUPED_EXPERTS)]
        splits = {span for name, span in sd_adapter.local_experts_indices.items() if name.startswith(experts_prefix)}
        assert len(splits) == 1, f"the adapter split {key} into expert ranges {sorted(splits)}, expected one"
        ((start, end),) = splits
        # the engine skips experts it does not own, so a different split would leave them stale silently
        assert (start, end) == (
            rank * num_experts // world,
            (rank + 1) * num_experts // world,
        ), f"rank {rank} holds experts [{start}, {end}) of {key}, not the engine's even split over {world} ranks"
        yield from converted.items()


# a grouped HF expert tensor's layout -> the per-expert projections stacked along its rows, in order
_PER_EXPERT_PROJECTIONS = {"gate_up_proj": ("gate_proj", "up_proj"), "down_proj": ("down_proj",)}
_GROUPED_LAYOUT = {
    projection: layout for layout, projections in _PER_EXPERT_PROJECTIONS.items() for projection in projections
}
_GROUPED_EXPERT_NAME = re.compile(rf"\.experts\.({'|'.join(_PER_EXPERT_PROJECTIONS)})$")
_PER_EXPERT_NAME = re.compile(rf"\.experts\.\d+\.({'|'.join(_GROUPED_LAYOUT)})\.weight$")


def _grouped_experts_by_id(
    converted: dict[str, DTensor], *, titan_shape: torch.Size, rank: int, world: int
) -> Iterator[tuple[str, torch.Tensor]]:
    """An adapter that keeps HF's grouped expert layout (Qwen3.5-MoE: experts.gate_up_proj [E, 2F, D]) returns this
    rank's Shard(0) slice still as a DTensor. The engine's grouped loader indexes all E experts, so this rank's experts
    go out under the per-expert names the engine also loads (experts.{id}.gate_proj.weight).

    Rank r must hold the engine EP rank r's experts, whole: FSDP alone (trainer EP = 1) or trainer EP over every
    rank both put them there."""
    for name, grouped in converted.items():
        assert isinstance(grouped, DTensor), f"{name} is not a DTensor sharded over the {world} ranks"
        num_experts = grouped.shape[0]
        local_shape, global_offset = compute_local_shape_and_global_offset(
            grouped.shape, grouped.device_mesh, grouped.placements
        )
        # the engine skips experts it does not own, so any other split would leave some stale silently
        assert (
            local_shape == (num_experts // world, *grouped.shape[1:])
            and global_offset[0] == rank * num_experts // world
            and num_experts % world == 0
        ), f"rank {rank} holds rows {global_offset[0]}+{local_shape} of {name}, not whole experts of an even split"
        # the per-expert split takes rows of torchtitan's [E, out, in] layout (w13 [E, 2, F, D] -> [E, 2F, D]);
        # an adapter that transposes them (gpt-oss: [E, D, 2F]) would send wrong per-expert tensors
        rows_by_columns = (titan_shape[1:-1].numel(), titan_shape[-1])
        assert (
            tuple(grouped.shape[1:]) == rows_by_columns
        ), f"{name} {tuple(grouped.shape)} is not torchtitan's {tuple(titan_shape)} with its projections stacked as rows"
        yield from _per_expert(name, grouped.to_local(), first_expert=rank * num_experts // world)


def _per_expert(name: str, local_experts: torch.Tensor, *, first_expert: int) -> Iterator[tuple[str, torch.Tensor]]:
    experts_name, layout = name.rsplit(".", 1)
    projections = _PER_EXPERT_PROJECTIONS[layout]
    for offset, expert in enumerate(local_experts):
        for projection, weight in zip(projections, expert.chunk(len(projections)), strict=True):
            yield f"{experts_name}.{first_expert + offset}.{projection}.weight", weight


def _grouped_expert_name(name: str) -> str:
    """The grouped checkpoint name a per-expert name was split from: experts.7.up_proj.weight -> experts.gate_up_proj."""
    match = _PER_EXPERT_NAME.search(name)
    if match is None:
        return name
    return f"{name[: match.start()]}.experts.{_GROUPED_LAYOUT[match.group(1)]}"


def _resolve_target_dtype(name: str, engine_dtypes: Mapping[str, torch.dtype] | None) -> torch.dtype | None:
    if not engine_dtypes:
        return None
    return engine_dtypes.get(name) or engine_dtypes.get(_grouped_expert_name(name))


def _local_shard(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _rewrap_dtensor(template: DTensor, local: torch.Tensor) -> DTensor:
    return DTensor.from_local(
        local,
        template.device_mesh,
        template.placements,
        shape=template.shape,
        stride=template.stride(),
        run_check=False,
    )


class _PinnedCastBuffer:
    """Reusable host buffer (pinned when the accelerator supports it) for pre-H2D dtype casts."""

    def __init__(self, *, pin_memory: bool = True) -> None:
        self._pin_memory = pin_memory
        self._storage: torch.Tensor | None = None

    @property
    def pin_memory(self) -> bool:
        return self._pin_memory

    def cast(self, local: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        nbytes = local.numel() * target_dtype.itemsize
        if nbytes == 0:
            return local.detach().to(dtype=target_dtype)
        if self._storage is None or self._storage.numel() < nbytes:
            self._storage = self._alloc(nbytes)
        buf = self._storage[:nbytes].view(target_dtype).view(local.shape)
        buf.copy_(local.detach())
        return buf

    def _alloc(self, nbytes: int) -> torch.Tensor:
        if self._pin_memory:
            try:
                return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
            except RuntimeError:
                self._pin_memory = False
        return torch.empty(nbytes, dtype=torch.uint8)


def _precast_target_dtype(tensor: torch.Tensor, target_dtype: torch.dtype | None) -> torch.dtype | None:
    """Return ``target_dtype`` when ``tensor`` is a CPU float shard that narrows to ``target_dtype``."""
    if target_dtype is None or not target_dtype.is_floating_point:
        return None
    local = _local_shard(tensor)
    if local.device.type != "cpu" or not local.is_floating_point() or target_dtype.itemsize >= local.dtype.itemsize:
        return None
    return target_dtype


def _precast_cpu_shard(
    tensor: torch.Tensor,
    target_dtype: torch.dtype | None,
    *,
    buffer: _PinnedCastBuffer | None = None,
) -> torch.Tensor:
    """Cast a host-resident float shard to a narrower checkpoint dtype before H2D transfer."""
    narrow = _precast_target_dtype(tensor, target_dtype)
    if narrow is None:
        return tensor
    local = _local_shard(tensor)
    if buffer is not None and local.is_contiguous():
        cast_local = buffer.cast(local, narrow)
    else:
        cast_local = local.detach().to(dtype=narrow)
    if not isinstance(tensor, DTensor):
        return cast_local
    return _rewrap_dtensor(tensor, cast_local)


_STRUCTURAL_TENSOR_OPS = frozenset(
    {
        torch.Tensor.view,
        torch.Tensor.reshape,
        torch.Tensor.flatten,
        torch.Tensor.unflatten,
        torch.Tensor.transpose,
        torch.Tensor.permute,
        torch.Tensor.movedim,
        torch.Tensor.swapaxes,
        torch.Tensor.swapdims,
        torch.Tensor.squeeze,
        torch.Tensor.unsqueeze,
        torch.Tensor.expand,
        torch.Tensor.contiguous,
        torch.Tensor.detach,
        torch.Tensor.clone,
        torch.Tensor.unbind,
        torch.Tensor.chunk,
        torch.Tensor.split,
        torch.Tensor.tensor_split,
        torch.Tensor.narrow,
        torch.Tensor.select,
        torch.Tensor.t,
        torch.Tensor.T.__get__,
        torch.Tensor.__getitem__,
        torch.reshape,
        torch.flatten,
        torch.unflatten,
        torch.transpose,
        torch.permute,
        torch.movedim,
        torch.swapaxes,
        torch.swapdims,
        torch.squeeze,
        torch.unsqueeze,
        torch.unbind,
        torch.chunk,
        torch.split,
        torch.tensor_split,
        torch.narrow,
        torch.select,
        torch.cat,
        torch.concat,
        torch.concatenate,
        torch.stack,
        torch.vstack,
        torch.hstack,
    }
)


def _is_inplace_op(func) -> bool:
    name = getattr(
        func, "__name__", ""
    )  # config-access-exempt: torch function dispatch targets can be callable objects without __name__
    return (
        (name.endswith("_") and not name.endswith("__"))
        or name == "__setitem__"
        or (name.startswith("__i") and name.endswith("__"))
    )


class _KeyTracker(torch.Tensor):
    """Zero-storage meta tensor tracking which native keys structurally feed each HF output."""

    _sources: frozenset[str]
    _non_structural: bool
    _tainted: set[str] | None

    @staticmethod
    def make(
        key: str,
        shape: torch.Size,
        dtype: torch.dtype,
        *,
        tainted: set[str] | None = None,
    ) -> "_KeyTracker":
        tracked = torch.empty(shape, dtype=dtype, device="meta").as_subclass(_KeyTracker)
        tracked._sources = frozenset({key})
        tracked._non_structural = False
        tracked._tainted = tainted
        return tracked

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        sources: set[str] = set()
        tainted_sets: list[set[str]] = []
        non_structural = func not in _STRUCTURAL_TENSOR_OPS
        mutated: list[_KeyTracker] = []
        if _is_inplace_op(func) and args and isinstance(args[0], _KeyTracker):
            mutated.append(args[0])
        out_kw = kwargs.get("out")
        if isinstance(out_kw, _KeyTracker):
            mutated.append(out_kw)
        elif isinstance(out_kw, (list, tuple)):
            mutated.extend(item for item in out_kw if isinstance(item, _KeyTracker))
        if mutated:
            non_structural = True

        def _unwrap(value):
            nonlocal non_structural
            if isinstance(value, _KeyTracker):
                sources.update(value._sources)
                non_structural = non_structural or value._non_structural
                if value._tainted is not None:
                    tainted_sets.append(value._tainted)
                return value.as_subclass(torch.Tensor)
            if isinstance(value, (list, tuple)):
                return type(value)(_unwrap(item) for item in value)
            return value

        result = func(*_unwrap(args), **{k: _unwrap(v) for k, v in kwargs.items()})
        frozen_sources = frozenset(sources)
        tainted = tainted_sets[0] if tainted_sets else None
        if mutated:
            for target in mutated:
                target._sources = frozen_sources
                target._non_structural = True
            for tainted_set in tainted_sets:
                tainted_set.update(frozen_sources)

        def _wrap(value):
            if isinstance(value, torch.Tensor):
                wrapped = value.as_subclass(_KeyTracker)
                wrapped._sources = frozen_sources
                wrapped._non_structural = non_structural
                wrapped._tainted = tainted
                return wrapped
            if isinstance(value, (list, tuple)):
                return type(value)(_wrap(item) for item in value)
            return value

        return _wrap(result)


def _infer_native_target_dtypes(
    sd_adapter,
    native_state: Mapping[str, torch.Tensor],
    engine_dtypes: Mapping[str, torch.dtype] | None,
) -> dict[str, torch.dtype]:
    if not engine_dtypes or not native_state:
        return {}
    tainted: set[str] = set()
    try:
        probe = {k: _KeyTracker.make(k, v.shape, v.dtype, tainted=tainted) for k, v in native_state.items()}
        converted = sd_adapter.to_hf(probe)
    except Exception:
        return {}

    candidates: dict[str, set[torch.dtype]] = {}
    ineligible: set[str] = set(tainted)
    for hf_name, out in converted.items():
        if not isinstance(out, _KeyTracker):
            continue
        target = _resolve_target_dtype(hf_name, engine_dtypes)
        for src_key in out._sources:
            if out._non_structural or target is None:
                ineligible.add(src_key)
            else:
                candidates.setdefault(src_key, set()).add(target)

    return {
        key: next(iter(dtypes)) for key, dtypes in candidates.items() if key not in ineligible and len(dtypes) == 1
    }


def _precast_cpu_state(
    sd_adapter,
    native_state: dict[str, torch.Tensor],
    engine_dtypes: Mapping[str, torch.dtype] | None,
    *,
    cache: dict[str, torch.dtype | None] | None = None,
) -> dict[str, torch.Tensor]:
    if not engine_dtypes or not any(_local_shard(v).device.type == "cpu" for v in native_state.values()):
        return native_state
    if cache is not None and all(k in cache for k in native_state):
        targets = {k: cache[k] for k in native_state if cache[k] is not None}
    else:
        targets = _infer_native_target_dtypes(sd_adapter, native_state, engine_dtypes)
        if cache is not None:
            for k in native_state:
                cache[k] = targets.get(k)
    if not targets:
        return native_state
    return {k: _precast_cpu_shard(v, targets.get(k)) for k, v in native_state.items()}


def _single_key_target_dtype(
    sd_adapter,
    key: str,
    tensor: torch.Tensor,
    engine_dtypes: Mapping[str, torch.dtype] | None,
    *,
    cache: dict[str, torch.dtype | None] | None = None,
) -> torch.dtype | None:
    if not engine_dtypes or _local_shard(tensor).device.type != "cpu":
        return None
    if cache is not None and key in cache:
        return cache[key]
    inferred = _infer_native_target_dtypes(sd_adapter, {key: tensor}, engine_dtypes)
    target = inferred.get(key)
    if cache is not None:
        cache[key] = target
    return target


def _on_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """``tensor`` with its local shard on ``device``; a DTensor keeps its mesh and placements."""
    local = _local_shard(tensor)
    if local.device == device:
        return tensor if isinstance(tensor, DTensor) else local.detach()
    moved = local.detach().to(device)
    if not isinstance(tensor, DTensor):
        return moved
    return _rewrap_dtensor(tensor, moved)


@dataclass(frozen=True)
class _StageLayout:
    world: int
    my_rank: int
    device: torch.device
    audience: frozenset[int]
    broadcast_group: dist.ProcessGroup | None

    @classmethod
    def from_trainer(cls, trainer, *, complete_across_pp: bool) -> "_StageLayout":
        world = dist.get_world_size()
        my_rank = dist.get_rank()
        stage_of: list = [None] * world
        pp_mesh = trainer.parallelism.get_optional_mesh("pp")
        my_stage_id = dist.get_rank(group=pp_mesh.get_group()) if pp_mesh is not None else 0
        dist.all_gather_object(stage_of, my_stage_id)
        stage_groups: dict[int, list[int]] = {}
        for rank, stage in enumerate(stage_of):
            stage_groups.setdefault(stage, []).append(rank)
        my_stage = stage_of[my_rank]
        if complete_across_pp:
            audience, broadcast_group = list(range(world)), None
        else:
            groups = _stage_process_groups(tuple(tuple(ranks) for _, ranks in sorted(stage_groups.items())))
            audience, broadcast_group = stage_groups[my_stage], groups[sorted(stage_groups).index(my_stage)]
        return cls(
            world=world,
            my_rank=my_rank,
            device=trainer.device,
            audience=frozenset(audience),
            broadcast_group=broadcast_group,
        )

    def stream(
        self,
        local: dict[str, torch.Tensor],
        *,
        engine_dtypes: Mapping[str, torch.dtype] | None = None,
        cast_buffer: _PinnedCastBuffer | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        local_targets = (
            {name: _precast_target_dtype(t, _resolve_target_dtype(name, engine_dtypes)) for name, t in local.items()}
            if engine_dtypes
            else {}
        )
        local_meta = {name: (tuple(t.shape), str(local_targets.get(name) or t.dtype)) for name, t in local.items()}
        gathered: list = [None] * self.world
        dist.all_gather_object(gathered, local_meta)
        active_buffer = cast_buffer if self.device.type != "cpu" else None

        if all(meta.keys() == local_meta.keys() for meta in gathered):
            for name in sorted(local):
                shard = _precast_cpu_shard(local[name], local_targets.get(name), buffer=active_buffer)
                yield name, gather_full_param(shard)
            return

        owners: dict[str, list[int]] = {}
        specs: dict[str, tuple] = {}
        for rank, meta in enumerate(gathered):
            for name, (shape, dtype) in meta.items():
                owners.setdefault(name, []).append(rank)
                if specs.setdefault(name, (shape, dtype)) != (shape, dtype):
                    raise RuntimeError(f"ranks disagree on the shape/dtype of {name}")

        names = [name for name in sorted(owners) if self.audience.intersection(owners[name])]
        for name in names:
            shape, dtype = specs[name]
            holders = [rank for rank in owners[name] if rank in self.audience]
            if self.my_rank in holders:
                shard = _precast_cpu_shard(local[name], local_targets.get(name), buffer=active_buffer)
                tensor = gather_full_param(shard).contiguous()
            else:
                tensor = torch.empty(
                    shape,
                    dtype=getattr(torch, dtype.split(".")[-1]),
                    device=self.device,  # config-access-exempt: torch dtype name comes from the broadcast tensor metadata
                )
            dist.broadcast(tensor, src=holders[0], group=self.broadcast_group)
            yield name, tensor
            del tensor


_SAFETENSORS_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
}


def _checkpoint_dtypes(hf_checkpoint: str) -> dict[str, torch.dtype]:
    index_path = os.path.join(hf_checkpoint, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
    else:
        shards = sorted(os.path.basename(p) for p in glob.glob(os.path.join(hf_checkpoint, "*.safetensors")))

    dtypes: dict[str, torch.dtype] = {}
    for shard in shards:
        with safetensors.safe_open(os.path.join(hf_checkpoint, shard), framework="pt") as handle:
            for name in handle.keys():
                dtype = _SAFETENSORS_DTYPES.get(handle.get_slice(name).get_dtype())
                if dtype is not None:
                    dtypes[name] = dtype
    return dtypes
