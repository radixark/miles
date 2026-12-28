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
        # an engine sharing the slice over ICI takes each EP rank's experts from the paired trainer rank
        self.yields_rank_local_experts = self.args.update_weight_transfer_mode == "ici"

    def _iter_hf_param_units(self, weights, *, materialize):
        owned_towers: set[str] | None = set() if self._owned_towers is None else None
        engine_size = self.args.rollout_num_gpus_per_engine if self.yields_rank_local_experts else None
        if self.yields_rank_local_experts:
            yield from _group_local_expert_units(
                (
                    [(name, self._to_engine_dtype(name, tensor))]
                    for name, tensor in self._iter_raw_hf_weights(owned_towers, engine_size)
                    if materialize
                ),
                self.args.update_weight_buffer_size,
            )
        else:
            for name, tensor in self._iter_raw_hf_weights(owned_towers, engine_size):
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

    def _iter_raw_hf_weights(self, owned_towers: set[str] | None, engine_size: int | None):
        for name, tensor in hf_weights(
            self.model,
            complete_across_pp=self.placement.gather_pp,
            local_experts=self.yields_rank_local_experts,
            engine_size=engine_size,
            engine_dtypes=self._engine_dtypes,
            gather_fsdp=self.placement.gather_fsdp,
        ):
            if owned_towers is not None and is_tower_key(name):
                owned_towers.add(name)
            yield name, tensor

    def _to_engine_dtype(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        target = self._engine_dtypes.get(name)
        if target is None or tensor.dtype == target or not tensor.is_floating_point():
            return tensor
        return tensor.to(target)

    def _hf_atomic_update_groups(self):
        groups = get_hf_atomic_update_groups(self.model_name, q_lora_rank=self._q_lora_rank, native_v4_names=True)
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
    engine_size: int | None = None,
    engine_dtypes: Mapping[str, torch.dtype] | None = None,
    gather_fsdp: bool = True,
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
            engine_size=engine_size,
            engine_dtypes=engine_dtypes,
            gather_fsdp=gather_fsdp,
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


def adapter_splits_experts_per_rank(sd_adapter) -> bool:
    """Whether ``sd_adapter`` converts grouped routed experts into per-expert HF keys (which differ per rank)."""
    from_hf_map = (
        getattr(sd_adapter, "from_hf_map", None) or {}
    )  # config-access-exempt: StateDictAdapter subclasses expose from_hf_map
    return any(
        _GROUPED_EXPERTS in tt_key and hf_key.count("{}") > tt_key.count("{}")
        for hf_key, tt_key in from_hf_map.items()
        if isinstance(tt_key, str)
    )


def _hf_weights_on_device(
    trainer,
    *,
    complete_across_pp: bool,
    local_experts: bool,
    engine_size: int | None = None,
    engine_dtypes: Mapping[str, torch.dtype] | None = None,
    gather_fsdp: bool = True,
) -> Iterator[tuple[str, torch.Tensor]]:
    sd_adapter = _state_dict_adapter(trainer)
    state = {
        k: v for part in trainer.model_parts for k, v in part.state_dict().items() if not lora_names.is_adapter_key(k)
    }

    def is_expert(key):
        return _GROUPED_EXPERTS in key and not key.endswith(".routed_experts.output_postprocess.weight")

    if not gather_fsdp:
        if trainer.parallelism.get_optional_mesh("pp") is not None:
            raise NotImplementedError("local FSDP weight export does not support PP yet")
        device = current_platform.current_device()
        dense = {k: _on_device(v, device) for k, v in state.items() if not is_expert(k)}
        yield from sorted(sd_adapter.to_hf(dense).items())
        for key in sorted(k for k in state if is_expert(k)):
            yield from sorted(sd_adapter.to_hf({key: _on_device(state[key], device)}).items())
        return
    layout = _StageLayout.from_trainer(trainer, complete_across_pp=complete_across_pp)

    dense = {k: v for k, v in state.items() if not is_expert(k)}
    yield from layout.stream(sd_adapter.to_hf(dense))

    mine = sorted(k for k in state if is_expert(k))
    if local_experts:
        assert (
            engine_size is not None and engine_dtypes is not None
        ), "local experts go to a rank of an engine; pass the engine's size and checkpoint dtypes"
        yield from _local_experts(sd_adapter, state, mine, engine_size=engine_size, engine_dtypes=engine_dtypes)
        return
    everyone: list = [None] * layout.world
    dist.all_gather_object(everyone, mine)
    for key in sorted(set().union(*everyone)):
        yield from layout.stream(sd_adapter.to_hf({key: gather_full_param(state[key])}) if key in state else {})


def _local_experts(
    sd_adapter, state, keys: list[str], *, engine_size: int, engine_dtypes: Mapping[str, torch.dtype]
) -> Iterator[tuple[str, torch.Tensor]]:
    """This rank's experts as whole HF tensors on its device, grouped for GPT-OSS and Muse Spark or named by global expert id.

    Trainer rank i feeds TP rank i % k of an engine of k = ``engine_size`` devices (ICI pairs engine slice rank d with
    trainer rank (d - trainer ranks) % trainer ranks), which loads only EP shard i % k of k. So rank i must hold
    exactly that shard: FSDP over one engine's worth of ranks (k = trainer ranks), or HSDP whose shard group is one
    engine (experts Shard(0) along dp_shard = k, replicated along dp_replicate). Any other split is refused below."""
    rank, world = dist.get_rank() % engine_size, engine_size
    device = current_platform.current_device()
    if adapter_splits_experts_per_rank(sd_adapter):
        yield from _split_local_experts(sd_adapter, state, keys, device=device, rank=rank, world=world)
        return
    fused = type(sd_adapter).__name__ in {"GptOssStateDictAdapter", "SparkAdapter", "Inkling2Weights"}
    expert_name = _FUSED_EXPERT_NAME if fused else _GROUPED_EXPERT_NAME
    # the adapter's cost is per call, not per tensor, so keys of one torchtitan layout convert together
    keys_by_layout: dict[tuple[int, int], list[str]] = {}
    for key in keys:
        keys_by_layout.setdefault((state[key].shape[1:-1].numel(), state[key].shape[-1]), []).append(key)
    for rows_by_columns, layout_keys in keys_by_layout.items():
        # converted where the shards live: under FSDP CPU offload each tensor reaches the device only as it goes out
        converted = sd_adapter.to_hf({key: state[key].detach() for key in layout_keys})
        not_grouped = [name for name in converted if not expert_name.search(name)]
        assert (
            converted and not not_grouped
        ), f"the adapter converted {layout_keys} to {list(converted)}, not grouped experts"
        yield from _grouped_experts(
            converted,
            rows_by_columns=rows_by_columns,
            fused=fused,
            engine_dtypes=engine_dtypes,
            device=device,
            rank=rank,
            world=world,
        )


def _split_local_experts(
    sd_adapter, state, keys: list[str], *, device: torch.device, rank: int, world: int
) -> Iterator[tuple[str, torch.Tensor]]:
    """An adapter that splits experts itself (DeepSeek-V3, GLM) returns this rank's experts as plain tensors."""
    for key in keys:
        # under FSDP CPU offload the shards live on the host; the bucket goes out from the device
        converted = sd_adapter.to_hf({key: _on_device(state[key], device)})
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
        ), f"EP rank {rank} holds experts [{start}, {end}) of {key}, not the engine's even split over {world} ranks"
        yield from converted.items()


# a grouped HF expert tensor's layout -> the per-expert projections stacked along its rows, in order
_PER_EXPERT_PROJECTIONS = {"gate_up_proj": ("gate_proj", "up_proj"), "down_proj": ("down_proj",)}
_EXPERT_PROJECTION = rf"\.experts\.({'|'.join(_PER_EXPERT_PROJECTIONS)})"
_GROUPED_EXPERT_NAME = re.compile(rf"{_EXPERT_PROJECTION}$")
_FUSED_EXPERT_NAME = re.compile(rf"(?:{_EXPERT_PROJECTION}(_bias)?|\.experts\.w(13|2)_weight)$")


def _grouped_experts(
    converted: dict[str, DTensor],
    *,
    rows_by_columns: tuple[int, int],
    fused: bool,
    engine_dtypes: Mapping[str, torch.dtype],
    device: torch.device,
    rank: int,
    world: int,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Send whole experts from the shard owned by the paired engine rank.

    GPT-OSS, Muse Spark and Inkling2 load local expert stacks directly. Qwen's grouped
    loader indexes all experts, so send its local slice under per-expert names with global ids instead.
    """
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
        ), (
            f"this rank feeds engine EP rank {rank} of {world} but holds rows {global_offset[0]}+{local_shape} of "
            f"{name} ({grouped.placements} over mesh {tuple(grouped.device_mesh.shape)}), not whole experts of an "
            "even split"
        )
        # One move and cast per local tensor, including when FSDP offloads the shards to CPU.
        local = grouped.to_local().to(device=device, dtype=engine_dtypes.get(name, grouped.dtype))
        if fused:
            yield name, local
            continue
        # Splitting rows is only valid for projections stacked in torchtitan's [E, out, in] layout.
        assert (
            tuple(grouped.shape[1:]) == rows_by_columns
        ), f"{name} {tuple(grouped.shape)} is not torchtitan's {rows_by_columns} with its projections stacked as rows"
        yield from _per_expert(name, local, first_expert=rank * num_experts // world)


def _per_expert(name: str, local_experts: torch.Tensor, *, first_expert: int) -> Iterator[tuple[str, torch.Tensor]]:
    experts_name, layout = name.rsplit(".", 1)
    projections = _PER_EXPERT_PROJECTIONS[layout]
    for offset, expert in enumerate(local_experts):
        for projection, weight in zip(projections, expert.chunk(len(projections)), strict=True):
            yield f"{experts_name}.{first_expert + offset}.{projection}.weight", weight


_LOCAL_EXPERT_UNIT = re.compile(r"^(.+\.experts)\.\d+\.(gate_proj|up_proj|down_proj)\.weight$")


def _group_local_expert_units(
    units: Iterator[list[tuple[str, torch.Tensor]]],
    max_bytes: int,
) -> Iterator[list[tuple[str, torch.Tensor]]]:
    """Keep one layer's local expert projections together when they fit in ``max_bytes``.

    Size-only bucketing cuts across layer boundaries at different offsets, forcing XLA to compile a
    separate ``torch.cat`` and engine load graph per bucket on the first ICI weight sync.
    """
    pending: list[tuple[str, torch.Tensor]] = []
    pending_key: tuple[str, str] | None = None
    pending_bytes = 0
    for unit in units:
        match = _LOCAL_EXPERT_UNIT.match(unit[0][0]) if len(unit) == 1 else None
        key = (match.group(1), "gate_up" if match.group(2) != "down_proj" else "down") if match else None
        unit_bytes = sum(t.nbytes for _, t in unit)
        if key is None or key != pending_key or pending_bytes + unit_bytes >= max_bytes:
            if pending:
                yield pending
                pending, pending_key, pending_bytes = [], None, 0
        if key is None:
            yield unit
            continue
        pending.extend(unit)
        pending_key = key
        pending_bytes += unit_bytes
    if pending:
        yield pending


def _on_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """``tensor`` with its local shard on ``device``; a DTensor keeps its mesh and placements."""
    local = tensor.to_local() if isinstance(tensor, DTensor) else tensor
    local = local.detach().to(device)
    if not isinstance(tensor, DTensor):
        return local
    return DTensor.from_local(
        local, tensor.device_mesh, tensor.placements, shape=tensor.shape, stride=tensor.stride(), run_check=False
    )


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

    def stream(self, local: dict[str, torch.Tensor]) -> Iterator[tuple[str, torch.Tensor]]:
        local_meta = {name: (tuple(t.shape), str(t.dtype)) for name, t in local.items()}
        gathered: list = [None] * self.world
        dist.all_gather_object(gathered, local_meta)

        if all(meta.keys() == local_meta.keys() for meta in gathered):
            for name in sorted(local):
                yield name, gather_full_param(local[name])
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
                tensor = gather_full_param(local[name]).contiguous()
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
