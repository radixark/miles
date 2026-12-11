import functools
import glob
import json
import logging
import math
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace

import safetensors
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard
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

logger = logging.getLogger(__name__)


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

    def _iter_hf_param_units(self, weights, *, materialize):
        # an engine sharing the slice over ICI takes each EP rank's experts from the paired trainer rank
        local_experts = self.args.update_weight_transfer_mode == "ici"
        engine_size = self.args.rollout_num_gpus_per_engine if local_experts else None
        owned_towers: set[str] | None = set() if self._owned_towers is None else None
        for name, tensor in hf_weights(
            self.model,
            complete_across_pp=self.placement.gather_pp,
            local_experts=local_experts,
            engine_size=engine_size,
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
        target = self._engine_dtypes.get(name) or self._engine_dtypes.get(_grouped_expert_name(name))
        if target is None or tensor.dtype == target or not tensor.is_floating_point():
            return tensor
        return tensor.to(target)

    def _hf_atomic_update_groups(self):
        groups = get_hf_atomic_update_groups(self.model_name, q_lora_rank=self._q_lora_rank)
        if self.placement.gather_pp:
            return groups
        return [replace(group, optional=True) for group in groups]

    def iter_local_weights(self) -> Iterator[tuple[str, torch.Tensor, tuple[int, int] | None]]:
        """Yield ``(hf_name, local_tensor, dim0_block)`` for tpu-sync resharding.

        Even FSDP dim-0 shards and 3D grouped MoE expert dim-0 shards stay local
        with ``block=(count, index)`` (avoiding full-model All-Gather); anything
        else is gathered whole with ``block=None``.
        """
        trainer = self.model
        if trainer.parallelism.get_optional_mesh("pp") is not None:
            raise NotImplementedError("tpu-sync local weight export does not support PP yet")
        device = current_platform.current_device()
        sd_adapter = _state_dict_adapter(trainer)
        state = {
            k: v
            for part in trainer.model_parts
            for k, v in part.state_dict().items()
            if not lora_names.is_adapter_key(k)
        }
        dense = {k: _on_device(v, device) for k, v in state.items() if _GROUPED_EXPERTS not in k}
        experts = {k: _on_device(v, device) for k, v in state.items() if _GROUPED_EXPERTS in k}
        converted = dict(sd_adapter.to_hf(dense))
        for key in sorted(experts):
            converted.update(sd_adapter.to_hf({key: experts[key]}))
        for name, tensor in sorted(converted.items()):
            block = _fsdp_dim0_block(tensor)
            if block is None and isinstance(tensor, DTensor) and tensor.ndim >= 2 and tensor.numel() >= 1_000_000:
                logger.warning(
                    "[tpu-sync] %s (shape=%s, placements=%s) fell back to full-tensor gather instead of local dim-0 shard export",
                    name,
                    tuple(tensor.shape),
                    tensor.placements,
                )
            local = tensor.to_local() if block is not None else gather_full_param(tensor)
            local = self._to_engine_dtype(name, local).to(device).contiguous()
            if block is None or local._base is not None or local.storage_offset() != 0:
                # FSDP2 unpad on gather_full_param (e.g. dim0 < FSDP world_size such as
                # Qwen3.5 GDN A_log [16] on 32 cores) can leave a padded base storage
                # buffer with local._base=None; copy into a fresh exact-shape tensor so
                # raw tpu-sync buffers match logical tensor sizes.
                fresh = torch.empty_like(local)
                fresh.copy_(local)
                local = fresh
            yield name, local, block

    def _iter_hf_adapter_units(self, adapter, *, materialize):
        assert adapter is None, "the torchtitan backend trains a single LoRA adapter"
        for name, tensor in hf_adapter_weights(self.model, complete_across_pp=self.placement.gather_pp):
            if materialize:
                yield [(name, tensor)]


def hf_weights(
    trainer, *, complete_across_pp: bool = True, local_experts: bool = False, engine_size: int | None = None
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
            trainer, complete_across_pp=complete_across_pp, local_experts=local_experts, engine_size=engine_size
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
    trainer, *, complete_across_pp: bool, local_experts: bool, engine_size: int | None = None
) -> Iterator[tuple[str, torch.Tensor]]:
    sd_adapter = _state_dict_adapter(trainer)
    state = {
        k: v for part in trainer.model_parts for k, v in part.state_dict().items() if not lora_names.is_adapter_key(k)
    }
    layout = _StageLayout.from_trainer(trainer, complete_across_pp=complete_across_pp)

    dense = {k: v for k, v in state.items() if _GROUPED_EXPERTS not in k}
    yield from layout.stream(sd_adapter.to_hf(dense))

    mine = sorted(k for k in state if _GROUPED_EXPERTS in k)
    if local_experts:
        assert engine_size is not None, "local experts go to a rank of an engine; pass the engine's size"
        yield from _local_experts(sd_adapter, state, mine, engine_size=engine_size)
        return
    everyone: list = [None] * layout.world
    dist.all_gather_object(everyone, mine)
    for key in sorted(set().union(*everyone)):
        yield from layout.stream(sd_adapter.to_hf({key: gather_full_param(state[key])}) if key in state else {})


def _local_experts(sd_adapter, state, keys: list[str], *, engine_size: int) -> Iterator[tuple[str, torch.Tensor]]:
    """This rank's experts as whole HF tensors on its device, named by their global expert ids.

    Trainer rank i feeds TP rank i % k of an engine of k = ``engine_size`` devices (ICI pairs engine slice rank d with
    trainer rank (d - trainer ranks) % trainer ranks), which loads only EP shard i % k of k. So rank i must hold
    exactly that shard: FSDP over one engine's worth of ranks (k = trainer ranks), or HSDP whose shard group is one
    engine (experts Shard(0) along dp_shard = k, replicated along dp_replicate). Any other split is refused below."""
    rank, world = dist.get_rank() % engine_size, engine_size
    device = current_platform.current_device()
    for key in keys:
        # under FSDP CPU offload the shards live on the host; the bucket goes out from the device
        converted = sd_adapter.to_hf({key: _on_device(state[key], device)})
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
        ), f"EP rank {rank} holds experts [{start}, {end}) of {key}, not the engine's even split over {world} ranks"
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

    ``rank`` is the EP rank of ``world`` that the engine rank fed by this trainer rank loads, and this rank must hold
    its experts, whole: FSDP alone (trainer EP = 1), trainer EP over every rank, or HSDP whose shard group is one
    engine all put them there."""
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


def _fsdp_dim0_block(param: torch.Tensor) -> tuple[int, int] | None:
    """Return ``(count, index)`` if this rank holds even dim-0 block ``index`` of ``count``, else ``None``."""
    if not isinstance(param, DTensor) or param.ndim < 2:
        return None
    # FSDP over EP-sharded experts shards dim 0 again as a _StridedShard, which is still a contiguous dim-0 block
    dim0 = [isinstance(p, (Shard, _StridedShard)) and p.dim == 0 for p in param.placements]
    if any(not (isinstance(p, Replicate) or is_dim0) for p, is_dim0 in zip(param.placements, dim0, strict=True)):
        return None
    count = math.prod(param.device_mesh.size(d) for d, is_dim0 in enumerate(dim0) if is_dim0)
    if count <= 1 or param.shape[0] % count != 0:
        return None
    if param.device_mesh.ndim == 1:
        return count, param.device_mesh.get_local_rank(0)
    # 2D/ND mesh (e.g. HSDP / FSDP+EP): check whether local slice is an even dim-0 block.
    local_shape, global_offset = compute_local_shape_and_global_offset(
        param.shape, param.device_mesh, param.placements
    )
    expected_dim0 = param.shape[0] // count
    if (
        local_shape[0] == expected_dim0
        and tuple(local_shape[1:]) == tuple(param.shape[1:])
        and global_offset[0] % expected_dim0 == 0
    ):
        return count, global_offset[0] // expected_dim0
    return None


def _grouped_expert_name(name: str) -> str:
    """The grouped checkpoint name a per-expert name was split from: experts.7.up_proj.weight -> experts.gate_up_proj."""
    match = _PER_EXPERT_NAME.search(name)
    if match is None:
        return name
    return f"{name[: match.start()]}.experts.{_GROUPED_LAYOUT[match.group(1)]}"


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
