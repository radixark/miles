import functools
import glob
import json
import logging
import os
import re
import time
import zlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace

import safetensors
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.distributed.tensor.placement_types import _StridedShard

from miles.backends.fsdp_utils.dtensor import gather_full_param
from miles.backends.torchtitan_utils import lora_names, row_regroup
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


def _env_enabled(name: str) -> bool:
    return os.environ.get(name, "0") == "1"


def _new_prof() -> dict[str, float | int]:
    return {
        "t_state_dict": 0.0,
        "t_dense_on_device": 0.0,
        "t_dense_to_hf": 0.0,
        "t_expert_to_hf": 0.0,
        "t_expert_on_device": 0.0,
        "t_towers_iter": 0.0,
        "t_dtype_cast": 0.0,
        "n_dtype_casts": 0,
        "t_batch_gdn": 0.0,
        "t_sync_dense": 0.0,
        "t_sync_expert": 0.0,
        "t_sync_gdn": 0.0,
    }


def _prof_sync() -> None:
    if (
        hasattr(torch, "accelerator") and torch.accelerator.is_available()
    ):  # config-access-exempt: optional torch.accelerator API across torch versions
        torch.accelerator.synchronize()


def _log_prof(prof: dict[str, float | int], *, prof_sync: bool) -> None:
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank != 0:
        return
    msg = (
        "[tpu-delta-prof] iter rank=%d state_dict=%.4fs dense_on_dev=%.4fs "
        "dense_to_hf=%.4fs expert_to_hf=%.4fs expert_on_dev=%.4fs "
        "towers=%.4fs dtype_cast=%.4fs (n=%d) batch_gdn=%.4fs"
    )
    args: list[float | int] = [
        rank,
        prof["t_state_dict"],
        prof["t_dense_on_device"],
        prof["t_dense_to_hf"],
        prof["t_expert_to_hf"],
        prof["t_expert_on_device"],
        prof["t_towers_iter"],
        prof["t_dtype_cast"],
        prof["n_dtype_casts"],
        prof["t_batch_gdn"],
    ]
    if prof_sync:
        msg += " sync_dense=%.4fs sync_expert=%.4fs"
        args.extend([prof["t_sync_dense"], prof["t_sync_expert"]])
        if prof["t_sync_gdn"] > 0.0:
            msg += " sync_gdn=%.4fs"
            args.append(prof["t_sync_gdn"])
    logger.info(msg, *args)


def _replicated_owner(name: str, world_size: int) -> int:
    """Match ``tpu_delta._replicated_owner`` so one rank materializes each replicated HF tensor."""
    return (zlib.crc32(name.encode("utf-8")) & 0xFFFFFFFF) % world_size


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

    def _iter_hf_param_units(self, weights, *, materialize, include_checkpoint_towers: bool = True):
        prof = _new_prof() if _env_enabled("TPU_DELTA_PROF") else None
        prof_sync = prof is not None and _env_enabled("TPU_DELTA_PROFILE_SYNC")
        try:
            owned_towers: set[str] | None = set() if self._owned_towers is None else None
            engine_size = self.args.rollout_num_gpus_per_engine if self.yields_rank_local_experts else None
            for name, tensor in hf_weights(
                self.model,
                complete_across_pp=self.placement.gather_pp,
                local_experts=self.yields_rank_local_experts,
                engine_size=engine_size,
                engine_dtypes=self._engine_dtypes,
                gather_fsdp=self.placement.gather_fsdp,
                _prof=prof,
                _profile_sync=prof_sync,
            ):
                if owned_towers is not None and is_tower_key(name):
                    owned_towers.add(name)
                if materialize:
                    yield [(name, self._to_engine_dtype(name, tensor, _prof=prof))]
            if not include_checkpoint_towers or not has_checkpoint_towers(self.args.hf_checkpoint):
                return
            if self._owned_towers is None:
                if not self.placement.gather_pp and dist.is_initialized() and dist.get_world_size() > 1:
                    gathered: list[set[str] | None] = [None] * dist.get_world_size()
                    dist.all_gather_object(gathered, owned_towers)
                    owned_towers = set().union(*gathered)
                self._owned_towers = owned_towers
            if prof is None:
                yield from iter_checkpoint_tower_units(
                    self.args.hf_checkpoint, materialize=materialize, skip=self._owned_towers
                )
            else:
                tower_iter = iter(
                    iter_checkpoint_tower_units(
                        self.args.hf_checkpoint, materialize=materialize, skip=self._owned_towers
                    )
                )
                while True:
                    t0 = time.perf_counter()
                    try:
                        unit = next(tower_iter)
                    except StopIteration:
                        prof["t_towers_iter"] += time.perf_counter() - t0
                        break
                    prof["t_towers_iter"] += time.perf_counter() - t0
                    yield unit
        finally:
            if prof is not None:
                _log_prof(prof, prof_sync=prof_sync)

    def _to_engine_dtype(
        self, name: str, tensor: torch.Tensor, *, _prof: dict[str, float | int] | None = None
    ) -> torch.Tensor:
        target = self._engine_dtypes.get(name)
        if target is None or tensor.dtype == target or not tensor.is_floating_point():
            return tensor
        if _prof is None:
            return tensor.to(target)
        t0 = time.perf_counter()
        out = tensor.to(target)
        _prof["t_dtype_cast"] += time.perf_counter() - t0
        _prof["n_dtype_casts"] += 1
        return out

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
    engine_size: int | None = None,
    engine_dtypes: Mapping[str, torch.dtype] | None = None,
    gather_fsdp: bool = True,
    _prof: dict[str, float | int] | None = None,
    _profile_sync: bool = False,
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
            _prof=_prof,
            _profile_sync=_profile_sync,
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

_GDN_GROUPS = (
    ("in_proj_q.weight", "in_proj_k.weight", "in_proj_v.weight", "linear_attn.in_proj_qkv.weight"),
    ("conv_q.weight", "conv_k.weight", "conv_v.weight", "linear_attn.conv1d.weight"),
)
_GDN_KEY_RE = re.compile(r"^layers\.(\d+)\.attention\.(in_proj_[qkv]|conv_[qkv])\.weight$")
_QWEN35_W13_RE = re.compile(r"^layers\.(\d+)\.feed_forward\.routed_experts\.w13\.weight$")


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


def _is_plain_shard0(tensor: DTensor) -> bool:
    return len(tensor.placements) == 1 and type(tensor.placements[0]) is Shard and tensor.placements[0].dim == 0


def _mesh_global_ranks(mesh) -> tuple[int, ...] | None:
    if mesh.ndim != 1 or not hasattr(mesh, "mesh"):  # config-access-exempt: DeviceMesh shape probe in unit-test stubs
        return None
    raw = mesh.mesh
    return tuple(
        int(r) for r in (raw.tolist() if hasattr(raw, "tolist") else raw)
    )  # config-access-exempt: tensor vs tuple mesh storage in tests


def _select_qwen35_gdn_triples(
    sd_adapter, dense_raw: Mapping[str, torch.Tensor]
) -> tuple[list[tuple[str, DTensor, DTensor, DTensor]], object | None, set[str]]:
    """Select eligible Qwen3.5 GDN (q, k, v) triples for batched Shard(0) all-gather.

    All eligibility checks depend solely on SPMD-uniform metadata (adapter type/map, key set,
    global shapes, dtypes, placements, and 1D world-covering mesh), so ranks agree identically
    whether to take the fast path or fall back to ``sd_adapter.to_hf()``.
    """
    if type(sd_adapter).__name__ != "Qwen35StateDictAdapter" or not dist.is_initialized():
        return [], None, set()
    hf_prefix = getattr(
        sd_adapter, "hf_language_model_prefix", None
    )  # config-access-exempt: optional third-party Torchtitan adapter attribute
    from_hf_map = getattr(
        sd_adapter, "from_hf_map", None
    )  # config-access-exempt: optional third-party Torchtitan adapter attribute
    if not isinstance(hf_prefix, str) or not hf_prefix or not isinstance(from_hf_map, Mapping):
        return [], None, set()
    active_groups = [
        group
        for group in _GDN_GROUPS
        if f"{hf_prefix}.layers.{{}}.{group[3]}" in from_hf_map
        and from_hf_map[f"{hf_prefix}.layers.{{}}.{group[3]}"] is None
    ]
    if not active_groups:
        return [], None, set()

    by_layer: dict[str, dict[str, tuple[str, torch.Tensor]]] = {}
    for tt_key, tensor in dense_raw.items():
        match = _GDN_KEY_RE.match(tt_key)
        if match is None:
            continue
        layer_num, short_name = match.group(1), match.group(2)
        by_layer.setdefault(layer_num, {})[f"{short_name}.weight"] = (tt_key, tensor)
    if not by_layer:
        return [], None, set()

    world_size = dist.get_world_size()
    expected_ranks = tuple(range(world_size))
    shared_mesh = None
    selected: list[tuple[str, DTensor, DTensor, DTensor]] = []
    consumed: set[str] = set()

    for layer_num in sorted(by_layer):
        parts = by_layer[layer_num]
        for qk, kk, vk, hf_suffix in active_groups:
            if qk not in parts or kk not in parts or vk not in parts:
                continue
            q_key, q = parts[qk]
            k_key, k = parts[kk]
            v_key, v = parts[vk]
            if not (isinstance(q, DTensor) and isinstance(k, DTensor) and isinstance(v, DTensor)):
                continue
            if not (_is_plain_shard0(q) and _is_plain_shard0(k) and _is_plain_shard0(v)):
                continue
            mesh = q.device_mesh
            if mesh.ndim != 1 or mesh.size(0) != world_size:
                continue
            if k.device_mesh != mesh or v.device_mesh != mesh:
                continue
            if _mesh_global_ranks(mesh) != expected_ranks:
                continue
            if shared_mesh is None:
                shared_mesh = mesh
            elif mesh != shared_mesh:
                continue
            if not (q.dtype == k.dtype == v.dtype):
                continue
            if not (q.ndim == k.ndim == v.ndim >= 1 and q.shape[1:] == k.shape[1:] == v.shape[1:]):
                continue
            # Refuse uneven Shard(0) splits cleanly so all ranks fall back to sd_adapter.to_hf().
            if any(t.shape[0] <= 0 or t.shape[0] % world_size != 0 for t in (q, k, v)):
                continue
            hf_name = f"{hf_prefix}.layers.{layer_num}.{hf_suffix}"
            selected.append((hf_name, q, k, v))
            consumed.update((q_key, k_key, v_key))

    return selected, shared_mesh, consumed


def _batch_gather_qwen35_gdn_items(
    items: list[tuple[str, DTensor, DTensor, DTensor]],
    *,
    mesh,
    device: torch.device,
    skip_on_device: bool,
) -> dict[str, torch.Tensor]:
    """Gather packed Qwen3.5 GDN ``Shard(0)`` (q, k, v) triples in one ``all_gather_into_tensor`` per group.

    Because concatenating ``[q_r, k_r, v_r]`` per rank and all-gathering yields
    ``[q_0, k_0, v_0, q_1, k_1, v_1, ...]``, we de-interleave per-rank chunks back into
    ``cat([all_q, all_k, all_v], dim=0)`` on the ``_replicated_owner`` rank only.
    Non-owners receive a ``device="meta"`` tensor of the exact full shape and dtype.
    """
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    grouped: dict[tuple[torch.dtype, tuple[int, ...]], list[tuple[str, DTensor, DTensor, DTensor]]] = {}
    for entry in items:
        q = entry[1]
        grouped.setdefault((q.dtype, tuple(int(d) for d in q.shape[1:])), []).append(entry)

    out: dict[str, torch.Tensor] = {}
    for (dtype, tail_shape), group_items in sorted(grouped.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        group_items = sorted(group_items, key=lambda entry: entry[0])
        local_parts: list[torch.Tensor] = []
        layout: list[tuple[str, int, int, int, int]] = []
        row_offset = 0
        for hf_name, q, k, v in group_items:
            ql = _on_device(q.to_local(), device, skip_if_on_device=skip_on_device)
            kl = _on_device(k.to_local(), device, skip_if_on_device=skip_on_device)
            vl = _on_device(v.to_local(), device, skip_if_on_device=skip_on_device)
            for name_tag, full_t, local_t in (("q", q, ql), ("k", k, kl), ("v", v, vl)):
                expected_local = (int(full_t.shape[0]) // world_size, *tail_shape)
                assert (
                    tuple(local_t.shape) == expected_local
                ), f"{hf_name} ({name_tag}) local shape {tuple(local_t.shape)} != expected {expected_local}"
            lq, lk, lv = int(ql.shape[0]), int(kl.shape[0]), int(vl.shape[0])
            local_parts.extend((ql, kl, vl))
            layout.append((hf_name, row_offset, lq, lk, lv))
            row_offset += lq + lk + lv

        if world_size == 1:
            for idx, (hf_name, _off, lq, lk, lv) in enumerate(layout):
                full = torch.cat(local_parts[3 * idx : 3 * idx + 3], dim=0)
                expected_global = (lq + lk + lv, *tail_shape)
                assert (
                    tuple(full.shape) == expected_global
                ), f"{hf_name} shape {tuple(full.shape)} != {expected_global}"
                out[hf_name] = full
            continue

        send_buf = torch.cat(local_parts, dim=0).contiguous()
        recv_buf = torch.empty((world_size * row_offset, *tail_shape), dtype=dtype, device=device)
        dist.all_gather_into_tensor(recv_buf, send_buf, group=mesh.get_group())
        recv_view = recv_buf.view(world_size, row_offset, *tail_shape)
        for hf_name, off, lq, lk, lv in layout:
            global_shape = (world_size * (lq + lk + lv), *tail_shape)
            if rank == _replicated_owner(hf_name, world_size):
                all_q = recv_view[:, off : off + lq].reshape(world_size * lq, *tail_shape)
                all_k = recv_view[:, off + lq : off + lq + lk].reshape(world_size * lk, *tail_shape)
                all_v = recv_view[:, off + lq + lk : off + lq + lk + lv].reshape(world_size * lv, *tail_shape)
                full = torch.cat([all_q, all_k, all_v], dim=0)
                assert tuple(full.shape) == global_shape, f"{hf_name} shape {tuple(full.shape)} != {global_shape}"
                out[hf_name] = full
            else:
                out[hf_name] = torch.empty(global_shape, dtype=dtype, device="meta")
        del send_buf, recv_buf, recv_view, local_parts
    return out


def _fast_convert_qwen35_w13(
    sd_adapter, state: Mapping[str, torch.Tensor], expert_keys: list[str]
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Fast-path Qwen3.5 4D contiguous ``routed_experts.w13.weight`` ``flatten(1, 2)`` without DTensor dispatch."""
    if type(sd_adapter).__name__ != "Qwen35StateDictAdapter":
        return {}, expert_keys
    hf_prefix = getattr(
        sd_adapter, "hf_language_model_prefix", None
    )  # config-access-exempt: optional third-party Torchtitan adapter attribute
    from_hf_map = getattr(
        sd_adapter, "from_hf_map", None
    )  # config-access-exempt: optional third-party Torchtitan adapter attribute
    if (
        not isinstance(hf_prefix, str)
        or not hf_prefix
        or not isinstance(from_hf_map, Mapping)
        or from_hf_map.get(f"{hf_prefix}.layers.{{}}.mlp.experts.down_proj")
        != "layers.{}.feed_forward.routed_experts.w2.weight"
    ):
        return {}, expert_keys

    converted: dict[str, torch.Tensor] = {}
    remaining: list[str] = []
    for key in expert_keys:
        match = _QWEN35_W13_RE.match(key)
        tensor = state[key]
        if (
            match is None
            or not isinstance(tensor, DTensor)
            or tensor.ndim != 4
            or not all(
                isinstance(p, Replicate) or (isinstance(p, (Shard, _StridedShard)) and p.dim == 0)
                for p in tensor.placements
            )
        ):
            remaining.append(key)
            continue
        local = tensor.to_local().detach()
        if not local.is_contiguous() or local.ndim != 4 or tuple(local.shape[1:]) != tuple(tensor.shape[1:]):
            remaining.append(key)
            continue
        g0, g1, g2, g3 = (int(d) for d in tensor.shape)
        flat_dim = g1 * g2
        local_flat = local.flatten(1, 2)
        if not local_flat.is_contiguous():
            remaining.append(key)
            continue
        layer_num = match.group(1)
        hf_name = f"{hf_prefix}.layers.{layer_num}.mlp.experts.gate_up_proj"
        converted[hf_name] = DTensor.from_local(
            local_flat,
            tensor.device_mesh,
            tensor.placements,
            shape=(g0, flat_dim, g3),
            stride=(flat_dim * g3, g3, 1),
            run_check=False,
        )
    return converted, remaining


def _hf_weights_on_device(
    trainer,
    *,
    complete_across_pp: bool,
    local_experts: bool,
    engine_size: int | None = None,
    engine_dtypes: Mapping[str, torch.dtype] | None = None,
    gather_fsdp: bool = True,
    _prof: dict[str, float | int] | None = None,
    _profile_sync: bool = False,
) -> Iterator[tuple[str, torch.Tensor]]:
    sd_adapter = _state_dict_adapter(trainer)
    if _prof is None:
        state = {
            k: v
            for part in trainer.model_parts
            for k, v in part.state_dict().items()
            if not lora_names.is_adapter_key(k)
        }
    else:
        t0 = time.perf_counter()
        state = {
            k: v
            for part in trainer.model_parts
            for k, v in part.state_dict().items()
            if not lora_names.is_adapter_key(k)
        }
        _prof["t_state_dict"] += time.perf_counter() - t0
    if not gather_fsdp:
        if trainer.parallelism.get_optional_mesh("pp") is not None:
            raise NotImplementedError("local FSDP weight export does not support PP yet")
        device = current_platform.current_device()
        skip_on_device = _env_enabled("TPU_DELTA_SKIP_ON_DEVICE")
        batch_gdn = _env_enabled("TPU_DELTA_BATCH_GDN")
        fast_w13 = _env_enabled("TPU_DELTA_FAST_W13_FLATTEN")

        dense_raw = {k: v for k, v in state.items() if _GROUPED_EXPERTS not in k}
        gdn_items: list[tuple[str, DTensor, DTensor, DTensor]] = []
        gdn_mesh = None
        if batch_gdn:
            gdn_items, gdn_mesh, consumed_gdn = _select_qwen35_gdn_triples(sd_adapter, dense_raw)
            if consumed_gdn:
                dense_raw = {k: v for k, v in dense_raw.items() if k not in consumed_gdn}

        if _prof is None:
            dense = {k: _on_device(v, device, skip_if_on_device=skip_on_device) for k, v in dense_raw.items()}
            dense_hf = sd_adapter.to_hf(dense)
            if gdn_items:
                gdn_hf = _batch_gather_qwen35_gdn_items(
                    gdn_items, mesh=gdn_mesh, device=device, skip_on_device=skip_on_device
                )
                dense_hf.update(gdn_hf)
        else:
            t0 = time.perf_counter()
            dense = {k: _on_device(v, device, skip_if_on_device=skip_on_device) for k, v in dense_raw.items()}
            _prof["t_dense_on_device"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            dense_hf = sd_adapter.to_hf(dense)
            _prof["t_dense_to_hf"] += time.perf_counter() - t0
            if _profile_sync:
                ts = time.perf_counter()
                _prof_sync()
                _prof["t_sync_dense"] += time.perf_counter() - ts
            if gdn_items:
                t0 = time.perf_counter()
                gdn_hf = _batch_gather_qwen35_gdn_items(
                    gdn_items, mesh=gdn_mesh, device=device, skip_on_device=skip_on_device
                )
                _prof["t_batch_gdn"] += time.perf_counter() - t0
                if _profile_sync:
                    ts = time.perf_counter()
                    _prof_sync()
                    _prof["t_sync_gdn"] += time.perf_counter() - ts
                dense_hf.update(gdn_hf)
        yield from sorted(dense_hf.items())

        expert_keys = sorted(k for k in state if _GROUPED_EXPERTS in k)
        if expert_keys:
            if adapter_splits_experts_per_rank(sd_adapter):
                for key in expert_keys:
                    if _prof is None:
                        on_dev = _on_device(state[key], device, skip_if_on_device=skip_on_device)
                        converted = sd_adapter.to_hf({key: on_dev})
                    else:
                        t0 = time.perf_counter()
                        on_dev = _on_device(state[key], device, skip_if_on_device=skip_on_device)
                        _prof["t_expert_on_device"] += time.perf_counter() - t0
                        t0 = time.perf_counter()
                        converted = sd_adapter.to_hf({key: on_dev})
                        _prof["t_expert_to_hf"] += time.perf_counter() - t0
                    yield from sorted(converted.items())
                if _profile_sync:
                    ts = time.perf_counter()
                    _prof_sync()
                    _prof["t_sync_expert"] += time.perf_counter() - ts
            elif any(row_regroup.is_row_sharded(state[key]) for key in expert_keys):
                yield from _row_sharded_experts(sd_adapter, state, expert_keys, device=device)
            else:
                # The adapter's cost is per call, not per tensor (see _local_experts); convert where the shards live
                # so FSDP CPU offload moves each expert tensor to the device only as it is yielded.
                if _prof is None:
                    converted, remaining_keys = (
                        _fast_convert_qwen35_w13(sd_adapter, state, expert_keys) if fast_w13 else ({}, expert_keys)
                    )
                    if remaining_keys:
                        converted.update(sd_adapter.to_hf({key: state[key].detach() for key in remaining_keys}))
                    for name, tensor in sorted(converted.items()):
                        yield name, _on_device(tensor, device, skip_if_on_device=skip_on_device)
                else:
                    t0 = time.perf_counter()
                    converted, remaining_keys = (
                        _fast_convert_qwen35_w13(sd_adapter, state, expert_keys) if fast_w13 else ({}, expert_keys)
                    )
                    if remaining_keys:
                        converted.update(sd_adapter.to_hf({key: state[key].detach() for key in remaining_keys}))
                    _prof["t_expert_to_hf"] += time.perf_counter() - t0
                    if _profile_sync:
                        ts = time.perf_counter()
                        _prof_sync()
                        _prof["t_sync_expert"] += time.perf_counter() - ts
                    for name, tensor in sorted(converted.items()):
                        t0 = time.perf_counter()
                        on_dev = _on_device(tensor, device, skip_if_on_device=skip_on_device)
                        _prof["t_expert_on_device"] += time.perf_counter() - t0
                        yield name, on_dev
        return
    layout = _StageLayout.from_trainer(trainer, complete_across_pp=complete_across_pp)

    dense = {k: v for k, v in state.items() if _GROUPED_EXPERTS not in k}
    yield from layout.stream(sd_adapter.to_hf(dense))

    mine = sorted(k for k in state if _GROUPED_EXPERTS in k)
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


def _row_sharded_experts(
    sd_adapter, state, keys: list[str], *, device: torch.device
) -> Iterator[tuple[str, torch.Tensor]]:
    """Experts that FSDP shards by rows (more ranks than experts), regrouped to whole experts (row_regroup.py).

    Yields plain tensors ``[1, ...]`` (this rank's expert) or ``[0, ...]`` under the grouped HF names and registers
    each name's block for the sync protocol, which cannot read it off a plain tensor."""
    owned: dict[str, torch.Tensor] = {}
    blocks: set[tuple[int, int]] = set()
    for key in keys:
        if not row_regroup.is_row_sharded(state[key]):
            raise NotImplementedError(f"{key} is not row-sharded while other expert weights are")
        # one tensor at a time on the device: the gathered rows of a group's experts live only inside this call
        experts, count, index = row_regroup.whole_experts(_on_device(state[key], device))
        owned[key] = experts
        blocks.add((count, index))
    assert len(blocks) == 1, f"expert weights disagree on this rank's expert: {sorted(blocks)}"
    ((count, index),) = blocks
    converted = sd_adapter.to_hf(owned)
    assert len(converted) == len(owned) and not any(isinstance(v, DTensor) for v in converted.values())
    for name, tensor in sorted(converted.items()):
        row_regroup.register(name, count, index)
        yield name, tensor


def _local_experts(
    sd_adapter, state, keys: list[str], *, engine_size: int, engine_dtypes: Mapping[str, torch.dtype]
) -> Iterator[tuple[str, torch.Tensor]]:
    """This rank's experts as whole HF tensors on its device, grouped for GPT-OSS or named by global expert id.

    Trainer rank i feeds TP rank i % k of an engine of k = ``engine_size`` devices (ICI pairs engine slice rank d with
    trainer rank (d - trainer ranks) % trainer ranks), which loads only EP shard i % k of k. So rank i must hold
    exactly that shard: FSDP over one engine's worth of ranks (k = trainer ranks), or HSDP whose shard group is one
    engine (experts Shard(0) along dp_shard = k, replicated along dp_replicate). Any other split is refused below."""
    rank, world = dist.get_rank() % engine_size, engine_size
    device = current_platform.current_device()
    if adapter_splits_experts_per_rank(sd_adapter):
        yield from _split_local_experts(sd_adapter, state, keys, device=device, rank=rank, world=world)
        return
    fused = type(sd_adapter).__name__ == "GptOssStateDictAdapter"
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
_FUSED_EXPERT_NAME = re.compile(rf"{_EXPERT_PROJECTION}(_bias)?$")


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

    GPT-OSS loads the HF tensors directly, including biases and interleaved gate/up rows. Qwen's grouped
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


def _on_device(tensor: torch.Tensor, device: torch.device, *, skip_if_on_device: bool = False) -> torch.Tensor:
    """``tensor`` with its local shard on ``device``; a DTensor keeps its mesh and placements."""
    local = tensor.to_local() if isinstance(tensor, DTensor) else tensor
    if skip_if_on_device and local.device == device:
        return tensor.detach()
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
