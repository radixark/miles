import dataclasses
import itertools
import logging
import re
import time
from argparse import Namespace
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
from tqdm import tqdm

from miles.backends.megatron_utils.lora.native import export_lora_hf_named
from miles.backends.megatron_utils.lora.native.modules.linear import iter_adapters, iter_slot_adapters
from miles.backends.megatron_utils.lora.slots import slice_lora_to_rank
from miles.backends.megatron_utils.megatron_to_hf import (
    conversion_piece_group,
    convert_to_hf,
    pending_conversion_pieces,
)
from miles.backends.megatron_utils.megatron_to_hf.kimi_k3 import expert_prefix
from miles.backends.megatron_utils.named_weights import named_params_and_buffers
from miles.backends.megatron_utils.sglang import monkey_patch_torch_reductions
from miles.backends.megatron_utils.update_weight.expert_gather import ExpertGather
from miles.backends.megatron_utils.update_weight.hf_weight_iterator import (
    MegatronHfWeightIteratorBase,
    _iter_mm_tower_units,
)
from miles.backends.training_utils.parallel import ParallelState, get_parallel_state
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.hf_weight_iterator.bucketing import ReplicaSpread
from miles.backends.training_utils.weight_update.protocol_registry import EP_LOCAL_MODE
from miles.backends.training_utils.weight_update.protocols.utils.data_replica import get_data_replica_rank_and_size
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.mxfp4 import MXFP4_GROUP_SIZE, is_mxfp4_compressed_target
from miles.utils.test_utils.fault_injector.controller import reach_fault_hook
from miles.utils.test_utils.fault_injector.models import FaultHookName
from miles.utils.types import ParamInfo

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ExpertBatch:
    param_infos: Sequence[ParamInfo]
    gathers: tuple[ExpertGather, ...]


class HfWeightIteratorDirect(MegatronHfWeightIteratorBase):
    # Lower bound: TP/ETP are always gathered; PP, EP and the spread of the gathered tensors follow the requirement.
    forced_placement = WeightUpdatePlacement(gather_pp=False, gather_ep=False, spread_across_replicas=True)

    @classmethod
    def build(cls, args, model, *, required_placement, model_name, quantization_config):
        parallel = get_parallel_state()
        # ETP and PP gathers create multiple copies without a unique sender. Aligned IPC can
        # keep the PP copies: each stage feeds a different engine with identical EP ownership.
        if parallel.etp.size > 1 or (
            required_placement.gather_pp
            and not required_placement.gather_ep
            and parallel.pp.size > 1
            and args.update_weight_transfer_mode != EP_LOCAL_MODE
        ):
            required_placement = dataclasses.replace(required_placement, gather_ep=True)
        return super().build(
            args,
            model,
            required_placement=required_placement,
            model_name=model_name,
            quantization_config=quantization_config,
        )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        parallel = get_parallel_state()
        if self.placement.spread_across_replicas:
            # The gathered tensors are identical across a data replica set whether or not the experts are gathered.
            self._replica_rank, num_replicas = get_data_replica_rank_and_size(
                parallel, dataclasses.replace(self.placement, gather_ep=True)
            )
            self._replica_spread = ReplicaSpread(num_replicas, self._hf_atomic_update_groups())
            # Megatron param name (HF name for an expert gathered after conversion) -> replica that yields it,
            # filled on the first pass and kept for every later one.
            self._replica_of_param: dict[str, int] = {}
            # first pass: piece group -> its params converted so far, until the param that builds the tensor
            self._pending_pieces: dict[str, list[str]] = {}
            # Replica -> global rank, for the replicas of this rank's TP group: once a tensor's replica is known,
            # its TP shards go to that rank alone.
            self._rank_of_tp_replica: dict[int, int] = {}
            if not self.placement.gather_pp:
                replica_of_rank: list = [None] * dist.get_world_size()
                dist.all_gather_object(replica_of_rank, self._replica_rank)
                self._rank_of_tp_replica = {
                    replica_of_rank[rank]: rank for rank in dist.get_process_group_ranks(parallel.tp.group)
                }
        self._convert_experts_before_gather = parallel.etp.size == 1
        non_expert_infos, expert_infos = _get_megatron_local_param_infos(
            self.args, self.model, gather_pp=self.placement.gather_pp
        )
        if (
            self.placement.gather_pp
            and not self.placement.gather_ep
            and self.args.update_weight_transfer_mode == EP_LOCAL_MODE
        ):
            expert_infos = self._checked_expert_infos(parallel, expert_infos)
        ep_size = parallel.ep.size
        self._non_expert_batches = _pack_param_infos_by_size(self.args, non_expert_infos)
        self._expert_batches = []
        if not self._convert_experts_before_gather:
            self._expert_batches = [
                _ExpertBatch(param_infos=infos, gathers=())
                for infos in _pack_param_infos_by_size(self.args, expert_infos, size_multiplier=ep_size)
            ]
        elif expert_infos:
            edp = parallel.edp
            assert edp is not None, "Expert data parallel state is required for MoE weight updates"
            owner_infos = _partition_expert_infos(
                expert_infos, num_local_experts=self.args.backend.num_experts // ep_size, edp_size=edp.size
            )
            # At ETP1, TP x DP x CP is exactly EP x EDP. Borrow Megatron's
            # combined group to avoid repacking between EP and EDP gathers.
            combined = parallel.tp_dp_cp
            assert (
                combined is not None and combined.size == ep_size * edp.size
            ), "The combined TP/DP/CP group must cover all EP/EDP ranks"
            groups = ([parallel.pp] if self.placement.gather_pp else []) + (
                [combined] if self.placement.gather_ep else []
            )
            # Pack each owner's share first so a round can quantize on every EDP
            # replica, even when the complete local expert set spans many batches.
            dequantize_mxfp4 = not (
                is_mxfp4_compressed_target(self.quantization_config) and bool(self.packed_weight_basenames)
            )
            owner_batches = [
                _pack_param_infos_by_size(
                    self.args,
                    infos,
                    size_multiplier=ep_size * edp.size if self.placement.gather_ep else 1,
                    dequantize_mxfp4=dequantize_mxfp4,
                )
                for infos in owner_infos
            ]
            self._expert_batches = [
                _ExpertBatch(
                    param_infos=batches[edp.rank],
                    gathers=tuple(ExpertGather(group=group.group) for group in groups if group.size > 1),
                )
                for batches in itertools.zip_longest(*owner_batches, fillvalue=())
            ]

    def _checked_expert_infos(self, parallel: ParallelState, infos: list[ParamInfo]) -> list[ParamInfo]:
        # The engine-wide IPC gather and the trainer-wide ACK must see identical bucket counts.
        # Agree once before any rank enters an expert gather with an incomplete roster.
        try:
            ordered = self._aligned_expert_infos(parallel, infos)
            layout = tuple((info.dtype, info.shape) for info in ordered[:2])
            if any((info.dtype, info.shape) != layout[i % 2] for i, info in enumerate(ordered)):
                raise ValueError("Non-uniform expert projection layout")
            signature = (len(ordered), layout, self.args.update_weight_buffer_size)
        except ValueError as exc:
            ordered = []
            signature = str(exc)
        signatures = [None] * dist.get_world_size()
        dist.all_gather_object(signatures, signature, group=get_gloo_group())
        for rank, other in enumerate(signatures):
            if isinstance(other, str):
                raise ValueError(f"EP-local IPC rank {rank}: {other}")
            if other != signatures[0]:
                raise ValueError(f"EP-local IPC expert layout differs on rank {rank}")
        return ordered

    def _aligned_expert_infos(self, parallel: ParallelState, infos: list[ParamInfo]) -> list[ParamInfo]:
        """A PP column must own the same expert interval at every stage, in identical bucket order."""
        ep, pp = parallel.ep, parallel.pp
        if not (
            self.model_name == "kimi_k31"
            and is_mxfp4_compressed_target(self.quantization_config)
            and self.packed_weight_basenames
            and self.args.backend.num_experts
            and parallel.etp.size == 1
            and parallel.edp is not None
            and parallel.edp.size == 1
            and ep.size > 1
            and ep.size * pp.size == dist.get_world_size()
            and ep.rank == dist.get_rank() % ep.size
        ):
            raise ValueError("EP-local IPC needs Kimi K3.1 MXFP4, ETP1, EDP1 and aligned PP/EP ranks")
        owners = set(range(ep.rank, dist.get_world_size(), ep.size))
        if pp.size > 1 and (pp.group is None or set(dist.get_process_group_ranks(pp.group)) != owners):
            raise ValueError("EP-local IPC needs the same expert owner throughout the pipeline")
        count, remainder = divmod(self.args.backend.num_experts, ep.size)
        if not count or remainder or not infos:
            raise ValueError("EP-local IPC needs equal, non-empty expert shards")
        # Numerical order avoids different bucket boundaries when global IDs span different digit counts.
        by_name = {info.name: info for info in infos}
        ordered = []
        for layer in range(1, self.args.backend.num_layers):  # Layer zero is dense.
            for expert in range(ep.rank * count, (ep.rank + 1) * count):
                prefix = expert_prefix(layer, expert)
                if any(f"{prefix}.w{i}" not in self.packed_weight_basenames for i in (1, 2, 3)):
                    raise ValueError(f"Missing MXFP4 projection for {prefix}")
                for fc in (1, 2):
                    name = f"module.module.decoder.layers.{layer}.mlp.experts.linear_fc{fc}.weight{expert}"
                    info = by_name.get(name)
                    if info is None or info.src_rank not in owners:
                        raise ValueError(f"Missing or misrouted expert parameter: {name}")
                    ordered.append(info)
        if len(ordered) != len(infos):
            raise ValueError("Unexpected or duplicate EP-local expert parameters")
        return ordered

    def _iter_hf_param_units(self, weights, *, materialize):
        rank = dist.get_rank()

        pbar = tqdm(
            total=len(self._non_expert_batches) + len(self._expert_batches),
            disable=rank != 0,
            desc="Update weights",
        )
        for param_infos in self._non_expert_batches:
            if self.placement.spread_across_replicas:
                assert materialize, "every rank yields its share of the spread tensors"
            if self._yielding_ranks_are_known(param_infos):
                named_params = _gather_non_expert_batch_to_ranks(
                    self.args,
                    param_infos,
                    weights,
                    [self._rank_of_tp_replica.get(self._replica_of_param[info.name]) for info in param_infos],
                )
                yield from self._convert_to_hf_param_units(named_params)
            else:
                named_params = _materialize_non_expert_batch(
                    self.args, param_infos, weights, gather_pp=self.placement.gather_pp
                )
                if self.placement.spread_across_replicas:
                    yield from self._convert_to_hf_param_units_of_this_replica(named_params)
                elif materialize:
                    yield from self._convert_to_hf_param_units(named_params)
            del named_params
            pbar.update(1)
        for batch in self._expert_batches:
            if self._convert_experts_before_gather:
                units = self._convert_and_gather_expert_batch(batch, weights)
                if not self.placement.gather_ep:
                    # the experts only this rank holds: it yields them whether or not it takes the gathered tensors
                    yield from units
                elif self.placement.spread_across_replicas:
                    yield from self._gathered_units_of_this_replica(units)
                elif materialize:
                    yield from units
                del units
            else:
                # ETP shards must form complete experts before conversion/quantization.
                named_params = _gather_megatron_expert_batch(
                    self.args, batch.param_infos, weights, gather_pp=self.placement.gather_pp
                )
                if self.placement.spread_across_replicas:
                    yield from self._convert_to_hf_param_units_of_this_replica(named_params)
                elif materialize:
                    yield from self._convert_to_hf_param_units(named_params)
                del named_params
            pbar.update(1)
        pbar.close()
        # a piece left over means its tensor was never built, and so never sent
        assert not (pending := pending_conversion_pieces()), f"converted pieces of {pending} without their tensor"
        # the checkpoint towers are the same on every rank: one replica yields them
        yield from _iter_mm_tower_units(
            self.args,
            materialize=materialize and (not self.placement.spread_across_replicas or self._replica_rank == 0),
        )

    def _convert_and_gather_expert_batch(self, batch: _ExpertBatch, weights):
        """Convert once per expert across EP/EDP, then gather HF weights and scales."""
        device = torch.device("cuda", torch.cuda.current_device())
        rank = dist.get_rank()
        # Sender placement is independent of ownership: non-senders also
        # quantize their assigned experts, once across all expert-DP replicas.
        local_params = (
            (info.name, weights[info.name].detach().to(device=device, non_blocking=True))
            for info in batch.param_infos
            if info.src_rank == rank
        )
        units = list(self._convert_to_hf_param_units(local_params))
        for gather in batch.gathers:
            units = gather(units, device=device)
        return units

    def _iter_pp_local_lora(self, adapter):
        modules = iter_adapters(self.model) if adapter is None else iter_slot_adapters(self.model, adapter.slot)
        log_stats = not dist.is_initialized() or dist.get_rank() == 0
        elapsed = peak_b = 0.0
        count = 0
        for module in modules:
            started = time.perf_counter()
            exported = export_lora_hf_named([module])
            if adapter is not None:
                exported = [(name, slice_lora_to_rank(name, tensor, adapter.rank)) for name, tensor in exported]
            if log_stats:
                count += len(exported)
                for name, tensor in exported:
                    if name.endswith("lora_B.weight") and tensor.numel() > 0:
                        lo, hi = tensor.aminmax()
                        peak_b = max(peak_b, abs(lo.item()), abs(hi.item()))
                elapsed += time.perf_counter() - started
            yield exported
        if log_stats:
            logger.info(
                "[lora-native] exported %d adapter tensors in %.1f ms (max|lora_B|=%.3e)", count, elapsed * 1e3, peak_b
            )

    def _yielding_ranks_are_known(self, param_infos: Sequence[ParamInfo]) -> bool:
        """Every replica reaches the same answer: they fill ``_replica_of_param`` identically on the first pass."""
        return (
            self.placement.spread_across_replicas
            and not self.placement.gather_pp
            and all(info.name in self._replica_of_param for info in param_infos)
        )

    def _convert_to_hf_param_units_of_this_replica(self, named_params: Sequence[tuple[str, torch.Tensor]]):
        for name, param in named_params:
            if name not in self._replica_of_param:
                # The assignment needs the HF names and sizes, so the first pass converts on every replica.
                (unit,) = self._convert_to_hf_param_units([(name, param)])
                group = conversion_piece_group(name)
                if not unit and group is not None:
                    # a piece takes the replica of the param that builds its tensor, so that replica holds them all
                    self._pending_pieces.setdefault(group, []).append(name)
                    continue
                replica = self._replica_spread.assign(unit)
                for piece in [*self._pending_pieces.pop(group, []), name]:
                    self._replica_of_param[piece] = replica
                if replica == self._replica_rank:
                    yield unit
            elif self._replica_of_param[name] == self._replica_rank:
                yield from self._convert_to_hf_param_units([(name, param)])

    def _gathered_units_of_this_replica(self, units: Sequence[list[tuple[str, torch.Tensor]]]):
        for unit in units:
            name = unit[0][0]
            if name not in self._replica_of_param:
                self._replica_of_param[name] = self._replica_spread.assign(unit)
            if self._replica_of_param[name] == self._replica_rank:
                yield unit

    def _convert_to_hf_param_units(self, named_params: Sequence[tuple[str, torch.Tensor]]):
        for name, param in named_params:
            yield list(
                convert_to_hf(
                    self.args, self.model_name, name, param, self.quantization_config, self.packed_weight_basenames
                )
            )


def _load_or_allocate_params(param_infos: Sequence[ParamInfo], megatron_local_weights) -> list[torch.Tensor]:
    """Owners load from the weight source; other ranks allocate receive buffers."""
    params = []
    for info in param_infos:
        if dist.get_rank() == info.src_rank:
            params.append(
                torch.nn.Parameter(
                    megatron_local_weights[info.name].to(device=torch.cuda.current_device(), non_blocking=True),
                    requires_grad=False,
                )
            )
        else:
            params.append(torch.empty(info.shape, dtype=info.dtype, device=torch.cuda.current_device()))
    torch.cuda.synchronize()
    return params


def _broadcast_across_pp(param_infos: Sequence[ParamInfo], params: Sequence[torch.Tensor]) -> None:
    pp = get_parallel_state().pp
    if pp.size == 1:
        return
    pp_ranks = dist.get_process_group_ranks(pp.group)
    handles = []
    for info, param in zip(param_infos, params, strict=True):
        if info.src_rank in pp_ranks:
            handles.append(dist.broadcast(param, src=info.src_rank, group=pp.group, async_op=True))
    for handle in handles:
        handle.wait()


def _set_tp_attrs(param_infos: Sequence[ParamInfo], params: Sequence[torch.Tensor]) -> None:
    for info, param in zip(param_infos, params, strict=True):
        for key, value in info.attrs.items():
            setattr(param, key, value)


def _materialize_non_expert_batch(
    args: Namespace,
    param_infos: Sequence[ParamInfo],
    megatron_local_weights,
    *,
    gather_pp: bool,
) -> list[tuple[str, torch.Tensor]]:
    """Load -> PP broadcast (when gather_pp) -> TP all_gather."""
    monkey_patch_torch_reductions()
    params = _load_or_allocate_params(param_infos, megatron_local_weights)
    if gather_pp:
        _broadcast_across_pp(param_infos, params)
    _set_tp_attrs(param_infos, params)
    gathered = all_gather_params_async(args, list(zip(param_infos, params, strict=True)))
    return [(info.name, param) for info, param in zip(param_infos, gathered, strict=True)]


def _gather_non_expert_batch_to_ranks(
    args: Namespace,
    param_infos: Sequence[ParamInfo],
    megatron_local_weights,
    yielding_ranks: Sequence[int | None],
) -> list[tuple[str, torch.Tensor]]:
    """Load -> TP gather of each param to the one rank of this TP group that yields it; returns that rank's params.

    ``yielding_ranks[i]`` is None for a param yielded outside this TP group, which then does nothing for it.
    No other rank allocates a full tensor, and an unsharded param is loaded by its yielding rank alone.
    """
    monkey_patch_torch_reductions()
    rank = dist.get_rank()
    device = torch.cuda.current_device()
    tp = get_parallel_state().tp
    pending: list[tuple[ParamInfo, torch.Tensor, list[torch.Tensor] | None]] = []
    gathers = []
    for info, yielding_rank in zip(param_infos, yielding_ranks, strict=True):
        if yielding_rank is None:
            continue
        # Same rule as all_gather_params_async for a param that is not a routed expert.
        sharded = (
            tp.size > 1
            and info.attrs["tensor_model_parallel"]
            and info.attrs["parallel_mode"] != "duplicated"
            and "expert_bias" not in info.name
        )
        if not sharded and rank != yielding_rank:
            continue
        param = megatron_local_weights[info.name].detach().to(device=device, non_blocking=True)
        partitions = None
        if sharded:
            partitions = [torch.empty_like(param) for _ in range(tp.size)] if rank == yielding_rank else None
            gathers.append((param, partitions, yielding_rank))
        if rank == yielding_rank:
            pending.append((info, param, partitions))
    torch.cuda.synchronize()
    handles = []
    for param, partitions, yielding_rank in gathers:
        reach_fault_hook(FaultHookName.TRAINER_WEIGHT_UPDATE_BEFORE_ALL_GATHER)
        handles.append(dist.gather(param, gather_list=partitions, dst=yielding_rank, group=tp.group, async_op=True))
    for handle in handles:
        handle.wait()

    named_params = []
    for info, param, partitions in pending:
        if partitions is not None:
            partition_stride, partition_dim = _check_and_fix_partition(
                args, info.name, info.attrs["partition_stride"], info.attrs["partition_dim"]
            )
            param = _gather_with_stride(partitions, partition_dim, partition_stride)
        named_params.append((info.name, param))
    return named_params


def _gather_megatron_expert_batch(
    args: Namespace,
    param_infos: Sequence[ParamInfo],
    megatron_local_weights,
    *,
    gather_pp: bool,
) -> list[tuple[str, torch.Tensor]]:
    """Load -> PP broadcast (when gather_pp) -> ETP all_gather -> EP all_gather.

    Expert metadata is EP-local; the full expert set is materialized by a
    symmetric EP all_gather with a name exchange.
    """
    monkey_patch_torch_reductions()
    params = _load_or_allocate_params(param_infos, megatron_local_weights)
    if gather_pp:
        _broadcast_across_pp(param_infos, params)
    _set_tp_attrs(param_infos, params)
    etp_gathered = all_gather_params_async(args, list(zip(param_infos, params, strict=True)))

    ep = get_parallel_state().ep
    if ep.size == 1:
        return [(info.name, param) for info, param in zip(param_infos, etp_gathered, strict=True)]

    names = [info.name for info in param_infos]
    all_names: list = [None] * ep.size
    dist.all_gather_object(all_names, names, group=ep.group)
    for ep_names in all_names:
        assert len(ep_names) == len(
            names
        ), f"EP-asymmetric expert batch: {len(names)} params locally vs {len(ep_names)} on a peer rank"

    all_gathered: list[list[tuple[str, torch.Tensor]]] = [[] for _ in range(ep.size)]
    handles = []
    for i, param in enumerate(etp_gathered):
        buffers = [torch.empty_like(param, device=torch.cuda.current_device()) for _ in range(ep.size)]
        reach_fault_hook(FaultHookName.TRAINER_WEIGHT_UPDATE_BEFORE_ALL_GATHER)
        handles.append(dist.all_gather(buffers, param, group=ep.group, async_op=True))
        for ep_rank, ep_names in enumerate(all_names):
            all_gathered[ep_rank].append((ep_names[i], buffers[ep_rank]))
    for handle in handles:
        handle.wait()

    return [named for per_rank in all_gathered for named in per_rank]


def _pack_param_infos_by_size(
    args: Namespace, param_infos: list[ParamInfo], *, size_multiplier: int = 1, dequantize_mxfp4: bool = False
) -> list[list[ParamInfo]]:
    """Greedy size packing into gather batches ≤ update_weight_buffer_size."""
    batches: list[list[ParamInfo]] = [[]]
    buffer_size = 0
    for info in param_infos:
        size = _get_param_full_size(info)
        if dequantize_mxfp4 and info.dtype == torch.uint8:
            # Packed MXFP4 rows (K/2 + K/G bytes) expand to BF16 (2K bytes) before gathering.
            size = (size * 4 * MXFP4_GROUP_SIZE) // (MXFP4_GROUP_SIZE + 2)
        size *= size_multiplier
        if buffer_size + size > args.update_weight_buffer_size and batches[-1]:
            batches.append([])
            buffer_size = 0
        batches[-1].append(info)
        buffer_size += size
    return [batch for batch in batches if batch]


def _partition_expert_infos(
    param_infos: Sequence[ParamInfo], *, num_local_experts: int, edp_size: int
) -> list[list[ParamInfo]]:
    """Assign contiguous local-expert ranges to EDP replicas, keeping FC1/FC2 together."""
    count, remainder = divmod(num_local_experts, edp_size)
    owners = [owner for owner in range(edp_size) for _ in range(count + (owner < remainder))]
    partitions: list[list[ParamInfo]] = [[] for _ in range(edp_size)]
    for info in param_infos:
        # The direct converter uses TE grouped weights with global expert IDs.
        match = re.search(r"\.weight(\d+)$", info.name)
        if match is None:
            raise ValueError(f"Cannot identify the routed expert in {info.name!r}")
        local_expert = int(match.group(1)) % num_local_experts
        partitions[owners[local_expert]].append(info)
    return partitions


def _get_param_full_size(info: ParamInfo) -> int:
    if is_routed_expert_param(info.name):
        tp_size = get_parallel_state().etp.size
    else:
        tp_size = get_parallel_state().tp.size
    return info.size * tp_size


def _get_megatron_local_param_infos(
    args: Namespace, model: Sequence[torch.nn.Module], *, gather_pp: bool
) -> tuple[list[ParamInfo], list[ParamInfo]]:
    """Collect param metadata, exchanged across PP when gather_pp.

    Returns (non_expert_infos, expert_infos); expert infos stay EP-local.
    """
    pp_size = get_parallel_state().pp.size

    from ..lora.utils import adapter_named_parameters

    adapter_ids = {id(param) for params in adapter_named_parameters(model) for param in params.values()}
    param_infos: dict[str, ParamInfo] = {}
    rank = dist.get_rank()
    for name, param in named_params_and_buffers(args, model):
        if id(param) in adapter_ids:
            continue
        param_infos[name] = ParamInfo(
            name=name,
            dtype=param.dtype,
            shape=param.shape,
            attrs={
                "tensor_model_parallel": getattr(
                    param, "tensor_model_parallel", False
                ),  # config-access-exempt: tensor_model_parallel is optional backend-attached tensor metadata
                "partition_dim": getattr(
                    param, "partition_dim", -1
                ),  # config-access-exempt: partition_dim is optional backend-attached tensor metadata
                "partition_stride": getattr(
                    param, "partition_stride", 1
                ),  # config-access-exempt: partition_stride is optional backend-attached tensor metadata
                "parallel_mode": getattr(
                    param, "parallel_mode", None
                ),  # config-access-exempt: parallel_mode is optional backend-attached tensor metadata
            },
            size=param.numel() * param.element_size(),
            src_rank=rank,
        )

    if gather_pp and pp_size > 1:
        param_infos_list = [None] * pp_size
        dist.all_gather_object(
            obj=(rank, param_infos), object_list=param_infos_list, group=get_parallel_state().pp.group
        )
        for src_rank, infos in param_infos_list:
            if src_rank == rank:
                continue
            for name, info in infos.items():
                if name in param_infos:
                    # Duplicates across PP only exist for MTP virtual-PP layers.
                    assert args.backend.mtp_num_layers is not None
                    if param_infos[name].src_rank > src_rank:
                        param_infos[name] = info
                else:
                    param_infos[name] = info

    infos = sorted(param_infos.values(), key=lambda info: info.name)
    non_expert_infos = [info for info in infos if not is_routed_expert_param(info.name)]
    expert_infos = [info for info in infos if is_routed_expert_param(info.name)]

    if gather_pp:
        _check_param_infos_consistent(non_expert_infos)

    return non_expert_infos, expert_infos


def _check_param_infos_consistent(param_infos: list[ParamInfo]) -> None:
    """Every rank must hold identical non-expert metadata once PP is gathered."""
    all_param_info_list = [None] * dist.get_world_size()
    dist.all_gather_object(obj=param_infos, object_list=all_param_info_list, group=get_gloo_group())
    for i, param_info in enumerate(param_infos):
        for infos in all_param_info_list:
            assert infos[i].name == param_info.name, f"Parameter name mismatch: {infos[i].name} != {param_info.name}"
            assert (
                infos[i].shape == param_info.shape
            ), f"Parameter shape mismatch: {infos[i].shape} != {param_info.shape}"
            assert (
                infos[i].dtype == param_info.dtype
            ), f"Parameter dtype mismatch: {infos[i].dtype} != {param_info.dtype}"


def _gather_with_stride(
    param_partitions: list[torch.Tensor], partition_dim: int, partition_stride: int
) -> torch.Tensor:
    """Gather partitions respecting partition_stride (strided/interleaved TP sharding)."""
    if partition_stride == 1:
        return torch.cat(param_partitions, dim=partition_dim)
    # Interleaved (strided) partitioning, e.g. linear_fc1.weight under GLU/SwiGLU
    chunks_per_rank = [p.chunk(partition_stride, dim=partition_dim) for p in param_partitions]
    interleaved = [chunks_per_rank[r][s] for s in range(partition_stride) for r in range(len(param_partitions))]
    return torch.cat(interleaved, dim=partition_dim)


def is_routed_expert_param(name: str) -> bool:
    """Whether a Megatron param name belongs to the routed (expert-parallel) experts.

    Routed experts live under ".experts.", but shared experts may nest an inner
    ModuleList (e.g. Inkling's "mlp.shared_experts.experts.N.") whose params are
    regular-TP sharded and EP-replicated, so they must not match.
    """
    return ".experts." in name and ".shared_experts." not in name


def _is_unmarked_grouped_expert_weight(name: str, param: torch.nn.Parameter) -> bool:
    """TEGroupedLinear never marks its per-expert weight0..weightN, so Megatron fills in
    the defaults (tensor_model_parallel=False, partition_dim=-1) and the tensor claims to
    be unsharded. It is expert-TP sharded whenever etp > 1, so the gather must still run.
    """
    return (
        is_routed_expert_param(name)
        and ("linear_fc1.weight" in name or "linear_fc2.weight" in name)
        and not param.tensor_model_parallel
        and get_parallel_state().etp.size > 1
    )


def _check_and_fix_partition(args: Namespace, name: str, partition_stride: int, partition_dim: int) -> tuple[int, int]:
    """Validate partition_stride values for known parameter patterns.

    After Megatron-LM PR #2708, linear_fc1 correctly reports partition_stride=2
    (GLU/SwiGLU interleaved [gate, up]), so assert partition_stride==2 is removed.
    But TEGroupedLinear still does not set partition_stride/partition_dim correctly for grouped moe gemm
    """
    if "linear_fc1.weight" in name and (args.backend.swiglu or args.backend.quick_geglu):
        partition_stride = 2
        if partition_dim < 0:
            partition_dim = 0
    elif "linear_fc2.weight" in name:
        assert partition_stride == 1, f"Expected partition_stride=1 for {name}, got {partition_stride}"
        if partition_dim <= 0:
            partition_dim = 1
    else:
        assert partition_stride == 1, f"Expected partition_stride=1 for {name}, got {partition_stride}"
    return partition_stride, partition_dim


def all_gather_params_async(
    args: Namespace,
    param_infos_and_params: list[tuple[ParamInfo, torch.Tensor]],
) -> list[torch.Tensor]:
    """
    Parallel TP all-gather for multiple params. Loop 1: for each TP param, allocate buffers +
    dist.all_gather(async_op=True) on expert-TP/regular-TP group (skip expert_bias/non-TP/duplicated).
    Loop 2: wait all NCCL handles (enables overlap). Loop 3: concat partitions + apply GLU rechunk/MoE dim fix.
    """
    # Phase 1: Start all async all_gather operations
    gather_tasks = []
    handles = []

    for info, param in param_infos_and_params:
        # Prepare async all_gather
        if "expert_bias" in info.name:
            gather_tasks.append((info, param, None, None, None, None))
            handles.append(None)
        elif getattr(
            param, "parallel_mode", None
        ) == "duplicated" or (  # config-access-exempt: parallel_mode is optional backend-attached tensor metadata
            not param.tensor_model_parallel and not _is_unmarked_grouped_expert_weight(info.name, param)
        ):
            gather_tasks.append((info, param.data, None, None, None, None))
            handles.append(None)
        else:
            # Start async all_gather
            if is_routed_expert_param(info.name):
                tp_size = get_parallel_state().etp.size
                tp_group = get_parallel_state().etp.group
            else:
                tp_size = get_parallel_state().tp.size
                tp_group = get_parallel_state().tp.group

            if tp_size <= 1:
                gather_tasks.append((info, param.data, None, None, None, None))
                handles.append(None)
                continue

            param_partitions = [torch.empty_like(param.data) for _ in range(tp_size)]
            reach_fault_hook(FaultHookName.TRAINER_WEIGHT_UPDATE_BEFORE_ALL_GATHER)
            handle = dist.all_gather(param_partitions, param.data, group=tp_group, async_op=True)
            gather_tasks.append((info, None, handle, param_partitions, param.partition_dim, param.partition_stride))
            handles.append(handle)

    # Phase 2: Wait for ALL async operations to complete at once
    # This ensures maximum parallelism by not blocking on individual operations
    for handle in handles:
        if handle is not None:
            handle.wait()

    # Phase 3: Process all results after all communications are done
    gathered_params = []
    for info, direct_param, handle, param_partitions, partition_dim, partition_stride in gather_tasks:
        if handle is None:
            # No all_gather needed
            param = direct_param
        else:
            partition_stride, partition_dim = _check_and_fix_partition(
                args, info.name, partition_stride, partition_dim
            )
            param = _gather_with_stride(param_partitions, partition_dim, partition_stride)

        gathered_params.append(param)

    return gathered_params
