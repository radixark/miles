"""CUDA-only PP-local ordinary ownership and targeted TP export for GPU delta."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from miles.backends.megatron_utils.megatron_to_hf import convert_to_hf
from miles.backends.megatron_utils.update_weight.hf_weight_iterator_direct import (
    HfWeightIteratorDirect,
    _check_and_fix_partition,
    _gather_megatron_expert_batch,
    _gather_with_stride,
    _pack_param_infos_by_size,
)
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.types import ParamInfo

if TYPE_CHECKING:
    from miles.backends.training_utils.weight_update.protocols.gpu_delta.protocol import UpdateWeightFromGpuDelta


@dataclass(frozen=True)
class _OrdinaryBatch:
    param_infos: tuple[ParamInfo, ...]
    partitions: tuple[tuple[int, int] | None, ...]
    owner: int


_UNIT_LAYER_RE = re.compile(r"\.(decoder|mtp)\.layers\.(\d+)\.")


def _unit_key(name: str) -> tuple[int, int, int]:
    # Put embedding/head last so the tail balances fewer layers with higher-precision tensors.
    if match := _UNIT_LAYER_RE.search(name):
        # Names already contain global PP/VPP layer indices. Keep MTP's own
        # namespace separate; never infer missing layers or a tied LM head.
        return (0, match[1] == "mtp", int(match[2]))
    if ".embedding." in name:
        return (1, 0, 0)
    if ".output_layer." in name:
        return (2, 0, 0)
    return (3, 0, 0)


def _ordinary_owners(param_infos: Sequence[ParamInfo], ranks: Sequence[int]) -> dict[str, int]:
    units = {}
    for info in param_infos:
        units.setdefault(_unit_key(info.name), []).append(info.name)
    count, remainder = divmod(len(units), len(ranks))
    owners = [rank for index, rank in enumerate(ranks) for _ in range(count + (index < remainder))]
    return {name: owner for key, owner in zip(sorted(units), owners, strict=True) for name in sorted(units[key])}


def _ordinary_batches(args, param_infos, owners, tp_ranks):
    by_name = {info.name: info for info in param_infos}
    owned = {}
    for name, owner in owners.items():
        owned.setdefault(owner, []).append(by_name[name])
    batches = []
    for owner, infos in owned.items():
        if owner not in tp_ranks:
            continue
        for batch in _pack_param_infos_by_size(args, infos):
            partitions = []
            for info in batch:
                attrs = info.attrs
                if attrs["parallel_mode"] == "duplicated":
                    replicated = True
                elif attrs["parallel_mode"] in (None, "column", "row"):
                    replicated = False
                else:
                    raise ValueError(f"Unsupported TE parallel_mode {attrs['parallel_mode']!r} for {info.name!r}")
                sharded = (
                    len(tp_ranks) > 1
                    and attrs["tensor_model_parallel"]
                    and not replicated
                    and "expert_bias" not in info.name
                )
                partitions.append(
                    _check_and_fix_partition(args, info.name, attrs["partition_stride"], attrs["partition_dim"])
                    if sharded
                    else None
                )
            batches.append(_OrdinaryBatch(tuple(batch), tuple(partitions), owner))
    return tuple(batches)


def _gather_batch(batch, weights, rank, tp_group, tp_size, device):
    """Only the owner's TP replica loads shards; only the owner allocates outputs."""
    pending, handles = [], []
    try:
        for info, partition in zip(batch.param_infos, batch.partitions, strict=True):
            if partition is None and rank != batch.owner:
                continue
            tensor = weights[info.name].detach().to(device=device, non_blocking=True)
            if partition is None:
                pending.append((info.name, tensor, None, None))
                continue
            outputs = [torch.empty_like(tensor) for _ in range(tp_size)] if rank == batch.owner else None
            handles.append(dist.gather(tensor, gather_list=outputs, dst=batch.owner, group=tp_group, async_op=True))
            # Retain every input until all of this batch's asynchronous reads finish.
            pending.append((info.name, tensor, outputs, partition))
    finally:
        error = None
        for handle in handles:
            try:
                handle.wait()
            except Exception as caught:
                error = error or caught
        if error is not None:
            raise error
    return pending


def _block_fp8_scales(plan, config):
    """Validate the immutable format contract once per immutable checkpoint prior."""
    scales = {}
    for name, spec in plan.items():
        if spec.get("format") is None:
            continue
        if spec["format"] != "fp8-block128-ue8m0":
            raise ValueError(f"Unsupported canonical format {spec['format']!r} for {name!r}")
        weight_name = name.removesuffix("_scale_inv")
        scale_name = weight_name + "_scale_inv"
        weight, scale = plan.get(weight_name, {}), plan.get(scale_name, {})
        if not (
            weight_name.endswith(".weight")
            and weight.get("format") == "fp8-block128-ue8m0"
            and weight.get("dtype") == "F8_E4M3"
            and scale.get("format") == "fp8-block128-ue8m0"
            and scale.get("dtype") == "U8"
        ):
            raise ValueError(f"Incomplete canonical block128 UE8M0 plan for {name!r}")
        scales[weight_name] = scale_name
    if scales and (
        config.get("quant_method") != "fp8"  # config-access-exempt: an absent HF quantization field rejects below
        or config.get("weight_block_size") != [128, 128]
    ):
        raise ValueError("Canonical block128 UE8M0 export requires FP8 block size [128, 128]")
    return scales


def _quantize_block_fp8(named_params, scale_names):
    # SGLang is optional; use its native quantizer only for this canonical
    # format, never its receiver-specific scale packing.
    from sglang.srt.layers.quantization.fp8_utils import quant_weight_ue8m0

    output = []
    for name, tensor in named_params:
        if name not in scale_names:
            output.append((name, tensor))
            continue
        weight, sf = quant_weight_ue8m0(tensor, weight_block_size=[128, 128])
        # Publish compact UE8M0 without TMA padding or receiver permutations.
        scale_bytes = (sf.view(torch.int32) >> 23).to(torch.uint8)
        output.extend(((name, weight), (scale_names[name], scale_bytes)))
    return output


class HfWeightIteratorGpuDelta(HfWeightIteratorDirect):
    """Consume complete tensors on their fixed owners, independent of yield placement."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        parallel = get_parallel_state()
        assert not self.placement.gather_pp, "GPU delta publishes PP-local owners"
        tp_ranks = tuple(dist.get_process_group_ranks(parallel.tp.group))
        ranks = tuple(dist.get_process_group_ranks(parallel.tp_dp_cp.group))
        infos = [info for batch in self._non_expert_batches for info in batch]
        owners = _ordinary_owners(infos, ranks)
        self._non_expert_batches = _ordinary_batches(self.args, infos, owners, tp_ranks)
        self._rank = dist.get_rank()
        self._tp_group, self._tp_size = parallel.tp.group, parallel.tp.size
        self._device = torch.cuda.current_device()
        # The protocol consumes owner units and export errors and supplies its canonical plan.
        self.local_consumer: UpdateWeightFromGpuDelta | None = None
        self._canonical_plan, self._block_fp8_scales = None, {}

    def iter_hf_weights(self, *args, **kwargs):
        # An update that encodes an already captured target joins no export collective; captures always export.
        if self.local_consumer.requires_export:
            yield from super().iter_hf_weights(*args, **kwargs)

    def _hf_atomic_update_groups(self):
        # The complete publication is applied together. Incremental load-call groups
        # must not require tensors already consumed by owner callbacks.
        return []

    def _convert_to_hf_param_units(self, named_params):
        plan = self.local_consumer.get_export_plan()
        if plan is not self._canonical_plan:
            try:
                self._block_fp8_scales = _block_fp8_scales(plan, self.quantization_config or {})
                self._canonical_plan = plan
            except Exception as error:
                self.local_consumer.record_export_error(error)
                return
        for named_param in named_params:
            try:
                if self._block_fp8_scales:
                    # Ordinary HF naming; checkpoint wire format selects scales.
                    converted = convert_to_hf(self.args, self.model_name, *named_param)
                    yield _quantize_block_fp8(converted, self._block_fp8_scales)
                else:
                    yield from super()._convert_to_hf_param_units([named_param])
            except Exception as error:
                self.local_consumer.record_export_error(error)

    def _iter_non_expert_batch(self, batch, weights, materialize):
        pending = _gather_batch(
            batch, weights, rank=self._rank, tp_group=self._tp_group, tp_size=self._tp_size, device=self._device
        )
        if self._rank == batch.owner:
            try:
                bucket = []
                for name, tensor, outputs, partition in pending:
                    if partition is not None:
                        stride, dim = partition
                        tensor = _gather_with_stride(outputs, dim, stride)
                    for unit in self._convert_to_hf_param_units([(name, tensor)]):
                        bucket.extend(unit)
                if bucket:
                    self.local_consumer.send_bucket(bucket)
            except Exception as error:
                # Gather handles have drained before owner-only reconstruction
                # or conversion can fail. Peers must still visit later batches.
                self.local_consumer.record_export_error(error)
        return ()

    def _iter_expert_batch(self, batch, weights, materialize):
        if not self._convert_experts_before_gather:
            # ETP>1 retains gather-before-convert; stream ordering replaces the
            # generic export's device barrier so compression can keep running.
            named_params = _gather_megatron_expert_batch(
                self.args, batch.param_infos, weights, gather_pp=False, synchronize=False
            )
            if materialize:
                yield from self._convert_to_hf_param_units(named_params)
            return
        for info in batch.param_infos:
            if info.src_rank == self._rank:
                param = weights[info.name].detach().to(device=self._device, non_blocking=True)
                for unit in self._convert_to_hf_param_units([(info.name, param)]):
                    self.local_consumer.send_bucket(unit)
