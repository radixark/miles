"""W8A16 for a frozen base: the block-scaled FP8 weights of the HF checkpoint stay FP8 in the trainer and are
dequantized to bf16 where a projection uses them.

A quantized projection keeps its ``weight`` as a frozen FP8 parameter, so FSDP shards, gathers and offloads one
byte per element; FSDP's cast to the bf16 ``param_dtype`` holds every FP8 value exactly. The checkpoint's
``<name>.weight_scale_inv`` (fp32, one value per 128 x 128 block) is a buffer, which FSDP leaves in fp32. The
projection's local compute multiplies the two in fp32 and rounds to bf16: the value ``tools/fp8_cast_bf16.py``
writes, bit for bit.

Only a frozen base can be held this way, so it is used with LoRA, whose adapters stack on these projections. The
trainer cannot export such a base, so a run whose weight sync sends base weights is refused at startup.
"""

import json
import os
from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.nn as nn
from safetensors import safe_open
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.placement_types import _StridedShard
from torchtitan.config.transform.base import ModelConfigTransform, convert_config_type
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import GroupedLinear, Linear

from miles.backends.torchtitan_utils.lora_names import hf_export_names, is_adapter_key, projection_weight_shape
from miles.platforms import current_platform
from miles.utils.hf_utils.weight_mapping import FP8_SCALE_SUFFIX, get_checkpoint_weight_map

BLOCK_SIZE = 128


def scale_shape(weight_shape: tuple[int, ...]) -> tuple[int, ...]:
    *lead, rows, cols = weight_shape
    return (*lead, -(-rows // BLOCK_SIZE), -(-cols // BLOCK_SIZE))


def dequantize(qvalues: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """``[..., rows, cols]`` FP8 values (in any float dtype that holds them) times their block scales, as bf16.

    ``scale_inv`` must be the scales of exactly this tensor: a projection handed part of its weight, or another
    set of experts than it holds scales for, fails here instead of multiplying by the wrong blocks.
    """
    expected = scale_shape(tuple(qvalues.shape))
    if tuple(scale_inv.shape) != expected:
        raise ValueError(
            f"W8A16: a weight of shape {tuple(qvalues.shape)} takes block scales of shape {expected}, got "
            f"{tuple(scale_inv.shape)}"
        )
    rows, cols = qvalues.shape[-2:]
    with spmd.no_typecheck():
        out = qvalues.to(torch.float32, copy=True)
        if rows % BLOCK_SIZE == 0 and cols % BLOCK_SIZE == 0:
            # one scale per block, broadcast over the block: no weight-sized copy of the scales
            blocks = out.unflatten(-2, (rows // BLOCK_SIZE, BLOCK_SIZE)).unflatten(
                -1, (cols // BLOCK_SIZE, BLOCK_SIZE)
            )
            blocks.mul_(scale_inv[..., :, None, :, None])
        else:
            scale = scale_inv.repeat_interleave(BLOCK_SIZE, dim=-2).repeat_interleave(BLOCK_SIZE, dim=-1)
            out.mul_(scale[..., :rows, :cols])
        result = out.bfloat16()
    if spmd.is_type_checking() and spmd.has_local_type(qvalues):
        spmd.assert_type_like(result, qvalues)
    return result


class _W8A16Mixin:
    """A projection whose ``weight`` holds FP8 values and whose scales are the ``weight_scale_inv`` buffer."""

    weight: nn.Parameter
    weight_scale_inv: torch.Tensor | None

    def __init__(self, config) -> None:
        super().__init__(config)  # type: ignore[call-arg]
        self.weight = nn.Parameter(
            torch.empty(self.weight.shape, dtype=torch.float8_e4m3fn, device=self.weight.device),
            requires_grad=False,
        )
        # filled by load_scales, with this rank's rows of an expert-parallel weight
        self.register_buffer("weight_scale_inv", None, persistent=False)  # type: ignore[attr-defined]


class _W8A16LinearMixin(_W8A16Mixin):
    def _linear(self, input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        return super()._linear(input, dequantize(weight, self.weight_scale_inv), bias)  # type: ignore[misc]


class _W8A16GroupedLinearMixin(_W8A16Mixin):
    def _grouped_mm(
        self, *, input_RI: torch.Tensor, weight_EOI: torch.Tensor, offsets_E: torch.Tensor
    ) -> torch.Tensor:
        scale = self.weight_scale_inv
        # the blocks follow the stored [E, (num_linears,) out, in] layout, which the flattened operand has lost
        weight = weight_EOI.unflatten(1, (*scale.shape[1:-2], -1))
        return super()._grouped_mm(  # type: ignore[misc]
            input_RI=input_RI, weight_EOI=dequantize(weight, scale).flatten(1, -2), offsets_E=offsets_E
        )


def effective_weight(projection: nn.Module) -> torch.Tensor:
    """The weight a projection computes with, for code that reads ``projection.weight`` instead of calling it."""
    weight = projection.weight
    if isinstance(projection, _W8A16Mixin):
        return dequantize(weight, projection.weight_scale_inv)
    return weight


_w8a16_classes: dict[type[Module], type[Module]] = {}


def w8a16_class(parent_cls: type[Module]) -> type[Module]:
    """The W8A16 version of a ``Linear`` or ``GroupedLinear`` class, made once per class."""
    if parent_cls not in _w8a16_classes:
        mixin_cls = _W8A16GroupedLinearMixin if issubclass(parent_cls, GroupedLinear) else _W8A16LinearMixin

        class W8A16Projection(mixin_cls, parent_cls):  # type: ignore[misc, valid-type]
            @dataclass(kw_only=True, slots=True)
            class Config(parent_cls.Config):  # type: ignore[misc, name-defined]
                pass

        W8A16Projection.__name__ = W8A16Projection.__qualname__ = f"W8A16{parent_cls.__name__}"
        _w8a16_classes[parent_cls] = W8A16Projection
    return _w8a16_classes[parent_cls]


def _require_supported_format(hf_assets_path: str) -> None:
    with open(os.path.join(hf_assets_path, "config.json")) as f:
        quantization = json.load(f).get("quantization_config") or {}
    fmt, block = quantization.get("fmt"), quantization.get("weight_block_size")
    if fmt not in (None, "e4m3") or block not in (None, [BLOCK_SIZE, BLOCK_SIZE]):
        raise ValueError(
            f"W8A16 reads e4m3 weights with {BLOCK_SIZE} x {BLOCK_SIZE} block scales; {hf_assets_path} declares "
            f"fmt={fmt!r} weight_block_size={block!r}"
        )


@dataclass(kw_only=True, slots=True)
class W8A16Transform(ModelConfigTransform):
    """Turn the projections the checkpoint stores in FP8 into their W8A16 versions.

    Apply it before ``LoRATransform``, whose adapters then wrap the W8A16 classes.
    """

    hf_assets_path: str

    def transform(self, model: Module.Config) -> Module.Config:
        _require_supported_format(self.hf_assets_path)
        scaled = {name for name in get_checkpoint_weight_map(self.hf_assets_path) if name.endswith(FP8_SCALE_SUFFIX)}
        sd_adapter = model._owner.state_dict_adapter_cls(model, None)
        for fqn, cfg, parent, attr in list(model.traverse(Module.Config, recurse=True)):
            if not isinstance(cfg, (Linear.Config, GroupedLinear.Config)):
                continue
            hf_names = hf_export_names(sd_adapter, fqn, projection_weight_shape(cfg))
            quantized = [f"{name}.weight{FP8_SCALE_SUFFIX}" in scaled for name in hf_names]
            if not any(quantized):
                continue
            if not all(quantized):
                raise ValueError(f"{fqn} fuses FP8 and unquantized checkpoint weights: {hf_names}")
            new_cfg = convert_config_type(cfg, w8a16_class(cfg._owner))
            if isinstance(parent, list):
                parent[attr] = new_cfg
            else:
                setattr(parent, attr, new_cfg)
        return model


def _logical_scale(sd_adapter, fqn: str, weight_shape: tuple[int, ...], read) -> torch.Tensor:
    """A projection's scales in the layout of its whole weight.

    The state dict adapter owns how a titan weight splits into HF tensors, so an index tensor of the scale's shape
    goes through it and each HF scale lands where its indices came from. That holds only while the adapter
    rearranges whole blocks, so every HF scale must have its indices' shape and every index must be written once.
    """
    shape = scale_shape(weight_shape)
    index = torch.arange(torch.Size(shape).numel()).reshape(shape)
    scale = torch.empty(shape, dtype=torch.float32)
    written = torch.zeros(index.numel(), dtype=torch.int32)
    for hf_name, hf_index in sd_adapter.to_hf({f"{fqn}.weight": index}).items():
        hf_scale = read(hf_name + FP8_SCALE_SUFFIX)
        if hf_scale.shape != hf_index.shape:
            raise ValueError(
                f"W8A16: {hf_name}{FP8_SCALE_SUFFIX} has shape {tuple(hf_scale.shape)} but {fqn} maps "
                f"{tuple(hf_index.shape)} blocks to it; this model's HF layout does not split along whole blocks"
            )
        scale.view(-1)[hf_index.reshape(-1)] = hf_scale.reshape(-1)
        written[hf_index.reshape(-1)] += 1
    if not bool((written == 1).all()):
        raise ValueError(f"W8A16: the HF layout of {fqn} does not cover each of its scale blocks exactly once")
    return scale


def _local_experts(sd_adapter, fqn: str, weight: torch.Tensor) -> list[int]:
    """The experts this rank holds of a grouped weight, in the order of its local rows."""
    key = sd_adapter.hf_experts_key_fragment + "."
    experts: list[int] = []
    for hf_name in sd_adapter.to_hf({f"{fqn}.weight": weight}):
        expert = int(hf_name.split(key, 1)[1].split(".", 1)[0])
        if expert not in experts:
            experts.append(expert)
    return experts


def _require_whole_experts_per_rank(fqn: str, weight: torch.Tensor) -> None:
    """A rank keeps the scales of the experts in its own shard, so FSDP must not gather experts from other ranks:
    with expert parallelism the experts' FSDP shard axis (``edp_shard``, next to ``ep``) has to be 1, and without it
    the experts are sharded over every rank."""
    if not isinstance(weight, DTensor):
        return
    mesh = weight.device_mesh
    mesh_shape = tuple(mesh.shape)
    dim_names = mesh.mesh_dim_names or ()
    if "edp_shard" in dim_names:
        gathered_ranks = mesh_shape[dim_names.index("edp_shard")]
    else:
        gathered_ranks = mesh_shape[0] if len(mesh_shape) == 2 else torch.Size(mesh_shape).numel()
    if gathered_ranks != 1:
        raise ValueError(
            f"W8A16: FSDP gathers the experts of {fqn} from {gathered_ranks} ranks (mesh {mesh_shape}); it supports "
            "only a layout where each rank holds whole experts, i.e. --expert-model-parallel-size equal to the "
            "number of FSDP ranks"
        )


def _slice_tp_scale(fqn: str, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Keep only this rank's TP shard of a dense projection's block scales."""
    if not isinstance(weight, DTensor):
        return scale
    mesh = weight.device_mesh
    dim_names = mesh.mesh_dim_names or ()
    if "tp" not in dim_names:
        return scale
    tp_axis = dim_names.index("tp")
    tp_size = mesh.size(tp_axis)
    placement = weight.placements[tp_axis]
    if isinstance(placement, _StridedShard):
        raise ValueError(
            f"W8A16: {fqn} uses strided TP placement {placement} on shape {tuple(weight.shape)}; "
            "only contiguous TP sharding is supported"
        )
    if tp_size <= 1 or not isinstance(placement, Shard):
        return scale
    dim = placement.dim if placement.dim >= 0 else weight.ndim + placement.dim
    if dim < weight.ndim - 2:
        raise ValueError(
            f"W8A16: {fqn} shards dim {dim} of shape {tuple(weight.shape)} across {tp_size} TP ranks; "
            "only row/column TP sharding is supported"
        )
    if weight.shape[dim] % (tp_size * BLOCK_SIZE) != 0:
        raise ValueError(
            f"W8A16: {fqn} shards dim {dim} (size {weight.shape[dim]}) across {tp_size} TP ranks, which splits "
            f"{BLOCK_SIZE}-element FP8 scale blocks (need a multiple of {tp_size * BLOCK_SIZE})"
        )
    tp_rank = mesh.get_local_rank(tp_axis)
    return scale.chunk(tp_size, dim=dim)[tp_rank].contiguous()


def _compute_device(weight: torch.Tensor) -> torch.device:
    # under FSDP's CPU offload the sharded weights rest on the host and are gathered onto the accelerator
    if weight.device.type == "cpu" and torch.accelerator.is_available():
        return current_platform.current_device()
    return weight.device


def _require_every_fp8_weight_is_w8a16(model: nn.Module, sd_adapter, weight_map: dict[str, str]) -> None:
    """A checkpoint weight with scales that some other module loaded would be used without them."""
    w8a16_keys = {f"{fqn}.weight" for fqn, module in model.named_modules() if isinstance(module, _W8A16Mixin)}
    for key, param in model.named_parameters():
        if key in w8a16_keys or is_adapter_key(key) or not key.endswith(".weight") or param.dim() < 2:
            continue
        probe = torch.empty(tuple(param.shape), device="meta")
        unscaled = [name for name in sd_adapter.to_hf({key: probe}) if name + FP8_SCALE_SUFFIX in weight_map]
        if unscaled:
            raise ValueError(
                f"W8A16: {key} loads the FP8 checkpoint weights {unscaled[:3]} but is not a W8A16 projection, so "
                "their block scales would be dropped"
            )


@torch.no_grad()
def load_scales(model_parts: list[nn.Module], sd_adapter, hf_assets_path: str) -> None:
    """Read every W8A16 projection's ``weight_scale_inv`` from the checkpoint. Call after the weights are loaded."""
    projections = [
        (fqn, module)
        for model in model_parts
        for fqn, module in model.named_modules()
        if isinstance(module, _W8A16Mixin)
    ]
    if not projections:
        return
    weight_map = get_checkpoint_weight_map(hf_assets_path)
    files: dict[str, object] = {}

    def read(name: str) -> torch.Tensor:
        filename = weight_map[name]
        if filename not in files:
            files[filename] = safe_open(os.path.join(hf_assets_path, filename), framework="pt")
        return files[filename].get_tensor(name).float()  # type: ignore[attr-defined]

    for model in model_parts:
        _require_every_fp8_weight_is_w8a16(model, sd_adapter, weight_map)
    for fqn, module in projections:
        weight = module.weight
        scale = _logical_scale(sd_adapter, fqn, projection_weight_shape(module), read)
        if isinstance(module, GroupedLinear):
            _require_whole_experts_per_rank(fqn, weight)
            scale = scale[_local_experts(sd_adapter, fqn, weight)]
        else:
            scale = _slice_tp_scale(fqn, weight, scale)
        module.weight_scale_inv = scale.to(_compute_device(weight))
