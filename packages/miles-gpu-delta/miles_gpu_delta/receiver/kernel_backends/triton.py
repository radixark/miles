"""Triton unquantized BF16 routed-expert layout as views of live consumer bytes (CUDA receiver only).

Mirrors SGLang's ``UnquantizedFusedMoEMethod`` when served on the Triton MoE runner
(``--moe-runner-backend triton`` with ``--moe-a2a-backend none``), including both plain
gate/up halves and SGLang's fused-SwiGLU row interleave (``w13_swiglu_interleaved``).
Admitted runner values are listed only in ``kernel_backends/__init__.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from miles_gpu_delta.receiver.byte_views import DestinationSegment, _byte_view, _check_served, _DtypeMismatch


def identify_layout(layer) -> TritonUnquantizedLayout:
    """Identify an existing Triton unquantized BF16 expert layer; reject all other methods."""
    method = layer.quant_method
    name = type(method).__name__
    if name != "UnquantizedFusedMoEMethod":
        raise ValueError(f"unsupported Triton expert quantization: {name}; only UnquantizedFusedMoEMethod is admitted")
    if (
        method.use_flashinfer_trtllm_moe
        or method.use_flashinfer_cutlass
        or method.use_deep_gemm
        or method._aiter_runner is not None
    ):
        raise ValueError("Triton expert layout does not match non-Triton or AITER-shuffled expert storage")
    if method.with_bias:
        raise ValueError("GPU delta does not admit biased Triton routed experts")
    gated = bool(layer.moe_runner_config.is_gated)
    interleaved = bool(method.w13_swiglu_interleaved)
    if interleaved and not gated:
        raise ValueError("non-gated Triton experts cannot use interleaved SwiGLU rows")
    return TritonUnquantizedLayout(
        format="bf16",
        gated=gated,
        interleaved=interleaved,
        up_first=bool(method.load_up_proj_weight_first),
    )


def _stem(projection: str) -> str:
    if projection == "down":
        return "w2"
    elif projection in {"gate", "up"}:
        return "w13"
    else:
        raise ValueError(f"unsupported Triton expert projection: {projection}")


@dataclass(frozen=True)
class TritonUnquantizedLayout:
    """The ExpertLayout (kernel_backends/base.py) of one BF16 routed-expert layer on the Triton runner."""

    format: str
    gated: bool
    interleaved: bool = False
    up_first: bool = False

    def _w13_half(self, projection: str) -> int:
        return int((projection == "up") != self.up_first)

    def expert_slices(self, layer, projection, suffix, shape):
        """Canonical projection owned by the ordinary expert loader's TP rank."""
        slices = [[0, extent] for extent in shape]
        if layer.moe_tp_size != 1:
            if projection == "down":
                axis = 1
            elif projection in {"gate", "up"}:
                axis = 0
            else:
                raise ValueError(f"unsupported Triton expert projection: {projection}")
            extent = shape[axis]
            if layer.use_padded_loading:
                width = layer.intermediate_size_per_partition
            else:
                width, remainder = divmod(extent, layer.moe_tp_size)
                if remainder:
                    raise ValueError("canonical expert extent must divide its TP group")
            start = min(layer.moe_tp_rank * width, extent)
            slices[axis] = [start, min(start + width, extent)]
        return slices

    def expert_scale_target(self, layer, local_expert, projection, canonical_shape):
        raise ValueError("Triton unquantized BF16 expert layout has no block-128 scales")

    def expert_destinations(self, layer, local_expert, projection, suffix, canonical_shape, canonical_dtype):
        """Return one affine byte-view segment covering the local canonical BF16 projection."""
        if suffix != "weight":
            raise ValueError(f"unsupported Triton expert suffix: {suffix}")
        stem = _stem(projection)
        weight = layer.w2_weight[local_expert] if stem == "w2" else layer.w13_weight[local_expert]
        _check_served(weight, (torch.bfloat16,), "bf16 weight")
        if canonical_dtype != "BF16":
            raise _DtypeMismatch(
                f"checkpoint={canonical_dtype}; bf16 weights require canonical BF16, served={weight.dtype}"
            )
        if weight.ndim != 2 or not weight.is_contiguous():
            raise ValueError("unexpected noncontiguous Triton expert weight storage")
        rows, cols = canonical_shape
        physical_rows, physical_cols = weight.shape
        if cols > physical_cols:
            raise ValueError("canonical weight exceeds Triton column storage")
        if projection == "down" or not self.gated:
            if rows > physical_rows:
                raise ValueError("canonical projection exceeds Triton row storage")
            view = weight[:rows, :cols]
        else:
            if physical_rows % 2:
                raise ValueError("invalid Triton gate/up row geometry")
            half_rows = physical_rows // 2
            if rows > half_rows:
                raise ValueError("canonical projection exceeds Triton row storage")
            half = self._w13_half(projection)
            if self.interleaved:
                # _maybe_interleave_w13_for_fused_swiglu places half 0 on even rows and half 1 on odd rows.
                view = weight[half : half + 2 * rows : 2, :cols]
            else:
                start = half * half_rows
                view = weight[start : start + rows, :cols]
        return (DestinationSegment(((0, rows), (0, cols)), (_byte_view(view),)),)

    def consumer_objects(self, layer):
        """Pin the Triton MoE method, runner, interleave flag and weight parameters."""
        method = layer.quant_method
        return (
            method,
            method.runner,
            method._aiter_runner,
            method.w13_swiglu_interleaved,
            method.with_bias,
            layer.moe_runner_config,
            layer.moe_runner_config.is_gated,
            layer.w13_weight,
            layer.w2_weight,
        )

    def expert_derived_updates(self, layer):
        return ()
