"""Megatron-facing adapter for fused NVFP4 fake QAT."""

from __future__ import annotations

import contextvars
import importlib
import os
import sys
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch

NVFP4_FAKE_QAT_FLAG = "OPEN_TRAINING_NVFP4_FAKE_QAT_FLAG"
_QDQ_MODULE_NAME = "miles.kernels.quant.nvfp4_qdq"


@dataclass(slots=True)
class _CachedAmaxEntry:
    weight_ref: weakref.ReferenceType[torch.Tensor]
    data_ptr: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    version: int
    amax: torch.Tensor


@dataclass(slots=True)
class _CachedBatchPlan:
    checks: tuple[tuple[weakref.ReferenceType[torch.Tensor], int, int], ...]
    shape: torch.Size
    dtype: torch.dtype
    device_index: int
    plan: Any


@dataclass(slots=True)
class _AmaxCacheState:
    enabled: bool | None = None
    qdq_mod: Any = None
    qdq_config: Any = None
    fake_qdq_from_plan: Any = None
    build_batch_plan: Any = None
    fake_qdq_list: Any = None
    fake_qdq: Any = None
    compute_amaxes: Any = None
    entries: dict[int, _CachedAmaxEntry] = field(default_factory=dict)
    plans: dict[tuple[int, ...], _CachedBatchPlan] = field(default_factory=dict)


_AMAX_CACHE_VAR: contextvars.ContextVar[_AmaxCacheState | None] = contextvars.ContextVar(
    "miles_nvfp4_fake_qat_amax_cache",
    default=None,
)


def _bind_qdq_module(state: _AmaxCacheState | None) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    """Resolve ``miles.kernels.quant.nvfp4_qdq`` lazily while honoring ``sys.modules`` overrides."""
    qdq_mod = sys.modules.get(_QDQ_MODULE_NAME)
    if qdq_mod is None:
        qdq_mod = importlib.import_module(_QDQ_MODULE_NAME)

    if state is not None and state.qdq_mod is qdq_mod:
        return (
            qdq_mod,
            state.qdq_config,
            state.fake_qdq_from_plan,
            state.build_batch_plan,
            state.fake_qdq_list,
            state.fake_qdq,
            state.compute_amaxes,
        )

    qdq_config = (
        state.qdq_config
        if (state is not None and state.qdq_config is not None)
        else qdq_mod.current_nvfp4_qdq_config()
    )
    try:
        fake_qdq_from_plan = qdq_mod._fake_nvfp4_quantization_ste_from_plan
        build_batch_plan = qdq_mod._try_build_batch_plan
    except AttributeError:
        fake_qdq_from_plan = None
        build_batch_plan = None
    try:
        fake_qdq_list = qdq_mod.fake_nvfp4_quantization_ste_list
    except AttributeError:
        fake_qdq_list = None
    fake_qdq = qdq_mod.fake_nvfp4_quantization_ste
    try:
        compute_amaxes = qdq_mod.compute_nvfp4_amaxes
    except AttributeError:
        compute_amaxes = None

    if state is not None:
        state.qdq_mod = qdq_mod
        state.qdq_config = qdq_config
        state.fake_qdq_from_plan = fake_qdq_from_plan
        state.build_batch_plan = build_batch_plan
        state.fake_qdq_list = fake_qdq_list
        state.fake_qdq = fake_qdq
        state.compute_amaxes = compute_amaxes

    return (
        qdq_mod,
        qdq_config,
        fake_qdq_from_plan,
        build_batch_plan,
        fake_qdq_list,
        fake_qdq,
        compute_amaxes,
    )


def _plan_matches(weight_tensors: list[torch.Tensor], cached: _CachedBatchPlan) -> bool:
    shape = cached.shape
    dtype = cached.dtype
    device_index = cached.device_index
    for weight, (ref, ptr, version) in zip(weight_tensors, cached.checks, strict=True):
        if (
            ref() is not weight
            or weight._version != version
            or weight.data_ptr() != ptr
            or weight.shape != shape
            or weight.dtype is not dtype
            or not weight.is_cuda
            or weight.get_device() != device_index
            or not weight.is_contiguous()
        ):
            return False
    return True


@contextmanager
def nvfp4_fake_qat_amax_cache() -> Iterator[None]:
    """Reuse per-expert FP32 weight amaxes and batch plans across immutable-weight forwards.

    Weights do not change across microbatches or activation-recomputation
    forwards inside a single forward-only or forward-backward pass. Caching the
    4-byte scalar FP32 ``amax`` per expert weight and the homogeneous device
    pointer metadata avoids re-reading every expert matrix from HBM and avoids
    repeated per-expert kernel launches and H2D metadata copies, while keeping
    full non-mutating STE semantics.

    Cache entries hold only weak references to weight tensors and verify
    ``(identity, data_ptr, shape, dtype, device, _version)`` on lookup so
    in-place mutations or address reuse always invalidate safely. All entries
    are cleared unconditionally on exit before any optimizer step or weight
    switch. Nested invocations share the enclosing pass cache.
    """
    if _AMAX_CACHE_VAR.get() is not None:
        yield
        return

    state = _AmaxCacheState()
    token = _AMAX_CACHE_VAR.set(state)
    try:
        yield
    finally:
        state.entries.clear()
        state.plans.clear()
        _AMAX_CACHE_VAR.reset(token)


def maybe_fake_quantize_nvfp4_weight_tensors(
    weight_tensors: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Apply env-gated fused NVFP4 fake QAT to discrete TE grouped-linear weights."""
    state = _AMAX_CACHE_VAR.get()
    if state is not None and state.enabled is not None:
        if not state.enabled:
            return weight_tensors
    else:
        enabled = os.getenv(NVFP4_FAKE_QAT_FLAG, "0") == "1"
        if state is not None:
            state.enabled = enabled
        if not enabled:
            return weight_tensors

    if not weight_tensors:
        return weight_tensors

    # Keep CuTe DSL optional for every process that does not enable this path.
    (
        _,
        qdq_config,
        fake_qdq_from_plan,
        build_batch_plan,
        fake_qdq_list,
        fake_qdq,
        compute_amaxes,
    ) = _bind_qdq_module(state)

    if compute_amaxes is None:
        return [fake_qdq(weight, qdq_config) for weight in weight_tensors]

    if state is None:
        if fake_qdq_list is not None:
            return fake_qdq_list(weight_tensors, qdq_config)
        amaxes = compute_amaxes(weight_tensors)
        return [fake_qdq(weight, qdq_config, amax=amax) for weight, amax in zip(weight_tensors, amaxes, strict=True)]

    num_weights = len(weight_tensors)
    group_key: tuple[int, ...] | None = None
    if fake_qdq_from_plan is not None and num_weights >= 2:
        group_key = tuple(map(id, weight_tensors))
        cached_group = state.plans.get(group_key)
        if cached_group is not None:
            if _plan_matches(weight_tensors, cached_group):
                return fake_qdq_from_plan(weight_tensors, qdq_config, cached_group.plan, is_cache_hit=True)
            state.plans.pop(group_key, None)

    amaxes: list[torch.Tensor | None] = [None] * num_weights
    resolved_entries: list[_CachedAmaxEntry | None] = [None] * num_weights
    missing_indices: list[int] = []
    missing_weights: list[torch.Tensor] = []
    entries = state.entries
    all_cacheable = True
    for idx, weight in enumerate(weight_tensors):
        if weight.is_inference():
            all_cacheable = False
            missing_indices.append(idx)
            missing_weights.append(weight)
            continue
        entry = entries.get(id(weight))
        if (
            entry is not None
            and entry.weight_ref() is weight
            and entry.data_ptr == weight.data_ptr()
            and entry.shape == weight.shape
            and entry.dtype is weight.dtype
            and entry.device == weight.device
            and entry.version == weight._version
        ):
            amaxes[idx] = entry.amax
            resolved_entries[idx] = entry
        else:
            missing_indices.append(idx)
            missing_weights.append(weight)

    if missing_weights:
        computed = compute_amaxes(missing_weights)
        for idx, weight, amax in zip(missing_indices, missing_weights, computed, strict=True):
            amaxes[idx] = amax
            if not weight.is_inference():
                entry = _CachedAmaxEntry(
                    weight_ref=weakref.ref(weight),
                    data_ptr=weight.data_ptr(),
                    shape=tuple(weight.shape),
                    dtype=weight.dtype,
                    device=weight.device,
                    version=weight._version,
                    amax=amax,
                )
                entries[id(weight)] = entry
                resolved_entries[idx] = entry

    if all_cacheable and fake_qdq_from_plan is not None and build_batch_plan is not None and group_key is not None:
        plan = build_batch_plan(weight_tensors, amaxes, build_meta_dev=False)
        if plan is not None:
            checks = tuple(
                (entry.weight_ref, entry.data_ptr, entry.version) for entry in resolved_entries if entry is not None
            )
            state.plans[group_key] = _CachedBatchPlan(
                checks=checks,
                shape=weight_tensors[0].shape,
                dtype=plan.dtype,
                device_index=plan.device_index,
                plan=plan,
            )
            return fake_qdq_from_plan(weight_tensors, qdq_config, plan, is_cache_hit=False)

    if fake_qdq_list is not None:
        return fake_qdq_list(weight_tensors, qdq_config, amaxes=amaxes)

    return [fake_qdq(weight, qdq_config, amax=amax) for weight, amax in zip(weight_tensors, amaxes, strict=True)]


__all__ = [
    "NVFP4_FAKE_QAT_FLAG",
    "maybe_fake_quantize_nvfp4_weight_tensors",
    "nvfp4_fake_qat_amax_cache",
]
