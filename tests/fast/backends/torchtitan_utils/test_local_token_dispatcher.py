"""Unit tests for PermuteLocalTokenDispatcher (EP=1 MoE 1D-gather dispatcher)."""

from __future__ import annotations

import importlib
import sys
import types
from dataclasses import dataclass
from unittest.mock import patch

import pytest
import torch

from miles.platforms import Platform


def _import_dispatcher(monkeypatch):
    """Import local_token_dispatcher with minimal stubs when torchtitan is absent in CPU CI."""
    if "torchtitan" in sys.modules and importlib.util.find_spec("torchtitan.models.common.moe.token_dispatcher"):
        return importlib.import_module("miles.backends.torchtitan_utils.local_token_dispatcher")

    spmd = types.ModuleType("spmd_types")
    spmd.P = "P"
    spmd.V = "V"
    spmd.is_type_checking = lambda: False
    spmd.mutate_type = lambda *args, **kwargs: None

    remat = types.ModuleType("torch_remat")
    remat.recompute_needs_tensor = lambda tensor: None

    td = types.ModuleType("torchtitan.models.common.moe.token_dispatcher")

    @dataclass(frozen=True, kw_only=True)
    class LocalDispatchMetadata:
        token_indices_experts_sorted_N: torch.Tensor
        topk_scores_experts_sorted_N: torch.Tensor

    class LocalTokenDispatcher:
        @dataclass(kw_only=True, slots=True)
        class Config:
            num_experts: int
            top_k: int

            def build(self):
                return self._owner(self)

        def __init_subclass__(cls, **kwargs):
            super().__init_subclass__(**kwargs)
            if "Config" in cls.__dict__:
                cls.Config._owner = cls

        def __init__(self, config: Config):
            self.num_experts = config.num_experts
            self.top_k = config.top_k

    LocalTokenDispatcher.Config._owner = LocalTokenDispatcher

    td.LocalDispatchMetadata = LocalDispatchMetadata
    td.LocalTokenDispatcher = LocalTokenDispatcher

    for name in (
        "torchtitan",
        "torchtitan.models",
        "torchtitan.models.common",
        "torchtitan.models.common.moe",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "torchtitan.models.common.moe.token_dispatcher", td)
    monkeypatch.setitem(sys.modules, "spmd_types", spmd)
    monkeypatch.setitem(sys.modules, "torch_remat", remat)
    sys.modules.pop("miles.backends.torchtitan_utils.local_token_dispatcher", None)
    return importlib.import_module("miles.backends.torchtitan_utils.local_token_dispatcher")


def _reference_moe(x_td, scores_tk, ids_tk, weight_edd):
    num_tokens, top_k = ids_tk.shape
    rows = []
    for t in range(num_tokens):
        acc = torch.zeros(x_td.shape[1], dtype=x_td.dtype)
        for k in range(top_k):
            acc = acc + scores_tk[t, k] * (x_td[t] @ weight_edd[ids_tk[t, k]])
        rows.append(acc)
    return torch.stack(rows)


def test_config_owns_subclass(monkeypatch):
    mod = _import_dispatcher(monkeypatch)
    base_cls = sys.modules["torchtitan.models.common.moe.token_dispatcher"].LocalTokenDispatcher
    assert mod.PermuteLocalTokenDispatcher.Config is not base_cls.Config
    assert issubclass(mod.PermuteLocalTokenDispatcher.Config, base_cls.Config)
    assert isinstance(
        mod.PermuteLocalTokenDispatcher.Config(num_experts=4, top_k=2).build(),
        mod.PermuteLocalTokenDispatcher,
    )


def test_platform_flag_defaults(monkeypatch):
    assert Platform.permute_local_moe_dispatcher is False
    if importlib.util.find_spec("torch_tpu") is None:
        monkeypatch.setitem(sys.modules, "torch_tpu", types.ModuleType("torch_tpu"))
        monkeypatch.delitem(sys.modules, "miles.platforms.tpu", raising=False)
    tpu_mod = importlib.import_module("miles.platforms.tpu")
    assert tpu_mod.TpuPlatform.permute_local_moe_dispatcher is True


@pytest.mark.parametrize("skewed", [False, True])
@pytest.mark.parametrize("top_k", [1, 2, 4])
def test_forward_and_backward_parity_float64(monkeypatch, skewed, top_k):
    mod = _import_dispatcher(monkeypatch)
    gen = torch.Generator().manual_seed(17 + top_k + int(skewed))
    num_tokens, dim, num_experts = 12, 16, 6
    x = torch.randn(num_tokens, dim, generator=gen, dtype=torch.float64, requires_grad=True)
    scores = torch.rand(num_tokens, top_k, generator=gen, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(num_experts, dim, dim, generator=gen, dtype=torch.float64, requires_grad=True)
    grad_out = torch.randn(num_tokens, dim, generator=gen, dtype=torch.float64)
    if skewed:
        ids = torch.zeros((num_tokens, top_k), dtype=torch.long)
    else:
        ids = torch.randint(0, num_experts, (num_tokens, top_k), generator=gen)
    counts = torch.bincount(ids.view(-1), minlength=num_experts)

    ref_out = _reference_moe(x, scores, ids, weight)
    ref_gx, ref_gs, ref_gw = torch.autograd.grad((ref_out * grad_out).sum(), (x, scores, weight))

    disp = mod.PermuteLocalTokenDispatcher(
        mod.PermuteLocalTokenDispatcher.Config(num_experts=num_experts, top_k=top_k)
    )
    x2 = x.detach().clone().requires_grad_(True)
    s2 = scores.detach().clone().requires_grad_(True)
    w2 = weight.detach().clone().requires_grad_(True)
    routed, out_counts, meta = disp.dispatch(x2, s2, ids, counts)
    assert out_counts is counts
    assert meta.token_indices_experts_sorted_N.dtype == torch.int32
    assert meta.inv_order_N.dtype == torch.int32

    expert_out = torch.empty_like(routed)
    offset = 0
    for expert_id, count in enumerate(counts.tolist()):
        if count:
            expert_out[offset : offset + count] = routed[offset : offset + count] @ w2[expert_id]
            offset += count
    out = disp.combine(expert_out, meta, x2)
    gx, gs, gw = torch.autograd.grad((out * grad_out).sum(), (x2, s2, w2))

    torch.testing.assert_close(out, ref_out, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(gx, ref_gx, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(gs, ref_gs, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(gw, ref_gw, atol=1e-12, rtol=1e-12)


def test_bf16_preserves_dtype_and_uses_no_scatter_add(monkeypatch):
    mod = _import_dispatcher(monkeypatch)
    num_tokens, dim, num_experts, top_k = 8, 32, 4, 2
    x = torch.randn(num_tokens, dim, dtype=torch.bfloat16, requires_grad=True)
    scores = torch.rand(num_tokens, top_k, dtype=torch.float32, requires_grad=True)
    ids = torch.randint(0, num_experts, (num_tokens, top_k))
    counts = torch.bincount(ids.view(-1), minlength=num_experts)
    disp = mod.PermuteLocalTokenDispatcher(
        mod.PermuteLocalTokenDispatcher.Config(num_experts=num_experts, top_k=top_k)
    )

    def _forbid(*_args, **_kwargs):
        raise AssertionError("scatter_add / index_add / gather must not be called")

    with (
        patch.object(torch.Tensor, "scatter_add_", _forbid),
        patch.object(torch.Tensor, "index_add_", _forbid),
        patch.object(torch, "gather", _forbid),
    ):
        routed, _, meta = disp.dispatch(x, scores, ids, counts)
        out = disp.combine(routed * 0.5, meta, x)
        out.sum().backward()

    assert out.dtype == torch.bfloat16
    assert x.grad is not None and x.grad.dtype == torch.bfloat16
    assert scores.grad is not None and scores.grad.dtype == torch.float32


def test_empty_tokens(monkeypatch):
    mod = _import_dispatcher(monkeypatch)
    disp = mod.PermuteLocalTokenDispatcher(mod.PermuteLocalTokenDispatcher.Config(num_experts=4, top_k=2))
    x = torch.empty((0, 8), dtype=torch.bfloat16, requires_grad=True)
    scores = torch.empty((0, 2), dtype=torch.float32, requires_grad=True)
    ids = torch.empty((0, 2), dtype=torch.int64)
    counts = torch.zeros(4, dtype=torch.int64)
    routed, _, meta = disp.dispatch(x, scores, ids, counts)
    out = disp.combine(routed, meta, x)
    assert routed.shape == (0, 8)
    assert out.shape == (0, 8)
    out.sum().backward()
    assert x.grad is not None and x.grad.shape == (0, 8)
