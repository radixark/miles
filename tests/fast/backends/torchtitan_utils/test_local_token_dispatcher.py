"""Unit tests for PermuteLocalTokenDispatcher (EP=1 MoE 1D-gather dispatcher)."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from miles.platforms import Platform


def _has_module_spec(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _load_isolated_module(module_alias: str, rel_path: str):
    path = Path(__file__).resolve().parents[4] / rel_path
    spec = importlib.util.spec_from_file_location(module_alias, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _import_dispatcher(monkeypatch):
    """Import local_token_dispatcher with isolated stubs when torchtitan is absent in CPU CI."""
    if _has_module_spec("torchtitan.models.common.moe.token_dispatcher"):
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
    # Load outside sys.modules (matching conftest.py) so stub-backed classes never leak past monkeypatch teardown.
    return _load_isolated_module(
        "_test_local_token_dispatcher",
        "miles/backends/torchtitan_utils/local_token_dispatcher.py",
    )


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
    if _has_module_spec("torch_tpu"):
        tpu_mod = importlib.import_module("miles.platforms.tpu")
    else:
        monkeypatch.setitem(sys.modules, "torch_tpu", types.ModuleType("torch_tpu"))
        tpu_mod = _load_isolated_module("_test_tpu_platform", "miles/platforms/tpu.py")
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


class _ForbidHiddenStateScatter(TorchDispatchMode):
    """Inspect ATen, including autograd kernels. The 1D router-score backward may still use index_add_."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        aten = torch.ops.aten
        if (
            func.overloadpacket
            in (
                aten.scatter_add,
                aten.scatter_add_,
                aten.index_add,
                aten.index_add_,
                aten.index_put,
                aten.index_put_,
                aten.gather,
            )
            and args[0].ndim >= 2
        ):
            raise AssertionError(f"Unexpected hidden-state op {func} on {tuple(args[0].shape)}")
        return func(*args, **(kwargs or {}))


def test_hidden_state_guard_detects_native_index_select_backward():
    # Plain index_select looks cheap in forward but scatters a [T*K, D] gradient back into [T, D].
    x = torch.ones(2, 4, requires_grad=True)
    loss = x.index_select(0, torch.tensor([0, 0, 1, 1])).sum()
    with pytest.raises(AssertionError, match="Unexpected hidden-state op"), _ForbidHiddenStateScatter():
        loss.backward()


def test_bf16_preserves_dtype_without_hidden_state_scatter_or_gather(monkeypatch):
    mod = _import_dispatcher(monkeypatch)
    num_tokens, dim, num_experts, top_k = 8, 32, 4, 2
    x = torch.randn(num_tokens, dim, dtype=torch.bfloat16, requires_grad=True)
    scores = torch.rand(num_tokens, top_k, dtype=torch.float32, requires_grad=True)
    ids = torch.randint(0, num_experts, (num_tokens, top_k))
    counts = torch.bincount(ids.view(-1), minlength=num_experts)
    disp = mod.PermuteLocalTokenDispatcher(
        mod.PermuteLocalTokenDispatcher.Config(num_experts=num_experts, top_k=top_k)
    )

    with _ForbidHiddenStateScatter():
        routed, _, meta = disp.dispatch(x, scores, ids, counts)
        out = disp.combine(routed * 0.5, meta, x)
        out.sum().backward()

    assert out.dtype == torch.bfloat16
    assert x.grad is not None and x.grad.dtype == torch.bfloat16
    assert scores.grad is not None and scores.grad.dtype == torch.float32


def test_bf16_topk8_parity_against_fp32_accumulation(monkeypatch):
    mod = _import_dispatcher(monkeypatch)
    gen = torch.Generator().manual_seed(42)
    num_tokens, dim, num_experts, top_k = 10, 32, 16, 8
    x = torch.randn(num_tokens, dim, generator=gen, dtype=torch.bfloat16)
    scores = torch.rand(num_tokens, top_k, generator=gen, dtype=torch.float32)
    ids = torch.rand(num_tokens, num_experts, generator=gen).argsort(dim=-1)[:, :top_k].contiguous()
    counts = torch.bincount(ids.view(-1), minlength=num_experts)
    expert_scale = torch.randn(num_experts, 1, generator=gen, dtype=torch.bfloat16)
    grad_out = torch.randn(num_tokens, dim, generator=gen, dtype=torch.bfloat16)

    disp = mod.PermuteLocalTokenDispatcher(
        mod.PermuteLocalTokenDispatcher.Config(num_experts=num_experts, top_k=top_k)
    )
    x_d = x.clone().requires_grad_(True)
    s_d = scores.clone().requires_grad_(True)
    routed, _, meta = disp.dispatch(x_d, s_d, ids, counts)
    expert_out = torch.empty_like(routed)
    offset = 0
    for expert_id, count in enumerate(counts.tolist()):
        if count:
            expert_out[offset : offset + count] = routed[offset : offset + count] * expert_scale[expert_id]
            offset += count
    out = disp.combine(expert_out, meta, x_d)
    gx, gs = torch.autograd.grad((out.float() * grad_out.float()).sum(), (x_d, s_d))

    x_r = x.clone().requires_grad_(True)
    s_r = scores.clone().requires_grad_(True)
    ref_terms = (x_r[:, None, :] * expert_scale[ids]).float() * s_r[..., None]
    ref_out = ref_terms.to(torch.bfloat16).sum(dim=1, dtype=torch.float32).to(torch.bfloat16)
    ref_gx, ref_gs = torch.autograd.grad((ref_out.float() * grad_out.float()).sum(), (x_r, s_r))

    torch.testing.assert_close(out, ref_out, atol=0, rtol=0)
    torch.testing.assert_close(gx, ref_gx, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(gs, ref_gs, atol=2e-2, rtol=2e-2)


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
