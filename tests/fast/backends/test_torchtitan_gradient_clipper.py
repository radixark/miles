"""Unit tests for miles.backends.torchtitan_utils.gradient_clipper."""

from __future__ import annotations

import math
import socket
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tests.ci.ci_register import register_cpu_ci
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard, distribute_tensor
from torch.distributed.tensor.placement_types import _StridedShard

from miles.backends.torchtitan_utils.gradient_clipper import _CpuClipPool, clip_grad_norm_

register_cpu_ci(est_time=25, suite="stage-a-cpu", labels=[])


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _reference_torchtitan_clip_grad_norm_(
    parameters: list[torch.Tensor],
    max_norm: float,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
    pp_mesh: DeviceMesh | None = None,
) -> torch.Tensor:
    """Exact mirror of ``torchtitan.distributed.utils.clip_grad_norm_`` for CPU CI parity checks."""
    params_by_mesh: dict[DeviceMesh | None, list[torch.Tensor]] = defaultdict(list)
    for param in parameters:
        if param.grad is not None:
            mesh = param.grad.device_mesh if isinstance(param.grad, DTensor) else None
            params_by_mesh[mesh].append(param)

    norms = []
    for mesh_params in params_by_mesh.values() or [[]]:
        norm = torch.nn.utils.get_total_norm(
            [p.grad for p in mesh_params if p.grad is not None],
            norm_type,
            error_if_nonfinite,
            foreach=True,
        )
        if isinstance(norm, DTensor):
            norm = norm.full_tensor()
        norms.append(norm)

    if len(norms) == 1:
        total_norm = norms[0]
    elif math.isinf(norm_type):
        total_norm = torch.stack(norms).amax()
    else:
        total_norm = sum(n**norm_type for n in norms) ** (1.0 / norm_type)

    if pp_mesh is not None:
        if math.isinf(norm_type):
            dist.all_reduce(total_norm, op=dist.ReduceOp.MAX, group=pp_mesh.get_group())
        else:
            total_norm = total_norm**norm_type
            dist.all_reduce(total_norm, op=dist.ReduceOp.SUM, group=pp_mesh.get_group())
            total_norm = total_norm ** (1.0 / norm_type)

    for mesh_params in params_by_mesh.values():
        torch.nn.utils.clip_grads_with_norm_(mesh_params, max_norm, total_norm, foreach=True)
    return total_norm


def _clone_params(params: list[torch.nn.Parameter]) -> list[torch.nn.Parameter]:
    clones = []
    for p in params:
        cp = torch.nn.Parameter(p.detach().clone())
        if p.grad is not None:
            if isinstance(p.grad, DTensor):
                cp.grad = DTensor(p.grad._local_tensor.clone(), p.grad._spec, requires_grad=False)
            else:
                cp.grad = p.grad.clone()
        clones.append(cp)
    return clones


def _assert_parity(
    actual_norm: torch.Tensor,
    expected_norm: torch.Tensor,
    actual_params: list[torch.nn.Parameter],
    expected_params: list[torch.nn.Parameter],
    *,
    rtol: float = 1e-6,
    atol: float = 1e-6,
) -> None:
    assert not isinstance(actual_norm, DTensor)
    assert actual_norm.ndim == 0
    torch.testing.assert_close(actual_norm.float(), expected_norm.float(), rtol=rtol, atol=atol)
    for actual_p, expected_p in zip(actual_params, expected_params, strict=True):
        if expected_p.grad is None:
            assert actual_p.grad is None
            continue
        ag = actual_p.grad._local_tensor if isinstance(actual_p.grad, DTensor) else actual_p.grad
        eg = expected_p.grad._local_tensor if isinstance(expected_p.grad, DTensor) else expected_p.grad
        torch.testing.assert_close(ag, eg, rtol=rtol, atol=atol)


@pytest.mark.parametrize("max_norm", [0.0, 0.5, 1e6])
@pytest.mark.parametrize("norm_type", [2.0, 1.0, float("inf"), 0.0])
def test_plain_tensors_parity_including_mixed_dtypes_and_non_contiguous(max_norm: float, norm_type: float) -> None:
    torch.manual_seed(7)
    p0 = torch.nn.Parameter(torch.randn(128, 64, dtype=torch.float32))
    p1 = torch.nn.Parameter(torch.randn(64, 32, dtype=torch.bfloat16))
    p2 = torch.nn.Parameter(torch.randn(32, 16, dtype=torch.float32))
    p3 = torch.nn.Parameter(torch.empty(0, dtype=torch.float32))
    p4 = torch.nn.Parameter(torch.randn(8, dtype=torch.float32))  # grad stays None

    p0.grad = torch.randn_like(p0)
    p1.grad = torch.randn_like(p1)
    p2.grad = torch.randn(16, 32, dtype=torch.float32).t()  # non-contiguous
    if not math.isinf(norm_type):
        p3.grad = torch.empty(0, dtype=torch.float32)

    params_a = [p0, p1, p2, p3, p4]
    params_b = _clone_params(params_a)

    pool = _CpuClipPool(max_workers=2)
    try:
        actual = clip_grad_norm_(params_a, max_norm=max_norm, norm_type=norm_type, cpu_pool=pool)
    finally:
        pool.close()
    expected = torch.nn.utils.clip_grad_norm_(params_b, max_norm=max_norm, norm_type=norm_type, foreach=True)

    # bf16 rounding on clip scaling has ~1e-2 ULP; fp32 grads and total norm match tightly
    rtol = 2e-2 if any(p.dtype == torch.bfloat16 for p in params_a) else 1e-6
    torch.testing.assert_close(actual.float(), expected.float(), rtol=1e-4, atol=1e-5)
    for pa, pb in zip(params_a, params_b, strict=True):
        if pb.grad is None:
            assert pa.grad is None
        else:
            tol = rtol if pa.dtype == torch.bfloat16 else 1e-5
            torch.testing.assert_close(pa.grad, pb.grad, rtol=tol, atol=1e-5)


def test_empty_gradients_returns_zero_norm() -> None:
    p = torch.nn.Parameter(torch.randn(16))
    assert p.grad is None
    norm = clip_grad_norm_([p], max_norm=1.0)
    assert norm.ndim == 0 and norm.item() == 0.0
    norm_empty = clip_grad_norm_([], max_norm=1.0)
    assert norm_empty.ndim == 0 and norm_empty.item() == 0.0


def test_large_cpu_tensor_matches_float64_and_avoids_fp32_absorption() -> None:
    """2D rowwise reduction + float64 accumulation avoids fp32 summation drift on large expert tensors."""
    torch.manual_seed(0)
    pattern = torch.randn(1_000_000, dtype=torch.float32) * 0.01
    big = torch.empty(16_777_216, dtype=torch.float32)
    for start in range(0, big.numel(), len(pattern)):
        end = min(start + len(pattern), big.numel())
        big[start:end].copy_(pattern[: end - start])

    ref_f64 = math.sqrt(float(big.double().square().sum().item()))
    param = torch.nn.Parameter(torch.empty_like(big))
    param.grad = big

    pool = _CpuClipPool(max_workers=4)
    try:
        actual = clip_grad_norm_([param], max_norm=1e9, norm_type=2.0, cpu_pool=pool)
    finally:
        pool.close()

    rel_err = abs(float(actual.item()) - ref_f64) / ref_f64
    assert rel_err < 1e-6, f"relative error vs float64 too high: {rel_err:.2e}"


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_gradients_preserved_and_error_flag_respected(bad_val: float) -> None:
    p1 = torch.nn.Parameter(torch.randn(16))
    p1.grad = torch.ones(16)
    p1.grad[3] = bad_val
    p2 = _clone_params([p1])

    actual = clip_grad_norm_([p1], max_norm=1.0, error_if_nonfinite=False)
    expected = torch.nn.utils.clip_grad_norm_(p2, max_norm=1.0, error_if_nonfinite=False)

    assert not torch.isfinite(actual)
    assert torch.isnan(actual) == torch.isnan(expected)
    assert torch.isinf(actual) == torch.isinf(expected)
    # Gradients after non-finite clip match PyTorch (0 for inf, nan for nan)
    torch.testing.assert_close(p1.grad, p2[0].grad, equal_nan=True)

    p3 = torch.nn.Parameter(torch.randn(16))
    p3.grad = torch.ones(16)
    p3.grad[0] = bad_val
    with pytest.raises(RuntimeError, match="non-finite"):
        clip_grad_norm_([p3], max_norm=1.0, error_if_nonfinite=True)


def _distributed_worker(rank: int, world_size: int, port: int) -> None:
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    pool = _CpuClipPool(max_workers=2)
    try:
        # ------------------------------------------------------------------
        # 1. 1D FSDP (Shard(0) + Shard(1)) — clipped, unclipped, max_norm=0, inf-norm
        # ------------------------------------------------------------------
        mesh_1d = init_device_mesh("cpu", (world_size,), mesh_dim_names=("dp_shard",))
        torch.manual_seed(100)
        full_w0 = torch.randn(32, 16)
        full_w1 = torch.randn(16, 32)
        g0 = distribute_tensor(full_w0, mesh_1d, [Shard(0)])
        g1 = distribute_tensor(full_w1, mesh_1d, [Shard(1)])

        for max_norm, norm_type in [(0.5, 2.0), (1e6, 2.0), (0.0, 2.0), (0.5, float("inf")), (0.5, 1.0)]:
            p_fast = [torch.nn.Parameter(g0.detach().clone()), torch.nn.Parameter(g1.detach().clone())]
            p_fast[0].grad = g0.clone()
            p_fast[1].grad = g1.clone()
            p_ref = _clone_params(p_fast)

            n_fast = clip_grad_norm_(p_fast, max_norm=max_norm, norm_type=norm_type, cpu_pool=pool)
            n_ref = _reference_torchtitan_clip_grad_norm_(p_ref, max_norm=max_norm, norm_type=norm_type)
            _assert_parity(n_fast, n_ref, p_fast, p_ref)

        # ------------------------------------------------------------------
        # 2. 2D HSDP (dp_replicate=2, dp_shard=2): Replicate MUST NOT be double-counted!
        # ------------------------------------------------------------------
        mesh_hsdp = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp_replicate", "dp_shard"))
        torch.manual_seed(200)
        hsdp_w0 = torch.randn(16, 8)
        hsdp_w1 = torch.randn(16)
        g_hsdp_sharded = distribute_tensor(hsdp_w0, mesh_hsdp, [Replicate(), Shard(0)])
        g_hsdp_replicated = distribute_tensor(hsdp_w1, mesh_hsdp, [Replicate(), Replicate()])

        p_fast = [
            torch.nn.Parameter(g_hsdp_sharded.detach().clone()),
            torch.nn.Parameter(g_hsdp_replicated.detach().clone()),
        ]
        p_fast[0].grad = g_hsdp_sharded.clone()
        p_fast[1].grad = g_hsdp_replicated.clone()
        p_ref = _clone_params(p_fast)

        expected_exact = math.sqrt(float((hsdp_w0**2).sum() + (hsdp_w1**2).sum()))
        n_fast = clip_grad_norm_(p_fast, max_norm=1.0, cpu_pool=pool)
        n_ref = _reference_torchtitan_clip_grad_norm_(p_ref, max_norm=1.0)
        _assert_parity(n_fast, n_ref, p_fast, p_ref)
        assert abs(float(n_fast.item()) - expected_exact) / expected_exact < 1e-6

        # ------------------------------------------------------------------
        # 3. 2D FSDP + TP with _StridedShard + mixed (Shard, Shard) & (Shard, Replicate)
        # ------------------------------------------------------------------
        mesh_2d = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp_shard", "tp"))
        torch.manual_seed(300)
        w_ss = torch.randn(16, 8)
        w_2d = torch.randn(16, 8)
        w_ln = torch.randn(16)

        # Construct _StridedShard on dim 0 (dp_shard) + Shard on dim 0 (tp) — exact 2D FSDP+TP pattern!
        g_ss = distribute_tensor(w_ss, mesh_2d, [_StridedShard(0, split_factor=2), Shard(0)])
        g_2d = distribute_tensor(w_2d, mesh_2d, [Shard(0), Shard(1)])
        g_ln = distribute_tensor(w_ln, mesh_2d, [Shard(0), Replicate()])

        p_fast = [torch.nn.Parameter(t.detach().clone()) for t in (g_ss, g_2d, g_ln)]
        for p, g in zip(p_fast, (g_ss, g_2d, g_ln), strict=True):
            p.grad = g.clone()
        p_ref = _clone_params(p_fast)

        expected_2d = math.sqrt(float((w_ss**2).sum() + (w_2d**2).sum() + (w_ln**2).sum()))
        n_fast = clip_grad_norm_(p_fast, max_norm=1.0, cpu_pool=pool)
        n_ref = _reference_torchtitan_clip_grad_norm_(p_ref, max_norm=1.0)
        _assert_parity(n_fast, n_ref, p_fast, p_ref)
        assert abs(float(n_fast.item()) - expected_2d) / expected_2d < 1e-6

        # ------------------------------------------------------------------
        # 4. Multi-mesh (Dense FSDP + Sparse EP + plain unsharded param) in one call
        # ------------------------------------------------------------------
        mesh_ep = init_device_mesh("cpu", (2, 2), mesh_dim_names=("edp_shard", "ep"))
        torch.manual_seed(400)
        w_dense = torch.randn(16, 8)
        w_expert = torch.randn(8, 8, 8)
        w_plain = torch.randn(8)

        g_dense = distribute_tensor(w_dense, mesh_1d, [Shard(0)])
        g_expert = distribute_tensor(w_expert, mesh_ep, [Shard(0), Shard(1)])
        g_plain = w_plain.clone()

        p_fast = [
            torch.nn.Parameter(g_dense.detach().clone()),
            torch.nn.Parameter(g_expert.detach().clone()),
            torch.nn.Parameter(g_plain.detach().clone()),
        ]
        p_fast[0].grad = g_dense.clone()
        p_fast[1].grad = g_expert.clone()
        p_fast[2].grad = g_plain.clone()
        p_ref = _clone_params(p_fast)

        expected_multi = math.sqrt(float((w_dense**2).sum() + (w_expert**2).sum() + (w_plain**2).sum()))
        n_fast = clip_grad_norm_(p_fast, max_norm=1.0, cpu_pool=pool)
        n_ref = _reference_torchtitan_clip_grad_norm_(p_ref, max_norm=1.0)
        _assert_parity(n_fast, n_ref, p_fast, p_ref)
        assert abs(float(n_fast.item()) - expected_multi) / expected_multi < 1e-6

        # ------------------------------------------------------------------
        # 5. Pipeline Parallelism (pp=2, dp_shard=2), including empty-grad PP stage
        # ------------------------------------------------------------------
        mesh_pp_dp = init_device_mesh("cpu", (2, 2), mesh_dim_names=("pp", "dp_shard"))
        pp_mesh = mesh_pp_dp["pp"]
        dp_mesh = mesh_pp_dp["dp_shard"]
        pp_rank = pp_mesh.get_local_rank()

        torch.manual_seed(500 + pp_rank)
        stage_w = torch.randn(16, 8)
        g_stage = distribute_tensor(stage_w, dp_mesh, [Shard(0)])

        p_fast = [torch.nn.Parameter(g_stage.detach().clone())]
        # Stage 1 intentionally has no gradients to exercise the empty-grad PP path!
        if pp_rank == 0:
            p_fast[0].grad = g_stage.clone()
        p_ref = _clone_params(p_fast)

        n_fast = clip_grad_norm_(p_fast, max_norm=1.0, pp_mesh=pp_mesh, cpu_pool=pool)
        n_ref = _reference_torchtitan_clip_grad_norm_(p_ref, max_norm=1.0, pp_mesh=pp_mesh)
        _assert_parity(n_fast, n_ref, p_fast, p_ref)

        # Also test both PP stages having gradients (L2 + inf norm)
        for norm_type in (2.0, float("inf")):
            p_fast = [torch.nn.Parameter(g_stage.detach().clone())]
            p_fast[0].grad = g_stage.clone()
            p_ref = _clone_params(p_fast)
            n_fast = clip_grad_norm_(p_fast, max_norm=1.0, norm_type=norm_type, pp_mesh=pp_mesh, cpu_pool=pool)
            n_ref = _reference_torchtitan_clip_grad_norm_(p_ref, max_norm=1.0, norm_type=norm_type, pp_mesh=pp_mesh)
            _assert_parity(n_fast, n_ref, p_fast, p_ref)

        # ------------------------------------------------------------------
        # 6. Single-rank NaN propagates to ALL ranks without masking non-finite detection
        # ------------------------------------------------------------------
        p_nan = [torch.nn.Parameter(g0.detach().clone())]
        g_nan_local = g0._local_tensor.clone()
        if rank == world_size - 1:
            g_nan_local.view(-1)[0] = float("nan")
        p_nan[0].grad = DTensor(g_nan_local, g0._spec, requires_grad=False)
        n_nan = clip_grad_norm_(p_nan, max_norm=1.0, cpu_pool=pool)
        assert torch.isnan(n_nan), f"rank {rank} lost NaN propagation: {n_nan}"

        # ------------------------------------------------------------------
        # 7. Partial placement falls back safely without silent miscomputation
        # ------------------------------------------------------------------
        p_partial = [torch.nn.Parameter(g0.detach().clone())]
        p_partial[0].grad = DTensor.from_local(torch.ones(tuple(g0.shape)), mesh_1d, [Partial("sum")], run_check=False)
        p_partial_ref = _clone_params(p_partial)
        n_part = clip_grad_norm_(p_partial, max_norm=1.0, cpu_pool=pool)
        n_part_ref = _reference_torchtitan_clip_grad_norm_(p_partial_ref, max_norm=1.0)
        _assert_parity(n_part, n_part_ref, p_partial, p_partial_ref)
    finally:
        pool.close()
        dist.destroy_process_group()


def test_distributed_dtensor_parity_hsdp_tp_ep_pp() -> None:
    port = _free_port()
    mp.spawn(_distributed_worker, args=(4, port), nprocs=4, join=True)


def test_optim_config_selects_local_gradient_clipper_on_tpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torchtitan")
    from tests.fast.backends.test_torchtitan import _checkpoint_dir, _config_args
    from torchtitan.components.optim import GradientClipper

    from miles import platforms
    from miles.backends.torchtitan_utils.config import build_trainer_config
    from miles.backends.torchtitan_utils.gradient_clipper import LocalGradientClipper

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 8)
    hf = _checkpoint_dir(tmp_path / "hf", tie_word_embeddings=False)

    # Default platform (CUDA) keeps TorchTitan's default GradientClipper
    monkeypatch.setattr(platforms.current_platform, "local_grad_clip", False)
    cfg_default = build_trainer_config(_config_args(), hf_assets_path=hf, lr_total_steps=1, dump_subdir="actor")
    assert type(cfg_default.optim.gradient_clipper) is GradientClipper.Config

    # TPU platform selects LocalGradientClipper
    monkeypatch.setattr(platforms.current_platform, "local_grad_clip", True)
    cfg_tpu = build_trainer_config(_config_args(), hf_assets_path=hf, lr_total_steps=1, dump_subdir="actor")
    assert type(cfg_tpu.optim.gradient_clipper) is LocalGradientClipper.Config

    clipper = cfg_tpu.optim.gradient_clipper.build()
    assert isinstance(clipper, LocalGradientClipper)
    assert isinstance(clipper, GradientClipper)
    p = torch.nn.Parameter(torch.randn(16))
    p.grad = torch.full((16,), 2.0)
    fake_pc = SimpleNamespace(get_optional_mesh=lambda name: None)
    norm = clipper.clip_grad_norm_([p], max_norm=1.0, parallelism_context=fake_pc)
    assert norm.ndim == 0 and math.isclose(float(norm.item()), 8.0, rel_tol=1e-6)
    assert math.isclose(float(torch.linalg.vector_norm(p.grad).item()), 1.0, rel_tol=1e-5)
    clipper.close()
