"""Host AdamW (`--titan-params-on-device`) must step exactly like the optimizer it replaces and resume on the host."""

import copy
import sys
from types import SimpleNamespace

import pytest
import torch
from tests.ci.ci_register import register_cuda_ci

# The host AdamW params sit on the GPU, as on the TPU; the references step on the CPU, where the host math runs.
register_cuda_ci(est_time=300, suite="stage-b-2-gpu-h200", labels=["torchtitan"], hardware=["hopper"], num_gpus=1)

_MOMENTS = ("exp_avg", "exp_avg_sq")


_DEVICE = torch.accelerator.current_accelerator()


def _make_params(device: torch.device | str = "cpu") -> list[torch.nn.Parameter]:
    torch.manual_seed(0)
    return [torch.nn.Parameter(torch.randn(shape).to(device)) for shape in ((16, 8), (5,), (3,))]


def _step(optimizer: torch.optim.Optimizer, params, *, generator: torch.Generator, skip: int | None = None) -> None:
    for index, param in enumerate(params):
        param.grad = None if index == skip else (torch.randn(param.shape, generator=generator) * 1e-2).to(param.device)
    optimizer.step()


def _train(optimizer, params, *, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    _step(optimizer, params, generator=generator)
    optimizer.param_groups[0]["lr"] = 5e-3
    # a param without a grad keeps its moments and step count
    _step(optimizer, params, generator=generator, skip=1)
    _step(optimizer, params, generator=generator)


def _host_adamw(params):
    from miles.backends.torchtitan_utils.host_adamw import HostAdamW

    optimizer = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.1, fused=True)
    return optimizer, HostAdamW(optimizer)


def test_host_adamw_steps_like_fused_adamw():
    pytest.importorskip("torchtitan")
    reference_params, params = _make_params(), _make_params(_DEVICE)
    reference = torch.optim.AdamW(reference_params, lr=1e-2, weight_decay=0.1, fused=True)
    optimizer, _ = _host_adamw(params)

    _train(reference, reference_params, seed=1)
    _train(optimizer, params, seed=1)

    for expected, actual in zip(reference_params, params, strict=True):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    for expected, actual in zip(reference_params, params, strict=True):
        for name in (*_MOMENTS, "step"):
            assert optimizer.state[actual][name].device.type == "cpu"
            torch.testing.assert_close(optimizer.state[actual][name], reference.state[expected][name], rtol=0, atol=0)


def test_zero_lr_init_step_is_a_noop():
    pytest.importorskip("torchtitan")
    from torchtitan.components.optim.utils import init_optim_state

    params = _make_params(_DEVICE)
    optimizer, host = _host_adamw(params)
    before = [param.detach().clone() for param in params]
    init_optim_state(optimizer)

    for param, value in zip(params, before, strict=True):
        torch.testing.assert_close(param, value, rtol=0, atol=0)
        assert optimizer.state[param]["step"].item() == 0
    # the masters wait for the first real step, after the weights are loaded
    assert host.host is None and not host.masters


def test_resume_keeps_moments_on_the_host():
    pytest.importorskip("torchtitan")
    params = _make_params(_DEVICE)
    optimizer, _ = _host_adamw(params)
    _train(optimizer, params, seed=1)
    saved_params, saved_state = copy.deepcopy([p.detach() for p in params]), copy.deepcopy(optimizer.state_dict())

    resumed = [torch.nn.Parameter(p.clone()) for p in saved_params]
    resumed_optimizer, host = _host_adamw(resumed)
    resumed_optimizer.param_groups[0]["lr"] = 1.0
    resumed_optimizer.load_state_dict(saved_state)

    assert resumed_optimizer.param_groups[0]["lr"] == 5e-3
    for param in resumed:
        for name in _MOMENTS:
            # still the host tensors the step updates, not copies cast onto the param's device
            assert resumed_optimizer.state[param][name] is host.state[param][name]
    _train(optimizer, params, seed=2)
    _train(resumed_optimizer, resumed, seed=2)
    for expected, actual in zip(params, resumed, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_a_load_after_a_step_steps_from_the_loaded_weights():
    pytest.importorskip("torchtitan")
    params = _make_params(_DEVICE)
    optimizer, _ = _host_adamw(params)
    _train(optimizer, params, seed=1)
    state = copy.deepcopy(optimizer.state_dict())
    with torch.no_grad():
        for param in params:
            param.add_(1.0)
    optimizer.load_state_dict(state)

    fresh = [torch.nn.Parameter(p.detach().clone()) for p in params]
    fresh_optimizer, _ = _host_adamw(fresh)
    fresh_optimizer.load_state_dict(copy.deepcopy(state))
    _train(optimizer, params, seed=2)
    _train(fresh_optimizer, fresh, seed=2)
    for expected, actual in zip(fresh, params, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_install_takes_over_the_step_and_clips_per_tensor():
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.host_adamw import HostAdamW, install_host_adamw

    params = _make_params()
    optimizer = torch.optim.AdamW(params, lr=1e-2, fused=True)
    optim = SimpleNamespace(optimizers=[optimizer], gradient_clipper=SimpleNamespace(clip_grad_norm_=None))
    install_host_adamw(optim)
    assert isinstance(optimizer.step.__self__, HostAdamW)
    assert isinstance(optimizer.load_state_dict.__self__, HostAdamW)

    reference = [torch.nn.Parameter(p.detach().clone()) for p in params]
    generator = torch.Generator().manual_seed(3)
    for param, ref in zip(params, reference, strict=True):
        param.grad = torch.randn(param.shape, generator=generator)
        ref.grad = param.grad.clone()
    context = SimpleNamespace(get_optional_mesh=lambda name: None)
    norm = optim.gradient_clipper.clip_grad_norm_(params, 0.5, parallelism_context=context)
    expected = torch.nn.utils.clip_grad_norm_(reference, 0.5, foreach=True)

    torch.testing.assert_close(norm, expected)
    for param, ref in zip(params, reference, strict=True):
        torch.testing.assert_close(param.grad, ref.grad)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
