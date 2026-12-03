"""Host AdamW (`--titan-params-on-device`) must step exactly like the optimizer it replaces and resume on the host."""

import copy
import sys

import pytest
import torch
from tests.ci.ci_register import register_cuda_ci

# Needs a GPU only for pinned host memory; the params stand in for device params on the CPU.
register_cuda_ci(est_time=300, suite="stage-b-2-gpu-h200", labels=["torchtitan"], hardware=["hopper"], num_gpus=1)

_MOMENTS = ("exp_avg", "exp_avg_sq")


def _make_params() -> list[torch.nn.Parameter]:
    torch.manual_seed(0)
    return [torch.nn.Parameter(torch.randn(shape)) for shape in ((16, 8), (5,), (3,))]


def _step(optimizer: torch.optim.Optimizer, params, *, generator: torch.Generator, skip: int | None = None) -> None:
    for index, param in enumerate(params):
        param.grad = None if index == skip else torch.randn(param.shape, generator=generator) * 1e-2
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
    reference_params, params = _make_params(), _make_params()
    reference = torch.optim.AdamW(reference_params, lr=1e-2, weight_decay=0.1, fused=True)
    optimizer, _ = _host_adamw(params)

    _train(reference, reference_params, seed=1)
    _train(optimizer, params, seed=1)

    for expected, actual in zip(reference_params, params, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for expected, actual in zip(reference_params, params, strict=True):
        for name in (*_MOMENTS, "step"):
            torch.testing.assert_close(optimizer.state[actual][name], reference.state[expected][name], rtol=0, atol=0)


def test_zero_lr_init_step_is_a_noop():
    pytest.importorskip("torchtitan")
    from torchtitan.components.optim.utils import init_optim_state

    params = _make_params()
    optimizer, _ = _host_adamw(params)
    before = [param.detach().clone() for param in params]
    init_optim_state(optimizer)

    for param, value in zip(params, before, strict=True):
        torch.testing.assert_close(param, value, rtol=0, atol=0)
        assert optimizer.state[param]["step"].item() == 0


def test_resume_keeps_moments_on_the_host():
    pytest.importorskip("torchtitan")
    params = _make_params()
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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
