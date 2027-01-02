"""`--titan-host-adamw-threads`: the host AdamW step runs with the given intra-op threads and gives the same result."""

import pytest
import torch

pytest.importorskip("torchtitan")

_MOMENTS = ("exp_avg", "exp_avg_sq")


@pytest.fixture
def on_cpu(monkeypatch):
    # HostAdamW pins its masters and syncs the accelerator; on a CPU-only host there is neither
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **k: empty(*a, **(k | {"pin_memory": False})))
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)


def _params() -> list[torch.nn.Parameter]:
    torch.manual_seed(0)
    return [torch.nn.Parameter(torch.randn(shape)) for shape in ((64, 33), (257,), (3,))]


def _train(threads: int | None):
    from miles.backends.torchtitan_utils.host_adamw import HostAdamW

    params = _params()
    optimizer = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.1, fused=True)
    if threads is not None:
        HostAdamW(optimizer, threads=threads)
    generator = torch.Generator().manual_seed(1)
    for step in range(3):
        for index, param in enumerate(params):
            skip = step == 1 and index == 1
            param.grad = None if skip else torch.randn(param.shape, generator=generator) * 1e-2
        optimizer.step()
    return params, optimizer


def test_the_host_step_runs_with_the_given_threads_and_restores_them(on_cpu, monkeypatch):
    from miles.backends.torchtitan_utils.host_adamw import HostAdamW

    params = _params()
    optimizer = torch.optim.AdamW(params, lr=1e-2, fused=True)
    host = HostAdamW(optimizer, threads=3)
    for param in params:
        param.grad = torch.ones_like(param)
    host._materialize()
    seen = []
    real_step = host.host.step
    monkeypatch.setattr(host.host, "step", lambda: (seen.append(torch.get_num_threads()), real_step()))
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        optimizer.step()
        assert seen == [3]
        assert torch.get_num_threads() == 1

        def fail():
            raise RuntimeError("step failed")

        monkeypatch.setattr(host.host, "step", fail)
        with pytest.raises(RuntimeError, match="step failed"):
            optimizer.step()
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)


def test_zero_threads_keeps_the_process_count(on_cpu, monkeypatch):
    from miles.backends.torchtitan_utils.host_adamw import HostAdamW

    params = _params()
    optimizer = torch.optim.AdamW(params, lr=1e-2, fused=True)
    host = HostAdamW(optimizer)
    for param in params:
        param.grad = torch.ones_like(param)
    calls = []
    monkeypatch.setattr(torch, "set_num_threads", lambda n: calls.append(n))
    optimizer.step()
    assert host.threads == 0 and calls == []


def test_threaded_host_steps_match_fused_adamw_bit_for_bit(on_cpu):
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        reference, reference_optimizer = _train(None)
        for threads in (0, 4):
            params, optimizer = _train(threads)
            for expected, actual in zip(reference, params, strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for name in (*_MOMENTS, "step"):
                    torch.testing.assert_close(
                        optimizer.state[actual][name], reference_optimizer.state[expected][name], rtol=0, atol=0
                    )
    finally:
        torch.set_num_threads(before)


def test_install_passes_the_threads_to_every_optimizer(on_cpu):
    from types import SimpleNamespace

    from miles.backends.torchtitan_utils.host_adamw import install_host_adamw

    optimizers = [torch.optim.AdamW(_params(), lr=1e-2, fused=True) for _ in range(2)]
    install_host_adamw(SimpleNamespace(optimizers=optimizers, gradient_clipper=SimpleNamespace()), threads=24)
    assert [optimizer.step.__self__.threads for optimizer in optimizers] == [24, 24]
