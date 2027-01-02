import ctypes

import pytest
import torch

pytest.importorskip("torchtitan")

from miles.backends.torchtitan_utils import host_adamw  # noqa: E402


def _stepped_optimizer(monkeypatch, steps: int) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(host_adamw, "_heap_returned", False)
    param = torch.nn.Parameter(torch.ones(4))
    # "return" only once the step has written the updated param back
    monkeypatch.setattr(
        host_adamw, "_return_freed_heap", lambda: calls.append("early" if bool((param == 1).all()) else "return")
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *args, **kwargs: None)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *args, pin_memory=False, **kwargs: empty(*args, **kwargs))
    optimizer = torch.optim.AdamW([param], lr=0.1)
    host_adamw.HostAdamW(optimizer)
    for _ in range(steps):
        param.grad = torch.ones(4)
        optimizer.step()
        calls.append("step")
    return calls


def test_the_freed_heap_is_returned_once_after_the_first_step(monkeypatch):
    assert _stepped_optimizer(monkeypatch, 3) == ["return", "step", "step", "step"]


def test_the_heap_is_returned_once_per_process_not_once_per_optimizer(monkeypatch):
    """Pipeline parallelism gives every model part its own HostAdamW; the process still trims once."""
    calls: list[str] = []
    monkeypatch.setattr(host_adamw, "_heap_returned", False)
    monkeypatch.setattr(host_adamw, "_return_freed_heap", lambda: calls.append("return"))
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *args, **kwargs: None)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *args, pin_memory=False, **kwargs: empty(*args, **kwargs))
    params = [torch.nn.Parameter(torch.ones(4)) for _ in range(2)]
    optimizers = [torch.optim.AdamW([param], lr=0.1) for param in params]
    for optimizer in optimizers:
        host_adamw.HostAdamW(optimizer)
    for _ in range(2):
        for param, optimizer in zip(params, optimizers, strict=True):
            param.grad = torch.ones(4)
            optimizer.step()
    assert calls == ["return"]


def test_returning_the_heap_collects_garbage_then_trims(monkeypatch):
    order: list[str] = []

    class Libc:
        @staticmethod
        def malloc_trim(pad):
            order.append(f"trim({pad})")

    monkeypatch.setattr(host_adamw.gc, "collect", lambda: order.append("collect"))
    monkeypatch.setattr(ctypes, "CDLL", lambda name: Libc)
    host_adamw._return_freed_heap()
    assert order == ["collect", "trim(0)"]


@pytest.mark.parametrize("missing", ["library", "symbol"])
def test_returning_the_heap_is_a_no_op_off_glibc(monkeypatch, missing):
    def cdll(name):
        if missing == "library":
            raise OSError("libc.so.6: cannot open shared object file")
        return object()  # a libc without malloc_trim

    monkeypatch.setattr(ctypes, "CDLL", cdll)
    host_adamw._return_freed_heap()


def test_returning_the_heap_runs_on_this_host():
    host_adamw._return_freed_heap()
