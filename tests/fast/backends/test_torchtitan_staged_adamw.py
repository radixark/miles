import pytest
import torch

pytest.importorskip("torchtitan")


def test_host_adamw_matches_fused_with_multiple_groups_and_missing_grads(monkeypatch):
    from miles.backends.torchtitan_utils.host_adamw import HostAdamW

    def setup():
        params = [torch.nn.Parameter(torch.arange(n, dtype=torch.float32)) for n in (3, 4, 1)]
        groups = [{"params": params[:2]}, {"params": params[2:], "lr": 0.002}]
        return params, torch.optim.AdamW(groups, fused=True)

    params, optimizer = setup()
    expected, reference = setup()
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **k: empty(*a, **(k | {"pin_memory": False})))
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    host = HostAdamW(optimizer)
    for i in range(5):
        if i == 3:
            host.load_state_dict(optimizer.state_dict())
            assert host.staging is None
        if host.host is None:
            host._materialize()
            host.staging = host.staging[:5]
        optimizer.param_groups[0]["lr"] = reference.param_groups[0]["lr"] = 0.01 / (i + 1)
        for j, (p, q) in enumerate(zip(params, expected, strict=True)):
            p.grad = q.grad = None if j == i or i == 4 else torch.full_like(p, i + j + 1)
        optimizer.step()
        reference.step()
        for p, q in zip(params, expected, strict=True):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
            if q in reference.state:
                torch.testing.assert_close(optimizer.state[p], reference.state[q], rtol=0, atol=0)
