from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from miles.backends.fsdp_utils.actor import FSDPTrainRayActor

# d(loss)/d(weight) = [[2, 2]] and d(loss)/d(bias) = [1], so the global norm is 3.
_INPUT = torch.tensor([[2.0, 2.0]])
_GRAD_NORM = 3.0
_LR = 0.1


@pytest.fixture()
def single_rank_gloo(tmp_path: Path) -> Iterator[None]:
    """Provide the real process group that FSDP2 needs to make the gradients DTensors."""
    dist.init_process_group(backend="gloo", init_method=f"file://{tmp_path / 'gloo-rendezvous'}", rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _make_model() -> torch.nn.Module:
    """A trained layer followed by a frozen identity layer, whose gradients stay None."""
    model = torch.nn.Sequential(torch.nn.Linear(2, 1), torch.nn.Linear(1, 1, bias=False))
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(1)
    model[1].requires_grad_(False)
    return model


def _make_optimizer(model: torch.nn.Module) -> torch.optim.Optimizer:
    """SGD with momentum: both the parameters and the momentum buffers follow the gradient scale."""
    return torch.optim.SGD(model.parameters(), lr=_LR, momentum=0.9)


def _make_fsdp_actor(clip_grad: float) -> FSDPTrainRayActor:
    """An actor on a real FSDP2 model that has gradients and has not stepped yet."""
    actor = object.__new__(FSDPTrainRayActor)
    actor.args = SimpleNamespace(backend=SimpleNamespace(clip_grad=clip_grad))
    actor.model = fully_shard(_make_model(), mesh=init_device_mesh("cpu", (1,)))
    actor.optimizer = _make_optimizer(actor.model)
    actor.lr_scheduler = torch.optim.lr_scheduler.StepLR(actor.optimizer, step_size=1, gamma=0.5)
    actor.model(_INPUT).sum().backward()
    return actor


def _step_reference(grad_scale: float) -> tuple[torch.nn.Module, torch.optim.Optimizer]:
    """The same step on a plain copy of the model, with the gradients scaled by ``grad_scale``."""
    model = _make_model()
    optimizer = _make_optimizer(model)
    model(_INPUT).sum().backward()
    for param in model[0].parameters():
        param.grad.mul_(grad_scale)
    optimizer.step()
    return model, optimizer


def _assert_same_step(actor: FSDPTrainRayActor, model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
    """The actor's gradients, parameters and momentum buffers equal the reference's."""
    for actual, expected in zip(actor.model.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(actual.full_tensor(), expected)
        if expected.grad is None:
            assert actual.grad is None
            continue
        torch.testing.assert_close(actual.grad.full_tensor(), expected.grad)
        torch.testing.assert_close(
            actor.optimizer.state[actual]["momentum_buffer"].full_tensor(),
            optimizer.state[expected]["momentum_buffer"],
        )


class TestBackendStepOptions:
    def test_step_uses_backend_clip_limit_and_reports_updated_optimizer_lr(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An FSDP step clips at its backend limit and reports the learning rate after scheduling."""
        actor = object.__new__(FSDPTrainRayActor)
        actor.args = SimpleNamespace(backend=SimpleNamespace(clip_grad=0.75))
        actor.model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            actor.model.weight.fill_(1)
        actor.model.weight.grad = torch.full_like(actor.model.weight, 2)
        actor.optimizer = torch.optim.SGD(actor.model.parameters(), lr=0.1)
        actor.lr_scheduler = torch.optim.lr_scheduler.StepLR(actor.optimizer, step_size=1, gamma=0.5)
        clip = Mock(return_value=SimpleNamespace(full_tensor=lambda: torch.tensor(2.5)))
        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)

        result = actor._apply_step()

        assert clip.call_count == 1
        assert clip.call_args.args[1] == 0.75
        assert result.grad_norm == 2.5
        assert result.extra_metrics == {"lr-pg_0": 0.05}
        torch.testing.assert_close(actor.model.weight, torch.tensor([[0.8]]))

    def test_limit_above_zero_clips_and_reports_the_unclipped_norm(self, single_rank_gloo: None) -> None:
        """A limit below the global norm scales the gradients down to it."""
        actor = _make_fsdp_actor(clip_grad=1.5)

        result = actor._apply_step()

        _assert_same_step(actor, *_step_reference(grad_scale=1.5 / _GRAD_NORM))
        assert result.grad_norm == pytest.approx(_GRAD_NORM)

    @pytest.mark.parametrize("clip_grad", [0.0, -1.0])
    def test_limit_of_zero_or_below_steps_unclipped(self, single_rank_gloo: None, clip_grad: float) -> None:
        """A limit that is not above 0 disables clipping, and the step still reports the global norm."""
        actor = _make_fsdp_actor(clip_grad=clip_grad)

        result = actor._apply_step()

        _assert_same_step(actor, *_step_reference(grad_scale=1.0))
        assert result.grad_norm == pytest.approx(_GRAD_NORM)
        assert actor.lr_scheduler.last_epoch == 1
        assert result.extra_metrics == {"lr-pg_0": _LR * 0.5}
