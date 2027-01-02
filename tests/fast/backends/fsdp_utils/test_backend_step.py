from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from miles.backends.fsdp_utils.actor import FSDPTrainRayActor


@pytest.fixture
def sharded_actor(fsdp_debug_actor: FSDPTrainRayActor) -> Iterator[FSDPTrainRayActor]:
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        actor = fsdp_debug_actor
        actor.args = SimpleNamespace(backend=SimpleNamespace(clip_grad=1.0))
        actor.model = fully_shard(torch.nn.Linear(2, 1, bias=False), mesh=init_device_mesh("cpu", (1,)))
        actor.optimizer = torch.optim.AdamW(actor.model.parameters(), lr=0.1)
        actor.lr_scheduler = torch.optim.lr_scheduler.StepLR(actor.optimizer, step_size=1, gamma=0.5)
        actor.model(torch.tensor([[3.0, 4.0]])).sum().backward()
        yield actor
    finally:
        dist.destroy_process_group()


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

    def test_finite_gradient_updates_optimizer_and_scheduler(self, sharded_actor: FSDPTrainRayActor) -> None:
        actor = sharded_actor
        epoch = actor.lr_scheduler.last_epoch

        result = actor._apply_step()

        assert result.grad_norm == 5.0
        assert actor.optimizer.state[actor.model.weight]["step"].item() == 1
        assert actor.lr_scheduler.last_epoch == epoch + 1

    @pytest.mark.parametrize("bad_grad, norm", [(float("nan"), "nan"), (float("inf"), "inf"), (float("-inf"), "inf")])
    def test_nonfinite_gradient_stops_before_optimizer_and_scheduler(
        self, sharded_actor: FSDPTrainRayActor, bad_grad: float, norm: str
    ) -> None:
        actor = sharded_actor
        weight = actor.model.weight
        weight.grad.to_local()[0, 0] = bad_grad
        before = weight.detach().to_local().clone()
        epoch = actor.lr_scheduler.last_epoch

        with pytest.raises(RuntimeError, match=rf"non-finite gradient norm.*{norm}"):
            actor._apply_step()

        assert torch.equal(weight.to_local(), before)
        assert not actor.optimizer.state
        assert actor.lr_scheduler.last_epoch == epoch
