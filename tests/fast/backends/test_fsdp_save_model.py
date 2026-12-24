from types import SimpleNamespace
from unittest.mock import Mock

import torch.distributed as dist

from miles.backends.fsdp_utils import actor as actor_module


def test_save_model_delegates_to_checkpoint(monkeypatch, tmp_path):
    actor = object.__new__(actor_module.FSDPTrainRayActor)
    actor.args = SimpleNamespace(
        debug_rollout_only=False, save_hf=None, backend=SimpleNamespace(save=str(tmp_path), async_save=False)
    )
    actor._async_save_groups = None
    actor._published_weight_version = 0
    save = Mock(return_value=None)
    monkeypatch.setattr(actor_module.checkpoint, "save", save)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)

    actor.save_model(7)

    save.assert_called_once_with(actor, 7, save_root=str(tmp_path), async_save_groups=None)
