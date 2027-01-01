"""Unit tests for TorchtitanTrainRayActor.train_parallel_config."""

from __future__ import annotations

from types import ModuleType, SimpleNamespace

import pytest

from miles.backends.torchtitan_utils.args_namespace import TorchtitanArgsNamespace
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.torch_native import actor as base_module
from miles.utils.ft_utils.process_group_utils import GroupInfo


def _parallel_state(ep_size: int) -> ParallelState:
    alone = GroupInfo(rank=0, size=1, group=None)
    return ParallelState(
        intra_dp=GroupInfo(rank=0, size=2, group=None),
        intra_dp_cp=GroupInfo(rank=0, size=2, group=None),
        cp=alone,
        tp=alone,
        pp=alone,
        ep=GroupInfo(rank=0, size=ep_size, group=None),
        etp=alone,
        indep_dp=alone,
    )


@pytest.mark.parametrize(
    ("capacity_factor", "ep_size", "expected"),
    [
        (None, 2, True),
        (1.0, 2, False),
        (1.99, 2, False),
        (2.0, 2, True),
        (3.0, 2, True),
        (1.0, 1, True),
    ],
)
def test_fixed_shape_capped_ep_disables_precomputed_schedule(
    titan_actor_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capacity_factor: float | None,
    ep_size: int,
    expected: bool,
) -> None:
    monkeypatch.setattr(base_module, "get_parallel_state", lambda: _parallel_state(ep_size))
    monkeypatch.setattr(base_module.platforms.current_platform, "dynamic_shapes", False)
    actor = titan_actor_module.TorchtitanTrainRayActor.__new__(titan_actor_module.TorchtitanTrainRayActor)
    actor.args = SimpleNamespace(
        use_dynamic_batch_size=True,
        balance_by_flops=False,
        trie_packing=False,
        log_correct_samples=False,
        backend=TorchtitanArgsNamespace(
            titan_moe_capacity_factor=capacity_factor,
            expert_model_parallel_size=ep_size,
        ),
    )
    assert actor.train_parallel_config.supports_precomputed_schedule is expected


def test_uninitialized_actor_does_not_read_backend(
    titan_actor_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(base_module, "get_parallel_state", lambda: _parallel_state(ep_size=2))
    monkeypatch.setattr(base_module.platforms.current_platform, "dynamic_shapes", False)
    actor = titan_actor_module.TorchtitanTrainRayActor.__new__(titan_actor_module.TorchtitanTrainRayActor)
    assert actor.train_parallel_config.supports_precomputed_schedule is False
