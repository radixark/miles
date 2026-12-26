import json
import shlex

import pytest
from tests.e2e.ft.conftest_ft.modes import MODES
from tests.e2e.ft.conftest_ft.scenario_trainer_with_failure import (
    NUM_PHASE_A_STEPS,
    _accepted_reconfigure_sequences,
    _build_baseline_args,
    _build_target_args,
)
from tests.utils.soak.ft.checkers.reconfigure import ReconfigureInfo

from miles.utils.workers.types import ClusterBackend

_REAL_ROLLOUT_MODE = "kill_train__dp2_cp2"
_FAKE_ROLLOUT_MODE = "kill_train__dp2_cp2_tp2_ep2__fake_rollout__moe_5layer"


def _option_value(tokens: list[str], option: str) -> str:
    return tokens[tokens.index(option) + 1]


def _phase_b_tokens(mode_name: str, side: str) -> list[str]:
    build = _build_baseline_args if side == "baseline" else _build_target_args
    return shlex.split(build(MODES[mode_name], f"/tmp/{side}/phase_b", enable_dumper=False))


def test_real_rollout_sides_share_deterministic_collective_and_inactive_clipping() -> None:
    """Both sides of the live-rollout comparison must fold reductions identically with clipping inactive."""
    for side in ("baseline", "target"):
        tokens = _phase_b_tokens(_REAL_ROLLOUT_MODE, side)
        assert "--debug-deterministic-collective" in tokens
        assert _option_value(tokens, "--clip-grad") == "10.0"


def test_fake_rollout_modes_keep_the_production_collective() -> None:
    """Modes without live rollout keep the production reduction path and default clipping."""
    for side in ("baseline", "target"):
        tokens = _phase_b_tokens(_FAKE_ROLLOUT_MODE, side)
        assert "--debug-deterministic-collective" not in tokens
        assert "--clip-grad" not in tokens


def test_injection_starts_after_the_fault_rollout() -> None:
    """Only post-fault rollouts may inject baseline data; the fault rollout trains live samples."""
    target_tokens = _phase_b_tokens(_REAL_ROLLOUT_MODE, "target")
    actions = json.loads(_option_value(target_tokens, "--ci-fault-hooks"))
    fault_rollout_ids = {action["rollout_id"] for action in actions}
    start = int(_option_value(target_tokens, "--ci-inject-rollout-data-start-rollout-id"))

    assert fault_rollout_ids == {NUM_PHASE_A_STEPS + 1}
    assert start == NUM_PHASE_A_STEPS + 2
    assert "--ci-inject-rollout-data-path" not in _phase_b_tokens(_REAL_ROLLOUT_MODE, "baseline")


@pytest.mark.parametrize(
    ("cluster_backend", "expected_actions"),
    [
        (ClusterBackend.RAY, ["exit_process", "stop_cell", "start_cell"]),
        (ClusterBackend.KUBERNETES, ["exit_process"]),
    ],
)
def test_only_ray_restarts_the_exited_cell_through_the_fault_plan(
    monkeypatch: pytest.MonkeyPatch, cluster_backend: ClusterBackend, expected_actions: list[str]
) -> None:
    """A Kubernetes pod restarts the exited process itself, and its cell operations cannot resume a cell."""
    monkeypatch.setenv("MILES_SCRIPT_CLUSTER_BACKEND", cluster_backend.value)

    hooks = json.loads(_option_value(_phase_b_tokens(_FAKE_ROLLOUT_MODE, "target"), "--ci-fault-hooks"))

    assert [hook["action"]["kind"] for hook in hooks] == expected_actions


def test_kubernetes_accepts_a_heal_in_the_retry_or_a_shrink_then_heal() -> None:
    """A pod restart slower than the faulted attempt shrinks the retry, and the next rollout heals as on ray."""
    heal = ReconfigureInfo(
        rollout_id=NUM_PHASE_A_STEPS + 2,
        src_cell_index=0,
        healed_cell_indices=[3],
        alive_cell_indices_after=[0, 1, 2, 3],
    )
    shrink = ReconfigureInfo(
        rollout_id=NUM_PHASE_A_STEPS + 1,
        src_cell_index=None,
        healed_cell_indices=[],
        alive_cell_indices_after=[0, 1, 2],
    )
    heal_in_retry = ReconfigureInfo(
        rollout_id=NUM_PHASE_A_STEPS + 1,
        src_cell_index=0,
        healed_cell_indices=[3],
        alive_cell_indices_after=[0, 1, 2, 3],
    )

    def accepted(cluster_backend: ClusterBackend, *, is_target: bool = True, phase: str = "phase_b"):
        return _accepted_reconfigure_sequences(
            is_target=is_target, phase=phase, num_cells=4, cluster_backend=cluster_backend
        )

    assert accepted(ClusterBackend.KUBERNETES) == [[heal_in_retry], [shrink, heal]]
    assert accepted(ClusterBackend.RAY) == [[shrink, heal]]
    assert accepted(ClusterBackend.KUBERNETES, is_target=False) == [[]]
    assert accepted(ClusterBackend.KUBERNETES, phase="phase_a") == [[]]
