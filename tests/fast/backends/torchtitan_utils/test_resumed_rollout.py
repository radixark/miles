from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from tests.fast.ray.rollout.conftest import make_args
from tests.fast.train_parallel_config_utils import make_train_parallel_config

from miles.ray.rollout.rollout_data_conversion import postprocess_rollout_data
from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data, split_train_data_by_dp
from miles.utils.types import Sample


def _steps_of_round(num_rollouts: int, **overrides) -> int:
    """The optimizer steps a round of two-sample rollouts trains, from the real conversion and schedule."""
    args = make_args(
        global_batch_size=4,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=64,
        rewards_normalization=False,
        disable_rollout_trim_samples=False,
        **overrides,
    )
    samples = [
        Sample(
            index=2 * rollout + piece,
            rollout_id=rollout,
            group_index=rollout,
            tokens=[1, 2, 3],
            response_length=1,
            reward=1.0,
            status=Sample.Status.COMPLETED,
        )
        for rollout in range(num_rollouts)
        for piece in range(2)
    ]
    config = make_train_parallel_config(supports_precomputed_schedule=True)
    data, metadata = postprocess_rollout_data(args, samples, train_parallel_config=config)
    train_data = convert_samples_to_train_data(
        args,
        data,
        metadata=metadata,
        custom_convert_samples_to_train_data_func=None,
        custom_reward_post_process_func=None,
    )
    [shard] = split_train_data_by_dp(args, train_data, config)
    return len(shard["num_microbatches"])


@pytest.fixture
def make_actor(
    titan_actor_module: ModuleType,
    titan_components_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    monkeypatch.setattr(titan_components_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(titan_actor_module, "is_lora_enabled", lambda args: False)

    def make(*, step: int, save: str = "unused", load: Path | None = None):
        actor_type = titan_actor_module.TorchtitanTrainRayActor
        actor = actor_type.__new__(actor_type)
        # 8 rollouts a round in steps of 4: two steps, were every round full
        actor.args = SimpleNamespace(
            rollout_batch_size=8,
            n_samples_per_prompt=1,
            global_batch_size=4,
            backend=SimpleNamespace(save=str(tmp_path / save), async_save=False),
        )
        checkpointer = titan_components_module.TiedCheckpointManager(tmp_path / save, load)
        checkpointer.load()
        engine = SimpleNamespace(checkpointer=checkpointer, save_checkpoint=lambda *, last_step: checkpointer.save(step))
        actor.trainer = SimpleNamespace(step=step, engine=engine)
        return actor

    return make


@pytest.mark.parametrize(
    ("num_rollouts", "overrides", "steps"),
    [
        (7, {}, 1),  # --rollout-sample-filter-path left one out
        (8, {"use_dynamic_global_batch_size": True}, 1),
        (9, {"allow_partial_train_step": True}, 3),
    ],
    ids=["filtered", "dynamic", "partial"],
)
def test_a_run_resumes_after_the_rollout_it_saved_whatever_steps_its_rounds_took(
    make_actor, tmp_path: Path, num_rollouts: int, overrides: dict, steps: int
) -> None:
    assert _steps_of_round(num_rollouts, **overrides) == steps

    for rollout_id in range(3):
        make_actor(step=steps * (rollout_id + 1), save="run")._save_checkpoint(rollout_id, save_root=str(tmp_path / "run"))

    assert make_actor(step=steps * 3, save="run")._next_rollout_id() == 3
    assert make_actor(step=steps * 2, load=tmp_path / "run" / f"step-{steps * 2}")._next_rollout_id() == 2


@pytest.mark.parametrize(("step", "expected"), [(0, 0), (6, 3)])
def test_a_checkpoint_without_a_recorded_rollout_falls_back_to_full_rounds(
    make_actor, tmp_path: Path, step: int, expected: int
) -> None:
    checkpoint = tmp_path / "old" / f"step-{step}"
    checkpoint.mkdir(parents=True)

    assert make_actor(step=step, load=checkpoint if step else None)._next_rollout_id() == expected


def test_the_rollout_comes_from_the_checkpoint_that_loaded(make_actor, tmp_path: Path) -> None:
    """torchtitan loads the one under --save, which was saved before its rollout was recorded."""
    make_actor(step=6, save="source")._save_checkpoint(4, save_root=str(tmp_path / "source"))
    (tmp_path / "run" / "step-6").mkdir(parents=True)
    load = tmp_path / "source" / "step-6"

    assert make_actor(step=6, load=load)._next_rollout_id() == 5
    assert make_actor(step=6, save="run", load=load)._next_rollout_id() == 3
