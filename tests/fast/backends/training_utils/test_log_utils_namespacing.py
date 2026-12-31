from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from tests.fast.ray.rollout.conftest import make_args

from miles.backends.training_utils import parallel
from miles.backends.training_utils.data import context_parallel
from miles.backends.training_utils.metrics import log_utils
from miles.ray.rollout.metrics import log_rollout_data as log_generation_data
from miles.rollout.filter_hub.base_types import MetricGatherer
from miles.utils.metric_utils import compute_rollout_step, strip_metrics_namespace
from miles.utils.types import Sample


def _capture(monkeypatch) -> list[tuple[dict, str]]:
    calls: list[tuple[dict, str]] = []
    monkeypatch.setattr(log_utils.tracking, "log", lambda _args, payload, step_key: calls.append((payload, step_key)))
    return calls


@pytest.fixture()
def source_rank(monkeypatch) -> None:
    parallel_state = SimpleNamespace(
        effective_dp_cp=SimpleNamespace(rank=0, size=1, gloo_groups_inner_to_outer=[]),
        is_metrics_rank=True,
    )
    monkeypatch.setattr(log_utils, "get_parallel_state", lambda: parallel_state)
    monkeypatch.setattr(log_utils.MultiPGUtil, "gather_object", staticmethod(lambda obj, groups_inner_to_outer: [obj]))


class TestLogTrainStep:
    def test_a_policy_run_namespaces_every_train_metric_and_its_step_axis(self, monkeypatch):
        """Two policies train at their own pace, so sharing train/step would interleave their curves."""
        calls = _capture(monkeypatch)

        log_dict = log_utils.log_train_step(
            args=Namespace(
                trainer_model_id="alpha", wandb_always_use_train_step=False, use_dynamic_global_batch_size=False
            ),
            loss_dict={"loss": 0.5},
            grad_norm=2.0,
            rollout_id=2,
            step_id=1,
            num_steps_per_rollout=4,
            should_log=True,
        )

        [(payload, step_key)] = calls
        assert step_key == "alpha/train/step"
        assert payload == {
            "alpha/train/loss": 0.5,
            "alpha/train/grad_norm": 2.0,
            "alpha/rollout/step": 2,
            "alpha/train/step": 9,
        }
        assert log_dict == payload

    def test_a_run_without_a_policy_id_keeps_the_names_it_had(self, monkeypatch):
        """Single policy runs feed dashboards written against the unprefixed names."""
        calls = _capture(monkeypatch)

        log_dict = log_utils.log_train_step(
            args=Namespace(
                trainer_model_id=None, wandb_always_use_train_step=False, use_dynamic_global_batch_size=False
            ),
            loss_dict={"loss": 0.5},
            grad_norm=2.0,
            rollout_id=2,
            step_id=1,
            num_steps_per_rollout=4,
            should_log=True,
        )

        [(payload, step_key)] = calls
        assert step_key == "train/step"
        assert log_dict == payload == {"train/loss": 0.5, "train/grad_norm": 2.0, "rollout/step": 2, "train/step": 9}

    def test_the_rollout_step_matches_the_one_rollout_rows_log_when_scaled_to_train_steps(self, monkeypatch):
        """Train rows log the `compute_rollout_step` value that rollout and perf rows log."""
        calls = _capture(monkeypatch)
        args = Namespace(
            trainer_model_id=None,
            wandb_always_use_train_step=True,
            use_dynamic_global_batch_size=False,
            rollout_batch_size=8,
            n_samples_per_prompt=4,
            global_batch_size=16,
        )

        log_utils.log_train_step(
            args=args,
            loss_dict={"loss": 0.5},
            grad_norm=2.0,
            rollout_id=2,
            step_id=1,
            num_steps_per_rollout=2,
            should_log=True,
        )

        [(payload, _)] = calls
        assert payload["rollout/step"] == compute_rollout_step(args, 2) == 4

    def test_a_dynamic_batch_keeps_train_step_increasing_when_a_rollout_trains_fewer_steps(self, monkeypatch):
        """A rollout with fewer than --dynamic-global-batch-steps samples per DP rank trains fewer steps."""
        calls = _capture(monkeypatch)
        args = Namespace(
            trainer_model_id=None,
            wandb_always_use_train_step=False,
            use_dynamic_global_batch_size=True,
            dynamic_global_batch_steps=2,
        )

        # rollout 10 trains both of its steps; rollout 11 has samples for one step only
        for rollout_id, step_id, num_steps_per_rollout in [(10, 0, 2), (10, 1, 2), (11, 0, 1)]:
            log_utils.log_train_step(
                args=args,
                loss_dict={"loss": 0.5},
                grad_norm=2.0,
                rollout_id=rollout_id,
                step_id=step_id,
                num_steps_per_rollout=num_steps_per_rollout,
                should_log=True,
            )

        assert [payload["train/step"] for payload, _ in calls] == [20, 21, 22]


class TestGatherLogData:
    @pytest.mark.parametrize("trainer_model_id", [None, "alpha"])
    def test_the_reduced_metrics_carry_the_namespace_of_their_policy(self, source_rank, monkeypatch, trainer_model_id):
        """The answer is the same object tracking receives, so a reader of either sees one naming scheme."""
        calls = _capture(monkeypatch)
        args = Namespace(trainer_model_id=trainer_model_id, wandb_always_use_train_step=False)

        reduced = log_utils.gather_log_data("rollout", args, 3, {"log_probs": -1.0})

        namespace = "" if trainer_model_id is None else f"{trainer_model_id}/"
        [(payload, step_key)] = calls
        assert step_key == f"{namespace}rollout/step"
        assert reduced == payload == {f"{namespace}rollout/log_probs": -1.0, f"{namespace}rollout/step": 3}


@pytest.mark.parametrize("trainer_model_id", [None, "alpha"])
def test_training_logging_does_not_overwrite_generation_reward(monkeypatch, trainer_model_id):
    calls = _capture(monkeypatch)
    parallel_state = SimpleNamespace(
        tp=SimpleNamespace(rank=0),
        cp=SimpleNamespace(size=1),
        is_pp_last_stage=True,
        effective_dp_cp=SimpleNamespace(rank=0, size=1, gloo_groups_inner_to_outer=[]),
        is_metrics_rank=True,
    )
    monkeypatch.setattr(log_utils, "get_parallel_state", lambda: parallel_state)
    monkeypatch.setattr(log_utils.MultiPGUtil, "gather_object", staticmethod(lambda obj, groups_inner_to_outer: [obj]))
    args = make_args(
        trainer_model_id=trainer_model_id,
        ci_test=False,
        log_multi_turn=False,
        log_correct_samples=False,
        advantage_estimator="ppo",
        rollout_num_gpus=0,
    )
    samples = [Sample(index=i, reward=reward, response="ok", response_length=2) for i, reward in enumerate([1, 0])]
    gatherer = MetricGatherer()
    gatherer.on_group_before_dynamic_filter(args, samples)
    log_generation_data(0, args, [samples[0]], gatherer.collect(), 1.0, trainer_model_id=trainer_model_id)
    # Custom reward post-processing may change the retained training reward too.
    rollout_data = {
        "raw_reward": [0.25],
        "total_lengths": [3],
        "response_lengths": [2],
        "loss_masks": [torch.ones(2)],
    }
    log_utils.log_rollout_data(0, args, rollout_data)

    namespace = "" if trainer_model_id is None else f"{trainer_model_id}/"
    generation, training = [payload for payload, _ in calls]
    assert generation[f"{namespace}rollout/raw_reward"] == 0.5
    assert training[f"{namespace}rollout/raw_reward_filtered"] == 0.25
    assert f"{namespace}rollout/raw_reward" not in training
    assert f"{namespace}rollout/raw_reward_unfiltered" not in generation
    assert rollout_data["raw_reward"] == [0.25]


class TestLogCpuMemory:
    def test_the_memory_series_of_a_policy_carries_its_own_step_axis(self, monkeypatch):
        """The memory point is logged per rollout, so it needs the same policy step axis as the other perf points."""
        calls = _capture(monkeypatch)

        log_utils.log_cpu_memory(
            rollout_id=3, args=Namespace(trainer_model_id="alpha", wandb_always_use_train_step=False), label="before"
        )

        [(payload, step_key)] = calls
        assert step_key == "alpha/rollout/step"
        assert payload["alpha/rollout/step"] == 3
        assert set(payload) == {"alpha/perf/cpu_memory_before_gb", "alpha/rollout/step"}


class TestStripMetricsNamespace:
    def test_the_ci_checkers_see_the_names_they_are_written_against(self):
        """Every CI assertion indexes train/ppo_kl, whichever policy produced the step."""
        namespaced = {"alpha/train/ppo_kl": 0.1, "alpha/train/step": 4}

        assert strip_metrics_namespace(namespaced, trainer_model_id="alpha") == {
            "train/ppo_kl": 0.1,
            "train/step": 4,
        }

    def test_a_single_policy_dict_is_handed_back_untouched(self):
        """Nothing was prefixed, so stripping must not copy or rename anything."""
        log_dict = {"train/ppo_kl": 0.1}

        assert strip_metrics_namespace(log_dict, trainer_model_id=None) is log_dict


class TestLogRolloutData:
    def test_namespaced_rollout_metrics_still_trigger_the_logprob_checker(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A policy namespace must not hide divergent rollout and reference log probabilities."""
        parallel_state = SimpleNamespace(
            tp=SimpleNamespace(rank=0),
            cp=SimpleNamespace(size=1),
            intra_dp=SimpleNamespace(size=1),
            effective_dp_cp=SimpleNamespace(rank=0, size=1, gloo_groups_inner_to_outer=[]),
            is_pp_last_stage=True,
            is_metrics_rank=True,
        )
        monkeypatch.setattr(parallel, "_parallel_state", parallel_state)
        monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: parallel_state)
        monkeypatch.setattr(
            log_utils.MultiPGUtil, "gather_object", staticmethod(lambda obj, groups_inner_to_outer: [obj])
        )
        monkeypatch.setattr(log_utils.tracking, "log", lambda args, payload, step_key: None)
        rollout_data = {
            "total_lengths": [2],
            "response_lengths": [2],
            "loss_masks": [torch.tensor([1, 1], dtype=torch.int32)],
            "log_probs": [torch.tensor([0.0, 0.0])],
            "ref_log_probs": [torch.tensor([1.0, 1.0])],
        }
        args = Namespace(
            ci_test=True,
            ci_disable_logprobs_checker=False,
            trainer_model_id="alpha",
            true_on_policy_mode=False,
            use_rollout_routing_replay=False,
            qkv_format="thd",
            wandb_always_use_train_step=False,
            log_multi_turn=False,
            log_passrate=False,
            log_correct_samples=False,
        )

        with pytest.raises(AssertionError, match="CI check failed"):
            log_utils.log_rollout_data(rollout_id=0, args=args, rollout_data=rollout_data)
