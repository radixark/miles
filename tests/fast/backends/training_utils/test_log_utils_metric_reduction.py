"""Tests for the per-key metric reduction in log_utils.gather_log_data.

Rank-local minima and maxima must be reduced as extrema across ranks.
Averaging them (the old behavior) systematically under-reports the global
maximum and over-reports the global minimum.
"""

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles.backends.training_utils.data import context_parallel as cp_utils
from miles.backends.training_utils.metrics import log_utils


def test_min_max_keys_reduce_to_global_extrema():
    gathered = [
        {
            "raw_response_length/response_length_mean": 120.0,
            "raw_response_length/response_length_max": 400.0,
            "raw_response_length/response_length_min": 8.0,
        },
        {
            "raw_response_length/response_length_mean": 200.0,
            "raw_response_length/response_length_max": 900.0,
            "raw_response_length/response_length_min": 32.0,
        },
    ]
    reduced = log_utils.reduce_gathered_log_dict(
        gathered,
        dp_size=2,
        reduction_by_key={
            "raw_response_length/response_length_max": "max",
            "raw_response_length/response_length_min": "min",
        },
    )

    assert reduced["raw_response_length/response_length_mean"] == pytest.approx(160.0)
    # The old mean reduction would report max=650.0 and min=20.0.
    assert reduced["raw_response_length/response_length_max"] == 900.0
    assert reduced["raw_response_length/response_length_min"] == 8.0


def test_keys_default_to_mean_without_reduction_map():
    gathered = [
        {"custom_metric_max": 2.0},
        {"custom_metric_max": 4.0},
    ]

    reduced = log_utils.reduce_gathered_log_dict(gathered, dp_size=2)

    assert reduced == {"custom_metric_max": pytest.approx(3.0)}


def test_explicit_reduction_selects_extrema():
    gathered = [
        {"multi_turn_metric/round_number_max": 2.0},
        {"multi_turn_metric/round_number_max": 4.0},
    ]

    reduced = log_utils.reduce_gathered_log_dict(
        gathered,
        dp_size=2,
        reduction_by_key={"multi_turn_metric/round_number_max": "max"},
    )

    assert reduced == {"multi_turn_metric/round_number_max": 4.0}


def test_sum_count_tuples_ignore_reduction_map():
    gathered = [
        {"loss": (6.0, 2.0), "score_max": 1.0},
        {"loss": (2.0, 2.0), "score_max": 5.0},
    ]

    reduced = log_utils.reduce_gathered_log_dict(
        gathered,
        dp_size=2,
        reduction_by_key={"score_max": "max"},
    )

    assert reduced == {"loss": pytest.approx(2.0), "score_max": 5.0}


def test_mismatched_keys_across_ranks_raise():
    gathered = [
        {"multi_turn_metric/round_number_max": 3.0},
        {"multi_turn_metric/round_number_max": 3.0, "extra": 1.0},
    ]

    with pytest.raises(ValueError, match="Metric keys differ across ranks"):
        log_utils.reduce_gathered_log_dict(gathered, dp_size=2, reduction_by_key={})


def test_unknown_reduction_name_raises():
    gathered = [{"multi_turn_metric/round_number_max": 3.0}]

    with pytest.raises(ValueError, match="Unsupported metric reduction"):
        log_utils.reduce_gathered_log_dict(
            gathered,
            dp_size=1,
            reduction_by_key={"multi_turn_metric/round_number_max": "median"},
        )


def test_empty_gather_returns_empty_dict():
    assert log_utils.reduce_gathered_log_dict([], dp_size=2, reduction_by_key={}) == {}


def test_log_multi_turn_data_passes_explicit_extrema_reductions(monkeypatch):
    captured = {}
    parallel_state = SimpleNamespace(tp=SimpleNamespace(rank=0), is_pp_last_stage=True)
    monkeypatch.setattr(log_utils, "get_parallel_state", lambda: parallel_state)

    def capture(metric_name, args, rollout_id, log_dict, reduction_by_key=None):
        captured.update(
            metric_name=metric_name,
            rollout_id=rollout_id,
            log_dict=log_dict,
            reduction_by_key=reduction_by_key,
        )

    monkeypatch.setattr(log_utils, "gather_log_data", capture)

    log_utils.log_multi_turn_data(
        rollout_id=7,
        args=SimpleNamespace(rollout_max_response_len=8),
        rollout_data={
            "loss_masks": [torch.tensor([1, 1, 0]), torch.tensor([1, 1])],
            "round_number": [1, 3],
        },
    )

    assert captured["metric_name"] == "multi_turn"
    assert captured["rollout_id"] == 7
    assert captured["reduction_by_key"] == log_utils._MULTI_TURN_REDUCTION_BY_KEY


class TestLogRolloutData:
    def _log(self, monkeypatch: pytest.MonkeyPatch, rollout_data: dict) -> dict:
        captured = {}
        parallel_state = SimpleNamespace(
            tp=SimpleNamespace(rank=0),
            cp=SimpleNamespace(size=1),
            effective_dp=SimpleNamespace(size=3),
            is_pp_last_stage=True,
        )
        monkeypatch.setattr(log_utils, "get_parallel_state", lambda: parallel_state)
        monkeypatch.setattr(cp_utils, "get_parallel_state", lambda: parallel_state)
        monkeypatch.setattr(
            log_utils,
            "gather_log_data",
            lambda metric_name, args, rollout_id, log_dict: captured.setdefault("log_dict", log_dict),
        )
        args = Namespace(
            ci_test=False, qkv_format="thd", log_multi_turn=False, log_passrate=False, log_correct_samples=False
        )
        log_utils.log_rollout_data(0, args, rollout_data)
        return captured["log_dict"]

    def test_the_count_share_divides_by_the_effective_dp_size(self, monkeypatch):
        """Independent cells gather over effective_dp_cp, so the per-cell count must be the scored rollouts / live
        cells."""
        log_dict = self._log(
            monkeypatch,
            {
                "tokens": [torch.tensor([1, 2, 3])],
                "total_lengths": [3],
                "response_lengths": [2],
                "loss_masks": [torch.tensor([1, 1], dtype=torch.int32)],
                "log_probs": [torch.tensor([-1.0, -3.0])],
                "num_rollouts": [256],
                "num_scored_rollouts": 192,
            },
        )

        per_rank_sum, count = log_dict["log_probs"]
        assert per_rank_sum == pytest.approx(-2.0)
        assert count == pytest.approx(192 / 3)
        assert set(log_dict) == {"total_lengths", "response_lengths", "log_probs"}

    def test_a_row_repeated_to_fill_a_micro_batch_counts_once(self, monkeypatch):
        log_dict = self._log(
            monkeypatch,
            {
                "total_lengths": [3, 5, 3],
                "response_lengths": [2, 4, 2],
                "loss_masks": [torch.ones(2), torch.ones(4), torch.zeros(2)],
                "rewards": [1.0, 0.0, 1.0],
                "raw_reward": [1.0, 0.0, 0.0, 0.0],
                "filler_rows": [2],
            },
        )

        assert log_dict == {
            "total_lengths": (8, 2),
            "response_lengths": (6, 2),
            "rewards": (1.0, 2),
            "raw_reward_filtered": (1.0, 4),
        }
