import logging
from argparse import Namespace
from types import SimpleNamespace

import pytest

from miles.backends.training_utils.metrics import log_utils

_LOG_UTILS_LOGGER = "miles.backends.training_utils.metrics.log_utils"


def _make_args(*, trainer_model_id: str | None = None) -> Namespace:
    return Namespace(trainer_model_id=trainer_model_id, wandb_always_use_train_step=False)


def _metric_summary_messages(caplog: pytest.LogCaptureFixture, prefix: str) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _LOG_UTILS_LOGGER and record.getMessage().startswith(prefix)
    ]


def _patch_gather_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    dp_rank: int,
    is_metrics_rank: bool,
    peer_metrics: dict[str, float] | None,
) -> list[tuple[dict[str, float], str]]:
    parallel_state = SimpleNamespace(
        effective_dp_cp=SimpleNamespace(rank=dp_rank, size=2, gloo_groups_inner_to_outer=[]),
        is_metrics_rank=is_metrics_rank,
    )
    monkeypatch.setattr(log_utils, "get_parallel_state", lambda: parallel_state)
    monkeypatch.setattr(
        log_utils.MultiPGUtil,
        "gather_object",
        staticmethod(lambda obj, groups_inner_to_outer: [obj, peer_metrics] if peer_metrics is not None else None),
    )
    tracking_calls: list[tuple[dict[str, float], str]] = []
    monkeypatch.setattr(
        log_utils.tracking, "log", lambda _args, payload, step_key: tracking_calls.append((payload, step_key))
    )
    return tracking_calls


class TestGatherLogDataMetricsRank:
    def test_dp_source_and_metrics_rank_logs_and_returns_reduced_metrics(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The metrics rank emits tracking and info logs alongside returning reduced metrics."""
        tracking_calls = _patch_gather_env(
            monkeypatch, dp_rank=0, is_metrics_rank=True, peer_metrics={"log_probs": -3.0}
        )

        with caplog.at_level(logging.INFO, logger=_LOG_UTILS_LOGGER):
            reduced = log_utils.gather_log_data(
                "rollout", _make_args(trainer_model_id="alpha"), 3, {"log_probs": -1.0}
            )

        expected = {"alpha/rollout/log_probs": -2.0, "alpha/rollout/step": 3}
        assert reduced == expected
        assert tracking_calls == [(expected, "alpha/rollout/step")]
        assert _metric_summary_messages(caplog, "rollout 3:") == ["rollout 3: {'rollout/log_probs': -2.0}"]

    def test_dp_source_rank_without_metrics_rank_returns_reduced_metrics_without_logging(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A DP source rank that is not the metrics rank returns reduced metrics for callers without logging duplicates."""
        tracking_calls = _patch_gather_env(
            monkeypatch, dp_rank=0, is_metrics_rank=False, peer_metrics={"log_probs": -3.0}
        )

        with caplog.at_level(logging.INFO, logger=_LOG_UTILS_LOGGER):
            reduced = log_utils.gather_log_data("rollout", _make_args(), 3, {"log_probs": -1.0})

        assert reduced == {"rollout/log_probs": -2.0, "rollout/step": 3}
        assert tracking_calls == []
        assert _metric_summary_messages(caplog, "rollout 3:") == []

    def test_non_source_rank_returns_none_without_logging(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Non-source DP ranks participate in the gather, return None, and emit no metric logs."""
        tracking_calls = _patch_gather_env(monkeypatch, dp_rank=1, is_metrics_rank=False, peer_metrics=None)

        with caplog.at_level(logging.INFO, logger=_LOG_UTILS_LOGGER):
            reduced = log_utils.gather_log_data("rollout", _make_args(), 3, {"log_probs": -1.0})

        assert reduced is None
        assert tracking_calls == []
        assert _metric_summary_messages(caplog, "rollout 3:") == []


class TestLogPerfDataMetricsRank:
    @pytest.mark.parametrize("is_metrics_rank", [True, False], ids=["metrics_rank", "non_metrics_rank"])
    def test_forwards_is_metrics_rank_to_log_perf_data_raw(
        self, monkeypatch: pytest.MonkeyPatch, is_metrics_rank: bool
    ) -> None:
        """`log_perf_data` passes `is_metrics_rank` as `is_primary_rank` even when raw rank fields would say primary."""
        # default rank fields all match; only is_metrics_rank varies
        parallel_state = SimpleNamespace(
            tp=SimpleNamespace(rank=0),
            is_pp_last_stage=True,
            effective_dp_cp=SimpleNamespace(rank=0),
            is_metrics_rank=is_metrics_rank,
        )
        monkeypatch.setattr(log_utils, "get_parallel_state", lambda: parallel_state)
        recorded: list[dict] = []
        monkeypatch.setattr(log_utils.perf, "log_perf_data_raw", lambda **kwargs: recorded.append(kwargs))

        args = _make_args()

        def compute_fwd_flops(seq_lens: list[int]) -> float:
            return float(sum(seq_lens))

        def compute_train_flops(seq_lens: list[int]) -> float:
            return float(3 * sum(seq_lens))

        extra_metrics = {"perf/extra": 1.0}

        log_utils.log_perf_data(
            rollout_id=5,
            args=args,
            compute_total_fwd_flops=compute_fwd_flops,
            compute_total_train_flops=compute_train_flops,
            extra_metrics=extra_metrics,
        )

        assert recorded == [
            {
                "rollout_id": 5,
                "args": args,
                "is_primary_rank": is_metrics_rank,
                "compute_total_fwd_flops": compute_fwd_flops,
                "compute_total_train_flops": compute_train_flops,
                "extra_metrics": extra_metrics,
            }
        ]
