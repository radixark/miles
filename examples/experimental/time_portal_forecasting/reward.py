"""Brier reward for the forecasting example, and its rollout metrics."""

from collections.abc import Sequence
from statistics import fmean
from typing import Any

from miles.utils.types import Sample

_COUNTS = ("searches", "bash", "blocked", "bad_calls", "tool_errors", "cut_off")


def brier_reward(probability: float | None, outcome: int) -> float:
    """1 - (p - outcome)^2; no usable answer scores 0, the same as being certain and wrong."""
    if probability is None:
        return 0.0
    return 1.0 - (probability - outcome) ** 2


async def reward(args: Any, sample: Sample | list[Sample], **kwargs: Any) -> float | list[float]:
    """Miles custom reward. Session server v2 passes the list of samples one episode produced."""
    if isinstance(sample, list):
        return [brier_reward(s.metadata.get("forecast"), int(s.label)) for s in sample]
    return brier_reward(sample.metadata.get("forecast"), int(sample.label))


def forecast_metrics(rows: Sequence[tuple[dict[str, Any], int]]) -> dict[str, float]:
    """Summary of (metadata, outcome) pairs. An episode that failed midway has no ``forecast_*`` fields."""
    if not rows:
        return {}
    answered = [(m["forecast"], outcome) for m, outcome in rows if m.get("forecast") is not None]
    metrics = {"forecast/answered_frac": len(answered) / len(rows)}
    finished = [m for m, _ in rows if "forecast_counts" in m]
    if finished:
        metrics["forecast/turns"] = fmean(m["forecast_turns"] for m in finished)
        metrics["forecast/episode_s"] = fmean(m["forecast_episode_s"] for m in finished)
        metrics |= {f"forecast/{name}": fmean(m["forecast_counts"][name] for m in finished) for name in _COUNTS}
    if answered:
        metrics["forecast/brier"] = fmean((p - outcome) ** 2 for p, outcome in answered)
        # overconfidence shows here before it shows in the mean
        metrics["forecast/confident_wrong_frac"] = fmean(float(abs(p - outcome) >= 0.95) for p, outcome in answered)
    return metrics


def log_rollout(
    rollout_id: int,
    args: Any,
    samples: list[Sample],
    rollout_extra_metrics: dict[str, Any] | None,
    rollout_time: float,
) -> bool:
    """Add the forecast metrics to the ones Miles logs; returning False keeps Miles' own logging."""
    if rollout_extra_metrics is not None:
        rollout_extra_metrics.update(forecast_metrics([(s.metadata, int(s.label)) for s in samples]))
    return False
