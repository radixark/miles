from argparse import Namespace
from dataclasses import dataclass
from enum import Enum
from itertools import pairwise

import torch

from miles.rollout.filter_hub.base_types import FilterOutput, MetricGatherer, call_dynamic_filter, iter_samples
from miles.rollout.reward_shaping import apply_length_penalty, is_correct_reward
from miles.utils.types import Sample, compute_numeric_versions_of_spans

Group = list[Sample | list[Sample]]


@dataclass(frozen=True)
class GroupWeightVersionStats:
    sample_count: int
    versioned_sample_count: int
    versioned_token_count: int
    token_version_sum: int
    oldest_version: int | None
    newest_version: int | None

    def oldest_lag(self, current_version: int | None) -> int | None:
        if self.oldest_version is None or current_version is None:
            return None
        return current_version - self.oldest_version

    def newest_lag(self, current_version: int | None) -> int | None:
        if self.newest_version is None or current_version is None:
            return None
        return current_version - self.newest_version

    def token_weighted_lag(self, current_version: int | None) -> float | None:
        if current_version is None or self.versioned_token_count == 0:
            return None
        return current_version - self.token_version_sum / self.versioned_token_count


def group_weight_version_stats(group: Group) -> GroupWeightVersionStats:
    sample_count = 0
    versioned_sample_count = 0
    versioned_token_count = 0
    token_version_sum = 0
    oldest_version = None
    newest_version = None

    for sample in iter_samples(group):
        sample_count += 1
        sample_has_version = False
        for span in sample.all_weight_version_spans:
            if not str(span.version).isdigit():
                continue
            version = int(span.version)
            token_count = span.abs_end - span.abs_start
            versioned_token_count += token_count
            token_version_sum += version * token_count
            oldest_version = version if oldest_version is None else min(oldest_version, version)
            newest_version = version if newest_version is None else max(newest_version, version)
            sample_has_version = True
        versioned_sample_count += int(sample_has_version)

    return GroupWeightVersionStats(
        sample_count=sample_count,
        versioned_sample_count=versioned_sample_count,
        versioned_token_count=versioned_token_count,
        token_version_sum=token_version_sum,
        oldest_version=oldest_version,
        newest_version=newest_version,
    )


def apply_preput_filters(
    args: Namespace, dynamic_filter, samples: Group, *, metric_gatherer: MetricGatherer | None = None, **kwargs
) -> FilterOutput:
    if metric_gatherer is not None:
        # Before the aborted filter, which drops a refused session's group.
        metric_gatherer.on_forcing_refusals(samples)
    output = apply_aborted_filter(args, samples, **kwargs)
    if not output.keep:
        return output

    output = apply_missing_reward_filter(args, samples, **kwargs)
    if not output.keep:
        return output

    # raw_reward covers the groups the dynamic filter decides on, kept or dropped; an aborted or unscored
    # group is an infrastructure loss, not a generation result.
    if metric_gatherer is not None:
        metric_gatherer.on_group_before_dynamic_filter(args, samples)
    return call_dynamic_filter(dynamic_filter, args, samples, **kwargs)


def apply_aborted_filter(args: Namespace, samples: Group, **kwargs) -> FilterOutput:
    """Reject entire group if any sample was aborted (e.g. env timeout, Docker crash)."""
    if any(sample.status == Sample.Status.ABORTED for sample in iter_samples(samples)):
        return FilterOutput(keep=False, reason="group_has_aborted")
    return FilterOutput(keep=True)


def apply_missing_reward_filter(args: Namespace, samples: Group, **kwargs) -> FilterOutput:
    if any(sample.reward is None or sample.get_reward_value(args) is None for sample in iter_samples(samples)):
        return FilterOutput(keep=False, reason="group_has_missing_reward")
    return FilterOutput(keep=True)


def apply_reward_nonzero_std_filter(args, samples: list[Sample | list[Sample]], **kwargs):
    flat_samples = list(iter_samples(samples))
    rewards = [sample.get_reward_value(args) for sample in flat_samples]
    length_only = args.length_penalty_coeff > 0 and all(is_correct_reward(reward) for reward in rewards)
    # Filtering happens on a complete prompt group, before train-data conversion.
    rewards = apply_length_penalty(args, flat_samples, rewards, [list(range(len(flat_samples)))])
    keep = torch.tensor(rewards, dtype=torch.float64).std() > 1e-8
    if length_only:
        # Ignore negligible length-only signals; mixed correctness keeps the existing filter.
        keep = keep and max(rewards) - min(rewards) > 1e-6
    return FilterOutput(
        keep=keep,
        reason=None if keep else f"zero_std_{round(rewards[0], 1)}",
    )


def group_staleness(group: Group, current_version: int | None) -> int | None:
    return group_weight_version_stats(group).oldest_lag(current_version)


class VersionWindowRejection(str, Enum):
    STALENESS = "staleness"
    VERSION_REGRESSION = "version_regression"
    VERSION_SPAN = "version_span"
    NEWEST_LAG = "newest_lag"


def version_window_rejection(
    group: Group, *, current_version: int | None, max_staleness: int | None, max_version_span: int | None
) -> VersionWindowRejection | None:
    """Why training may not use ``group`` at ``current_version``, or None when it may.

    Only numeric generated-token versions are judged; a group without any is kept.

    - ``max_version_span`` None: the oldest version is at most ``max_staleness`` behind ``current_version``.
    - ``max_version_span`` set: each sample's versions never decrease in generation order, the group's newest
      minus oldest version is at most ``max_version_span``, and the newest version is in
      ``[current_version - max_staleness, current_version]``. This is Tunix's ``off_policy_steps`` /
      ``max_version_span`` admission rule.
    """
    if max_staleness is None or current_version is None:
        return None
    stats = group_weight_version_stats(group)
    if stats.oldest_version is None:
        return None
    if max_version_span is None:
        return VersionWindowRejection.STALENESS if stats.oldest_lag(current_version) > max_staleness else None
    if any(_versions_decrease(sample) for sample in iter_samples(group)):
        return VersionWindowRejection.VERSION_REGRESSION
    if stats.newest_version - stats.oldest_version > max_version_span:
        return VersionWindowRejection.VERSION_SPAN
    if not 0 <= stats.newest_lag(current_version) <= max_staleness:
        return VersionWindowRejection.NEWEST_LAG
    return None


def _versions_decrease(sample: Sample) -> bool:
    """Whether a version is older than one generated before it, e.g. after weights were rolled back mid-sample."""
    versions = compute_numeric_versions_of_spans(sample.all_weight_version_spans)
    return any(earlier > later for earlier, later in pairwise(versions))
