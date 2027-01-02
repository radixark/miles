from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])

import warnings
from argparse import Namespace

import pytest

from miles.rollout.filter_hub import dynamic_sampling_filters
from miles.rollout.filter_hub.base_types import DynamicFilterOutput, FilterOutput, MetricGatherer, iter_samples
from miles.rollout.filter_hub.common_filters import (
    VersionWindowRejection,
    apply_aborted_filter,
    apply_missing_reward_filter,
    apply_preput_filters,
    apply_reward_nonzero_std_filter,
    group_staleness,
    group_weight_version_stats,
    version_window_rejection,
)
from miles.rollout.session.errors import FORCING_REFUSED_TURNS_KEY
from miles.utils.function_registry import load_function
from miles.utils.types import Sample, WeightVersionSpan, WeightVersionsPerCall


def make_sample(
    *,
    reward=1.0,
    status=Sample.Status.COMPLETED,
    weight_versions=(),
) -> Sample:
    return Sample(
        reward=reward,
        status=status,
        weight_versions=[
            WeightVersionsPerCall(spans=[WeightVersionSpan(version=version, abs_start=0, abs_end=1)])
            for version in weight_versions
        ],
    )


def test_dynamic_filter_output_is_a_compatibility_alias():
    assert DynamicFilterOutput is FilterOutput


@pytest.mark.parametrize(
    ("legacy_name", "canonical"),
    [
        ("check_no_aborted", apply_aborted_filter),
        ("check_reward_nonzero_std", apply_reward_nonzero_std_filter),
    ],
)
def test_legacy_filters_forward_without_runtime_deprecation_warnings(monkeypatch, legacy_name, canonical):
    legacy = load_function(f"miles.rollout.filter_hub.dynamic_sampling_filters.{legacy_name}")
    assert legacy.__name__ == legacy_name
    assert canonical.__name__ in legacy.__deprecated__
    assert not hasattr(canonical, "__deprecated__")

    args, samples, extra = (
        Namespace(length_penalty_coeff=0.0, length_penalty_min_tokens=1, reward_key=None),
        [make_sample()],
        object(),
    )
    result = FilterOutput(keep=False, reason="unchanged")

    def replacement(forwarded_args, forwarded_samples, **kwargs):
        assert forwarded_args is args
        assert forwarded_samples is samples
        assert kwargs == {"extra": extra}
        return result

    monkeypatch.setattr(dynamic_sampling_filters, canonical.__name__, replacement)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert legacy(args, samples, extra=extra) is result

    error = ValueError("filter failed")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(dynamic_sampling_filters, canonical.__name__, fail)
    with pytest.raises(ValueError) as raised:
        legacy(args=args, samples=samples, extra=extra)
    assert raised.value is error


@pytest.mark.parametrize(
    ("legacy_name", "samples", "expected"),
    [
        ("check_no_aborted", [make_sample()], FilterOutput(keep=True)),
        (
            "check_no_aborted",
            [[make_sample(status=Sample.Status.ABORTED)]],
            FilterOutput(keep=False, reason="group_has_aborted"),
        ),
        (
            "check_reward_nonzero_std",
            [make_sample(reward=1.0), make_sample(reward=2.0)],
            FilterOutput(keep=True),
        ),
        (
            "check_reward_nonzero_std",
            [[make_sample(reward=1.0), make_sample(reward=1.0)]],
            FilterOutput(keep=False, reason="zero_std_1.0"),
        ),
    ],
)
def test_legacy_filters_preserve_structured_results(legacy_name, samples, expected):
    legacy = load_function(f"miles.rollout.filter_hub.dynamic_sampling_filters.{legacy_name}")
    result = legacy(
        Namespace(length_penalty_coeff=0.0, length_penalty_min_tokens=1, reward_key=None), samples, ignored=True
    )
    assert isinstance(result, DynamicFilterOutput)
    assert result == expected


def test_iter_samples_preserves_flat_and_mixed_nested_order():
    samples = [Sample(index=index) for index in range(4)]

    assert list(iter_samples(samples)) == samples
    assert list(iter_samples([samples[0], samples[1:3], samples[3]])) == samples


@pytest.mark.parametrize(
    ("filter_fn", "group", "expected"),
    [
        (
            apply_aborted_filter,
            [make_sample(status=Sample.Status.ABORTED)],
            FilterOutput(keep=False, reason="group_has_aborted"),
        ),
        (
            apply_missing_reward_filter,
            [make_sample(reward=None)],
            FilterOutput(keep=False, reason="group_has_missing_reward"),
        ),
    ],
)
def test_common_filters_return_structured_drop(filter_fn, group, expected):
    assert (
        filter_fn(
            Namespace(length_penalty_coeff=0.0, length_penalty_min_tokens=1, reward_key=None), group, ignored=True
        )
        == expected
    )


@pytest.mark.parametrize("reward", [None, 1.0], ids=["missing-reward", "numeric-reward"])
def test_preput_aborted_wins_before_missing_reward_and_dynamic_filter(reward):
    custom_calls = []

    def dynamic_filter(*args, **kwargs):
        custom_calls.append((args, kwargs))
        return True

    output = apply_preput_filters(
        Namespace(length_penalty_coeff=0.0, length_penalty_min_tokens=1, reward_key=None),
        dynamic_filter,
        [make_sample(reward=reward, status=Sample.Status.ABORTED)],
    )

    assert output == FilterOutput(keep=False, reason="group_has_aborted")
    assert custom_calls == []


def test_preput_counts_forcing_refusals_of_the_aborted_group_it_drops():
    """A refused session's sample is aborted, so its turns are counted before the aborted filter drops the group."""
    gatherer = MetricGatherer()
    refused = make_sample(reward=None, status=Sample.Status.ABORTED)
    refused.metadata[FORCING_REFUSED_TURNS_KEY] = 2

    output = apply_preput_filters(
        Namespace(length_penalty_coeff=0.0, length_penalty_min_tokens=1, reward_key=None),
        lambda *args, **kwargs: True,
        [refused, make_sample()],
        metric_gatherer=gatherer,
    )

    assert output == FilterOutput(keep=False, reason="group_has_aborted")
    assert gatherer.collect()["rollout/r3/forcing_refused_turns"] == 2


@pytest.mark.parametrize(
    ("reward_key", "group"),
    [
        (None, [make_sample(reward=None)]),
        ("score", [make_sample(reward={"score": None})]),
        (None, [make_sample(), [make_sample(reward=None)]]),
    ],
    ids=["raw", "selected", "nested"],
)
def test_preput_missing_reward_wins_before_dynamic_filter(reward_key, group):
    custom_calls = []

    def dynamic_filter(*args, **kwargs):
        custom_calls.append((args, kwargs))
        return True

    output = apply_preput_filters(
        Namespace(length_penalty_coeff=0.0, length_penalty_min_tokens=1, reward_key=reward_key),
        dynamic_filter,
        group,
    )

    assert output == FilterOutput(keep=False, reason="group_has_missing_reward")
    assert custom_calls == []


def test_preput_counts_raw_reward_only_for_groups_the_dynamic_filter_decides_on():
    """A group the dynamic filter drops is a generation result; an aborted or unscored group is not."""
    args = Namespace(length_penalty_coeff=0.0, length_penalty_min_tokens=1, reward_key=None)
    gatherer = MetricGatherer()
    groups = [
        [make_sample(reward=1.0), make_sample(reward=None, status=Sample.Status.ABORTED)],
        [make_sample(reward=1.0), make_sample(reward=None)],
        [make_sample(reward=0.0), make_sample(reward=0.0)],
        [make_sample(reward=1.0), make_sample(reward=0.0)],
    ]

    outputs = [
        apply_preput_filters(args, apply_reward_nonzero_std_filter, group, metric_gatherer=gatherer)
        for group in groups
    ]

    assert [bool(output.keep) for output in outputs] == [False, False, False, True]
    assert gatherer.collect()["rollout/raw_reward"] == 0.25


def test_preput_selected_reward_missing_key_propagates():
    custom_calls = []

    def dynamic_filter(*args, **kwargs):
        custom_calls.append((args, kwargs))
        return True

    with pytest.raises(KeyError, match="score"):
        apply_preput_filters(
            Namespace(length_penalty_coeff=0.0, length_penalty_min_tokens=1, reward_key="score"),
            dynamic_filter,
            [make_sample(reward={"other": 1.0})],
        )

    assert custom_calls == []


def test_preput_preserves_filter_output_identity():
    output = FilterOutput(keep=False, reason="custom_reason")

    assert (
        apply_preput_filters(
            Namespace(length_penalty_coeff=0.0, length_penalty_min_tokens=1, reward_key=None),
            lambda *args, **kwargs: output,
            [make_sample()],
        )
        is output
    )


def test_preput_normalizes_legacy_false():
    output = apply_preput_filters(
        Namespace(length_penalty_coeff=0.0, length_penalty_min_tokens=1, reward_key=None),
        lambda *args, **kwargs: False,
        [make_sample()],
    )

    assert output == FilterOutput(keep=False)


def test_preput_passes_kwargs_and_returns_keep_output():
    args = Namespace(length_penalty_coeff=0.0, length_penalty_min_tokens=1, reward_key=None)
    group = [make_sample()]
    marker = object()
    calls = []

    def dynamic_filter(received_args, received_group, **kwargs):
        calls.append((received_args, received_group, kwargs))
        return FilterOutput(keep=True)

    output = apply_preput_filters(
        args,
        dynamic_filter,
        group,
        marker=marker,
    )

    assert output == FilterOutput(keep=True)
    assert calls == [(args, group, {"marker": marker})]


def test_preput_propagates_dynamic_filter_exception():
    def dynamic_filter(*args, **kwargs):
        raise RuntimeError("dynamic filter failed")

    with pytest.raises(RuntimeError, match="dynamic filter failed"):
        apply_preput_filters(
            Namespace(length_penalty_coeff=0.0, length_penalty_min_tokens=1, reward_key=None),
            dynamic_filter,
            [make_sample()],
        )


def test_group_staleness_uses_oldest_version_across_nested_samples():
    group = [
        make_sample(weight_versions=("9",)),
        [make_sample(weight_versions=("4", "8")), make_sample(weight_versions=())],
    ]

    assert group_staleness(group, current_version=10) == 6
    assert group_staleness(group, current_version=None) is None
    assert group_staleness([make_sample()], current_version=10) is None
    assert group_staleness([make_sample(weight_versions=("12",))], current_version=10) == -2


def _turns(*versions: str | tuple[str, ...]) -> Sample:
    """One sample, one generation call per argument; a tuple is a call whose weights changed mid-decode."""
    sample, pos = Sample(reward=1.0, status=Sample.Status.COMPLETED), 0
    for call in versions:
        spans = []
        for version in (call,) if isinstance(call, str) else call:
            spans.append(WeightVersionSpan(version=version, abs_start=pos, abs_end=pos + 1))
            pos += 1
        sample.weight_versions.append(WeightVersionsPerCall(spans=spans))
    return sample


class TestVersionWindowRejection:
    """Off-policy steps S = 3 and span 4, the setting of the Tunix reference this rule matches."""

    @pytest.mark.parametrize(
        "group, expected",
        [
            pytest.param([_turns("3", "7"), _turns("7")], None, id="oldest_lag_7_newest_fresh"),
            pytest.param([_turns("6", "10"), _turns("10")], None, id="span_exactly_at_the_limit"),
            pytest.param([_turns("7"), _turns("7")], None, id="newest_lag_exactly_s"),
            pytest.param([_turns("7", "7"), _turns("7")], None, id="same_version_in_consecutive_turns"),
            pytest.param([_turns(("8", "9")), _turns("9")], None, id="weights_changed_inside_one_turn"),
            pytest.param([_turns("2", "7"), _turns("7")], VersionWindowRejection.VERSION_SPAN, id="span_5"),
            pytest.param([_turns("7"), [_turns("2")]], VersionWindowRejection.VERSION_SPAN, id="span_across_nested"),
            pytest.param([_turns("6"), _turns("6")], VersionWindowRejection.NEWEST_LAG, id="newest_lag_4"),
            pytest.param([_turns("11"), _turns("11")], VersionWindowRejection.NEWEST_LAG, id="newer_than_current"),
            pytest.param(
                [_turns("8", "7"), _turns("8")],
                VersionWindowRejection.VERSION_REGRESSION,
                id="regression_across_turns",
            ),
            pytest.param(
                [_turns(("9", "8")), _turns("9")], VersionWindowRejection.VERSION_REGRESSION, id="regression_in_turn"
            ),
        ],
    )
    def test_the_span_rule(self, group, expected):
        """Every trajectory non-decreasing, group max - min <= span, group max in [current - S, current]."""
        assert version_window_rejection(group, current_version=10, max_staleness=3, max_version_span=4) == expected

    def test_two_samples_out_of_order_with_each_other_are_not_a_regression(self):
        """Monotonicity is per trajectory: a sibling that started later may carry newer versions."""
        group = [_turns("9"), _turns("7", "8")]

        assert version_window_rejection(group, current_version=10, max_staleness=3, max_version_span=4) is None

    @pytest.mark.parametrize(
        "group, expected",
        [
            pytest.param([_turns("7"), _turns("10")], None, id="oldest_lag_at_the_limit"),
            pytest.param([_turns("3", "7"), _turns("7")], VersionWindowRejection.STALENESS, id="oldest_lag_7"),
            pytest.param([_turns("8", "7"), _turns("8")], None, id="regression_is_not_judged"),
            pytest.param([_turns("11")], None, id="newer_than_current_is_kept"),
        ],
    )
    def test_without_a_span_the_oldest_version_rule_is_unchanged(self, group, expected):
        assert version_window_rejection(group, current_version=10, max_staleness=3, max_version_span=None) == expected

    @pytest.mark.parametrize("max_version_span", [None, 4])
    def test_nothing_to_judge_keeps_the_group(self, max_version_span):
        """No staleness limit, no current version, or no numeric version: the default buffer keeps the group."""
        old = [_turns("1"), _turns("1")]
        unversioned = [make_sample(), make_sample(weight_versions=("default",))]

        for group, current_version, max_staleness in ((old, 10, None), (old, None, 3), (unversioned, 10, 0)):
            assert (
                version_window_rejection(
                    group,
                    current_version=current_version,
                    max_staleness=max_staleness,
                    max_version_span=max_version_span,
                )
                is None
            )


def test_group_weight_version_stats_preserve_sample_and_token_populations():
    first = make_sample()
    first.weight_versions = [
        WeightVersionsPerCall(
            spans=[
                WeightVersionSpan(version="4", abs_start=2, abs_end=5),
                WeightVersionSpan(version="6", abs_start=5, abs_end=6),
            ]
        )
    ]
    second = make_sample(weight_versions=("not-numeric",))

    stats = group_weight_version_stats([first, [second]])

    assert stats.sample_count == 2
    assert stats.versioned_sample_count == 1
    assert stats.versioned_token_count == 4
    assert stats.oldest_lag(current_version=10) == 6
    assert stats.newest_lag(current_version=10) == 4
    assert stats.token_weighted_lag(current_version=10) == 5.5
    assert stats.oldest_lag(current_version=None) is None
    assert stats.token_weighted_lag(current_version=None) is None
