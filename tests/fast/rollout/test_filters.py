from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])

import warnings
from argparse import Namespace

import pytest

from miles.rollout.filter_hub import dynamic_sampling_filters
from miles.rollout.filter_hub.base_types import DynamicFilterOutput, FilterOutput, MetricGatherer, iter_samples
from miles.rollout.filter_hub.common_filters import (
    apply_aborted_filter,
    apply_missing_reward_filter,
    apply_preput_filters,
    apply_reward_nonzero_std_filter,
    group_staleness,
    group_weight_version_stats,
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
            FilterOutput(keep=False, reason="group_has_aborted_unknown"),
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
            FilterOutput(keep=False, reason="group_has_aborted_unknown"),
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

    assert output == FilterOutput(keep=False, reason="group_has_aborted_unknown")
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

    assert output == FilterOutput(keep=False, reason="group_has_aborted_unknown")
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


def test_an_aborted_group_drops_under_the_cause_its_first_aborted_sample_recorded():
    infra = make_sample(reward=None, status=Sample.Status.ABORTED)
    infra.metadata = {"exit_status": "SandboxUnavailable"}
    later = make_sample(reward=None, status=Sample.Status.ABORTED)
    later.metadata = {"exit_status": "NoModelCalls"}

    output = apply_aborted_filter(Namespace(), [make_sample(), [infra, later]])

    assert output == FilterOutput(keep=False, reason="group_has_aborted_SandboxUnavailable")
