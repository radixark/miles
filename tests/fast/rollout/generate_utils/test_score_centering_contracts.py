"""Validate score-centering sampling and candidate transport contracts."""

from copy import deepcopy

import numpy as np
import pytest
from tests.fast.fixtures.score_centering_fixtures import _args, _flat_output_top_logprobs, _turn
from tests.fast.fixtures.sglang_config_fixtures import make_sglang_config

from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data
from miles.rollout.generate_utils.rollout_topk_logprobs import (
    append_rollout_topk_logprobs,
    configure_rollout_topk_logprobs_request,
    pad_rollout_topk_logprobs,
    validate_rollout_topk_logprobs_sample,
)
from miles.rollout.session.samples.codec import COMPUTED_FIELDS, decode_samples_and_merge_input_sample, encode_samples
from miles.utils.retry_utils import NonRetryableError
from miles.utils.sampling_mask import RolloutSamplingMask
from miles.utils.score_centering import validate_score_centering_args
from miles.utils.types import Sample


@pytest.mark.parametrize("worker_type", [WorkerType.REGULAR, WorkerType.DECODE])
def test_score_centering_checks_dflash_thresholds_on_the_same_actor_group(worker_type: WorkerType) -> None:
    cfg = make_sglang_config(
        speculative_algorithm=None, speculative_accept_threshold_single=1.0, speculative_accept_threshold_acc=0.5
    )
    actor = cfg.models[0]

    def check(*models):
        validate_score_centering_args(_args(), sglang=cfg.model_copy(update={"models": list(models)}))

    def with_dflash_group(**thresholds):
        overrides = {"speculative_algorithm": "DFLASH", **thresholds}
        group = actor.server_groups[0].model_copy(update={"worker_type": worker_type, "overrides": overrides})
        return actor.model_copy(update={"server_groups": [actor.server_groups[0], group]})

    check(with_dflash_group(speculative_accept_threshold_acc=1.0))
    low_threshold = with_dflash_group()
    with pytest.raises(ValueError, match="threshold-acc"):
        check(low_threshold)
    with pytest.raises(ValueError, match="threshold-acc"):
        check(actor, low_threshold.model_copy(update={"name": "second"}))

    frozen = low_threshold.model_copy(update={"name": "eval", "update_weights": False})
    check(actor, frozen)
    with pytest.raises(ValueError, match="threshold-acc"):
        check(frozen, actor)


@pytest.mark.parametrize("field", ["rollout_topk_token_ids", "rollout_topk_log_probs", "rollout_log_probs"])
@pytest.mark.parametrize("ci_test", [False, True])
def test_missing_custom_producer_probabilities_fail_at_conversion(field: str, ci_test: bool) -> None:
    complete = _turn([0, 1], [2, 3], [0.5, 0.25])
    incomplete = deepcopy(complete)
    incomplete.index = 1
    setattr(incomplete, field, None)
    with pytest.raises(ValueError, match=rf"{field}.*sample_index=1"):
        convert_samples_to_train_data(_args(ci_test=ci_test), [complete, incomplete], {}, None, None)


def test_observation_padding_retry_and_disabled_wire() -> None:
    sample = _turn([0], [2, 3], [0.5, 0.25])
    pad_rollout_topk_logprobs(sample, 2)
    sample.tokens.extend([6, 6])
    sample.response_length += 2
    sample.rollout_log_probs.extend([0.0, 0.0])
    sample.loss_mask.extend([0, 0])
    validate_rollout_topk_logprobs_sample(sample, 3)
    sample.reset_for_retry()
    assert sample.rollout_topk_token_ids is None and sample.rollout_topk_log_probs is None
    old_fields = tuple(field for field in COMPUTED_FIELDS if not field.startswith("rollout_topk_"))
    assert encode_samples([Sample()], {}) == encode_samples([Sample()], {}, fields=old_fields)
    assert (
        decode_samples_and_merge_input_sample(encode_samples([Sample()], {}, fields=old_fields), Sample())
        .samples[0]
        .rollout_topk_token_ids
        is None
    )


@pytest.mark.parametrize("openai", [False, True])
def test_request_candidates_and_sampler_contract(openai: bool) -> None:
    request = {} if openai else {"sampling_params": {}}
    configure_rollout_topk_logprobs_request(_args(rollout_top_logprobs_num=128), request, openai=openai)
    assert request["top_logprobs" if openai else "top_logprobs_num"] == 128
    assert request["return_flat_raw_output_top_logprobs"] and request["return_flat_raw_top_logprobs_b64"]
    sampling = request if openai else request["sampling_params"]
    assert sampling["temperature"] == 0.7
    sampling["top_p"] = 0.9
    sampling["top_k"] = 64
    support = _args(rollout_top_logprobs_num=128, rollout_sampling_logprobs_mode="support")
    configure_rollout_topk_logprobs_request(support, request, openai=openai)
    assert request["sampling_logprobs_mode"] == "support"
    assert "top_logprobs" not in request and "top_logprobs_num" not in request
    assert "return_flat_raw_output_top_logprobs" not in request
    assert "return_flat_raw_top_logprobs_b64" not in request
    original = deepcopy(request)
    configure_rollout_topk_logprobs_request(
        _args(rollout_top_logprobs_num=0, rollout_sampling_logprobs_mode="support"), request, openai=openai
    )
    assert request == original


@pytest.mark.parametrize("openai", [False, True])
@pytest.mark.parametrize("mode", ["selected", "support"])
def test_rollout_args_override_client_candidate_fields(openai: bool, mode: str) -> None:
    field = "top_logprobs" if openai else "top_logprobs_num"
    request = {field: 5, "sampling_logprobs_mode": "selected" if mode == "support" else "support"}
    sampling = {"top_p": 0.9, "top_k": 2} if mode == "support" else {}
    if openai:
        request.update(sampling)
    else:
        request["sampling_params"] = sampling
    configure_rollout_topk_logprobs_request(
        _args(rollout_top_logprobs_num=3, rollout_sampling_logprobs_mode=mode), request, openai=openai
    )
    if mode == "support":
        assert request["sampling_logprobs_mode"] == "support"
        assert "top_logprobs" not in request and "top_logprobs_num" not in request
    else:
        assert request[field] == 3
        assert "sampling_logprobs_mode" not in request


@pytest.mark.parametrize(
    "constraint",
    [
        {"tool_choice": "required"},
        {"tool_choice": {"type": "function", "function": {"name": "test"}}},
        {"tools": [{"type": "function", "function": {"name": "test", "strict": True}}]},
        {"response_format": {"type": "json_object"}},
    ],
)
def test_implicit_openai_grammar_constraints_are_rejected(constraint: dict) -> None:
    with pytest.raises(ValueError):
        configure_rollout_topk_logprobs_request(_args(), constraint, openai=True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("rollout_temperature", 0),
        ("rollout_top_k", 129),
        ("rollout_top_logprobs_num", 0),
        ("score_centering_tis_clip", float("inf")),
        ("score_centering_mis_low", 6),
        ("use_tis", True),
        ("advantage_estimator", "gspo"),
        ("recompute_logprobs_via_prefill", True),
        ("sglang_speculative_algorithm", "EAGLE"),
        ("custom_convert_samples_to_train_data_path", "pkg.convert"),
    ],
)
def test_invalid_options_fail_early(field: str, value: object) -> None:
    args = _args(**{field: value})
    with pytest.raises(ValueError):
        validate_score_centering_args(args, sglang=args.sglang)


def test_dflash_is_accepted_with_exact_acceptance() -> None:
    args = _args(sglang_speculative_algorithm="DFLASH")
    validate_score_centering_args(args, sglang=args.sglang)
    args = _args(sglang_speculative_algorithm="DFLASH", sglang_speculative_accept_threshold_acc=0.5)
    with pytest.raises(ValueError, match="accept-threshold"):
        validate_score_centering_args(args, sglang=args.sglang)


@pytest.mark.parametrize("session", ["v1", "v2"])
@pytest.mark.parametrize("top_k", [21, 128])
def test_large_session_heads_can_use_sglang_router(session: str, top_k: int) -> None:
    args = _args(use_session_server=session, rollout_top_logprobs_num=top_k, router="sglang")
    validate_score_centering_args(args, sglang=args.sglang)


@pytest.mark.parametrize("session", ["v1", "v2"])
def test_standard_openai_head_size_can_use_sglang_router(session: str) -> None:
    args = _args(use_session_server=session, rollout_top_logprobs_num=20, router="sglang")
    validate_score_centering_args(args, sglang=args.sglang)


def test_large_native_heads_can_use_sglang_router() -> None:
    args = _args(use_session_server=None, rollout_top_logprobs_num=128, router="sglang")
    validate_score_centering_args(args, sglang=args.sglang)


@pytest.mark.parametrize("session", ["v1", "v2"])
def test_filtered_session_support_does_not_use_top_logprobs_router_cap(session: str) -> None:
    args = _args(
        use_session_server=session,
        router="sglang",
        rollout_top_logprobs_num=128,
        rollout_top_p=0.9,
        rollout_top_k=64,
        rollout_sampling_logprobs_mode="support",
        use_sampling_support_replay=True,
    )
    validate_score_centering_args(args, sglang=args.sglang)


def test_other_losses_do_not_require_score_centering_router() -> None:
    args = _args(loss_type="policy_loss", use_session_server="v2", rollout_top_logprobs_num=128, router="sglang")
    validate_score_centering_args(args, sglang=args.sglang)


def test_missing_or_mismatched_probabilities_fail_before_training() -> None:
    sample = _turn([0], [2, 3], [0.5, 0.25])
    sample.rollout_log_probs[0] -= 0.1
    with pytest.raises(ValueError, match="same sampler"):
        validate_rollout_topk_logprobs_sample(sample, 3)
    sample.rollout_topk_token_ids[1] = -1
    with pytest.raises(ValueError, match="Every trained token"):
        validate_rollout_topk_logprobs_sample(sample, 3)
    with pytest.raises(ValueError, match="output_top_logprobs"):
        append_rollout_topk_logprobs(Sample(response_length=1), {"output_token_logprobs": [(-1.0, 2, None)]}, 3)


_FLAT_ROWS = [
    [(-0.5, 2, "a"), (-1.5, 3, "b"), (-np.inf, 4, "c"), (-9.0, 5, "d")],
    [(-0.25, 3, "b"), (-2.0, 2, "a"), (-3.0, 6, "e"), (-np.inf, 7, None)],
]
_FLAT_SELECTED = [(row[0][0], row[0][1], None) for row in _FLAT_ROWS]


@pytest.mark.parametrize("k", [3, 4], ids=["truncated", "exact"])
def test_flat_output_top_logprobs_keep_each_rows_first_k_candidates(k: int) -> None:
    sample = Sample()

    append_rollout_topk_logprobs(
        sample, {"output_token_logprobs": _FLAT_SELECTED, **_flat_output_top_logprobs(_FLAT_ROWS)}, k
    )

    np.testing.assert_array_equal(
        sample.rollout_topk_token_ids, [[entry[1] for entry in row[:k]] for row in _FLAT_ROWS]
    )
    np.testing.assert_array_equal(
        sample.rollout_topk_log_probs, np.float32([[entry[0] for entry in row[:k]] for row in _FLAT_ROWS])
    )
    assert sample.rollout_topk_log_probs.dtype == np.float32


def test_nested_output_top_logprobs_are_rejected() -> None:
    nested = {"output_token_logprobs": _FLAT_SELECTED, "output_top_logprobs": _FLAT_ROWS}

    with pytest.raises(ValueError, match="base64 flat output top logprobs"):
        append_rollout_topk_logprobs(Sample(), nested, 4)


def test_an_engine_without_flat_output_top_logprobs_stops_the_rollout() -> None:
    """Every later response lacks the field too, so the rollout loop must not retry the group forever."""
    without_flat = {"output_token_logprobs": _FLAT_SELECTED}

    with pytest.raises(NonRetryableError):
        append_rollout_topk_logprobs(Sample(), without_flat, 4)


@pytest.mark.parametrize(
    ("edit", "k", "match"),
    [
        (lambda flat: flat | {"output_top_logprobs_null_prefix": 1}, 4, "every generated token"),
        (lambda flat: flat | {"output_top_logprobs_shape": [1, 8]}, 4, "every generated token"),
        (lambda flat: flat, 5, "fewer than --rollout-top-logprobs-num 5"),
        (lambda flat: {key: value for key, value in flat.items() if "_b64" not in key}, 4, "base64"),
    ],
    ids=["null-prefix", "row-count", "narrow", "json"],
)
def test_flat_output_top_logprobs_reject_incomplete_candidates(edit, k: int, match: str) -> None:
    flat = edit(_flat_output_top_logprobs(_FLAT_ROWS))
    with pytest.raises(ValueError, match=match):
        append_rollout_topk_logprobs(Sample(), {"output_token_logprobs": _FLAT_SELECTED, **flat}, k)


@pytest.mark.parametrize("mode", ["selected", "support"])
def test_zero_token_completion_accepts_missing_candidate_fields(mode: str) -> None:
    sample = Sample(response_length=0)
    append_rollout_topk_logprobs(sample, {}, 3, sampling_logprobs_mode=mode)
    assert sample.rollout_topk_token_ids.shape == (0, 3)
    assert sample.rollout_topk_log_probs.shape == (0, 3)


@pytest.mark.parametrize("width", [0, 3], ids=["empty-width", "full-width"])
def test_zero_token_completion_accepts_empty_flat_candidates(width: int) -> None:
    # an empty flat response has no rows to be short of, whatever width it reports
    flat = _flat_output_top_logprobs([]) | {"output_top_logprobs_shape": [0, width]}
    sample = Sample(response_length=0)
    append_rollout_topk_logprobs(sample, {"output_token_logprobs": [], **flat}, 3)
    assert sample.rollout_topk_token_ids.shape == (0, 3)
    assert sample.rollout_topk_log_probs.shape == (0, 3)


@pytest.mark.parametrize("support", [False, True])
@pytest.mark.parametrize("candidates", [[2, 2, -1], [-1, 3, 3], [2, 3, 2]])
def test_duplicate_candidates_are_rejected(support: bool, candidates: list[int]) -> None:
    sample = _turn([0], [2, 3], [0.5, 0.25])
    sample.rollout_topk_token_ids[:] = candidates
    if support:
        sample.rollout_sampling_mask = RolloutSamplingMask.from_mask_list([[2, 3], [2, 3]])
    with pytest.raises(ValueError, match="Duplicate.*candidate token IDs"):
        validate_rollout_topk_logprobs_sample(sample, 3)


@pytest.mark.parametrize("candidates", [[2, 3, -1], [-1, 3, 2], [-1, 2, -1], [-1, -1, -1]])
def test_candidate_validation_preserves_order_and_allows_repeated_padding(candidates: list[int]) -> None:
    sample = _turn([0], [2, 3], [0.5, 0.25])
    sample.rollout_topk_token_ids[:] = candidates
    sample.rollout_topk_log_probs[:] = [
        -np.inf if token == -1 else np.log(0.5 if token == 2 else 0.25) for token in candidates
    ]
    if all(token == -1 for token in candidates):
        sample.loss_mask = [0, 0]
    original_ids = sample.rollout_topk_token_ids.copy()
    original_logps = sample.rollout_topk_log_probs.copy()
    validate_rollout_topk_logprobs_sample(sample, 3)
    np.testing.assert_array_equal(sample.rollout_topk_token_ids, original_ids)
    np.testing.assert_array_equal(sample.rollout_topk_log_probs, original_logps)


@pytest.mark.parametrize(
    "field",
    [
        "use_tis",
        "custom_tis_function_path",
        "use_opsm",
        "true_on_policy_mode",
        "recompute_logprobs_via_prefill",
        "custom_pg_loss_reducer_function_path",
        "multi_lora",
        "use_opd",
        "custom_convert_samples_to_train_data_path",
    ],
)
def test_missing_declared_compatibility_field_is_rejected(field: str) -> None:
    """Missing known compatibility fields cannot silently disable validation."""
    args = _args()
    delattr(args, field)
    with pytest.raises(AttributeError, match=field):
        validate_score_centering_args(args, sglang=args.sglang)
