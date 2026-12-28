import json

import pytest

from miles.rollout.rm_hub.structured_json import compute_structured_json_reward


def test_exact_object_scores_one_in_f1_mode():
    label = json.dumps({"name": "ada", "age": 36})
    response = '{"name": "ada", "age": 36}'
    assert compute_structured_json_reward(response, label) == 1.0


def test_json_is_extracted_from_surrounding_prose_and_fences():
    label = {"city": "Paris", "country": "France"}
    response = 'Here is the answer:\n```json\n{"city": "Paris", "country": "France"}\n```\nDone.'
    assert compute_structured_json_reward(response, label) == 1.0


def test_json_extracted_without_a_fence():
    label = json.dumps({"a": 1})
    response = 'reasoning... the result is {"a": 1} and that\'s it'
    assert compute_structured_json_reward(response, label) == 1.0


def test_f1_gives_partial_credit_for_partially_correct_object():
    label = json.dumps({"a": 1, "b": 2, "c": 3, "d": 4})
    response = json.dumps({"a": 1, "b": 2, "c": 999, "e": 5})
    # 2 correct leaves (a, b); precision 2/4, recall 2/4 -> F1 0.5
    assert compute_structured_json_reward(response, label) == pytest.approx(0.5)


def test_f1_is_order_invariant_for_object_keys():
    label = json.dumps({"a": 1, "b": 2})
    response = json.dumps({"b": 2, "a": 1})
    assert compute_structured_json_reward(response, label) == 1.0


def test_nested_and_list_paths_are_scored():
    label = {"user": {"name": "ada"}, "tags": ["x", "y"]}
    response = json.dumps({"user": {"name": "ada"}, "tags": ["x", "z"]})
    # leaves: user.name (ok), tags[0]=x (ok), tags[1] y vs z (wrong) -> 2/3 each way -> F1 2/3
    assert compute_structured_json_reward(response, label) == pytest.approx(2 / 3)


def test_int_and_float_are_treated_as_equal():
    label = json.dumps({"n": 1})
    response = json.dumps({"n": 1.0})
    assert compute_structured_json_reward(response, label) == 1.0


def test_booleans_are_not_equal_to_numbers():
    label = json.dumps({"flag": True})
    response = json.dumps({"flag": 1})
    assert compute_structured_json_reward(response, label) == 0.0


def test_invalid_json_scores_zero():
    label = json.dumps({"a": 1})
    assert compute_structured_json_reward("not json at all", label) == 0.0
    assert compute_structured_json_reward('{"a": 1', label) == 0.0


def test_exact_mode_is_strict():
    label = json.dumps({"a": 1, "b": 2})
    assert compute_structured_json_reward('{"a": 1, "b": 2}', label, {"json_match_mode": "exact"}) == 1.0
    assert compute_structured_json_reward('{"a": 1}', label, {"json_match_mode": "exact"}) == 0.0


def test_keys_mode_ignores_values():
    label = json.dumps({"a": 1, "b": 2, "c": 3})
    response = json.dumps({"a": 999, "b": 999})  # right keys, wrong values
    assert compute_structured_json_reward(response, label, {"json_match_mode": "keys"}) == pytest.approx(2 / 3)


def test_empty_label_is_validity_only():
    assert compute_structured_json_reward('{"anything": 1}', "") == 1.0
    assert compute_structured_json_reward('{"anything": 1}', None) == 1.0
    assert compute_structured_json_reward("still not json", "") == 0.0


def test_scalar_label_is_compared_directly():
    assert compute_structured_json_reward("42", "42") == 1.0
    assert compute_structured_json_reward("41", "42") == 0.0


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        compute_structured_json_reward("{}", "{}", {"json_match_mode": "bogus"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
