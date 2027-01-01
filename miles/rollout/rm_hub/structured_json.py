"""Rule-based reward for structured (JSON) outputs.

Grades whether a model response is valid JSON that matches an expected target
object carried in the sample label. This is the signal most structured-output RL
tasks need -- tool/function calling, API-argument generation, and information
extraction -- where correctness is "did the model emit the right object", not a
single string answer, and a dense partial-credit signal trains better than a
hard 0/1.

The expected target comes from ``label`` (a JSON string, or an already-parsed
object). Scoring mode is read from the sample metadata key ``json_match_mode``:

- ``"f1"`` (default): field-level F1 over the flattened leaf paths of the
  expected and predicted objects, so a partially correct object earns partial
  credit (order-invariant for object keys, position-sensitive for arrays).
- ``"exact"``: 1.0 iff the predicted object equals the expected object, else 0.0.
- ``"keys"``: fraction of the expected object's top-level keys present in the
  prediction, ignoring values.

When the label is empty/None the reward is validity-only: 1.0 if the response
parses as JSON, else 0.0 (a pure "emit well-formed JSON" signal).

Only :func:`json.loads` is used to interpret model text, so grading can never
execute model-provided content.
"""

import json
from typing import Any

_VALID_MODES = ("f1", "exact", "keys")


def _extract_json(text: Any) -> Any | None:
    """Return the JSON value embedded in ``text``, or ``None`` if there is none.

    Tries, in order: a fenced ```json ... ``` (or bare ``` ... ```) block, the
    whole string, then the first balanced ``{...}`` / ``[...]`` span. Prose around
    the JSON (e.g. reasoning text) is ignored.
    """
    if text is None:
        return None
    if not isinstance(text, str):
        # Already a parsed structure (e.g. a label passed as a dict/list).
        return text

    candidates = []
    fence = _extract_fenced_block(text)
    if fence is not None:
        candidates.append(fence)
    candidates.append(text.strip())
    span = _extract_balanced_span(text)
    if span is not None:
        candidates.append(span)

    for candidate in candidates:
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except (ValueError, TypeError):
            continue
    return None


def _extract_fenced_block(text: str) -> str | None:
    start = text.find("```")
    if start < 0:
        return None
    body_start = text.find("\n", start)
    if body_start < 0:
        return None
    end = text.find("```", body_start + 1)
    if end < 0:
        return None
    return text[body_start + 1 : end].strip()


def _extract_balanced_span(text: str) -> str | None:
    opens = {"{": "}", "[": "]"}
    start = -1
    for index, char in enumerate(text):
        if char in opens:
            start = index
            break
    if start < 0:
        return None

    closer = opens[text[start]]
    opener = text[start]
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _normalize_scalar(value: Any) -> tuple[str, Any]:
    # Tag each scalar with its kind. Without the tag, Python would treat True == 1 == 1.0
    # (with equal hashes) and conflate them in the leaf set. Numbers are unified so 1 and
    # 1.0 match; booleans, strings and null stay distinct.
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("num", float(value))
    if value is None:
        return ("null", None)
    if isinstance(value, str):
        return ("str", value)
    return ("other", value)


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten a JSON value into a mapping of leaf path -> normalized scalar."""
    if isinstance(obj, dict):
        leaves: dict[str, Any] = {}
        for key, value in obj.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            leaves.update(_flatten(value, child))
        return leaves
    if isinstance(obj, list):
        leaves = {}
        for index, value in enumerate(obj):
            leaves.update(_flatten(value, f"{prefix}[{index}]"))
        return leaves
    return {prefix: _normalize_scalar(obj)}


def _f1(expected: Any, predicted: Any) -> float:
    exp = _flatten(expected)
    pred = _flatten(predicted)
    if not exp:
        return 1.0 if not pred else 0.0
    if not pred:
        return 0.0
    correct = len(set(exp.items()) & set(pred.items()))
    if correct == 0:
        return 0.0
    precision = correct / len(pred)
    recall = correct / len(exp)
    return 2 * precision * recall / (precision + recall)


def _keys(expected: Any, predicted: Any) -> float:
    if not isinstance(expected, dict) or not expected:
        # Only objects have top-level keys; fall back to exact for anything else.
        return 1.0 if expected == predicted else 0.0
    expected_keys = set(expected)
    predicted_keys = set(predicted) if isinstance(predicted, dict) else set()
    return len(expected_keys & predicted_keys) / len(expected_keys)


def compute_structured_json_reward(response: str, label: Any, metadata: dict | None = None) -> float:
    mode = (metadata or {}).get("json_match_mode", "f1")
    if mode not in _VALID_MODES:
        raise ValueError(f"Unknown json_match_mode {mode!r}; expected one of {_VALID_MODES}.")

    predicted = _extract_json(response)
    if predicted is None:
        return 0.0

    # No label -> validity-only reward (the response parsed as JSON).
    if label is None or (isinstance(label, str) and not label.strip()):
        return 1.0

    expected = _extract_json(label)
    if expected is None:
        # Label is a plain scalar (e.g. "42"); compare against it directly.
        expected = label

    if mode == "exact":
        return 1.0 if _flatten(expected) == _flatten(predicted) else 0.0
    if mode == "keys":
        return _keys(expected, predicted)
    return _f1(expected, predicted)
