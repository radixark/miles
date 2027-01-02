import math
from collections.abc import Mapping
from typing import Any


def set_input_logprob_temperature(payload: dict[str, Any], temperature: float) -> None:
    """Request the same temperature scaling as the training-side scorer."""
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError(f"Invalid rollout temperature for input scoring: {temperature!r}")
    if temperature > 0 and temperature != 1.0:
        payload["input_logprob_temperature"] = temperature


def validate_input_logprob_temperature(payload: Mapping[str, Any], response: Mapping[str, Any]) -> None:
    expected = payload.get("input_logprob_temperature")
    if expected is None:
        return
    metadata = response.get("meta_info")
    actual = metadata.get("input_logprob_temperature") if isinstance(metadata, Mapping) else None
    if type(actual) not in (int, float) or not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=0):
        raise ValueError(
            f"SGLang input logprob temperature mismatch: requested {expected}, got {actual!r}. Check that the SGLang server and any intermediate router support input_logprob_temperature."
        )
