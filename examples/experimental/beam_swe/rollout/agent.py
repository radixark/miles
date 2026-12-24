"""Validate binary SWE verifier rewards without imputing infrastructure failures."""

import math


def _reward(metadata):
    if metadata.get("status") != "completed":
        raise ValueError("Missing successful verifier execution; refusing a fabricated reward")
    reward = metadata.get("reward")
    if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(reward):
        raise ValueError("Verifier reward must be finite and numeric")
    if reward not in (0, 1):
        raise ValueError("SWE rewards must be binary")
    return float(reward)


async def reward(args, samples, **kwargs):
    """Infrastructure failures never become task reward zero."""
    del args, kwargs
    if isinstance(samples, list):
        return [_reward(sample.metadata) for sample in samples]
    return _reward(samples.metadata)
