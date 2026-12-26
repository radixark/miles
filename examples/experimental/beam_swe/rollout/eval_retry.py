"""Retry unscored SWE evaluation episodes without selecting for task success."""

import copy
from dataclasses import replace

from miles.utils.types import Sample


def retry_count(args):
    """Return the bounded number of additional evaluation attempts."""
    value = args.swe_eval_max_retries
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("swe_eval_max_retries must be a non-negative integer")
    return value


async def generate_with_retries(input, generate_attempt):
    """Keep the first scored episode; retain failed attempts in sample metadata.

    The native generator collects each session before returning. A fresh copy of
    the original input starts each retry, preserving the prompt, index and seed
    without carrying partial tokens or sandbox state into the replacement.
    Unexpected exceptions and cancellation propagate rather than hiding defects.
    """
    if not input.evaluation:
        return await generate_attempt(input)
    retries = retry_count(input.args)
    failed_attempts = []
    for attempt in range(retries + 1):
        attempt_input = replace(
            input, sample=copy.deepcopy(input.sample), sampling_params=copy.deepcopy(input.sampling_params)
        )
        output = await generate_attempt(attempt_input)
        samples = output.samples if isinstance(output.samples, list) else [output.samples]
        unscored = not samples or any(
            sample.status == Sample.Status.ABORTED
            or sample.metadata.get("status") == "sandbox_failed"
            or (sample.reward is None and sample.metadata.get("reward") is None)
            for sample in samples
        )
        if unscored and attempt < retries:
            failed_attempts.append(copy.deepcopy([sample.to_dict() for sample in samples]))
            continue
        for sample in samples:
            sample.metadata["eval_retry_count"] = attempt
            sample.metadata["eval_retry_exhausted"] = unscored
            sample.metadata["eval_failed_attempts"] = failed_attempts
            if unscored:
                sample.status = Sample.Status.ABORTED
                sample.reward = None
        return output
