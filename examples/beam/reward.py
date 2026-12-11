"""Boxed integer accuracy and the DAPO soft overlong penalty."""

from miles.rollout.rm_hub.math_dapo_utils import compute_score
from miles.utils.reasoning import extract_after_reasoning


def overlong_penalty(length: int, maximum: int, buffer: int) -> float:
    return min(-(length - (maximum - buffer)) / buffer, 0.0)


async def reward(args, sample, **kwargs):
    if isinstance(sample, list):
        return [await reward(args, item, **kwargs) for item in sample]
    # the analysis channel boxes answers too; a response cut before its final channel has given none
    answer = extract_after_reasoning(sample.response) or ""
    result = dict(compute_score(answer, sample.label, strict_box_verify=True))
    penalty = overlong_penalty(
        sample.response_length,
        args.rollout_max_response_len,
        max(1, args.rollout_max_response_len // 5),
    )
    result.update(raw_score=result["score"], overlong_penalty=penalty)
    result["score"] += penalty
    return result
