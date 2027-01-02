import asyncio
import hashlib
import random

import aiohttp

from miles.utils.args.custom_function import CustomFunctionConfig, _compute_config_class
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.function_registry import load_function
from miles.utils.types import Sample

from .deepscaler import get_deepscaler_rule_based_reward, get_gemma_math_reward
from .f1 import f1_score
from .gpqa import compute_gpqa_reward
from .math_dapo_utils import compute_score as compute_score_dapo
from .math_utils import extract_answer as extract_boxed_answer
from .math_utils import grade_answer_verl

# `math`, `deepscaler` and `gemma_math` already grade the last `\boxed{}` themselves (deepscaler and
# gemma_math only after their end-of-reasoning marker), so their `boxed_` variants grade the response
# unchanged. `dapo` reads `Answer: ...`
# instead, so the extracted answer is re-wrapped in that form.
_BOXED_GRADES_ORIGINAL_RESPONSE = {"math", "deepscaler", "gemma_math"}


async def remote_rm(args, sample: Sample):
    payload = {
        "prompt": sample.prompt,
        "response": sample.response,
        "label": sample.label,
    }
    session_kwargs = {}
    async with aiohttp.ClientSession(**session_kwargs) as session:
        async with session.post(args.rm_url, json=payload) as resp:
            resp.raise_for_status()
            return await resp.json()


def _spec_custom_rm_path(sample: Sample) -> str | None:
    spec = sample.reward_spec
    return (spec.custom_rm_path if spec is not None else None) or None


def _run_custom_rm_path(args) -> str | None:
    run_hook = args.custom_rm_path
    return run_hook.path if isinstance(run_hook, CustomFunctionConfig) else run_hook


def _resolve_spec_custom_rm_path(args, path: str) -> CustomFunctionConfig:
    """A spec naming the run's hook reuses its config; a spec cannot supply config for any other hook."""
    if path == _run_custom_rm_path(args) and isinstance(args.custom_rm_path, CustomFunctionConfig):
        return args.custom_rm_path
    if _compute_config_class(load_function(path), path=path) is not None:
        raise ValueError(
            f"reward_spec.custom_rm_path={path!r} names a reward function with its own config, which a per-sample "
            "spec cannot carry; set it as --custom-rm-path instead"
        )
    return CustomFunctionConfig(path=path)


def _resolve_rm_type(args, sample: Sample) -> str:
    spec = sample.reward_spec
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    return ((spec.rm_type if spec is not None else None) or metadata.get("rm_type") or args.rm_type or "").strip()


def _resolve_reward_config(args, sample: Sample) -> tuple[CustomFunctionConfig | None, str]:
    # Spec fields win when set; unset/empty fields fall back to sample metadata and process-wide args.
    if (spec_path := _spec_custom_rm_path(sample)) is not None:
        custom_rm_path = _resolve_spec_custom_rm_path(args, spec_path)
    else:
        custom_rm_path = args.custom_rm_path
    if isinstance(custom_rm_path, str):
        custom_rm_path = CustomFunctionConfig(path=custom_rm_path)
    return custom_rm_path, _resolve_rm_type(args, sample)


async def async_rm(args, sample: Sample, **kwargs):
    custom_rm_path, rm_type = _resolve_reward_config(args, sample)

    if custom_rm_path is not None:
        rm_function = load_function(custom_rm_path)
        fn_args = compute_custom_function_config(args, custom_rm_path)
        return await rm_function(fn_args, sample, **kwargs)
    return await rule_based_rm(args, sample)


async def rule_based_rm(args, sample: Sample, **kwargs):
    """Grade by the sample's rm_type alone; a dataset's custom_rm_path can name it to opt out of --custom-rm-path."""
    rm_type = _resolve_rm_type(args, sample)
    response = sample.response
    label = sample.label
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    if rm_type.startswith("boxed_"):
        rm_type = rm_type[len("boxed_") :]
        if rm_type not in _BOXED_GRADES_ORIGINAL_RESPONSE:
            response = extract_boxed_answer(response) or ""
            if response and rm_type == "dapo":
                response = f"Answer: {response}"

    # This function is intended for remote or time-consuming reward model evaluation.
    # Implement the actual logic as needed.
    if rm_type == "remote_rm":
        return await remote_rm(args, sample)
    elif rm_type == "deepscaler":
        # DeepScaleR-style strict grading: requires an end-of-reasoning delimiter (see miles.utils.reasoning),
        # grades only what follows it, and returns 0 when none is present.
        return get_deepscaler_rule_based_reward(response, label)
    elif rm_type == "gemma_math":
        return get_gemma_math_reward(response, label)
    elif rm_type == "dapo":
        return compute_score_dapo(response, label)
    elif rm_type == "math":
        # Intentional verl-aligned grading: extracts the last \boxed{} from the full response without
        # stripping thinking tags (use `deepscaler` for strict post-reasoning grading).
        return 1 if grade_answer_verl(response, label) else 0
    elif rm_type == "f1":
        return f1_score(response, label)[0]
    elif rm_type == "gpqa":
        return compute_gpqa_reward(response, label, metadata=metadata)
    elif rm_type == "ifbench":
        from .ifbench import compute_ifbench_reward

        return compute_ifbench_reward(response, label, metadata=metadata)
    elif rm_type == "random":
        return random.randint(0, 1)
    elif rm_type == "deterministic_random":
        content = str(sample.tokens) + response
        content_hash = hashlib.sha256(content.encode()).digest()
        return int(content_hash[0]) % 2
    elif rm_type:
        raise NotImplementedError(f"Rule-based RM for {rm_type} is not implemented.")
    else:
        raise NotImplementedError("Rule-based RM type is not specified.")


async def _score_with_spec_overrides(
    args, samples: list[Sample], overridden: list[int], **kwargs
) -> list[int | float]:
    """Score each `overridden` index by its own spec's function, and the rest as one list by --custom-rm-path."""
    rest = [i for i in range(len(samples)) if i not in overridden]
    scoring = [async_rm(args, samples[i], **kwargs) for i in overridden]
    if rest:
        scoring.append(batched_async_rm(args, [samples[i] for i in rest], **kwargs))
    rewards = await asyncio.gather(*scoring)
    rest_rewards = rewards.pop() if rest else []
    reward_by_index = dict(zip([*overridden, *rest], [*rewards, *rest_rewards], strict=True))
    return [reward_by_index[i] for i in range(len(samples))]


async def batched_async_rm(
    args,
    samples: list[Sample],
    inplace_set_reward_field: bool = False,
    **kwargs,
) -> list[int | float] | None:
    if inplace_set_reward_field:
        rewards = await batched_async_rm(args, samples, **kwargs)
        for sample, reward in zip(samples, rewards, strict=True):
            assert (
                sample.reward is None
            ), f"Overriding sample.reward from {sample.reward} to {reward}, is this intended?"
            sample.reward = reward
        return None

    if args.custom_rm_path is not None:
        run_path = _run_custom_rm_path(args)
        spec_paths = [_spec_custom_rm_path(sample) for sample in samples]
        if samples_with_other_path := [i for i, path in enumerate(spec_paths) if path not in (None, run_path)]:
            if args.group_rm:
                raise ValueError(
                    f"reward_spec.custom_rm_path on group samples {samples_with_other_path} differs from "
                    "--custom-rm-path, but --group-rm scores the whole group with that one batched function"
                )
            return await _score_with_spec_overrides(args, samples, samples_with_other_path, **kwargs)
        rm_function = load_function(args.custom_rm_path)
        fn_args = compute_custom_function_config(args, args.custom_rm_path)
        return await rm_function(fn_args, samples, **kwargs)
    tasks = [async_rm(args, sample, **kwargs) for sample in samples]
    rewards = await asyncio.gather(*tasks)
    return rewards
