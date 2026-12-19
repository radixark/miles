import enum
import keyword

import pydantic
import yaml

from miles.backends.sglang_utils.sglang_config import ModelRole, SglangConfig
from miles.utils.args.configs.reward_pool import RewardPoolConfig, _plain_rollout_functions
from miles.utils.environ import use_legacy_rollout_v1
from miles.utils.file_arg_utils import resolve_file_arg
from miles.utils.function_registry import load_function
from miles.utils.pydantic_utils import FrozenStrictBaseModel


# What rm_hub passes a reward function itself, beside the pools and scorers.
_REWARD_FUNCTION_ARGUMENTS = frozenset({"args", "sample", "samples", "inplace_set_reward_field"})


class RewardBackend(str, enum.Enum):
    WORKER = "worker"
    SGLANG = "sglang"


class RewardScorerConfig(FrozenStrictBaseModel):
    """One scorer, which a reward function gets as its keyword argument `name` and calls as `scorer.score(media, texts)`.

    `backend: worker` scores on scorer workers, the reward pool in --reward-pool-config that `target` names; `backend:
    sglang` asks the frozen model in --sglang-config that `target` names, a judge with role: reward. An item that fails
    gets 0.0 with `zero_on_failure`, else None, which drops its group. An sglang scorer retries a failed attempt
    `max_retries` times; a worker scorer makes one attempt, so it sets neither retry field. An sglang scorer scores the
    media it has a rubric for: a `JudgeRubric` at `image_rubric_path` or `clip_rubric_path`.
    """

    name: str
    backend: RewardBackend
    target: str
    image_rubric_path: str | None = None
    clip_rubric_path: str | None = None
    zero_on_failure: bool
    timeout_secs: float = pydantic.Field(gt=0)
    max_retries: int = pydantic.Field(default=3, ge=0)
    retry_initial_delay_secs: float = pydantic.Field(default=1.0, ge=0)
    max_concurrency: int | None = pydantic.Field(default=None, ge=1)

    @property
    def rubric_paths(self) -> dict[str, str]:
        paths = {"image": self.image_rubric_path, "clip": self.clip_rubric_path}
        return {medium: path for medium, path in paths.items() if path is not None}


def compute_scorers(args, *, sglang: SglangConfig, pools: list[RewardPoolConfig]) -> list[RewardScorerConfig]:
    """The run's scorers from `--scorer-config`, each checked against the pools and models it names."""
    if args.scorer_config is None:
        return []
    entries = yaml.safe_load(resolve_file_arg(args.scorer_config)) or []
    assert isinstance(
        entries, list
    ), f"--scorer-config must hold a list of scorers, got {type(entries).__name__}"
    scorers = [RewardScorerConfig(**entry) for entry in entries]
    if problems := _broken_rules(args, scorers, sglang=sglang, pools=pools):
        raise ValueError(f"--scorer-config breaks these rules: {'; '.join(problems)}")
    return scorers


def _broken_rules(args, scorers: list[RewardScorerConfig], *, sglang: SglangConfig, pools) -> list[str]:
    problems = []
    names = [scorer.name for scorer in scorers]
    if duplicates := sorted({name for name in names if names.count(name) > 1}):
        problems.append(f"scorer names must be unique, but {duplicates} repeat")
    pool_names = {pool.name for pool in pools}
    taken = _REWARD_FUNCTION_ARGUMENTS | {f"{name}_pool" for name in pool_names}
    if bad := sorted(name for name in names if not name.isidentifier() or keyword.iskeyword(name) or name in taken):
        problems.append(
            f"scorer names {bad} must be Python identifiers other than a keyword, {sorted(_REWARD_FUNCTION_ARGUMENTS)} "
            "or a pool's `<name>_pool`, since each is a reward function's keyword argument"
        )
    models = {model.name: model for model in sglang.models}
    for scorer in scorers:
        if scorer.backend == RewardBackend.WORKER:
            if scorer.target not in pool_names:
                problems.append(f"scorer {scorer.name!r} names pool {scorer.target!r}, not in --reward-pool-config")
            if scorer.rubric_paths or scorer.max_concurrency is not None:
                problems.append(f"worker scorer {scorer.name!r} sets sglang-only rubric paths or max_concurrency")
            if retry_fields := sorted({"max_retries", "retry_initial_delay_secs"} & scorer.model_fields_set):
                problems.append(f"worker scorer {scorer.name!r} sets {retry_fields}, but a worker makes one attempt")
        else:
            problems.extend(_judge_problems(scorer, models.get(scorer.target)))
    if scorers and (use_legacy_rollout_v1() or _plain_rollout_functions(args)):
        # Only the v2 rollout's class-based functions build the keyword arguments the scorers ride in.
        problems.append("scorers need the v2 rollout and class-based rollout and eval functions")
    return problems


def _judge_problems(scorer: RewardScorerConfig, model) -> list[str]:
    # Local: rm_hub imports the argument configs this module belongs to.
    from miles.rollout.rm_hub.vlm_judge import JudgeRubric

    if model is None:
        return [f"scorer {scorer.name!r} names model {scorer.target!r}, not in --sglang-config"]
    problems = []
    if model.role != ModelRole.REWARD:
        problems.append(f"judge model {model.name!r} must have role: reward")
    if not scorer.rubric_paths:
        problems.append(f"sglang scorer {scorer.name!r} needs image_rubric_path or clip_rubric_path")
    for medium, path in scorer.rubric_paths.items():
        if not isinstance(load_function(path), JudgeRubric):
            problems.append(f"sglang scorer {scorer.name!r}'s {medium}_rubric_path {path!r} is not a JudgeRubric")
    return problems
