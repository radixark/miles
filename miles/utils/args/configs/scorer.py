import enum
import keyword

import pydantic
import yaml

from miles.utils.args.configs.reward_pool import RewardPoolConfig
from miles.utils.file_arg_utils import resolve_file_arg
from miles.utils.pydantic_utils import FrozenStrictBaseModel


# What rm_hub passes a reward function itself, beside the pools and scorers.
_REWARD_FUNCTION_ARGUMENTS = frozenset({"args", "sample", "samples", "inplace_set_reward_field"})


class RewardBackend(str, enum.Enum):
    WORKER = "worker"


class RewardScorerConfig(FrozenStrictBaseModel):
    """One scorer, which a reward function gets as its keyword argument `name` and calls as `scorer.score(media, texts)`.

    `backend: worker` scores on scorer workers, the reward pool in --reward-pool-config that `target` names, in one
    attempt. An item that fails gets 0.0 with `zero_on_failure`, else None, which drops its group.
    """

    name: str
    backend: RewardBackend
    target: str
    zero_on_failure: bool
    timeout_secs: float = pydantic.Field(gt=0)


def compute_scorers(args, *, pools: list[RewardPoolConfig]) -> list[RewardScorerConfig]:
    """The run's scorers from `--scorer-config`, each checked against the pools it names."""
    if args.scorer_config is None:
        return []
    entries = yaml.safe_load(resolve_file_arg(args.scorer_config)) or []
    assert isinstance(
        entries, list
    ), f"--scorer-config must hold a list of scorers, got {type(entries).__name__}"
    scorers = [RewardScorerConfig(**entry) for entry in entries]
    if problems := _broken_rules(scorers, pools=pools):
        raise ValueError(f"--scorer-config breaks these rules: {'; '.join(problems)}")
    return scorers


def _broken_rules(scorers: list[RewardScorerConfig], *, pools) -> list[str]:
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
    for scorer in scorers:
        if scorer.target not in pool_names:
            problems.append(f"scorer {scorer.name!r} names pool {scorer.target!r}, not in --reward-pool-config")
    # A worker scorer's pool already needs the v2 rollout and class-based rollout functions, which pass scorers on.
    return problems
