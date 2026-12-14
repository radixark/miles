from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-b-cpu", labels=["rollout"])

import asyncio
import importlib.util
from argparse import Namespace
from pathlib import Path

from miles.rollout.filter_hub.common_filters import apply_missing_reward_filter
from miles.utils.types import Sample

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_harbor_and_openenv_reward_func_preserve_none_and_trigger_missing_reward_filter():
    harbor_gen = _load_module("examples/swe-agent-harbor-docker/generate.py", "_test_harbor_gen")
    openenv_gen = _load_module("examples/experimental/openenv/openenv_generate.py", "_test_openenv_gen")
    args = Namespace(reward_key=None)

    for mod in (harbor_gen, openenv_gen):
        s_zero = Sample(metadata={"reward": 0.0})
        s_missing = Sample(metadata={})
        s_none_meta = Sample(metadata=None)
        s_none_val = Sample(metadata={"reward": None})

        # Single-sample path
        assert asyncio.run(mod.reward_func(args, s_zero)) == 0.0
        assert asyncio.run(mod.reward_func(args, s_missing)) is None
        assert asyncio.run(mod.reward_func(args, s_none_meta)) is None
        assert asyncio.run(mod.reward_func(args, s_none_val)) is None

        # Batched path + downstream apply_missing_reward_filter contract
        group = [s_zero, s_missing, s_none_meta, s_none_val]
        rewards = asyncio.run(mod.reward_func(args, group))
        assert rewards == [0.0, None, None, None]
        for s, r in zip(group, rewards, strict=True):
            s.reward = r

        filter_out = apply_missing_reward_filter(args, group)
        assert not filter_out.keep
        assert filter_out.reason == "group_has_missing_reward"

        # Genuine 0.0 rewards still pass cleanly
        s_ok = Sample(metadata={"reward": 0.0})
        s_ok.reward = asyncio.run(mod.reward_func(args, s_ok))
        assert apply_missing_reward_filter(args, [s_ok]).keep
