"""Check the recorded Miles submission without a cluster, simulator or checkpoint."""

import json
import shlex
import sys
from pathlib import Path

import pytest
from examples.robot_use import run_robot_use_pear as pear
from examples.robot_use import run_robot_use_pyrua_coder as coder
from examples.robot_use import run_robot_use_zap as zap
from examples.robot_use.data import make_episodes
from tests.fast.launch_scripts.py_harness import call_entrypoint, freeze_environment, install_command_recorder

from miles.utils.external_utils.command_utils.common import ArgvManipulator


@pytest.fixture
def commands(monkeypatch):
    freeze_environment(monkeypatch)
    return install_command_recorder(monkeypatch).commands


@pytest.fixture
def submit(commands, tmp_path):
    def record(recipe, **kwargs):
        call_entrypoint(recipe, "execute", dict(libero_bundles="/tasks", **kwargs), tmp_path)
        argv = shlex.split(commands[-1])
        env = json.loads(ArgvManipulator.get_effective(argv, "--runtime-env-json"))["env_vars"]
        train_args = argv[argv.index("--") + 1 :]
        assert ArgvManipulator.get(train_args, "--use-session-server") == ["v2"]
        return train_args, env

    return record


@pytest.mark.parametrize("mode", ["train", "eval"])
@pytest.mark.parametrize(
    "extra", ["--use-session-server", "--use-session-server v1", "--use-session-server=v1", "--use-session-server=v2"]
)
def test_robot_launchers_keep_session_v2(mode, extra):
    with pytest.raises(ValueError, match="session v2"):
        pear.ScriptArgs(mode=mode, libero_bundles="/tasks", extra_args=extra)


def test_async_capacity_and_optional_cpu_limit(submit):
    args = dict(async_train="fully", rollout_gpus=2, concurrent_episodes=12)
    argv, env = submit(coder, **args)
    assert "ROBOT_USE_MAX_PLACES" not in env
    assert "--use-rollout-logprobs" in argv and "--global-batch-size" not in argv
    assert ArgvManipulator.get(argv, "--sglang-server-concurrency") == ["12"]
    assert ArgvManipulator.get(argv, "--async-max-concurrent-samples") == ["24"]

    argv, _ = submit(coder, **args, extra_args="--sglang-server-concurrency=4")
    assert ArgvManipulator.get(argv, "--async-max-concurrent-samples") == ["8"]
    extra = "--async-max-concurrent-samples=16 --max-weight-staleness 2"
    argv, env = submit(coder, **args, max_places=8, extra_args=extra)
    assert env["ROBOT_USE_MAX_PLACES"] == "8"
    assert ArgvManipulator.get(argv, "--async-max-concurrent-samples") == ["16"]
    assert ArgvManipulator.get(argv, "--max-weight-staleness") == ["2"]


def test_custom_checkpoint_uses_explicit_qwen4_profile(submit):
    model = dict(model_name="private", megatron_model_type="qwen4-35B-A3B")
    argv, _ = submit(coder, **model, async_train="fully", extra_args="--ref-load /converted")
    assert any(arg.endswith("/train_async.py") for arg in argv)
    for flag, value in {
        "--custom-model-provider-path": "miles_plugins.models.qwen3_8_next.mm_towers.qwen4_mm_model_provider",
        "--tito-model": "qwen4exp",
        "--model-name": "qwen4_exp",
        "--expert-model-parallel-size": "4",
        "--micro-batch-size": "1",
        "--ref-load": "/converted",
        "--sglang-linear-attn-prefill-backend": "flashinfer",
    }.items():
        assert ArgvManipulator.get(argv, flag) == [value]
    assert "--optimizer-cpu-offload" in argv and "--use-dynamic-batch-size" not in argv


@pytest.mark.parametrize("extra_args", ["", "--ref-load=/converted"])
def test_qwen4_conversion(commands, tmp_path, extra_args):
    args = dict(model_name="Qwen4-35B-A3B", model_dir=str(tmp_path), libero_bundles="/tasks")
    coder.prepare(coder.ScriptArgs(**args, extra_args=extra_args))
    conversions = [cmd for cmd in commands if "convert_hf_to_torch_dist.py" in cmd]
    if extra_args:
        assert not conversions
    else:
        [convert] = conversions
        assert "CONVERT_KEEP_PP1=1" in convert and "--nproc-per-node 2" in convert
        assert "--tensor-model-parallel-size 2 --pipeline-model-parallel-size 1" in convert


@pytest.mark.parametrize("recipe", [coder, zap, pear])
def test_prepare_writes_selected_trials_and_budgets(monkeypatch, tmp_path, commands, recipe):
    monkeypatch.chdir(tmp_path)
    split = Path("custom split.json")
    split.write_text(json.dumps({"env": {"suite": ["libero_spatial"], "task_id": [2], "trial_id": [40, 49, 45]}}))
    args = recipe.ScriptArgs(
        libero_bundles="/tasks",
        output_dir=str(tmp_path),
        run_id="test",
        eval_episode_file=str(split),
        eval_episodes=2,
        eval_max_turns=7,
        extra_args="--ref-load /converted",
    )
    (tmp_path / "test").mkdir()
    recipe.prepare(args)
    for command in commands:
        if command.startswith("python -m examples.robot_use.data.make_episodes "):
            monkeypatch.setattr(sys, "argv", shlex.split(command)[2:])
            make_episodes.main()

    def rows(path):
        return [json.loads(line)["metadata"] for line in Path(path).read_text().splitlines()]

    train, evaluation = rows(args.train_jsonl), rows(args.eval_jsonl)
    assert len(train) == 1200 and {row["seed"] for row in train} == set(range(40))
    assert [row["seed"] for row in evaluation] == [40, 49]
    assert all(row["max_turns"] == 7 and row["scene"] == "libero_spatial/2" for row in evaluation)
    assert all(row["interface"] == args.interface and row.get("max_cells") == args.max_cells for row in train)
    assert all(row["episode_timeout_s"] == args.eval_episode_minutes * 60 for row in evaluation)


def test_fixed_eval_uses_the_eval_dataset_without_resampling(submit, tmp_path):
    path = tmp_path / "my split.json"
    path.write_text(json.dumps({"env": {"suite": ["libero_goal"], "task_id": [3], "trial_id": "40-42"}}))
    args = dict(mode="eval", eval_episode_file=str(path))
    argv, env = submit(
        zap, **args, eval_interval=0, extra_args="--eval-temperature=0.0", pear_root="/controller", sam3_endpoint="sim"
    )
    assert env["ROBOT_USE_PEAR_ROOT"] == "/controller" and env["ROBOT_USE_SAM3_ENDPOINT"] == "sim"
    assert ArgvManipulator.get_effective(argv, "--eval-temperature") == "0.0"
    assert ArgvManipulator.get(argv, "--rollout-num-gpus") == ["3"]
    assert ArgvManipulator.get(argv, "--num-rollout") == ["0"]
    assert ArgvManipulator.get(argv, "--eval-interval") == ["1"]
    assert "--debug-rollout-only" in argv and "--disable-rollout-global-dataset" in argv
    assert "--eval-prompt-data" in argv and "--prompt-data" not in argv and "--skip-eval-before-train" not in argv
    for count in (-1, 0, 4):
        with pytest.raises(ValueError, match="manifest contains 3"):
            zap.ScriptArgs(**args, libero_bundles="/tasks", eval_episodes=count)
    path.write_text('{"env":[]}')
    with pytest.raises(ValueError, match="empty episode manifest"):
        zap.ScriptArgs(**args, libero_bundles="/tasks")


def test_native_media_and_context_limits(commands, submit):
    extra = "--shared-media-dir '/shared/my images' --ref-load /converted --max-seq-len=8192"
    args = dict(extra_args=extra, context_length=8192)
    coder.prepare(coder.ScriptArgs(libero_bundles="/tasks", **args))
    argv, env = submit(coder, **args)
    assert (
        shlex.split(commands[0])[-1]
        == ArgvManipulator.get_effective(argv, "--shared-media-dir")
        == "/shared/my images"
    )
    assert ArgvManipulator.get(argv, "--sglang-context-length") == ["8192"]
    assert "AGENT_ENV_STOP_CONTEXT_TOKENS" not in env


@pytest.mark.parametrize(
    "kwargs, error",
    [
        (dict(libero_bundles=""), "libero-bundles"),
        (dict(max_places=0), "positive"),
        (dict(max_cells=0), "positive"),
        (dict(model_name="custom"), "megatron-model-type"),
        (dict(megatron_model_type="qwen3-4B"), "megatron-model-type"),
        (dict(extra_args="--max-seq-len 8192"), "context-length"),
        (dict(extra_args="--sglang-context-length=8192"), "context-length"),
        (dict(extra_args="--eval-max-response-len=65536"), "space for the prompt"),
        (dict(extra_args="--num-steps-per-rollout=0"), "positive"),
        (dict(extra_args="--rollout-batch-size 1 --n-samples-per-prompt 3"), "whole episodes"),
        (dict(extra_args="--max-weight-staleness 2"), "fully"),
        (dict(model_name="Qwen4-35B-A3B", extra_args="--max-tokens-per-gpu 4096"), "max-tokens-per-gpu"),
        (
            dict(model_name="Qwen4-35B-A3B", extra_args="--rollout-batch-size 1 --n-samples-per-prompt 4"),
            "whole episodes",
        ),
        (
            dict(
                extra_args="--n-samples-per-prompt=1 --dynamic-sampling-filter-path "
                "miles.rollout.filter_hub.common_filters.apply_reward_nonzero_std_filter"
            ),
            "n-samples-per-prompt",
        ),
    ],
)
def test_invalid_settings_fail_before_preparation(kwargs, error):
    with pytest.raises(ValueError, match=error):
        coder.ScriptArgs(**{"libero_bundles": "/tasks", **kwargs})


@pytest.mark.parametrize("bad", [{"trial_id": "0,49-40"}, {"task_id": []}, {"trial_id": [-1]}, {"extra": [0, 1]}])
def test_bad_product_does_not_silently_change_a_custom_split(bad, tmp_path):
    first = {"suite": ["libero_goal"], "task_id": [1], "trial_id": "0-2"}
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"env": [first, {**first, **bad}]}))
    with pytest.raises(ValueError):
        make_episodes.read_episodes(path)


def test_fast_rua_uses_the_native_libero_environment(commands, tmp_path):
    options = dict(fast_rua_root="/fast", libero_env="/libero/env.sh", mode="eval", eval_episodes=1)
    args = coder.ScriptArgs(**options)
    assert args.interface == "fast-rua" and args.eval_max_cells is None
    call_entrypoint(coder, "execute", options, tmp_path)
    argv = shlex.split(commands[-1])
    assert ArgvManipulator.get(argv[argv.index("--") + 1 :], "--use-session-server") == ["v2"]
    env = json.loads(ArgvManipulator.get_effective(argv, "--runtime-env-json"))["env_vars"]
    assert env["RUA_HARNESS_ROOT"] == "/fast/harness"
    assert env["RUA_HARNESS_LIBERO_ENV"] == "/libero/env.sh"
    assert "LIBERO_BUNDLES" not in env
