"""Offline tests for the CUA launcher and its wiring (no harbor, no keys, no cluster)."""

import shlex
import sys
import types
from types import SimpleNamespace

import cua_launch
import launch_common
import pytest

from . import EXAMPLE_DIR, HARBOR_EXAMPLE_DIR


@pytest.fixture(autouse=True)
def fake_harbor_and_sdk(monkeypatch):
    """harbor and the provider SDKs only need to be importable for the preflight."""
    for name in ("harbor", "e2b"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setenv("E2B_API_KEY", "e2b_x")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    for var in (*cua_launch.CUA_ENV_VARS, "HARBOR_AGENT_MAX_ITERATIONS", "AGENT_MAX_OUTPUT_TOKENS"):
        monkeypatch.delenv(var, raising=False)


def _args(**overrides):
    defaults = dict(
        harbor_env_type="e2b",
        harbor_env_kwargs="",
        harbor_tasks_dir="/tasks",
        harbor_trials_dir="/trials",
        agent_model_name="model",
        agent_timeout=900,
        daytona_api_key_file="",
        e2b_api_key_file="",
        modal_config_file="",
        novita_api_key_file="",
    )
    return SimpleNamespace(**{**defaults, **overrides})


def _flags(args: str) -> list[str]:
    return shlex.split(args)


def test_the_agent_function_is_computer_1s():
    flags = _flags(cua_launch.cua_train_args(tito_model="qwen38small", session_server_workers=4))

    assert flags[flags.index("--custom-agent-function-path") + 1] == "cua_agent_function.run"
    assert "harbor_agent_function.run" not in flags


def test_screenshots_ride_the_tree_session_server_in_token_space():
    args = cua_launch.cua_train_args(tito_model="qwen38small", session_server_workers=4, shared_media_dir="/media")
    flags = _flags(args)

    assert "--use-session-server v2 --multimodal-token-space-processing " in args
    assert flags.count("--use-session-server") == 1
    assert "--sglang-enable-token-space-processor" in flags
    assert flags[flags.index("--shared-media-dir") + 1] == "/media"
    assert "--inline-media" not in flags


def test_without_a_shared_media_dir_the_screenshots_go_inline():
    flags = _flags(cua_launch.cua_train_args(tito_model="qwen38small", session_server_workers=4))

    assert "--inline-media" in flags and "--shared-media-dir" not in flags


def test_everything_else_is_the_harbor_examples_wiring():
    kwargs = dict(
        tito_model="qwen38small",
        session_server_workers=4,
        session_server_external_host="head",
        agent_worker="http://cpu:11100",
    )
    harbor = _flags(launch_common.agentic_train_args(**kwargs))
    cua = _flags(cua_launch.cua_train_args(shared_media_dir="/media", **kwargs))

    changed = {"harbor_agent_function.run", "cua_agent_function.run"}
    added = {
        "v2",
        "--multimodal-token-space-processing",
        "--sglang-enable-token-space-processor",
        "--shared-media-dir",
        "/media",
    }
    assert [f for f in harbor if f not in changed] == [f for f in cua if f not in changed | added]


def test_the_harbor_wiring_drifting_stops_the_launch(monkeypatch):
    monkeypatch.setattr(launch_common, "agentic_train_args", lambda **kwargs: "--use-session-server ")

    with pytest.raises(ValueError, match="harbor_agent_function.run"):
        cua_launch.cua_train_args(tito_model="qwen38small", session_server_workers=4)


def test_computer_1s_settings_reach_the_workers_beside_the_harbor_examples(monkeypatch):
    knobs = {
        "HARBOR_AGENT_IMPORT_PATH": "pkg.agent:MyComputer1",
        "HARBOR_AGENT_KWARGS": '{"desktop_width": 1920}',
        "HARBOR_VERIFIER_IMPORT_PATH": "pkg.verify:HostVerifier",
        "HARBOR_VERIFIER_KWARGS": '{"read_limit_mb": 64}',
        "HARBOR_CUA_COORDINATE_SPACE": "normalized_0_999",
        "HARBOR_CUA_DESKTOP": "existing",
        "HARBOR_CUA_SETTLE_SEC": "2.0",
        "HARBOR_CUA_SCREENSHOT_SIZE": "1280x720",
        "HARBOR_CUA_CAPTURE_COMMAND": "/opt/capture",
        "HARBOR_CUA_KEEP_SCREENSHOTS": "2",
    }
    assert set(knobs) == set(cua_launch.CUA_ENV_VARS)
    for var, value in knobs.items():
        monkeypatch.setenv(var, value)

    env = cua_launch.cua_env_vars(_args())

    assert {var: env[var] for var in knobs} == knobs
    assert (env["HARBOR_ENV_TYPE"], env["HARBOR_TASKS_DIR"]) == ("e2b", "/tasks")


def test_an_unset_setting_is_not_forwarded():
    assert not set(cua_launch.CUA_ENV_VARS) & set(cua_launch.cua_env_vars(_args()))


def test_the_workers_import_this_example_and_the_harbor_examples():
    dirs = cua_launch.cua_pythonpath_dirs()

    assert dirs[0] == str(EXAMPLE_DIR)
    assert dirs[1:] == launch_common.agentic_pythonpath_dirs()
    assert str(HARBOR_EXAMPLE_DIR) in dirs


# --- the Qwen3.8-27B launcher -------------------------------------------------


@pytest.fixture
def launcher(monkeypatch):
    import run_qwen3_8_27b_cua as launcher

    recorded = {}

    class Backend:
        def execute_train(self, **kwargs):
            recorded.update(kwargs)

        def exec_command_cpu(self, command):
            recorded.setdefault("cpu", []).append(command)

    monkeypatch.setattr(launcher.ScriptArgs, "create_backend", lambda self: Backend())
    monkeypatch.setattr(
        launcher, "preflight_task_dirs", lambda data, tasks: recorded.setdefault("checked", []).append(data)
    )

    def launch(**overrides):
        recorded.clear()
        args = launcher.ScriptArgs(harbor_env_type="e2b", run_id="run", output_dir="/out", **overrides)
        launcher.execute(args)
        return _flags(recorded["train_args"]), recorded

    return launch


def _value(flags: list[str], flag: str) -> str:
    return flags[flags.index(flag) + 1]


def test_the_launcher_trains_qwen3_8_27b_with_computer_1(launcher):
    flags, recorded = launcher()

    assert recorded["megatron_model_type"] == "qwen3.8-27B"
    assert _value(flags, "--custom-agent-function-path") == "cua_agent_function.run"
    assert _value(flags, "--tito-model") == "qwen38small"
    assert _value(flags, "--apply-chat-template-kwargs") == '{"enable_thinking": false}'
    assert _value(flags, "--shared-media-dir") == "/out/run/media"
    assert recorded["extra_python_paths"] == cua_launch.cua_pythonpath_dirs()


def test_the_launcher_hands_the_reply_cap_and_window_to_both_the_trainer_and_the_agent(launcher):
    flags, recorded = launcher(max_response_len=2048, max_seq_len=16384, max_turns=12)
    env = recorded["extra_env_vars"]

    assert (_value(flags, "--rollout-max-response-len"), env["AGENT_MAX_OUTPUT_TOKENS"]) == ("2048", "2048")
    assert (_value(flags, "--max-seq-len"), env["AGENT_MAX_INPUT_TOKENS"]) == ("16384", "16384")
    assert env["HARBOR_AGENT_MAX_ITERATIONS"] == "12"
    assert env["HARBOR_CUA_COORDINATE_SPACE"] == "normalized_0_999"


def test_the_launcher_checks_every_data_files_task_dirs(launcher):
    _, recorded = launcher(prompt_data="/d/train.jsonl", eval_prompt_data="/d/eval.jsonl")
    assert recorded["checked"] == ["/d/train.jsonl", "/d/eval.jsonl"]

    _, recorded = launcher(agent_worker="http://cpu:11100")
    assert "checked" not in recorded


def test_the_launcher_evaluates_only_with_held_out_data(launcher):
    flags, _ = launcher()
    assert "--eval-prompt-data" not in flags

    flags, _ = launcher(eval_prompt_data="/d/eval.jsonl")
    assert flags[flags.index("--eval-prompt-data") + 1 : flags.index("--eval-prompt-data") + 3] == [
        "heldout",
        "/d/eval.jsonl",
    ]


def test_the_launcher_carries_media_one_way(launcher):
    flags, _ = launcher(inline_media=True)
    assert "--inline-media" in flags and "--shared-media-dir" not in flags

    with pytest.raises(ValueError, match="alternatives"):
        launcher(inline_media=True, media_dir="/media")


@pytest.mark.parametrize(
    ("overrides", "option"),
    [
        ({"extra_args": "--max-seq-len 65536"}, "--max-seq-len"),
        ({"extra_args": "--use-tis --rollout-max-response-len=4096"}, "--max-response-len"),
        ({"extra_env_vars": "AGENT_MAX_INPUT_TOKENS=65536"}, "--max-seq-len"),
        ({"extra_env_vars": '{"AGENT_MAX_OUTPUT_TOKENS": "4096"}'}, "--max-response-len"),
    ],
)
def test_overrides_cannot_tell_the_trainer_and_the_agent_different_limits(launcher, overrides, option):
    with pytest.raises(ValueError, match=f"pass the launcher's {option} instead"):
        launcher(**overrides)


def test_other_extra_env_vars_still_reach_the_workers(launcher):
    _, recorded = launcher(extra_env_vars="HARBOR_CUA_SETTLE_SEC=1.0")

    assert recorded["extra_env_vars"]["AGENT_MAX_OUTPUT_TOKENS"] == "1024"


def test_other_extra_args_come_last(launcher):
    flags, _ = launcher(extra_args="--eps-clip-high 0.3")

    assert flags[-2:] == ["--eps-clip-high", "0.3"]
