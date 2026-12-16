"""Offline tests for the Qwen3.8-27B CUA launcher (no harbor, no keys, no cluster)."""

import shlex
import sys
import types

import launch_common
import pytest
import run_qwen3_8_27b_cua as launcher
import typer
from typer.testing import CliRunner

from miles.utils.external_utils import command_utils

from . import EXAMPLE_DIR


@pytest.fixture(autouse=True)
def fake_harbor_and_sdk(monkeypatch):
    """harbor and the provider SDK only need to be importable for the launcher's preflight."""
    for name in ("harbor", "e2b"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setenv("E2B_API_KEY", "e2b_x")
    for var in (
        "WANDB_API_KEY",
        "HARBOR_ENV_KWARGS",
        "AGENT_MAX_INPUT_TOKENS",
        "AGENT_MAX_OUTPUT_TOKENS",
        "HARBOR_AGENT_MAX_ITERATIONS",
        "HARBOR_CUA_SETTLE_SEC",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def launch(monkeypatch):
    recorded = {}

    class Backend:
        def execute_train(self, **kwargs):
            recorded.update(kwargs)

    monkeypatch.setattr(launcher.ScriptArgs, "create_backend", lambda self: Backend())
    monkeypatch.setattr(
        launch_common, "preflight_task_dirs", lambda data, tasks: recorded.setdefault("checked", []).append(data)
    )

    def run(**overrides):
        recorded.clear()
        args = launcher.ScriptArgs(harbor_env_type="e2b", run_id="run", output_dir="/out", **overrides)
        launcher.execute(args)
        return shlex.split(recorded["train_args"]), recorded, args

    return run


def _value(flags: list[str], flag: str) -> str:
    return flags[flags.index(flag) + 1]


def test_it_trains_qwen3_8_27b_with_computer_1_on_session_images(launch):
    flags, recorded, _ = launch()

    assert recorded["megatron_model_type"] == "qwen3.8-27B"
    assert _value(flags, "--custom-agent-function-path") == "cua_agent_function.run"
    assert _value(flags, "--tito-model") == "qwen38small"
    assert _value(flags, "--use-session-server") == "v2"
    assert {"--multimodal-token-space-processing", "--sglang-enable-token-space-processor"} <= set(flags)
    assert _value(flags, "--shared-media-dir") == "/out/run/media"
    assert recorded["extra_python_paths"][:2] == [str(EXAMPLE_DIR), str(EXAMPLE_DIR.parent / "harbor")]


def test_the_sandboxes_start_from_the_lite_osworld_template_unless_the_shell_names_one(launch, monkeypatch):
    _, recorded, _ = launch()
    assert recorded["extra_env_vars"]["HARBOR_ENV_KWARGS"] == '{"prebuilt_template_id": "miles-lite-osworld"}'

    monkeypatch.setenv("HARBOR_ENV_KWARGS", '{"prebuilt_template_id": "mine"}')
    _, recorded, _ = launch()
    assert recorded["extra_env_vars"]["HARBOR_ENV_KWARGS"] == '{"prebuilt_template_id": "mine"}'


def test_the_trainer_and_the_agent_get_the_same_limits(launch):
    flags, recorded, _ = launch(max_response_len=2048, max_seq_len=16384, max_turns=12)
    env = recorded["extra_env_vars"]

    assert (_value(flags, "--rollout-max-response-len"), env["AGENT_MAX_OUTPUT_TOKENS"]) == ("2048", "2048")
    assert (_value(flags, "--max-seq-len"), env["AGENT_MAX_INPUT_TOKENS"]) == ("16384", "16384")
    assert env["HARBOR_AGENT_MAX_ITERATIONS"] == "12"


@pytest.mark.parametrize(
    ("overrides", "option"),
    [
        ({"extra_args": "--max-seq-len 65536"}, "--max-seq-len"),
        ({"extra_args": "--use-tis --rollout-max-response-len=4096"}, "--max-response-len"),
        ({"extra_env_vars": "AGENT_MAX_INPUT_TOKENS=65536"}, "--max-seq-len"),
        ({"extra_env_vars": '{"AGENT_MAX_OUTPUT_TOKENS": "4096"}'}, "--max-response-len"),
        ({"extra_env_vars": "HARBOR_AGENT_MAX_ITERATIONS=12"}, "--max-turns"),
    ],
)
def test_an_override_cannot_split_the_trainers_limits_from_the_agents(launch, overrides, option):
    with pytest.raises(ValueError, match=f"pass the launcher's {option} instead"):
        launch(**overrides)


def test_the_shell_cannot_set_a_different_agent_limit(launch, monkeypatch):
    monkeypatch.setenv("HARBOR_AGENT_MAX_ITERATIONS", "30")
    launch()

    monkeypatch.setenv("HARBOR_AGENT_MAX_ITERATIONS", "12")
    with pytest.raises(ValueError, match="the shell sets HARBOR_AGENT_MAX_ITERATIONS.*--max-turns instead"):
        launch()


def test_a_bad_override_stops_the_cli_before_the_model_download(monkeypatch):
    commands = []
    monkeypatch.setattr(
        launcher.ScriptArgs,
        "create_backend",
        lambda self: types.SimpleNamespace(exec_command_cpu=commands.append, execute_train=commands.append),
    )
    monkeypatch.setenv("HARBOR_AGENT_MAX_ITERATIONS", "12")
    app = typer.Typer()
    app.command()(launcher.main)

    result = CliRunner().invoke(app, ["--harbor-env-type", "e2b"])

    assert isinstance(result.exception, ValueError) and "--max-turns" in str(result.exception)
    assert commands == []


def test_other_overrides_reach_train_py_and_the_workers(launch, monkeypatch):
    monkeypatch.setenv("HARBOR_CUA_SETTLE_SEC", "1.5")
    flags, recorded, args = launch(extra_args="--eps-clip-high 0.3", extra_env_vars="HARBOR_CUA_KEEP_SCREENSHOTS=3")
    env = command_utils.resolve_extra_env_vars(recorded["extra_env_vars"], args)

    assert flags[-2:] == ["--eps-clip-high", "0.3"]
    assert (env["HARBOR_CUA_SETTLE_SEC"], env["HARBOR_CUA_KEEP_SCREENSHOTS"]) == ("1.5", "3")


def test_every_data_file_is_checked_for_task_dirs_unless_a_worker_reads_them(launch):
    _, recorded, _ = launch(prompt_data="/d/train.jsonl", eval_prompt_data="/d/eval.jsonl")
    assert recorded["checked"] == ["/d/train.jsonl", "/d/eval.jsonl"]

    _, recorded, _ = launch(agent_worker="http://cpu:11100")
    assert "checked" not in recorded


def test_it_evaluates_only_with_held_out_data(launch):
    flags, _, _ = launch()
    assert "--eval-prompt-data" not in flags

    flags, _, _ = launch(eval_prompt_data="/d/eval.jsonl")
    index = flags.index("--eval-prompt-data")
    assert flags[index + 1 : index + 3] == ["heldout", "/d/eval.jsonl"]


def test_the_screenshots_go_one_way(launch):
    flags, _, _ = launch(inline_media=True)
    assert "--inline-media" in flags and "--shared-media-dir" not in flags

    with pytest.raises(ValueError, match="alternatives"):
        launch(inline_media=True, media_dir="/media")
