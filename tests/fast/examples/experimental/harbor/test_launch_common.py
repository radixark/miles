"""Offline tests for the launcher's Harbor-side wiring (no harbor, no keys)."""

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import launch_common
import pytest


def _args(**overrides):
    defaults = dict(
        harbor_env_type="e2b",
        harbor_env_kwargs="",
        harbor_tasks_dir="/tasks",
        harbor_trials_dir="/trials",
        agent_model_name="model",
        agent_timeout=5400,
        daytona_api_key_file="",
        e2b_api_key_file="",
        modal_config_file="",
        novita_api_key_file="",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


@pytest.fixture(autouse=True)
def fake_harbor_and_sdk(monkeypatch):
    """harbor and the provider SDKs only need to be importable for the preflight."""
    for name in ("harbor", "e2b", "daytona", "modal", "novita_sandbox"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))


def test_env_type_is_required(monkeypatch):
    with pytest.raises(ValueError, match="HARBOR_ENV_TYPE"):
        launch_common.harbor_env_vars(_args(harbor_env_type=""))


def test_docker_is_refused_with_a_pointer_to_the_agent_server():
    with pytest.raises(ValueError, match="swe-agent-harbor-docker"):
        launch_common.harbor_env_vars(_args(harbor_env_type="docker"))
    # the worker normalizes HARBOR_ENV_TYPE, so the guard must see the same value
    with pytest.raises(ValueError, match="Docker daemon"):
        launch_common.harbor_env_vars(_args(harbor_env_type=" Docker "))


def test_missing_harbor_names_the_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "harbor", None)
    with pytest.raises(RuntimeError, match="README install line"):
        launch_common.harbor_env_vars(_args())


@pytest.mark.parametrize("env_type", ["e2b", "agentenv"])
def test_known_provider_is_provisioned_by_key_path(monkeypatch, tmp_path, fake_aenv, env_type):
    """agentenv runs on the E2B provider, so it gets E2B's key and endpoint."""
    fake_aenv("aenv 0.2.5")
    key_file = tmp_path / "api_key"
    key_file.write_text("e2b_secret\n")
    monkeypatch.setenv("E2B_API_URL", "http://agentenv.internal:8000")

    env = launch_common.harbor_env_vars(_args(harbor_env_type=env_type, e2b_api_key_file=str(key_file)))

    assert env["HARBOR_ENV_TYPE"] == env_type  # Harbor still gets its own environment type
    assert env["HARBOR_TASKS_DIR"] == "/tasks"
    assert env["E2B_API_KEY_FILE"] == str(key_file)
    assert env["E2B_API_URL"] == "http://agentenv.internal:8000"
    assert "e2b_secret" not in str(env)


def test_agentenv_without_aenv_stops_the_launch(fake_aenv):
    """Harbor builds task Dockerfiles with aenv; a launch that cannot must not start."""
    with pytest.raises(RuntimeError, match="aenv is not on PATH"):
        launch_common.harbor_env_vars(_args(harbor_env_type="agentenv"))


def test_unknown_provider_passes_through_with_a_notice(monkeypatch, capsys):
    """The backend still reaches Harbor untouched; the operator is told no
    credential wiring exists for it."""
    env = launch_common.harbor_env_vars(_args(harbor_env_type="runloop"))
    assert env["HARBOR_ENV_TYPE"] == "runloop"
    assert "no credential wiring known for 'runloop'" in capsys.readouterr().out
    assert not any("KEY" in var for var in env)


def test_env_kwargs_and_server_knobs_are_forwarded_when_set(monkeypatch):
    monkeypatch.setenv("E2B_API_KEY", "e2b_x")  # worker-env key supply
    monkeypatch.setenv("HARBOR_RESPONSE_LENGTH_POLICY", "abort")
    monkeypatch.setenv("HARBOR_OVERRIDE_CPUS", "2")
    monkeypatch.setenv("HARBOR_CPU_ENFORCEMENT_POLICY", "request")
    monkeypatch.delenv("HARBOR_MAX_SEQ_LEN", raising=False)

    env = launch_common.harbor_env_vars(_args(harbor_env_kwargs='{"auto_snapshot": true}'))

    assert env["HARBOR_ENV_KWARGS"] == '{"auto_snapshot": true}'
    assert env["HARBOR_RESPONSE_LENGTH_POLICY"] == "abort"
    assert env["HARBOR_OVERRIDE_CPUS"] == "2"
    assert env["HARBOR_CPU_ENFORCEMENT_POLICY"] == "request"
    assert "HARBOR_MAX_SEQ_LEN" not in env


def test_agent_and_verifier_classes_are_forwarded_with_their_kwargs(monkeypatch):
    monkeypatch.setenv("E2B_API_KEY", "e2b_x")
    knobs = {
        "HARBOR_AGENT_IMPORT_PATH": "pkg.agent:MyComputer1",
        "HARBOR_CUA_COORDINATE_SPACE": "normalized_0_999",
        "HARBOR_CUA_DESKTOP": "existing",
        "HARBOR_CUA_SETTLE_SEC": "2.0",
        "HARBOR_CUA_SCREENSHOT_SIZE": "1280x720",
        "HARBOR_CUA_CAPTURE_COMMAND": "/opt/env/venv/bin/python /opt/capture.py",
        "HARBOR_CUA_KEEP_SCREENSHOTS": "2",
        "HARBOR_AGENT_KWARGS": '{"coordinate_space": "normalized_0_999"}',
        "HARBOR_VERIFIER_IMPORT_PATH": "pkg.verify:HostVerifier",
        "HARBOR_VERIFIER_KWARGS": '{"read_limit_mb": 64}',
    }
    for var, value in knobs.items():
        monkeypatch.setenv(var, value)

    env = launch_common.harbor_env_vars(_args())

    assert {var: env[var] for var in knobs} == knobs


def test_agentic_wiring_is_the_shipped_wiring():
    """One shared copy: the flags the GPU e2e exercises are the flags the recipes ship."""
    args = launch_common.agentic_train_args(tito_model="qwen3", session_server_workers=4)
    assert "--custom-agent-function-path harbor_agent_function.run" in args
    assert "--custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate" in args
    assert "--dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_no_aborted" in args
    assert "--tito-model qwen3" in args and "--session-server-workers 4" in args
    assert "--session-server-port 30000" in args  # the default; multi-launcher hosts pass their own
    # the miles-side paths must resolve, or every launcher fails at load_function time
    from miles.rollout.filter_hub.dynamic_sampling_filters import check_no_aborted  # noqa: F401
    from miles.rollout.generate_hub.agentic_tool_call import generate  # noqa: F401

    for d in launch_common.agentic_pythonpath_dirs():
        assert Path(d).is_dir(), d


def _write_rows(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def test_task_dir_preflight_lists_every_row_a_trial_could_not_run(tmp_path):
    """During the run such a row only drops its own samples, so the launch is where all of them get named."""
    (tmp_path / "tasks" / "task-1").mkdir(parents=True)
    rows = [
        {"prompt": "p", launch_common.METADATA_KEY: {"instance_id": "task-1"}},
        {"prompt": "p", launch_common.METADATA_KEY: {"instance_id": "gone-a"}},
        {"prompt": "p", launch_common.METADATA_KEY: {"instance_id": "gone-b"}},
        {"prompt": "p"},
    ]
    data = _write_rows(tmp_path / "train.jsonl", rows)
    with pytest.raises(ValueError, match=r"3 instance_id\(s\)") as raised:
        launch_common.preflight_task_dirs(data, str(tmp_path / "tasks"))
    assert "'gone-a'" in str(raised.value) and "'gone-b'" in str(raised.value)
    assert "invalid instance_id ''" in str(raised.value)


def test_task_dir_preflight_passes_when_every_row_has_its_task(tmp_path):
    (tmp_path / "tasks" / "task-1").mkdir(parents=True)
    data = _write_rows(
        tmp_path / "train.jsonl", [{"prompt": "p", launch_common.METADATA_KEY: {"instance_id": "task-1"}}]
    )
    launch_common.preflight_task_dirs(data, str(tmp_path / "tasks"))


def test_session_images_select_the_tree_server():
    args = launch_common.agentic_train_args(tito_model="qwen3_vl", session_server_workers=4, session_images=True)
    assert "--use-session-server v2 --multimodal-token-space-processing " in args
    assert args.count("--use-session-server") == 1

    assert "--use-session-server --session-server-port" in launch_common.agentic_train_args(
        tito_model="qwen3", session_server_workers=4
    )


def test_with_an_agent_worker_no_local_provider_key_is_needed(monkeypatch):
    for var in ("E2B_API_KEY", "E2B_API_KEY_FILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("E2B_API_URL", "https://sandbox-service.example")
    monkeypatch.setenv("E2B_SANDBOX_URL", "http://sandbox-service")

    env = launch_common.harbor_env_vars(_args(e2b_api_key_file="/nonexistent/api_key"), agent_worker=True)

    assert env["E2B_API_URL"] == "https://sandbox-service.example"
    assert env["E2B_SANDBOX_URL"] == "http://sandbox-service"
    assert "E2B_API_KEY_FILE" not in env and "E2B_API_KEY" not in env


def test_with_an_agent_worker_the_launcher_needs_no_aenv(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("E2B_API_URL", "https://sandbox-service.example")
    monkeypatch.setenv("E2B_SANDBOX_URL", "http://sandbox-service")

    env = launch_common.harbor_env_vars(_args(harbor_env_type="agentenv"), agent_worker=True)

    assert env["HARBOR_ENV_TYPE"] == "agentenv"


def test_an_agent_worker_selects_the_worker_mode():
    args = launch_common.agentic_train_args(
        tito_model="qwen3", session_server_workers=4, agent_worker="http://w:11100"
    )

    assert "--custom-agent-function-mode worker --custom-agent-function-worker http://w:11100 " in args
    assert "--custom-agent-function-mode" not in launch_common.agentic_train_args(
        tito_model="qwen3", session_server_workers=4
    )
