"""Offline tests for the computer-1 agent function (no Harbor, no sandbox).

``harbor`` and ``e2b`` are faked in sys.modules; the contract against the real
package is test_cua_contract.py.
"""

import asyncio
import enum
import sys
import types
from datetime import datetime, timedelta
from types import SimpleNamespace

import cua_agent_function as caf
import pytest

from miles.rollout.agentic.agent_function import InfraAbort

_SESSION_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "max_tokens": 512, "stop_token_ids": [151645]}
_CUA_ENV = (
    "HARBOR_CUA_CAPTURE_COMMAND",
    "HARBOR_CUA_DESKTOP_SIZE",
    "HARBOR_CUA_SETTLE_SEC",
    "HARBOR_CUA_KEEP_SCREENSHOTS",
    "HARBOR_AGENT_MAX_ITERATIONS",
    "HARBOR_MAX_SEQ_LEN",
    "HARBOR_ENV_KWARGS",
    "AGENT_TRIAL_TIMEOUT",
    "AGENT_MAX_INPUT_TOKENS",
    "AGENT_MAX_OUTPUT_TOKENS",
)


class _EnvironmentType(str, enum.Enum):
    E2B = "e2b"
    AGENTENV = "agentenv"


class _Model(SimpleNamespace):
    def model_copy(self, update=None):
        return type(self)(**{**vars(self), **(update or {})})


def _record(name):
    return lambda **kwargs: _Model(_kind=name, **kwargs)


class FakeTrial:
    created: list = []
    result = None
    run_delay_s = 0.0

    def __init__(self, config):
        self.config = config
        self.paths = SimpleNamespace(trial_dir=f"/tmp/harbor_trials/{config.task.path.name}")

    @classmethod
    async def create(cls, config):
        trial = cls(config)
        cls.created.append(trial)
        return trial

    async def run(self):
        if self.run_delay_s:
            await asyncio.sleep(self.run_delay_s)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.fixture(autouse=True)
def fake_harbor(monkeypatch):
    config = types.ModuleType("harbor.models.trial.config")
    for name in ("AgentConfig", "TaskConfig", "TrialConfig", "VerifierConfig", "EnvironmentConfig"):
        setattr(config, name, _record(name))
    env_type = types.ModuleType("harbor.models.environment_type")
    env_type.EnvironmentType = _EnvironmentType
    trial_mod = types.ModuleType("harbor.trial.trial")
    trial_mod.Trial = FakeTrial
    e2b = types.ModuleType("e2b")
    e2b.Template = SimpleNamespace(exists=lambda name: False)
    e2b.ConnectionConfig = lambda: SimpleNamespace(api_url="https://e2b.invalid")
    modules = [config, env_type, trial_mod, e2b]
    for name in ("harbor", "harbor.models", "harbor.models.trial", "harbor.trial"):
        modules.append(types.ModuleType(name))
    for mod in modules:
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    FakeTrial.created = []
    FakeTrial.result = None
    FakeTrial.run_delay_s = 0.0
    yield FakeTrial


@pytest.fixture
def tasks_dir(tmp_path, monkeypatch):
    (tmp_path / "task-1").mkdir()
    monkeypatch.setenv("HARBOR_TASKS_DIR", str(tmp_path))
    monkeypatch.setenv("HARBOR_ENV_TYPE", "e2b")
    monkeypatch.setenv("E2B_API_KEY", "test-key")
    for var in _CUA_ENV:
        monkeypatch.delenv(var, raising=False)
    return tmp_path


@pytest.fixture(autouse=True)
def patches_applied(monkeypatch):
    """The patches themselves need the real Harbor (test_cua_contract.py); here, what they are applied with."""
    applied = []
    monkeypatch.setattr(caf.computer_1_patches, "apply", lambda **settings: applied.append(settings))
    return applied


def _config(metadata=None, sampling=_SESSION_SAMPLING):
    settings = caf.Settings.from_env()
    return caf.build_trial_config(
        {"instance_id": "task-1", **(metadata or {})}, "http://s/sessions/s1/v1", sampling, settings
    )


def _verdict(reward=1.0):
    t0 = datetime(2026, 1, 1)
    stamp = SimpleNamespace(started_at=t0, finished_at=t0 + timedelta(seconds=10))
    return SimpleNamespace(
        exception_info=None,
        verifier_result=SimpleNamespace(rewards={"reward": reward}),
        agent_result=SimpleNamespace(n_input_tokens=10, n_output_tokens=2, cost_usd=None, n_steps=3, metadata={}),
        started_at=t0,
        finished_at=t0 + timedelta(seconds=30),
        environment_setup=stamp,
        agent_setup=stamp,
        agent_execution=stamp,
        verifier=stamp,
    )


def _run(metadata=None):
    return asyncio.run(
        caf.run(
            "http://trainer:30000/sessions/s1", [], _SESSION_SAMPLING, {"instance_id": "task-1", **(metadata or {})}
        )
    )


# --- settings ------------------------------------------------------------------


def test_the_settings_default_to_the_lite_osworld_template(tasks_dir):
    assert caf.Settings.from_env() == caf.Settings(
        capture_command="/opt/env/venv/bin/python /opt/lite-eval/capture.py",
        desktop_size=(1920, 1080),
        settle_sec=2.0,
        keep_screenshots=2,
    )


@pytest.mark.parametrize(
    ("var", "value", "match"),
    [
        ("HARBOR_CUA_DESKTOP_SIZE", "1920", "WIDTHxHEIGHT"),
        ("HARBOR_CUA_KEEP_SCREENSHOTS", "0", "at least 1"),
        ("HARBOR_CUA_SETTLE_SEC", "soon", "could not convert"),
    ],
)
def test_a_bad_setting_is_refused(tasks_dir, monkeypatch, var, value, match):
    monkeypatch.setenv(var, value)

    with pytest.raises(ValueError, match=match):
        caf.Settings.from_env()


# --- trial config ----------------------------------------------------------------


def test_computer_1_calls_the_session_from_the_worker_with_the_placeholder_key(tasks_dir):
    agent = _config().agent

    assert agent.name == "computer-1"
    assert agent.kwargs["api_base"] == "http://s/sessions/s1/v1"
    assert agent.kwargs["llm_kwargs"]["api_key"] == "dummy"
    assert agent.env == {"OPENAI_API_KEY": "dummy"}


def test_computer_1_sends_miles_sampling_on_every_call(tasks_dir):
    kwargs = _config().agent.kwargs

    assert kwargs["temperature"] == 1.0
    assert kwargs["llm_kwargs"] == {
        "top_p": 1.0,
        "top_k": -1,
        "max_tokens": 512,
        "stop_token_ids": [151645],
        "api_key": "dummy",
    }
    assert (kwargs["provider"], kwargs["enable_images"]) == ("litellm", True)
    assert _config(sampling={"max_tokens": 64}).agent.kwargs["temperature"] is None


def test_computer_1_sees_the_desktop_size_and_its_limits(tasks_dir, monkeypatch):
    monkeypatch.setenv("HARBOR_CUA_DESKTOP_SIZE", "1280x720")
    monkeypatch.setenv("HARBOR_AGENT_MAX_ITERATIONS", "30")
    monkeypatch.setenv("AGENT_MAX_OUTPUT_TOKENS", "1024")
    kwargs = _config().agent.kwargs

    assert [kwargs[k] for k in ("desktop_width", "desktop_height", "window_width", "window_height")] == [
        1280,
        720,
        1280,
        720,
    ]
    assert (kwargs["max_turns"], kwargs["model_info"]["max_output_tokens"]) == (30, 1024)


def test_computer_1_never_receives_max_seq_len(tasks_dir, monkeypatch):
    monkeypatch.setenv("HARBOR_MAX_SEQ_LEN", "8192")

    assert "max_seq_len" not in _config({"max_seq_len": 4096}).agent.kwargs


def test_the_rest_of_the_trial_is_the_harbor_examples(tasks_dir, monkeypatch):
    monkeypatch.setenv("HARBOR_ENV_KWARGS", '{"prebuilt_template_id": "desktop"}')
    cfg = _config()

    assert cfg.task.path == tasks_dir / "task-1"
    assert cfg.environment.kwargs["prebuilt_template_id"] == "desktop"
    assert cfg.agent.model_name == "openai/model"


def test_another_harness_is_refused(tasks_dir):
    with pytest.raises(ValueError, match="computer-1 only"):
        _config({"agent_name": "terminus-2"})


# --- run and preflight -------------------------------------------------------------


def test_run_patches_computer_1_and_returns_the_verdict(tasks_dir, fake_harbor, patches_applied, monkeypatch):
    monkeypatch.setenv("HARBOR_CUA_SETTLE_SEC", "0.5")
    fake_harbor.result = _verdict(reward=1.0)

    out = _run({"agent_name": "computer-1"})

    assert (out["reward"], out["exit_status"]) == (1.0, "Submitted")
    assert out["trial_dir"].endswith("task-1")
    assert patches_applied == [
        {
            "settle_sec": 0.5,
            "capture_command": "/opt/env/venv/bin/python /opt/lite-eval/capture.py",
            "keep_screenshots": 2,
        }
    ]
    (trial,) = fake_harbor.created
    assert trial.config.agent.kwargs["api_base"] == "http://trainer:30000/sessions/s1/v1"


def test_run_scores_a_timeout_zero(tasks_dir, fake_harbor, monkeypatch):
    fake_harbor.result = _verdict()
    fake_harbor.run_delay_s = 10
    monkeypatch.setenv("AGENT_TRIAL_TIMEOUT", "0")

    assert _run() == {"reward": 0.0, "exit_status": "TimeLimitExceeded", "eval_report": {}, "agent_metrics": {}}


def test_run_scores_a_trial_exception_zero(tasks_dir, fake_harbor):
    fake_harbor.result = RuntimeError("sandbox exploded")

    assert _run()["exit_status"] == "AgentError"


def test_run_discards_a_trial_whose_sandbox_never_started(tasks_dir, fake_harbor):
    fake_harbor.result = SimpleNamespace(
        exception_info=SimpleNamespace(exception_type="EnvironmentStartTimeoutError", exception_message="boom"),
        verifier_result=None,
        agent_result=None,
        agent_setup=None,
        agent_execution=None,
    )

    with pytest.raises(InfraAbort, match="EnvironmentStartTimeoutError: boom") as raised:
        _run()
    assert raised.value.exit_status == "SandboxUnavailable"


def test_run_refuses_a_bad_setting_before_any_trial(tasks_dir, fake_harbor, monkeypatch):
    monkeypatch.setenv("HARBOR_CUA_KEEP_SCREENSHOTS", "0")

    with pytest.raises(ValueError, match="at least 1"):
        _run()
    assert fake_harbor.created == []


def test_preflight_checks_the_settings_and_applies_the_patches(tasks_dir, patches_applied, monkeypatch):
    asyncio.run(caf.preflight(SimpleNamespace()))
    assert len(patches_applied) == 1

    monkeypatch.setenv("HARBOR_CUA_DESKTOP_SIZE", "wide")
    with pytest.raises(ValueError, match="WIDTHxHEIGHT"):
        asyncio.run(caf.preflight(SimpleNamespace()))


def test_worker_env_ignores_the_harbor_examples_module_vars(monkeypatch):
    monkeypatch.setenv("HARBOR_AGENT_IMPORT_PATH", "no_such_agent_module:Agent")
    monkeypatch.setenv("HARBOR_VERIFIER_IMPORT_PATH", "no_such_verifier_module:Verifier")

    assert caf.WORKER_ENV == ("HARBOR_*", "AGENT_*")
