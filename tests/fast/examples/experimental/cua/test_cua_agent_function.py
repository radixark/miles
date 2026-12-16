"""Offline tests for the computer-1 agent function (no Harbor, no sandbox).

``harbor`` and ``e2b`` are faked in sys.modules; the contract against the real
package is test_cua_contract.py.
"""

import asyncio
import enum
import json
import sys
import types
from datetime import datetime, timedelta
from types import SimpleNamespace

import computer_1_patches
import cua_agent_function as caf
import harbor_agent_function as haf
import pytest

from miles.rollout.agentic.agent_function import InfraAbort

_SESSION_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "max_tokens": 512, "stop_token_ids": [151645]}
_CUA_ENV = (
    "HARBOR_AGENT_IMPORT_PATH",
    "HARBOR_AGENT_KWARGS",
    "HARBOR_VERIFIER_IMPORT_PATH",
    "HARBOR_VERIFIER_KWARGS",
    "HARBOR_VERIFIER_TIMEOUT_SEC",
    "HARBOR_AGENT_MAX_ITERATIONS",
    "HARBOR_MAX_SEQ_LEN",
    "HARBOR_CUA_COORDINATE_SPACE",
    "HARBOR_CUA_DESKTOP",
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
    computer_1 = types.ModuleType("harbor.agents.computer_1.computer_1")
    e2b = types.ModuleType("e2b")
    e2b.Template = SimpleNamespace(exists=lambda name: False)
    e2b.ConnectionConfig = lambda: SimpleNamespace(api_url="https://e2b.invalid")
    modules = [config, env_type, trial_mod, computer_1, e2b]
    for name in ("harbor", "harbor.models", "harbor.models.trial", "harbor.trial", "harbor.agents"):
        modules.append(types.ModuleType(name))
    modules.append(types.ModuleType("harbor.agents.computer_1"))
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


def _config(metadata=None, sampling=_SESSION_SAMPLING):
    return caf.build_trial_config({"instance_id": "task-1", **(metadata or {})}, "http://s/sessions/s1/v1", sampling)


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


# --- trial config ----------------------------------------------------------


def test_computer_1_calls_the_session_from_the_worker(tasks_dir):
    agent = _config().agent

    assert agent.name == "computer-1" and agent.import_path is None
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


def test_computer_1_leaves_an_unset_temperature_to_the_session(tasks_dir):
    assert _config(sampling={"max_tokens": 64}).agent.kwargs["temperature"] is None


def test_computer_1_never_receives_max_seq_len(tasks_dir, monkeypatch):
    monkeypatch.setenv("HARBOR_MAX_SEQ_LEN", "8192")

    assert "max_seq_len" not in _config({"max_seq_len": 4096}).agent.kwargs
    assert "max_seq_len" not in _config().agent.kwargs


def test_computer_1_takes_its_turn_cap_and_model_window_from_the_env(tasks_dir, monkeypatch):
    assert "max_turns" not in _config().agent.kwargs

    monkeypatch.setenv("HARBOR_AGENT_MAX_ITERATIONS", "30")
    monkeypatch.setenv("AGENT_MAX_INPUT_TOKENS", "32768")
    monkeypatch.setenv("AGENT_MAX_OUTPUT_TOKENS", "1024")
    kwargs = _config().agent.kwargs

    assert kwargs["max_turns"] == 30
    assert (kwargs["model_info"]["max_input_tokens"], kwargs["model_info"]["max_output_tokens"]) == (32768, 1024)


def test_the_rest_of_the_trial_is_the_harbor_examples(tasks_dir, monkeypatch):
    monkeypatch.setenv("HARBOR_ENV_TYPE", "agentenv")
    monkeypatch.setenv("HARBOR_ENV_KWARGS", '{"prebuilt_template_id": "desktop"}')
    cfg = _config()

    assert cfg.task.path == tasks_dir / "task-1"
    assert cfg.environment.type.value == "agentenv"
    assert cfg.environment.kwargs["prebuilt_template_id"] == "desktop"
    assert cfg.agent.model_name == "openai/model"


@pytest.mark.parametrize("agent_name", ["terminus-2", "mini-swe-agent"])
def test_another_harness_is_refused(tasks_dir, agent_name):
    with pytest.raises(ValueError, match="computer-1 only"):
        _config({"agent_name": agent_name})


def test_an_agent_import_path_replaces_computer_1s_class(tasks_dir, monkeypatch):
    monkeypatch.setenv("HARBOR_AGENT_IMPORT_PATH", "pkg.agent:MyComputer1")
    agent = _config({"agent_name": "computer-1"}).agent

    assert (agent.import_path, agent.name) == ("pkg.agent:MyComputer1", None)
    assert agent.kwargs["api_base"] == "http://s/sessions/s1/v1"


def test_agent_kwargs_join_the_bindings_own(tasks_dir, monkeypatch):
    extra = {"desktop_width": 1920, "desktop_height": 1080}
    monkeypatch.setenv("HARBOR_AGENT_KWARGS", json.dumps(extra))
    kwargs = _config().agent.kwargs

    assert {key: kwargs[key] for key in extra} == extra
    assert kwargs["api_base"] == "http://s/sessions/s1/v1"


@pytest.mark.parametrize("owned", ["temperature", "llm_kwargs", "model_info", "api_base"])
def test_agent_kwargs_cannot_replace_what_the_binding_sets(tasks_dir, monkeypatch, owned):
    monkeypatch.setenv("HARBOR_AGENT_KWARGS", json.dumps({owned: 0.7}))

    with pytest.raises(ValueError, match=owned):
        _config()


def test_a_verifier_class_reaches_harbor_with_its_kwargs_and_timeout(tasks_dir, monkeypatch):
    monkeypatch.setenv("HARBOR_VERIFIER_IMPORT_PATH", "pkg.verify:HostVerifier")
    monkeypatch.setenv("HARBOR_VERIFIER_KWARGS", '{"read_limit_mb": 64}')
    monkeypatch.setenv("HARBOR_VERIFIER_TIMEOUT_SEC", "600")
    verifier = _config().verifier

    assert (verifier.import_path, verifier.kwargs, verifier.override_timeout_sec) == (
        "pkg.verify:HostVerifier",
        {"read_limit_mb": 64},
        600.0,
    )


def test_without_a_verifier_class_the_task_keeps_its_tests(tasks_dir, monkeypatch):
    assert not hasattr(_config(), "verifier")

    monkeypatch.setenv("HARBOR_VERIFIER_TIMEOUT_SEC", "600")
    verifier = _config().verifier
    assert (verifier.override_timeout_sec, getattr(verifier, "import_path", None)) == (600.0, None)


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"HARBOR_VERIFIER_KWARGS": '{"x": 1}'}, "HARBOR_VERIFIER_IMPORT_PATH"),
        ({"HARBOR_AGENT_KWARGS": "[1]"}, "JSON object"),
        ({"HARBOR_VERIFIER_IMPORT_PATH": "pkg:V", "HARBOR_VERIFIER_KWARGS": '"x"'}, "JSON object"),
    ],
)
def test_malformed_agent_or_verifier_settings_stop_the_sample(tasks_dir, monkeypatch, env, match):
    for var, value in env.items():
        monkeypatch.setenv(var, value)

    with pytest.raises(ValueError, match=match):
        _config()


# --- run ---------------------------------------------------------------------


def test_run_hands_computer_1_the_session_and_returns_the_verdict(tasks_dir, fake_harbor):
    fake_harbor.result = _verdict(reward=1.0)

    out = _run({"agent_name": "computer-1"})

    assert (out["reward"], out["exit_status"]) == (1.0, "Submitted")
    assert out["trial_dir"].endswith("task-1")
    (trial,) = fake_harbor.created
    kwargs = trial.config.agent.kwargs
    assert kwargs["api_base"] == "http://trainer:30000/sessions/s1/v1"
    assert (kwargs["temperature"], kwargs["llm_kwargs"]["max_tokens"]) == (1.0, 512)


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


@pytest.mark.parametrize(
    ("var", "value", "match"),
    [
        ("HARBOR_CUA_COORDINATE_SPACE", "pixels", "normalized_0_999"),
        ("HARBOR_CUA_DESKTOP", "xfce", "existing"),
    ],
)
def test_run_refuses_an_unknown_patch_setting_before_any_trial(tasks_dir, fake_harbor, monkeypatch, var, value, match):
    monkeypatch.setattr(computer_1_patches, "_coordinate_space_applied", False)
    monkeypatch.setattr(computer_1_patches, "_desktop_applied", False)
    monkeypatch.setenv(var, value)

    with pytest.raises(ValueError, match=match):
        _run()
    assert fake_harbor.created == []


def test_preflight_refuses_an_unknown_patch_setting(tasks_dir, monkeypatch):
    monkeypatch.setattr(computer_1_patches, "_desktop_applied", False)
    monkeypatch.setenv("HARBOR_CUA_DESKTOP", "xfce")

    with pytest.raises(ValueError, match="existing"):
        asyncio.run(caf.preflight(SimpleNamespace()))


def test_preflight_builds_a_computer_1_trial(tasks_dir, monkeypatch):
    monkeypatch.setenv("HARBOR_AGENT_KWARGS", '{"temperature": 0.5}')

    with pytest.raises(ValueError, match="temperature"):
        asyncio.run(caf.preflight(SimpleNamespace()))


def test_worker_env_is_the_harbor_examples(monkeypatch):
    monkeypatch.delenv("HARBOR_AGENT_IMPORT_PATH", raising=False)
    monkeypatch.delenv("HARBOR_VERIFIER_IMPORT_PATH", raising=False)

    assert caf.WORKER_ENV == haf.WORKER_ENV
    assert "HARBOR_*" in caf.WORKER_ENV
