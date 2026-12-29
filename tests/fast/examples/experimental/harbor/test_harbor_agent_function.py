"""Offline tests for the in-process Harbor agent function (no Harbor, no sandbox).

The ``harbor`` and ``e2b`` packages are faked in sys.modules (module-local
autouse fixtures), so these tests run where Harbor is not installed. The
contract against the REAL package lives in test_harbor_contract.py.
"""

import asyncio
import enum
import os
import sys
import types
from datetime import datetime, timedelta
from types import SimpleNamespace

import harbor_agent_function as haf
import pytest


class _EnvironmentType(str, enum.Enum):
    DOCKER = "docker"
    DAYTONA = "daytona"
    E2B = "e2b"
    AGENTENV = "agentenv"
    MODAL = "modal"
    NOVITA = "novita"


def _record(name):
    def ctor(**kwargs):
        return SimpleNamespace(_kind=name, **kwargs)

    return ctor


class FakeTrial:
    """Records the config it was created with; ``run`` returns a scripted result."""

    created: list = []
    result = None
    run_delay_s = 0.0
    create_error = None
    env_factory = None
    run_hook = None

    def __init__(self, config):
        self.config = config
        self.paths = SimpleNamespace(trial_dir=f"/tmp/harbor_trials/{config.task.path.name}")
        if (factory := type(self).env_factory) is not None:
            self.agent_environment = factory(config)

    @classmethod
    async def create(cls, config):
        if cls.create_error is not None:
            raise cls.create_error
        trial = cls(config)
        cls.created.append(trial)
        return trial

    async def run(self):
        import asyncio

        if self.run_delay_s:
            await asyncio.sleep(self.run_delay_s)
        if (hook := type(self).run_hook) is not None:
            return await hook(self)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.fixture(autouse=True)
def fake_harbor(monkeypatch):
    harbor = types.ModuleType("harbor")
    models = types.ModuleType("harbor.models")
    env_type = types.ModuleType("harbor.models.environment_type")
    env_type.EnvironmentType = _EnvironmentType
    trial_models = types.ModuleType("harbor.models.trial")
    config = types.ModuleType("harbor.models.trial.config")
    for name in ("AgentConfig", "TaskConfig", "TrialConfig", "VerifierConfig", "EnvironmentConfig"):
        setattr(config, name, _record(name))
    trial_pkg = types.ModuleType("harbor.trial")
    trial_mod = types.ModuleType("harbor.trial.trial")
    trial_mod.Trial = FakeTrial
    for mod in (harbor, models, env_type, trial_models, config, trial_pkg, trial_mod):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    FakeTrial.created = []
    FakeTrial.result = None
    FakeTrial.run_delay_s = 0.0
    FakeTrial.create_error = None
    FakeTrial.env_factory = None
    FakeTrial.run_hook = None
    yield FakeTrial


class FakeTemplate:
    """Answers the E2B template lookups the preflight sends; ``error`` makes them fail."""

    looked_up: list = []
    error = None

    @classmethod
    def exists(cls, name):
        cls.looked_up.append(name)
        if cls.error is not None:
            raise cls.error
        return False


class _AuthenticationException(Exception):
    pass


@pytest.fixture(autouse=True)
def fake_e2b(monkeypatch):
    e2b = types.ModuleType("e2b")
    e2b.Template = FakeTemplate
    e2b.ConnectionConfig = lambda: SimpleNamespace(api_url=os.getenv("E2B_API_URL", "https://api.e2b.app"))
    monkeypatch.setitem(sys.modules, "e2b", e2b)
    FakeTemplate.looked_up = []
    FakeTemplate.error = None
    yield FakeTemplate


def run_async(coro):
    return asyncio.run(coro)


@pytest.fixture
def tasks_dir(tmp_path, monkeypatch):
    (tmp_path / "task-1").mkdir()
    monkeypatch.setenv("HARBOR_TASKS_DIR", str(tmp_path))
    monkeypatch.setenv("HARBOR_ENV_TYPE", "e2b")
    # so tests never read a real key file from the developer's machine
    monkeypatch.setenv("E2B_API_KEY", "test-key")
    monkeypatch.delenv("HARBOR_ENV_KWARGS", raising=False)
    monkeypatch.delenv("HARBOR_CPU_ENFORCEMENT_POLICY", raising=False)
    monkeypatch.delenv("HARBOR_MEMORY_ENFORCEMENT_POLICY", raising=False)
    for var in (
        "AGENT_TIMEOUT",
        "AGENT_TRIAL_TIMEOUT",
        "HARBOR_AGENT_TIMEOUT_SCALE",
        "HARBOR_AGENT_TIMEOUT_MAX",
        "HARBOR_ACTIVE_TIMEOUT",
        "HARBOR_ACTIVE_TIMEOUT_ROUTER_URL",
        "HARBOR_MAX_PAUSE_ALLOWANCE_SEC",
        "SGLANG_ROUTER_URL",
        "E2B_MAX_CONNECTIONS",
        "E2B_START_MIN_GAP_SECS",
    ):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


def _verdict(reward=1.0, **agent_fields):
    t0 = datetime(2026, 1, 1, 0, 0, 0)
    return SimpleNamespace(
        exception_info=None,
        verifier_result=SimpleNamespace(rewards={"reward": reward}),
        agent_result=SimpleNamespace(
            n_input_tokens=1000,
            n_output_tokens=200,
            cost_usd=None,
            n_steps=7,
            metadata={"tool_calls": 5},
            **agent_fields,
        ),
        started_at=t0,
        finished_at=t0 + timedelta(seconds=90),
        environment_setup=SimpleNamespace(started_at=t0, finished_at=t0 + timedelta(seconds=10)),
        agent_setup=None,
        agent_execution=SimpleNamespace(started_at=t0 + timedelta(seconds=10), finished_at=t0 + timedelta(seconds=80)),
        verifier=SimpleNamespace(started_at=t0 + timedelta(seconds=80), finished_at=t0 + timedelta(seconds=90)),
    )


# --- trial config ----------------------------------------------------------


def test_environment_type_is_passed_straight_through(tasks_dir, monkeypatch):
    monkeypatch.setenv("HARBOR_ENV_TYPE", "modal")
    monkeypatch.setenv("HARBOR_ENV_KWARGS", '{"passthrough_probe": 1}')
    cfg = haf.build_trial_config({"instance_id": "task-1", "agent_name": "mini-swe-agent"}, "http://s/v1", {})
    assert cfg.environment.type.value == "modal"
    assert cfg.environment.kwargs == {"passthrough_probe": 1}
    assert cfg.environment.delete is True


def test_daytona_reclaim_timer_outlasts_the_trial_cap(tasks_dir, monkeypatch):
    """Harbor's Daytona defaults never reclaim a sandbox a killed worker left
    behind; ours must, without ever stopping a live trial."""
    monkeypatch.setenv("HARBOR_ENV_TYPE", "daytona")
    monkeypatch.setenv("AGENT_TRIAL_TIMEOUT", "1200")  # 20 minutes
    cfg = haf.build_trial_config({"instance_id": "task-1", "agent_name": "mini-swe-agent"}, "http://s/v1", {})
    assert cfg.environment.kwargs == {"auto_stop_interval_mins": 50, "auto_delete_interval_mins": 1440}

    monkeypatch.setenv("HARBOR_ENV_KWARGS", '{"auto_stop_interval_mins": 45, "auto_snapshot": true}')
    cfg = haf.build_trial_config({"instance_id": "task-1", "agent_name": "mini-swe-agent"}, "http://s/v1", {})
    assert cfg.environment.kwargs == {
        "auto_stop_interval_mins": 45,  # the caller's value wins when it is safe
        "auto_delete_interval_mins": 1440,
        "auto_snapshot": True,
    }

    monkeypatch.setenv("HARBOR_ENV_KWARGS", '{"auto_stop_interval_mins": 20}')
    with pytest.raises(ValueError, match="mid-trial"):
        haf.build_trial_config({"instance_id": "task-1", "agent_name": "mini-swe-agent"}, "http://s/v1", {})


@pytest.mark.parametrize("env_type", ["e2b", "agentenv"])
def test_e2b_max_lifetime_outlasts_the_trial_cap(tasks_dir, monkeypatch, env_type):
    """A sandbox Harbor keeps renewing must still end soon after the longest
    trial could, and never while a trial runs."""
    monkeypatch.setenv("HARBOR_ENV_TYPE", env_type)
    monkeypatch.setenv("AGENT_TRIAL_TIMEOUT", "1200")
    cfg = haf.build_trial_config({"instance_id": "task-1", "agent_name": "mini-swe-agent"}, "http://s/v1", {})
    assert cfg.environment.kwargs == {"max_lifetime_secs": 3000}  # and none of Daytona's reclaim timers

    monkeypatch.setenv("HARBOR_ENV_KWARGS", '{"max_lifetime_secs": 2400}')
    cfg = haf.build_trial_config({"instance_id": "task-1", "agent_name": "mini-swe-agent"}, "http://s/v1", {})
    assert cfg.environment.kwargs == {"max_lifetime_secs": 2400}  # the caller's value wins when it is safe

    monkeypatch.setenv("HARBOR_ENV_KWARGS", '{"max_lifetime_secs": 1200}')
    with pytest.raises(ValueError, match="mid-trial"):
        haf.build_trial_config({"instance_id": "task-1", "agent_name": "mini-swe-agent"}, "http://s/v1", {})


@pytest.mark.parametrize(
    "var, field, value",
    [
        ("HARBOR_OVERRIDE_CPUS", "override_cpus", 2),
        ("HARBOR_OVERRIDE_MEMORY_MB", "override_memory_mb", 20480),
        ("HARBOR_OVERRIDE_STORAGE_MB", "override_storage_mb", 10240),
    ],
)
def test_resource_overrides_reach_harbor_and_reject_nonpositive(tasks_dir, monkeypatch, var, field, value):
    monkeypatch.setenv(var, str(value))
    cfg = haf.build_trial_config({"instance_id": "task-1", "agent_name": "mini-swe-agent"}, "http://s/v1", {})
    assert getattr(cfg.environment, field) == value

    monkeypatch.setenv(var, "0")
    with pytest.raises(ValueError, match=var):
        haf.build_trial_config({"instance_id": "task-1", "agent_name": "mini-swe-agent"}, "http://s/v1", {})


@pytest.mark.parametrize(
    "var, field",
    [
        ("HARBOR_CPU_ENFORCEMENT_POLICY", "cpu_enforcement_policy"),
        ("HARBOR_MEMORY_ENFORCEMENT_POLICY", "memory_enforcement_policy"),
    ],
)
def test_resource_enforcement_policies_reach_harbor(tasks_dir, monkeypatch, var, field):
    monkeypatch.setenv(var, "request")

    cfg = haf.build_trial_config({"instance_id": "task-1", "agent_name": "mini-swe-agent"}, "http://s/v1", {})

    assert getattr(cfg.environment, field) == "request"


def test_unknown_environment_type_is_an_error_not_docker(tasks_dir, monkeypatch):
    """The agent server silently fell back to docker on an unknown HARBOR_ENV_TYPE; this path refuses."""
    monkeypatch.setenv("HARBOR_ENV_TYPE", "e2bb")
    with pytest.raises(ValueError):
        haf.build_trial_config({"instance_id": "task-1"}, "http://s/v1", {})


def test_environment_type_is_required(tasks_dir, monkeypatch):
    monkeypatch.delenv("HARBOR_ENV_TYPE")
    with pytest.raises(ValueError, match="HARBOR_ENV_TYPE"):
        haf.build_trial_config({"instance_id": "task-1"}, "http://s/v1", {})


def test_mini_swe_agent_binding_hands_the_session_url_through_openai_env(tasks_dir, monkeypatch):
    monkeypatch.setenv("AGENT_MODEL_NAME", "glm")
    cfg = haf.build_trial_config(
        {"instance_id": "task-1", "agent_name": "mini-swe-agent", "max_seq_len": 4096},
        "http://s/v1",
        {"temperature": 0.8},
    )
    assert cfg.agent.name == "mini-swe-agent"
    assert cfg.agent.model_name == "openai/glm"
    assert cfg.agent.env["OPENAI_API_BASE"] == "http://s/v1"
    assert cfg.agent.env["MSWEA_COST_TRACKING"] == "ignore_errors"
    assert cfg.agent.kwargs["max_seq_len"] == 4096
    assert cfg.agent.kwargs["model_info"]["max_output_tokens"] == 8192
    assert cfg.task.path.name == "task-1"


def test_terminus_2_binding_aborts_on_truncation_and_carries_sampling_params(tasks_dir, monkeypatch):
    monkeypatch.delenv("HARBOR_RESPONSE_LENGTH_POLICY", raising=False)
    cfg = haf.build_trial_config(
        {"instance_id": "task-1", "agent_name": "terminus-2"}, "http://s/v1", {"max_tokens": 512}
    )
    assert cfg.agent.kwargs["response_length_exceeded_policy"] == "abort"
    assert cfg.agent.kwargs["llm_call_kwargs"] == {"max_tokens": 512}
    assert cfg.agent.kwargs["api_base"] == "http://s/v1"
    # no top-level api_key parameter on Terminus2; litellm gets it per call via llm_kwargs
    assert cfg.agent.kwargs["llm_kwargs"] == {"api_key": "dummy"}
    assert "api_key" not in cfg.agent.kwargs
    assert cfg.agent.env == {"OPENAI_API_KEY": "dummy", "OPENAI_API_BASE": "http://s/v1"}


def test_claude_code_binding_uses_anthropic_env(tasks_dir, monkeypatch):
    monkeypatch.setenv("AGENT_MAX_OUTPUT_TOKENS", "4096")
    cfg = haf.build_trial_config({"instance_id": "task-1", "agent_name": "claude-code"}, "http://s/sess/v1", {})
    # the session root: the SDK appends /v1/messages, the server route is
    # /sessions/{id}/v1/messages -- a /v1-suffixed base would 404 on /v1/v1/messages
    assert cfg.agent.env["ANTHROPIC_BASE_URL"] == "http://s/sess"
    assert cfg.agent.env["ENABLE_TOOL_SEARCH"] == "false"
    assert cfg.agent.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "4096"
    assert cfg.agent.kwargs["disallowed_tools"] == "WebSearch,WebFetch"


def test_opencode_binding_remaps_the_openai_provider(tasks_dir, monkeypatch):
    """OpenCode resolves provider id "openai" to the Responses API, which the session server rejects."""
    monkeypatch.setenv("AGENT_MODEL_NAME", "glm")
    monkeypatch.delenv("AGENT_MAX_OUTPUT_TOKENS", raising=False)
    cfg = haf.build_trial_config(
        {"instance_id": "task-1", "agent_name": "opencode", "max_seq_len": 65536}, "http://s/v1", {"max_tokens": 512}
    )
    assert cfg.agent.model_name == "openai-compatible/glm"
    provider = cfg.agent.kwargs["opencode_config"]["provider"]
    entry = provider["openai-compatible"]
    assert entry["npm"] == "@ai-sdk/openai-compatible"
    assert entry["options"]["baseURL"] == "http://s/v1"
    # limits: without them OpenCode never auto-compacts a custom-provider model
    assert entry["models"]["glm"] == {"limit": {"context": 65536, "output": 512}}
    # both URL vars: OpenCode consults OPENAI_BASE_URL, litellm-style agents OPENAI_API_BASE
    assert cfg.agent.env["OPENAI_BASE_URL"] == "http://s/v1"
    assert cfg.agent.env["OPENAI_API_BASE"] == "http://s/v1"
    # no turn cap: OpenCode has no flag for it, a kwarg would be silently discarded
    assert "max_turns" not in cfg.agent.kwargs


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("openai/glm", ("openai-compatible", "glm")),
        ("bare-model", ("openai-compatible", "bare-model")),
        ("anthropic/claude", ("anthropic", "claude")),
    ],
)
def test_opencode_provider_split(model, expected):
    assert haf._opencode_provider_model(model) == expected


@pytest.mark.parametrize("bad", ["", "../etc", "no-such-task"])
def test_instance_id_must_name_a_task_dir(tasks_dir, bad):
    with pytest.raises((ValueError, FileNotFoundError)):
        haf.build_trial_config({"instance_id": bad}, "http://s/v1", {})


def test_task_dir_errors_name_every_instance_id_a_trial_would_reject(tasks_dir):
    """The launcher reports these before the run, in the words a trial would raise them."""
    errors = haf.task_dir_errors(tasks_dir, ["task-1", "", "../etc", "no-such-task"])
    assert errors == [
        "invalid instance_id ''",
        "invalid instance_id '../etc'",
        f"no Harbor task dir for 'no-such-task' under {tasks_dir}",
    ]


# --- result mapping --------------------------------------------------------


def test_verdict_maps_reward_metrics_and_timings():
    out = haf.trial_result_to_metadata(_verdict(reward=1.0))
    assert out["reward"] == 1.0
    assert out["exit_status"] == "Submitted"
    assert out["eval_report"] == {"reward": 1.0}
    m = out["agent_metrics"]
    assert m["turns"] == 7 and m["tool_calls"] == 5 and m["n_input_tokens"] == 1000
    assert m["total_time"] == 90.0 and m["env_setup_time"] == 10.0 and m["eval_time"] == 10.0
    assert "agent_setup_time" not in m


@pytest.mark.parametrize(
    ("exc_type", "exit_status"),
    [
        ("AgentTimeoutError", "TimeLimitExceeded"),
        ("EnvironmentStartTimeoutError", "TimeLimitExceeded"),
        ("SingleTurnMaxSeqLenExceededError", "SequenceLengthLimitExceeded"),
        ("RuntimeError", "AgentError"),
    ],
)
def test_harbor_exceptions_map_to_the_exit_status_vocabulary(exc_type, exit_status):
    result = SimpleNamespace(
        exception_info=SimpleNamespace(exception_type=exc_type), verifier_result=None, agent_result=None
    )
    out = haf.trial_result_to_metadata(result)
    assert out["reward"] == 0.0
    assert out["exit_status"] == exit_status


# --- entry -----------------------------------------------------------------


def test_run_returns_the_verdict_and_trial_dir(tasks_dir, fake_harbor):
    fake_harbor.result = _verdict(reward=1.0)

    out = run_async(
        haf.run(
            "http://trainer.tailnet:30000/sessions/s1",
            [],
            {"temperature": 0.8},
            {"instance_id": "task-1", "agent_name": "mini-swe-agent"},
        )
    )

    assert out["reward"] == 1.0 and out["exit_status"] == "Submitted"
    assert out["trial_dir"].endswith("task-1")
    (trial,) = fake_harbor.created
    # in-sandbox agents call the model from inside the sandbox: base_url already names the
    # instance the way the sandbox reaches it, so it goes through with only /v1 appended
    assert trial.config.agent.env["OPENAI_API_BASE"] == "http://trainer.tailnet:30000/sessions/s1/v1"


@pytest.mark.parametrize(("api_key", "expected"), [(None, "dummy"), ("per-session-secret", "per-session-secret")])
def test_run_keeps_worker_credentials_out_of_trials(tasks_dir, fake_harbor, monkeypatch, api_key, expected):
    fake_harbor.result = _verdict(reward=1.0)
    monkeypatch.setenv("AGENT_API_KEY", "worker-secret")

    run_async(
        haf.run(
            "http://trainer.tailnet:30000/sessions/s1",
            [],
            {},
            {"instance_id": "task-1", "agent_name": "terminus-2"},
            api_key=api_key,
        )
    )
    (terminus_trial,) = fake_harbor.created
    assert terminus_trial.config.agent.env["OPENAI_API_KEY"] == expected
    assert terminus_trial.config.agent.kwargs["llm_kwargs"]["api_key"] == expected

    claude_cfg = haf.build_trial_config(
        {"instance_id": "task-1", "agent_name": "claude-code"}, "http://s/sess/v1", {}, api_key=api_key
    )
    assert claude_cfg.agent.env["ANTHROPIC_API_KEY"] == expected


def test_run_scores_a_timeout_zero(tasks_dir, fake_harbor, monkeypatch):
    """The trial may still be running (the policy may be what stalls it): a negative sample, not a discard."""
    fake_harbor.result = _verdict()
    fake_harbor.run_delay_s = 10
    monkeypatch.setenv("AGENT_TRIAL_TIMEOUT", "0")

    out = run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))
    assert out == {"reward": 0.0, "exit_status": "TimeLimitExceeded", "eval_report": {}, "agent_metrics": {}}


@pytest.mark.parametrize("env_type", ["e2b", "agentenv"])
def test_run_resolves_the_provider_key_file_into_the_sdk_env_var(
    tasks_dir, fake_harbor, tmp_path, monkeypatch, env_type
):
    """The launcher forwards the key by PATH; the SDK reads its own env var, so
    the worker must resolve the file -- the gap the first live e2e run hit."""
    monkeypatch.setenv("HARBOR_ENV_TYPE", env_type)
    key_file = tmp_path / "api_key"
    key_file.write_text("e2b_test_key\n")
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    monkeypatch.setenv("E2B_API_KEY_FILE", str(key_file))
    fake_harbor.result = _verdict()

    run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))
    assert os.environ["E2B_API_KEY"] == "e2b_test_key"


def test_run_raises_when_no_provider_key_is_resolvable(tasks_dir, fake_harbor, monkeypatch):
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    monkeypatch.setenv("E2B_API_KEY_FILE", "/nonexistent/api_key")
    with pytest.raises(RuntimeError, match="no API key"):
        run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))
    assert fake_harbor.created == []


def test_run_scores_a_trial_exception_zero(tasks_dir, fake_harbor):
    fake_harbor.result = RuntimeError("sandbox exploded")
    out = run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))
    assert out["reward"] == 0.0 and out["exit_status"] == "AgentError"


def test_run_raises_on_a_missing_task_instead_of_scoring_zero(tasks_dir, fake_harbor):
    """A missing task dir is not the policy's doing: raising drops the sample instead of training on a zero reward."""
    with pytest.raises(FileNotFoundError):
        run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "missing"}))
    assert fake_harbor.created == []


@pytest.mark.parametrize("env_type", ["e2b", "agentenv"])
def test_preflight_passes_a_working_setup_without_running_a_trial(
    tasks_dir, fake_harbor, fake_aenv, fake_e2b, monkeypatch, env_type
):
    fake_aenv("aenv 0.2.5")
    monkeypatch.setenv("HARBOR_ENV_TYPE", env_type)
    run_async(haf.preflight(None))
    assert fake_harbor.created == []
    assert len(fake_e2b.looked_up) == 1


@pytest.mark.parametrize("env_type", ["e2b", "agentenv"])
def test_preflight_fails_when_the_e2b_api_refuses_the_request(tasks_dir, fake_aenv, fake_e2b, monkeypatch, env_type):
    """A wrong endpoint answers 401 just like a bad key, so the error must name the endpoint."""
    fake_aenv("aenv 0.2.5")
    monkeypatch.setenv("HARBOR_ENV_TYPE", env_type)
    monkeypatch.setenv("E2B_API_URL", "https://wrong.example")
    fake_e2b.error = _AuthenticationException("401: Unauthorized, please check your credentials.")
    with pytest.raises(RuntimeError, match="https://wrong.example.*401: Unauthorized"):
        run_async(haf.preflight(None))


def test_preflight_sends_no_e2b_request_for_other_backends(tasks_dir, fake_e2b, monkeypatch):
    """Other backends have no E2B key, so asking the E2B API would fail a working setup."""
    monkeypatch.setenv("HARBOR_ENV_TYPE", "docker")
    run_async(haf.preflight(None))
    assert fake_e2b.looked_up == []


@pytest.mark.parametrize(
    "env, error",
    [
        ({"HARBOR_TASKS_DIR": None}, "set HARBOR_TASKS_DIR"),
        ({"HARBOR_TASKS_DIR": "/nonexistent/tasks"}, "not a directory on this host"),
        ({"E2B_API_KEY": None, "E2B_API_KEY_FILE": "/nonexistent/api_key"}, "no API key"),
        ({"HARBOR_ENV_TYPE": "no-such-backend"}, "no-such-backend"),
        ({"HARBOR_ENV_KWARGS": "{not json"}, "Expecting property name"),
        # read only by the harnesses with a turn cap, so only a check under each harness catches it
        ({"HARBOR_AGENT_MAX_ITERATIONS": "ten"}, "invalid literal"),
    ],
)
def test_preflight_fails_a_setup_every_trial_would_fail_on(tasks_dir, monkeypatch, env, error):
    for var, value in env.items():
        if value is None:
            monkeypatch.delenv(var, raising=False)
        else:
            monkeypatch.setenv(var, value)
    with pytest.raises(Exception, match=error):
        run_async(haf.preflight(None))


def test_preflight_fails_a_tasks_dir_with_no_task_in_it(tasks_dir, tmp_path, monkeypatch):
    """A wrong path or an unfinished clone leaves every row without its task."""
    clone = tmp_path / "unfinished-clone"
    (clone / ".git").mkdir(parents=True)
    monkeypatch.setenv("HARBOR_TASKS_DIR", str(clone))
    with pytest.raises(FileNotFoundError, match="no Harbor task dir"):
        run_async(haf.preflight(None))


def test_preflight_fails_agentenv_without_aenv(tasks_dir, fake_aenv, monkeypatch):
    monkeypatch.setenv("HARBOR_ENV_TYPE", "agentenv")
    with pytest.raises(RuntimeError, match="aenv is not on PATH"):
        run_async(haf.preflight(None))


def test_preflight_fails_when_harbor_cannot_be_imported(tasks_dir, monkeypatch):
    monkeypatch.setitem(sys.modules, "harbor.trial.trial", None)
    with pytest.raises(ImportError):
        run_async(haf.preflight(None))


# --- sandbox telemetry -----------------------------------------------------


@pytest.fixture
def sandbox_reports(monkeypatch):
    """Capture every ``report_sandbox`` call made by ``harbor_agent_function``."""
    calls: list[dict] = []

    def fake_report_sandbox(
        sandbox_key,
        *,
        task=None,
        provider=None,
        sandbox_id=None,
        status="healthy",
        error=None,
    ):
        calls.append(
            {
                "sandbox_key": sandbox_key,
                "task": task,
                "provider": provider,
                "sandbox_id": sandbox_id,
                "status": status,
                "error": error,
            }
        )

    mod = types.ModuleType("miles.rollout.agentic.sandbox_reporter")
    mod.report_sandbox = fake_report_sandbox
    monkeypatch.setitem(sys.modules, "miles.rollout.agentic.sandbox_reporter", mod)
    return calls


class _FakeEnvironment:
    """Minimal stand-in for Harbor's ``BaseEnvironment`` with scriptable start/exec."""

    def __init__(self, *, sandbox_factory=None, start_error=None, exec_errors=None):
        self._sandbox = None
        self._sandbox_factory = sandbox_factory or (lambda: SimpleNamespace(sandbox_id="sbx-123"))
        self._start_error = start_error
        self._exec_errors = list(exec_errors or [])
        self.commands: list[str] = []

    async def start(self, force_build: bool = False):
        if self._start_error is not None:
            raise self._start_error
        self._sandbox = self._sandbox_factory()

    async def exec(self, command: str, **kwargs):
        self.commands.append(command)
        if self._exec_errors:
            err = self._exec_errors.pop(0)
            if err is not None:
                raise err
        return SimpleNamespace(stdout="ok", stderr="", return_code=0)

    async def stop(self, delete: bool = True):
        self._sandbox = None


def _attach_trial_name(monkeypatch, trial_name: str) -> None:
    """Give fake ``TrialConfig`` instances a deterministic ``trial_name``, like real Harbor."""
    config_mod = sys.modules["harbor.models.trial.config"]
    base = _record("TrialConfig")
    monkeypatch.setattr(config_mod, "TrialConfig", lambda **kw: base(trial_name=trial_name, **kw))


def test_run_reports_full_healthy_sandbox_lifecycle_and_retains_sandbox_id_on_teardown(
    tasks_dir, fake_harbor, sandbox_reports, monkeypatch
):
    monkeypatch.setenv("HARBOR_ENV_TYPE", "agentenv")
    _attach_trial_name(monkeypatch, "task-1__20261221__abc1234")
    fake_harbor.env_factory = lambda cfg: _FakeEnvironment(
        sandbox_factory=lambda: SimpleNamespace(sandbox_id="sbx-e2b-42")
    )

    async def run_trial(trial):
        await trial.agent_environment.start(force_build=False)
        await trial.agent_environment.exec("echo setup")
        await trial.agent_environment.exec("pytest")
        # Harbor clears env._sandbox during teardown before Trial.run returns
        await trial.agent_environment.stop(delete=True)
        return _verdict(reward=1.0)

    fake_harbor.run_hook = run_trial

    out = run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))

    assert out["reward"] == 1.0 and out["exit_status"] == "Submitted"
    assert sandbox_reports == [
        {
            "sandbox_key": "task-1__20261221__abc1234",
            "task": "task-1",
            "provider": "agentenv",
            "sandbox_id": None,
            "status": "healthy",
            "error": None,
        },
        {
            "sandbox_key": "task-1__20261221__abc1234",
            "task": "task-1",
            "provider": "agentenv",
            "sandbox_id": "sbx-e2b-42",
            "status": "healthy",
            "error": None,
        },
        {
            "sandbox_key": "task-1__20261221__abc1234",
            "task": "task-1",
            "provider": "agentenv",
            "sandbox_id": "sbx-e2b-42",
            "status": "healthy",
            "error": None,
        },
        {
            "sandbox_key": "task-1__20261221__abc1234",
            "task": "task-1",
            "provider": "agentenv",
            "sandbox_id": "sbx-e2b-42",
            "status": "healthy",
            "error": None,
        },
        {
            "sandbox_key": "task-1__20261221__abc1234",
            "task": "task-1",
            "provider": "agentenv",
            "sandbox_id": "sbx-e2b-42",
            "status": "finished",
            "error": None,
        },
    ]


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        (SimpleNamespace(sandbox_id="direct-1"), "direct-1"),
        (SimpleNamespace(_sandbox_id="priv-1"), "priv-1"),
        (SimpleNamespace(_sandbox=SimpleNamespace(sandbox_id="e2b-1")), "e2b-1"),
        (SimpleNamespace(_sandbox=SimpleNamespace(object_id="sb-modal-1")), "sb-modal-1"),
        (SimpleNamespace(_sandbox=SimpleNamespace(id="daytona-1")), "daytona-1"),
        (SimpleNamespace(_sandbox=None), None),
        (SimpleNamespace(_sandbox=SimpleNamespace(id=lambda: "not-a-str")), None),
        (SimpleNamespace(sandbox_id=""), None),
        (None, None),
    ],
    ids=[
        "direct-attr",
        "private-attr",
        "e2b-sandbox-id",
        "modal-object-id",
        "daytona-id",
        "unstarted",
        "non-string-attr",
        "empty-string",
        "none-env",
    ],
)
def test_environment_sandbox_id_handles_each_provider_shape(env, expected):
    assert haf._environment_sandbox_id(env) == expected


@pytest.mark.parametrize(
    "exc_type",
    [
        "EnvironmentStartTimeoutError",
        "AgentTimeoutError",
        "NonZeroAgentExitCodeError",
        "BuildException",
    ],
)
def test_failed_trial_reports_only_exception_type(tasks_dir, fake_harbor, sandbox_reports, exc_type):
    fake_harbor.result = SimpleNamespace(
        exception_info=SimpleNamespace(
            exception_type=exc_type, exception_message="provider output: private-task-data"
        ),
        verifier_result=None,
        agent_result=None,
    )

    run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))

    assert [(r["status"], r["error"]) for r in sandbox_reports] == [
        ("healthy", None),
        ("error", exc_type),
        ("finished", None),
    ]
    assert len({r["sandbox_key"] for r in sandbox_reports}) == 1


@pytest.mark.parametrize("exc_type", ["MaxSeqLenExceededError", "SingleTurnMaxSeqLenExceededError"])
def test_run_does_not_mark_sequence_length_truncation_as_a_sandbox_error(
    tasks_dir, fake_harbor, sandbox_reports, exc_type
):
    fake_harbor.result = SimpleNamespace(
        exception_info=SimpleNamespace(exception_type=exc_type, exception_message="hit max_seq_len"),
        verifier_result=None,
        agent_result=None,
    )

    out = run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))

    assert out["exit_status"] == "SequenceLengthLimitExceeded"
    assert [(r["status"], r["error"]) for r in sandbox_reports] == [("healthy", None), ("finished", None)]


def test_run_reports_error_when_trial_returns_no_verifier_result(tasks_dir, fake_harbor, sandbox_reports):
    fake_harbor.result = SimpleNamespace(exception_info=None, verifier_result=None, agent_result=None)

    out = run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))

    assert out["exit_status"] == "AgentError"
    assert [(r["status"], r["error"]) for r in sandbox_reports] == [
        ("healthy", None),
        ("error", "AgentError: trial finished without verifier result"),
        ("finished", None),
    ]


def test_run_reports_env_start_failure_once_even_when_trial_records_it(tasks_dir, fake_harbor, sandbox_reports):
    fake_harbor.env_factory = lambda cfg: _FakeEnvironment(start_error=RuntimeError("503 overloaded"))

    async def run_trial(trial):
        try:
            await trial.agent_environment.start(force_build=False)
        except Exception as e:
            return SimpleNamespace(
                exception_info=SimpleNamespace(exception_type=type(e).__name__, exception_message=str(e)),
                verifier_result=None,
                agent_result=None,
            )

    fake_harbor.run_hook = run_trial

    run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))

    assert [(r["status"], r["error"]) for r in sandbox_reports] == [
        ("healthy", None),
        ("error", "RuntimeError"),
        ("finished", None),
    ]


def test_run_recovers_to_healthy_after_transient_exec_error(tasks_dir, fake_harbor, sandbox_reports):
    fake_harbor.env_factory = lambda cfg: _FakeEnvironment(exec_errors=[OSError("stream reset"), None])

    async def run_trial(trial):
        await trial.agent_environment.start(force_build=False)
        with pytest.raises(OSError):
            await trial.agent_environment.exec("flaky")
        await trial.agent_environment.exec("retry-ok")
        return _verdict(reward=1.0)

    fake_harbor.run_hook = run_trial

    out = run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))

    assert out["exit_status"] == "Submitted"
    assert [(r["status"], r["error"]) for r in sandbox_reports] == [
        ("healthy", None),
        ("healthy", None),
        ("error", "OSError"),
        ("healthy", None),
        ("finished", None),
    ]


def test_run_reasserts_trial_error_if_cleanup_exec_ran_after_failure(tasks_dir, fake_harbor, sandbox_reports):
    fake_harbor.env_factory = lambda cfg: _FakeEnvironment(exec_errors=[OSError("agent died"), None])

    async def run_trial(trial):
        await trial.agent_environment.start(force_build=False)
        try:
            await trial.agent_environment.exec("agent-step")
        except OSError as e:
            # Harbor's _recover_outputs can exec cleanup commands after recording the error
            await trial.agent_environment.exec("rm -f /tmp/tmp.tar.gz")
            return SimpleNamespace(
                exception_info=SimpleNamespace(exception_type=type(e).__name__, exception_message=str(e)),
                verifier_result=None,
                agent_result=None,
            )

    fake_harbor.run_hook = run_trial

    run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))

    assert [(r["status"], r["error"]) for r in sandbox_reports] == [
        ("healthy", None),
        ("healthy", None),
        ("error", "OSError"),
        ("healthy", None),
        ("error", "OSError"),
        ("finished", None),
    ]


def test_run_reports_timeout_as_error_then_finished(tasks_dir, fake_harbor, sandbox_reports, monkeypatch):
    fake_harbor.result = _verdict()
    fake_harbor.run_delay_s = 10
    monkeypatch.setenv("AGENT_TRIAL_TIMEOUT", "0")

    out = run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))

    assert out["exit_status"] == "TimeLimitExceeded"
    assert [(r["status"], r["error"]) for r in sandbox_reports] == [
        ("healthy", None),
        ("error", "TimeoutError: trial exceeded 0s"),
        ("finished", None),
    ]


def test_run_reports_trial_create_failure_as_error_then_finished(tasks_dir, fake_harbor, sandbox_reports):
    fake_harbor.create_error = RuntimeError("task load failed")

    out = run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))

    assert out["exit_status"] == "AgentError"
    assert [(r["status"], r["error"]) for r in sandbox_reports] == [
        ("healthy", None),
        ("error", "RuntimeError"),
        ("finished", None),
    ]


def test_run_reports_finished_without_error_on_cancellation(tasks_dir, fake_harbor, sandbox_reports):
    """A cancelled rollout must close its sandbox row instead of leaving it to look stale."""

    async def run_and_cancel():
        started = asyncio.Event()

        async def hang(trial):
            started.set()
            await asyncio.sleep(3600)

        fake_harbor.run_hook = hang
        task = asyncio.create_task(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    run_async(run_and_cancel())
    assert [(r["status"], r["error"]) for r in sandbox_reports] == [("healthy", None), ("finished", None)]


def test_setup_errors_before_trial_creation_emit_no_sandbox_reports(tasks_dir, fake_harbor, sandbox_reports):
    with pytest.raises(FileNotFoundError):
        run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "missing"}))
    assert sandbox_reports == []


def test_sandbox_telemetry_is_nonfatal_when_missing_broken_or_unwrappable(tasks_dir, fake_harbor, monkeypatch):
    # Standalone environment where miles' sandbox_reporter (and trainer deps) cannot be imported
    monkeypatch.setitem(sys.modules, "miles.rollout.agentic.sandbox_reporter", None)
    fake_harbor.result = _verdict(reward=1.0)
    out = run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))
    assert out["reward"] == 1.0 and out["exit_status"] == "Submitted"

    # Broken report_sandbox must never fail the rollout
    broken = types.ModuleType("miles.rollout.agentic.sandbox_reporter")

    def boom(*args, **kwargs):
        raise RuntimeError("observer exploded")

    broken.report_sandbox = boom
    monkeypatch.setitem(sys.modules, "miles.rollout.agentic.sandbox_reporter", broken)

    class _FrozenEnv:
        __slots__ = ()

        async def start(self, force_build: bool = False):
            return None

        async def exec(self, command: str):
            return SimpleNamespace(stdout="", stderr="", return_code=0)

    fake_harbor.env_factory = lambda cfg: _FrozenEnv()

    async def run_frozen(trial):
        await trial.agent_environment.start()
        await trial.agent_environment.exec("echo hi")
        return _verdict(reward=1.0)

    fake_harbor.run_hook = run_frozen
    out = run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))
    assert out["reward"] == 1.0 and out["exit_status"] == "Submitted"


def test_unavailable_native_dependency_does_not_abort_trial(tasks_dir, fake_harbor, monkeypatch):
    def fail_import(name):
        raise OSError("optional shared library unavailable")

    module = types.ModuleType("miles.rollout.agentic.sandbox_reporter")
    module.__getattr__ = fail_import
    monkeypatch.setitem(sys.modules, module.__name__, module)
    fake_harbor.result = _verdict(reward=1.0)

    out = run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))

    assert out["reward"] == 1.0 and out["exit_status"] == "Submitted"


def test_run_reports_flow_through_real_sandbox_reporter_and_sandbox_health(
    tasks_dir, fake_harbor, tmp_path, monkeypatch
):
    """Reports must match Miles' real SandboxReport schema and fold cleanly into SandboxHealth."""
    pytest.importorskip("miles.rollout.agentic.sandbox_reporter")
    sandbox_health = pytest.importorskip("miles_dashboard.sandbox_health")
    from miles.utils import observers as observers_module
    from miles.utils.misc import SingletonMeta
    from miles.utils.observers import Observer, Observers

    health = sandbox_health.SandboxHealth(tmp_path / sandbox_health.SNAPSHOT_FILENAME)

    class _HealthObserver(Observer):
        def sandbox_report(self, report):
            health.update(sandbox_health.SandboxReport(**report))

    observer = _HealthObserver()
    monkeypatch.setattr(
        observers_module,
        "entry_points",
        lambda group: [SimpleNamespace(name="health-recorder", load=lambda: lambda: observer)],
    )
    monkeypatch.delitem(SingletonMeta._instances, Observers, raising=False)
    try:
        monkeypatch.setenv("HARBOR_ENV_TYPE", "agentenv")
        _attach_trial_name(monkeypatch, "task-1__live__001")
        fake_harbor.env_factory = lambda cfg: _FakeEnvironment(
            sandbox_factory=lambda: SimpleNamespace(sandbox_id="sbx-live-9")
        )

        async def run_ok(trial):
            await trial.agent_environment.start()
            await trial.agent_environment.exec("echo hi")
            await trial.agent_environment.stop()
            return _verdict(reward=1.0)

        fake_harbor.run_hook = run_ok
        run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))

        row = health.rows["task-1__live__001"]
        assert (row.task, row.provider, row.sandbox_id, row.status, row.finished, row.last_error) == (
            "task-1",
            "agentenv",
            "sbx-live-9",
            "finished",
            True,
            None,
        )

        _attach_trial_name(monkeypatch, "task-1__live__002")
        fake_harbor.run_hook = None
        fake_harbor.env_factory = None
        fake_harbor.result = SimpleNamespace(
            exception_info=SimpleNamespace(
                exception_type="EnvironmentStartTimeoutError", exception_message="timed out"
            ),
            verifier_result=None,
            agent_result=None,
        )
        run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))

        err_row = health.rows["task-1__live__002"]
        assert (err_row.status, err_row.finished, err_row.last_error) == (
            "error",
            True,
            "EnvironmentStartTimeoutError",
        )
    finally:
        SingletonMeta._instances.pop(Observers, None)


# --- task timeout scale/cap, E2B pacing/pool, and colocated active clock ---


def test_task_agent_timeout_scale_and_cap_respect_precedence_and_extend_trial_lifetime(tasks_dir, monkeypatch):
    """Per-task task.toml timeout scales up to HARBOR_AGENT_TIMEOUT_MAX without double-multiplying or capping tasks without timeout_sec."""
    import launch_common

    (tasks_dir / "task-1" / "task.toml").write_text("[agent]\ntimeout_sec = 3600\n")
    (tasks_dir / "task-long").mkdir()
    (tasks_dir / "task-long" / "task.toml").write_text("[agent]\ntimeout_sec = 28800\n")
    (tasks_dir / "task-no-toml").mkdir()
    (tasks_dir / "task-empty-agent").mkdir()
    (tasks_dir / "task-empty-agent" / "task.toml").write_text("[environment]\ncpus = 2\n")

    monkeypatch.setenv("HARBOR_AGENT_TIMEOUT_SCALE", "1.5")
    monkeypatch.setenv("HARBOR_AGENT_TIMEOUT_MAX", "28800")

    # End-to-end launcher -> worker wiring: ScriptArgs default must not export AGENT_TIMEOUT over SCALE/MAX.
    launcher_args = SimpleNamespace(
        harbor_env_type="e2b",
        harbor_env_kwargs="",
        harbor_tasks_dir=str(tasks_dir),
        harbor_trials_dir="/tmp/harbor_trials",
        agent_model_name="model",
        agent_timeout=None,
        daytona_api_key_file="",
        e2b_api_key_file="",
        modal_config_file="",
        novita_api_key_file="",
    )
    forwarded_env = launch_common.harbor_env_vars(launcher_args)
    assert "AGENT_TIMEOUT" not in forwarded_env
    for key, val in forwarded_env.items():
        monkeypatch.setenv(key, val)

    short_cfg = haf.build_trial_config({"instance_id": "task-1"}, "http://s/v1", {})
    assert short_cfg.agent.override_timeout_sec == 5400.0
    assert short_cfg.timeout_multiplier == 2.0
    assert short_cfg.agent_timeout_multiplier == 1.0  # prevents Harbor from multiplying override_timeout_sec by 2.0
    assert short_cfg.environment.kwargs["max_lifetime_secs"] == 7200 + 1800

    long_cfg = haf.build_trial_config({"instance_id": "task-long"}, "http://s/v1", {})
    assert long_cfg.agent.override_timeout_sec == 28800.0
    assert long_cfg.agent_timeout_multiplier == 1.0
    assert haf._trial_timeout_s(long_cfg.agent.override_timeout_sec) == 30600
    # 28800s + 1800s trial cap + 1800s E2B lifetime slack -> sandbox is never killed mid-trial
    assert long_cfg.environment.kwargs["max_lifetime_secs"] == 30600 + 1800

    # Tasks without [agent].timeout_sec fall back to Harbor's own default rather than turning MAX into a default.
    for instance_id in ("task-no-toml", "task-empty-agent"):
        untimed_cfg = haf.build_trial_config({"instance_id": instance_id}, "http://s/v1", {})
        assert untimed_cfg.agent.override_timeout_sec is None
        assert not hasattr(untimed_cfg, "agent_timeout_multiplier")

    monkeypatch.setenv("AGENT_TIMEOUT", "900")
    explicit_cfg = haf.build_trial_config({"instance_id": "task-long"}, "http://s/v1", {})
    assert explicit_cfg.agent.override_timeout_sec == 900.0
    assert explicit_cfg.agent_timeout_multiplier == 1.0

    monkeypatch.delenv("AGENT_TIMEOUT")
    monkeypatch.setenv("HARBOR_AGENT_TIMEOUT_SCALE", "0")
    with pytest.raises(ValueError, match="HARBOR_AGENT_TIMEOUT_SCALE"):
        haf.build_trial_config({"instance_id": "task-1"}, "http://s/v1", {})


def test_active_timeout_includes_pause_allowance_in_sandbox_lifetime_caps(tasks_dir, monkeypatch):
    """Under HARBOR_ACTIVE_TIMEOUT, E2B max_lifetime_secs and Daytona auto_stop_interval_mins cover pause allowance."""
    monkeypatch.setenv("AGENT_TRIAL_TIMEOUT", "1800")  # 30m active trial cap
    monkeypatch.setenv("HARBOR_ACTIVE_TIMEOUT", "1")
    monkeypatch.setenv("SGLANG_ROUTER_URL", "http://127.0.0.1:31000")
    monkeypatch.setenv("HARBOR_MAX_PAUSE_ALLOWANCE_SEC", "3600")  # 60m colocated pause allowance -> 90m max wall

    e2b_cfg = haf.build_trial_config({"instance_id": "task-1"}, "http://s/v1", {})
    assert e2b_cfg.environment.kwargs["max_lifetime_secs"] == 1800 + 3600 + 1800
    monkeypatch.setenv("HARBOR_ENV_KWARGS", '{"max_lifetime_secs": 5400}')
    with pytest.raises(ValueError, match="mid-trial"):
        haf.build_trial_config({"instance_id": "task-1"}, "http://s/v1", {})

    monkeypatch.delenv("HARBOR_ENV_KWARGS")
    monkeypatch.setenv("HARBOR_ENV_TYPE", "daytona")
    daytona_cfg = haf.build_trial_config({"instance_id": "task-1"}, "http://s/v1", {})
    assert daytona_cfg.environment.kwargs["auto_stop_interval_mins"] == 90 + 30
    monkeypatch.setenv("HARBOR_ENV_KWARGS", '{"auto_stop_interval_mins": 90}')
    with pytest.raises(ValueError, match="mid-trial"):
        haf.build_trial_config({"instance_id": "task-1"}, "http://s/v1", {})


def test_e2b_max_connections_and_async_start_pacer_without_retrying_non_idempotent_start(
    tasks_dir, fake_harbor, monkeypatch
):
    """E2B_MAX_CONNECTIONS configures pyqwest pools, and E2B_START_MIN_GAP_SECS paces starts without re-entering non-idempotent start()."""
    e2b_api = types.ModuleType("e2b.api")
    e2b_client_async = types.ModuleType("e2b.api.client_async")
    monkeypatch.setitem(sys.modules, "e2b.api", e2b_api)
    monkeypatch.setitem(sys.modules, "e2b.api.client_async", e2b_client_async)
    monkeypatch.setenv("E2B_MAX_CONNECTIONS", "4096")
    monkeypatch.setenv("E2B_START_MIN_GAP_SECS", "0.05")

    start_timestamps: list[float] = []
    created_sandboxes: list[str] = []

    class _PostCreateFailingEnv:
        def __init__(self, fail_post_create: bool):
            self._fail_post_create = fail_post_create
            self._sandbox = None

        async def start(self, force_build: bool = False):
            import time

            start_timestamps.append(time.monotonic())
            sbx_id = f"sbx-{len(created_sandboxes) + 1}"
            created_sandboxes.append(sbx_id)
            self._sandbox = SimpleNamespace(sandbox_id=sbx_id)
            if self._fail_post_create:
                # Simulates post-_create_sandbox failure (e.g. ensure_dirs timeout): retrying start() would leak sbx-1!
                raise RuntimeError("504 Gateway Timeout during post-create setup")

        async def exec(self, command: str):
            return SimpleNamespace(stdout="", stderr="", return_code=0)

    envs = [_PostCreateFailingEnv(fail_post_create=True), _PostCreateFailingEnv(fail_post_create=False)]
    fake_harbor.env_factory = lambda cfg: envs.pop(0)

    async def run_two_trials():
        async def run_trial(trial):
            await trial.agent_environment.start(force_build=False)
            return _verdict(reward=1.0)

        fake_harbor.run_hook = run_trial
        return await asyncio.gather(
            haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}),
            haf.run("http://s/sessions/s2", [], {}, {"instance_id": "task-1"}),
        )

    outs = run_async(run_two_trials())
    assert [o["exit_status"] for o in outs] == ["AgentError", "Submitted"]
    assert e2b_api.max_connections == 4096 and e2b_api.pool_max_idle_per_host == 512
    assert e2b_client_async.max_connections == 4096 and e2b_client_async.pool_max_idle_per_host == 512
    assert created_sandboxes == ["sbx-1", "sbx-2"]  # failed start() ran once, leaking no extra sandboxes
    assert len(start_timestamps) == 2
    assert start_timestamps[1] - start_timestamps[0] >= 0.04

    monkeypatch.setenv("E2B_MAX_CONNECTIONS", "0")
    with pytest.raises(ValueError, match="E2B_MAX_CONNECTIONS"):
        run_async(haf.preflight(None))


def test_active_clock_freezes_on_503_but_not_connection_errors_and_requires_reachable_workers(
    tasks_dir, fake_harbor, monkeypatch
):
    """Colocated engine pauses (/ready == 503) freeze timers, whereas dead/unreachable workers keep timers moving and missing /workers fails loudly."""
    import json
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    state = {"ready_status": 200, "workers_urls": None}

    class _RouterHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/workers":
                port = self.server.server_port
                urls = state["workers_urls"]
                if urls is None:
                    urls = [f"http://127.0.0.1:{port}"]
                body = json.dumps({"workers": [{"url": u} for u in urls]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/ready":
                self.send_response(state["ready_status"])
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

    monkeypatch.setenv("HARBOR_ACTIVE_TIMEOUT", "1")
    with pytest.raises(ValueError, match="HARBOR_ACTIVE_TIMEOUT"):
        run_async(haf.preflight(None))

    # Unreachable /workers in run() must raise before creating a trial instead of failing open.
    monkeypatch.setenv("HARBOR_ACTIVE_TIMEOUT_ROUTER_URL", "http://127.0.0.1:1")
    with pytest.raises(RuntimeError, match="HARBOR_ACTIVE_TIMEOUT"):
        run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))
    assert fake_harbor.created == []

    server = ThreadingHTTPServer(("127.0.0.1", 0), _RouterHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    router_url = f"http://127.0.0.1:{server.server_port}"
    try:
        # Empty /workers list also fails loudly before trial creation.
        state["workers_urls"] = []
        monkeypatch.setenv("HARBOR_ACTIVE_TIMEOUT_ROUTER_URL", router_url)
        with pytest.raises(RuntimeError, match="returned no rollout workers"):
            run_async(haf.run("http://s/sessions/s1", [], {}, {"instance_id": "task-1"}))
        assert fake_harbor.created == []
        state["workers_urls"] = None

        class _AgentTimeoutError(Exception):
            pass

        sys.modules["harbor.trial.trial"].AgentTimeoutError = _AgentTimeoutError

        async def verify_pause_survival_and_dead_worker_behavior():
            clock = haf._EngineActiveClock(router_url, poll_interval_s=0.03)
            clock.ensure_workers_discovered_sync()

            async def survive_pause() -> str:
                await asyncio.sleep(0.08)
                state["ready_status"] = 503
                await asyncio.sleep(0.35)
                state["ready_status"] = 200
                await asyncio.sleep(0.08)
                return "ok"

            t0 = time.monotonic()
            assert await haf._wait_for_active_seconds(survive_pause(), 0.25, clock=clock) == "ok"
            assert time.monotonic() - t0 >= 0.45

            class _PhaseTrial:
                async def _run_agent_phase(self, *, timeout_sec=None):
                    assert timeout_sec is None
                    state["ready_status"] = 503
                    await asyncio.sleep(0.25)
                    state["ready_status"] = 200
                    await asyncio.sleep(1.0)

            phase_clock = haf._EngineActiveClock(router_url, poll_interval_s=0.03)
            phase_clock.ensure_workers_discovered_sync()
            phase_trial = _PhaseTrial()
            haf._attach_active_timeout(phase_trial, phase_clock)
            t1 = time.monotonic()
            with pytest.raises(_AgentTimeoutError, match="engine_paused="):
                await phase_trial._run_agent_phase(timeout_sec=0.18)
            assert 0.35 <= (time.monotonic() - t1) <= 0.85

            # Non-503 errors (500) and dead-worker connection errors must NOT freeze active timers.
            state["ready_status"] = 500
            err_clock = haf._EngineActiveClock(router_url, poll_interval_s=0.03)
            err_clock.ensure_workers_discovered_sync()
            assert err_clock._probe_engines_awake_sync() is True

            state["workers_urls"] = ["http://127.0.0.1:1"]
            dead_clock = haf._EngineActiveClock(router_url, poll_interval_s=0.03)
            dead_clock.ensure_workers_discovered_sync()
            assert dead_clock._probe_engines_awake_sync() is True
            assert dead_clock._workers_fetched_ts == 0.0  # triggers /workers refresh on next probe

        run_async(verify_pause_survival_and_dead_worker_behavior())
    finally:
        server.shutdown()
        server.server_close()
