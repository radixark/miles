"""Contract tests against the REAL harbor package: what the agent function
builds must be something Harbor's own models accept.

Skipped wherever harbor is not installed (CPU CI today); they run in any
environment provisioned per the example README. They catch the drift the
faked-package unit tests cannot: an EnvironmentType value or AgentName that
stopped existing, a TrialConfig/AgentConfig field that moved. (Pydantic's
default extra="ignore" means a RENAMED optional field can still slip through;
required-field and enum drift is caught.)
"""

import pytest

harbor = pytest.importorskip("harbor")

import harbor_agent_function as haf  # noqa: E402
from harbor.models.agent.name import AgentName  # noqa: E402
from harbor.models.environment_type import EnvironmentType  # noqa: E402
from harbor.models.trial.config import TrialConfig  # noqa: E402
from harbor.trial.trial import Trial  # noqa: E402


@pytest.fixture
def tasks_dir(tmp_path, monkeypatch):
    (tmp_path / "task-1").mkdir()
    monkeypatch.setenv("HARBOR_TASKS_DIR", str(tmp_path))
    monkeypatch.setenv("HARBOR_ENV_TYPE", "e2b")
    return tmp_path


@pytest.mark.parametrize("env_type", ["docker", "daytona", "e2b", "agentenv", "modal"])
def test_the_pass_through_environment_types_exist(env_type):
    assert EnvironmentType(env_type).value == env_type


@pytest.mark.parametrize("agent_name", sorted(haf.HARNESS_BINDINGS))
def test_every_binding_names_a_real_harbor_agent(agent_name):
    assert AgentName(agent_name).value == agent_name


@pytest.mark.parametrize("agent_name", [*sorted(haf.HARNESS_BINDINGS), "some-other-openai-chat-agent"])
def test_the_built_config_is_a_valid_trial_config(tasks_dir, agent_name):
    """Real pydantic validation of everything build_trial_config assembles."""
    cfg = haf.build_trial_config(
        {"instance_id": "task-1", "agent_name": agent_name, "max_seq_len": 4096},
        "http://trainer:30000/sessions/s1/v1",
        {"temperature": 0.8, "max_tokens": 512},
    )
    assert isinstance(cfg, TrialConfig)
    assert isinstance(cfg.trial_name, str) and cfg.trial_name
    assert cfg.environment.type == EnvironmentType.E2B


def test_resource_enforcement_policy_uses_harbor_model(tasks_dir, monkeypatch):
    monkeypatch.setenv("HARBOR_CPU_ENFORCEMENT_POLICY", "request")
    monkeypatch.setenv("HARBOR_MEMORY_ENFORCEMENT_POLICY", "limit")

    cfg = haf.build_trial_config(
        {"instance_id": "task-1", "agent_name": "mini-swe-agent"},
        "http://trainer:30000/sessions/s1/v1",
        {},
    )

    assert cfg.environment.cpu_enforcement_policy.value == "request"
    assert cfg.environment.memory_enforcement_policy.value == "limit"


def test_agent_timeout_override_pins_real_harbor_agent_timeout_multiplier(tasks_dir, monkeypatch):
    """Real Harbor Trial._compute_agent_timeout_sec must not multiply override_timeout_sec by timeout_multiplier=2.0."""
    (tasks_dir / "task-1" / "task.toml").write_text("[agent]\ntimeout_sec = 3600\n")
    monkeypatch.setenv("HARBOR_AGENT_TIMEOUT_SCALE", "1.5")
    monkeypatch.setenv("HARBOR_AGENT_TIMEOUT_MAX", "4800")

    cfg = haf.build_trial_config({"instance_id": "task-1", "agent_name": "mini-swe-agent"}, "http://s/v1", {})
    assert isinstance(cfg, TrialConfig)
    assert cfg.timeout_multiplier == 2.0
    assert cfg.agent_timeout_multiplier == 1.0
    assert cfg.agent.override_timeout_sec == 4800.0


def test_the_trial_entrypoints_exist():
    from harbor.environments.base import BaseEnvironment

    assert callable(Trial.create) and callable(Trial.run)
    assert callable(BaseEnvironment.start) and callable(BaseEnvironment.exec)


def test_the_result_fields_the_mapping_reads_still_exist():
    """trial_result_to_metadata and sandbox telemetry read these via getattr(default None): a rename
    would silently drop metrics/timings/errors, so lock the names here."""
    from harbor.models.trial.result import ExceptionInfo, TrialResult

    fields = set(TrialResult.model_fields)
    assert {
        "started_at",
        "finished_at",
        "environment_setup",
        "agent_setup",
        "agent_execution",
        "verifier",
        "exception_info",
        "verifier_result",
        "agent_result",
    } <= fields
    assert "exception_type" in ExceptionInfo.model_fields
