from types import SimpleNamespace

import pytest
from tests.ci.ci_register import register_cpu_ci
from tests.fast.fixtures.sglang_config_fixtures import make_sglang_config

import miles.rollout.generate_hub.agentic_tool_call as agentic_tool_call
from miles.rollout.base_types import GenerateFnInput
from miles.rollout.session.types import SessionServerInstance
from miles.rollout.session.v2.metrics import SESSION_ROLLOUT_METRICS_KEY
from miles.utils.http_utils import PostStatusError
from miles.utils.types import Sample

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["rollout"])


class _ErrorTracer:
    session_id = "sid-422"
    session_server_id = "127.0.0.1:12345"
    session_server_instance_id = None
    base_url = "http://127.0.0.1:12345/sessions/sid-422"
    agent_base_url = base_url
    agent_router_url = "http://127.0.0.1:12345"

    def __init__(self, error: Exception):
        self._error = error

    async def collect_samples(self, input_sample, *, max_seq_len, agent_metadata=None):
        raise self._error


def _make_input() -> GenerateFnInput:
    args = SimpleNamespace(
        session_server_instances=[SessionServerInstance(addr="127.0.0.1:12345")],
        custom_agent_function_path="test.fake_agent",
        custom_agent_function_mode="inline",
        rollout_breakpoint_max_downtime_s=None,
        max_seq_len=None,
        session_fit_max_seq_len=False,
        partial_rollout=False,
        use_session_server="v2",
        sglang=make_sglang_config(speculative_algorithm="EAGLE"),
    )
    sample = Sample(
        group_index=0,
        index=1,
        prompt=[{"role": "user", "content": "hello"}],
        metadata={SESSION_ROLLOUT_METRICS_KEY: {"session_id": "stale", "metrics": {}}},
    )
    return GenerateFnInput(state=SimpleNamespace(args=args), sample=sample, sampling_params={}, evaluation=False)


async def _fake_agent(**kwargs):
    return {}


def _patch_generate(monkeypatch, error: Exception) -> None:
    async def fake_create(*args, **kwargs):
        return _ErrorTracer(error)

    monkeypatch.setattr(agentic_tool_call.OpenAIEndpointTracer, "create", fake_create)
    monkeypatch.setattr(agentic_tool_call, "load_function", lambda path: _fake_agent)


@pytest.mark.asyncio
async def test_collect_422_aborts_only_the_sample(monkeypatch):
    _patch_generate(
        monkeypatch,
        PostStatusError("http://127.0.0.1:12345/sessions/sid-422/samples", 422, "routed_experts mismatch"),
    )

    output = await agentic_tool_call.generate(_make_input())

    (sample,) = output.samples
    assert sample.status == Sample.Status.ABORTED
    assert SESSION_ROLLOUT_METRICS_KEY not in sample.metadata


@pytest.mark.asyncio
async def test_collect_non_422_status_error_is_reraised(monkeypatch):
    _patch_generate(
        monkeypatch,
        PostStatusError("http://127.0.0.1:12345/sessions/sid-422/samples", 500, "internal server error"),
    )

    with pytest.raises(PostStatusError, match="failed with 500"):
        await agentic_tool_call.generate(_make_input())
