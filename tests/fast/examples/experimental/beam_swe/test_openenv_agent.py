"""Shared-server episodes preserve model turns and reject infrastructure failures."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from examples.experimental.beam_swe.rollout import openenv_agent
from openai.types.chat import ChatCompletion


def _completion(tool=False):
    message = {"role": "assistant", "content": "Done", "reasoning_content": "Inspect first"}
    if tool:
        message["tool_calls"] = [
            {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"pytest"}'}}
        ]
    return ChatCompletion.model_validate(
        {
            "id": "test",
            "created": 0,
            "model": "test",
            "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "tool_calls" if tool else "stop", "message": message}],
        }
    )


class Policy:
    def __init__(self):
        self.chat = SimpleNamespace(completions=self)
        self.requests = []

    async def create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return _completion(tool=len(self.requests) == 1)


class Environment:
    def __init__(self, *, error="", harness="tests/test.sh"):
        self.error = error
        self.harness = harness
        self.actions = []

    async def reset(self, **kwargs):
        return SimpleNamespace(
            observation=SimpleNamespace(success=True, instruction="Fix this task", task_id=kwargs["task_id"])
        )

    async def step(self, action):
        self.actions.append(action.action_type)
        return SimpleNamespace(
            observation=SimpleNamespace(
                success=True, output="test output", error=self.error, info={"harness": self.harness}
            ),
            reward=1.0,
        )


@pytest.mark.asyncio
async def test_episode_preserves_reasoning_and_tool_results():
    policy, environment = Policy(), Environment()
    result = await openenv_agent._episode(policy, environment, SimpleNamespace, "task", {"temperature": 0.7}, 3)
    assert result == {"status": "completed", "reward": 1.0, "tool_calls": 1, "end_reason": "complete"}
    assert environment.actions == ["exec", "evaluate"]
    assert policy.requests[1]["messages"][2]["reasoning_content"] == "Inspect first"
    assert policy.requests[1]["messages"][3] == {"role": "tool", "tool_call_id": "call_1", "content": "test output"}
    assert policy.requests[1]["extra_body"] == {"temperature": 0.7}


@pytest.mark.asyncio
async def test_command_transport_failure_prevents_grading():
    environment = Environment(error="connection lost")
    with pytest.raises(RuntimeError, match="transport"):
        await openenv_agent._episode(Policy(), environment, SimpleNamespace, "task", {}, 3)
    assert environment.actions == ["exec"]


class PartialCreditEnvironment(Environment):
    async def step(self, action):
        result = await super().step(action)
        result.reward = 0.5
        return result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "environment,violation",
    [(Environment(harness="fallback"), "tests/test.sh"), (PartialCreditEnvironment(), "binary")],
    ids=["other_harness", "non_binary_reward"],
)
async def test_a_grade_outside_the_verifier_contract_is_a_contract_violation(environment, violation):
    """The task repeats it on every episode, so it must not pass for a sandbox failure."""
    with pytest.raises(openenv_agent.ContractViolation, match=violation):
        await openenv_agent._episode(Policy(), environment, SimpleNamespace, "task", {}, 3)


class _Session:
    def __init__(self, opened):
        self.opened = opened

    async def __aenter__(self):
        return self.opened

    async def __aexit__(self, *exc_info):
        return False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "environment,status",
    [
        (Environment(harness="fallback"), "contract_violation"),
        (Environment(error="connection lost"), "sandbox_failed"),
    ],
    ids=["contract_violation", "sandbox_failure"],
)
async def test_run_reports_a_contract_violation_apart_from_a_sandbox_failure(
    working_setup, monkeypatch, environment, status
):
    """Miles swallows an agent function's exception, so only the returned status can stop the run."""
    monkeypatch.setitem(
        sys.modules,
        "tbench2_env",
        SimpleNamespace(Tbench2Action=SimpleNamespace, Tbench2Env=lambda **kwargs: _Session(environment)),
    )
    monkeypatch.setattr(openenv_agent, "AsyncOpenAI", lambda **kwargs: _Session(Policy()))
    split = json.loads((Path(openenv_agent.__file__).parents[1] / "data/mypy-full-split.json").read_text())
    metadata = {"split": "train", "instance_id": split["train"][0]}
    result = await openenv_agent.run("http://127.0.0.1:1/sessions/s", "", metadata=metadata)
    assert result["status"] == status


def test_task_outside_training_split_rejected():
    with pytest.raises(ValueError, match="frozen split"):
        openenv_agent._validate_task({"split": "train", "instance_id": "not-a-training-task"})


@pytest.mark.asyncio
async def test_model_final_answer_without_tools_still_gets_verified():
    policy, environment = Policy(), Environment()
    policy.requests.append({})
    result = await openenv_agent._episode(policy, environment, SimpleNamespace, "task", {}, 3)
    assert environment.actions == ["evaluate"]
    assert result["tool_calls"] == 0
    assert result["status"] == "completed"


def test_full_training_split_accepts_task_outside_pilot():
    assert (
        openenv_agent._validate_task({"split": "train", "instance_id": "python__mypy-10032"}) == "python__mypy-10032"
    )


def test_excluded_task_is_rejected():
    with pytest.raises(ValueError, match="frozen split"):
        openenv_agent._validate_task({"split": "train", "instance_id": "python__mypy-10572"})


def test_heldout_task_cannot_be_trained():
    with pytest.raises(ValueError, match="frozen split"):
        openenv_agent._validate_task({"split": "train", "instance_id": "python__mypy-10174"})


def test_mirror_manifest_preserves_split_boundaries(tmp_path, monkeypatch):
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({"train": ["mirror-a"], "val": ["mirror-b"], "excluded": ["mirror-c"]}))
    monkeypatch.setenv("BEAM_SWE_SPLIT_JSON", str(manifest))
    monkeypatch.setenv("BEAM_SWE_ALLOW_HELDOUT_EVAL", "1")
    assert openenv_agent._validate_task({"split": "train", "instance_id": "mirror-a"}) == "mirror-a"
    assert openenv_agent._validate_task({"split": "heldout", "instance_id": "mirror-b"}) == "mirror-b"
    with pytest.raises(ValueError, match="frozen split"):
        openenv_agent._validate_task({"split": "train", "instance_id": "mirror-b"})
    with pytest.raises(ValueError, match="frozen split"):
        openenv_agent._validate_task({"split": "train", "instance_id": "mirror-c"})


def test_overlapping_manifest_rejected(tmp_path, monkeypatch):
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({"train": ["mirror-a"], "val": ["mirror-a"]}))
    monkeypatch.setenv("BEAM_SWE_SPLIT_JSON", str(manifest))
    with pytest.raises(ValueError, match="disjoint"):
        openenv_agent._validate_task({"split": "train", "instance_id": "mirror-a"})


class TimeoutEnvironment(Environment):
    async def step(self, action):
        result = await super().step(action)
        if action.action_type == "exec":
            result.observation.success = False
            result.observation.output = "partial output\nCommand exceeded 90 seconds"
            result.observation.info = {"exit_code": 124, "timed_out": True}
        return result


@pytest.mark.asyncio
async def test_command_timeout_keeps_episode_usable():
    policy, environment = Policy(), TimeoutEnvironment()
    result = await openenv_agent._episode(policy, environment, SimpleNamespace, "task", {}, 3)
    assert result["status"] == "completed"
    assert environment.actions == ["exec", "evaluate"]
    assert "Command exceeded 90 seconds" in policy.requests[1]["messages"][3]["content"]


class UnscoredEnvironment(Environment):
    def __init__(self, *, success, error):
        super().__init__()
        self.evaluate_success, self.evaluate_error = success, error

    async def step(self, action):
        result = await super().step(action)
        if action.action_type == "evaluate":
            result.observation.success = self.evaluate_success
            result.observation.error = self.evaluate_error
            result.reward = None
        return result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "success,error",
    [(False, "verifier timed out"), (True, "verifier timed out"), (True, "")],
    ids=["failed", "error_reported", "reward_missing"],
)
async def test_an_evaluate_without_a_verdict_remains_unscored(success, error):
    """A scoring step that failed once is a sandbox failure; calling it a contract violation would stop the run."""
    environment = UnscoredEnvironment(success=success, error=error)
    with pytest.raises(RuntimeError, match="verifier execution"):
        await openenv_agent._episode(Policy(), environment, SimpleNamespace, "task", {}, 3)


@pytest.mark.asyncio
async def test_capacity_retries_connect_and_reset_but_never_replays_an_active_task(monkeypatch):
    class ConnectionClosedOK(Exception):
        pass

    attempts = []
    closed = []

    class Session:
        def __init__(self, **kwargs):
            self.attempt = len(attempts)
            attempts.append(self.attempt)

        async def __aenter__(self):
            if self.attempt == 0:
                raise RuntimeError("CAPACITY_REACHED")
            return self

        async def reset(self, **kwargs):
            if self.attempt == 1:
                raise ConnectionClosedOK()
            return await Environment().reset(**kwargs)

        async def __aexit__(self, *exc_info):
            closed.append(self.attempt)

    monkeypatch.setattr(openenv_agent.openenv, "_CAPACITY_BACKOFF_S", (0, 0))
    with pytest.raises(ConnectionClosedOK, match="after action"):
        async with openenv_agent._open_task(Session, "http://openenv.invalid", 30, "task") as (_, instruction):
            assert instruction == "Fix this task"
            assert closed == [1]
            raise ConnectionClosedOK("after action")
    assert attempts == [0, 1, 2]
    assert closed == [1, 2]


@pytest.mark.asyncio
async def test_capacity_wait_stops_at_deadline(monkeypatch):
    monkeypatch.setattr(openenv_agent.openenv, "_CAPACITY_MAX_WAIT_S", 0)
    attempts = []

    def busy(**kwargs):
        attempts.append(kwargs)
        assert len(attempts) == 1
        raise RuntimeError("CAPACITY_REACHED")

    with pytest.raises(RuntimeError, match="CAPACITY_REACHED"):
        async with openenv_agent._open_task(busy, "http://openenv.invalid", 30, "task"):
            pytest.fail("no session was admitted")


@pytest.mark.asyncio
async def test_health_gate_waits_for_server_recovery():
    import asyncio

    responses = iter([503, 200])

    async def handle(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        status = next(responses)
        writer.write(f"HTTP/1.1 {status} Test\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode())
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async with await asyncio.start_server(handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        await openenv_agent._wait_for_openenv(f"http://127.0.0.1:{port}", timeout=5, retry_interval=0)
    assert list(responses) == []


@pytest.fixture
def working_setup(monkeypatch):
    async def healthy(url):
        return None

    monkeypatch.setitem(sys.modules, "tbench2_env", SimpleNamespace(Tbench2Action=object, Tbench2Env=object))
    monkeypatch.setenv("OPENENV_ENV_URL", "http://openenv.invalid:8003")
    monkeypatch.delenv("BEAM_SWE_SPLIT_JSON", raising=False)
    monkeypatch.setattr(openenv_agent, "_wait_for_openenv", healthy)


@pytest.mark.asyncio
async def test_preflight_accepts_a_working_setup(working_setup):
    await openenv_agent.preflight(SimpleNamespace())


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", ["client", "split", "server"])
async def test_preflight_fails_the_run_on_a_setup_no_episode_can_use(working_setup, monkeypatch, tmp_path, broken):
    """Without it every episode aborts and the rollout refills them without end."""
    if broken == "client":
        monkeypatch.setitem(sys.modules, "tbench2_env", None)
        expected = ImportError
    elif broken == "split":
        (tmp_path / "split.json").write_text(json.dumps({"train": ["a"], "val": ["a"]}))
        monkeypatch.setenv("BEAM_SWE_SPLIT_JSON", str(tmp_path / "split.json"))
        expected = ValueError
    else:

        async def unhealthy(url):
            raise TimeoutError

        monkeypatch.setattr(openenv_agent, "_wait_for_openenv", unhealthy)
        expected = RuntimeError
    with pytest.raises(expected):
        await openenv_agent.preflight(SimpleNamespace())


@pytest.mark.asyncio
async def test_health_gate_has_a_bounded_deadline():
    with pytest.raises(TimeoutError):
        await openenv_agent._wait_for_openenv("http://127.0.0.1:1", timeout=0)


def _budget_error(message=None):
    import httpx
    from openai import BadRequestError

    body = {
        "message": message
        or (
            "Requested token count exceeds the model's maximum context length of 65536 tokens. "
            "You requested a total of 66135 tokens: 50135 tokens from the input messages "
            "and 16000 tokens for the completion."
        )
    }
    response = httpx.Response(400, request=httpx.Request("POST", "http://test.invalid/completions"))
    return BadRequestError("Rejected request", response=response, body=body)


class RejectedPolicy(Policy):
    def __init__(self, errors):
        super().__init__()
        self.errors = iter(errors)

    async def create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        error = next(self.errors, None)
        if error is not None:
            raise error
        return _completion()


@pytest.mark.asyncio
async def test_context_rejection_reduces_output_without_changing_messages_or_defaults():
    policy = RejectedPolicy([_budget_error()])
    environment = Environment()
    sampling = {"temperature": 0.7, "max_tokens": 16000}
    result = await openenv_agent._episode(policy, environment, SimpleNamespace, "task", sampling, 3)
    assert result["status"] == "completed"
    assert len(policy.requests) == 2
    assert policy.requests[0]["messages"] == policy.requests[1]["messages"]
    assert policy.requests[0]["tools"] == policy.requests[1]["tools"]
    assert policy.requests[0]["model"] == policy.requests[1]["model"]
    assert policy.requests[1]["extra_body"] == {"temperature": 0.7, "max_tokens": 15400}
    assert sampling == {"temperature": 0.7, "max_tokens": 16000}
    assert environment.actions == ["evaluate"]


@pytest.mark.asyncio
async def test_context_rejection_overrides_omitted_session_output_default():
    policy = RejectedPolicy([_budget_error()])
    await openenv_agent._complete(policy, [{"role": "user", "content": "Fix"}], {})
    assert policy.requests[1]["extra_body"] == {"max_tokens": 15400}


@pytest.mark.asyncio
async def test_second_context_rejection_propagates_without_another_attempt():
    error = _budget_error()
    policy = RejectedPolicy([error, error])
    with pytest.raises(type(error)):
        await openenv_agent._complete(policy, [], {})
    assert len(policy.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "Unknown invalid request",
        "The input (65536 tokens) is longer than the model's context length (65536 tokens).",
        "maximum context length of 65536 tokens; total of 81535 tokens: "
        "65535 tokens from the input messages and 16000 tokens for the completion",
        "maximum context length of 65536 tokens; total of 66136 tokens: "
        "50135 tokens from the input messages and 16000 tokens for the completion",
    ],
)
async def test_unrecognized_or_exhausted_context_is_not_retried(message):
    error = _budget_error(message)
    policy = RejectedPolicy([error])
    with pytest.raises(type(error)):
        await openenv_agent._complete(policy, [], {})
    assert len(policy.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("alias", ["max_completion_tokens", "max_new_tokens"])
async def test_ambiguous_output_alias_is_not_retried(alias):
    error = _budget_error()
    policy = RejectedPolicy([error])
    with pytest.raises(type(error)):
        await openenv_agent._complete(policy, [], {alias: 16000})
    assert len(policy.requests) == 1


@pytest.mark.asyncio
async def test_api_timeout_is_not_retried():
    import httpx
    from openai import APITimeoutError

    error = APITimeoutError(request=httpx.Request("POST", "http://test.invalid/completions"))
    policy = RejectedPolicy([error])
    with pytest.raises(APITimeoutError):
        await openenv_agent._complete(policy, [], {})
    assert len(policy.requests) == 1


class ContextExhaustedPolicy(Policy):
    def __init__(self, error):
        super().__init__()
        self.error = error

    async def create(self, **kwargs):
        if not self.requests:
            return await super().create(**kwargs)
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        raise self.error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "The input (65609 tokens) is longer than the model's context length (65536 tokens).",
        "The input (65536 tokens) is longer than the model's context length (65536 tokens).",
        "maximum context length of 65536 tokens; total of 81609 tokens: "
        "65609 tokens from the input messages and 16000 tokens for the completion",
    ],
)
async def test_input_context_exhaustion_evaluates_existing_patch_once(message):
    policy = ContextExhaustedPolicy(_budget_error(message))
    environment = Environment()
    sampling = {"max_tokens": 16000}
    result = await openenv_agent._episode(policy, environment, SimpleNamespace, "task", sampling, 3)
    assert result == {"status": "completed", "reward": 1.0, "tool_calls": 1, "end_reason": "context_exhausted"}
    assert environment.actions == ["exec", "evaluate"]
    assert len(policy.requests) == 2
    assert len(policy.requests[1]["messages"]) == 4
    assert policy.requests[1]["messages"][-1]["content"] == "test output"
    assert sampling == {"max_tokens": 16000}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "Unknown invalid request",
        "The input (100 tokens) is longer than the model's context length (65536 tokens).",
        "The input (100 tokens) is longer than the model's context length (0 tokens).",
        "maximum context length of 65536 tokens; total of 81610 tokens: "
        "65609 tokens from the input messages and 16000 tokens for the completion",
    ],
)
async def test_other_bad_requests_propagate_without_grading(message):
    error = _budget_error(message)
    policy, environment = ContextExhaustedPolicy(error), Environment()
    with pytest.raises(type(error)):
        await openenv_agent._episode(policy, environment, SimpleNamespace, "task", {}, 3)
    assert environment.actions == ["exec"]
    assert len(policy.requests) == 2


@pytest.mark.asyncio
async def test_context_exhaustion_does_not_replace_missing_verifier_result():
    policy = ContextExhaustedPolicy(
        _budget_error("The input (65609 tokens) is longer than the model's context length (65536 tokens).")
    )
    environment = Environment(harness="fallback")
    with pytest.raises(openenv_agent.ContractViolation, match="tests/test.sh"):
        await openenv_agent._episode(policy, environment, SimpleNamespace, "task", {}, 3)
    assert environment.actions == ["exec", "evaluate"]
