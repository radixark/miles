import asyncio
import functools
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from tests.fast.utils.output_store.test_dropped import sample_owning

import miles.rollout.generate_hub.agentic_tool_call as agentic_tool_call
from miles.ray.rollout.rollout_data_conversion import validate_compact_rollout_ids
from miles.rollout.base_types import GenerateFnInput
from miles.rollout.session.errors import FORCING_REFUSED_TURNS_KEY
from miles.rollout.session.samples.codec import SamplesReply
from miles.rollout.session.types import SessionServerInstance
from miles.rollout.session.v2.metrics import SESSION_ROLLOUT_METRICS_KEY
from miles.utils.output_store import dropped
from miles.utils.output_store.dropped import take_dropped_refs
from miles.utils.output_store.plan import StorePlanError
from miles.utils.retry_utils import NonRetryableError
from miles.utils.types import Sample


class _Tracer:
    session_id = "sid-1"
    session_server_id = "127.0.0.1:12345"
    session_server_instance_id = None
    api_key = None
    base_url = "http://127.0.0.1:12345/sessions/sid-1"
    agent_base_url = base_url

    def __init__(self, reply=None, error=None):
        self.reply = reply
        self.error = error
        self.agent_metadata = None

    async def collect_samples(self, input_sample, *, max_seq_len, agent_metadata=None):
        self.agent_metadata = agent_metadata
        if self.error is not None:
            raise self.error
        return self.reply


def _generate_input(*, evaluation=False, sampling_params=None, **args_kwargs) -> GenerateFnInput:
    args = SimpleNamespace(
        **{
            "session_server_instances": [SessionServerInstance(addr="127.0.0.1:12345")],
            "custom_agent_function_path": "test.fake_agent",
            "custom_agent_function_mode": "inline",
            "max_seq_len": None,
            "session_fit_max_seq_len": False,
            "partial_rollout": False,
            "use_session_server": "v2",
            **args_kwargs,
        }
    )
    state = SimpleNamespace(args=args)
    sample = Sample(
        group_index=3,
        index=7,
        prompt=[{"role": "user", "content": "hello"}],
        label="label",
        metadata={"source": "test"},
    )
    return GenerateFnInput(state=state, sample=sample, sampling_params=sampling_params or {}, evaluation=evaluation)


async def _fake_agent(**kwargs):
    return {"agent_result": "done"}


def _session_metadata(spec_info=None):
    return {
        SESSION_ROLLOUT_METRICS_KEY: {
            "session_id": "sid-1",
            "metrics": {"spec_info": spec_info or Sample.SpecInfo().to_dict()},
        }
    }


def _patch_agent(monkeypatch, tracer) -> list[str | None]:
    extra_keys: list[str | None] = []

    async def fake_create(
        args, *, evaluation=False, sampling_params=None, extra_key=None, priority=None, max_seq_len=None
    ):
        tracer.evaluation = evaluation
        tracer.sampling_params = sampling_params
        tracer.priority = priority
        tracer.max_seq_len = max_seq_len
        extra_keys.append(extra_key)
        return tracer

    monkeypatch.setattr(agentic_tool_call.OpenAIEndpointTracer, "create", fake_create)
    monkeypatch.setattr(agentic_tool_call, "load_function", lambda path: _fake_agent)
    return extra_keys


@pytest.mark.asyncio
@pytest.mark.parametrize("evaluation", [False, True])
async def test_success_returns_list_and_forwards_agent_metadata(monkeypatch, evaluation):
    sample = Sample(status=Sample.Status.COMPLETED, response="done", response_length=1, tokens=[1])
    tracer = _Tracer(SamplesReply(samples=[sample], session_metadata=_session_metadata(), empty_reason=None))
    _patch_agent(monkeypatch, tracer)

    generate_input = _generate_input(evaluation=evaluation, sampling_params={"temperature": 0.7, "max_new_tokens": 8})
    output = await agentic_tool_call.generate(generate_input)

    assert tracer.evaluation is evaluation
    # The session fills these into requests the agent sends without them.
    assert tracer.sampling_params == {"temperature": 0.7, "max_new_tokens": 8}
    assert output.samples == [sample]
    assert output.samples[0].rollout_id is None
    assert tracer.agent_metadata == {"agent_result": "done"}


@pytest.mark.parametrize("version", ["v1", "v2"])
async def test_session_identity_for_penalty_logs_is_owned_by_tracer(monkeypatch, version: str) -> None:
    sample = Sample(status=Sample.Status.COMPLETED, response_length=1, tokens=[1], metadata={"session_id": "spoofed"})
    tracer = _Tracer(SamplesReply(samples=[sample], session_metadata=_session_metadata(), empty_reason=None))
    _patch_agent(monkeypatch, tracer)
    await agentic_tool_call.generate(_generate_input(use_session_server=version))
    assert sample.metadata["session_id"] == "sid-1"


@pytest.mark.asyncio
async def test_a_max_seq_len_warns_once_that_miles_does_not_stop_the_agent(monkeypatch, caplog):
    """The limit only reaches the agent as metadata and truncates collected samples; the warning says so once."""
    # a cache of its own, so neither earlier nor later tests share the once-per-process state
    warn = agentic_tool_call._warn_max_seq_len_does_not_stop_the_agent
    monkeypatch.setattr(agentic_tool_call, warn.__name__, functools.cache(warn.__wrapped__))
    sample = Sample(status=Sample.Status.COMPLETED, response_length=1, tokens=[1])
    tracer = _Tracer(SamplesReply(samples=[sample], session_metadata=_session_metadata(), empty_reason=None))
    _patch_agent(monkeypatch, tracer)

    with caplog.at_level(logging.WARNING, logger=agentic_tool_call.__name__):
        for _ in range(2):
            await agentic_tool_call.generate(_generate_input(max_seq_len=4096))

    assert caplog.text.count("does not stop the agent") == 1


@pytest.mark.asyncio
async def test_under_session_fit_max_seq_len_the_session_gets_the_sample_limit_and_no_warning(monkeypatch, caplog):
    """The session fits turns to the tighter of --max-seq-len and the dataset's limit, so nothing to warn about."""
    warn = agentic_tool_call._warn_max_seq_len_does_not_stop_the_agent
    monkeypatch.setattr(agentic_tool_call, warn.__name__, functools.cache(warn.__wrapped__))
    sample = Sample(status=Sample.Status.COMPLETED, response_length=1, tokens=[1])
    tracer = _Tracer(SamplesReply(samples=[sample], session_metadata=_session_metadata(), empty_reason=None))
    _patch_agent(monkeypatch, tracer)
    generate_input = _generate_input(max_seq_len=8192, session_fit_max_seq_len=True)
    generate_input.sample.max_seq_len = 4096

    with caplog.at_level(logging.WARNING, logger=agentic_tool_call.__name__):
        await agentic_tool_call.generate(generate_input)

    assert tracer.max_seq_len == 4096
    assert "does not stop the agent" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(("input_rollout_id", "expected_rollout_id"), [(None, 7), (11, 11)])
async def test_success_assigns_shared_rollout_id_to_v2_leaves(monkeypatch, input_rollout_id, expected_rollout_id):
    leaves = [
        Sample(status=Sample.Status.COMPLETED, response="one", response_length=1, tokens=[1]),
        Sample(status=Sample.Status.COMPLETED, response="two", response_length=1, tokens=[2]),
    ]
    tracer = _Tracer(SamplesReply(samples=leaves, session_metadata=_session_metadata(), empty_reason=None))
    _patch_agent(monkeypatch, tracer)
    generate_input = _generate_input()
    generate_input.sample.rollout_id = input_rollout_id

    output = await agentic_tool_call.generate(generate_input)

    assert [sample.rollout_id for sample in output.samples] == [expected_rollout_id] * 2
    validate_compact_rollout_ids([[output.samples]])


@pytest.mark.asyncio
async def test_v2_requires_input_rollout_identity(monkeypatch):
    leaves = [
        Sample(status=Sample.Status.COMPLETED, response="one", response_length=1, tokens=[1]),
        Sample(status=Sample.Status.COMPLETED, response="two", response_length=1, tokens=[2]),
    ]
    tracer = _Tracer(SamplesReply(samples=leaves, session_metadata=_session_metadata(), empty_reason=None))
    _patch_agent(monkeypatch, tracer)
    generate_input = _generate_input()
    generate_input.sample.index = None
    generate_input.sample.rollout_id = None

    with pytest.raises(AssertionError, match="require input Sample.rollout_id or Sample.index"):
        await agentic_tool_call.generate(generate_input)


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_reason", ["no_records", "all_truncated"])
async def test_empty_reply_returns_aborted_list(monkeypatch, empty_reason):
    tracer = _Tracer(SamplesReply(samples=[], session_metadata={}, empty_reason=empty_reason))
    _patch_agent(monkeypatch, tracer)
    generate_input = _generate_input()

    output = await agentic_tool_call.generate(generate_input)

    assert isinstance(output.samples, list)
    assert len(output.samples) == 1
    assert output.samples[0] is not generate_input.sample
    assert output.samples[0].status == Sample.Status.ABORTED
    assert SESSION_ROLLOUT_METRICS_KEY not in output.samples[0].metadata


@pytest.mark.asyncio
async def test_a_forcing_refused_session_aborts_its_sample_and_carries_the_count(monkeypatch):
    """The count rides the aborted sample to where the rollout drops its group."""
    session_metadata = {FORCING_REFUSED_TURNS_KEY: 2}
    reply = SamplesReply(samples=[], session_metadata=session_metadata, empty_reason="routing_replay_forcing_refused")
    _patch_agent(monkeypatch, _Tracer(reply))
    generate_input = _generate_input(use_session_server=True)

    output = await agentic_tool_call.generate(generate_input)

    assert output.samples.status == Sample.Status.ABORTED
    assert output.samples.metadata[FORCING_REFUSED_TURNS_KEY] == 2
    assert FORCING_REFUSED_TURNS_KEY not in generate_input.sample.metadata


@pytest.mark.asyncio
async def test_transport_collection_error_has_no_metrics_owner(monkeypatch):
    tracer = _Tracer(error=TimeoutError("samples unavailable"))
    _patch_agent(monkeypatch, tracer)
    generate_input = _generate_input()
    generate_input.sample.metadata[SESSION_ROLLOUT_METRICS_KEY] = {"session_id": "stale", "metrics": {}}

    output = await agentic_tool_call.generate(generate_input)

    (sample,) = output.samples
    assert sample.status == Sample.Status.ABORTED
    assert SESSION_ROLLOUT_METRICS_KEY not in sample.metadata


@pytest.mark.asyncio
async def test_v2_replaces_stale_metrics_with_shared_authoritative_carrier(monkeypatch):
    stale = {"session_id": "stale", "metrics": {"agent": "plant"}}
    leaves = [
        Sample(metadata={SESSION_ROLLOUT_METRICS_KEY: stale}),
        Sample(metadata={SESSION_ROLLOUT_METRICS_KEY: stale}),
    ]
    spec_info = {
        "spec_num_correct_drafts": 1,
        "spec_num_proposed_drafts": 2,
        "spec_verify_ct": 1,
        "completion_tokens": 2,
    }
    tracer = _Tracer(SamplesReply(samples=leaves, session_metadata=_session_metadata(spec_info), empty_reason=None))
    _patch_agent(monkeypatch, tracer)

    output = await agentic_tool_call.generate(_generate_input())

    expected = {"session_id": "sid-1", "metrics": {"spec_info": spec_info}}
    assert [sample.metadata[SESSION_ROLLOUT_METRICS_KEY] for sample in output.samples] == [expected, expected]


@pytest.mark.asyncio
async def test_v2_rejects_missing_server_session_metrics(monkeypatch):
    monkeypatch.setattr(dropped, "_dropped", {})
    tracer = _Tracer(SamplesReply(samples=[sample_owning("ref-1")], session_metadata={}, empty_reason=None))
    _patch_agent(monkeypatch, tracer)

    with pytest.raises(NonRetryableError, match=SESSION_ROLLOUT_METRICS_KEY):
        await agentic_tool_call.generate(_generate_input())
    assert list(take_dropped_refs()) == ["ref-1"]


@pytest.mark.asyncio
async def test_v2_rejects_metrics_from_another_session(monkeypatch):
    monkeypatch.setattr(dropped, "_dropped", {})
    session_metadata = _session_metadata()
    session_metadata[SESSION_ROLLOUT_METRICS_KEY]["session_id"] = "sid-2"
    tracer = _Tracer(
        SamplesReply(samples=[sample_owning("ref-1")], session_metadata=session_metadata, empty_reason=None)
    )
    _patch_agent(monkeypatch, tracer)

    with pytest.raises(NonRetryableError, match="does not match the collected session"):
        await agentic_tool_call.generate(_generate_input())
    assert list(take_dropped_refs()) == ["ref-1"]


@pytest.mark.asyncio
async def test_v2_rejects_unavailable_metrics_from_successful_collect(monkeypatch):
    monkeypatch.setattr(dropped, "_dropped", {})
    session_metadata = _session_metadata()
    session_metadata[SESSION_ROLLOUT_METRICS_KEY]["metrics"] = None
    tracer = _Tracer(
        SamplesReply(samples=[sample_owning("ref-1")], session_metadata=session_metadata, empty_reason=None)
    )
    _patch_agent(monkeypatch, tracer)

    with pytest.raises(NonRetryableError, match="successful session collect must carry metrics"):
        await agentic_tool_call.generate(_generate_input())
    assert list(take_dropped_refs()) == ["ref-1"]


def _empty_tracer() -> _Tracer:
    return _Tracer(SamplesReply(samples=[], session_metadata={}, empty_reason="no_records"))


class TestSessionServerInstancesValidation:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("instances", [None, []], ids=["none", "empty"])
    async def test_empty_session_server_instances_is_rejected(self, monkeypatch, instances):
        """generate() raises the documented AssertionError when session_server_instances is null or empty, without creating a tracer."""
        created_for: list[object] = []

        async def fake_create(args, *, evaluation=False, sampling_params=None, extra_key=None, priority=None):
            created_for.append(args)
            return _empty_tracer()

        monkeypatch.setattr(agentic_tool_call.OpenAIEndpointTracer, "create", fake_create)
        monkeypatch.setattr(agentic_tool_call, "load_function", lambda path: _fake_agent)

        generate_input = _generate_input()
        generate_input.args.session_server_instances = instances

        with pytest.raises(AssertionError, match="requires session_server_instances"):
            await agentic_tool_call.generate(generate_input)

        assert created_for == []


class TestRadixCacheExtraKey:
    @pytest.mark.asyncio
    async def test_generate_hands_the_sample_key_to_the_session(self, monkeypatch):
        """A started sample creates its session under its own namespace."""
        extra_keys = _patch_agent(monkeypatch, _empty_tracer())
        generate_input = _generate_input()
        generate_input.sample.kv_cache_namespace = "train:-:7"

        await agentic_tool_call.generate(generate_input)

        assert extra_keys == ["train:-:7"]

    @pytest.mark.asyncio
    async def test_an_unstarted_sample_creates_an_unkeyed_session(self, monkeypatch):
        """With the partition off the sample carries no namespace, so the session is created unkeyed."""
        extra_keys = _patch_agent(monkeypatch, _empty_tracer())

        await agentic_tool_call.generate(_generate_input())

        assert extra_keys == [None]


class TestRequestPriority:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("priority", [0, 5])
    async def test_generate_forwards_sample_request_priority_to_session(self, monkeypatch, priority):
        tracer = _empty_tracer()
        _patch_agent(monkeypatch, tracer)
        generate_input = _generate_input()
        generate_input.sample.request_priority = priority

        await agentic_tool_call.generate(generate_input)

        assert tracer.priority == priority

    @pytest.mark.asyncio
    async def test_unset_request_priority_forwards_none_to_session(self, monkeypatch):
        tracer = _empty_tracer()
        _patch_agent(monkeypatch, tracer)

        await agentic_tool_call.generate(_generate_input())

        assert tracer.priority is None


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [RuntimeError, StorePlanError])
async def test_collection_error_propagates(monkeypatch, error_type):
    """Only timeouts and transport errors become an ABORTED sample; a StorePlanError must reach the rollout loop."""
    tracer = _Tracer(error=error_type("samples unavailable"))
    _patch_agent(monkeypatch, tracer)

    with pytest.raises(error_type, match="samples unavailable"):
        await agentic_tool_call.generate(_generate_input())


@pytest.mark.asyncio
@pytest.mark.parametrize("session_version", [True, "v2"])
@pytest.mark.parametrize("agent_fails", [False, True])
async def test_agent_failure_retries_whole_group_without_reward(monkeypatch, session_version, agent_fails):
    from miles.rollout.fully_async_data_buffer import DataBufferConstructorInput, DataBufferInput, DefaultDataBuffer
    from miles.rollout.inference_rollout import inference_rollout_common

    # The server can assemble valid tokens even when the tool/sandbox failed.
    sample = Sample(
        status=Sample.Status.COMPLETED,
        response="partial",
        tokens=[1],
        response_length=1,
        reward=1.0 if agent_fails else 0.0,
    )
    tracer = _Tracer(SamplesReply(samples=[sample], session_metadata=_session_metadata(), empty_reason=None))
    _patch_agent(monkeypatch, tracer)

    async def agent(**kwargs):
        if agent_fails:
            raise RuntimeError("sandbox transport timed out")
        return {"reward": 0.0}

    monkeypatch.setattr(agentic_tool_call, "load_function", lambda path: agent)
    rm = AsyncMock(side_effect=AssertionError("failed episodes must not reach reward dispatch"))
    monkeypatch.setattr(inference_rollout_common, "async_rm", rm)
    monkeypatch.setattr(inference_rollout_common, "TrajectoryLifecycle", lambda: SimpleNamespace(sink=None))
    inp = _generate_input(
        use_session_server=session_version,
        group_rm=False,
        async_data_buffer_capacity_factor=2,
        rollout_seed=42,
        max_weight_staleness=None,
        async_data_buffer_selection="fifo",
        rollout_batch_size=1,
        dynamic_sampling_filter_path=None,
        reward_key=None,
        custom_rm_path=None,
    )
    inp.state.aborted = False
    inp.state.generate_fn_semaphore = asyncio.Semaphore(1)
    inp.state.generate_function_for = lambda path: agentic_tool_call.generate
    output = await inference_rollout_common.generate_and_rm(inp.state, inp.sample, {})
    rm.assert_not_awaited()
    assert sample.status == (Sample.Status.ABORTED if agent_fails else Sample.Status.COMPLETED)
    assert sample.reward == (None if agent_fails else 0.0)

    prompt_group = [Sample(index=i, prompt="same task") for i in range(8)]
    group = [output] + [Sample(status=Sample.Status.COMPLETED, reward=0.0) for _ in range(7)]
    recycled = []
    buffer = DefaultDataBuffer(
        DataBufferConstructorInput(args=inp.args, unused_handler_fn=lambda group, reason: recycled.append(group))
    )
    entry = DataBufferInput(prompt_group=prompt_group, group=group)
    await buffer.put(entry)
    metrics = buffer.get_metrics()
    assert metrics["rollout/fully_async/aborted_groups_filtered"] == int(agent_fails)
    assert metrics["rollout/fully_async/queue_size"] == int(not agent_fails)
    assert recycled == ([prompt_group] if agent_fails else [])
    if not agent_fails:
        assert await buffer.get(num_groups=1) == [entry]


@pytest.mark.asyncio
@pytest.mark.parametrize("session_version", [True, "v2"])
async def test_eval_agent_failure_remains_an_error(monkeypatch, session_version):
    tracer = _Tracer(SamplesReply(samples=[Sample()], session_metadata={}, empty_reason=None))
    _patch_agent(monkeypatch, tracer)
    tracer.collect_samples = AsyncMock(wraps=tracer.collect_samples)

    async def agent(**kwargs):
        raise RuntimeError("sandbox unavailable")

    monkeypatch.setattr(agentic_tool_call, "load_function", lambda path: agent)
    with pytest.raises(RuntimeError, match="sandbox unavailable"):
        await agentic_tool_call.generate(_generate_input(evaluation=True, use_session_server=session_version))
    tracer.collect_samples.assert_awaited_once()
