"""Shared v1/v2 session sample parity helpers."""

from __future__ import annotations

import asyncio
import dataclasses
import enum
import math
import struct
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import numpy as np
from tests.fast.fixtures.session_fixtures import make_session_server_config

from miles.rollout.base_types import GenerateFnInput
from miles.rollout.generate_hub import agentic_tool_call
from miles.rollout.generate_utils.openai_endpoint_utils import OpenAIEndpointTracer
from miles.rollout.session.samples.codec import SamplesReply
from miles.rollout.session.server import SessionServer
from miles.rollout.session.types import SessionServerInstance
from miles.rollout.session.v2.metrics import SESSION_ROLLOUT_METRICS_KEY
from miles.utils import http_utils
from miles.utils.http_utils import find_available_port
from miles.utils.test_utils.session_verify_agent import (
    EXPECTATIONS_KEY,
    SESSION_VERIFY_KIND_KEY,
    UNFINISHED_KEY,
    SessionVerifyKind,
)
from miles.utils.test_utils.uvicorn_thread_server import UvicornThreadServer
from miles.utils.types import Sample

V1 = "v1"
V2 = "v2"
SESSION_PARITY_SEED = 20260803

_CHAT_TIMEOUT_SECS = 120.0
_PICKER_PATH = "miles.rollout.session.v2.picker_hub.drop_same_prompt_retries"
_POSTPROCESSOR_PATH = "miles.rollout.session.v2.postprocessor_hub.default_postprocess"
_RUNTIME_LIFECYCLE_KEYS = frozenset({"t0", "t1", "req_ts", "prev_t1"})


@dataclasses.dataclass(frozen=True)
class SessionParityRun:
    version: str
    samples: list[Sample]
    session_metadata: dict[str, Any]
    pre_collect: dict[str, Any]
    empty_reason: str | None


def run_agentic_retry_trajectories(
    *,
    backend_url: str,
    hf_checkpoint: str,
    version: str,
    input_samples: list[Sample],
) -> list[SessionParityRun]:
    """Run a concurrent weather-agent batch through one session version."""
    if version not in (V1, V2):
        raise ValueError(f"unknown session version: {version}")

    with _serve_session(backend_url=backend_url, hf_checkpoint=hf_checkpoint, version=version) as args:
        collected = asyncio.run(_run_and_collect(args=args, hf_checkpoint=hf_checkpoint, input_samples=input_samples))

    return [
        SessionParityRun(
            version=version,
            samples=samples,
            session_metadata=reply.session_metadata,
            pre_collect=pre_collect,
            empty_reason=reply.empty_reason,
        )
        for pre_collect, reply, samples in collected
    ]


async def _run_and_collect(
    *,
    args: SimpleNamespace,
    hf_checkpoint: str,
    input_samples: list[Sample],
) -> list[tuple[dict[str, Any], SamplesReply, list[Sample]]]:
    async with httpx.AsyncClient(timeout=None) as client:
        with (
            patch.dict(http_utils._http_clients, {asyncio.get_running_loop(): client}),
            patch.object(http_utils, "_client_concurrency", 1),
        ):
            original_collect = OpenAIEndpointTracer.collect_samples
            collected: dict[int, tuple[dict[str, Any], SamplesReply]] = {}

            async def collect_with_snapshot(
                tracer: OpenAIEndpointTracer,
                collected_input_sample: Sample,
                *,
                max_seq_len: int | None,
                agent_metadata: dict | None = None,
            ) -> SamplesReply:
                response = await client.get(tracer.base_url)
                assert response.status_code == 200, response.text
                reply = await original_collect(
                    tracer,
                    collected_input_sample,
                    max_seq_len=max_seq_len,
                    agent_metadata=agent_metadata,
                )
                collected[id(collected_input_sample)] = (response.json(), reply)
                return reply

            async def generate_one(input_sample: Sample):
                # The spec rollout rolls back and retries, which the v2 tree must keep as branches.
                input_sample.metadata.update(
                    {
                        "tito_model": args.tito_model,
                        "session_verify_cycles": args.session_verify_cycles,
                        SESSION_VERIFY_KIND_KEY: str(SessionVerifyKind.SPEC),
                    }
                )
                generate_input = GenerateFnInput(
                    state=SimpleNamespace(args=args),
                    sample=input_sample,
                    sampling_params={
                        "model": hf_checkpoint,
                        "temperature": 0,
                        "sampling_seed": SESSION_PARITY_SEED,
                        "max_new_tokens": 128,
                    },
                    evaluation=False,
                )
                output = await agentic_tool_call.generate(generate_input)
                return input_sample, output

            with patch.object(OpenAIEndpointTracer, "collect_samples", collect_with_snapshot):
                outputs = await asyncio.gather(*(generate_one(sample) for sample in input_samples))

    results = []
    for input_sample, output in outputs:
        samples = output.samples if isinstance(output.samples, list) else [output.samples]
        pre_collect, reply = collected[id(input_sample)]
        results.append((pre_collect, reply, samples))
    return results


def assert_agentic_retry_trajectory_parity(v1: SessionParityRun, v2: SessionParityRun) -> None:
    """Assert agent coverage, retry topology, and training-payload parity.

    Model-independent: the tree shape follows the replies the model gave, so
    only its retry structure is checked here.
    """
    assert v1.version == V1
    assert v2.version == V2
    assert v1.empty_reason is None
    assert v2.empty_reason is None
    assert len(v1.samples) == 1
    assert len(v2.samples) == 1
    _assert_tool_results_answer_calls(v1.pre_collect)
    _assert_tool_results_answer_calls(v2.pre_collect)

    tree = v2.pre_collect["metadata"]["tree"]
    nodes = {node["id"]: node for node in tree["nodes"]}
    selected_leaf = v2.samples[0].metadata["leaf"]
    path = selected_leaf["path_node_ids"]
    # v2 picks the latest generation; v1 keeps the same linear history.
    assert selected_leaf["node_id"] == max(nodes)
    assert [nodes[node_id]["parent"] for node_id in path] == [None, *path[:-1]]
    assert selected_leaf["response_id"] == nodes[path[-1]]["response_id"]
    assert len(v1.pre_collect["records"]) == len(v2.pre_collect["records"]) == len(path)
    # Every other leaf is a retry the agent sent with the same prompt from a node on the kept path.
    retries = [leaf for leaf in tree["leaves"] if leaf["node_id"] != path[-1]]
    assert len(retries) >= 2
    for leaf in retries:
        parent = nodes[leaf["node_id"]]["parent"]
        kept_child = nodes[path[path.index(parent) + 1]]
        assert nodes[leaf["node_id"]]["completion_span"][0] == kept_child["completion_span"][0]

    agent_metadata = v2.session_metadata["agent"]
    assert agent_metadata[UNFINISHED_KEY] is None
    assert agent_metadata["rollback_count"] == 2
    assert [(e["expected_status"], e["actual_status"]) for e in agent_metadata[EXPECTATIONS_KEY]] == [(200, 200)] * 4
    for key, value in agent_metadata.items():
        assert v1.samples[0].metadata[key] == value
        assert v2.samples[0].metadata[key] == value
    assert v1.samples[0].metadata["max_trim_tokens"] == v2.session_metadata["max_trim_tokens"]
    assert isinstance(v1.samples[0].metadata["session_id"], str)
    assert isinstance(v2.samples[0].metadata["session_id"], str)

    v2_only_keys = ("agent", "tree", SESSION_ROLLOUT_METRICS_KEY)
    v2_linear_metadata = {key: value for key, value in v2.session_metadata.items() if key not in v2_only_keys}
    _assert_bits_equal(v1.session_metadata, v2_linear_metadata, path="session_metadata")
    assert_sample_bitwise_equal(
        v1.samples[0],
        v2.samples[0],
        metadata_projection=_training_metadata_projection,
    )


def assert_sample_bitwise_equal(
    left: Sample,
    right: Sample,
    *,
    metadata_projection: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> None:
    """Compare every declared Sample field without float tolerance."""
    assert type(left) is type(right)
    left_extras = set(vars(left)) - {field.name for field in dataclasses.fields(left)}
    right_extras = set(vars(right)) - {field.name for field in dataclasses.fields(right)}
    assert left_extras == right_extras == set()

    for field in dataclasses.fields(left):
        left_value = getattr(left, field.name)
        right_value = getattr(right, field.name)
        if field.name == "metadata" and metadata_projection is not None:
            left_value = metadata_projection(left_value)
            right_value = metadata_projection(right_value)
        _assert_bits_equal(left_value, right_value, path=f"sample.{field.name}")


@contextmanager
def _serve_session(
    *,
    backend_url: str,
    hf_checkpoint: str,
    version: str,
    enable_thinking: bool = False,
    session_message_matcher: str = "strict",
) -> Iterator[SimpleNamespace]:
    port = find_available_port(31000)
    instance_id = f"session-parity-{version}"
    session_addr = f"127.0.0.1:{port}"
    args = SimpleNamespace(
        miles_router_timeout=_CHAT_TIMEOUT_SECS,
        hf_checkpoint=hf_checkpoint,
        chat_template_path=None,
        apply_chat_template_kwargs={"enable_thinking": enable_thinking},
        tito_model="qwen3",
        use_session_server=version,
        use_rollout_routing_replay=False,
        use_rollout_indexer_replay=False,
        use_sampling_support_replay=False,
        rollout_temperature=1.0,
        pause_generation_mode="retract",
        session_server_ip="127.0.0.1",
        session_server_auth=False,
        session_server_auth_token_file=None,
        session_server_instances=[SessionServerInstance(addr=session_addr, instance_id=instance_id)],
        save_debug_trajectory_data=None,
        custom_agent_function_path="miles.utils.test_utils.session_verify_agent.run_agent",
        custom_agent_function_mode="inline",
        partial_rollout=False,
        max_seq_len=None,
        session_verify_cycles=1,
        session_message_matcher=session_message_matcher,
        session_sample_picker_path=_PICKER_PATH,
        session_sample_postprocessor_path=_POSTPROCESSOR_PATH,
    )
    config = make_session_server_config(
        host=args.session_server_ip,
        port=port,
        instance_id=instance_id,
        backend_url=backend_url,
        timeout=args.miles_router_timeout,
        hf_checkpoint=args.hf_checkpoint,
        apply_chat_template_kwargs=args.apply_chat_template_kwargs,
        tito_model=args.tito_model,
        use_session_server=args.use_session_server,
        pause_generation_mode=args.pause_generation_mode,
        session_message_matcher=args.session_message_matcher,
        session_sample_picker_path=args.session_sample_picker_path,
        session_sample_postprocessor_path=args.session_sample_postprocessor_path,
    )
    app = SessionServer(config).app
    server = UvicornThreadServer(app, host=args.session_server_ip, port=port)
    server.start()
    try:
        yield args
    finally:
        server.stop()


def _training_metadata_projection(metadata: dict[str, Any]) -> dict[str, Any]:
    projected = deepcopy(metadata)
    projected.pop("leaf", None)
    projected.pop("max_trim_tokens", None)
    projected.pop(SESSION_ROLLOUT_METRICS_KEY, None)
    # each path opens its own session, so the ids differ by construction
    if "session_id" in projected:
        projected["session_id"] = "<session>"
    lifecycle = projected.get("lifecycle")
    if lifecycle is not None:
        segments = lifecycle if isinstance(lifecycle, list) else [lifecycle]
        projected["lifecycle"] = [_project_lifecycle_segment(segment) for segment in segments]
    return projected


def _assert_tool_results_answer_calls(snapshot: dict[str, Any]) -> None:
    """Each answered tool result in the final request references a call the history issued."""
    records = snapshot["records"]
    for record in records:
        assert [tool["function"]["name"] for tool in record["request"]["tools"]] == ["get_weather"]
    messages = records[-1]["request"]["messages"]
    call_ids = {call["id"] for message in messages for call in message.get("tool_calls") or []}
    answered = [message for message in messages if message["role"] == "tool" and message["tool_call_id"] != "none"]
    assert answered
    assert {message["tool_call_id"] for message in answered} <= call_ids


def _project_lifecycle_segment(segment: dict[str, Any]) -> dict[str, Any]:
    projected = dict(segment)
    for key in _RUNTIME_LIFECYCLE_KEYS & projected.keys():
        if projected[key] is not None:
            assert type(projected[key]) in (int, float)
            assert math.isfinite(projected[key])
            projected[key] = "<runtime>"
    return projected


def _assert_bits_equal(left: Any, right: Any, *, path: str) -> None:
    left_bits = _bit_tree(left, path=path)
    right_bits = _bit_tree(right, path=path)
    if left_bits != right_bits:
        raise AssertionError(f"{path} is not bitwise equal")


def _bit_tree(value: Any, *, path: str) -> Any:
    if dataclasses.is_dataclass(value):
        declared = {field.name for field in dataclasses.fields(value)}
        extras = set(vars(value)) - declared
        if extras:
            raise AssertionError(f"{path} has undeclared fields: {sorted(extras)}")
        return (
            "dataclass",
            type(value),
            tuple(
                (field.name, _bit_tree(getattr(value, field.name), path=f"{path}.{field.name}"))
                for field in dataclasses.fields(value)
            ),
        )
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise AssertionError(f"{path} has object dtype")
        if not value.flags.c_contiguous:
            raise AssertionError(f"{path} is not C-contiguous")
        return "ndarray", value.dtype.str, value.shape, value.tobytes(order="C")
    if isinstance(value, np.generic):
        return "numpy-scalar", value.dtype.str, value.tobytes()
    if isinstance(value, enum.Enum):
        return "enum", type(value), _bit_tree(value.value, path=f"{path}.value")
    if isinstance(value, dict):
        items = [
            (_bit_tree(key, path=f"{path}.<key>"), _bit_tree(item, path=f"{path}[{key!r}]"))
            for key, item in value.items()
        ]
        return "dict", tuple(sorted(items, key=lambda pair: repr(pair[0])))
    if isinstance(value, (list, tuple)):
        return type(value), tuple(_bit_tree(item, path=f"{path}[{index}]") for index, item in enumerate(value))
    if isinstance(value, float):
        return "float64", struct.pack(">d", value)
    if value is None or type(value) in (bool, int, str, bytes):
        return type(value), value
    raise TypeError(f"unsupported value at {path}: {type(value).__name__}")
