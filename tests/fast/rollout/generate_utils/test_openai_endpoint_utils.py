"""Tests for OpenAIEndpointTracer (session-server client side).

The sample-assembly and TITO multi-turn merge tests live in
tests/fast/rollout/session/test_samples.py (assembly) and
test_samples_codec.py (wire codec), next to the functions.
The collect_samples tests here lock the client's HTTP behavior deltas vs the
old collect_records path: single POST with no retries, non-2xx raises with the
body text, timeout raises (instead of silently ABORTing), and the session
DELETE is attempted on every path.
"""

import asyncio
import mmap
import socket
import threading
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from miles.rollout.generate_utils.openai_endpoint_utils import OpenAIEndpointTracer
from miles.rollout.session.errors import SessionContractError
from miles.rollout.session.samples.codec import (
    COMPUTED_FIELDS,
    COMPUTED_FIELDS_V2,
    ROLLOUT_SAMPLING_MASK_FIELDS,
    decode_samples_and_merge_input_sample,
    encode_samples,
)
from miles.rollout.session.types import SessionServerInstance
from miles.utils.http_utils import PostStatusError, post_buffer_no_retry
from miles.utils.retry_utils import NonRetryableError
from miles.utils.types import Sample


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("create_kwargs", "expected_payload"),
    [
        ({}, {"evaluation": False}),
        ({"evaluation": False}, {"evaluation": False}),
        ({"evaluation": True}, {"evaluation": True}),
        # Only the sampling fields the session fills travel; None and other keys stay behind.
        (
            {"sampling_params": {"temperature": 0.6, "top_p": 0.9, "top_k": 20, "max_new_tokens": 8}},
            {"evaluation": False, "temperature": 0.6, "top_p": 0.9, "top_k": 20},
        ),
        # An eval dataset YAML can spell top_k as 40.0; the session body carries the integer.
        (
            {"sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": 40.0}},
            {"evaluation": False, "temperature": 1.0, "top_p": 1.0, "top_k": 40},
        ),
    ],
)
async def test_create_reads_session_server_instance_id_from_args(monkeypatch, create_kwargs, expected_payload):
    calls: list[tuple[str, str]] = []

    async def fake_post(url: str, payload: dict, action: str = "post"):
        calls.append((action, url))
        assert payload == expected_payload
        # 40.0 == 40 in Python, so the equality above cannot see a float leaking through
        assert {key: type(value) for key, value in payload.items()} == {
            key: type(value) for key, value in expected_payload.items()
        }
        assert action == "post"
        assert url == "http://127.0.0.1:12345/sessions"
        return {"session_id": "session-123"}

    monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post", fake_post)

    args = SimpleNamespace(
        session_server_instances=[SessionServerInstance(addr="127.0.0.1:12345", instance_id="server-instance-123")],
        use_sampling_support_replay=expected_payload.get("top_p", 1.0) < 1.0 or expected_payload.get("top_k", -1) > 0,
        use_session_server=False,
        session_server_auth=False,
        session_server_auth_token_file=None,
        session_request_timeout=300.0,
        rollout_temperature=expected_payload.get("temperature", 1.0),
        rollout_top_p=expected_payload.get("top_p", 1.0),
        rollout_top_k=expected_payload.get("top_k", -1),
    )
    tracer = await OpenAIEndpointTracer.create(args, **create_kwargs)

    assert tracer.base_url == "http://127.0.0.1:12345/sessions/session-123"
    assert tracer.session_server_id == "127.0.0.1:12345"
    assert tracer.session_server_instance_id == "server-instance-123"
    # No /health probe: the id is read locally, create() issues only the POST.
    assert calls == [("post", "http://127.0.0.1:12345/sessions")]


@pytest.mark.asyncio
async def test_create_without_instance_id_on_args(monkeypatch):
    async def fake_post(url: str, payload: dict, action: str = "post"):
        return {"session_id": "session-123"}

    monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post", fake_post)

    args = SimpleNamespace(
        session_server_instances=[SessionServerInstance(addr="127.0.0.1:12345")],
        use_sampling_support_replay=False,
        use_session_server=False,
        session_server_auth=False,
        session_server_auth_token_file=None,
        session_request_timeout=300.0,
        rollout_temperature=1.0,
    )
    tracer = await OpenAIEndpointTracer.create(args)

    assert tracer.session_server_instance_id is None


@pytest.mark.asyncio
async def test_create_distributes_sessions_across_port_range(monkeypatch):
    """With a multi-port range, sessions land on more than one instance, and every
    request of a session (create, samples POST, DELETE) hits the port chosen
    at create time — the URL is the router."""
    calls: list[tuple[str, str]] = []

    async def fake_post(url: str, payload: dict, action: str = "post"):
        calls.append((action, url))
        if action == "post" and url.endswith("/sessions"):
            return {"session_id": f"session-{len(calls)}"}
        return {}

    async def fake_post_bytes(url, payload, *, timeout):
        calls.append(("post_bytes", url))
        return encode_samples([], {}, "no_records")

    monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post", fake_post)
    monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post_buffer_no_retry", fake_post_bytes)

    ports = [12345, 12346, 12347, 12348]
    args = SimpleNamespace(
        session_server_instances=[SessionServerInstance(addr=f"127.0.0.1:{port}") for port in ports],
        use_sampling_support_replay=False,
        use_session_server=False,
        session_server_auth=False,
        session_server_auth_token_file=None,
        session_request_timeout=300.0,
        rollout_temperature=1.0,
    )

    chosen_ports = set()
    for _ in range(32):
        calls.clear()
        tracer = await OpenAIEndpointTracer.create(args)
        port = int(tracer.session_server_id.rsplit(":", 1)[1])
        assert port in ports
        chosen_ports.add(port)

        await tracer.collect_samples(Sample(), max_seq_len=None)
        prefix = f"http://127.0.0.1:{port}"
        assert [url for _, url in calls] == [
            f"{prefix}/sessions",
            f"{tracer.base_url}/samples",
            tracer.base_url,
        ]
        assert tracer.base_url.startswith(f"{prefix}/sessions/")

    # 32 uniform picks over 4 ports miss a given port with p = (3/4)^32 ≈ 1e-4.
    assert len(chosen_ports) > 1


class TestOpenAIEndpointTracerCreate:
    @pytest.mark.asyncio
    async def test_create_routes_to_selected_address_across_multiple_hosts(self, monkeypatch):
        """create() sends the session POST to the whole selected host:port and reads that host's instance id, even when both hosts share a port."""
        posted: list[str] = []

        async def fake_post(url: str, payload: dict, action: str = "post"):
            posted.append(url)
            return {"session_id": "session-abc"}

        monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post", fake_post)
        monkeypatch.setattr(
            "miles.rollout.generate_utils.openai_endpoint_utils.random.choice", lambda instances: instances[1]
        )

        args = SimpleNamespace(
            session_server_instances=[
                SessionServerInstance(addr="10.0.0.1:5005", instance_id="instance-a"),
                SessionServerInstance(addr="10.0.0.2:5005", instance_id="instance-b"),
            ],
            use_sampling_support_replay=False,
            use_session_server=False,
            session_server_auth=False,
            session_server_auth_token_file=None,
            session_request_timeout=300.0,
            rollout_temperature=1.0,
        )
        tracer = await OpenAIEndpointTracer.create(args)

        assert posted == ["http://10.0.0.2:5005/sessions"]
        assert tracer.session_server_id == "10.0.0.2:5005"
        assert tracer.base_url == "http://10.0.0.2:5005/sessions/session-abc"
        assert tracer.session_server_instance_id == "instance-b"

    @staticmethod
    def _capture_session_posts(monkeypatch) -> list[dict]:
        bodies: list[dict] = []

        async def fake_post(url: str, payload: dict, action: str = "post"):
            bodies.append(payload)
            return {"session_id": "session-abc"}

        monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post", fake_post)
        return bodies

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("extra_key", "priority", "expected_body"),
        [
            (None, None, {"evaluation": False}),
            ("train:-:7", None, {"evaluation": False, "extra_key": "train:-:7"}),
            (None, 0, {"evaluation": False, "priority": 0}),
        ],
        ids=["defaults", "extra_key", "priority"],
    )
    async def test_create_posts_the_extra_key_for_the_server_to_lock_on_the_session(
        self, monkeypatch, extra_key, priority, expected_body
    ):
        """Optional extra_key and priority travel in POST /sessions only when set."""
        bodies = self._capture_session_posts(monkeypatch)

        await OpenAIEndpointTracer.create(
            SimpleNamespace(
                session_server_instances=[SessionServerInstance(addr="127.0.0.1:12345")],
                use_sampling_support_replay=False,
                use_session_server=False,
                session_server_auth=False,
                session_server_auth_token_file=None,
                session_request_timeout=300.0,
                rollout_temperature=1.0,
            ),
            extra_key=extra_key,
            priority=priority,
        )

        assert bodies == [expected_body]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("fit", "max_seq_len", "expected_body"),
        [
            (True, 4096, {"evaluation": False, "max_seq_len": 4096}),
            (False, 4096, {"evaluation": False}),
            (True, None, {"evaluation": False}),
        ],
        ids=["fitted", "flag_off", "no_limit"],
    )
    async def test_create_posts_the_sample_limit_only_under_session_fit_max_seq_len(
        self, monkeypatch, fit, max_seq_len, expected_body
    ):
        bodies = self._capture_session_posts(monkeypatch)

        await OpenAIEndpointTracer.create(
            SimpleNamespace(
                session_server_instances=[SessionServerInstance(addr="127.0.0.1:12345")],
                use_sampling_support_replay=False,
                use_session_server="v2",
                session_server_auth=False,
                session_server_auth_token_file=None,
                session_fit_max_seq_len=fit,
                session_request_timeout=300.0,
                rollout_temperature=1.0,
            ),
            max_seq_len=max_seq_len,
        )

        assert bodies == [expected_body]

    @pytest.mark.asyncio
    async def test_agent_url_names_the_same_instance_from_outside_the_cluster(self, monkeypatch):
        """The agent's URL and the driver's URL are the chosen record's two views of one
        instance, so a session is never opened on one instance and dialed on another."""
        posted: list[str] = []

        async def fake_post(url: str, payload: dict, action: str = "post"):
            posted.append(url)
            return {"session_id": "session-abc"}

        monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post", fake_post)
        monkeypatch.setattr(
            "miles.rollout.generate_utils.openai_endpoint_utils.random.choice", lambda instances: instances[1]
        )

        args = SimpleNamespace(
            session_server_instances=[
                SessionServerInstance(addr="10.0.0.1:5005", external_addr="100.64.0.1:5005"),
                SessionServerInstance(addr="10.0.0.2:5005", external_addr="100.64.0.2:5005"),
            ],
            use_sampling_support_replay=False,
            use_session_server=False,
            session_server_auth=False,
            session_server_auth_token_file=None,
            session_request_timeout=300.0,
            rollout_temperature=1.0,
        )
        tracer = await OpenAIEndpointTracer.create(args)

        # The session is opened over the cluster network, not the external one.
        assert posted == ["http://10.0.0.2:5005/sessions"]
        assert tracer.base_url == "http://10.0.0.2:5005/sessions/session-abc"
        assert tracer.agent_base_url == "http://100.64.0.2:5005/sessions/session-abc"

    @pytest.mark.asyncio
    async def test_agent_url_falls_back_to_the_cluster_address(self, monkeypatch):
        """Without an external address, the agent dials the address the driver dials."""

        async def fake_post(url: str, payload: dict, action: str = "post"):
            return {"session_id": "session-abc"}

        monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post", fake_post)

        args = SimpleNamespace(
            session_server_instances=[SessionServerInstance(addr="10.0.0.1:5005")],
            use_sampling_support_replay=False,
            use_session_server=False,
            session_server_auth=False,
            session_server_auth_token_file=None,
            session_request_timeout=300.0,
            rollout_temperature=1.0,
        )
        tracer = await OpenAIEndpointTracer.create(args)

        assert tracer.agent_base_url == tracer.base_url

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "instances_kwargs", [{"session_server_instances": None}, {"session_server_instances": []}]
    )
    async def test_create_without_session_server_instances_raises_before_post(self, monkeypatch, instances_kwargs):
        """create() raises a RuntimeError pointing at --use-session-server and issues no HTTP request when session_server_instances is null or empty."""
        posted: list[str] = []

        async def fake_post(url: str, payload: dict, action: str = "post"):
            posted.append(url)
            return {"session_id": "session-abc"}

        monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post", fake_post)

        with pytest.raises(RuntimeError, match="session_server_instances is not set"):
            await OpenAIEndpointTracer.create(SimpleNamespace(**instances_kwargs))

        assert posted == []

    @pytest.mark.asyncio
    async def test_create_validates_sampling_replay_before_allocating_session(self, monkeypatch):
        posted: list[str] = []

        async def fake_post(url: str, payload: dict, action: str = "post"):
            posted.append(url)
            return {"session_id": "session-abc"}

        monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post", fake_post)
        args = SimpleNamespace(
            session_server_instances=[SessionServerInstance(addr="127.0.0.1:12345")],
            session_request_timeout=300.0,
            use_sampling_support_replay=True,
            use_session_server=False,
            rollout_temperature=1.0,
            rollout_top_p=0.95,
            rollout_top_k=32,
        )

        with pytest.raises(ValueError, match="does not match the training temperature"):
            await OpenAIEndpointTracer.create(
                args,
                sampling_params={"temperature": 0.7, "top_p": 0.95, "top_k": 32},
            )

        assert posted == []


# ── collect_samples client behavior ──


def _tracer() -> OpenAIEndpointTracer:
    return OpenAIEndpointTracer(router_url="http://127.0.0.1:12345", session_id="sid-1")


def _computed_reply_payload() -> bytes:
    sample = Sample()
    sample.tokens = [1, 2, 10]
    sample.response = "r"
    sample.response_length = 1
    sample.loss_mask = [1]
    sample.rollout_log_probs = [-0.5]
    sample.status = Sample.Status.COMPLETED
    return encode_samples([sample], {"max_trim_tokens": 1}, None)


class _CollectCalls:
    """Patches the two HTTP primitives collect_samples uses and records order."""

    def __init__(self, monkeypatch, *, post_outcome, delete_outcome=None):
        self.calls: list[str] = []

        async def fake_post_bytes(url, payload, *, timeout):
            self.calls.append(f"POST {url}")
            assert payload == {"max_seq_len": 7}
            if isinstance(post_outcome, Exception):
                raise post_outcome
            return post_outcome

        async def fake_post(url, payload, action="post"):
            assert action == "delete"
            self.calls.append(f"DELETE {url}")
            if isinstance(delete_outcome, Exception):
                raise delete_outcome
            return {}

        monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post_buffer_no_retry", fake_post_bytes)
        monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post", fake_post)


@pytest.mark.asyncio
async def test_collect_samples_single_post_then_delete(monkeypatch):
    calls = _CollectCalls(monkeypatch, post_outcome=_computed_reply_payload())
    result = await _tracer().collect_samples(Sample(), max_seq_len=7)

    assert calls.calls == [
        "POST http://127.0.0.1:12345/sessions/sid-1/samples",
        "DELETE http://127.0.0.1:12345/sessions/sid-1",
    ]
    (sample,) = result.samples
    assert sample.tokens == [1, 2, 10] and sample.status == Sample.Status.COMPLETED
    assert result.session_metadata == {"max_trim_tokens": 1}


@pytest.mark.asyncio
async def test_collect_samples_decoding_does_not_block_event_loop(monkeypatch):
    _CollectCalls(monkeypatch, post_outcome=_computed_reply_payload())
    decode_started = threading.Event()
    release_decode = threading.Event()

    def blocking_decode(*args, **kwargs):
        decode_started.set()
        if not release_decode.wait(timeout=1.0):
            raise TimeoutError("sample decoding blocked the event loop")
        return decode_samples_and_merge_input_sample(*args, **kwargs)

    monkeypatch.setattr(
        "miles.rollout.generate_utils.openai_endpoint_utils.decode_samples_and_merge_input_sample",
        blocking_decode,
    )

    collect_task = asyncio.create_task(_tracer().collect_samples(Sample(), max_seq_len=7))
    while not decode_started.is_set():
        if collect_task.done():
            await collect_task
        await asyncio.sleep(0)
    release_decode.set()

    result = await collect_task
    assert len(result.samples) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "expected_error"),
    [(422, PostStatusError), (SessionContractError.status_code, NonRetryableError)],
    ids=["assembly-error", "session-contract"],
)
async def test_collect_samples_non_2xx_raises_with_body_and_still_deletes(monkeypatch, status, expected_error):
    """A broken session contract comes back as NonRetryableError, which stops the rollout; other errors cost the sample."""
    url = "http://127.0.0.1:12345/sessions/sid-1/samples"
    calls = _CollectCalls(monkeypatch, post_outcome=PostStatusError(url, status, "trim_count 2 exceeds allowed=1"))
    with pytest.raises(expected_error, match="trim_count 2 exceeds allowed=1"):
        await _tracer().collect_samples(Sample(), max_seq_len=7)
    assert calls.calls[-1] == "DELETE http://127.0.0.1:12345/sessions/sid-1?samples_received=false"


@pytest.mark.asyncio
async def test_collect_samples_timeout_raises_and_still_deletes(monkeypatch):
    # The old collect_records swallowed the timeout and returned empty records
    # (silently ABORTing the sample); the samples path must raise it.
    calls = _CollectCalls(monkeypatch, post_outcome=asyncio.TimeoutError())
    with pytest.raises(asyncio.TimeoutError):
        await _tracer().collect_samples(Sample(), max_seq_len=7)
    # The server may have built the reply; without it, the session deletes what it handed over too.
    assert calls.calls[-1] == "DELETE http://127.0.0.1:12345/sessions/sid-1?samples_received=false"


@pytest.mark.asyncio
async def test_collect_samples_undecodable_reply_counts_as_not_received(monkeypatch):
    calls = _CollectCalls(monkeypatch, post_outcome=b"not a samples reply")
    with pytest.raises(ValueError):
        await _tracer().collect_samples(Sample(), max_seq_len=7)
    assert calls.calls[-1] == "DELETE http://127.0.0.1:12345/sessions/sid-1?samples_received=false"


@pytest.mark.asyncio
async def test_collect_samples_delete_failure_is_tolerated(monkeypatch):
    _CollectCalls(monkeypatch, post_outcome=_computed_reply_payload(), delete_outcome=RuntimeError("delete boom"))
    result = await _tracer().collect_samples(Sample(), max_seq_len=7)
    assert len(result.samples) == 1


# ── post_buffer_no_retry primitive ──


class _ReplyServer:
    """Local HTTP/1.1 server: records each POST body, then lets `reply(server, writer)` answer it."""

    def __init__(self, reply):
        self.reply = reply
        self.requests: list[bytes] = []
        self.closing = asyncio.Event()

    async def __aenter__(self):
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}/sessions/sid-1/samples"
        return self

    async def __aexit__(self, *exc):
        self.closing.set()
        self.server.close()
        await self.server.wait_closed()

    async def _handle(self, reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        length = next(
            int(line.split(b":")[1]) for line in head.split(b"\r\n") if line.lower().startswith(b"content-length")
        )
        self.requests.append(await reader.readexactly(length))
        await self.reply(self, writer)
        writer.close()


def _reply(status: int, body: bytes, *, declared_length: int | None = None, head: bytes | None = None):
    async def write(server, writer):
        length = len(body) if declared_length is None else declared_length
        writer.write((head or f"HTTP/1.1 {status} X\r\ncontent-length: {length}\r\n\r\n".encode()) + body)
        await writer.drain()

    return write


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [bytes(range(256)) * 4096, b""], ids=["1MiB", "empty"])
async def test_post_buffer_no_retry_returns_the_body_as_a_writable_array(body):
    async with _ReplyServer(_reply(200, body)) as server:
        reply = await post_buffer_no_retry(server.url, {"max_seq_len": 7}, timeout=5)
    assert reply.dtype == np.uint8 and reply.flags.writeable and reply.tobytes() == body
    assert server.requests == [b'{"max_seq_len": 7}']


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(mmap, "MAP_POPULATE"), reason="MAP_POPULATE is Linux-only")
async def test_post_buffer_no_retry_prefaults_the_reply_buffer_on_a_worker_thread(monkeypatch):
    allocations = []
    real_mmap = mmap.mmap

    def recording_mmap(*args, **kwargs):
        allocations.append((threading.get_ident(), kwargs["flags"]))
        return real_mmap(*args, **kwargs)

    monkeypatch.setattr(mmap, "mmap", recording_mmap)
    async with _ReplyServer(_reply(200, b"sample")) as server:
        reply = await post_buffer_no_retry(server.url, {}, timeout=5)
    assert reply.tobytes() == b"sample"
    [(thread, flags)] = allocations
    assert thread != threading.get_ident()
    assert flags & mmap.MAP_POPULATE


@pytest.mark.asyncio
async def test_post_buffer_no_retry_works_without_linux_prefault_support(monkeypatch):
    monkeypatch.delattr(mmap, "MAP_POPULATE", raising=False)
    async with _ReplyServer(_reply(200, b"sample")) as server:
        reply = await post_buffer_no_retry(server.url, {}, timeout=5)
    assert reply.flags.writeable and reply.tobytes() == b"sample"
    assert server.requests == [b"{}"]


_ERROR_BODY = b"cursor 3 != len(accumulated_token_ids) 4"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(_reply(422, _ERROR_BODY), id="content-length"),
        pytest.param(
            _reply(
                422,
                b"%x\r\n%s\r\n0\r\n\r\n" % (len(_ERROR_BODY), _ERROR_BODY),
                head=b"HTTP/1.1 422 X\r\ntransfer-encoding: chunked\r\n\r\n",
            ),
            id="chunked",
        ),
    ],
)
async def test_post_buffer_no_retry_does_not_retry_and_carries_body(reply):
    async with _ReplyServer(reply) as server:
        with pytest.raises(PostStatusError, match="422.*cursor 3") as raised:
            await post_buffer_no_retry(server.url, {}, timeout=5)
    assert (raised.value.status, raised.value.body) == (422, _ERROR_BODY.decode())
    assert len(server.requests) == 1


# `generate` turns exactly these into an ABORTED sample: (TimeoutError, httpx.TransportError).
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "expected_error"),
    [
        pytest.param(_reply(200, b"x" * 50, declared_length=100), httpx.ReadError, id="body-cut-short"),
        pytest.param(_reply(200, b"", declared_length=2**63), httpx.ReadError, id="length-overflows-mmap"),
        pytest.param(_reply(200, b"abc", head=b"HTTP/1.1 200 OK\r\n\r\n"), httpx.RemoteProtocolError, id="no-length"),
    ],
)
async def test_post_buffer_no_retry_transport_faults_raise_transport_errors_once(reply, expected_error):
    async with _ReplyServer(reply) as server:
        with pytest.raises(expected_error):
            await post_buffer_no_retry(server.url, {}, timeout=5)
    assert len(server.requests) == 1


@pytest.mark.asyncio
async def test_post_buffer_no_retry_allocation_failure_is_a_transport_error(monkeypatch):
    def unavailable_mapping(*args, **kwargs):
        raise OSError("allocation unavailable")

    monkeypatch.setattr(mmap, "mmap", unavailable_mapping)
    async with _ReplyServer(_reply(200, b"sample")) as server:
        with pytest.raises(httpx.ReadError, match="cannot allocate reply buffer") as error:
            await post_buffer_no_retry(server.url, {}, timeout=5)
    assert isinstance(error.value.__cause__, OSError)
    assert server.requests == [b"{}"]


@pytest.mark.asyncio
async def test_post_buffer_no_retry_refused_connection_is_a_transport_error():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with pytest.raises(httpx.ConnectError):
        await post_buffer_no_retry(f"http://127.0.0.1:{port}/sessions/sid-1/samples", {}, timeout=5)


@pytest.mark.asyncio
async def test_post_buffer_no_retry_tries_other_addresses_before_sending_once(monkeypatch):
    async with _ReplyServer(_reply(200, b"sample")) as server:
        port = server.server.sockets[0].getsockname()[1]
        with socket.socket() as unavailable:
            unavailable.bind(("127.0.0.1", 0))
            refused_port = unavailable.getsockname()[1]

            async def resolve(host, requested_port, **kwargs):
                assert host == "samples.test" and requested_port == port
                return [
                    (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", refused_port)),
                    (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", port)),
                ]

            monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
            reply = await post_buffer_no_retry(server.url.replace("127.0.0.1", "samples.test"), {}, timeout=5)
    assert reply.tobytes() == b"sample"
    assert server.requests == [b"{}"]


@pytest.mark.asyncio
async def test_post_buffer_no_retry_stalled_reply_times_out():
    async def stall(server, writer):
        await server.closing.wait()

    async with _ReplyServer(stall) as server:
        with pytest.raises(TimeoutError):
            await post_buffer_no_retry(server.url, {}, timeout=0.2)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True], ids=["total-timeout", "cancel"])
async def test_post_buffer_no_retry_closes_stalled_body_connection(cancel):
    started = asyncio.Event()
    closed = asyncio.Event()
    requests = []

    async def handle(reader, writer):
        try:
            requests.append(await reader.readuntil(b"\r\n\r\n"))
            await reader.readexactly(2)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nx")
            await writer.drain()
            started.set()
            assert await reader.read() == b""
            closed.set()
        finally:
            writer.close()
            await writer.wait_closed()

    async with await asyncio.start_server(handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        task = asyncio.create_task(post_buffer_no_retry(f"http://127.0.0.1:{port}/samples", {}, timeout=0.2))
        await asyncio.wait_for(started.wait(), timeout=2)
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
            await task
        await asyncio.wait_for(closed.wait(), timeout=2)
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_post_buffer_no_retry_does_not_follow_redirects():
    head = b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /again\r\nContent-Length: 0\r\n\r\n"
    async with _ReplyServer(_reply(307, b"", head=head)) as server:
        with pytest.raises(RuntimeError, match="307"):
            await post_buffer_no_retry(server.url, {}, timeout=5)
    assert server.requests == [b"{}"]


@pytest.mark.asyncio
async def test_post_buffer_no_retry_stalled_upload_has_total_deadline():
    connected = asyncio.Event()
    release = asyncio.Event()
    closed = asyncio.Event()
    connections = []

    async def handle(reader, writer):
        connections.append(writer)
        writer.transport.pause_reading()
        connected.set()
        try:
            await release.wait()
        finally:
            writer.close()
            await writer.wait_closed()
            closed.set()

    async with await asyncio.start_server(handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        started = asyncio.get_running_loop().time()
        task = asyncio.create_task(
            post_buffer_no_retry(f"http://127.0.0.1:{port}/samples", {"data": "x" * (8 * 1024 * 1024)}, timeout=0.5)
        )
        try:
            await asyncio.wait_for(connected.wait(), timeout=2)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(task, timeout=2)
            assert asyncio.get_running_loop().time() - started < 1.5
        finally:
            release.set()
            await asyncio.wait_for(closed.wait(), timeout=2)
    assert len(connections) == 1


# ── v2 wire (--use-session-server v2): metadata channel + extended fields ──


@pytest.mark.asyncio
async def test_collect_samples_v2_payload_carries_metadata_and_decodes_extras(monkeypatch):
    """v2 pin: the collect body gains the "metadata" key only when the caller
    passes agent metadata, and the v2 field tuple overlays reward + merged
    metadata; the v1 pin above (`payload == {"max_seq_len": 7}`) stays."""
    from miles.rollout.session.samples.codec import COMPUTED_FIELDS_V2

    sample = Sample()
    sample.tokens = [1, 2, 10]
    sample.response = "r"
    sample.response_length = 1
    sample.loss_mask = [1]
    sample.rollout_log_probs = [-0.5]
    sample.status = Sample.Status.COMPLETED
    sample.reward = 0.75
    sample.metadata = {"leaf": {"node_id": 1}}
    payload = encode_samples([sample], {"max_trim_tokens": 1}, None, fields=COMPUTED_FIELDS_V2)

    seen = []

    async def fake_post_bytes(url, body, *, timeout):
        seen.append(body)
        return payload

    async def fake_post(url, body, action="post"):
        assert action == "delete"
        return {}

    monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post_buffer_no_retry", fake_post_bytes)
    monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post", fake_post)

    tracer = OpenAIEndpointTracer(
        router_url="http://127.0.0.1:12345", session_id="sid-1", samples_wire_fields=COMPUTED_FIELDS_V2
    )
    input_sample = Sample()
    input_sample.metadata = {"env": "keep-me"}
    result = await tracer.collect_samples(input_sample, max_seq_len=7, agent_metadata={"reward": 0.75})

    assert seen == [{"max_seq_len": 7, "metadata": {"reward": 0.75}}]
    (decoded,) = result.samples
    assert decoded.reward == 0.75
    assert decoded.metadata == {"env": "keep-me", "leaf": {"node_id": 1}}


@pytest.mark.asyncio
async def test_create_selects_wire_fields_by_session_server_version(monkeypatch):
    async def fake_post(url: str, payload: dict, action: str = "post"):
        return {"session_id": "sid-x"}

    monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post", fake_post)

    def args(version, top_p=1.0, top_k=-1):
        return SimpleNamespace(
            session_server_instances=[SessionServerInstance(addr="127.0.0.1:7000")],
            use_session_server=version,
            session_server_auth=False,
            session_server_auth_token_file=None,
            session_request_timeout=300.0,
            use_sampling_support_replay=top_p < 1.0 or top_k > 0,
            rollout_temperature=1.0,
            rollout_top_p=top_p,
            rollout_top_k=top_k,
        )

    def sampling_params(top_p, top_k):
        return {"temperature": 1.0, "top_p": top_p, "top_k": top_k}

    assert (await OpenAIEndpointTracer.create(args(True))).samples_wire_fields == COMPUTED_FIELDS
    assert (await OpenAIEndpointTracer.create(args("v2"))).samples_wire_fields == COMPUTED_FIELDS_V2
    assert (
        await OpenAIEndpointTracer.create(args(True, 0.95, 32), sampling_params=sampling_params(0.95, 32))
    ).samples_wire_fields == (COMPUTED_FIELDS + ROLLOUT_SAMPLING_MASK_FIELDS)
    assert (
        await OpenAIEndpointTracer.create(args("v2", 0.95, 32), sampling_params=sampling_params(0.95, 32))
    ).samples_wire_fields == (COMPUTED_FIELDS_V2 + ROLLOUT_SAMPLING_MASK_FIELDS)
    assert (
        await OpenAIEndpointTracer.create(args(True, top_k=32), sampling_params=sampling_params(1.0, 32))
    ).samples_wire_fields == (COMPUTED_FIELDS + ROLLOUT_SAMPLING_MASK_FIELDS)
    assert (
        await OpenAIEndpointTracer.create(
            args(True, 0.95, 32), evaluation=True, sampling_params=sampling_params(0.95, 32)
        )
    ).samples_wire_fields == COMPUTED_FIELDS


@pytest.mark.asyncio
async def test_session_request_timeout_forwards_to_samples_and_delete_and_rejects_invalid_before_session_alloc(
    monkeypatch,
):
    """--session-request-timeout sets both /samples and DELETE deadlines; invalid values fail before POST /sessions."""
    sample = Sample()
    sample.tokens = [1, 2]
    sample.response_length = 1
    sample.loss_mask = [1]
    sample.rollout_log_probs = [-0.5]
    sample.status = Sample.Status.COMPLETED
    payload = encode_samples([sample], {"max_trim_tokens": 0}, None, fields=COMPUTED_FIELDS)

    created_sessions: list[str] = []
    deleted_sessions: list[str] = []
    seen_timeouts: list[float] = []
    delete_timeouts: list[float] = []
    orig_wait_for = asyncio.wait_for

    async def fake_post_bytes(url, body, *, timeout):
        seen_timeouts.append(timeout)
        return payload

    async def fake_post(url, body, action="post"):
        if action == "post" and url.endswith("/sessions"):
            created_sessions.append(url)
            return {"session_id": f"sid-{len(created_sessions)}"}
        assert action == "delete"
        deleted_sessions.append(url)
        return {}

    async def spy_wait_for(coro, timeout):
        delete_timeouts.append(timeout)
        return await orig_wait_for(coro, timeout=timeout)

    monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post_buffer_no_retry", fake_post_bytes)
    monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.post", fake_post)
    monkeypatch.setattr("miles.rollout.generate_utils.openai_endpoint_utils.asyncio.wait_for", spy_wait_for)

    def make_args(timeout_val):
        return SimpleNamespace(
            session_server_instances=[SessionServerInstance(addr="127.0.0.1:12345")],
            use_sampling_support_replay=False,
            use_session_server=False,
            session_server_auth=False,
            session_server_auth_token_file=None,
            session_request_timeout=timeout_val,
            rollout_temperature=1.0,
        )

    default_tracer = OpenAIEndpointTracer(router_url="http://127.0.0.1:12345", session_id="sid-default")
    await default_tracer.collect_samples(Sample(), max_seq_len=None)
    assert seen_timeouts == [300.0]
    assert delete_timeouts == [300.0]
    assert deleted_sessions == ["http://127.0.0.1:12345/sessions/sid-default"]

    custom_tracer = await OpenAIEndpointTracer.create(make_args(1800.0))
    await custom_tracer.collect_samples(Sample(), max_seq_len=None)
    assert len(created_sessions) == 1
    assert seen_timeouts[-1] == 1800.0
    assert delete_timeouts[-1] == 1800.0
    assert deleted_sessions[-1] == "http://127.0.0.1:12345/sessions/sid-1"

    for bad in (0, -5.0, float("nan"), float("inf"), float("-inf"), False, True):
        with pytest.raises(ValueError, match="session_request_timeout"):
            OpenAIEndpointTracer(router_url="http://127.0.0.1:12345", session_id="sid-bad", request_timeout=bad)
        with pytest.raises(ValueError, match="session_request_timeout"):
            await OpenAIEndpointTracer.create(make_args(bad))

    # None of the invalid create() attempts allocated or leaked a remote session.
    assert len(created_sessions) == 1
    assert len(seen_timeouts) == 2
