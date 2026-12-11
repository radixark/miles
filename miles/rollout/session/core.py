"""Logic layer of the session server: ``SessionCore``.

HTTP-agnostic: the FastAPI adapter (``sessions.py`` + ``server.py``) turns each request into primitives and calls these methods. Owns one ``SessionRegistry`` (per-session TITO/trajectory state) and one proxy ``backend``.

- `chat_completions` omits choice `meta_info` from client replies, and choice `logprobs` unless the client's request asked for them, without modifying the stored response; `SessionRecord` retains both for sample collection and `GET /sessions/{id}`.
- ``chat_completions`` holds the per-session lock for prep and state update but not across the proxy call; ``closing`` re-checks and the ``num_assistant`` check gate concurrent DELETE/chat.
- ``stream: true`` is served as fake streaming: the backend call stays non-streaming (TITO needs the complete message + meta_info) and the full response is re-rendered as a single SSE chunk plus ``data: [DONE]``. Errors all happen before the SSE body is built, so they keep their real status codes as JSON.
- ``collect_samples`` captures committed session state, then assembles and encodes it off the event loop; deterministic assembly failures return 422 with the assertion text, and a broken output store or routing replay forcing contract raises a ``SessionContractError`` (424).
- Routing replay forcing fails closed: a turn the engine refused or recomputed with unforced tokens returns 503 and marks the session; its later turns get 503 without reaching the engine and its collect returns no samples. A turn that shows forcing never reached a forcing engine returns 424, and so do the session's later turns and its collect.
"""

import asyncio
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial

import orjson
from starlette.responses import Response

from miles.rollout.generate_utils.sample_utils import merge_samples
from miles.rollout.session.config import SessionServerConfig
from miles.rollout.session.errors import (
    FORCING_REFUSED_TURNS_KEY,
    OutputStoreContractError,
    RoutingReplayForcingContractError,
    RoutingReplayForcingRefusedError,
    SessionNotFoundError,
    TokenizationError,
    UpstreamGenerationAbortedError,
    UpstreamResponseError,
)
from miles.rollout.session.image_expansion import ImageTokenCounter, assert_engine_expansion_matches
from miles.rollout.session.linear_trajectory import LinearTrajectory, SessionRegistry
from miles.rollout.session.request_args import ClientResponseIntent, filter_turn_args, parse_chat_request
from miles.rollout.session.samples.codec import COMPUTED_FIELDS, ROLLOUT_SAMPLING_MASK_FIELDS, encode_samples
from miles.rollout.session.samples.merge import (
    adopt_session_records,
    compute_samples_from_openai_records,
    merge_samples_with_addition_r3,
    truncate_samples_by_total_tokens,
)
from miles.rollout.session.store_refs import response_store_ref
from miles.rollout.session.token_space import (
    adopt_token_space_prompt,
    lcp_len,
    prepare_token_space_request,
    store_message_media,
)
from miles.rollout.session.types import GetSessionResponse, SessionRecord, is_aborted_choice
from miles.utils.http_utils import NO_RETRY_HEADER
from miles.utils.output_store.plan import OUTPUT_STORE_REQUEST_KEY, StorePlanError

logger = logging.getLogger(__name__)

JSON_MEDIA_TYPE = "application/json"
_PROXY_TURN_RETRY_DELAY = 1.0
_PROXY_TURN_MAX_RETRIES = 60

# Hop-by-hop / length-framing headers dropped from the upstream response so the
# transport layer recomputes them from the body we actually send. "server" and
# "date" are dropped because our own ASGI server always emits them, so echoing
# upstream's copy puts two of each on the wire; aiohttp's parser rejects that
# outright with "Duplicate 'Server' header found" instead of reading the body.
_DROP_RESPONSE_HEADERS = ("content-length", "transfer-encoding", "content-encoding", "server", "date")


@dataclass
class ProxyRequest:
    """Primitive carrier for the proxy backend (replaces fastapi.Request)."""

    method: str
    query: str = ""


def _render_json(payload) -> bytes:
    """Encode like Starlette's JSONResponse (compact, non-ASCII preserved)."""
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _samples_response(payload: bytes) -> Response:
    """The samples-op reply: one safetensors binary payload."""
    return Response(content=payload, status_code=200, media_type="application/octet-stream")


def _response_to_stream_chunk(response: dict) -> dict:
    """Synthesize the single ``chat.completion.chunk`` for a fake stream.

    Adapted from NVIDIA-NeMo/ProRL-Agent-Server (``gateway/server.py::_response_to_stream_chunk``)
    and THUDM/slime (``agent/adapters/openai.py::_render_stream``).

    One big delta is protocol-legal (streaming deltas concatenate). All
    tool_calls ride in this one chunk with their ``index`` set: some clients
    mis-assemble arguments fragmented across chunks. The chunk carries no
    ``meta_info``; the training path reads ``GET /sessions/{id}`` instead.
    """
    choice = response.get("choices", [{}])[0]
    message = choice.get("message") or {}
    delta = {"role": message.get("role", "assistant"), "content": message.get("content")}
    if message.get("reasoning_content") is not None:
        delta["reasoning_content"] = message["reasoning_content"]
    if message.get("tool_calls"):
        delta["tool_calls"] = [{**tool_call, "index": i} for i, tool_call in enumerate(message["tool_calls"])]
    chunk = {
        "id": response.get("id"),
        "object": "chat.completion.chunk",
        "created": response.get("created"),
        "model": response.get("model"),
        "choices": [{"index": 0, "delta": delta, "finish_reason": choice.get("finish_reason")}],
    }
    if response.get("usage") is not None:
        chunk["usage"] = response["usage"]
    return chunk


def _client_response_body(response: dict, response_intent: ClientResponseIntent) -> dict:
    """The non-streaming reply without ``meta_info``, and without ``logprobs`` or ``prompt_token_ids``
    unless the client asked.

    The session server asks for logprobs on every turn for TITO, and top-k logprobs for training make
    one long reply very large. A client that never asked for them would still have to parse them.
    """
    omitted = {"meta_info"} if response_intent.logprobs else {"meta_info", "logprobs"}
    if not response_intent.return_prompt_token_ids:
        # The server asks for the expanded prompt of a request with media (token_space).
        omitted.add("prompt_token_ids")
    return {
        **response,
        "choices": [{k: v for k, v in choice.items() if k not in omitted} for choice in response.get("choices", [])],
    }


def _chat_client_response(result: dict, response: dict, response_intent: ClientResponseIntent) -> Response:
    if response_intent.stream:
        sse = b"data: " + _render_json(_response_to_stream_chunk(response)) + b"\n\ndata: [DONE]\n\n"
        # Fresh headers: upstream's headers describe its JSON body, not this SSE body.
        # X-Accel-Buffering keeps reverse proxies from buffering the stream.
        return Response(
            content=sse,
            status_code=result["status_code"],
            headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
            media_type="text/event-stream",
        )
    headers = {k: v for k, v in result["headers"].items() if k.lower() not in _DROP_RESPONSE_HEADERS}
    return Response(
        content=_render_json(_client_response_body(response, response_intent)),
        status_code=result["status_code"],
        headers=headers,
        media_type=JSON_MEDIA_TYPE,
    )


def _mark_no_retry(result: dict) -> dict:
    return {**result, "headers": {**result.get("headers", {}), NO_RETRY_HEADER: "false"}}


def proxy_result_to_response(result: dict) -> Response:
    """Build the client response from a proxy result.

    Mirrors the previous ``SessionServer.build_proxy_response``: re-emit JSON
    bodies as compact JSON (application/json), pass non-JSON bodies through
    unchanged, and drop wire-level framing headers from upstream.
    """
    content = result["response_body"]
    status_code = result["status_code"]
    headers = {k: v for k, v in result["headers"].items() if k.lower() not in _DROP_RESPONSE_HEADERS}
    content_type = headers.get("content-type", "")
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError):
        # Match the old Response(media_type=content_type): pass it through verbatim
        # (incl. "" when upstream sent no content-type) so the wire bytes are identical.
        return Response(content=content, status_code=status_code, headers=headers, media_type=content_type)
    return Response(content=_render_json(data), status_code=status_code, headers=headers, media_type=JSON_MEDIA_TYPE)


# SGLang's routed-experts forcing refusals: the finish_reason message of each is "<code>: <detail>".
# A missing route refuses one session; the others mean forcing is not wired for any session.
_ROUTED_EXPERTS_FORCING_REFUSAL = "routed_experts_missing"
_ROUTED_EXPERTS_FORCING_UNWIRED = (
    "routed_experts_forcing_disabled",
    "routed_experts_forcing_requires_return_routed_experts",
)


def extract_completion(result: dict) -> tuple:
    """Decode and validate the backend chat response — shared verbatim by the
    v1 and v2 cores. Returns ``(response, choice, assistant_message,
    completion_token_ids)``; malformed upstream payloads raise
    ``UpstreamResponseError``.
    """
    # orjson: every turn parses a multi-MB body (per-token logprobs, R3); SGLang writes it with orjson too.
    response = orjson.loads(result["response_body"])
    choice = response.get("choices", [{}])[0]
    if is_aborted_choice(choice):
        message = ((choice.get("meta_info") or {}).get("finish_reason") or {}).get("message") or ""
        code = message.split(":", 1)[0]
        if code == _ROUTED_EXPERTS_FORCING_REFUSAL:
            raise RoutingReplayForcingRefusedError(f"routed-experts forcing refused the turn: {message}")
        if code in _ROUTED_EXPERTS_FORCING_UNWIRED:
            raise RoutingReplayForcingContractError(f"the engine does not run routed-experts forcing: {message}")
        raise UpstreamGenerationAbortedError("upstream generation aborted before completion")

    meta_info = choice.get("meta_info")
    if not isinstance(meta_info, dict) or "output_token_logprobs" not in meta_info:
        raise UpstreamResponseError("meta_info and output_token_logprobs must be in choice (requires logprobs=True)")
    assistant_message = choice.get("message") or {}
    if assistant_message.get("content") is None:
        raise UpstreamResponseError(
            "assistant message content is None, when tool call parser failed SGLang should still return "
            "an empty content rather than None. Please check your modified SGLang version."
        )

    output_token_logprobs = meta_info["output_token_logprobs"]
    completion_tokens = meta_info["completion_tokens"]

    actual_output_logprobs_len = len(output_token_logprobs)
    if actual_output_logprobs_len != completion_tokens:
        raise UpstreamResponseError(
            "invalid chat completion response: "
            f"len(output_token_logprobs)={actual_output_logprobs_len} "
            f"!= completion_tokens={completion_tokens}. "
            f"Please check whether you use the correct SGLang branch which has fix the tokenizer batch decode issue."
        )

    completion_token_ids = [t[1] for t in output_token_logprobs]
    return response, choice, assistant_message, completion_token_ids


def _check_routed_experts_forcing_honored(meta_info: dict) -> None:
    """Fail closed unless the engine confirms it forced every held token it recomputed for this turn."""
    forcing = meta_info.get("routed_experts_forcing")
    unforced = forcing.get("unforced_tokens") if isinstance(forcing, dict) else None
    if unforced is None:
        # The key never reached a forcing engine, e.g. a router without routed_experts_session_key support.
        raise RoutingReplayForcingContractError(
            f"the engine reported no unforced_tokens for a routed_experts_session_key turn (got {forcing!r})"
        )
    if unforced:
        raise RoutingReplayForcingRefusedError(
            f"the engine recomputed {unforced} held tokens without forcing their routes"
        )


def extract_flagged_completion(
    session, request_body: dict, result: dict, image_token_counter: ImageTokenCounter | None = None
) -> tuple | None:
    completion = None
    try:
        if result["status_code"] == 200:
            completion = extract_completion(result)
            choice = completion[1]
            if "routed_experts_session_key" in request_body:
                _check_routed_experts_forcing_honored(choice["meta_info"])
            adopt_token_space_prompt(request_body, choice)
            if image_token_counter is not None:
                assert_engine_expansion_matches(request_body, image_token_counter)
    except Exception:
        _record_model_call(session, failed=True)
        raise
    _record_model_call(session, failed=result["status_code"] >= 500)
    return completion


def _record_model_call(session, *, failed: bool) -> None:
    session.last_model_call_failed = failed


class SessionCore:
    """HTTP session operations over one ``SessionRegistry``."""

    def __init__(
        self,
        backend,
        registry: SessionRegistry,
        config: SessionServerConfig,
        session_server_instance_id=None,
        *,
        use_addition_r3=False,
        output_store=None,
        image_token_counter: ImageTokenCounter | None = None,
    ):
        self.backend = backend
        self.registry = registry
        self.config = config
        self.instance_id = session_server_instance_id
        # Keep materialization serial per server, without blocking its HTTP event loop.
        self._sample_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="session-samples")
        self.use_addition_r3 = use_addition_r3
        # The output store client deleting what this server's sessions did not hand over; None without one.
        self._output_store = output_store
        # Counts each new image's tokens to check the engine's expansion; None where the family cannot be counted.
        self.image_token_counter = image_token_counter

    async def _take_store_ref(self, session, request_body: dict, result: dict) -> None:
        """Record the output store ref of a proxied response before anything can drop the response."""
        try:
            ref = response_store_ref(request_body, result)
        except StorePlanError as exc:
            # The agent may swallow this turn's error, so the session's /samples fails with it too.
            session.store_refs.contract_error = str(exc)
            raise OutputStoreContractError(str(exc)) from exc
        if ref is None:
            return
        if session.closing:
            # DELETE has taken, or is taking, this session's refs; nobody else will see this one.
            await self._delete_store_refs([ref])
        else:
            session.store_refs.arrived[ref.key] = ref

    async def _delete_store_refs(self, refs: list) -> None:
        if not refs:
            return
        if self._output_store is None:
            raise StorePlanError(
                f"{len(refs)} output store refs to delete, but the session server has no store client"
            )
        try:
            # Off the loop: deletion is a blocking Mooncake call.
            await asyncio.to_thread(self._output_store.delete_many, refs)
        except Exception:
            # The session is already gone, so failing the request would only make the client retry into 404s.
            logger.exception("Failed to delete %d output store refs; their objects stay in Mooncake", len(refs))

    async def close(self) -> None:
        await asyncio.to_thread(self._sample_executor.shutdown, wait=True, cancel_futures=True)

    def _maybe_request_addition_r3(
        self, request_body: dict, checkpoint_token_ids: list[int], prompt_token_ids: list[int]
    ) -> None:
        """Ask SGLang to return only the R3 rows the session has not retained.

        ``checkpoint_token_ids`` is the stored snapshot this request builds on
        (v1: the post-rollback checkpoint; v2: the positioned attach node). The
        checkpoint's N - 1 rows must remain a causal prefix of the new prompt,
        so every persisted patch starts exactly where the previous one ended.
        The checkpoint holds its media expanded (``token_space``), as the engine
        counts rows.
        """
        if not (self.use_addition_r3 and request_body.get("return_routed_experts")):
            return
        previous_rows = max(0, len(checkpoint_token_ids) - 1)
        assert prompt_token_ids[:previous_rows] == checkpoint_token_ids[:previous_rows], (
            f"additional R3 requires {previous_rows} stable prefix tokens, "
            f"got {lcp_len(checkpoint_token_ids, prompt_token_ids)}"
        )
        request_body["routed_experts_start_len"] = previous_rows

    async def health(self) -> Response:
        body = {"status": "ok"}
        if self.instance_id is not None:
            body["session_server_instance_id"] = self.instance_id
        return Response(content=_render_json(body), status_code=200, media_type=JSON_MEDIA_TYPE)

    async def create_session(
        self,
        *,
        evaluation: bool = False,
        sampling_defaults: dict | None = None,
        extra_key: str | None = None,
        priority: int | None = None,
        max_seq_len: int | None = None,
    ) -> Response:
        session_id = self.registry.create_session(
            evaluation=evaluation,
            sampling_defaults=sampling_defaults,
            sampling_support_replay=not evaluation and self.config.use_sampling_support_replay,
            extra_key=extra_key,
            priority=priority,
            max_seq_len=max_seq_len,
        )
        return Response(content=_render_json({"session_id": session_id}), status_code=200, media_type=JSON_MEDIA_TYPE)

    def record_rejected_call(self, session_id: str) -> None:
        session = self.registry.sessions.get(session_id)
        if session is not None:
            _record_model_call(session, failed=False)

    def _session_metadata(self, session_id: str, session) -> dict:
        """The per-session assembly/inspection metadata dict, shared by
        `get_session` (records debug dump) and `collect_samples` (samples op)
        so the two can never drift."""
        metadata: dict = {}
        try:
            mismatch = self.registry.compute_session_mismatch(session)
        except TokenizationError:
            logger.exception("Failed to compute tito_session_mismatch for session %s", session_id)
            mismatch = None
        if mismatch is not None:
            metadata["tito_session_mismatch"] = mismatch
        metadata["accumulated_token_ids"] = session.token_ids
        metadata["max_trim_tokens"] = self.registry.tito_tokenizer.max_trim_tokens
        metadata["turn_args"] = filter_turn_args(session.turn_args)
        metadata["last_model_call_failed"] = session.last_model_call_failed
        return metadata

    async def get_session(self, session_id: str) -> Response:
        session = self.registry.get_session(session_id)
        metadata = self._session_metadata(session_id, session)
        payload = GetSessionResponse(session_id=session_id, records=session.records, metadata=metadata)
        return Response(
            content=_render_json(payload.model_dump(mode="json")), status_code=200, media_type=JSON_MEDIA_TYPE
        )

    async def collect_samples(self, session_id: str, *, max_seq_len: int | None) -> Response:
        """Assemble training Samples from this session's records.

        Validation failures return 422; a broken output store or routing replay forcing contract raises a
        ``SessionContractError`` (424); unexpected errors propagate.
        """
        session = self.registry.get_session(session_id)
        async with session.lock:
            if session.closing:
                raise SessionNotFoundError(f"session not found: session_id={session_id}")
            if session.store_refs.contract_error is not None:
                raise OutputStoreContractError(session.store_refs.contract_error)
            if session.forcing_contract_error is not None:
                raise RoutingReplayForcingContractError(session.forcing_contract_error)
            snapshot = session.snapshot()
        return await asyncio.get_running_loop().run_in_executor(
            self._sample_executor, partial(self._collect_samples, session_id, snapshot, max_seq_len=max_seq_len)
        )

    def _collect_samples(self, session_id: str, session: LinearTrajectory, *, max_seq_len: int | None) -> Response:
        metadata = self._session_metadata(session_id, session)
        tokenizer = self.registry.tokenizer
        fields = COMPUTED_FIELDS
        if session.sampling_support_replay:
            fields += ROLLOUT_SAMPLING_MASK_FIELDS
        if session.forcing_refused_turns:
            metadata[FORCING_REFUSED_TURNS_KEY] = session.forcing_refused_turns
            return _samples_response(
                encode_samples([], metadata, empty_reason="routing_replay_forcing_refused", fields=fields)
            )
        if not session.records:
            return _samples_response(encode_samples([], metadata, empty_reason="no_records", fields=fields))
        try:
            samples = compute_samples_from_openai_records(
                self.config,
                session.records,
                tokenizer,
                accumulated_token_ids=session.token_ids,
                max_trim_tokens=metadata.get("max_trim_tokens", 0),
                use_addition_r3=self.use_addition_r3,
                evaluation=session.evaluation,
            )
            if max_seq_len is not None:
                samples = truncate_samples_by_total_tokens(samples, max_seq_len, tokenizer)
            if not samples:
                return _samples_response(encode_samples([], metadata, empty_reason="all_truncated", fields=fields))
            if self.use_addition_r3:
                samples = [merge_samples_with_addition_r3(self.config, samples, session.records, tokenizer)]
            else:
                samples = [merge_samples(samples, tokenizer)]
            adopt_session_records(samples[0], session.records)
        except StorePlanError as exc:
            # Not a 422: the rollout raises it again and stops, as it does for one from /generate.
            raise OutputStoreContractError(str(exc)) from exc
        except (AssertionError, ValueError) as exc:
            return Response(content=str(exc).encode(), status_code=422, media_type="text/plain")
        response = _samples_response(encode_samples(samples, metadata, fields=fields))
        session.store_refs.hand_over(samples)
        return response

    async def delete_session(self, session_id: str, *, samples_received: bool = True) -> Response:
        """Drop the session and delete the output store objects its client does not hold.

        ``samples_received=False`` is the client reporting it never got a ``/samples`` reply, so even
        the refs a reply handed over are deleted.
        """
        session = self.registry.get_session(session_id)
        if session.closing:
            raise SessionNotFoundError(f"session not found: session_id={session_id}")
        session.closing = True
        # Acquire the lock so an in-flight chat finishes before we drop the session.
        await session.lock.acquire()
        try:
            self.registry.remove_session(session_id)
        finally:
            session.lock.release()
        await self._delete_store_refs(session.store_refs.kept_by_session(samples_received=samples_received))
        return Response(status_code=204)

    async def chat_completions(
        self, session_id: str, *, method: str, query: str, headers: dict, body: bytes
    ) -> Response:
        """Proxy a chat completion through the backend with TITO token tracking.

        Flow: prepare pretokenized input_ids (lock held briefly) → proxy to
        backend (NO lock) → validate response → update trajectory checkpoint and
        append record (lock held briefly). The lock is NOT held during the long
        inference call so DELETE/other ops are not blocked if the agent disconnects.
        """
        request_timestamp = time.time()
        session = self.registry.get_session(session_id)
        if session.closing:
            raise SessionNotFoundError(f"session not found: session_id={session_id}")

        # Decoding, hashing and writing the media would block every other session; the writes need no lock.
        client_args = await asyncio.to_thread(lambda: self._store_message_media(parse_chat_request(body)))

        # --- Phase 1: prepare request (lock held briefly) ---
        async with session.lock:
            if session.closing:
                raise SessionNotFoundError(f"session not found: session_id={session_id}")
            if session.forcing_contract_error is not None:
                raise RoutingReplayForcingContractError(session.forcing_contract_error)
            if session.forcing_refused_turns:
                # A refused session cannot yield a sample, so later turns fail fast without reaching the engine.
                raise RoutingReplayForcingRefusedError(
                    f"session {session_id} already had a turn refused by routing replay forcing"
                )

            prepared = session.prepare_token_ids_and_request_args(
                client_args,
                config=self.config,
                tito_tokenizer=self.registry.tito_tokenizer,
                message_matcher=self.registry.message_matcher,
            )
            request_body, tito_tokenizer = prepared.body, self.registry.tito_tokenizer
            response_intent = prepared.response_intent
            request_messages = request_body.get("messages", [])
            logger.debug("Using TITO input_ids: %d tokens", len(request_body["input_ids"]))

            # prepare_token_ids_and_request_args applied any retry rollback, so token_ids is
            # the checkpoint this request builds on.
            prepare_token_space_request(
                request_body,
                checkpoint_token_ids=session.token_ids,
                token_space=self.config.multimodal_token_space_processing,
            )
            self._maybe_request_addition_r3(request_body, session.token_ids, request_body["input_ids"])
            _add_session_priority(request_body, session)
            if self.config.use_rollout_routing_replay_forcing and "routed_experts_start_len" in request_body:
                request_body["routed_experts_session_key"] = session_id

            # orjson: the body carries the whole prompt's input_ids on every turn.
            proxy_body = orjson.dumps(request_body)
            expected_num_assistant = session.num_assistant
        # --- lock released ---

        # --- Phase 2: proxy to backend (NO lock held) ---
        headers = self._with_routing_key(headers, session_id)
        result = await self._proxy_turn(
            session,
            method=method,
            query=query,
            body=proxy_body,
            headers=headers,
            request_body=request_body,
        )
        await self._take_store_ref(session, request_body, result)

        try:
            completion = extract_flagged_completion(session, request_body, result, self.image_token_counter)
        except RoutingReplayForcingRefusedError as exc:
            logger.error(f"Session {session_id}: {exc}; its sample will be aborted")
            async with session.lock:
                session.forcing_refused_turns += 1
            raise
        except RoutingReplayForcingContractError as exc:
            # The agent may swallow this turn's error, so the session's /samples fails with it too.
            async with session.lock:
                session.forcing_contract_error = str(exc)
            raise
        # Non-200 (e.g. 400 context too long) passes through unrecorded so the
        # agent can retry or handle the error.
        if completion is None:
            return proxy_result_to_response(result)

        response, choice, assistant_message, completion_token_ids = completion
        prompt_token_ids = request_body["input_ids"]
        assistant_message = tito_tokenizer.postprocess_completion(
            choice=choice,
            assistant_message=assistant_message,
            completion_token_ids=completion_token_ids,
        )

        # --- Phase 3: update state (lock held briefly) ---
        async with session.lock:
            if session.closing:
                logger.debug("Session %s closed during proxy, skipping state update", session_id)
                return _chat_client_response(result, response, response_intent)

            if session.num_assistant != expected_num_assistant:
                logger.warning(
                    f"Session {session_id} state changed during proxy "
                    f"(expected num_assistant={expected_num_assistant}, "
                    f"got {session.num_assistant}), skipping state update"
                )
                return _chat_client_response(result, response, response_intent)

            stored_request_messages = tito_tokenizer.preserve_server_message_state(
                session.messages,
                request_messages,
            )
            session.update_pretokenized_state(
                stored_request_messages,
                assistant_message,
                prompt_token_ids=prompt_token_ids,
                completion_token_ids=completion_token_ids,
                max_trim_tokens=self.registry.tito_tokenizer.max_trim_tokens,
                turn_args=request_body,
                finish_reason=choice.get("finish_reason") or "",
            )

            record = SessionRecord(
                timestamp=time.time(),
                request_timestamp=request_timestamp,
                method=method,
                path="/v1/chat/completions",
                status_code=result["status_code"],
                request=request_body,
                response=response,
            )
            session.append_record(record)
        # --- lock released ---

        return _chat_client_response(result, response, response_intent)

    def _store_message_media(self, client_args: dict) -> dict:
        return store_message_media(
            client_args,
            token_space=self.config.multimodal_token_space_processing,
            media_dir=self.config.shared_media_dir,
            inline=self.config.inline_media,
        )

    async def _proxy_turn(
        self,
        session,
        *,
        method: str,
        query: str,
        body: bytes,
        headers: dict,
        request_body: dict,
        max_retries: int = _PROXY_TURN_MAX_RETRIES,
    ) -> dict:
        # The session records a turn only after a 200, so a turn lost in transport is safe to retry.
        # With the output store, a failure after connect may leave an unreferenced store object whose
        # ref never arrived, so only pre-dispatch connect failures retry.
        request = ProxyRequest(method=method, query=query)
        retryable = ("connect",) if request_body.get(OUTPUT_STORE_REQUEST_KEY) else ("connect", "other")
        for attempt in range(1, max_retries + 1):
            result = await self.backend.do_proxy(request, "v1/chat/completions", body=body, headers=headers)
            if "transport_error" not in result:
                return result
            if result["transport_error"] not in retryable or session.closing:
                return _mark_no_retry(result)
            if attempt == max_retries:
                logger.info("Max retries (%d) reached, failing... (path=v1/chat/completions)", max_retries)
                return _mark_no_retry(result)
            logger.info("Transport error, retrying... (attempt %d/%d, path=v1/chat/completions)", attempt, max_retries)
            await asyncio.sleep(_PROXY_TURN_RETRY_DELAY)
            if session.closing:
                return _mark_no_retry(result)

    def _with_routing_key(self, headers: dict, session_id: str) -> dict:
        header = self.config.routing_key_header
        return {**headers, header: session_id} if header else headers

    async def proxy(
        self, session_id: str, path: str, *, method: str, query: str, headers: dict, body: bytes
    ) -> Response:
        headers = self._with_routing_key(headers, session_id)
        result = await self.backend.do_proxy(
            ProxyRequest(method=method, query=query), path, body=body, headers=headers
        )
        return proxy_result_to_response(result)


def _add_session_priority(request_body: dict, session) -> None:
    if session.priority is not None:
        # Rollout owns scheduling priority, so session priority intentionally overrides any client-supplied value.
        request_body["priority"] = session.priority
