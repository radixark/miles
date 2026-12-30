import asyncio
import logging
import time
from contextlib import nullcontext
from copy import deepcopy
from functools import partial

import orjson
from starlette.responses import Response

from miles.rollout.session.core import (
    JSON_MEDIA_TYPE,
    SessionCore,
    _add_session_priority,
    _chat_client_response,
    _check_routed_experts_forcing_honored,
    _render_json,
    _samples_response,
    extract_completion,
    proxy_result_to_response,
)
from miles.rollout.session.errors import (
    FORCING_REFUSED_TURNS_KEY,
    OutputStoreContractError,
    RoutingReplayForcingContractError,
    RoutingReplayForcingRefusedError,
    SessionNotFoundError,
    TokenizationError,
)
from miles.rollout.session.request_args import filter_turn_args, parse_chat_request
from miles.rollout.session.samples.codec import COMPUTED_FIELDS_V2, ROLLOUT_SAMPLING_MASK_FIELDS, encode_samples
from miles.rollout.session.token_space import adopt_token_space_prompt, prepare_token_space_request
from miles.rollout.session.types import GetSessionResponse, SessionRecord
from miles.rollout.session.v2.metrics import SESSION_ROLLOUT_METRICS_KEY, build_session_rollout_metrics
from miles.rollout.session.v2.session_state import (
    SessionRegistryV2,
    SessionStateV2,
    commit_generation,
    prepare_token_ids_and_request_args,
)
from miles.rollout.session.v2.utils import build_leaf_material, tree_metadata
from miles.utils.function_registry import load_function
from miles.utils.output_store.plan import StorePlanError

logger = logging.getLogger(__name__)


class SessionCoreV2(SessionCore):
    """``SessionCore`` with tree serving: overrides the session-semantics
    methods (positioning/commit, metadata, samples op), inherits the
    transport shell (health, create/delete, raw proxy)."""

    def __init__(
        self,
        backend,
        registry: SessionRegistryV2,
        config,
        session_server_instance_id=None,
        *,
        use_addition_r3=False,
        output_store=None,
    ):
        super().__init__(
            backend,
            registry,
            config,
            session_server_instance_id,
            use_addition_r3=use_addition_r3,
            output_store=output_store,
        )
        # Import-path only in production: function_registry is process-local.
        self.sample_picker = load_function(config.session_sample_picker_path, sync_required=True)
        self.sample_postprocessor = load_function(config.session_sample_postprocessor_path, sync_required=True)

    def _session_metadata(self, session_id: str, session) -> dict:
        """Mirrors ``core.SessionCore._session_metadata``: token ids come from
        the latest committed generation's path, plus the ``tree`` block."""
        metadata: dict = {}
        try:
            mismatch = self.registry.compute_session_mismatch(session)
        except TokenizationError:
            logger.exception("Failed to compute tito_session_mismatch for session %s", session_id)
            mismatch = None
        if mismatch is not None:
            metadata["tito_session_mismatch"] = mismatch
        latest = session.latest()
        metadata["accumulated_token_ids"] = list(latest.token_ids) if latest is not None else []
        metadata["max_trim_tokens"] = self.registry.tito_tokenizer.max_trim_tokens
        metadata["tree"] = tree_metadata(session)
        metadata["turn_args"] = filter_turn_args(latest.turn_args) if latest is not None else {}
        return metadata

    async def get_session(self, session_id: str) -> Response:
        """Mirrors ``core.SessionCore.get_session``, serving the records along the
        latest committed generation's path."""
        session = self.registry.get_session(session_id)
        metadata = self._session_metadata(session_id, session)
        latest = session.latest()
        records = [node.record for node in latest.path_nodes()] if latest is not None else []
        payload = GetSessionResponse(session_id=session_id, records=records, metadata=metadata)
        return Response(
            content=_render_json(payload.model_dump(mode="json")), status_code=200, media_type=JSON_MEDIA_TYPE
        )

    async def collect_samples(
        self, session_id: str, *, max_seq_len: int | None, agent_metadata: dict | None = None
    ) -> Response:
        """Samples op: assemble one raw sample per leaf, then run the
        pick/post-process hook pipeline and encode the result.

        The worker reads a snapshot, never the live tree. Deterministic
        assembly/hook failures map to 422, a broken output store contract to
        ``OutputStoreContractError``; unknown exceptions propagate.
        """
        session = self.registry.get_session(session_id)
        async with self._forcing_guard(session), session.lock:
            if session.closing:
                raise SessionNotFoundError(f"session not found: session_id={session_id}")
            if session.store_refs.contract_error is not None:
                raise OutputStoreContractError(session.store_refs.contract_error)
            if session.forcing_contract_error is not None:
                raise RoutingReplayForcingContractError(session.forcing_contract_error)
            snapshot = session.snapshot()
        return await asyncio.get_running_loop().run_in_executor(
            self._sample_executor,
            partial(
                self._collect_samples,
                session_id,
                snapshot,
                max_seq_len=max_seq_len,
                agent_metadata=agent_metadata,
            ),
        )

    def _collect_samples(
        self,
        session_id: str,
        session: SessionStateV2,
        *,
        max_seq_len: int | None,
        agent_metadata: dict | None = None,
    ) -> Response:
        try:
            return self._collect_samples_from_snapshot(
                session_id,
                session,
                max_seq_len=max_seq_len,
                agent_metadata=agent_metadata,
            )
        finally:
            session.tree.clear()

    def _collect_samples_from_snapshot(
        self,
        session_id: str,
        session: SessionStateV2,
        *,
        max_seq_len: int | None,
        agent_metadata: dict | None = None,
    ) -> Response:
        metadata = self._session_metadata(session_id, session)
        fields = COMPUTED_FIELDS_V2
        if session.sampling_support_replay:
            fields += ROLLOUT_SAMPLING_MASK_FIELDS
        if agent_metadata is not None:
            metadata["agent"] = agent_metadata
        if session.forcing_refused_turns:
            metadata[FORCING_REFUSED_TURNS_KEY] = session.forcing_refused_turns
            return _samples_response(
                encode_samples([], metadata, empty_reason="routing_replay_forcing_refused", fields=fields)
            )
        if not session.tree.nodes:
            return _samples_response(encode_samples([], metadata, empty_reason="no_records", fields=fields))

        try:
            material = build_leaf_material(
                self.config,
                session,
                self.registry,
                session_id=session_id,
                max_seq_len=max_seq_len,
                use_addition_r3=self.use_addition_r3,
                # The latest generation is always a leaf; its mismatch is already in the session metadata.
                # A copy: hooks may edit the session metadata, which must not reach that leaf's sample.
                computed_mismatch={session.latest().seq: deepcopy(metadata.get("tito_session_mismatch"))},
            )
        except StorePlanError as exc:
            # Not a 422: the rollout raises it again and stops, as it does for one from /generate.
            raise OutputStoreContractError(str(exc)) from exc
        except (AssertionError, ValueError) as exc:
            return Response(content=str(exc).encode(), status_code=422, media_type="text/plain")
        if not material:
            return _samples_response(encode_samples([], metadata, empty_reason="all_truncated", fields=fields))

        # Hook lane: a policy bug is a deterministic 422 carrying the hook's
        # identity, never a masked 500 (server death stays loud).
        try:
            picked = self.sample_picker(material, metadata)
            picked_ids = [id(sample) for sample in picked]
            allowed = {id(sample) for sample in material}
            if any(sample_id not in allowed for sample_id in picked_ids) or len(picked_ids) != len(set(picked_ids)):
                raise ValueError(
                    "pick hook must return a subset of its input samples without duplicates (pure selection)"
                )
            samples = self.sample_postprocessor(picked, metadata)
        except Exception as exc:
            body = (
                f"session sample hook failed (picker={self.config.session_sample_picker_path}, "
                f"postprocessor={self.config.session_sample_postprocessor_path}): {exc}"
            )
            return Response(content=body.encode(), status_code=422, media_type="text/plain")
        if not samples:
            return _samples_response(encode_samples([], metadata, empty_reason="all_truncated", fields=fields))
        # Hooks may inspect or mutate session metadata, so publish the
        # authoritative server-owned value only at the wire boundary.
        metadata[SESSION_ROLLOUT_METRICS_KEY] = build_session_rollout_metrics(session_id, session.tree.nodes)
        response = _samples_response(encode_samples(samples, metadata, fields=fields))
        session.store_refs.hand_over(samples)
        return response

    def _forcing_guard(self, session: SessionStateV2):
        # Only forcing needs to serialize through the RPC. DELETE can still take session.lock.
        return session.forcing_lock if self.config.use_rollout_routing_replay_forcing else nullcontext()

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

        async with self._forcing_guard(session):
            return await self._chat_turn(session_id, session, request_timestamp, client_args, method, query, headers)

    async def _chat_turn(
        self,
        session_id: str,
        session: SessionStateV2,
        request_timestamp: float,
        client_args: dict,
        method: str,
        query: str,
        headers: dict,
    ) -> Response:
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

            prepared, attach_parent = prepare_token_ids_and_request_args(
                session,
                client_args,
                config=self.config,
                tito_tokenizer=self.registry.tito_tokenizer,
                message_matcher=self.registry.message_matcher,
            )
            request_body, tito_tokenizer = prepared.body, self.registry.tito_tokenizer
            response_intent = prepared.response_intent
            request_messages = request_body.get("messages", [])
            logger.debug("Using TITO input_ids: %d tokens", len(request_body["input_ids"]))

            checkpoint_token_ids = attach_parent.token_ids if attach_parent is not None else []
            prepare_token_space_request(
                request_body,
                checkpoint_token_ids=checkpoint_token_ids,
                token_space=self.config.multimodal_token_space_processing,
            )
            self._maybe_request_addition_r3(request_body, checkpoint_token_ids, request_body["input_ids"])
            _add_session_extra_key(request_body, session)
            _add_session_priority(request_body, session)
            restore_forcing_tip = None
            if self.config.use_rollout_routing_replay_forcing and "routed_experts_start_len" in request_body:
                request_body["routed_experts_session_key"], restore_forcing_tip = session.reserve_forcing_key(
                    session_id, attach_parent, request_body["routed_experts_start_len"]
                )

            # orjson: the body carries the whole prompt's input_ids on every turn.
            proxy_body = orjson.dumps(request_body)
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

        # Non-200 (e.g. 400 context too long) passes through unrecorded so the
        # agent can retry or handle the error.
        if result["status_code"] != 200:
            if restore_forcing_tip is not None and _never_generated(result):
                async with session.lock:
                    if not session.closing:
                        restore_forcing_tip()
            return proxy_result_to_response(result)

        try:
            response, choice, assistant_message, completion_token_ids = extract_completion(result)
            if "routed_experts_session_key" in request_body:
                _check_routed_experts_forcing_honored(choice["meta_info"])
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
        adopt_token_space_prompt(request_body, choice)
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

            record = SessionRecord(
                timestamp=time.time(),
                request_timestamp=request_timestamp,
                method=method,
                path="/v1/chat/completions",
                status_code=result["status_code"],
                request=request_body,
                response=response,
            )
            node = commit_generation(
                session,
                parent=attach_parent,
                request_messages=request_messages,
                assistant_message=assistant_message,
                prompt_token_ids=prompt_token_ids,
                completion_token_ids=completion_token_ids,
                max_trim_tokens=tito_tokenizer.max_trim_tokens,
                record=record,
                response_id=response.get("id", ""),
                finish_reason=choice.get("finish_reason") or "",
                turn_args=request_body,
            )
            if "routed_experts_session_key" in request_body:
                session.forcing_tips[request_body["routed_experts_session_key"]] = node
        # --- lock released ---

        return _chat_client_response(result, response, response_intent)


def _never_generated(result: dict) -> bool:
    """A non-timeout 4xx is rejected before scheduling, so held routes in the engine are untouched."""
    status = result["status_code"]
    return "transport_error" not in result and 400 <= status < 500 and status not in (408, 499)


def _add_session_extra_key(request_body: dict, session: SessionStateV2) -> None:
    if session.extra_key is not None:
        request_body["extra_key"] = session.extra_key
