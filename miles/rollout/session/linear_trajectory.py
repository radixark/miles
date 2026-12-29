import asyncio
import logging
import uuid
from dataclasses import dataclass, field, replace
from typing import Any

from miles.rollout.session.auth import tokens_match
from miles.rollout.session.config import SessionServerConfig
from miles.rollout.session.errors import (
    MessageValidationError,
    SessionNotFoundError,
    TokenizationError,
    TruncatedGenerationError,
)
from miles.rollout.session.request_args import PreparedChatRequest, prepare_chat_request
from miles.rollout.session.store_refs import SessionStoreRefs
from miles.rollout.session.token_space import rebuild_placeholder_token_ids
from miles.rollout.session.types import SessionRecord
from miles.utils.chat_template_utils.message_matcher_hub import (
    SessionMessageMatcher,
    assert_messages_append_only_with_allowed_role,
    strict_message_matches,
)
from miles.utils.chat_template_utils.tito_tokenizer import FixedTemplate, TITOTokenizer, extract_template_args

logger = logging.getLogger(__name__)


# TODO: hardcoded to 1 for now; if multi-step rollback is actually needed,
#  raise this limit or make it configurable and remove the restriction.
MAX_ASSISTANT_ROLLBACK_STEPS = 1


def assert_pretokenized_prefix(
    prev: list[int],
    all_token_ids: list[int],
    *,
    max_trim_tokens: int,
    request_messages: list[dict[str, Any]],
    assistant_message: dict[str, Any],
) -> None:
    """Stored token_ids must be a prefix of the new checkpoint, tolerating up
    to *max_trim_tokens* trailing differences. Pure token-level check, shared
    verbatim by the v1 checkpoint update and the v2 commit."""
    if not prev:
        return
    check_len = len(prev) - max_trim_tokens
    if check_len > 0 and all_token_ids[:check_len] != prev[:check_len]:
        first_mismatch = next(
            (i for i, (a, b) in enumerate(zip(all_token_ids[:check_len], prev[:check_len], strict=True)) if a != b),
            min(len(all_token_ids), check_len),
        )
        raise TokenizationError(
            f"pretokenized prefix mismatch: "
            f"stored {len(prev)} tokens (checking first {check_len}, "
            f"allowing {max_trim_tokens} trailing) are not a prefix of "
            f"prompt_token_ids + completion_token_ids "
            f"({len(all_token_ids)} tokens), "
            f"first mismatch at index {first_mismatch}, "
            f"matched {first_mismatch}/{check_len} prefix tokens\n"
            f"request_messages={request_messages}\n"
            f"assistant_message={assistant_message}"
        )


def assert_continuation_roles(
    messages: list[dict[str, Any]], *, appended_from: int, fixed_template: FixedTemplate
) -> None:
    """Refuse an appended message that may not directly follow its assistant.

    Each message in ``messages[appended_from:]`` that directly follows an
    assistant must take a role in ``fixed_template.roles_after`` that assistant,
    decided by whether it carries ``tool_calls``. Checked before rendering, so
    a refusal is a 400 and leaves session state unchanged. Shared verbatim by
    the v1 render and the v2 render.
    """
    for index in range(max(appended_from, 1), len(messages)):
        previous = messages[index - 1]
        if previous.get("role") != "assistant":
            continue
        role = messages[index].get("role")
        allowed = fixed_template.roles_after(previous)
        if role not in allowed:
            calls = "with" if previous.get("tool_calls") else "without"
            raise MessageValidationError(
                f"appended message at index {index} has role={role!r} after an assistant {calls} tool_calls; "
                f"the selected TITO family accepts only {sorted(allowed)} there"
            )


def assert_no_server_message_keys(messages: list[dict[str, Any]], tito_tokenizer: TITOTokenizer) -> None:
    """Refuse a client message that carries a key only the server writes (``SERVER_MESSAGE_KEYS``).

    The fixed template renders those keys as stored, so a client-supplied one
    would put text into the prompt that the message's own fields do not show.
    *messages* are the ones the request adds; a replayed stored message gets
    its keys from the store. Shared verbatim by the v1 render and the v2 render.
    """
    for index, message in enumerate(messages):
        forged = sorted(key for key in tito_tokenizer.SERVER_MESSAGE_KEYS if key in message)
        if forged:
            raise MessageValidationError(
                f"new message {index} (role={message.get('role')!r}) carries server-only keys {forged}; "
                "the session server writes them and a request must not"
            )


def close_truncated_checkpoint(
    token_ids: list[int], *, completion_start: int, tito_tokenizer: TITOTokenizer, allowed: bool
) -> list[int]:
    """*token_ids* followed by the tokens that close its last turn, cut by ``finish_reason='length'``.

    The closer becomes the head of the next prompt, so the next turn sees closed
    reasoning and tool-call structures; the stored checkpoint keeps only its
    sampled tokens. *allowed* is the run's resolved ``--allow-truncated-continuation``;
    when it is off the continuation is a 409 and leaves session state unchanged.
    Shared verbatim by the v1 render and the v2 render.
    """
    if not allowed:
        if tito_tokenizer.FIXED_TEMPLATE.truncation_closer is None:
            reason = f"{type(tito_tokenizer).__name__} cannot close a turn cut by finish_reason='length'"
        else:
            reason = "rejected by --no-allow-truncated-continuation"
        raise TruncatedGenerationError(
            f"truncated generation cannot be extended: {reason}; branch before the cut instead"
        )
    return token_ids + tito_tokenizer.close_truncated_turn(token_ids, completion_start)


@dataclass
class LinearTrajectory:
    """State for a linear trajectory.

    Tracks the full message history and accumulated token IDs for one session.

    Session-generated assistant responses create checkpoints; client-injected assistant messages remain prompt history.

    Rollback uses ``generated_checkpoint_message_ends`` instead of inferring checkpoints from message roles.

    The typical message sequence is: [system?, user, assistant, tool, assistant, tool, …],
    but the agent may retry from an earlier point (e.g. re-running a tool call),
    in which case the session is rolled back at most one assistant step.

    ``turn_args_history`` stores each successful generation's full resolved request
    by reference: every turn builds a fresh request and nothing mutates it once
    the turn is committed, so no per-turn copy of its ``input_ids`` and ``messages``.
    Rollback slices it with the token checkpoints. Model rules decide which of
    these fields a continuation inherits or must keep unchanged.

    ``completion_starts`` and ``finish_reasons`` record where each checkpoint's
    sampled tokens start and why sampling stopped; a continuation closes a
    checkpoint cut by ``finish_reason='length'`` before appending to it.

    ``prepare_token_ids_and_request_args`` resolves arguments and renders from
    the selected checkpoint before applying rollback.

    Concurrency contract: all mutating methods must be called under ``self.lock``.
    """

    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)
    closing: bool = field(default=False, repr=False, compare=False)
    api_key: str | None = field(default=None, repr=False, compare=False)
    store_refs: SessionStoreRefs = field(default_factory=SessionStoreRefs, repr=False, compare=False)
    messages: list[dict[str, Any]] = field(default_factory=list)
    records: list[SessionRecord] = field(default_factory=list)
    trajectory_token_ids: list[list[int]] = field(default_factory=list)
    generated_checkpoint_message_ends: list[int] = field(default_factory=list)
    num_assistant: int = 0
    turn_args_history: list[dict[str, Any]] = field(default_factory=list)
    completion_starts: list[int] = field(default_factory=list)
    finish_reasons: list[str] = field(default_factory=list)
    evaluation: bool = False
    sampling_defaults: dict[str, Any] = field(default_factory=dict)
    sampling_support_replay: bool = False
    priority: int | None = None
    forcing_refused_turns: int = 0
    # Why a turn showed routing replay forcing is not wired; /samples fails with it too.
    forcing_contract_error: str | None = None

    def snapshot(self) -> "LinearTrajectory":
        """Copy the mutable containers, sharing committed payloads read-only. Caller holds the lock."""
        return replace(
            self,
            messages=list(self.messages),
            records=list(self.records),
            trajectory_token_ids=list(self.trajectory_token_ids),
            generated_checkpoint_message_ends=list(self.generated_checkpoint_message_ends),
            turn_args_history=list(self.turn_args_history),
            completion_starts=list(self.completion_starts),
            finish_reasons=list(self.finish_reasons),
        )

    def clear(self) -> None:
        """Drop retained trajectory payloads when the session is removed."""
        self.messages.clear()
        self.records.clear()
        self.trajectory_token_ids.clear()
        self.generated_checkpoint_message_ends.clear()
        self.turn_args_history.clear()
        self.completion_starts.clear()
        self.finish_reasons.clear()

    @property
    def turn_args(self) -> dict[str, Any]:
        """The full resolved request at the current tip; empty before the first checkpoint."""
        return self.turn_args_history[-1] if self.turn_args_history else {}

    @property
    def token_ids(self) -> list[int]:
        """Current token IDs — the latest assistant checkpoint."""
        return self.trajectory_token_ids[-1] if self.trajectory_token_ids else []

    def append_record(self, record: SessionRecord) -> None:
        self.records.append(record)

    def prepare_token_ids_and_request_args(
        self,
        client_args: dict[str, Any],
        *,
        config: SessionServerConfig,
        tito_tokenizer: TITOTokenizer,
        message_matcher: SessionMessageMatcher | None = None,
    ) -> PreparedChatRequest:
        """Return the prepared request with prompt token IDs in `body["input_ids"]`.

        In order: select the checkpoint *client_args*'s messages continue
        (``_find_rollback_checkpoint``); decide the request args
        (``request_args.prepare_chat_request``, which may raise a 400); render
        the prompt with those template args; then roll back to the checkpoint
        (``_rollback_to_checkpoint``). The args come before the render because
        they change the token ids. Both steps precede rollback so a validation
        or rendering error leaves session state unchanged.

        The caller must hold `self.lock`.
        """
        matcher = message_matcher if message_matcher is not None else strict_message_matches
        request_messages = client_args.get("messages", [])
        checkpoint_index = self._find_rollback_checkpoint(request_messages, matcher)
        turn_args = self.turn_args_history[checkpoint_index] if checkpoint_index >= 0 else None
        prepared = prepare_chat_request(
            client_args,
            tito_tokenizer,
            config=config,
            turn_args=turn_args,
            evaluation=self.evaluation,
            sampling_defaults=self.sampling_defaults,
            sampling_support_replay=self.sampling_support_replay,
        )
        prepared.body["input_ids"] = self._render_token_ids(
            request_messages,
            checkpoint_index=checkpoint_index,
            template_args=prepared.template_args,
            tito_tokenizer=tito_tokenizer,
            allow_truncated_continuation=config.allow_truncated_continuation,
            message_matcher=matcher,
        )
        self._rollback_to_checkpoint(checkpoint_index)
        return prepared

    def _render_token_ids(
        self,
        request_messages: list[dict[str, Any]],
        *,
        checkpoint_index: int,
        template_args: dict[str, Any],
        tito_tokenizer: TITOTokenizer,
        allow_truncated_continuation: bool,
        message_matcher: SessionMessageMatcher | None = None,
    ) -> list[int]:
        """Build prompt token IDs while reusing the selected checkpoint's token prefix.

        Use `template_args` for newly rendered tokens, without modifying session state.

        Validates that *request_messages* extends the selected checkpoint's history
        under *message_matcher* (defaults to the strict matcher) and reuses its stored
        token_ids as the pretokenized prefix; a checkpoint cut by
        ``finish_reason='length'`` is closed first. When no stored checkpoint is selected
        to build on — the first turn, or a retry of the first turn that selects
        the empty checkpoint — renders *request_messages* from scratch via
        the chat template instead.

        Must be called under ``self.lock``.
        """
        matcher = message_matcher if message_matcher is not None else strict_message_matches

        token_ids = self.trajectory_token_ids[checkpoint_index] if checkpoint_index >= 0 else []
        if not token_ids:
            assert_no_server_message_keys(request_messages, tito_tokenizer)
            return tito_tokenizer.apply_chat_template(
                request_messages,
                add_generation_prompt=True,
                tokenize=True,
                template_args=template_args,
            )

        message_end = self.generated_checkpoint_message_ends[checkpoint_index]
        stored_messages = self.messages[:message_end]
        # Confirm the selected checkpoint's stored messages are a prefix of request,
        #    and that each appended message role is in tito_tokenizer.allowed_append_roles.
        try:
            assert_messages_append_only_with_allowed_role(
                stored_messages, request_messages, tito_tokenizer.allowed_append_roles, message_matcher=matcher
            )
        except ValueError as e:
            raise MessageValidationError(
                f"{e}; the selected TITO fixed template does not support appending this role"
            ) from e

        assert_no_server_message_keys(request_messages[len(stored_messages) :], tito_tokenizer)
        effective_messages = stored_messages + request_messages[len(stored_messages) :]
        assert_continuation_roles(
            effective_messages, appended_from=len(stored_messages), fixed_template=tito_tokenizer.FIXED_TEMPLATE
        )
        if self.finish_reasons[checkpoint_index] == "length":
            token_ids = close_truncated_checkpoint(
                token_ids,
                completion_start=self.completion_starts[checkpoint_index],
                tito_tokenizer=tito_tokenizer,
                allowed=allow_truncated_continuation,
            )
        return tito_tokenizer.merge_tokens(
            old_messages=stored_messages,
            new_messages=effective_messages,
            pretokenized_token_ids=token_ids,
            template_args=template_args,
        )

    def update_pretokenized_state(
        self,
        request_messages: list[dict[str, Any]],
        assistant_message: dict[str, Any],
        prompt_token_ids: list[int],
        completion_token_ids: list[int],
        max_trim_tokens: int,
        turn_args: dict[str, Any] | None = None,
        finish_reason: str = "stop",
    ) -> None:
        """Store raw token IDs after a successful response.

        Appends ``prompt_token_ids + completion_token_ids`` as a new checkpoint,
        recording the full resolved request in ``turn_args`` and the upstream
        ``finish_reason`` alongside.
        Validates that the previously stored token_ids are a prefix of the new
        checkpoint (tolerating up to ``max_trim_tokens`` trailing differences).
        Must be called under ``self.lock``.
        """
        all_token_ids = prompt_token_ids + completion_token_ids
        assert_pretokenized_prefix(
            self.token_ids,
            all_token_ids,
            max_trim_tokens=max_trim_tokens,
            request_messages=request_messages,
            assistant_message=assistant_message,
        )

        # Commit the same effective history the tokens were built from (stored
        # spellings for the reused prefix, the replay only for the new tail):
        # committing the raw replay would let an accepted-but-reserialized
        # prefix rewrite stored history, so the next canonical replay could
        # no longer match its own session.
        self.messages = self.messages + request_messages[len(self.messages) :] + [assistant_message]
        self.trajectory_token_ids.append(all_token_ids)
        self.turn_args_history.append(turn_args or {})
        self.completion_starts.append(len(prompt_token_ids))
        self.finish_reasons.append(finish_reason)
        self.generated_checkpoint_message_ends.append(len(request_messages) + 1)
        self.num_assistant = len(self.generated_checkpoint_message_ends)

    def _find_rollback_checkpoint(
        self,
        request_messages: list[dict[str, Any]],
        message_matcher: SessionMessageMatcher,
    ) -> int:
        """Find the last generated checkpoint in the matching prefix, without mutation.

        In agentic workflows the agent may retry from an earlier point — for
        example, re-running a tool call with different arguments. When that
        happens the new request shares a common prefix with the stored messages
        but diverges before the end. This method selects the last generated
        assistant checkpoint within the matching prefix, or the empty checkpoint
        when the matching prefix holds no generated checkpoint at all. The caller
        applies rollback only after argument resolution and rendering succeed.

        Only a single-step rollback is allowed (controlled by
        ``MAX_ASSISTANT_ROLLBACK_STEPS``). Discarding exactly one generated
        checkpoint means the agent is retrying from the preceding checkpoint —
        the request shares the stored prefix up to that generated response and
        then continues with whatever the agent chooses (same or different tool
        result, additional messages, etc.). Any request that would need to
        discard more than one generated checkpoint (i.e. jump back across
        multiple turns) is rejected with ``MessageValidationError`` and no
        state is modified.

        Example — agent retries after the first tool call::

            stored:  [sys, user, assistant₁, tool₁, assistant₂]
                      ───────────────────── ▲
                      checkpoint 0 (assistant₁)   checkpoint 1 (assistant₂)

            request: [sys, user, assistant₁, tool₁_different, ...]
                                             ↑ diverges here (index 3)

            match_len = 3  (sys, user, assistant₁ all match)
            Last generated checkpoint in matched prefix → assistant₁ (checkpoint 0)
            discard_count = 2 - 1 = 1  (≤ MAX_ASSISTANT_ROLLBACK_STEPS)

            After preparation succeeds and the caller applies rollback:
              messages           = [sys, user, assistant₁]
              trajectory_token_ids = [checkpoint_0_ids]
              records              = [record_0]
              num_assistant        = 1

        Example — agent retries the very first turn::

            stored:  [user, assistant₁]
            request: [user]
                           ↑ stored continues past the request (index 1)

            match_len = 1  (user matches), no generated checkpoint in the matched prefix
            Rollback target → the empty checkpoint (index -1)
            discard_count = 1 - 0 = 1  (≤ MAX_ASSISTANT_ROLLBACK_STEPS)

            The caller re-renders the prompt from scratch before applying rollback.
            After successful preparation and rollback, the session is empty,
            so turn 1 regenerates like any later turn.

        No rollback is needed when:
        - The stored history is empty (return -1).
        - *request_messages* is a strict extension of stored messages
          (``match_len >= len(stored)``; return the current checkpoint index).
        """
        stored = self.messages
        if not stored or not self.trajectory_token_ids:
            return -1

        match_len = 0
        for i in range(min(len(request_messages), len(stored))):
            if message_matcher(stored[i], request_messages[i]):
                match_len = i + 1
            else:
                break

        if match_len >= len(stored):
            return self.num_assistant - 1

        # Only responses generated by this session create checkpoints.
        # Client-injected assistant messages won't create new checkpoints.
        checkpoint_index = -1
        for i in reversed(range(len(self.generated_checkpoint_message_ends))):
            if self.generated_checkpoint_message_ends[i] <= match_len:
                checkpoint_index = i
                break

        discard_count = self.num_assistant - (checkpoint_index + 1)
        if discard_count > MAX_ASSISTANT_ROLLBACK_STEPS:
            raise MessageValidationError(
                f"rollback failed: discard_count={discard_count} exceeds "
                f"max_assistant_rollback_steps={MAX_ASSISTANT_ROLLBACK_STEPS} "
                f"(stored has {len(stored)} messages, "
                f"request has {len(request_messages)} messages)"
            )

        return checkpoint_index

    def _rollback_to_checkpoint(self, checkpoint_index: int) -> None:
        """Discard history after the selected checkpoint once preparation succeeds."""
        discard_count = self.num_assistant - (checkpoint_index + 1)
        if discard_count == 0:
            return
        # No generated checkpoint in the matched prefix means the agent is retrying the
        # first turn, so roll back to the empty checkpoint and retain no messages.
        rollback_msg_end = self.generated_checkpoint_message_ends[checkpoint_index] if checkpoint_index >= 0 else 0
        logger.info(
            "Rolling back session: stored %d messages / %d checkpoints -> "
            "checkpoint %d (messages[:%d]), discarding %d generated checkpoint(s)",
            len(self.messages),
            self.num_assistant,
            checkpoint_index,
            rollback_msg_end,
            discard_count,
        )

        self.messages = self.messages[:rollback_msg_end]
        self.trajectory_token_ids = self.trajectory_token_ids[: checkpoint_index + 1]
        self.turn_args_history = self.turn_args_history[: checkpoint_index + 1]
        self.completion_starts = self.completion_starts[: checkpoint_index + 1]
        self.finish_reasons = self.finish_reasons[: checkpoint_index + 1]
        self.records = self.records[: checkpoint_index + 1]
        self.generated_checkpoint_message_ends = self.generated_checkpoint_message_ends[: checkpoint_index + 1]
        self.num_assistant = len(self.generated_checkpoint_message_ends)


class SessionRegistry:
    """Session ID -> trajectory mapping with shared tokenizer resources.

    Pure CRUD plus read-only computation (compute_session_mismatch).
    Does NOT mutate session state - all mutations are methods on
    LinearTrajectory; called by the route handler under session.lock.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        tito_tokenizer: TITOTokenizer,
        message_matcher: SessionMessageMatcher | None = None,
    ):
        self.sessions: dict[str, LinearTrajectory] = {}
        self.tokenizer = tokenizer
        self.tito_tokenizer = tito_tokenizer
        self.comparator = tito_tokenizer.create_comparator()
        self.message_matcher: SessionMessageMatcher = (
            message_matcher if message_matcher is not None else strict_message_matches
        )

    def create_session(
        self,
        *,
        evaluation: bool = False,
        sampling_defaults: dict[str, Any] | None = None,
        sampling_support_replay: bool = False,
        extra_key: str | None = None,
        priority: int | None = None,
        max_seq_len: int | None = None,
        api_key: str | None = None,
    ) -> str:
        assert extra_key is None, (
            f"session server v1 does not support the KV cache namespace {extra_key!r}; "
            f"run with --use-session-server v2"
        )
        assert (
            max_seq_len is None
        ), f"session server v1 does not fit turns to max_seq_len={max_seq_len}. Run with --use-session-server v2"
        session_id = uuid.uuid4().hex
        self.sessions[session_id] = LinearTrajectory(
            api_key=api_key,
            evaluation=evaluation,
            sampling_defaults=dict(sampling_defaults or {}),
            sampling_support_replay=sampling_support_replay,
            priority=priority,
        )
        return session_id

    def verify_api_key(self, session_id: str, presented_key: str | None) -> bool:
        session = self.sessions.get(session_id)
        return session is not None and session.api_key is not None and tokens_match(presented_key, session.api_key)

    def get_session(self, session_id: str) -> LinearTrajectory:
        session = self.sessions.get(session_id)
        if session is None:
            raise SessionNotFoundError(f"session not found: session_id={session_id}")
        return session

    def remove_session(self, session_id: str) -> None:
        session = self.sessions.pop(session_id, None)
        if session is None:
            raise SessionNotFoundError(f"session not found: session_id={session_id}")
        session.clear()

    def compute_session_mismatch(self, session: LinearTrajectory) -> list[dict] | None:
        """Compare accumulated token IDs against canonical chat template output.

        Read-only: does not mutate session state.
        """
        if not session.token_ids:
            return None
        try:
            # No new request is available here; use the committed turn's renderer fields.
            expected_ids = self.tito_tokenizer.apply_chat_template(
                session.messages,
                add_generation_prompt=False,
                tokenize=True,
                template_args=extract_template_args(session.turn_args),
            )
            token_ids = rebuild_placeholder_token_ids(session.token_ids, session.records)
            completion_len = len(session.token_ids) - session.completion_starts[-1]
            token_ids = self._comparable_token_ids(
                token_ids,
                truncated=session.finish_reasons[-1] == "length",
                completion_start=len(token_ids) - completion_len,
            )
            mismatches = self.comparator.compare_sequences(expected_ids, token_ids)
            return [m.to_dict() for m in mismatches]
        except Exception as e:
            raise TokenizationError(f"failed to compute tito_session_mismatch: {e}") from e

    def _comparable_token_ids(self, token_ids: list[int], *, truncated: bool, completion_start: int) -> list[int]:
        """The accumulated tokens that the mismatch check compares with the template render.

        The render ends every turn, so a final turn cut by ``finish_reason='length'``
        is compared closed, as a continuation would extend it; its missing end-of-turn
        token is then not reported as a special-token mismatch. A family that
        cannot close the turn compares the cut tokens as they are.
        """
        if truncated and self.tito_tokenizer.FIXED_TEMPLATE.truncation_closer is not None:
            return token_ids + self.tito_tokenizer.close_truncated_turn(token_ids, completion_start)
        return token_ids
