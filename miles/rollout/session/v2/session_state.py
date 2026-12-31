"""Session state over the trajectory tree: always-branch serving.

This module is the serving policy on top. A request is never rejected for mismatching stored history and never
destroys anything: it attaches at the deepest matching node, its unmatched
suffix becomes the new branch's delta, and whatever is not a clean
extension just grows a sibling or a new root. Whether a branch was a retry
is decided later by the sample_picker, not here.

Concurrency contract: single lock on the whole tree. A commit only appends a new
node under the parent the request attached to, so concurrent generations from
the same spot become sibling nodes instead of a conflict. Forcing additionally
serializes requests to protect the engine's mutable held routes per root.

The tree is the whole state. Serving a request is
``prepare_token_ids_and_request_args`` (``attach_point_for_request``, pure: which
node the request continues; the request args against that node's ``turn_args``;
the prompt rendered under that node) and then ``commit_generation`` under that
node. What ``GET /sessions`` shows as a single chain is
``SessionStateV2.latest()``, the most recently committed generation's path —
derived, never stored.
"""

import asyncio
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from miles.rollout.session.config import SessionServerConfig
from miles.rollout.session.errors import (
    MessageValidationError,
    RoutingReplayForcingRefusedError,
    SessionNotFoundError,
    TokenizationError,
)
from miles.rollout.session.linear_trajectory import (
    SessionRegistry,
    assert_continuation_roles,
    assert_no_server_message_keys,
    assert_pretokenized_prefix,
    close_truncated_checkpoint,
)
from miles.rollout.session.request_args import (
    PreparedChatRequest,
    assert_room_for_reply,
    fit_reply_to_max_seq_len,
    prepare_chat_request,
)
from miles.rollout.session.store_refs import SessionStoreRefs
from miles.rollout.session.token_space import rebuild_placeholder_token_ids
from miles.rollout.session.types import SessionRecord
from miles.rollout.session.v2.tree_trajectory import AttachPoint, CompactionProvenance, SessionTree, TrajectoryNode
from miles.utils.chat_template_utils.message_matcher_hub import SessionMessageMatcher
from miles.utils.chat_template_utils.tito_tokenizer import TITOTokenizer, extract_template_args

logger = logging.getLogger(__name__)


@dataclass
class SessionStateV2:
    """Per-session concurrency container plus the trajectory forest.

    The forest is the whole state; ``latest()`` derives the single chain that
    ``GET /sessions`` serves. A failed first turn commits nothing, so the
    session stays fully retryable.
    """

    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)
    closing: bool = field(default=False, repr=False, compare=False)
    api_key: str | None = field(default=None, repr=False, compare=False)
    store_refs: SessionStoreRefs = field(default_factory=SessionStoreRefs, repr=False, compare=False)
    tree: SessionTree = field(default_factory=SessionTree)
    evaluation: bool = False
    sampling_defaults: dict[str, Any] = field(default_factory=dict)
    sampling_support_replay: bool = False
    extra_key: str | None = None
    priority: int | None = None
    # Each turn's prompt and reply must fit it. None = turns are not fitted.
    max_seq_len: int | None = None
    forcing_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)
    # One mutable engine prefix per root. None means the last write was never confirmed.
    forcing_tips: dict[str, TrajectoryNode | None] = field(default_factory=dict, repr=False, compare=False)
    # Turns whose routing replay forcing was refused or left unforced; /samples yields no sample.
    forcing_refused_turns: int = 0
    # Why a turn showed routing replay forcing is not wired; /samples fails with it too.
    forcing_contract_error: str | None = None

    def reserve_forcing_key(
        self, session_id: str, parent: TrajectoryNode | None, start_len: int
    ) -> tuple[str, Callable[[], None]]:
        """Reserve the parent's held routes until the engine response and tree commit both succeed.

        Returns the key and the callback that restores the prior reservation when a turn is rejected
        before the engine runs it.
        """
        if start_len == 0:
            # A root retry can generate the same tokens with different routes, even on a different worker.
            key = session_id if not self.forcing_tips else uuid.uuid4().hex
        else:
            assert parent is not None
            key = parent.record.request["routed_experts_session_key"]
            tip = self.forcing_tips[key]
            if tip is None or not any(node is parent for node in tip.path_nodes()):
                self.forcing_refused_turns += 1
                raise RoutingReplayForcingRefusedError(
                    f"session {session_id} cannot confirm held routes for generation {parent.seq}"
                )
        had_tip, tip_before = key in self.forcing_tips, self.forcing_tips.get(key)
        self.forcing_tips[key] = None

        def restore_forcing_tip() -> None:
            if had_tip:
                self.forcing_tips[key] = tip_before
            else:
                self.forcing_tips.pop(key, None)

        return key, restore_forcing_tip

    def snapshot(self) -> "SessionStateV2":
        """Capture the committed tree for collection. Caller holds the lock."""
        return replace(self, tree=self.tree.snapshot(), forcing_tips={})

    def latest(self) -> TrajectoryNode | None:
        """The most recently committed generation (always a leaf), or ``None``
        before the first commit. Its root->node path is the single-chain view."""
        return self.tree.nodes[-1] if self.tree.nodes else None


def attach_point_for_request(
    state: SessionStateV2,
    request_messages: list[dict[str, Any]],
    *,
    message_matcher: SessionMessageMatcher | None = None,
) -> AttachPoint:
    """Where *request_messages* attaches: the deepest node whose path is a
    prefix of the request, ``node=None`` for a new root. Pure."""
    attach = state.tree.find_attach_point(request_messages, message_matcher=message_matcher)

    if attach.node is not state.latest():
        logger.debug(
            "Branching: request(%d msgs) attaches at node seq=%s "
            "(matched %d msgs, best overlap %d), tree has %d nodes",
            len(request_messages),
            attach.node.seq if attach.node is not None else "<new root>",
            attach.matched_messages,
            attach.best_overlap,
            len(state.tree.nodes),
        )
    return attach


def prepare_token_ids_and_request_args(
    state: SessionStateV2,
    client_args: dict[str, Any],
    *,
    config: SessionServerConfig,
    tito_tokenizer: TITOTokenizer,
    message_matcher: SessionMessageMatcher | None = None,
) -> tuple[PreparedChatRequest, TrajectoryNode | None]:
    """Return the prepared request with `body["input_ids"]` and its parent for `commit_generation`."""
    request_messages = client_args.get("messages", [])
    parent = attach_point_for_request(state, request_messages, message_matcher=message_matcher).node
    prepared = prepare_chat_request(
        client_args,
        tito_tokenizer,
        config=config,
        turn_args=parent.turn_args if parent is not None else None,
        evaluation=state.evaluation,
        sampling_defaults=state.sampling_defaults,
        sampling_support_replay=state.sampling_support_replay,
    )
    if parent is not None and state.max_seq_len is not None:
        # A parent that fills the limit leaves no room whatever the request appends. Refuse it before the
        # render, where a parent cut at the limit would get the truncated-continuation 409 instead.
        assert_room_for_reply(prompt_len=len(parent.token_ids), max_seq_len=state.max_seq_len)
    prepared.body["input_ids"] = _render_token_ids(
        parent,
        request_messages,
        template_args=prepared.template_args,
        tito_tokenizer=tito_tokenizer,
        allow_truncated_continuation=config.allow_truncated_continuation,
    )
    fit_reply_to_max_seq_len(prepared.body, prompt_len=len(prepared.body["input_ids"]), max_seq_len=state.max_seq_len)
    return prepared, parent


def _render_token_ids(
    parent: TrajectoryNode | None,
    request_messages: list[dict[str, Any]],
    *,
    template_args: dict[str, Any],
    tito_tokenizer: TITOTokenizer,
    allow_truncated_continuation: bool,
) -> list[int]:
    """Build prompt token IDs for a request extending `parent`.

    Use `template_args` for newly rendered tokens.

    - No parent (new root): render the whole request from scratch.
    - Otherwise: reuse the parent's token snapshot as-is and tokenize only
      the new suffix on top — the shared prefix is never re-rendered. A parent
      cut by ``finish_reason='length'`` is closed first; the closer heads the
      new prompt and the stored snapshot keeps only sampled tokens.
    """
    if parent is None:
        assert_no_server_message_keys(request_messages, tito_tokenizer)
        return tito_tokenizer.apply_chat_template(
            request_messages,
            add_generation_prompt=True,
            tokenize=True,
            template_args=template_args,
        )

    stored = parent.path_messages()
    _validate_suffix_roles(request_messages[len(stored) :], tito_tokenizer)
    assert_no_server_message_keys(request_messages[len(stored) :], tito_tokenizer)
    effective_messages = stored + request_messages[len(stored) :]
    assert_continuation_roles(
        effective_messages, appended_from=len(stored), fixed_template=tito_tokenizer.FIXED_TEMPLATE
    )
    pretokenized_token_ids = parent.token_ids
    if parent.truncated:
        pretokenized_token_ids = close_truncated_checkpoint(
            parent.token_ids,
            completion_start=parent.completion_span[0],
            tito_tokenizer=tito_tokenizer,
            allowed=allow_truncated_continuation,
        )
    return tito_tokenizer.merge_tokens(
        old_messages=stored,
        new_messages=effective_messages,
        pretokenized_token_ids=pretokenized_token_ids,
        template_args=template_args,
    )


def _validate_suffix_roles(
    suffix: list[dict[str, Any]],
    tito_tokenizer: TITOTokenizer,
) -> None:
    allowed = set(tito_tokenizer.allowed_append_roles)
    for message in suffix:
        role = message.get("role")
        if role not in allowed:
            raise MessageValidationError(
                f"appended message role={role!r} not allowed "
                f"(allowed={sorted(set(tito_tokenizer.allowed_append_roles))}); "
                "the selected TITO fixed template does not support appending this role"
            )


def commit_generation(
    state: SessionStateV2,
    *,
    parent: TrajectoryNode | None,
    request_messages: list[dict[str, Any]],
    assistant_message: dict[str, Any],
    prompt_token_ids: list[int],
    completion_token_ids: list[int],
    max_trim_tokens: int,
    record: SessionRecord,
    response_id: str,
    finish_reason: str,
    turn_args: dict[str, Any] | None = None,
    compaction: CompactionProvenance | None = None,
) -> TrajectoryNode:
    """Validate and append one generation under *parent* (the request's attach
    node). Prefix validation is byte-identical to the pre-tree checkpoint check.
    ``turn_args`` is the full resolved request for this generation."""
    all_token_ids = prompt_token_ids + completion_token_ids
    assert_pretokenized_prefix(
        parent.token_ids if parent is not None else [],
        all_token_ids,
        max_trim_tokens=max_trim_tokens,
        request_messages=request_messages,
        assistant_message=assistant_message,
    )

    parent_messages = parent.path_messages() if parent is not None else []
    delta = list(request_messages[len(parent_messages) :]) + [assistant_message]
    node = state.tree.create_node(
        parent,
        delta_messages=delta,
        token_ids=all_token_ids,
        completion_span=(len(prompt_token_ids), len(all_token_ids)),
        committed_at=record.timestamp,
        response_id=response_id,
        record=record,
        finish_reason=finish_reason,
        turn_args=turn_args,
        compaction=compaction,
    )
    return node


class SessionRegistryV2(SessionRegistry):
    """Session ID -> session state mapping with shared tokenizer resources.

    The v1 registry shell (CRUD + tokenizer resources) with the session type
    swapped to ``SessionStateV2``; all session mutations go through the
    module-level serving functions, called by the route handler under
    ``SessionStateV2.lock``.
    """

    sessions: dict[str, SessionStateV2]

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
        session_id = uuid.uuid4().hex
        self.sessions[session_id] = SessionStateV2(
            api_key=api_key,
            evaluation=evaluation,
            sampling_defaults=dict(sampling_defaults or {}),
            sampling_support_replay=sampling_support_replay,
            extra_key=extra_key,
            priority=priority,
            max_seq_len=max_seq_len,
        )
        return session_id

    def remove_session(self, session_id: str) -> None:
        session = self.sessions.pop(session_id, None)
        if session is None:
            raise SessionNotFoundError(f"session not found: session_id={session_id}")
        session.forcing_tips.clear()

    def compute_mismatch(self, leaf: TrajectoryNode) -> list[dict] | None:
        """Compare *leaf*'s accumulated token IDs against canonical chat template
        output for its path using its recorded renderer fields. Read-only."""
        if not leaf.token_ids:
            return None
        try:
            # Mismatch checks have no request args to resolve. Re-render from
            # the renderer fields in the full request recorded for this turn.
            expected_ids = self.tito_tokenizer.apply_chat_template(
                leaf.path_messages(),
                add_generation_prompt=False,
                tokenize=True,
                template_args=extract_template_args(leaf.turn_args),
            )
            token_ids = rebuild_placeholder_token_ids(leaf.token_ids, [node.record for node in leaf.path_nodes()])
            completion_len = leaf.completion_span[1] - leaf.completion_span[0]
            token_ids = self._comparable_token_ids(
                token_ids, truncated=leaf.truncated, completion_start=len(token_ids) - completion_len
            )
            mismatches = self.comparator.compare_sequences(expected_ids, token_ids)
            return [m.to_dict() for m in mismatches]
        except Exception as e:
            raise TokenizationError(f"failed to compute tito_session_mismatch: {e}") from e

    def compute_session_mismatch(self, state: SessionStateV2) -> list[dict] | None:
        """``compute_mismatch`` over the latest committed generation's path."""
        node = state.latest()
        if node is None:
            return None
        return self.compute_mismatch(node)
