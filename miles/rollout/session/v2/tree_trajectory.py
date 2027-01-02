"""Session-as-forest data model: trajectory nodes and attach-point search.

The forest is append-only and ``seq`` (commit order) is the only ordering
key. Everything here is synchronous pure data — serving policy,
concurrency, and tokenization live one layer up in ``session_state``.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any

from miles.rollout.session.types import SessionRecord
from miles.utils.chat_template_utils.message_matcher_hub import SessionMessageMatcher, strict_message_matches
from miles.utils.pydantic_utils import FrozenStrictBaseModel

MAX_NODES = 1024


class CompactionProvenance(FrozenStrictBaseModel):
    """Source-indexed ECHO-style memory (arXiv:2606.31650).

    Each parent is an earlier response ID in this session, paired with a
    half-open interval in that response's token snapshot. These edges may
    cross roots after a rewrite. They never participate in prefix matching.
    """

    compaction_parent_ids: tuple[str, ...]
    compaction_span_id: str
    source_token_ranges: tuple[tuple[int, int], ...]
    compaction_generation: int


@dataclass
class TrajectoryNode:
    """End of one model generation (SessionRecord is 1:1 with the node)."""

    delta_messages: list[dict[str, Any]]
    token_ids: list[int]  # full root->node snapshot
    completion_span: tuple[int, int]  # this node's sampled completion within token_ids
    seq: int  # per-session logical commit order — THE ordering key
    committed_at: float  # wall clock, decoration only (NTP-unsafe; never order by this)
    response_id: str  # upstream response id: the agent-branch <-> leaf join key
    record: SessionRecord
    finish_reason: str
    # Full resolved request for this generation, held by reference: read-only once committed.
    turn_args: dict[str, Any] = field(default_factory=dict)
    parent: "TrajectoryNode | None" = None
    # seqs, not nodes: a parent <-> child reference cycle would keep a deleted session until cyclic GC.
    children: list[int] = field(default_factory=list, repr=False)
    compaction: CompactionProvenance | None = field(default=None, repr=False)

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    def path_nodes(self) -> list["TrajectoryNode"]:
        nodes: list[TrajectoryNode] = []
        node: TrajectoryNode | None = self
        while node is not None:
            nodes.append(node)
            node = node.parent
        nodes.reverse()
        return nodes

    def path_messages(self) -> list[dict[str, Any]]:
        return [message for node in self.path_nodes() for message in node.delta_messages]


@dataclass(frozen=True)
class AttachPoint:
    """Result of matching a request against the tree."""

    node: "TrajectoryNode | None"  # None = new root
    matched_messages: int  # request messages consumed by the attach node's path
    best_overlap: int  # diagnostics only: deepest overlap seen, incl. partial deltas


def _provenance_index(nodes: Iterable[TrajectoryNode]) -> dict[str, TrajectoryNode]:
    """Validate in commit order. Backward-only edges rule out dangling references and cycles."""
    by_id: dict[str, TrajectoryNode] = {}
    generations: dict[str, int] = {}
    spans: set[str] = set()
    for node in nodes:
        if not node.response_id or node.response_id in by_id:
            raise ValueError("Compaction requires unique, nonempty response IDs")
        generation = 0
        if node.parent is not None:
            if by_id.get(node.parent.response_id) is not node.parent:
                raise ValueError("Trajectory parent must be an earlier node in this session")
            generation = generations[node.parent.response_id]

        provenance = node.compaction
        if provenance is not None:
            parents = provenance.compaction_parent_ids
            ranges = provenance.source_token_ranges
            if not provenance.compaction_span_id or provenance.compaction_span_id in spans:
                raise ValueError("Compaction span IDs must be nonempty and unique")
            if not parents or len(parents) != len(ranges):
                raise ValueError("Expected one source token range per compaction parent")
            for parent_id, (start, end) in zip(parents, ranges, strict=True):
                if parent_id not in by_id:
                    raise ValueError(f"Unknown or forward compaction parent: {parent_id}")
                if not 0 <= start < end <= len(by_id[parent_id].token_ids):
                    raise ValueError(f"Invalid source token range for {parent_id}")
                generation = max(generation, generations[parent_id])
            generation += 1
            if provenance.compaction_generation != generation:
                raise ValueError(f"Expected compaction generation {generation}")
            spans.add(provenance.compaction_span_id)

        by_id[node.response_id] = node
        generations[node.response_id] = generation
    return by_id


class SessionTree:
    """Forest of trajectory nodes plus the append-only commit surface."""

    def __init__(self) -> None:
        self.roots: list[TrajectoryNode] = []
        self.nodes: list[TrajectoryNode] = []  # creation (seq) order
        self._rewarded_sources: set[str] | None = None

    def leaves(self) -> list[TrajectoryNode]:
        return [node for node in self.nodes if not node.children]

    def snapshot(self) -> "SessionTree":
        """Copy the tree structure without copying committed messages, tokens or records."""
        tree = SessionTree()
        if self._rewarded_sources is not None:
            tree._rewarded_sources = self._rewarded_sources.copy()
        for node in self.nodes:
            parent = tree.nodes[node.parent.seq] if node.parent is not None else None
            copied = replace(node, parent=parent, children=list(node.children))
            tree.nodes.append(copied)
            if parent is None:
                tree.roots.append(copied)
        return tree

    def create_node(
        self,
        parent: TrajectoryNode | None,
        *,
        delta_messages: list[dict[str, Any]],
        token_ids: list[int],
        completion_span: tuple[int, int],
        committed_at: float,
        response_id: str,
        record: SessionRecord,
        finish_reason: str,
        turn_args: dict[str, Any] | None = None,
        compaction: CompactionProvenance | None = None,
    ) -> TrajectoryNode:
        if len(self.nodes) >= MAX_NODES:
            raise ValueError(
                f"node cap reached ({MAX_NODES}): the session cannot branch or extend "
                f"further — this almost always means the harness is not replaying "
                f"history verbatim"
            )
        node = TrajectoryNode(
            delta_messages=list(delta_messages),
            token_ids=list(token_ids),
            completion_span=completion_span,
            seq=len(self.nodes),
            committed_at=committed_at,
            response_id=response_id,
            record=record,
            finish_reason=finish_reason,
            turn_args=turn_args or {},
            parent=parent,
            compaction=compaction,
        )
        if compaction is not None or self._rewarded_sources is not None:
            # Validate before linking the node, so a bad rewrite is atomic.
            _provenance_index([*self.nodes, node])
            if self._rewarded_sources is None:
                self._rewarded_sources = set()
        self.nodes.append(node)
        if parent is None:
            self.roots.append(node)
        else:
            parent.children.append(node.seq)
        return node

    def verify_compaction_provenance(self) -> None:
        """Reject inconsistent lineage or reward ownership after restoring a tree."""
        by_id = _provenance_index(self.nodes)
        for source in self._rewarded_sources or ():
            if source not in by_id or by_id[source].compaction is not None:
                raise ValueError(f"Invalid reward source: {source}")

    def attribute_reward_once(self, node: TrajectoryNode, *, source_response_id: str, reward: float) -> float:
        """Pay one original turn once per session, even through merged or resumed branches.

        The caller supplies the original response ID for each reward. A summary
        cannot mint another reward for the same evidence. Call under the session
        lock, as for node creation. Snapshots retain their own copy of paid IDs.
        """
        by_id = _provenance_index(self.nodes)
        if by_id.get(node.response_id) is not node:
            raise ValueError("Reward recipient must belong to this session")
        stack = [node]
        seen: set[str] = set()
        while stack:
            current = stack.pop()
            if current.response_id in seen:
                continue
            seen.add(current.response_id)
            if current.response_id == source_response_id and current.compaction is None:
                if self._rewarded_sources is None:
                    self._rewarded_sources = set()
                if source_response_id in self._rewarded_sources:
                    return 0.0
                self._rewarded_sources.add(source_response_id)
                return reward
            if current.parent is not None:
                stack.append(current.parent)
            if current.compaction is not None:
                stack.extend(by_id[parent_id] for parent_id in current.compaction.compaction_parent_ids)
        raise ValueError(f"Reward source {source_response_id} is not an original turn in this lineage")

    def find_attach_point(
        self,
        request_messages: list[dict[str, Any]],
        *,
        message_matcher: SessionMessageMatcher | None = None,
    ) -> AttachPoint:
        """Deepest node whose full path messages are a prefix of the request.

        Message equivalence is decided by *message_matcher* (defaults to the
        strict matcher).  A node is only entered after its parent's delta is
        fully consumed; ties on depth (twins whose deltas both match) go to
        the latest ``seq``.  Pure judgment — never mutates the forest.
        """
        matcher = message_matcher if message_matcher is not None else strict_message_matches
        best: TrajectoryNode | None = None
        best_matched = -1
        best_overlap = 0

        stack = [(root, 0) for root in reversed(self.roots)]
        while stack:
            node, offset = stack.pop()
            delta = node.delta_messages
            i = 0
            while (
                i < len(delta)
                and offset + i < len(request_messages)
                and matcher(delta[i], request_messages[offset + i])
            ):
                i += 1
            best_overlap = max(best_overlap, offset + i)
            if i < len(delta):
                continue  # partial delta: this node (and its subtree) is not a candidate
            matched = offset + len(delta)
            if matched > best_matched or (matched == best_matched and best is not None and node.seq > best.seq):
                best, best_matched = node, matched
            stack.extend((self.nodes[seq], matched) for seq in reversed(node.children))

        if best is None:
            return AttachPoint(node=None, matched_messages=0, best_overlap=best_overlap)
        return AttachPoint(node=best, matched_messages=best_matched, best_overlap=best_overlap)
