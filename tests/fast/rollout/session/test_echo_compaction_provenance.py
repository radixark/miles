"""Compaction edges survive rewrites without changing the message-prefix forest."""

import json
import pickle

import pytest

from miles.rollout.session.types import SessionRecord
from miles.rollout.session.v2 import tree_trajectory as trajectory


def _append(tree, response_id, parent=None, **kwargs):
    prefix = parent.token_ids if parent else []
    return tree.create_node(
        parent,
        delta_messages=[{"role": "assistant", "content": response_id}],
        token_ids=prefix + [10, 11],
        completion_span=(len(prefix), len(prefix) + 2),
        committed_at=1.0,
        response_id=response_id,
        record=SessionRecord(timestamp=1.0, method="POST", path="/", request={}, response={}, status_code=200),
        finish_reason="stop",
        **kwargs,
    )


def _span(span_id, *sources, generation=1, ranges=None):
    return trajectory.CompactionProvenance(
        compaction_parent_ids=sources,
        compaction_span_id=span_id,
        source_token_ranges=ranges if ranges is not None else ((0, 2),) * len(sources),
        compaction_generation=generation,
    )


def test_default_branches_keep_commit_order_and_prefix_matching():
    tree = trajectory.SessionTree()
    root = _append(tree, "root")
    first = _append(tree, "first", root)
    second = _append(tree, "second", root)
    assert root.children == [1, 2]
    assert tree.leaves() == [first, second]
    assert tree.find_attach_point(second.path_messages()).node is second
    assert tree.snapshot().nodes[1].path_messages() == first.path_messages()
    assert all(node.compaction is None for node in tree.nodes)


@pytest.mark.parametrize("descendant_first", [True, False])
def test_reward_is_owned_by_original_turn_across_rewrites_and_resume(descendant_first):
    tree = trajectory.SessionTree()
    source = _append(tree, "source")
    first = _append(tree, "summary", compaction=_span("s1", "source"))
    second = _append(tree, "rewrite", compaction=_span("s2", "summary", generation=2))
    resumed = _append(tree, "resumed", second)
    tree.verify_compaction_provenance()
    assert first.compaction.compaction_parent_ids == ("source",)
    assert second.compaction.compaction_generation == 2
    assert second.compaction.source_token_ranges == ((0, 2),)
    assert resumed.path_nodes() == [second, resumed]
    assert tree.roots == [source, first, second]
    assert tree.find_attach_point(first.path_messages()).node is first

    order = [source, first, second, resumed]
    if descendant_first:
        order.reverse()
    rewards = [tree.attribute_reward_once(n, source_response_id="source", reward=3.0) for n in order]
    assert rewards == [3.0, 0.0, 0.0, 0.0]
    # A new action after resumption can earn a distinct reward.
    assert tree.attribute_reward_once(resumed, source_response_id="resumed", reward=-1.0) == -1.0


def test_merge_deduplicates_shared_source_and_survives_restart():
    tree = trajectory.SessionTree()
    _append(tree, "a")
    _append(tree, "b")
    left = _append(tree, "left", compaction=_span("l", "a"))
    _append(tree, "right", compaction=_span("r", "a", "b"))
    merged = _append(tree, "merge", compaction=_span("m", "left", "right", generation=2))
    assert tree.attribute_reward_once(left, source_response_id="a", reward=1.0) == 1.0

    restored = pickle.loads(pickle.dumps(tree.snapshot()))
    restored.verify_compaction_provenance()
    copy = restored.nodes[merged.seq]
    assert copy.compaction == merged.compaction
    assert restored.attribute_reward_once(copy, source_response_id="a", reward=1.0) == 0.0
    assert restored.attribute_reward_once(copy, source_response_id="b", reward=2.0) == 2.0
    assert restored.attribute_reward_once(copy, source_response_id="b", reward=2.0) == 0.0
    assert tree.attribute_reward_once(merged, source_response_id="b", reward=2.0) == 2.0


def test_unrelated_or_synthetic_sources_cannot_claim_a_reward():
    tree = trajectory.SessionTree()
    _append(tree, "original")
    unrelated = _append(tree, "unrelated")
    summary = _append(tree, "summary", compaction=_span("s", "original"))
    for node, source in [(unrelated, "original"), (summary, "summary"), (summary, "unknown")]:
        with pytest.raises(ValueError, match="source"):
            tree.attribute_reward_once(node, source_response_id=source, reward=1.0)
    assert tree.attribute_reward_once(summary, source_response_id="original", reward=1.0) == 1.0


@pytest.mark.parametrize(
    "bad_span",
    [
        lambda: _span("s2", "missing"),
        lambda: _span("s2", "new"),
        lambda: _span("s2"),
        lambda: _span("s2", "a", ranges=()),
        lambda: _span("s2", "a", ranges=((-1, 1),)),
        lambda: _span("s2", "a", ranges=((0, 3),)),
        lambda: _span("s2", "a", ranges=((1, 1),)),
        lambda: _span("s2", "summary", generation=1),
        lambda: _span("s1", "a"),
    ],
)
def test_rejects_invalid_lineage_before_mutating_the_forest(bad_span):
    tree = trajectory.SessionTree()
    source = _append(tree, "a")
    _append(tree, "summary", compaction=_span("s1", "a"))
    with pytest.raises(ValueError):
        _append(tree, "new", source, compaction=bad_span())
    assert len(tree.nodes) == 2
    assert not source.children


def test_verifier_detects_corrupt_restored_lineage():
    tree = trajectory.SessionTree()
    _append(tree, "a")
    summary = _append(tree, "summary", compaction=_span("s", "a"))
    summary.compaction = _span("s", "summary")
    with pytest.raises(ValueError, match="parent"):
        tree.verify_compaction_provenance()


def test_commit_and_export_preserve_provenance_only_on_rewritten_nodes():
    from miles.rollout.session.v2.session_state import SessionStateV2, commit_generation
    from miles.rollout.session.v2.utils import tree_metadata

    state = SessionStateV2()
    original = _append(state.tree, "original")
    provenance = _span("s", "original")
    rewritten = commit_generation(
        state,
        parent=None,
        request_messages=[{"role": "user", "content": "summary"}],
        assistant_message={"role": "assistant", "content": "rewritten"},
        prompt_token_ids=[3],
        completion_token_ids=[4],
        max_trim_tokens=0,
        record=original.record,
        response_id="rewritten",
        finish_reason="stop",
        compaction=provenance,
    )
    nodes = json.loads(json.dumps(tree_metadata(state)))["nodes"]
    assert "compaction" not in nodes[0]
    assert trajectory.CompactionProvenance.model_validate(nodes[1]["compaction"]) == provenance
    resumed = _append(state.tree, "resumed", rewritten)
    _append(state.tree, "second", compaction=_span("s2", resumed.response_id, generation=2))
    state.tree.verify_compaction_provenance()
