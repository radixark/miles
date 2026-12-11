import logging
from argparse import Namespace
from typing import Any

from miles.rollout.generate_utils.sample_utils import merge_samples
from miles.rollout.session.errors import TokenizationError
from miles.rollout.session.request_args import filter_turn_args
from miles.rollout.session.samples.merge import (
    adopt_session_records,
    compute_samples_from_openai_records,
    merge_samples_with_addition_r3,
    truncate_samples_by_total_tokens,
)
from miles.rollout.session.v2.session_state import SessionRegistryV2, SessionStateV2
from miles.utils.media_refs import media_identity, stored_media_refs
from miles.utils.types import Sample

logger = logging.getLogger(__name__)


def tree_metadata(state: SessionStateV2) -> dict:
    """The structural layer: node and leaf tables, index-aligned with commits.

    ``response_id`` is the branch<->leaf join key — the agent saw the same id
    in each chat response, so the semantic layer can key per-branch data on it.
    """
    nodes = [
        {
            "id": node.seq,
            "parent": node.parent.seq if node.parent is not None else None,
            "seq": node.seq,
            "truncated": node.truncated,
            "committed_at": node.committed_at,
            "completion_span": list(node.completion_span),
            "num_tokens": len(node.token_ids),
            "response_id": node.response_id,
            "turn_args": filter_turn_args(node.turn_args),
        }
        for node in state.tree.nodes
    ]
    leaves = [
        {"node_id": leaf.seq, "path_node_ids": [n.seq for n in leaf.path_nodes()]} for leaf in state.tree.leaves()
    ]
    return {"nodes": nodes, "leaves": leaves}


def build_leaf_material(
    args: Namespace,
    state: SessionStateV2,
    registry: SessionRegistryV2,
    *,
    session_id: str,
    max_seq_len: int | None,
    use_addition_r3: bool = False,
    computed_mismatch: dict[int, list[dict] | None] | None = None,
) -> list[Sample]:
    """Merge each leaf's root-to-leaf node records into one raw sample, in commit order.

    Leaves whose turns all truncate away are dropped. Each sample's metadata
    carries the ``leaf`` descriptor plus the flat TITO bookkeeping keys for
    the downstream pick/post-process hooks (the per-leaf counterpart of the
    session metadata a v1 sample receives whole).

    With ``use_addition_r3``, each record along a path carries only its
    additional R3 rows; the per-leaf assembler materializes the required prefix
    because a path is the linear record chain its offsets were computed on.

    ``computed_mismatch`` maps a leaf's ``seq`` to the ``tito_session_mismatch``
    already computed for its path, so that path is not re-rendered and re-tokenized.
    """
    material: list[Sample] = []
    media_ids_by_node: dict[int, dict[str, list[str]] | None] = {}
    identities: dict[str, str] = {}
    for leaf in state.tree.leaves():
        path = leaf.path_nodes()
        records = [node.record for node in path]
        turns = compute_samples_from_openai_records(
            args,
            records,
            registry.tokenizer,
            accumulated_token_ids=leaf.token_ids,
            max_trim_tokens=registry.tito_tokenizer.max_trim_tokens,
            use_addition_r3=use_addition_r3,
            evaluation=state.evaluation,
        )
        if max_seq_len is not None:
            turns = truncate_samples_by_total_tokens(turns, max_seq_len, registry.tokenizer)
        if not turns:
            continue
        if use_addition_r3:
            sample = merge_samples_with_addition_r3(args, turns, records, registry.tokenizer)
        else:
            sample = merge_samples(turns, registry.tokenizer)
        adopt_session_records(sample, records)
        flat: dict[str, Any] = {
            "accumulated_token_ids": list(leaf.token_ids),
            "turn_args": filter_turn_args(leaf.turn_args),
            "leaf": {
                "node_id": leaf.seq,
                "parent": leaf.parent.seq if leaf.parent is not None else None,
                "path_node_ids": [n.seq for n in path],
                "response_id": leaf.response_id,
            },
        }
        prompt_media_ids = {str(node.seq): _prompt_media_ids(node, media_ids_by_node, identities) for node in path}
        if any(prompt_media_ids.values()):
            flat["prompt_media_ids"] = prompt_media_ids
        if computed_mismatch is not None and leaf.seq in computed_mismatch:
            mismatch = computed_mismatch[leaf.seq]
        else:
            try:
                mismatch = registry.compute_mismatch(leaf)
            except TokenizationError:
                logger.exception("Failed to compute tito_session_mismatch for session %s", session_id)
                mismatch = None
        if mismatch is not None:
            flat["tito_session_mismatch"] = mismatch
        sample.metadata = {**(sample.metadata or {}), **flat}
        material.append(sample)
    return material


def _prompt_media_ids(node, by_node: dict, identities: dict[str, str]) -> dict[str, list[str]] | None:
    """The node's prompt media as identities, so an inline image's data URL is neither kept nor hashed twice."""
    if node.seq not in by_node:
        refs = stored_media_refs(node.record.request.get("messages") or []) or {}
        by_node[node.seq] = {
            key: [identities.get(ref) or identities.setdefault(ref, media_identity(ref)) for ref in values]
            for key, values in refs.items()
        } or None
    return by_node[node.seq]
