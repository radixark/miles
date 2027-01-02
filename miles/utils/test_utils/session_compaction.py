"""Compaction rollout of the session verifier: its request texts, and what its samples must train.

The requests come in the order Harbor's Terminus 2 sends them, with shorter texts.
"""

from __future__ import annotations

from miles.utils.types import Sample

SUMMARY_REQUEST_TEXT = (
    "You are about to hand off your work to another agent. Summarize in a few sentences what you were asked "
    "and what you found, without calling a tool."
)
# The agent number tells two compactions with equal summaries apart; the server takes an equal request for a retry.
QUESTIONS_REQUEST_TEXT = (
    "You are agent {agent_number} on this task. This is the previous agent's summary:\n\n{summary}\n\n"
    "Ask two short questions about what the summary leaves out, without calling a tool."
)
ANSWERS_REQUEST_TEXT = (
    "The next agent has questions for you:\n\n{questions}\n\n"
    "Answer each of them in one sentence, without calling a tool."
)
HANDOFF_TEXT = "Here are the answers the other agent provided:\n\n{answers}\n\nContinue the work. {next_question}"


def find_training_problems(samples: list[Sample], generations: list[dict], *, max_trim_tokens: int) -> list[str]:
    """How *samples*, all of one session, fail to train each of the *generations* it kept exactly once.

    A generation that a later turn continues may leave its last *max_trim_tokens* tokens untrained: the next
    turn's template writes them.
    """
    spans_by_node_id = {g["node_id"]: g["completion_span"] for g in generations}
    num_training_samples_by_node_id = dict.fromkeys(spans_by_node_id, 0)
    problems = []
    for sample in samples:
        leaf = sample.metadata["leaf"]
        replaced = [node_id for node_id in leaf["path_node_ids"] if node_id not in spans_by_node_id]
        if replaced:
            problems.append(f"the sample of leaf {leaf['node_id']} keeps replaced generations {replaced}")
            continue
        prompt_len = len(sample.tokens) - sample.response_length
        num_trained_tokens = 0
        for node_id in leaf["path_node_ids"]:
            start, end = spans_by_node_id[node_id]
            loss_mask = sample.loss_mask[start - prompt_len : end - prompt_len]
            num_trained_tokens += sum(loss_mask)
            if not any(loss_mask):
                continue
            num_training_samples_by_node_id[node_id] += 1
            num_required = end - start - (0 if node_id == leaf["node_id"] else max_trim_tokens)
            if sum(loss_mask[:num_required]) < num_required:
                problems.append(
                    f"leaf {leaf['node_id']} trains {sum(loss_mask)}/{end - start} tokens of node {node_id}"
                )
        if num_trained_tokens != sum(sample.loss_mask):
            problems.append(f"leaf {leaf['node_id']} trains tokens outside its generations")
    problems += [
        f"node {node_id} is trained by {num_samples} samples"
        for node_id, num_samples in num_training_samples_by_node_id.items()
        if num_samples != 1
    ]
    return problems
