"""The verifier's compaction rollout against a real v2 session server and a scripted engine."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from tests.session_parity_utils import V2, _serve_session

from miles.rollout.base_types import GenerateFnInput
from miles.rollout.session.v2.postprocessor_hub.default_postprocess import default_postprocess
from miles.rollout.session.v2.tree_trajectory import AttachPoint, SessionTree
from miles.utils import http_utils
from miles.utils.function_registry import function_registry
from miles.utils.test_utils import session_verify_agent
from miles.utils.test_utils.mock_sglang_server import MockSGLangServer, ProcessResult, with_mock_server
from miles.utils.test_utils.session_compaction import (
    ANSWERS_REQUEST_TEXT,
    QUESTIONS_REQUEST_TEXT,
    SUMMARY_REQUEST_TEXT,
    find_training_problems,
)
from miles.utils.test_utils.session_verify_agent import (
    INITIAL_USER_PROMPT,
    MOCK_TOOL_RESULTS,
    SESSION_VERIFY_KIND_KEY,
    UNFINISHED_KEY,
    USER_FOLLOWUP_TEXTS,
    SessionVerifyKind,
)
from miles.utils.types import Sample

_MODEL = "Qwen/Qwen3-0.6B"
_TOOL_CALL = '<tool_call>\n{"name": "get_weather", "arguments": {"location": "Beijing"}}\n</tool_call>'
_THINKING = "<think>\nLet me see.\n</think>\n\n"
_STOP_TOKEN = "<|im_end|>"
_PICKER_PATH = "miles.rollout.session.v2.picker_hub.drop_same_prompt_retries"
_POSTPROCESSOR_PATH = "miles.rollout.session.v2.postprocessor_hub.default_postprocess"
# The reply to a prompt is keyed on the marker that appears last in it.
_REPLIES_BY_MARKER = {
    **dict.fromkeys((INITIAL_USER_PROMPT, *USER_FOLLOWUP_TEXTS), _TOOL_CALL),
    **dict.fromkeys(MOCK_TOOL_RESULTS, "It is mild there."),
    SUMMARY_REQUEST_TEXT: "I looked up the weather.",
    QUESTIONS_REQUEST_TEXT.rpartition("{summary}")[2]: "Which unit was used?",
    ANSWERS_REQUEST_TEXT.rpartition("{questions}")[2]: "Celsius.",
}


def _parse_reply_like_sglang(server: MockSGLangServer, payload: dict) -> dict:
    """The mock engine parses neither reasoning nor the stop token out of the text."""
    response = _original_chat_completions_response(server, payload)
    message = response["choices"][0]["message"]
    message["content"] = (message["content"] or "").removesuffix(_STOP_TOKEN)
    if message["content"].startswith(_THINKING):
        message["content"] = message["content"].removeprefix(_THINKING)
        message["reasoning_content"] = "Let me see."
    return response


_original_chat_completions_response = MockSGLangServer._compute_chat_completions_response


async def _generate(args, sample: Sample):
    async with httpx.AsyncClient(timeout=None) as client:
        with (
            patch.dict(http_utils._http_clients, {asyncio.get_running_loop(): client}),
            patch.object(http_utils, "_client_concurrency", 1),
        ):
            return await session_verify_agent.generate(
                GenerateFnInput(
                    state=SimpleNamespace(args=args),
                    sample=sample,
                    sampling_params={"model": _MODEL, "temperature": 0, "max_new_tokens": 128},
                    evaluation=False,
                )
            )


@pytest.fixture
def run_compaction(monkeypatch, tmp_path):
    """Run one compaction session; return its samples and the verification errors it journaled."""
    metrics_path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("MILES_SESSION_VERIFY_METRICS_PATH", str(metrics_path))
    monkeypatch.setattr(MockSGLangServer, "_compute_chat_completions_response", _parse_reply_like_sglang)

    def run(
        *,
        thinking: str = _THINKING,
        num_cut_summaries: int = 0,
        replies_by_marker=_REPLIES_BY_MARKER,
        session_message_matcher: str = "strict",
    ):
        cut_summaries = iter(range(num_cut_summaries))

        def reply(prompt: str) -> ProcessResult:
            marker = max(replies_by_marker, key=prompt.rfind)
            text = thinking + replies_by_marker[marker]
            if marker == SUMMARY_REQUEST_TEXT and next(cut_summaries, None) is not None:
                return ProcessResult(text, finish_reason="length")
            return ProcessResult(text + _STOP_TOKEN)

        with (
            with_mock_server(model_name=_MODEL, process_fn=reply) as backend,
            _serve_session(
                backend_url=backend.url,
                hf_checkpoint=_MODEL,
                version=V2,
                enable_thinking=bool(thinking),
                session_message_matcher=session_message_matcher,
            ) as args,
        ):
            args.num_rollout = 1
            sample = Sample(index=0, metadata={SESSION_VERIFY_KIND_KEY: str(SessionVerifyKind.COMPACTION)})
            output = asyncio.run(_generate(args, sample))
        records = [json.loads(line) for line in metrics_path.read_text().splitlines()]
        assert all(not record.get("hard_mismatch_count") for record in records)
        # Training refuses a session whose samples have different rewards, even one that failed verification.
        assert len(output.samples) == 1 or {sample.reward for sample in output.samples} == {0.0}
        return output.samples, [r["verification_error"]["message"] for r in records if "verification_error" in r]

    return run


def _get_leaf_paths(samples: list[Sample]) -> list[list[int]]:
    return sorted(sample.metadata["leaf"]["path_node_ids"] for sample in samples)


def test_compaction_rollout_branches_where_terminus_2_does(run_compaction):
    samples, errors = run_compaction()

    assert errors == []
    assert samples[0].metadata[UNFINISHED_KEY] is None
    # Node ids are commit order; each conversation is a tool call and an answer.
    assert _get_leaf_paths(samples) == [
        [0, 1, 2],  # first summary
        [0, 1, 4],  # its answers: the summary replayed without reasoning is new input
        [3],  # first questions
        [5, 6, 7, 8],  # the dropped turn
        [5, 6, 9, 11],  # second summary, continued by its answers
        [10],  # second questions
        [12, 13],  # the last conversation
    ]


@pytest.mark.parametrize("overrides", [{"thinking": ""}, {"session_message_matcher": "role_content_only"}])
def test_compaction_rollout_continues_a_summary_replayed_as_the_session_stored_it(run_compaction, overrides):
    samples, errors = run_compaction(**overrides)

    assert errors == []
    assert _get_leaf_paths(samples)[0] == [0, 1, 2, 4]


def test_compaction_rollout_trains_only_the_last_resample(run_compaction):
    samples, errors = run_compaction(num_cut_summaries=1)

    assert errors == []
    assert _get_leaf_paths(samples)[:2] == [[0, 1, 3], [0, 1, 5]]


def test_compaction_rollout_is_unfinished_when_a_summary_is_empty(run_compaction):
    samples, errors = run_compaction(replies_by_marker={**_REPLIES_BY_MARKER, SUMMARY_REQUEST_TEXT: ""})

    assert errors == []
    assert samples[0].metadata[UNFINISHED_KEY] == "Summary: the model replied without text"


def test_compaction_rollout_rejects_a_reply_under_the_wrong_node(run_compaction, monkeypatch):
    find_attach_point = SessionTree.find_attach_point

    def attach_only_to_the_latest_node(tree, *args, **kwargs):
        attach = find_attach_point(tree, *args, **kwargs)
        return attach if attach.node is None or attach.node is tree.nodes[-1] else AttachPoint(None, 0, 0)

    monkeypatch.setattr(SessionTree, "find_attach_point", attach_only_to_the_latest_node)

    _, errors = run_compaction()

    assert errors[0] == ("Answers: expected the reply under tree node 1, the server put its generations under [None]")


def test_compaction_rollout_rejects_a_generation_trained_by_two_samples(run_compaction):
    def keep_every_loss_mask(samples, metadata):
        loss_masks = [list(sample.loss_mask) for sample in samples]
        for sample, loss_mask in zip(default_postprocess(samples, metadata), loss_masks, strict=True):
            sample.loss_mask = loss_mask
        return samples

    with function_registry.temporary(_POSTPROCESSOR_PATH, keep_every_loss_mask):
        _, errors = run_compaction()

    [error] = errors
    assert "node 1 is trained by 2 samples" in error
    assert "node 6 is trained by 2 samples" in error


def test_compaction_rollout_rejects_a_dropped_branch(run_compaction):
    with function_registry.temporary(_PICKER_PATH, lambda samples, metadata: samples[1:]):
        _, errors = run_compaction()

    [error] = errors
    assert "node 2 is trained by 0 samples" in error


def test_compaction_rollout_rejects_a_replaced_generation_in_the_samples(run_compaction):
    with function_registry.temporary(_PICKER_PATH, lambda samples, metadata: samples):
        _, errors = run_compaction(num_cut_summaries=1)

    [error] = errors
    assert "the sample of leaf 2 keeps replaced generations [2]" in error


_FULL_LOSS_MASK = [1, 1, 1, 0, 1, 1, 1]  # reply, one template token, reply


@pytest.mark.parametrize(
    ("loss_mask", "max_trim_tokens", "problems"),
    [
        (_FULL_LOSS_MASK, 0, []),
        ([1, 1, 0, 0, 1, 1, 1], 1, []),
        ([1, 1, 0, 0, 1, 1, 1], 0, ["leaf 1 trains 2/3 tokens of node 0"]),
        ([1, 0, 1, 0, 1, 1, 1], 1, ["leaf 1 trains 2/3 tokens of node 0"]),
        # The last reply must be trained in full, whether its end is masked or missing from the sample.
        ([1, 1, 1, 0, 1, 1, 0], 1, ["leaf 1 trains 2/3 tokens of node 1"]),
        (_FULL_LOSS_MASK[:-1], 1, ["leaf 1 trains 2/3 tokens of node 1"]),
    ],
)
def test_find_training_problems_allows_only_the_trim_of_a_continued_reply(loss_mask, max_trim_tokens, problems):
    prompt_len = 2
    sample = Sample(
        tokens=[0] * (prompt_len + len(loss_mask)),
        response_length=len(loss_mask),
        loss_mask=loss_mask,
        metadata={"leaf": {"node_id": 1, "path_node_ids": [0, 1]}},
    )
    generations = [{"node_id": 0, "completion_span": (2, 5)}, {"node_id": 1, "completion_span": (6, 9)}]

    assert find_training_problems([sample], generations, max_trim_tokens=max_trim_tokens) == problems
