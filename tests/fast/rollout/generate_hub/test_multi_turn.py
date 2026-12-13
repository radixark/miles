import asyncio
import logging
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import groupby

import httpx
import numpy as np
import pytest
from sglang.srt.state_capturer.routed_experts_codec import BASE64_INT32, ZSTD, RoutedExpertsEncoder
from tests.ci.ci_register import register_cpu_ci
from tests.fast.fixtures.generation_fixtures import GenerateEnv, generation_env, listify, make_sample, run_generate
from tests.fast.utils.output_store.test_plan import Ref, fake_store_refs, part, segs

from miles.rollout.session.types import SessionServerInstance
from miles.utils.chat_template_utils import TITOTokenizerType, get_tito_tokenizer
from miles.utils.function_registry import function_registry
from miles.utils.processing_utils import load_tokenizer
from miles.utils.test_utils import mock_tools
from miles.utils.test_utils.mock_sglang_server import ProcessResult, ProcessResultMetaInfo
from miles.utils.test_utils.mock_tools import SAMPLE_TOOLS, ThreeTurnStub, TwoTurnStub
from miles.utils.types import Sample, WeightVersionSpan

register_cpu_ci(est_time=70, suite="stage-b-cpu", labels=["rollout"])

_ = generation_env, SAMPLE_TOOLS, TwoTurnStub, ThreeTurnStub


def is_agentic_variant(variant: str) -> bool:
    return variant == "agentic_tool_call"


# ------------------------------------ fixtures and consts ----------------------------------------


MODEL_NAME = "Qwen/Qwen3-0.6B"
DEFAULT_SAMPLING_PARAMS = {"max_new_tokens": 64, "temperature": 0.7}
TOKENIZER = load_tokenizer(MODEL_NAME, trust_remote_code=True)


@pytest.fixture(params=["multi_turn", "agentic_tool_call"])
def variant(request):
    return request.param


@dataclass(frozen=True)
class SampleParsedChunk:
    tokens_decoded_str: str
    loss_mask_value: int
    rollout_log_probs: list[float]


@dataclass
class ExpectedSampleInfo:
    chunks: list[SampleParsedChunk]
    partial_sample: Sample


def token_len(text: str) -> int:
    return len(TOKENIZER(text, add_special_tokens=False)["input_ids"])


def expected_chunk(text: str, loss_mask: int) -> SampleParsedChunk:
    n = token_len(text)
    log_probs = [-1 / 128 * i for i in range(n)] if loss_mask else [0.0] * n
    return SampleParsedChunk(text, loss_mask, log_probs)


def parse_sample_into_chunks(sample: Sample, tokenizer) -> list[SampleParsedChunk]:
    prompt_len = len(sample.tokens) - sample.response_length
    response_tokens = sample.tokens[prompt_len:]
    loss_mask = sample.loss_mask or []
    log_probs = sample.rollout_log_probs or []

    chunks = []
    idx = 0
    for mask_val, group in groupby(loss_mask):
        group_len = len(list(group))
        sli = slice(idx, idx + group_len)
        chunks.append(
            SampleParsedChunk(
                tokens_decoded_str=tokenizer.decode(response_tokens[sli]),
                loss_mask_value=mask_val,
                rollout_log_probs=log_probs[sli],
            )
        )
        idx += group_len
    return chunks


def expected_partial_sample(
    *,
    prompt: list[dict],
    response: str,
    response_length: int,
    status: Sample.Status = Sample.Status.COMPLETED,
) -> Sample:
    return Sample(
        prompt=prompt,
        response=response,
        response_length=response_length,
        status=status,
        tokens=[],
        loss_mask=[],
        rollout_log_probs=[],
        weight_versions=[],
        spec_info=Sample.SpecInfo(),
        prefix_cache_info=Sample.PrefixCacheInfo(),
    )


def verify_samples(actual: Sample | list[Sample], expected: list[ExpectedSampleInfo]):
    actual = listify(actual)
    assert len(actual) == len(expected)

    for actual_item, expected_item in zip(actual, expected, strict=True):
        actual_chunks = parse_sample_into_chunks(actual_item, TOKENIZER)
        assert actual_chunks == expected_item.chunks

        actual_partial = replace(
            deepcopy(actual_item),
            index=None,
            rollout_id=None,
            tokens=[],
            loss_mask=[],
            rollout_log_probs=[],
            weight_versions=[],
            prefix_cache_info=Sample.PrefixCacheInfo(),
        )
        # Session server populates diagnostic metadata (token IDs,
        # trim config, mismatch analysis, dashboard lifecycle timing, the
        # template kwargs the last turn recorded) that varies with mock setup.
        # Strip these before comparing structure.
        for key in (
            "session_id",
            "tito_session_mismatch",
            "accumulated_token_ids",
            "max_trim_tokens",
            "lifecycle",
            "leaf",
            "turn_args",
        ):
            actual_partial.metadata.pop(key, None)
        assert actual_partial == expected_item.partial_sample


def _run_generate(variant: str, env: GenerateEnv, sample: Sample, sampling_params: dict | None = None):
    if is_agentic_variant(variant) and sample.index is None:
        sample.index = 0
    return run_generate(env, sample, sampling_params, variant=variant)


def expected_request(
    input_ids: list[int],
    sampling_params: dict | None = None,
    *,
    return_routed_experts: bool = False,
    return_indexer_topk: bool = False,
    extra_key: str | None = None,
    priority: int | None = None,
) -> dict:
    result = {
        "input_ids": input_ids,
        "sampling_params": sampling_params or DEFAULT_SAMPLING_PARAMS,
        "return_logprob": True,
        "return_routed_experts": return_routed_experts,
        "return_indexer_topk": return_indexer_topk,
    }
    if extra_key is not None:
        result["extra_key"] = extra_key
    if priority is not None:
        result["priority"] = priority
    return result


def expected_openai_request(messages: list[dict], **extra) -> dict:
    return {
        "messages": messages,
        "model": "default",
        "tools": SAMPLE_TOOLS,
        # Injected by the session route for TITO token tracking
        "logprobs": True,
        "return_meta_info": True,
        "no_stop_trim": False,
        # The R3 replay flags follow the launch flags and are always present.
        "return_routed_experts": False,
        "return_indexer_topk": False,
        # The mock agent drops request_kwargs; the session fills the temperature the
        # generator registered at creation.
        "temperature": DEFAULT_SAMPLING_PARAMS["temperature"],
        "chat_template_kwargs": {"clear_thinking": False},
        **extra,
    }


_SESSION_PRETOKENIZED_KEYS = {"input_ids"}


def _strip_pretokenized(requests: list[dict]) -> list[dict]:
    """Strip session-injected pretokenized fields for deterministic comparison."""
    return [{k: v for k, v in r.items() if k not in _SESSION_PRETOKENIZED_KEYS} for r in requests]


SINGLE_TURN_PROMPT = [{"role": "user", "content": "What is 1+1?"}]
SINGLE_TURN_RESPONSE = "The answer is 2."
_SINGLE_TURN_PROMPT_TEXT = TOKENIZER.apply_chat_template(
    SINGLE_TURN_PROMPT, tokenize=False, add_generation_prompt=True, tools=SAMPLE_TOOLS
)
SINGLE_TURN_PROMPT_TOKEN_IDS = TOKENIZER(_SINGLE_TURN_PROMPT_TEXT, add_special_tokens=False)["input_ids"]
SINGLE_TURN_PROMPT_TOKEN_LEN = len(SINGLE_TURN_PROMPT_TOKEN_IDS)


# ------------------------------------ tests ----------------------------------------


class TestBasicMultiTurn:
    def test_single_turn_no_tool_call(self, variant, generation_env):
        generation_env.mock_server.process_fn = lambda _: ProcessResult(
            text=SINGLE_TURN_RESPONSE, finish_reason="stop"
        )

        result = _run_generate(variant, generation_env, make_sample(prompt=SINGLE_TURN_PROMPT))

        if is_agentic_variant(variant):
            assert _strip_pretokenized(result.requests) == [expected_openai_request(SINGLE_TURN_PROMPT)]
        else:
            assert result.requests == [expected_request(SINGLE_TURN_PROMPT_TOKEN_IDS)]
        verify_samples(
            result.sample,
            [
                ExpectedSampleInfo(
                    chunks=[
                        SampleParsedChunk(
                            tokens_decoded_str=SINGLE_TURN_RESPONSE,
                            loss_mask_value=1,
                            rollout_log_probs=[-1 / 128 * i for i in range(6)],
                        ),
                    ],
                    partial_sample=expected_partial_sample(
                        prompt=SINGLE_TURN_PROMPT, response=SINGLE_TURN_RESPONSE, response_length=6
                    ),
                ),
            ],
        )

    def test_two_turns_with_tool_call(self, variant, generation_env):
        generation_env.mock_server.process_fn = TwoTurnStub.process_fn

        S = TwoTurnStub
        result = _run_generate(variant, generation_env, make_sample(prompt=S.PROMPT))

        if is_agentic_variant(variant):
            assert _strip_pretokenized(result.requests) == [
                expected_openai_request(S.OPENAI_MESSAGES_FIRST_TURN),
                expected_openai_request(S.OPENAI_MESSAGES_SECOND_TURN_FROM_CLIENT),
            ]
        else:
            assert result.requests == [
                expected_request(S.FIRST_PROMPT_TOKEN_IDS),
                expected_request(S.SECOND_PROMPT_TOKEN_IDS),
            ]
        full_response = S.FIRST_RESPONSE + S.FIRST_TOOL_RESPONSE + S.SECOND_RESPONSE
        expected = [
            ExpectedSampleInfo(
                chunks=[
                    expected_chunk(S.FIRST_RESPONSE, 1),
                    expected_chunk(S.FIRST_TOOL_RESPONSE, 0),
                    expected_chunk(S.SECOND_RESPONSE, 1),
                ],
                partial_sample=expected_partial_sample(
                    prompt=S.PROMPT,
                    response=full_response,
                    response_length=token_len(full_response),
                ),
            ),
        ]
        verify_samples(result.sample, expected)


class TestRadixCacheExtraKey:
    def test_every_turn_of_a_started_sample_carries_its_kv_cache_namespace(self, variant, generation_env):
        """Both turns of a multi-turn sample send the same namespace key and the sample keeps it."""
        generation_env.mock_server.process_fn = TwoTurnStub.process_fn

        S = TwoTurnStub
        sample = make_sample(prompt=S.PROMPT)
        sample.kv_cache_namespace = "train:-:7"
        result = _run_generate(variant, generation_env, sample)

        extra_key = "train:-:7"
        if is_agentic_variant(variant):
            assert _strip_pretokenized(result.requests) == [
                expected_openai_request(S.OPENAI_MESSAGES_FIRST_TURN, extra_key=extra_key),
                expected_openai_request(S.OPENAI_MESSAGES_SECOND_TURN_FROM_CLIENT, extra_key=extra_key),
            ]
        else:
            assert result.requests == [
                expected_request(S.FIRST_PROMPT_TOKEN_IDS, extra_key=extra_key),
                expected_request(S.SECOND_PROMPT_TOKEN_IDS, extra_key=extra_key),
            ]
        assert [s.kv_cache_namespace for s in listify(result.sample)] == ["train:-:7"]


class TestRequestPriority:
    @pytest.mark.parametrize("priority", [0, 5])
    def test_every_turn_of_a_sample_carries_its_request_priority(self, variant, generation_env, priority):
        """Both turns of a multi-turn sample send the same priority and the sample keeps it."""
        generation_env.mock_server.process_fn = TwoTurnStub.process_fn

        S = TwoTurnStub
        sample = make_sample(prompt=S.PROMPT)
        sample.request_priority = priority
        result = _run_generate(variant, generation_env, sample)

        if is_agentic_variant(variant):
            assert _strip_pretokenized(result.requests) == [
                expected_openai_request(S.OPENAI_MESSAGES_FIRST_TURN, priority=priority),
                expected_openai_request(S.OPENAI_MESSAGES_SECOND_TURN_FROM_CLIENT, priority=priority),
            ]
        else:
            assert result.requests == [
                expected_request(S.FIRST_PROMPT_TOKEN_IDS, priority=priority),
                expected_request(S.SECOND_PROMPT_TOKEN_IDS, priority=priority),
            ]
        assert [s.request_priority for s in listify(result.sample)] == [priority]


class TestExitConditions:
    @pytest.mark.parametrize(
        "generation_env",
        [{"args_kwargs": {"extra_argv": ["--save-debug-trajectory-data", "/unused/{rollout_id}.jsonl"]}}],
        indirect=True,
    )
    def test_conversation_metadata_records_turns(self, variant, generation_env):
        if variant != "multi_turn":
            pytest.skip("conversation recording asserted once, on the engine multi-turn path")
        generation_env.mock_server.process_fn = TwoTurnStub.process_fn

        S = TwoTurnStub
        result = _run_generate(variant, generation_env, make_sample(prompt=S.PROMPT))

        messages = result.sample.metadata["messages"]
        # prompt message + turn-1 assistant + its two tool results + turn-2 assistant
        assert [m["role"] for m in messages] == ["user", "assistant", "tool", "tool", "assistant"]
        assert messages[1]["content"] == S.FIRST_RESPONSE
        assert {m["name"] for m in messages[2:4]} == {"get_year", "get_temperature"}
        assert messages[4]["content"] == S.SECOND_RESPONSE

    def test_weight_version_spans_from_the_engine_are_anchored_per_turn(self, variant, generation_env):
        """Spans returned by the engine land as absolute token positions, one call per turn."""
        if variant != "multi_turn":
            pytest.skip("span anchoring asserted once, on the engine multi-turn path")

        S = TwoTurnStub

        def process_fn(prompt: str) -> ProcessResult:
            base_result = S.process_fn(prompt)
            num_tokens = len(TOKENIZER.encode(base_result.text, add_special_tokens=False))
            num_prompt_tokens = len(TOKENIZER.encode(prompt, add_special_tokens=False))
            version = "7" if base_result.text == S.FIRST_RESPONSE else "8"
            return replace(
                base_result,
                meta_info=ProcessResultMetaInfo(
                    weight_versions=[{"version": version, "start": 0, "end": num_tokens}],
                    prefill_weight_versions=[
                        {"version": "6", "start": 0, "end": 1},
                        {"version": version, "start": 1, "end": num_prompt_tokens},
                    ],
                ),
            )

        generation_env.mock_server.process_fn = process_fn
        result = _run_generate(variant, generation_env, make_sample(prompt=S.PROMPT))

        sample = result.sample
        assert [[span.version for span in call.spans] for call in sample.weight_versions] == [["7"], ["8"]]
        first_call, second_call = sample.weight_versions
        first, second = first_call.spans[0], second_call.spans[0]
        n1 = len(TOKENIZER.encode(S.FIRST_RESPONSE, add_special_tokens=False))
        n2 = len(TOKENIZER.encode(S.SECOND_RESPONSE, add_special_tokens=False))
        assert (first.abs_end - first.abs_start, second.abs_end - second.abs_start) == (n1, n2)
        assert first.abs_start == len(S.FIRST_PROMPT_TOKEN_IDS)
        assert first.abs_end < second.abs_start
        assert second.abs_end == len(sample.tokens)
        assert (first_call.output_start, second_call.output_start) == (first.abs_start, second.abs_start)
        assert first_call.prefill_spans == [
            WeightVersionSpan("6", 0, 1),
            WeightVersionSpan("7", 1, len(S.FIRST_PROMPT_TOKEN_IDS)),
        ]
        assert second_call.prefill_spans == [
            WeightVersionSpan("6", 0, 1),
            WeightVersionSpan("8", 1, second.abs_start),
        ]
        sample.validate()

    def test_partial_rollout_not_supported(self, variant, generation_env):
        env = replace(generation_env, args=generation_env.args.model_copy(update={"partial_rollout": True}))

        with pytest.raises(AssertionError, match="Partial rollout is not supported"):
            _run_generate(variant, env, make_sample(prompt=SINGLE_TURN_PROMPT))

    def test_abort_preserves_content(self, variant, generation_env):
        if is_agentic_variant(variant):
            pytest.skip("agentic_tool_call does not handle abort finish_reason")
        generation_env.mock_server.process_fn = lambda _: ProcessResult(
            text=SINGLE_TURN_RESPONSE, finish_reason="abort"
        )

        result = _run_generate(variant, generation_env, make_sample(prompt=SINGLE_TURN_PROMPT))

        assert result.requests == [expected_request(SINGLE_TURN_PROMPT_TOKEN_IDS)]
        verify_samples(
            result.sample,
            [
                ExpectedSampleInfo(
                    chunks=[
                        SampleParsedChunk(
                            tokens_decoded_str=SINGLE_TURN_RESPONSE,
                            loss_mask_value=1,
                            rollout_log_probs=[-1 / 128 * i for i in range(6)],
                        ),
                    ],
                    partial_sample=expected_partial_sample(
                        prompt=SINGLE_TURN_PROMPT,
                        response=SINGLE_TURN_RESPONSE,
                        response_length=6,
                        status=Sample.Status.ABORTED,
                    ),
                ),
            ],
        )

    def test_finish_reason_length_exits_and_preserves_content(self, variant, generation_env):
        S = TwoTurnStub
        generation_env.mock_server.process_fn = lambda _: ProcessResult(text=S.FIRST_RESPONSE, finish_reason="length")

        result = _run_generate(variant, generation_env, make_sample(prompt=S.PROMPT))

        if is_agentic_variant(variant):
            assert _strip_pretokenized(result.requests) == [expected_openai_request(S.OPENAI_MESSAGES_FIRST_TURN)]
        else:
            assert result.requests == [expected_request(S.FIRST_PROMPT_TOKEN_IDS)]
        verify_samples(
            result.sample,
            [
                ExpectedSampleInfo(
                    chunks=[expected_chunk(S.FIRST_RESPONSE, 1)],
                    partial_sample=expected_partial_sample(
                        prompt=S.PROMPT,
                        response=S.FIRST_RESPONSE,
                        response_length=token_len(S.FIRST_RESPONSE),
                        status=Sample.Status.TRUNCATED,
                    ),
                ),
            ],
        )

    @pytest.mark.parametrize("generation_env", [{"args_kwargs": {"generate_max_turns": 1}}], indirect=True)
    def test_max_turns_reached(self, variant, generation_env):
        S = TwoTurnStub
        generation_env.mock_server.process_fn = lambda _: ProcessResult(text=S.FIRST_RESPONSE, finish_reason="stop")

        result = _run_generate(variant, generation_env, make_sample(prompt=S.PROMPT))

        if is_agentic_variant(variant):
            assert _strip_pretokenized(result.requests) == [expected_openai_request(S.OPENAI_MESSAGES_FIRST_TURN)]
        else:
            assert result.requests == [expected_request(S.FIRST_PROMPT_TOKEN_IDS)]
        if variant == "multi_turn":
            expected = [
                ExpectedSampleInfo(
                    chunks=[
                        expected_chunk(S.FIRST_RESPONSE, 1),
                        expected_chunk(S.FIRST_TOOL_RESPONSE, 0),
                    ],
                    partial_sample=expected_partial_sample(
                        prompt=S.PROMPT,
                        response=S.FIRST_RESPONSE + S.FIRST_TOOL_RESPONSE,
                        response_length=token_len(S.FIRST_RESPONSE + S.FIRST_TOOL_RESPONSE),
                    ),
                ),
            ]
        else:
            expected = [
                ExpectedSampleInfo(
                    chunks=[expected_chunk(S.FIRST_RESPONSE, 1)],
                    partial_sample=expected_partial_sample(
                        prompt=S.PROMPT,
                        response=S.FIRST_RESPONSE,
                        response_length=token_len(S.FIRST_RESPONSE),
                    ),
                ),
            ]
        verify_samples(result.sample, expected)


class TestRespectMaxSeqLen:
    @pytest.mark.parametrize(
        "generation_env", [{"args_kwargs": {"max_seq_len": SINGLE_TURN_PROMPT_TOKEN_LEN}}], indirect=True
    )
    def test_prompt_exceeds_max_seq_len_returns_truncated(self, variant, generation_env):
        if is_agentic_variant(variant):
            pytest.skip("TODO: implement")
        result = _run_generate(variant, generation_env, make_sample(prompt=SINGLE_TURN_PROMPT))
        assert result.requests == []
        expected = [
            ExpectedSampleInfo(
                chunks=[],
                partial_sample=expected_partial_sample(
                    prompt=SINGLE_TURN_PROMPT, response="", response_length=0, status=Sample.Status.TRUNCATED
                ),
            )
        ]
        verify_samples(result.sample, expected)

    @pytest.mark.parametrize(
        "generation_env",
        [
            {
                "args_kwargs": {
                    "max_seq_len": len(TwoTurnStub.FIRST_PROMPT_TOKEN_IDS)
                    + token_len(TwoTurnStub.FIRST_RESPONSE)
                    + token_len(TwoTurnStub.FIRST_TOOL_RESPONSE)
                }
            }
        ],
        indirect=True,
    )
    def test_second_turn_exceeds_max_seq_len_returns_truncated(self, variant, generation_env):
        if is_agentic_variant(variant):
            pytest.skip("TODO: implement")
        S = TwoTurnStub
        generation_env.mock_server.process_fn = S.process_fn

        result = _run_generate(variant, generation_env, make_sample(prompt=S.PROMPT))

        assert result.requests == [expected_request(S.FIRST_PROMPT_TOKEN_IDS)]
        partial_response = S.FIRST_RESPONSE + S.FIRST_TOOL_RESPONSE
        expected = [
            ExpectedSampleInfo(
                chunks=[
                    expected_chunk(S.FIRST_RESPONSE, 1),
                    expected_chunk(S.FIRST_TOOL_RESPONSE, 0),
                ],
                partial_sample=expected_partial_sample(
                    prompt=S.PROMPT,
                    response=partial_response,
                    response_length=token_len(partial_response),
                    status=Sample.Status.TRUNCATED,
                ),
            ),
        ]
        verify_samples(result.sample, expected)

    @pytest.mark.parametrize(
        "generation_env,expected_max_new_tokens",
        [
            (
                {"args_kwargs": {"max_seq_len": len(TwoTurnStub.SECOND_PROMPT_TOKEN_IDS) + 10}},
                10,
            ),
            (
                {"args_kwargs": {"max_seq_len": len(TwoTurnStub.SECOND_PROMPT_TOKEN_IDS) + 100}},
                64,
            ),
        ],
        indirect=["generation_env"],
    )
    def test_second_turn_adjusts_max_new_tokens(self, variant, generation_env, expected_max_new_tokens):
        if is_agentic_variant(variant):
            pytest.skip("TODO: implement")
        S = TwoTurnStub
        generation_env.mock_server.process_fn = S.process_fn

        result = _run_generate(variant, generation_env, make_sample(prompt=S.PROMPT))

        assert len(result.requests) >= 2
        assert result.requests[1]["sampling_params"]["max_new_tokens"] == expected_max_new_tokens
        assert result.requests[1]["sampling_params"]["temperature"] == DEFAULT_SAMPLING_PARAMS["temperature"]


class TestThreeTurn:
    """Need to test 3-turn case besides 2-turn, because e.g. merge_samples may behave differently."""

    def test_three_turns_with_sequential_tool_calls(self, variant, generation_env):
        generation_env.mock_server.process_fn = ThreeTurnStub.process_fn

        S = ThreeTurnStub
        result = _run_generate(variant, generation_env, make_sample(prompt=S.PROMPT))

        if is_agentic_variant(variant):
            assert _strip_pretokenized(result.requests) == [
                expected_openai_request(S.OPENAI_MESSAGES_FIRST_TURN),
                expected_openai_request(S.OPENAI_MESSAGES_SECOND_TURN_FROM_CLIENT),
                expected_openai_request(S.OPENAI_MESSAGES_THIRD_TURN_FROM_CLIENT),
            ]
        else:
            assert result.requests == [
                expected_request(S.FIRST_PROMPT_TOKEN_IDS),
                expected_request(S.SECOND_PROMPT_TOKEN_IDS),
                expected_request(S.THIRD_PROMPT_TOKEN_IDS),
            ]
        full_response = (
            S.FIRST_RESPONSE + S.FIRST_TOOL_RESPONSE + S.SECOND_RESPONSE + S.SECOND_TOOL_RESPONSE + S.THIRD_RESPONSE
        )
        expected = [
            ExpectedSampleInfo(
                chunks=[
                    expected_chunk(S.FIRST_RESPONSE, 1),
                    expected_chunk(S.FIRST_TOOL_RESPONSE, 0),
                    expected_chunk(S.SECOND_RESPONSE, 1),
                    expected_chunk(S.SECOND_TOOL_RESPONSE, 0),
                    expected_chunk(S.THIRD_RESPONSE, 1),
                ],
                partial_sample=expected_partial_sample(
                    prompt=S.PROMPT,
                    response=full_response,
                    response_length=token_len(full_response),
                ),
            ),
        ]
        verify_samples(result.sample, expected)


class TestRoutedExpertsMultiTurn:
    @pytest.mark.parametrize(
        "generation_env",
        [
            {
                "args_kwargs": {
                    "use_rollout_routing_replay": True,
                    # Must be in args BEFORE the session server starts: the R3
                    # decode now runs inside the worker during sample assembly.
                    "num_layers": 2,
                }
            }
        ],
        indirect=True,
    )
    @pytest.mark.parametrize("encoding", [BASE64_INT32, ZSTD])
    def test_two_turns_routed_experts(self, variant, generation_env, encoding):
        S = TwoTurnStub
        num_layers, moe_router_topk = generation_env.args.num_layers, 4
        if is_agentic_variant(variant):
            tito = get_tito_tokenizer(
                TOKENIZER,
                # Note: tokenizer_type needs to match MODEL_NAME
                tokenizer_type=TITOTokenizerType.QWEN3,
            )
            first_prompt_token_ids = tito.apply_chat_template(
                S.OPENAI_MESSAGES_FIRST_TURN,
                add_generation_prompt=True,
                tokenize=True,
                template_args=tito.default_template_args(SAMPLE_TOOLS),
            )
            second_prompt_token_ids = tito.apply_chat_template(
                S.OPENAI_MESSAGES_SECOND_TURN_FROM_CLIENT,
                add_generation_prompt=True,
                tokenize=True,
                template_args=tito.default_template_args(SAMPLE_TOOLS),
            )
        else:
            first_prompt_token_ids = S.FIRST_PROMPT_TOKEN_IDS
            second_prompt_token_ids = S.SECOND_PROMPT_TOKEN_IDS

        def make_routed_experts(prompt_token_ids, response_text):
            total_tokens = len(prompt_token_ids) + token_len(response_text)
            routed_experts_len = total_tokens - 1
            return np.arange(routed_experts_len * num_layers * moe_router_topk, dtype=np.int32).reshape(
                routed_experts_len, num_layers, moe_router_topk
            )

        first_routed_experts = make_routed_experts(first_prompt_token_ids, S.FIRST_RESPONSE)
        second_routed_experts = make_routed_experts(second_prompt_token_ids, S.SECOND_RESPONSE)
        # Under the default retract too, the second turn asks only for the rows after the first turn's (additional R3).
        second_turn_start = len(first_routed_experts)

        def process_fn(prompt: str) -> ProcessResult:
            if prompt == S.FIRST_PROMPT:
                text, routed_experts = S.FIRST_RESPONSE, first_routed_experts
            elif prompt == S.SECOND_PROMPT:
                text, routed_experts = S.SECOND_RESPONSE, second_routed_experts[second_turn_start:]
            else:
                raise ValueError(f"Unexpected prompt: {prompt}")
            return ProcessResult(
                text=text,
                finish_reason="stop",
                meta_info=ProcessResultMetaInfo(routed_experts=RoutedExpertsEncoder(encoding).encode(routed_experts)),
            )

        generation_env.mock_server.process_fn = process_fn
        result = _run_generate(variant, generation_env, make_sample(prompt=S.PROMPT), DEFAULT_SAMPLING_PARAMS)

        if is_agentic_variant(variant):
            assert len(result.requests) == 2
            assert result.requests[0]["messages"] == S.OPENAI_MESSAGES_FIRST_TURN
            assert result.requests[1]["messages"] == S.OPENAI_MESSAGES_SECOND_TURN_FROM_CLIENT
            for req in result.requests:
                assert req["logprobs"] is True
                assert req["return_meta_info"] is True
                assert req["no_stop_trim"] is False
                assert req["return_routed_experts"] is True
                assert "input_ids" in req
            assert result.requests[1]["routed_experts_start_len"] == second_turn_start
        else:
            assert result.requests == [
                expected_request(S.FIRST_PROMPT_TOKEN_IDS, return_routed_experts=True),
                {
                    **expected_request(S.SECOND_PROMPT_TOKEN_IDS, return_routed_experts=True),
                    "routed_experts_start_len": second_turn_start,
                },
            ]

        sample = result.sample[-1] if isinstance(result.sample, list) else result.sample
        expected_second_turn_log_probs = [-1 / 128 * i for i in range(token_len(S.SECOND_RESPONSE))]
        assert sample.rollout_log_probs is not None
        assert sample.rollout_log_probs[-len(expected_second_turn_log_probs) :] == expected_second_turn_log_probs
        assert sample.rollout_routed_experts is not None
        assert sample.rollout_routed_experts.shape == second_routed_experts.shape
        np.testing.assert_array_equal(sample.rollout_routed_experts, second_routed_experts)
        assert len(sample.tokens) - 1 == second_routed_experts.shape[0]

    @pytest.mark.parametrize(
        "generation_env",
        [{"args_kwargs": {"use_rollout_routing_replay": True, "num_layers": 2, "generate_max_turns": 1}}],
        indirect=True,
    )
    # The agentic variant's session records no observation after the last turn.
    @pytest.mark.parametrize("variant", ["multi_turn"])
    # zstd keeps the capturer's narrow dtype, uint8 up to 256 experts, which cannot hold -1
    @pytest.mark.parametrize(("encoding", "dtype"), [(BASE64_INT32, np.int32), (ZSTD, np.uint8)])
    def test_turn_limit_after_a_tool_call_pads_the_observation_rows(self, variant, generation_env, encoding, dtype):
        S = TwoTurnStub
        num_layers, moe_router_topk = generation_env.args.num_layers, 4
        rows = len(S.FIRST_PROMPT_TOKEN_IDS) + token_len(S.FIRST_RESPONSE) - 1
        routed_experts = (np.arange(1, rows * num_layers * moe_router_topk + 1) % 128).astype(dtype)
        routed_experts = routed_experts.reshape(rows, num_layers, moe_router_topk)
        generation_env.mock_server.process_fn = lambda _: ProcessResult(
            text=S.FIRST_RESPONSE,
            finish_reason="stop",
            meta_info=ProcessResultMetaInfo(routed_experts=RoutedExpertsEncoder(encoding).encode(routed_experts)),
        )

        sample = _run_generate(variant, generation_env, make_sample(prompt=S.PROMPT)).sample

        # The rollout ends on the tool observation, which no forward ran.
        observation = np.full((token_len(S.FIRST_TOOL_RESPONSE), num_layers, moe_router_topk), -1)
        np.testing.assert_array_equal(sample.rollout_routed_experts, np.concatenate((routed_experts, observation)))
        sample.validate()

    @pytest.mark.parametrize("variant", ["multi_turn"])
    @pytest.mark.parametrize(
        "generation_env", [{"args_kwargs": {"use_rollout_routing_replay": True, "num_layers": 2}}], indirect=True
    )
    def test_second_turn_fills_the_padded_observation_rows(self, variant, generation_env):
        """The second turn's forward fills the rows padded for the first turn's tool observation.

        The rows end in the engine's narrow dtype again, not the padding's signed one.
        """
        S = TwoTurnStub
        num_layers, moe_router_topk = generation_env.args.num_layers, 4
        num_rows = len(S.SECOND_PROMPT_TOKEN_IDS) + token_len(S.SECOND_RESPONSE) - 1
        rows = (np.arange(num_rows * num_layers * moe_router_topk) % 128).astype(np.uint8)
        rows = rows.reshape(num_rows, num_layers, moe_router_topk)
        first_rows = len(S.FIRST_PROMPT_TOKEN_IDS) + token_len(S.FIRST_RESPONSE) - 1

        def process_fn(prompt: str) -> ProcessResult:
            text, routed = {
                S.FIRST_PROMPT: (S.FIRST_RESPONSE, rows[:first_rows]),
                S.SECOND_PROMPT: (S.SECOND_RESPONSE, rows[first_rows:]),
            }[prompt]
            return ProcessResult(
                text=text,
                finish_reason="stop",
                meta_info=ProcessResultMetaInfo(routed_experts=RoutedExpertsEncoder(ZSTD).encode(routed)),
            )

        generation_env.mock_server.process_fn = process_fn
        result = _run_generate(variant, generation_env, make_sample(prompt=S.PROMPT), DEFAULT_SAMPLING_PARAMS)

        assert result.requests[1]["routed_experts_start_len"] == first_rows
        sample = result.sample[-1] if isinstance(result.sample, list) else result.sample
        np.testing.assert_array_equal(sample.rollout_routed_experts, rows)
        assert sample.rollout_routed_experts.dtype == np.uint8
        sample.validate()

    @pytest.mark.parametrize("variant", ["multi_turn"])
    @pytest.mark.parametrize(
        "generation_env", [{"args_kwargs": {"use_rollout_routing_replay": True, "num_layers": 2}}], indirect=True
    )
    def test_output_store_multi_turn_requests_incremental_routed_experts(self, variant, generation_env, monkeypatch):
        """With --use-output-store, later turns ask only for rows after earlier forwarded turns."""
        fake_store_refs(monkeypatch)
        S = ThreeTurnStub
        rows_1 = len(S.FIRST_PROMPT_TOKEN_IDS) + token_len(S.FIRST_RESPONSE) - 1
        rows_2 = len(S.SECOND_PROMPT_TOKEN_IDS) + token_len(S.SECOND_RESPONSE) - 1
        rows_3 = len(S.THIRD_PROMPT_TOKEN_IDS) + token_len(S.THIRD_RESPONSE) - 1

        turns = {
            S.FIRST_PROMPT: (S.FIRST_RESPONSE, "turn1", rows_1),
            S.SECOND_PROMPT: (S.SECOND_RESPONSE, "turn2", rows_2 - rows_1),
            S.THIRD_PROMPT: (S.THIRD_RESPONSE, "turn3", rows_3 - rows_2),
        }

        def process_fn(prompt: str) -> ProcessResult:
            text, key, num_rows = turns[prompt]
            store_ref = Ref(key, (part("routed_experts", (num_rows, 2, 4)),)).to_builtins()
            return ProcessResult(
                text=text,
                finish_reason="stop",
                meta_info=ProcessResultMetaInfo(output_store_ref=store_ref),
            )

        generation_env.mock_server.process_fn = process_fn
        env = replace(generation_env, args=generation_env.args.model_copy(update={"use_output_store": True}))
        result = _run_generate(variant, env, make_sample(prompt=S.PROMPT), DEFAULT_SAMPLING_PARAMS)

        assert [req.get("routed_experts_start_len") for req in result.requests] == [None, rows_1, rows_2]
        assert all(req["return_outputs_via_store"] is True for req in result.requests)
        sample = result.sample
        assert sample.rollout_routed_experts is None
        assert segs(sample.rollout_store_plan, "routed_experts") == [
            ("turn1", 0, rows_1),
            ("turn2", 0, rows_2 - rows_1),
            ("turn3", 0, rows_3 - rows_2),
        ]
        sample.validate()

    @pytest.mark.parametrize("variant", ["multi_turn"])
    def test_output_store_without_routed_experts_omits_start_len(self, variant, generation_env, monkeypatch):
        """A store plan holding another field (e.g. indexer_topk) leaves routed_experts_start_len unset."""
        fake_store_refs(monkeypatch)
        S = TwoTurnStub
        turns = {
            S.FIRST_PROMPT: (
                S.FIRST_RESPONSE,
                "turn1",
                len(S.FIRST_PROMPT_TOKEN_IDS) + token_len(S.FIRST_RESPONSE) - 1,
            ),
            S.SECOND_PROMPT: (
                S.SECOND_RESPONSE,
                "turn2",
                len(S.SECOND_PROMPT_TOKEN_IDS) + token_len(S.SECOND_RESPONSE) - 1,
            ),
        }

        def process_fn(prompt: str) -> ProcessResult:
            text, key, num_rows = turns[prompt]
            store_ref = Ref(key, (part("indexer_topk", (num_rows, 2, 4)),)).to_builtins()
            return ProcessResult(
                text=text,
                finish_reason="stop",
                meta_info=ProcessResultMetaInfo(output_store_ref=store_ref),
            )

        generation_env.mock_server.process_fn = process_fn
        env = replace(
            generation_env,
            args=generation_env.args.model_copy(update={"use_output_store": True, "use_rollout_indexer_replay": True}),
        )
        result = _run_generate(variant, env, make_sample(prompt=S.PROMPT), DEFAULT_SAMPLING_PARAMS)

        assert [req.get("routed_experts_start_len") for req in result.requests] == [None, None]
        assert "routed_experts" not in result.sample.rollout_store_plan.fields
        result.sample.validate()


_AGENTIC_VARIANTS = ["agentic_tool_call"]
_AGENT_METADATA = {"reward": 1.0, "exit_status": "Submitted", "eval_report": {"passed": True}}


class TestAgentMetadata:
    """Tests specific to agentic_tool_call: agent function returning dict | None → metadata merge."""

    @pytest.fixture(params=_AGENTIC_VARIANTS)
    def variant(self, request):
        return request.param

    @pytest.mark.parametrize(
        "generation_env",
        [{"args_kwargs": {"agentic_return_metadata": _AGENT_METADATA}}],
        indirect=True,
    )
    def test_agent_metadata_merged_into_samples(self, variant, generation_env):
        generation_env.mock_server.process_fn = TwoTurnStub.process_fn

        result = _run_generate(variant, generation_env, make_sample(prompt=TwoTurnStub.PROMPT))

        samples = listify(result.sample)
        for s in samples:
            for key, value in _AGENT_METADATA.items():
                assert key in s.metadata, f"metadata should contain key '{key}'"
                assert s.metadata[key] == value, f"metadata['{key}'] should be {value}, got {s.metadata[key]}"

    def test_tito_session_mismatch_present_in_metadata(self, variant, generation_env):
        generation_env.mock_server.process_fn = TwoTurnStub.process_fn

        result = _run_generate(variant, generation_env, make_sample(prompt=TwoTurnStub.PROMPT))

        sample = result.sample if not isinstance(result.sample, list) else result.sample[-1]
        assert "tito_session_mismatch" in sample.metadata, "tito_session_mismatch should be present in sample metadata"
        mismatches = sample.metadata["tito_session_mismatch"]
        assert isinstance(mismatches, list)
        for m in mismatches:
            assert {"type", "segment_index", "expected_text", "actual_text", "detail"} == set(m.keys())

    def test_a_sample_runs_its_own_agent_with_the_lower_seq_len(self, variant, generation_env):
        """A mixed dataset's custom_agent_function_path and max_seq_len win over the run-wide ones, but only downward."""
        generation_env.mock_server.process_fn = TwoTurnStub.process_fn
        seen_seq_lens = []

        async def dataset_agent(**kwargs):
            seen_seq_lens.append(kwargs["metadata"].get("max_seq_len"))
            return await mock_tools.run_agentic_tool_call(**kwargs)

        sample = make_sample(prompt=TwoTurnStub.PROMPT)
        sample.agent_function_path = "test3947.dataset_agent"
        sample.max_seq_len = 100
        run_limit = generation_env.args.max_seq_len
        with function_registry.temporary("test3947.dataset_agent", dataset_agent):
            _run_generate(variant, generation_env, sample)

        assert seen_seq_lens == [100 if run_limit is None else min(run_limit, 100)]

    def test_agent_returns_none_metadata_unchanged(self, variant, generation_env):
        generation_env.mock_server.process_fn = TwoTurnStub.process_fn
        sample = make_sample(prompt=TwoTurnStub.PROMPT)
        sample.metadata = {"instance_id": "test-123"}

        result = _run_generate(variant, generation_env, sample)

        samples = listify(result.sample)
        for s in samples:
            assert s.metadata.get("instance_id") == "test-123"
            assert "reward" not in s.metadata

    def test_session_server_identity_forwarded_to_agent_metadata(self, variant, generation_env):
        from miles.utils.test_utils import mock_tools

        generation_env.mock_server.process_fn = TwoTurnStub.process_fn

        _SESSION_KEYS = ("session_server_id", "session_server_instance_id")

        def _echo_session(metadata=None):
            metadata = metadata or {}
            return {k: metadata[k] for k in _SESSION_KEYS if k in metadata}

        mock_tools.AGENTIC_RETURN_METADATA = _echo_session
        try:
            result = _run_generate(variant, generation_env, make_sample(prompt=TwoTurnStub.PROMPT))
        finally:
            mock_tools.AGENTIC_RETURN_METADATA = None

        samples = listify(result.sample)
        (session_server_instance,) = generation_env.args.session_server_instances
        session_server_port = int(session_server_instance.addr.rsplit(":", 1)[1])
        expected_session_server_id = f"127.0.0.1:{session_server_port}"
        for s in samples:
            assert s.metadata["session_server_id"] == expected_session_server_id
            assert s.metadata["session_server_instance_id"] == f"{generation_env.args.run_uuid}-0"


class TestAgentCollectionFailure:
    @pytest.fixture(params=_AGENTIC_VARIANTS)
    def variant(self, request):
        return request.param

    @pytest.mark.parametrize(
        "collect_error",
        [
            pytest.param(asyncio.TimeoutError(), id="timeout"),
            # A broken connection to the session server is one sample's problem: in-place
            # weight updates pause generation under in-flight requests, so letting it
            # propagate takes the whole run down over a routine event.
            pytest.param(httpx.ReadError("connection closed"), id="transport"),
        ],
    )
    def test_collect_transient_failure_aborts_sample_but_other_errors_propagate(
        self, variant, generation_env, monkeypatch, caplog, collect_error
    ):
        async def fail_collect(_tracer, _input_sample, *, max_seq_len, agent_metadata=None):
            raise collect_error

        monkeypatch.setattr(
            "miles.rollout.generate_utils.openai_endpoint_utils.OpenAIEndpointTracer.collect_samples",
            fail_collect,
        )
        input_sample = make_sample(prompt=TwoTurnStub.PROMPT)
        with caplog.at_level(logging.WARNING):
            result = _run_generate(variant, generation_env, input_sample)

        [sample] = listify(result.sample)
        assert sample.status == Sample.Status.ABORTED
        assert input_sample.status == Sample.Status.PENDING
        assert "Failed collecting samples" in caplog.text

        collect_error = RuntimeError("assembly failed")
        with pytest.raises(RuntimeError, match="assembly failed"):
            _run_generate(variant, generation_env, make_sample(prompt=TwoTurnStub.PROMPT))


class TestAgentNoRecords:
    """When agent makes no model calls, generate should return an ABORTED sample."""

    @pytest.mark.parametrize("agentic_variant", _AGENTIC_VARIANTS)
    def test_no_records_returns_aborted(self, agentic_variant):
        from tests.fast.fixtures.generation_fixtures import (
            GenerateEnv,
            compute_generate_args,
            extra_argv_for_variant,
            make_args,
            with_session_server,
        )
        from miles.utils.http_utils import find_available_port
        from miles.utils.misc import SingletonMeta
        from miles.utils.test_utils.mock_sglang_server import with_mock_server

        SingletonMeta.clear_all_instances()

        with with_mock_server(
            model_name=MODEL_NAME,
            process_fn=lambda _: ProcessResult(text="unused", finish_reason="stop"),
        ) as mock_server:
            session_port = find_available_port(31000)
            noop_argv = extra_argv_for_variant(
                agentic_variant,
                custom_agent_function_path="miles.utils.test_utils.mock_tools.run_agentic_noop",
            )
            args = make_args(
                variant=agentic_variant,
                router_port=session_port,
                extra_argv=noop_argv,
            )
            with with_session_server(mock_server.url, args, port=session_port):
                args.session_server_instances = [SessionServerInstance(addr=f"127.0.0.1:{session_port}")]
                env = GenerateEnv(args=compute_generate_args(args), mock_server=mock_server)
                result = _run_generate(agentic_variant, env, make_sample(prompt=TwoTurnStub.PROMPT))

        SingletonMeta.clear_all_instances()

        [sample] = listify(result.sample)
        assert sample.status == Sample.Status.ABORTED
