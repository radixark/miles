from copy import deepcopy
from unittest.mock import MagicMock

import numpy
import pytest
from tests.fast.utils.output_store.test_plan import response

from miles.rollout.generate_utils.sample_utils import _merge_turns, merge_samples
from miles.utils.output_store.plan import StorePlanError
from miles.utils.types import Sample, WeightVersionSpan, WeightVersionsPerCall


@pytest.fixture
def mock_tokenizer():
    tokenizer = MagicMock()
    tokenizer.decode = lambda tokens: f"<decoded:{tokens}>"
    return tokenizer


def make_sample(
    prompt="test_prompt",
    tokens=None,
    response="",
    response_length=0,
    loss_mask=None,
    rollout_log_probs=None,
    status=Sample.Status.COMPLETED,
    label="test_label",
    reward=1.0,
    index=0,
    group_index=0,
):
    return Sample(
        prompt=prompt,
        tokens=tokens or [],
        response=response,
        response_length=response_length,
        loss_mask=loss_mask,
        rollout_log_probs=rollout_log_probs,
        status=status,
        label=label,
        reward=reward,
        index=index,
        group_index=group_index,
    )


class TestMergeSamples:
    @pytest.mark.parametrize("namespace", [None, "train:-:1"])
    def test_merge_preserves_matching_cache_namespaces(self, mock_tokenizer: MagicMock, namespace: str | None) -> None:
        """Merged turns preserve their shared cache namespace, including disabled partitioning."""
        a = make_sample(tokens=[1, 2, 10], response_length=1, loss_mask=[1])
        b = make_sample(tokens=[1, 2, 10, 20, 30], response_length=1, loss_mask=[1])
        a.kv_cache_namespace = b.kv_cache_namespace = namespace

        merged = _merge_turns([a, b], mock_tokenizer)

        assert merged.kv_cache_namespace == namespace

    @pytest.mark.parametrize("other_namespace", [None, "train:-:2"])
    def test_merge_rejects_different_cache_namespaces(
        self, mock_tokenizer: MagicMock, other_namespace: str | None
    ) -> None:
        """Turns from different cache partitions cannot be merged into one trajectory."""
        a = make_sample(tokens=[1, 2, 10], response_length=1, loss_mask=[1])
        b = make_sample(tokens=[1, 2, 10, 20, 30], response_length=1, loss_mask=[1])
        a.kv_cache_namespace = "train:-:1"
        b.kv_cache_namespace = other_namespace

        with pytest.raises(AssertionError, match="kv_cache_namespace mismatch"):
            _merge_turns([a, b], mock_tokenizer)

    @pytest.mark.parametrize(
        "media_a,media_b",
        [
            (None, None),
            (None, {"images": ["/m/1"]}),
            ({"images": ["/m/1"]}, {"images": ["/m/1"]}),
            ({"images": ["/m/1"]}, {"images": ["/m/1", "/m/2"]}),
        ],
        ids=["text", "first-image-later", "same", "one-more-image"],
    )
    def test_merge_keeps_the_later_turns_media(self, mock_tokenizer, media_a, media_b):
        """A later turn's prompt holds every earlier media item plus its new ones (session samples)."""
        a = make_sample(tokens=[1, 2, 10], response_length=1, loss_mask=[1])
        b = make_sample(tokens=[1, 2, 10, 20, 30], response_length=1, loss_mask=[1])
        a.multimodal_inputs, b.multimodal_inputs = media_a, media_b

        assert _merge_turns([a, b], mock_tokenizer).multimodal_inputs == media_b

    @pytest.mark.parametrize(
        "media_b", [None, {"images": ["/m/2"]}, {"images": []}], ids=["dropped", "replaced", "emptied"]
    )
    def test_merge_rejects_media_that_do_not_extend(self, mock_tokenizer, media_b):
        a = make_sample(tokens=[1, 2, 10], response_length=1, loss_mask=[1])
        b = make_sample(tokens=[1, 2, 10, 20, 30], response_length=1, loss_mask=[1])
        a.multimodal_inputs, b.multimodal_inputs = {"images": ["/m/1"]}, media_b

        with pytest.raises(AssertionError, match="multimodal_inputs mismatch"):
            _merge_turns([a, b], mock_tokenizer)

    def test_basic_merge(self, mock_tokenizer):
        a = make_sample(
            tokens=[1, 2, 3, 10, 11, 12],
            response="response1",
            response_length=3,
            loss_mask=[1, 1, 1],
            rollout_log_probs=[-0.1, -0.2, -0.3],
        )
        b = make_sample(
            tokens=[1, 2, 3, 10, 11, 12, 20, 21, 30, 31, 32],
            response="response2",
            response_length=3,
            loss_mask=[1, 1, 1],
            rollout_log_probs=[-0.4, -0.5, -0.6],
            status=Sample.Status.TRUNCATED,
        )

        merged = _merge_turns([a, b], mock_tokenizer)

        assert merged.tokens == b.tokens
        assert merged.response_length == 3 + 2 + 3
        assert merged.loss_mask == [1, 1, 1, 0, 0, 1, 1, 1]
        assert merged.rollout_log_probs == [-0.1, -0.2, -0.3, 0.0, 0.0, -0.4, -0.5, -0.6]
        assert merged.prompt == a.prompt
        assert merged.status == b.status
        assert merged.label == a.label
        assert merged.index == a.index
        assert merged.group_index == a.group_index
        assert "response1" in merged.response
        assert "response2" in merged.response
        assert "<decoded:[20, 21]>" in merged.response
        assert merged.rollout_store_plan is None

    def test_merge_fills_omitted_per_token_lists_without_modifying_either_input(self, mock_tokenizer):
        a = make_sample(tokens=[1, 2, 10, 11], response="r1", response_length=2)
        b = make_sample(tokens=[1, 2, 10, 11, 20, 30], response="r2", response_length=1, loss_mask=[1])
        a.metadata = {"messages": [{"role": "user", "content": "hi"}], "lifecycle": [{"turn": 0}], "k": [1]}
        b.metadata = {"messages": [{"role": "user", "content": "hi"}], "lifecycle": [{"turn": 1}], "k": [1]}
        before = (deepcopy(a), deepcopy(b))

        merged = _merge_turns([a, b], mock_tokenizer)

        assert (a, b) == before
        assert merged.loss_mask == [1, 1, 0, 1]
        assert merged.rollout_log_probs == [0.0, 0.0, 0.0, 0.0]
        assert merged.metadata == {
            "k": [1],
            "lifecycle": [{"turn": 0}, {"turn": 1}],
            "messages": b.metadata["messages"],
        }
        merged.metadata["k"].append(2)
        assert a.metadata["k"] == [1]

    def test_merge_concatenates_weight_versions_per_call(self, mock_tokenizer):
        """Merging concatenates per-call entries; spans are unchanged since the token space is shared."""
        a = make_sample(
            tokens=[1, 2, 3, 10, 11, 12],
            response="response1",
            response_length=3,
            loss_mask=[1, 1, 1],
            rollout_log_probs=[-0.1, -0.2, -0.3],
        )
        a.weight_versions = [WeightVersionsPerCall(spans=[WeightVersionSpan("v1", 3, 6)])]
        b = make_sample(
            tokens=[1, 2, 3, 10, 11, 12, 20, 21, 30, 31, 32],
            response="response2",
            response_length=3,
            loss_mask=[1, 1, 1],
            rollout_log_probs=[-0.4, -0.5, -0.6],
        )
        b.weight_versions = [WeightVersionsPerCall(spans=[WeightVersionSpan("v2", 8, 11)])]

        merged = _merge_turns([a, b], mock_tokenizer)

        assert merged.weight_versions == [
            WeightVersionsPerCall(spans=[WeightVersionSpan("v1", 3, 6)]),
            WeightVersionsPerCall(spans=[WeightVersionSpan("v2", 8, 11)]),
        ]
        merged.validate()

    def test_merge_preserves_each_calls_engine_prompt_boundary(self, mock_tokenizer: MagicMock) -> None:
        """Turn assembly keeps distinct expanded prompt lengths while output spans share sample coordinates."""
        a = make_sample(tokens=[1, 2, 10], response_length=1, loss_mask=[1])
        b = make_sample(tokens=[1, 2, 10, 20, 30], response_length=1, loss_mask=[1])
        a.weight_versions = [
            WeightVersionsPerCall(
                spans=[WeightVersionSpan("2", 2, 3)],
                prefill_spans=[WeightVersionSpan("1", 0, 33)],
                output_start=2,
                prompt_tokens=33,
            )
        ]
        b.weight_versions = [
            WeightVersionsPerCall(
                spans=[WeightVersionSpan("3", 4, 5)],
                prefill_spans=[WeightVersionSpan("2", 0, 35)],
                output_start=4,
                prompt_tokens=35,
            )
        ]

        merged = _merge_turns([a, b], mock_tokenizer)
        merged.validate()

        assert merged.weight_versions == a.weight_versions + b.weight_versions

    def test_merge_preserves_the_shared_trainer_model_id(self, mock_tokenizer: MagicMock) -> None:
        """Merging turns from one trainer preserves their shared policy identity."""
        a = make_sample(tokens=[1, 2, 10], response_length=1, loss_mask=[1])
        b = make_sample(tokens=[1, 2, 10, 20, 30], response_length=1, loss_mask=[1])
        a.trainer_model_id = "policy-a"
        b.trainer_model_id = "policy-a"

        merged = _merge_turns([a, b], mock_tokenizer)

        assert merged.trainer_model_id == "policy-a"

    def test_merge_preserves_the_shared_max_response_len(self, mock_tokenizer: MagicMock) -> None:
        """Merging turns of one sample keeps its per-sample response budget."""
        a = make_sample(tokens=[1, 2, 10], response_length=1, loss_mask=[1])
        b = make_sample(tokens=[1, 2, 10, 20, 30], response_length=1, loss_mask=[1])
        a.max_response_len = 64
        b.max_response_len = 64

        merged = _merge_turns([a, b], mock_tokenizer)

        assert merged.max_response_len == 64

    def test_merge_rejects_turns_from_different_trainer_models(self, mock_tokenizer: MagicMock) -> None:
        """Merging turns from different trainers rejects the cross-policy trajectory."""
        a = make_sample(tokens=[1, 2, 10], response_length=1, loss_mask=[1])
        b = make_sample(tokens=[1, 2, 10, 20, 30], response_length=1, loss_mask=[1])
        a.trainer_model_id = "policy-a"
        b.trainer_model_id = "policy-b"

        with pytest.raises(AssertionError, match="trainer_model_id mismatch"):
            _merge_turns([a, b], mock_tokenizer)

    def test_merge_preserves_indexer_topk_from_final_sample(self, mock_tokenizer):
        a = make_sample(
            tokens=[1, 2, 10],
            response_length=1,
            loss_mask=[1],
            rollout_log_probs=[-0.1],
        )
        b = make_sample(
            tokens=[1, 2, 10, 20, 30],
            response_length=1,
            loss_mask=[1],
            rollout_log_probs=[-0.2],
        )
        a.rollout_indexer_topk = numpy.zeros((2, 2, 3), dtype=numpy.int32)
        b.rollout_indexer_topk = numpy.ones((4, 2, 3), dtype=numpy.int32)

        merged = _merge_turns([a, b], mock_tokenizer)

        numpy.testing.assert_array_equal(merged.rollout_indexer_topk, b.rollout_indexer_topk)

    def test_loss_mask_none_defaults_to_all_ones(self, mock_tokenizer):
        a = make_sample(
            tokens=[1, 2, 10],
            response_length=1,
            loss_mask=None,
            rollout_log_probs=None,
        )
        b = make_sample(
            tokens=[1, 2, 10, 20, 30],
            response_length=1,
            loss_mask=None,
            rollout_log_probs=None,
        )

        merged = _merge_turns([a, b], mock_tokenizer)

        assert merged.loss_mask == [1, 0, 1]
        assert merged.rollout_log_probs == [0.0, 0.0, 0.0]

    def test_tokens_prefix_mismatch_raises(self, mock_tokenizer):
        a = make_sample(
            tokens=[1, 2, 3],
            response_length=1,
            loss_mask=[1],
        )
        b = make_sample(
            tokens=[1, 2, 99, 20, 30],
            response_length=1,
            loss_mask=[1],
        )

        with pytest.raises(AssertionError, match="b.tokens must start with a.tokens"):
            _merge_turns([a, b], mock_tokenizer)

    def test_field_mismatch_raises(self, mock_tokenizer):
        a = make_sample(
            tokens=[1, 2, 10],
            response_length=1,
            loss_mask=[1],
            index=0,
        )
        b = make_sample(
            tokens=[1, 2, 10, 20, 30],
            response_length=1,
            loss_mask=[1],
            index=1,
        )

        with pytest.raises(AssertionError, match="index mismatch"):
            _merge_turns([a, b], mock_tokenizer)

    def test_obs_len_invalid_raises(self, mock_tokenizer):
        a = make_sample(
            tokens=[1, 2, 10],
            response_length=1,
            loss_mask=[1],
        )
        b = make_sample(
            tokens=[1, 2, 10, 30],
            response_length=1,
            loss_mask=[1],
        )

        with pytest.raises(AssertionError, match="obs_len must be > 0"):
            _merge_turns([a, b], mock_tokenizer)

    def test_sample_validate_fails_raises(self, mock_tokenizer):
        a = make_sample(
            tokens=[1, 2, 10, 11],
            response_length=2,
            loss_mask=[1],
        )
        b = make_sample(
            tokens=[1, 2, 10, 11, 20, 30],
            response_length=1,
            loss_mask=[1],
        )

        with pytest.raises(AssertionError, match="loss_mask length"):
            _merge_turns([a, b], mock_tokenizer)

    def test_merge_sample_pair_routed_experts_gap_raises_clear_error(self, mock_tokenizer):
        # An aborted turn omits routed_experts; merging a routed turn into it must
        # raise a clear assertion rather than an AttributeError on None.shape.
        a = make_sample(tokens=[1, 2, 10], response_length=1, loss_mask=[1])
        b = make_sample(tokens=[1, 2, 10, 20, 30], response_length=1, loss_mask=[1])
        a.rollout_routed_experts = numpy.zeros((2, 2, 3), dtype=numpy.int32)
        b.rollout_routed_experts = None

        with pytest.raises(AssertionError, match="a has rollout_routed_experts but b does not"):
            _merge_turns([a, b], mock_tokenizer)

    def test_merge_samples_stops_at_routing_gap(self, mock_tokenizer):
        # merge_samples should keep the last fully-captured turn when a later turn
        # lacks the replay payload, instead of crashing while extending into it.
        t0 = make_sample(tokens=[1, 2, 10], response_length=1, loss_mask=[1])
        t1 = make_sample(
            tokens=[1, 2, 10, 20, 30],
            response_length=1,
            loss_mask=[1],
            status=Sample.Status.TRUNCATED,
        )
        t0.rollout_routed_experts = numpy.zeros((2, 2, 3), dtype=numpy.int32)
        t1.rollout_routed_experts = None

        merged = merge_samples([t0, t1], mock_tokenizer)

        assert merged is t0
        assert merged.tokens == t0.tokens
        assert merged.rollout_routed_experts is not None

    def test_merge_puts_the_observation_between_the_turns_store_plans(self, mock_tokenizer):
        a = make_sample(tokens=[1, 2, 10], response_length=1, loss_mask=[1])
        b = make_sample(tokens=[1, 2, 10, 20, 30], response_length=1, loss_mask=[1])
        a.rollout_store_plan = response("a", prompt=2, output=1)
        b.rollout_store_plan = response("b", prompt=4, output=1)

        merged = _merge_turns([a, b], mock_tokenizer)

        assert merged.rollout_store_plan == a.rollout_store_plan.merge_turn(b.rollout_store_plan, observation_tokens=1)
        merged.validate()

    @pytest.mark.parametrize("planned", ["first", "second"])
    def test_merge_rejects_a_turn_without_a_store_plan(self, mock_tokenizer, planned):
        # A session's turns either all use the output store or none does; a mix fails instead of stopping early.
        a = make_sample(tokens=[1, 2, 10], response_length=1, loss_mask=[1])
        b = make_sample(tokens=[1, 2, 10, 20, 30], response_length=1, loss_mask=[1])
        if planned == "first":
            a.rollout_store_plan = response("a", prompt=2, output=1)
        else:
            b.rollout_store_plan = response("b", prompt=4, output=1)

        with pytest.raises(StorePlanError, match="with output store data and one without"):
            merge_samples([a, b], mock_tokenizer)

    def test_merge_samples_extends_truncated_turn(self, mock_tokenizer):
        # The next prompt starts with the closer after the cut turn's sampled
        # tokens: the cut turn still trains, the closer is observation.
        cut = make_sample(
            tokens=[1, 2, 10, 11],
            response_length=2,
            loss_mask=[1, 1],
            rollout_log_probs=[-0.1, -0.2],
            status=Sample.Status.TRUNCATED,
        )
        closer_and_next_prompt = [90, 91, 20]
        nxt = make_sample(
            tokens=[1, 2, 10, 11, *closer_and_next_prompt, 30],
            response_length=1,
            loss_mask=[1],
            rollout_log_probs=[-0.3],
        )

        merged = merge_samples([cut, nxt], mock_tokenizer)

        assert merged.tokens == nxt.tokens
        assert merged.loss_mask == [1, 1, 0, 0, 0, 1]
        assert merged.rollout_log_probs == [-0.1, -0.2, 0.0, 0.0, 0.0, -0.3]
        assert merged.status == Sample.Status.COMPLETED

    def test_merge_samples_stops_after_aborted_turn(self, mock_tokenizer):
        aborted = make_sample(tokens=[1, 2, 10], response_length=1, loss_mask=[1], status=Sample.Status.ABORTED)
        nxt = make_sample(tokens=[1, 2, 10, 20, 30], response_length=1, loss_mask=[1])

        assert merge_samples([aborted, nxt], mock_tokenizer) is aborted

    def test_a_long_trajectory_merges_in_one_pass_as_turn_by_turn(self, mock_tokenizer):
        from miles.utils.sampling_mask import RolloutSamplingMask

        rng, k, turns, tokens = numpy.random.default_rng(0), 4, [], [1, 2, 3]
        for turn in range(9):
            if turn:
                tokens = tokens + [int(x) for x in rng.integers(100, 200, int(rng.integers(1, 4)))]
            output = [int(x) for x in rng.integers(200, 300, int(rng.integers(1, 5)))]
            tokens = tokens + output
            supports = [
                [token, *(int(x) for x in rng.integers(300, 400, int(rng.integers(0, k))))] for token in output
            ]
            sample = make_sample(
                tokens=list(tokens),
                response=f"r{turn}",
                response_length=len(output),
                loss_mask=[1] * len(output),
                rollout_log_probs=[float(x) for x in rng.normal(size=len(output))],
            )
            sample.weight_versions = [
                WeightVersionsPerCall(spans=[WeightVersionSpan(f"v{turn}", len(tokens) - len(output), len(tokens))])
            ]
            sample.metadata = {"lifecycle": {"turn": turn}, "messages": [{"role": "assistant", "content": f"r{turn}"}]}
            sample.spec_info = Sample.SpecInfo(spec_num_correct_drafts=turn, completion_tokens=len(output))
            sample.prefix_cache_info = Sample.PrefixCacheInfo(cached_tokens=turn, total_prompt_tokens=len(tokens))
            sample.rollout_sampling_mask = RolloutSamplingMask.from_mask_list(supports)
            sample.rollout_topk_token_ids = numpy.full((len(output), k), -1, dtype=numpy.int32)
            sample.rollout_topk_log_probs = numpy.full((len(output), k), -numpy.inf, dtype=numpy.float32)
            for row, support in enumerate(supports):
                sample.rollout_topk_token_ids[row, : len(support)] = support
                sample.rollout_topk_log_probs[row, : len(support)] = rng.normal(size=len(support))
            turns.append(sample)

        expected = turns[0]
        for turn in turns[1:]:
            expected = _merge_turns([expected, turn], mock_tokenizer)
        merged = merge_samples(turns, mock_tokenizer)

        assert (merged.tokens, merged.response, merged.response_length) == (
            expected.tokens,
            expected.response,
            expected.response_length,
        )
        assert (merged.loss_mask, merged.rollout_log_probs) == (expected.loss_mask, expected.rollout_log_probs)
        assert (merged.weight_versions, merged.metadata, merged.spec_info, merged.prefix_cache_info) == (
            expected.weight_versions,
            expected.metadata,
            expected.spec_info,
            expected.prefix_cache_info,
        )
        for got, want in zip(
            merged.rollout_sampling_mask._as_tensors(), expected.rollout_sampling_mask._as_tensors(), strict=True
        ):
            numpy.testing.assert_array_equal(got.numpy(), want.numpy())
        numpy.testing.assert_array_equal(merged.rollout_topk_token_ids, expected.rollout_topk_token_ids)
        numpy.testing.assert_array_equal(merged.rollout_topk_log_probs, expected.rollout_topk_log_probs)
