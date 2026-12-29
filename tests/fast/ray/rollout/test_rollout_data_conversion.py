from __future__ import annotations

import pytest
from tests.fast.ray.rollout.conftest import make_args, make_sample
from tests.fast.train_parallel_config_utils import make_train_parallel_config

from miles.ray.rollout.rollout_data_conversion import (
    _compute_dynamic_global_batch,
    postprocess_rollout_data,
    validate_compact_rollout_ids,
)
from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data, split_train_data_by_dp


class TestComputeDynamicGlobalBatchSize:
    def test_rounds_down_to_multiple_of_dp_size(self):
        args = make_args(global_batch_size=64)
        # 13 samples, dp_size=4 → floor(13/4)*4 = 12
        batch = _compute_dynamic_global_batch(
            args=args, train_parallel_config=make_train_parallel_config(dp_size=4), num_samples=13
        )
        assert batch.global_batch_size == 12

    def test_returns_num_samples_when_already_aligned(self):
        args = make_args(global_batch_size=64)
        batch = _compute_dynamic_global_batch(
            args=args, train_parallel_config=make_train_parallel_config(dp_size=4), num_samples=16
        )
        assert batch.global_batch_size == 16

    def test_falls_back_to_dp_size_when_below_dp_size(self):
        """When num_samples < dp_size, the rounded result is 0, which would
        produce a divide-by-zero downstream — fallback to dp_size."""
        args = make_args(global_batch_size=64)
        batch = _compute_dynamic_global_batch(
            args=args, train_parallel_config=make_train_parallel_config(dp_size=4), num_samples=2
        )
        assert batch.global_batch_size == 4

    @pytest.mark.parametrize(
        ("num_samples", "dp_size", "steps", "expected_gbs", "expected_steps"),
        [
            (80, 1, 1, 80, 1),  # one step over everything (the default)
            (63, 1, 2, 31, 2),  # 2 steps, 1 sample dropped
            (64, 1, 2, 32, 2),
            (80, 1, 2, 40, 2),
            (73, 1, 4, 18, 4),  # 4 steps, 1 sample dropped
            (73, 2, 2, 36, 2),  # rounded down to a multiple of dp_size
            # rounded down, the batch fits more than `steps` times: the extra batches are dropped
            (7, 2, 2, 2, 2),
            (31, 8, 2, 8, 2),
            (48, 16, 2, 16, 2),
            (63, 16, 2, 16, 2),
            (40, 4, 4, 8, 4),
            (3, 2, 2, 2, 1),  # too few samples: one sample per DP rank, one step
            (1, 2, 1, 2, 0),  # fewer samples than DP ranks: no step (the trim refuses it)
        ],
    )
    def test_splits_samples_into_the_requested_steps(self, num_samples, dp_size, steps, expected_gbs, expected_steps):
        args = make_args(global_batch_size=64, dynamic_global_batch_steps=steps)
        batch = _compute_dynamic_global_batch(
            args=args, train_parallel_config=make_train_parallel_config(dp_size=dp_size), num_samples=num_samples
        )
        assert batch == (expected_gbs, expected_steps)
        assert num_samples - batch.global_batch_size * batch.num_steps < steps * dp_size


class TestPostprocessRolloutData:
    def test_aligned_input_passes_through_unchanged(self):
        """Happy path: len(data) % global_batch_size == 0 → no trim, no metadata."""
        args = make_args(global_batch_size=4, disable_rollout_trim_samples=False, use_dynamic_global_batch_size=False)
        data = [make_sample(index=i) for i in range(8)]
        out, meta = postprocess_rollout_data(
            args=args, data=data, train_parallel_config=make_train_parallel_config(dp_size=1)
        )
        assert len(out) == 8
        assert meta == {}

    def test_unaligned_input_is_trimmed_to_multiple(self):
        """len % gbs != 0 → trim down to multiple. Tail samples are dropped."""
        args = make_args(global_batch_size=4, disable_rollout_trim_samples=False, use_dynamic_global_batch_size=False)
        data = [make_sample(index=i) for i in range(11)]
        out, meta = postprocess_rollout_data(
            args=args, data=data, train_parallel_config=make_train_parallel_config(dp_size=1)
        )
        assert len(out) == 8
        assert meta == {}

    def test_disable_rollout_trim_samples_keeps_unaligned_data(self):
        """With trim disabled, leave length as-is even if not divisible."""
        args = make_args(global_batch_size=4, disable_rollout_trim_samples=True, use_dynamic_global_batch_size=False)
        data = [make_sample(index=i) for i in range(11)]
        out, _meta = postprocess_rollout_data(
            args=args, data=data, train_parallel_config=make_train_parallel_config(dp_size=1)
        )
        assert len(out) == 11

    def test_raises_when_trim_would_produce_zero_samples(self):
        """5 samples, gbs=64 → trim_len=0 → can't proceed."""
        args = make_args(global_batch_size=64, disable_rollout_trim_samples=False, use_dynamic_global_batch_size=False)
        with pytest.raises(ValueError, match="Not enough samples"):
            postprocess_rollout_data(
                args=args, data=[make_sample()] * 5, train_parallel_config=make_train_parallel_config(dp_size=1)
            )

    def test_dynamic_batch_size_computed_and_recorded_in_metadata(self):
        """When use_dynamic_global_batch_size=True, the function recomputes gbs
        from the actual sample count and records it in metadata."""
        args = make_args(global_batch_size=64, disable_rollout_trim_samples=False, use_dynamic_global_batch_size=True)
        data = [make_sample(index=i) for i in range(10)]
        out, meta = postprocess_rollout_data(
            args=args, data=data, train_parallel_config=make_train_parallel_config(dp_size=2)
        )
        # Dynamic gbs = floor(10/2)*2 = 10
        assert meta["dynamic_global_batch_size"] == 10
        assert len(out) == 10

    def test_dynamic_batch_size_with_two_steps_trims_to_two_global_batches(self):
        args = make_args(
            global_batch_size=None,
            disable_rollout_trim_samples=False,
            use_dynamic_global_batch_size=True,
            dynamic_global_batch_steps=2,
        )
        data = [make_sample(index=i) for i in range(11)]
        out, meta = postprocess_rollout_data(
            args=args, data=data, train_parallel_config=make_train_parallel_config(dp_size=2)
        )
        # gbs = floor(11 / (2 * 2)) * 2 = 4; two steps of 4, 3 samples trimmed
        assert meta["dynamic_global_batch_size"] == 4
        assert len(out) == 8

    @pytest.mark.parametrize(
        ("num_samples", "dp_size", "expected_gbs", "expected_kept"),
        [
            (7, 2, 2, 4),  # a batch of 2 fits 3 times; the third is dropped
            (31, 8, 8, 16),
            (48, 16, 16, 32),
            (63, 16, 16, 32),
            (64, 16, 32, 64),
            (72, 16, 32, 64),
            (3, 2, 2, 2),  # too few samples for 2 steps of one sample per DP rank: one step
        ],
    )
    def test_dynamic_batch_trains_at_most_the_requested_steps(self, num_samples, dp_size, expected_gbs, expected_kept):
        args = make_args(
            global_batch_size=64,
            disable_rollout_trim_samples=False,
            use_dynamic_global_batch_size=True,
            dynamic_global_batch_steps=2,
        )
        data = [make_sample(index=i) for i in range(num_samples)]
        out, meta = postprocess_rollout_data(
            args=args, data=data, train_parallel_config=make_train_parallel_config(dp_size=dp_size)
        )
        assert meta["dynamic_global_batch_size"] == expected_gbs
        assert len(out) == expected_kept
        # the trainer runs one step per global batch: len(out) // dp_size local samples, gbs // dp_size per step
        assert len(out) // expected_gbs <= 2

    @pytest.mark.parametrize("steps", [1, 2])
    def test_an_empty_rollout_passes_through_untrimmed(self, steps):
        """An empty rollout is not trimmed, as before --dynamic-global-batch-steps existed."""
        args = make_args(
            global_batch_size=64,
            disable_rollout_trim_samples=False,
            use_dynamic_global_batch_size=True,
            dynamic_global_batch_steps=steps,
        )
        out, meta = postprocess_rollout_data(
            args=args, data=[], train_parallel_config=make_train_parallel_config(dp_size=2)
        )
        assert out == []
        assert meta["dynamic_global_batch_size"] == 2

    def test_flattens_nested_list_of_lists(self):
        """The function supports list[list[Sample]] input by flattening."""
        args = make_args(global_batch_size=2, disable_rollout_trim_samples=True, use_dynamic_global_batch_size=False)
        nested = [[make_sample(index=0), make_sample(index=1)], [make_sample(index=2)]]
        out, _meta = postprocess_rollout_data(
            args=args, data=nested, train_parallel_config=make_train_parallel_config(dp_size=1)
        )
        assert len(out) == 3

    @pytest.mark.parametrize("compact_first", [False, True])
    def test_flattens_groups_that_mix_single_turn_and_compact_rollouts(self, compact_first):
        """A mixed-dataset batch holds bare samples next to compact `list[Sample]` rollouts; every
        sample must come out flat, whichever kind the first group is."""
        args = make_args(global_batch_size=4, disable_rollout_trim_samples=False, use_dynamic_global_batch_size=False)
        single_turn_group = [make_sample(index=0), make_sample(index=1)]
        compact_group = [
            [make_sample(index=2, rollout_id=2), make_sample(index=3, rollout_id=2)],
            [make_sample(index=4, rollout_id=4)],
        ]
        groups = [compact_group, single_turn_group] if compact_first else [single_turn_group, compact_group]

        out, _meta = postprocess_rollout_data(
            args=args, data=groups, train_parallel_config=make_train_parallel_config(dp_size=1)
        )

        assert all(not isinstance(sample, list) for sample in out)
        # one compact rollout makes the batch rollout-scheduled, so 5 rows are not trimmed to 4
        assert sorted(sample.index for sample in out) == [0, 1, 2, 3, 4]


class TestCompactDynamicGlobalBatchSize:
    def _train_data(self, train_parallel_config, groups=None, dynamic_global_batch_steps=1):
        args = make_args(
            use_dynamic_global_batch_size=True,
            dynamic_global_batch_steps=dynamic_global_batch_steps,
            use_dynamic_batch_size=True,
            max_tokens_per_gpu=1024,
            rewards_normalization=False,
        )
        if groups is None:
            groups = [
                [
                    [make_sample(index=0, rollout_id=0), make_sample(index=1, rollout_id=0)],
                    [make_sample(index=2, rollout_id=2)],
                ],
                [make_sample(index=3), make_sample(index=4)],
            ]
        samples, metadata = postprocess_rollout_data(
            args=args, data=groups, train_parallel_config=train_parallel_config
        )
        data = convert_samples_to_train_data(
            args,
            samples,
            metadata=metadata,
            custom_convert_samples_to_train_data_func=None,
            custom_reward_post_process_func=None,
        )
        return args, data

    def test_a_compact_batch_trains_every_rollout_in_one_step(self):
        config = make_train_parallel_config(dp_size=2, supports_precomputed_schedule=True)
        args, data = self._train_data(config)

        shards = split_train_data_by_dp(args, data, train_parallel_config=config)

        assert data["dynamic_global_batch_size"] == 4
        assert [shard["num_rollouts"] for shard in shards] == [[4], [4]]
        assert sorted(index for shard in shards for index in shard["sample_indices"]) == [0, 1, 2, 3, 4]

    def test_more_than_one_step_is_refused_for_a_compact_batch(self):
        """A compact batch trains as one step, so a larger step count would be silently ignored."""
        config = make_train_parallel_config(dp_size=2, supports_precomputed_schedule=True)

        with pytest.raises(ValueError, match="--dynamic-global-batch-steps 2 does not apply to compact rollouts"):
            self._train_data(config, dynamic_global_batch_steps=2)

    @pytest.mark.parametrize(
        ("groups", "message"),
        [
            (None, "a compact batch .5 rows over 4 rollouts. trains only through the rollout-side DP schedule"),
            (
                [
                    [
                        [make_sample(index=0, rollout_id=0)],
                        [make_sample(index=1, rollout_id=1)],
                        [make_sample(index=2, rollout_id=2)],
                    ]
                ],
                "3 rollouts, which do not divide over dp_size=2; only the rollout-side DP schedule trains",
            ),
        ],
        ids=["multi_sample_rollout", "unaligned_single_sample_rollouts"],
    )
    def test_the_training_side_schedule_refuses_a_compact_batch(self, groups, message):
        """It counts samples, so it would split the batch's rollouts across steps."""
        config = make_train_parallel_config(dp_size=2)
        args, data = self._train_data(config, groups=groups)

        with pytest.raises(ValueError, match=f"{message}.*does not support a precomputed schedule"):
            split_train_data_by_dp(args, data, train_parallel_config=config)


class TestValidateRolloutIdAnnotated:
    def test_compact_siblings_next_to_a_bare_sample_are_still_validated(self):
        """A bare sample first in a mixed-dataset group used to skip the check for the compact list after it."""
        group = [make_sample(index=0), [make_sample(index=1), make_sample(index=2)]]
        with pytest.raises(AssertionError, match="rollout_id is unset"):
            validate_compact_rollout_ids([group])

    def test_flat_list_skips_validation(self):
        """Depth-1 leaf (flat list[Sample]) is the default rollout shape — no rollout_id required."""
        validate_compact_rollout_ids([make_sample(index=i) for i in range(4)])

    def test_default_nested_shape_skips_validation(self):
        """list[list[Sample]] (prompt x rollout): leaf at depth 1 — no rollout_id required."""
        validate_compact_rollout_ids([[make_sample(index=0), make_sample(index=1)]])

    def test_compact_shape_requires_rollout_id(self):
        """list[list[list[Sample]]]: leaf at depth 2 with >1 sibling requires rollout_id."""
        compact = [[[make_sample(index=0), make_sample(index=1)]]]
        with pytest.raises(AssertionError, match="rollout_id is unset"):
            validate_compact_rollout_ids(compact)

    def test_compact_shape_siblings_must_share_rollout_id(self):
        a, b = make_sample(index=0), make_sample(index=1)
        a.rollout_id, b.rollout_id = 7, 8
        with pytest.raises(AssertionError, match="share rollout_id"):
            validate_compact_rollout_ids([[[a, b]]])

    def test_compact_shape_valid_when_annotated(self):
        a, b = make_sample(index=0), make_sample(index=1)
        a.rollout_id = b.rollout_id = 7
        validate_compact_rollout_ids([[[a, b]]])

    def test_compact_singleton_leaf_needs_no_annotation(self):
        """A single-sample leaf at depth >= 2 is unambiguous — no rollout_id required."""
        validate_compact_rollout_ids([[[make_sample(index=0)]]])
