from __future__ import annotations

import pytest
from tests.fast.ray.rollout.conftest import make_args, make_sample
from tests.fast.train_parallel_config_utils import make_train_parallel_config

from miles.ray.rollout.rollout_data_conversion import (
    _compute_dynamic_global_batch_size,
    postprocess_rollout_data,
    validate_compact_rollout_ids,
)
from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data, split_train_data_by_dp


class TestComputeDynamicGlobalBatchSize:
    def test_rounds_down_to_multiple_of_dp_size(self):
        args = make_args(global_batch_size=64)
        # 13 samples, dp_size=4 → floor(13/4)*4 = 12
        gbs = _compute_dynamic_global_batch_size(
            args=args, train_parallel_config=make_train_parallel_config(dp_size=4), num_samples=13
        )
        assert gbs == 12

    def test_returns_num_samples_when_already_aligned(self):
        args = make_args(global_batch_size=64)
        gbs = _compute_dynamic_global_batch_size(
            args=args, train_parallel_config=make_train_parallel_config(dp_size=4), num_samples=16
        )
        assert gbs == 16

    def test_falls_back_to_dp_size_when_below_dp_size(self):
        """When num_samples < dp_size, the rounded result is 0, which would
        produce a divide-by-zero downstream — fallback to dp_size."""
        args = make_args(global_batch_size=64)
        gbs = _compute_dynamic_global_batch_size(
            args=args, train_parallel_config=make_train_parallel_config(dp_size=4), num_samples=2
        )
        assert gbs == 4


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
    def _train_data(self, train_parallel_config, groups=None):
        args = make_args(
            use_dynamic_global_batch_size=True,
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

    @pytest.mark.parametrize(
        "groups",
        [
            None,
            [
                [
                    [make_sample(index=0, rollout_id=0)],
                    [make_sample(index=1, rollout_id=1)],
                    [make_sample(index=2, rollout_id=2)],
                ]
            ],
        ],
        ids=["multi_sample_rollout", "unaligned_single_sample_rollouts"],
    )
    def test_the_training_side_schedule_refuses_a_compact_batch(self, groups):
        """It counts samples, so it would split the batch's rollouts across steps."""
        config = make_train_parallel_config(dp_size=2)
        args, data = self._train_data(config, groups=groups)

        with pytest.raises(ValueError, match="only the rollout-side DP schedule trains"):
            split_train_data_by_dp(args, data, train_parallel_config=config)


class TestPartialGroupsOnAbortConversion:
    def _build_groups(self, *, num_groups: int, n_samples_per_prompt: int, token_len: int = 8) -> list[list]:
        groups = []
        idx = 0
        for g in range(num_groups):
            count = n_samples_per_prompt - 1 if g == 0 else n_samples_per_prompt
            group = []
            for i in range(count):
                s = make_sample(
                    index=idx,
                    group_index=g,
                    tokens=list(range(token_len)),
                    response_length=token_len // 2,
                    reward=1.0 if i == 0 else 0.0,
                )
                group.append(s)
                idx += 1
            groups.append(group)
        return groups

    def _run_pipeline(self, *, config, groups, max_tokens_per_gpu: int = 1024):
        args = make_args(
            rollout_batch_size=len(groups),
            n_samples_per_prompt=4,
            use_partial_groups_on_abort=True,
            use_dynamic_global_batch_size=True,
            use_dynamic_batch_size=True,
            max_tokens_per_gpu=max_tokens_per_gpu,
            advantage_estimator="grpo",
            rewards_normalization=True,
            grpo_std_normalization=False,
        )
        samples, metadata = postprocess_rollout_data(args=args, data=groups, train_parallel_config=config)
        data = convert_samples_to_train_data(
            args,
            samples,
            metadata=metadata,
            custom_convert_samples_to_train_data_func=None,
            custom_reward_post_process_func=None,
        )
        shards = split_train_data_by_dp(args, data, train_parallel_config=config)
        return samples, data, shards

    def test_non_compact_partial_group_keeps_trailing_healthy_groups_intact_on_multi_dp(self):
        """dp_size=8 with 31 non-compact samples (1 partial + 7 healthy groups) must not tail-trim to 24
        or split the trailing healthy group before GRPO normalization."""
        config = make_train_parallel_config(dp_size=8, supports_precomputed_schedule=True)
        groups = self._build_groups(num_groups=8, n_samples_per_prompt=4)

        samples, data, shards = self._run_pipeline(config=config, groups=groups)

        assert len(samples) == 31
        assert data["dynamic_global_batch_size"] == 31
        assert [shard["num_rollouts"] for shard in shards] == [[31]] * 8
        assert sorted(idx for shard in shards for idx in shard["sample_indices"]) == list(range(31))
        # Trailing healthy group (last 4 samples, rewards [1, 0, 0, 0]) kept intact with non-zero GRPO advantages.
        assert data["rewards"][-4:] == pytest.approx([0.75, -0.25, -0.25, -0.25])

    def test_vpp_partial_group_schedules_aligned_microbatches(self):
        """Megatron VPP (dp_size=2, pp_size=4 -> align_to=8) with 15 samples schedules all 15 samples into
        a multiple of mb_group=4 microbatches per DP rank."""
        config = make_train_parallel_config(
            dp_size=2,
            vpp_size=2,
            microbatch_group_size_per_vp_stage=4,
            supports_precomputed_schedule=True,
        )
        groups = self._build_groups(num_groups=4, n_samples_per_prompt=4, token_len=16)

        samples, data, shards = self._run_pipeline(config=config, groups=groups, max_tokens_per_gpu=1024)

        assert len(samples) == 15
        assert data["dynamic_global_batch_size"] == 15
        assert [shard["num_rollouts"] for shard in shards] == [[15], [15]]
        for shard in shards:
            assert shard["num_microbatches"][0] % 4 == 0
        assert sorted(idx for shard in shards for idx in shard["sample_indices"]) == list(range(15))

    def test_training_side_schedule_rejects_unaligned_partial_group_on_multi_dp(self):
        config = make_train_parallel_config(dp_size=4, supports_precomputed_schedule=False)
        groups = self._build_groups(num_groups=2, n_samples_per_prompt=4)

        with pytest.raises(ValueError, match="only the rollout-side DP schedule trains"):
            self._run_pipeline(config=config, groups=groups)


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
