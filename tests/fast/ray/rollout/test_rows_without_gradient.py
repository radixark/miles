from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles import platforms
from miles.backends.training_utils.data.rollout import DataIterator
from miles.backends.training_utils.loss import objective as objective_module
from miles.backends.training_utils.loss.objective import count_loss_tokens, loss_function
from miles.backends.training_utils.metrics import log_utils
from miles.backends.training_utils.torch_native import actor as torch_native_actor
from miles.backends.training_utils.torch_native.actor import _count_step_loss_tokens
from miles.ray.rollout.train_data_conversion import (
    ROLLOUT_DATA_VALUE_SPEC,
    _rows_of_training_side_schedule,
    _rows_without_gradient,
    split_train_data_by_dp,
    split_train_data_by_dp_raw,
    split_train_data_by_dp_scheduled_raw,
)
from miles.utils.arguments import _sample_without_loss_has_no_gradient, _trainer_args, _zero_advantage_has_no_gradient
from miles.utils.dp_schedule import TrainParallelConfig, build_dp_schedule
from miles.utils.object_store import ValueSpec


def _policy_gradient_args(**overrides) -> SimpleNamespace:
    values = dict(
        loss_type="policy_loss",
        advantage_estimator="grpo",
        kl_coef=0,
        use_opd=False,
        normalize_advantages=False,
        entropy_coef=0,
        use_kl_loss=False,
        custom_tis_function_path=None,
        custom_pg_loss_reducer_function_path=None,
        calculate_per_token_loss=False,
        enable_mtp_training=False,
        custom_model_provider_path=None,
        delay_split_train_data_by_dp=False,
        enable_witness=False,
        enable_sample_ownership_checker=False,
        log_correct_samples=False,
        train_backend="fsdp",
        expert_model_parallel_size=1,
        titan_moe_capacity_factor=None,
    )
    return SimpleNamespace(**{**values, **overrides})


_MEGATRON_ROUTER_ARGS = dict(
    train_backend="megatron",
    moe_aux_loss_coeff=0.0,
    moe_z_loss_coeff=None,
    moe_router_enable_expert_bias=False,
    moe_router_bias_update_rate=1e-3,
    dsa_indexer_loss_coeff=None,
)


class TestSampleWithoutLossHasNoGradient:
    @pytest.mark.parametrize(
        "override",
        [
            {},
            _MEGATRON_ROUTER_ARGS,
            {"delay_split_train_data_by_dp": True},
            {"calculate_per_token_loss": True},
            {"train_backend": "torchtitan", "calculate_per_token_loss": True},
            {"train_backend": "torchtitan", "expert_model_parallel_size": 4, "titan_moe_capacity_factor": 4.0},
            {"train_backend": "torchtitan", "expert_model_parallel_size": 4, "titan_moe_capacity_factor": 5.0},
        ],
    )
    def test_a_sample_the_loss_ignores_gets_no_gradient_from_a_plain_forward(self, override: dict) -> None:
        assert _sample_without_loss_has_no_gradient(_policy_gradient_args(**override))

    @pytest.mark.parametrize(
        "override",
        [
            {"enable_mtp_training": True},
            {"custom_model_provider_path": "pkg.fn"},
            {"loss_type": "custom_loss"},
            {"custom_tis_function_path": "pkg.fn"},
            {"custom_pg_loss_reducer_function_path": "pkg.fn"},
            {"delay_split_train_data_by_dp": True, "enable_witness": True},
            {"delay_split_train_data_by_dp": True, "enable_sample_ownership_checker": True},
            {"log_correct_samples": True},
            {"train_backend": "torchtitan", "expert_model_parallel_size": 4, "titan_moe_capacity_factor": 2.0},
            {"train_backend": "torchtitan", "expert_model_parallel_size": 4, "titan_moe_capacity_factor": 3.5},
            {**_MEGATRON_ROUTER_ARGS, "calculate_per_token_loss": True},
            {**_MEGATRON_ROUTER_ARGS, "moe_aux_loss_coeff": 1e-3},
            {**_MEGATRON_ROUTER_ARGS, "moe_aux_loss_coeff": [0.0, 1e-3]},
            {**_MEGATRON_ROUTER_ARGS, "moe_z_loss_coeff": 1e-3},
            {**_MEGATRON_ROUTER_ARGS, "moe_router_enable_expert_bias": True},
            {**_MEGATRON_ROUTER_ARGS, "dsa_indexer_loss_coeff": 1e-2},
        ],
    )
    def test_a_forward_that_feeds_anything_but_the_loss_keeps_the_sample_in_training(self, override: dict) -> None:
        """Each of these trains or counts on every forwarded token, or allocates per-row state before the split,
        and each also keeps a zero-advantage sample."""
        args = _policy_gradient_args(**override)

        assert not _sample_without_loss_has_no_gradient(args)
        assert not _zero_advantage_has_no_gradient(args)

    def test_an_expert_bias_that_never_updates_counts_no_tokens(self) -> None:
        args = _policy_gradient_args(
            **{**_MEGATRON_ROUTER_ARGS, "moe_router_enable_expert_bias": True, "moe_router_bias_update_rate": 0}
        )

        assert _sample_without_loss_has_no_gradient(args)


class TestZeroAdvantageHasNoGradient:
    def test_a_pure_policy_gradient_loss_ignores_a_zero_advantage_sample(self) -> None:
        assert _zero_advantage_has_no_gradient(_policy_gradient_args())

    @pytest.mark.parametrize(
        "override",
        [
            {"entropy_coef": 0.01},
            {"use_kl_loss": True},
            {"kl_coef": 0.1},
            {"use_opd": True},
            {"normalize_advantages": True},
            {"advantage_estimator": "ppo"},
            {"loss_type": "sft_loss"},
        ],
    )
    def test_any_term_or_rescaling_outside_the_advantage_keeps_the_sample_in_training(self, override: dict) -> None:
        """Each of these gives a zero-advantage sample a gradient, changes what its advantage is, or changes
        the loss normalizer when the sample is left out."""
        assert not _zero_advantage_has_no_gradient(_policy_gradient_args(**override))

    def test_each_trainer_is_judged_with_its_own_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The rollout side splits every trainer's data the same way, so one policy's KL loss keeps the rows."""
        trainers = [SimpleNamespace(overrides={}), SimpleNamespace(overrides={"use_kl_loss": True})]
        monkeypatch.setattr(
            "miles.utils.arguments.resolve_megatron_config", lambda args, base_args: SimpleNamespace(trainers=trainers)
        )
        args = _policy_gradient_args(**_MEGATRON_ROUTER_ARGS, megatron_config="config")

        assert [_zero_advantage_has_no_gradient(trainer) for trainer in _trainer_args(args)] == [True, False]


class TestRowsWithoutGradient:
    _DATA = {
        "loss_masks": [[1, 1], [0, 0], [1, 0], [1, 1]],
        "rewards": [0.5, 0.5, 0.0, -0.5],
    }

    def test_rows_with_no_loss_token_or_a_zero_advantage_are_left_out(self) -> None:
        args = SimpleNamespace(
            sample_without_loss_has_no_gradient=True,
            zero_advantage_has_no_gradient=True,
            enable_sample_ownership_checker=False,
        )

        assert _rows_without_gradient(args, self._DATA) == {1, 2}

    @pytest.mark.parametrize("output_counts, expected", [([1, 1, 1, 1], {1, 2}), ([1, 2, 2, 1], frozenset())])
    def test_the_ownership_checker_keeps_every_row_when_a_source_has_several_outputs(
        self, output_counts: list[int], expected: set[int]
    ) -> None:
        """The checker needs each source's outputs all trained or all dropped, which a row-wise cut can break."""
        args = SimpleNamespace(
            sample_without_loss_has_no_gradient=True,
            zero_advantage_has_no_gradient=True,
            enable_sample_ownership_checker=True,
        )

        assert _rows_without_gradient(args, {**self._DATA, "lineage_output_counts": output_counts}) == expected

    def test_a_loss_with_other_terms_only_leaves_out_rows_with_no_loss_token(self) -> None:
        args = SimpleNamespace(
            sample_without_loss_has_no_gradient=True,
            zero_advantage_has_no_gradient=False,
            enable_sample_ownership_checker=False,
        )

        assert _rows_without_gradient(args, self._DATA) == {1}

    def test_a_forward_with_other_gradient_sources_leaves_no_row_out(self) -> None:
        args = SimpleNamespace(sample_without_loss_has_no_gradient=False, zero_advantage_has_no_gradient=False)

        assert _rows_without_gradient(args, self._DATA) == frozenset()

    def test_a_precomputed_advantage_column_overrides_the_reward(self) -> None:
        """With an "advantages" column the reward is no longer the advantage, so a zero reward proves nothing."""
        args = SimpleNamespace(
            sample_without_loss_has_no_gradient=True,
            zero_advantage_has_no_gradient=True,
            enable_sample_ownership_checker=False,
        )

        assert _rows_without_gradient(args, {**self._DATA, "advantages": [[1.0]] * 4}) == {1}


def _training_side_args(**overrides) -> SimpleNamespace:
    values = dict(
        use_dynamic_batch_size=True,
        global_batch_size=8,
        sample_without_loss_has_no_gradient=True,
        zero_advantage_has_no_gradient=True,
        score_untrained_samples=False,
        balance_data=False,
        trie_packing=False,
        multi_lora=False,
        enable_sample_ownership_checker=False,
    )
    return SimpleNamespace(**{**values, **overrides})


def _training_side_data(rewards: list[float], lengths: list[int] | None = None) -> dict:
    lengths = lengths or [4] * len(rewards)
    return {
        "tokens": [[0] * length for length in lengths],
        "loss_masks": [[1] * length for length in lengths],
        "rewards": rewards,
    }


class TestRowsOfTrainingSideSchedule:
    """Backends that schedule on the trainer cut their shard into steps of equal row counts."""

    def test_zero_advantage_rows_leave_a_one_step_rollout(self) -> None:
        data = _training_side_data([1.0, 0.0, -1.0, 0.0, 0.0, 0.5, 0.0, -0.5])

        assert _rows_of_training_side_schedule(_training_side_args(), data, multiple_of=2) == [0, 2, 5, 7]

    def test_the_shortest_rows_stay_to_fill_every_rank(self) -> None:
        """3 rows carry a gradient and 2 ranks need equal counts, so the shortest zero-advantage row stays."""
        data = _training_side_data([1.0, 0.0, -1.0, 0.0, 0.0, 0.5, 0.0, 0.0], lengths=[4, 9, 4, 7, 3, 4, 8, 6])

        assert _rows_of_training_side_schedule(_training_side_args(), data, multiple_of=2) == [0, 2, 4, 5]

    def test_split_keeps_a_micro_batch_group_per_rank_under_vpp(self) -> None:
        """Megatron's interleaved schedule needs microbatch_group_size_per_vp_stage micro-batches per rank, so 1
        row with gradient still keeps 2 ranks x 4 rows."""
        data = _training_side_data([1.0] + [0.0] * 7, lengths=[9, 8, 7, 6, 5, 4, 3, 2])
        config = TrainParallelConfig(
            dp_size=2,
            cp_size=1,
            vpp_size=2,
            microbatch_group_size_per_vp_stage=4,
            independent_dp=True,
            supports_precomputed_schedule=False,
        )

        shards = split_train_data_by_dp(_training_side_args(), data, config)

        assert sorted(row for shard in shards for row in shard["partition"]) == list(range(8))

    def test_a_rollout_without_any_gradient_still_gives_every_rank_a_row(self) -> None:
        data = _training_side_data([0.0] * 8, lengths=[9, 8, 7, 6, 5, 4, 3, 2])

        assert _rows_of_training_side_schedule(_training_side_args(), data, multiple_of=2) == [6, 7]

    @pytest.mark.parametrize(
        "override",
        [
            {"use_dynamic_batch_size": False},
            {"global_batch_size": 4},
            {"score_untrained_samples": True},
            {"zero_advantage_has_no_gradient": False},
        ],
    )
    def test_every_row_stays_when_the_step_cannot_be_repacked_or_must_be_scored(self, override: dict) -> None:
        data = _training_side_data([1.0, 0.0, -1.0, 0.0, 0.0, 0.5, 0.0, -0.5])

        assert _rows_of_training_side_schedule(_training_side_args(**override), data, multiple_of=2) == list(range(8))

    def test_a_multi_lora_batch_keeps_every_row(self) -> None:
        data = _training_side_data([1.0, 0.0, -1.0, 0.0, 0.0, 0.5, 0.0, -0.5])
        data["adapter_slots"] = [0] * 8

        assert _rows_of_training_side_schedule(_training_side_args(), data, multiple_of=2) == list(range(8))

    def test_the_shards_tell_the_trainer_how_many_rows_a_step_holds(self) -> None:
        data = _training_side_data([1.0, 0.0, -1.0, 0.0, 0.0, 0.5, 0.0, -0.5], lengths=[1, 2, 3, 4, 5, 6, 7, 8])

        shards = split_train_data_by_dp_raw(_training_side_args(), data, dp_size=2)

        assert [list(shard["partition"]) for shard in shards] == [[0, 5], [2, 7]]
        assert all(shard["num_local_rows_per_step"] == 2 for shard in shards)
        assert all(shard["num_trained_rollouts"] == [4] for shard in shards)
        assert all(shard["num_step_tokens"] == [sum(range(1, 9))] for shard in shards)
        # the perf metrics count only the tokens trained on
        assert all(shard["trained_seq_lens"] == [1, 3, 6, 8] for shard in shards)

    def test_shards_of_a_rollout_trained_in_full_carry_no_row_count(self) -> None:
        data = _training_side_data([1.0, 0.5, -1.0, 0.25, -0.25, 0.5, 2.0, -0.5])

        shards = split_train_data_by_dp_raw(_training_side_args(), data, dp_size=2)

        assert all(
            "num_local_rows_per_step" not in shard
            and "num_step_tokens" not in shard
            and "trained_seq_lens" not in shard
            for shard in shards
        )

    @pytest.mark.parametrize(
        "override, expected",
        [
            ({}, [0, 3]),
            ({"custom_tis_function_path": "pkg.fn"}, [0, 1, 2, 3]),
            ({"custom_pg_loss_reducer_function_path": "pkg.fn"}, [0, 1, 2, 3]),
        ],
    )
    def test_per_token_loss_split_keeps_all_rows_with_custom_tis_or_pg_reducer(
        self, override: dict, expected: list[int]
    ) -> None:
        policy_args = _policy_gradient_args(calculate_per_token_loss=True, **override)
        split_args = _training_side_args(
            global_batch_size=4,
            sample_without_loss_has_no_gradient=_sample_without_loss_has_no_gradient(policy_args),
            zero_advantage_has_no_gradient=_zero_advantage_has_no_gradient(policy_args),
        )
        data = {
            "tokens": [[0, 0], [0, 0], [0, 0], [0, 0]],
            "loss_masks": [[1, 1], [0, 0], [1, 1], [1, 1]],
            "rewards": [1.0, 1.0, 0.0, -1.0],
        }

        shards = split_train_data_by_dp_raw(split_args, data, dp_size=1)

        assert list(shards[0]["partition"]) == expected
        if expected == [0, 3]:
            assert shards[0]["num_step_tokens"] == [7]
        else:
            assert "num_step_tokens" not in shards[0]

    def test_fixed_shape_platforms_drop_zero_advantage_rows_with_dynamic_batch_size(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fixed-shape trainers pad each micro-batch and vary micro-batch count per step, so rows still leave."""
        monkeypatch.setattr(platforms.current_platform, "dynamic_shapes", False)
        data = _training_side_data([1.0, 0.0, -1.0, 0.0, 0.0, 0.5, 0.0, -0.5], lengths=[1, 2, 3, 4, 5, 6, 7, 8])

        shards = split_train_data_by_dp_raw(_training_side_args(), data, dp_size=2)

        assert sorted(row for shard in shards for row in shard["partition"]) == [0, 2, 5, 7]
        assert all(shard["num_step_tokens"] == [36] for shard in shards)

    @pytest.mark.parametrize("as_tensor", [False, True], ids=["list", "tensor"])
    def test_training_side_num_step_tokens_matches_count_loss_tokens(self, as_tensor: bool) -> None:
        """Pre-drop num_step_tokens counts empty and all-zero masks as one token, matching count_loss_tokens."""
        raw_masks = [[1, 1], [0, 0, 0], [], [1, 0, 1], [1, 1, 1], [0], [1], [1, 0]]
        tensor_masks = [torch.tensor(mask, dtype=torch.int32) for mask in raw_masks]
        data = {
            "tokens": [[0] * max(len(mask), 1) for mask in raw_masks],
            "loss_masks": tensor_masks if as_tensor else raw_masks,
            "rewards": [1.0, 0.5, 0.5, 0.0, -1.0, 0.0, 0.0, 0.25],
        }

        shards = split_train_data_by_dp_raw(_training_side_args(), data, dp_size=2)

        expected = int(count_loss_tokens(tensor_masks))
        assert expected == 2 + 1 + 1 + 2 + 3 + 1 + 1 + 1
        assert sum(len(shard["partition"]) for shard in shards) == 4
        assert all(shard["num_step_tokens"] == [expected] for shard in shards)

    def test_all_zero_rollout_preserves_full_step_token_count(self) -> None:
        data = _training_side_data([0.0] * 8, lengths=[9, 8, 7, 6, 5, 4, 3, 2])

        shards = split_train_data_by_dp_raw(_training_side_args(), data, dp_size=2)

        assert sorted(row for shard in shards for row in shard["partition"]) == [6, 7]
        assert all(shard["num_local_rows_per_step"] == 1 for shard in shards)
        assert all(shard["num_step_tokens"] == [sum(range(2, 10))] for shard in shards)


class TestScheduledNumStepTokens:
    @staticmethod
    def _config() -> TrainParallelConfig:
        return TrainParallelConfig(
            dp_size=2,
            cp_size=1,
            vpp_size=1,
            microbatch_group_size_per_vp_stage=None,
            independent_dp=False,
            supports_precomputed_schedule=True,
        )

    @staticmethod
    def _args(**overrides) -> SimpleNamespace:
        values = dict(
            use_dynamic_batch_size=True,
            max_tokens_per_gpu=64,
            global_batch_size=4,
            allow_partial_train_step=False,
            balance_data=False,
            balance_by_flops=False,
            data_pad_size_multiplier=1,
            sample_without_loss_has_no_gradient=True,
            zero_advantage_has_no_gradient=True,
            score_untrained_samples=False,
            trie_packing=False,
            multi_lora=False,
            enable_sample_ownership_checker=False,
        )
        return SimpleNamespace(**{**values, **overrides})

    @pytest.mark.parametrize("score_untrained", [False, True])
    def test_records_pre_drop_step_tokens_per_step_excluding_trailing_rollouts(self, score_untrained: bool) -> None:
        # Step 0 (rows 0..3): rows 1 (all-zero mask -> 1) and 2 (reward=0, 3 tokens) leave.
        # Step 1 (rows 4..7): all rows stay. Rows 8..9 are dropped trailing rollouts (excluded).
        masks = [
            [1, 1],
            [0, 0],
            [1, 1, 1],
            [1, 0, 0],
            [1, 1, 1, 1],
            [1],
            [1, 0, 1],
            [1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ]
        data = {
            "tokens": [[0] * len(mask) for mask in masks],
            "loss_masks": masks,
            "rewards": [1.0, 0.5, 0.0, -1.0, 1.0, -1.0, 0.5, -0.5, 1.0, 1.0],
            "rollout_ids": list(range(len(masks))),
        }

        shards = split_train_data_by_dp_scheduled_raw(
            self._args(score_untrained_samples=score_untrained), data, train_parallel_config=self._config()
        )

        assert all(shard["num_step_tokens"] == [2 + 1 + 3 + 1, 4 + 1 + 2 + 2] for shard in shards)

    def test_omits_num_step_tokens_when_every_row_stays(self) -> None:
        data = {
            **_training_side_data([1.0, -1.0, 0.5, -0.5], lengths=[2, 2, 2, 2]),
            "rollout_ids": [0, 1, 2, 3],
        }

        shards = split_train_data_by_dp_scheduled_raw(self._args(), data, train_parallel_config=self._config())

        assert all("num_step_tokens" not in shard for shard in shards)

    def test_rejects_mismatched_row_loss_tokens_length(self) -> None:
        with pytest.raises(ValueError, match="row_loss_tokens length"):
            build_dp_schedule(
                self._args(),
                self._config(),
                [2, 2, 2, 2],
                global_batch_size=4,
                rollout_indices=[0, 1, 2, 3],
                row_loss_tokens=[1, 2],
            )


class TestPrecomputedStepLossTokens:
    def test_count_step_loss_tokens_uses_precomputed_values_without_all_reduce(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            torch_native_actor.platforms.current_platform, "current_device", lambda: torch.device("cpu")
        )
        monkeypatch.setattr(
            torch_native_actor.dist,
            "all_reduce",
            lambda *args, **kwargs: pytest.fail("unexpected all_reduce when num_step_tokens is precomputed"),
        )
        iterator = DataIterator({"num_step_tokens": [12, 7], "loss_masks": []}, micro_batch_size=1)

        counts = _count_step_loss_tokens(iterator, [2, 1])

        assert counts.dtype == torch.int64
        assert counts.device == torch.device("cpu")
        assert counts.tolist() == [12, 7]

    def test_count_step_loss_tokens_rejects_step_count_mismatch(self) -> None:
        iterator = DataIterator({"num_step_tokens": [12], "loss_masks": []}, micro_batch_size=1)

        with pytest.raises(ValueError, match="num_step_tokens length"):
            _count_step_loss_tokens(iterator, [1, 1])

    def test_per_token_loss_and_gradient_match_full_batch_after_dropping_rows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Dropping zero-advantage and all-zero-mask rows leaves the scaled per-token loss and gradient identical
        when normalized by the pre-drop num_step_tokens."""
        monkeypatch.setattr(
            objective_module,
            "get_parallel_state",
            lambda: SimpleNamespace(cp=SimpleNamespace(size=1), intra_dp=SimpleNamespace(size=2)),
        )
        monkeypatch.setattr(objective_module, "is_multi_lora_enabled", lambda _args: False)
        monkeypatch.setattr(
            objective_module,
            "get_sum_of_sample_mean",
            lambda *args, **kwargs: lambda x: x.sum(),
        )

        def fake_policy_loss(_args, batch, logits, reducer):
            mask = torch.cat(batch["loss_masks"]).float()
            adv = torch.cat(
                [
                    torch.full((len(m),), r, dtype=torch.float32)
                    for m, r in zip(batch["loss_masks"], batch["rewards"], strict=True)
                ]
            )
            per_tok = logits.squeeze(0)[:, 0] * adv * mask
            loss = reducer(per_tok)
            return loss, {"loss": loss.detach()}

        monkeypatch.setattr(objective_module, "get_loss_function", lambda _args, _fn=None: fake_policy_loss)
        args = Namespace(
            backend=Namespace(calculate_per_token_loss=True, global_batch_size=4),
            qkv_format="thd",
            loss_type="policy_loss",
            recompute_loss_function=False,
            allgather_cp=False,
            use_dynamic_global_batch_size=False,
        )
        masks = [
            torch.tensor([1, 1], dtype=torch.int32),
            torch.tensor([0, 0, 0], dtype=torch.int32),
            torch.tensor([1, 0, 1], dtype=torch.int32),
            torch.tensor([1, 1], dtype=torch.int32),
        ]
        rewards = [1.5, 2.0, 0.0, -0.5]
        data = {
            "tokens": [[0] * len(m) for m in masks],
            "loss_masks": masks,
            "response_lengths": [len(m) for m in masks],
            "total_lengths": [len(m) for m in masks],
            "rewards": rewards,
        }
        shards = split_train_data_by_dp_raw(_training_side_args(global_batch_size=4), data, dp_size=1)
        assert list(shards[0]["partition"]) == [0, 3]
        assert shards[0]["num_step_tokens"] == [int(count_loss_tokens(masks))]

        full_logits = torch.arange(1, sum(len(m) for m in masks) + 1, dtype=torch.float32).view(1, -1, 1)
        full_logits.requires_grad_(True)
        full_loss, _, _ = loss_function(
            args,
            data,
            num_microbatches=1,
            logits=full_logits,
            num_rollouts=4,
            num_step_tokens=count_loss_tokens(masks),
        )
        full_loss.backward()

        kept_logits = torch.cat([full_logits.detach()[:, :2], full_logits.detach()[:, 8:]], dim=1).requires_grad_(True)
        precomputed = torch.tensor(shards[0]["num_step_tokens"][0], dtype=torch.int64)
        kept_loss, _, _ = loss_function(
            args, shards[0], num_microbatches=1, logits=kept_logits, num_rollouts=4, num_step_tokens=precomputed
        )
        kept_loss.backward()

        torch.testing.assert_close(kept_loss, full_loss)
        torch.testing.assert_close(kept_logits.grad[:, :2], full_logits.grad[:, :2])
        torch.testing.assert_close(kept_logits.grad[:, 2:], full_logits.grad[:, 8:])
        assert torch.all(full_logits.grad[:, 2:8] == 0)

    def test_num_step_tokens_value_spec_and_rollout_logging_skip(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert ROLLOUT_DATA_VALUE_SPEC["num_step_tokens"] == ValueSpec(codec="auto")
        monkeypatch.setattr(
            log_utils,
            "get_parallel_state",
            lambda: SimpleNamespace(
                tp=SimpleNamespace(rank=0),
                cp=SimpleNamespace(size=1),
                is_pp_last_stage=True,
                effective_dp=SimpleNamespace(size=1),
            ),
        )
        logged: list[dict] = []
        monkeypatch.setattr(log_utils, "gather_log_data", lambda _prefix, _args, _rid, d: logged.append(d) or d)
        rollout_data = {
            "response_lengths": [2],
            "loss_masks": [torch.tensor([1, 1], dtype=torch.int32)],
            "total_lengths": [2],
            "num_step_tokens": [12],
            "rewards": [1.0],
        }
        log_utils.log_rollout_data(
            0,
            Namespace(
                qkv_format="thd",
                use_rollout_logprobs=False,
                ci_test=False,
                log_multi_turn=False,
                log_correct_samples=False,
            ),
            rollout_data,
        )
        assert len(logged) == 1
        assert "num_step_tokens" not in logged[0]
