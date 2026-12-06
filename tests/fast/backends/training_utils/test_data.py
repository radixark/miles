from argparse import Namespace

import pytest

from miles.backends.training_utils.data import rollout as data_utils
from miles.backends.training_utils.parallel import GroupInfo, ParallelState
from miles.ray.rollout.train_data_conversion import split_train_data_by_dp, split_train_data_by_dp_scheduled_raw
from miles.utils.dp_schedule import TrainParallelConfig


def _parallel_state(*, dp_size: int) -> ParallelState:
    trivial_group = GroupInfo(rank=0, size=1, group=None)
    dp_group = GroupInfo(rank=0, size=dp_size, group=None)
    return ParallelState(
        intra_dp=dp_group,
        intra_dp_cp=dp_group,
        cp=trivial_group,
        tp=trivial_group,
        pp=trivial_group,
        ep=trivial_group,
        etp=trivial_group,
        indep_dp=trivial_group,
    )


def _static_args() -> Namespace:
    return Namespace(
        qkv_format="thd",
        use_dynamic_global_batch_size=False,
        use_dynamic_batch_size=False,
        multimodal_token_space_processing=False,
        backend=Namespace(global_batch_size=256, micro_batch_size=8),
    )


def _scheduled_args() -> Namespace:
    return Namespace(
        qkv_format="thd",
        multimodal_token_space_processing=False,
        global_batch_size=256,
        backend=Namespace(global_batch_size=256),
        use_dynamic_global_batch_size=False,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=64,
        balance_data=False,
        balance_by_flops=False,
        allow_partial_train_step=False,
        multi_lora=False,
        enable_sample_ownership_checker=False,
    )


class TestGetDataIteratorTrainingSideSchedule:
    def test_rejects_a_dp_size_that_does_not_divide_the_global_batch(self, monkeypatch):
        """Batches the rollout side cannot schedule still need the live cell count to divide the global batch."""
        monkeypatch.setattr(data_utils, "get_parallel_state", lambda: _parallel_state(dp_size=3))

        with pytest.raises(AssertionError, match="must be divisible by dp_size"):
            data_utils.get_data_iterator(_static_args(), model=None, rollout_data={"total_lengths": [4] * 86})

    def test_a_dividing_dp_size_keeps_the_fixed_size_micro_batches(self, monkeypatch):
        """The divisibility check must not disturb the legacy static path it guards."""
        monkeypatch.setattr(data_utils, "get_parallel_state", lambda: _parallel_state(dp_size=4))

        data_iterators, num_microbatches = data_utils.get_data_iterator(
            _static_args(), model=None, rollout_data={"total_lengths": [4] * 64}
        )

        assert num_microbatches == [8]
        assert len(data_iterators) == 1


class TestGetDataIteratorPrecomputedSchedule:
    @pytest.mark.parametrize("vpp_size", [1, 2])
    def test_three_live_cells_consume_every_scheduled_shard_row(
        self, monkeypatch: pytest.MonkeyPatch, vpp_size: int
    ) -> None:
        """Precomputed 256-over-3 shards reach every VPP iterator without losing or repeating rows."""
        state = _parallel_state(dp_size=3)
        state.vpp_size = vpp_size
        state.microbatch_group_size_per_vp_stage = 2 if vpp_size > 1 else None
        monkeypatch.setattr(data_utils, "get_parallel_state", lambda: state)
        args = _scheduled_args()
        raw = {
            "tokens": [[i] * ((i % 11) + 1) for i in range(256)],
            "sample_indices": list(range(256)),
            "rollout_ids": list(range(256)),
        }
        shards = split_train_data_by_dp_scheduled_raw(
            args, raw, train_parallel_config=state.train_parallel_config(supports_precomputed_schedule=True)
        )

        for shard in shards:
            iterators, counts = data_utils.get_data_iterator(args, model=None, rollout_data=shard)

            assert counts == shard["num_microbatches"]
            assert len(iterators) == vpp_size
            expected = [shard["sample_indices"][i] for batch in shard["micro_batch_indices"] for i in batch]
            assert len(expected) == len(shard["sample_indices"])
            for iterator in iterators:
                actual = [
                    i for _ in range(sum(counts)) for i in iterator.get_next(["sample_indices"])["sample_indices"]
                ]
                assert sorted(actual) == sorted(shard["sample_indices"])
                assert actual == expected
                assert iterator.reset().get_next(["sample_indices"])["sample_indices"] == [
                    shard["sample_indices"][i] for i in shard["micro_batch_indices"][0]
                ]

        assert sorted(i for shard in shards for i in shard["sample_indices"]) == list(range(256))


class TestDataIteratorMicrobatchIndices:
    @pytest.mark.parametrize(
        "schedule",
        [dict(micro_batch_size=2), dict(micro_batch_indices=[[3, 0], [1], [2, 5, 4]])],
        ids=["fixed", "balanced"],
    )
    def test_matches_the_rows_get_next_yields(self, schedule):
        """Replay is filled from this membership, so it must be what the forwards pop."""
        rollout = {"sample_indices": list(range(6))}
        iterator = data_utils.DataIterator(rollout, **schedule)
        yielded = [iterator.get_next(["sample_indices"])["sample_indices"] for _ in range(3)]

        consumed = iterator.offset
        assert iterator.microbatch_indices(3) == yielded
        assert iterator.microbatch_indices(2) == yielded[:2]
        assert iterator.offset == consumed


class TestGetDataIteratorUnsupportedSchedule:
    def test_a_backend_without_schedule_support_falls_back_and_rejects_three_cells(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without schedule support 256-over-3 shards carry no precomputed layout and the training side rejects them."""
        state = _parallel_state(dp_size=3)
        monkeypatch.setattr(data_utils, "get_parallel_state", lambda: state)
        args = _scheduled_args()
        raw = {
            "tokens": [[i] * ((i % 11) + 1) for i in range(256)],
            "sample_indices": list(range(256)),
            "rollout_ids": list(range(256)),
        }

        shards = split_train_data_by_dp(
            args, raw, train_parallel_config=state.train_parallel_config(supports_precomputed_schedule=False)
        )

        assert len(shards) == 3
        assert all("micro_batch_indices" not in shard for shard in shards)
        with pytest.raises(AssertionError, match="must be divisible by dp_size"):
            data_utils.get_data_iterator(args, model=None, rollout_data=shards[0])


class TestGetRolloutDataParallelWiring:
    def test_loader_uses_the_current_effective_rank_with_the_received_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The loader gives the splitter the live independent-DP rank and typed config."""
        trivial = GroupInfo(rank=0, size=1, group=None)
        state = ParallelState(
            intra_dp=trivial,
            intra_dp_cp=trivial,
            cp=GroupInfo(rank=1, size=2, group=None),
            tp=trivial,
            pp=trivial,
            ep=trivial,
            etp=trivial,
            indep_dp=GroupInfo(rank=2, size=3, group=None),
        )
        config = state.train_parallel_config(supports_precomputed_schedule=True)
        seen: list[tuple[int, TrainParallelConfig, object]] = []
        store_result = object()

        def process(
            args: Namespace,
            rollout_data_ref: object,
            *,
            dp_rank: int,
            train_parallel_config: TrainParallelConfig,
            witness_info: object,
            output_store: object,
        ) -> tuple[dict[str, list[list[int]]], object]:
            seen.append((dp_rank, train_parallel_config, witness_info))
            return {"tokens": [[1]], "loss_masks": [[1]]}, store_result

        monkeypatch.setattr(data_utils, "get_parallel_state", lambda: state)
        monkeypatch.setattr(data_utils, "process_rollout_data", process)
        monkeypatch.setattr(data_utils.current_platform, "current_device", lambda: data_utils.torch.device("cpu"))
        args = Namespace(enable_witness=False, multimodal_token_space_processing=False, qkv_format="thd")

        rollout, result = data_utils.get_rollout_data(
            args=args, rollout_data_ref=object(), train_parallel_config=config
        )

        assert seen == [(2, config, None)]
        assert rollout["tokens"][0].device.type == "cpu"
        assert result is store_result


class TestGetDataIteratorVppDynamicBatchRounding:
    @staticmethod
    def _setup_vpp(
        monkeypatch: pytest.MonkeyPatch,
        *,
        vpp_size: int = 2,
        mb_group: int = 4,
        dp_size: int = 1,
    ) -> None:
        state = _parallel_state(dp_size=dp_size)
        state.vpp_size = vpp_size
        state.microbatch_group_size_per_vp_stage = mb_group
        monkeypatch.setattr(data_utils, "get_parallel_state", lambda: state)
        monkeypatch.setattr(data_utils.current_platform, "current_device", lambda: data_utils.torch.device("cpu"))
        monkeypatch.setattr(data_utils.current_platform, "dynamic_shapes", True, raising=False)
        monkeypatch.setattr(
            data_utils.GeneralPGUtil,
            "create",
            classmethod(lambda cls, _group: Namespace(all_reduce=lambda tensor, group, op=None: None)),
        )

    @pytest.mark.parametrize(
        ("mb_group", "global_batch_size", "max_tokens_per_gpu", "total_lengths", "expected_mbs"),
        [
            # Raw first-fit needs 7 microbatches; rounding down to 4 exceeds max_tokens_per_gpu by 1.54x.
            (4, 16, 100, [45] * 13 + [10] * 3, [8]),
            # Raw first-fit needs 3 (< mb_group=4); old clamp(min=1) violated both VPP divisibility and token cap.
            (4, 8, 100, [30] * 8, [4]),
            # Already an exact multiple of mb_group=4 -> unchanged.
            (4, 8, 100, [50] * 8, [4]),
            # Raw first-fit needs 3 with mb_group=2 -> rounds up to 4 instead of down to 2.
            (2, 8, 100, [40] * 6 + [10] * 2, [4]),
        ],
        ids=["pp4-round-up-7-to-8", "pp4-sub-group-3-to-4", "pp4-exact-4", "pp2-round-up-3-to-4"],
    )
    def test_vpp_rounds_microbatch_count_up_to_mb_group_multiple(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mb_group: int,
        global_batch_size: int,
        max_tokens_per_gpu: int,
        total_lengths: list[int],
        expected_mbs: list[int],
    ) -> None:
        """Training-side dynamic batching with VPP must round up to a positive multiple of
        microbatch_group_size_per_vp_stage so micro-batches respect --max-tokens-per-gpu."""
        self._setup_vpp(monkeypatch, vpp_size=2, mb_group=mb_group)
        args = _scheduled_args()
        args.max_tokens_per_gpu = max_tokens_per_gpu
        args.backend = Namespace(global_batch_size=global_batch_size)
        rollout = {"total_lengths": total_lengths, "sample_indices": list(range(len(total_lengths)))}

        iterators, num_microbatches = data_utils.get_data_iterator(args, model=None, rollout_data=rollout)

        assert num_microbatches == expected_mbs
        assert len(iterators) == 2
        for mbs in num_microbatches:
            assert mbs >= mb_group and mbs % mb_group == 0
        microbatches = iterators[0].microbatch_indices(sum(num_microbatches))
        assert sorted(idx for mb in microbatches for idx in mb) == list(range(len(total_lengths)))
        assert max(sum(total_lengths[idx] for idx in mb) for mb in microbatches) <= max_tokens_per_gpu

    def test_vpp_rounds_each_step_independently_across_multi_step_rollout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Multi-step rollouts round every step's micro-batch count up to mb_group independently."""
        self._setup_vpp(monkeypatch, vpp_size=2, mb_group=4)
        args = _scheduled_args()
        args.max_tokens_per_gpu = 100
        args.backend = Namespace(global_batch_size=8)
        # Step 0: [30]*8 -> first-fit 3 -> rounds up to 4.
        # Step 1: [60]*5 + [10]*3 -> first-fit 5 -> rounds up to 8.
        total_lengths = [30] * 8 + [60] * 5 + [10] * 3
        rollout = {"total_lengths": total_lengths, "sample_indices": list(range(len(total_lengths)))}

        iterators, num_microbatches = data_utils.get_data_iterator(args, model=None, rollout_data=rollout)

        assert num_microbatches == [4, 8]
        microbatches = iterators[0].microbatch_indices(sum(num_microbatches))
        assert max(sum(total_lengths[idx] for idx in mb) for mb in microbatches) <= 100

    @pytest.mark.parametrize(
        ("global_batch_size", "total_lengths", "expected_target"),
        [
            # Fewer local samples (3) than mb_group (4): no valid VPP schedule exists.
            (3, [30] * 3, 4),
            # 6 samples need 6 bins -> rounds up to 8, exceeding 6 local samples.
            (6, [60] * 6, 8),
        ],
        ids=["fewer-samples-than-mb-group", "rounded-target-exceeds-local-samples"],
    )
    def test_vpp_fails_fast_when_local_samples_cannot_reach_aligned_count(
        self,
        monkeypatch: pytest.MonkeyPatch,
        global_batch_size: int,
        total_lengths: list[int],
        expected_target: int,
    ) -> None:
        """Fail fast with an actionable error instead of clamping to 1 or crashing inside partitioning."""
        self._setup_vpp(monkeypatch, vpp_size=2, mb_group=4)
        args = _scheduled_args()
        args.max_tokens_per_gpu = 100
        args.backend = Namespace(global_batch_size=global_batch_size)
        rollout = {"total_lengths": total_lengths}

        with pytest.raises(AssertionError, match=f"VPP dynamic batching requires {expected_target} micro-batches"):
            data_utils.get_data_iterator(args, model=None, rollout_data=rollout)

    def test_vpp_rounds_up_after_dp_all_reduce_and_preserves_lora_slot_sorting(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """DP-wide MAX all-reduce runs before VPP round-up, and multi-LoRA slot sorting stays intact."""
        state = _parallel_state(dp_size=2)
        state.vpp_size = 2
        state.microbatch_group_size_per_vp_stage = 4
        monkeypatch.setattr(data_utils, "get_parallel_state", lambda: state)
        monkeypatch.setattr(data_utils.current_platform, "current_device", lambda: data_utils.torch.device("cpu"))
        monkeypatch.setattr(data_utils.current_platform, "dynamic_shapes", True, raising=False)

        def fake_all_reduce(tensor, group, op=None):
            # Simulate a peer DP rank needing 5 micro-batches while local rank only needed 2.
            tensor.fill_(5)

        monkeypatch.setattr(
            data_utils.GeneralPGUtil,
            "create",
            classmethod(lambda cls, _group: Namespace(all_reduce=fake_all_reduce)),
        )
        args = _scheduled_args()
        args.max_tokens_per_gpu = 100
        args.backend = Namespace(global_batch_size=16)  # num_local_gbs = 8
        slots = [2, 0, 1, 2, 0, 1, 2, 0]
        rollout = {"total_lengths": [20] * 8, "adapter_slots": slots}

        iterators, num_microbatches = data_utils.get_data_iterator(args, model=None, rollout_data=rollout)

        assert num_microbatches == [8]
        for mb in iterators[0].microbatch_indices(8):
            mb_slots = [slots[idx] for idx in mb]
            assert mb_slots == sorted(mb_slots)

    def test_vpp_rejects_missing_mb_group_size(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._setup_vpp(monkeypatch, vpp_size=2, mb_group=None)  # type: ignore[arg-type]
        args = _scheduled_args()
        args.max_tokens_per_gpu = 100
        args.backend = Namespace(global_batch_size=8)

        with pytest.raises(AssertionError, match="requires a positive microbatch_group_size_per_vp_stage"):
            data_utils.get_data_iterator(args, model=None, rollout_data={"total_lengths": [20] * 8})
