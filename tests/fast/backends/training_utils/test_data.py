import gc
import time
import weakref
from argparse import Namespace

import pytest
import torch

from miles.backends.training_utils.data import context_parallel
from miles.backends.training_utils.data import rollout as data_utils
from miles.backends.training_utils.data import token_space_media_process
from miles.backends.training_utils.parallel import GroupInfo, ParallelState
from miles.ray.rollout.train_data_conversion import split_train_data_by_dp, split_train_data_by_dp_scheduled_raw
from miles.utils.dp_schedule import TrainParallelConfig
from miles.utils.timer import Timer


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
        sample_without_loss_has_no_gradient=False,
        zero_advantage_has_no_gradient=False,
        score_untrained_samples=False,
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
            "loss_masks": [[1] * ((i % 11) + 1) for i in range(256)],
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
            "loss_masks": [[1] * ((i % 11) + 1) for i in range(256)],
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

    def test_the_fetch_and_the_tensor_preparation_are_timed_apart(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Both phases sit inside the step's "train" timer; perf/ metrics show each one's share of it."""
        state = _parallel_state(dp_size=1)
        config = state.train_parallel_config(supports_precomputed_schedule=True)
        monkeypatch.setattr(data_utils, "get_parallel_state", lambda: state)
        monkeypatch.setattr(
            data_utils, "process_rollout_data", lambda *_a, **_k: ({"tokens": [[1]], "loss_masks": [[1]]}, object())
        )
        monkeypatch.setattr(data_utils.current_platform, "current_device", lambda: data_utils.torch.device("cpu"))
        args = Namespace(enable_witness=False, multimodal_token_space_processing=False, qkv_format="thd")
        timers = Timer()

        data_utils.get_rollout_data(args=args, rollout_data_ref=object(), train_parallel_config=config)

        assert set(timers.log_dict()) == {"rollout_data_fetch", "rollout_data_prepare"}
        assert not timers.start_time


class TestGetRolloutDataMediaRebuild:
    @pytest.mark.parametrize(
        ("bf16", "fp16", "expected"),
        [(True, False, torch.bfloat16), (False, True, torch.float16), (False, False, torch.float32)],
    )
    def test_rebuilt_tensors_are_held_in_the_training_dtype(
        self, monkeypatch: pytest.MonkeyPatch, bf16: bool, fp16: bool, expected: torch.dtype
    ) -> None:
        def process(args, rollout_data_ref, **kwargs):
            return {
                "tokens": [[1, 9, 9, 2], [1, 2]],
                "loss_masks": [[1], [1]],
                "multimodal_inputs": [{"images": ["/shared/a.png"]}, None],
            }, None

        class Processor:
            async def process(self, **kwargs):
                return {
                    "pixel_values": torch.ones(2, 3),
                    "image_grid_thw": torch.tensor([[1, 1, 2]]),
                    "mm_modalities": [],
                    "mm_spans": [],
                }

        monkeypatch.setattr(data_utils, "get_parallel_state", lambda: _parallel_state(dp_size=1))
        monkeypatch.setattr(data_utils, "process_rollout_data", process)
        monkeypatch.setattr(data_utils.current_platform, "current_device", lambda: torch.device("cpu"))
        args = Namespace(
            enable_witness=False,
            qkv_format="thd",
            multimodal_token_space_processing=True,
            debug_rollout_only=False,
            trainer_mm_processor_worker_num=1,
            trainer_mm_build_whole_round=False,
            train_backend="megatron",
            megatron_to_hf_mode="bridge",
            backend=Namespace(bf16=bf16, fp16=fp16),
        )

        rollout, _ = data_utils.get_rollout_data(
            args=args,
            rollout_data_ref=object(),
            train_parallel_config=_parallel_state(dp_size=1).train_parallel_config(supports_precomputed_schedule=True),
            token_space_processor=token_space_media_process.TrainerProcessor(core=Processor(), image_device=None),
        )

        rebuilt, text_only = token_space_media_process.resolved_multimodal_train_inputs(
            [start() for start in rollout["multimodal_train_inputs"]]
        )
        assert rebuilt["pixel_values"].dtype == expected
        assert rebuilt["image_grid_thw"].dtype == torch.int64
        assert text_only is None


class TestTokenSpaceMediaWindow:
    _KEYS = (
        "tokens",
        "multimodal_train_inputs",
        "mrope_position_ids",
        "loss_masks",
        "total_lengths",
        "response_lengths",
    )

    def _open(self, monkeypatch: pytest.MonkeyPatch, *, whole_round: bool, schedule: list[list[int]] | None):
        num_samples, micro_batch_size = 6, 2
        scheduled = {} if schedule is None else {"micro_batch_indices": schedule, "num_microbatches": [len(schedule)]}
        built = []

        def process(args, rollout_data_ref, **kwargs):
            return {
                "tokens": [[1, 9, 9, 2] for _ in range(num_samples)],
                "loss_masks": [[1] for _ in range(num_samples)],
                "total_lengths": [4] * num_samples,
                "response_lengths": [1] * num_samples,
                "multimodal_inputs": [{"images": [f"/shared/{i}.png"]} for i in range(num_samples)],
                **scheduled,
            }, None

        class Processor:
            async def process(self, image_data, **kwargs):
                pixel_values = torch.full((2, 3), float(image_data[0].split("/")[-1].split(".")[0]))
                built.append(weakref.ref(pixel_values))
                return {
                    "pixel_values": pixel_values,
                    "image_grid_thw": torch.tensor([[1, 1, 2]]),
                    "mm_modalities": [],
                    "mm_spans": [],
                }

        def live() -> int:
            gc.collect()
            return sum(ref() is not None for ref in built)

        submitted = []
        submit = token_space_media_process._submit_sample_build

        def record_submit(processor, sample_multimodal_inputs, *args, **kwargs):
            submitted.append(int(sample_multimodal_inputs["images"][0].split("/")[-1].split(".")[0]))
            return submit(processor, sample_multimodal_inputs, *args, **kwargs)

        monkeypatch.setattr(token_space_media_process, "_submit_sample_build", record_submit)
        monkeypatch.setattr(data_utils, "get_parallel_state", lambda: _parallel_state(dp_size=1))
        monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: _parallel_state(dp_size=1))
        monkeypatch.setattr(data_utils, "process_rollout_data", process)
        monkeypatch.setattr(data_utils.current_platform, "current_device", lambda: torch.device("cpu"))
        args = Namespace(
            enable_witness=False,
            qkv_format="thd",
            multimodal_token_space_processing=True,
            debug_rollout_only=False,
            trainer_mm_processor_worker_num=1,
            trainer_mm_build_whole_round=whole_round,
            train_backend="megatron",
            megatron_to_hf_mode="bridge",
            use_dynamic_global_batch_size=False,
            use_dynamic_batch_size=False,
            backend=Namespace(
                bf16=False, fp16=False, global_batch_size=num_samples, micro_batch_size=micro_batch_size
            ),
        )
        rollout, _ = data_utils.get_rollout_data(
            args=args,
            rollout_data_ref=object(),
            train_parallel_config=_parallel_state(dp_size=1).train_parallel_config(supports_precomputed_schedule=True),
            token_space_processor=token_space_media_process.TrainerProcessor(core=Processor(), image_device=None),
        )
        (data_iterator,), (num_microbatches,) = data_utils.get_data_iterator(args, None, rollout)
        return data_iterator, num_microbatches, micro_batch_size, submitted, built, live

    def _run(self, monkeypatch: pytest.MonkeyPatch, *, whole_round: bool, schedule: list[list[int]] | None):
        data_iterator, num_microbatches, micro_batch_size, submitted, _, live = self._open(
            monkeypatch, whole_round=whole_round, schedule=schedule
        )
        live_after_forward, pixels, started = [], [], []
        for _ in range(2):
            data_iterator.reset()
            for _ in range(num_microbatches):
                batch = data_utils.get_batch(data_iterator, self._KEYS)
                pixels.append(batch["multimodal_train_inputs"]["pixel_values"][::2, 0].tolist())
                del batch
                live_after_forward.append(live())
                started.append([*submitted])
                submitted.clear()
        return live_after_forward, pixels, started, micro_batch_size

    @pytest.mark.parametrize(
        ("schedule", "expected", "expected_started"),
        [
            (None, [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], [[0, 1, 2, 3], [4, 5], []]),
            ([[4, 1], [0, 5], [3, 2]], [[4.0, 1.0], [0.0, 5.0], [3.0, 2.0]], [[4, 1, 0, 5], [3, 2], []]),
        ],
    )
    def test_each_micro_batch_is_built_just_ahead_and_freed_after_use(
        self,
        monkeypatch: pytest.MonkeyPatch,
        schedule: list[list[int]] | None,
        expected: list[list[float]],
        expected_started: list[list[int]],
    ) -> None:
        live_after_forward, pixels, started, micro_batch_size = self._run(
            monkeypatch, whole_round=False, schedule=schedule
        )

        assert pixels == expected * 2
        assert started == expected_started * 2
        assert max(live_after_forward) <= micro_batch_size
        assert live_after_forward[2] == 0

    def test_reset_frees_the_builds_a_pass_cut_short_had_started(self, monkeypatch: pytest.MonkeyPatch) -> None:
        data_iterator, _, _, _, built, live = self._open(monkeypatch, whole_round=False, schedule=None)

        def wait_until(condition) -> None:
            deadline = time.monotonic() + 10
            while not condition():
                assert time.monotonic() < deadline
                time.sleep(0.01)

        data_utils.get_batch(data_iterator, self._KEYS)
        wait_until(lambda: len(built) == 4)
        data_iterator.reset()
        wait_until(lambda: live() == 0)

    def test_whole_round_keeps_every_build_for_the_step(self, monkeypatch: pytest.MonkeyPatch) -> None:
        live_after_forward, pixels, started, _ = self._run(monkeypatch, whole_round=True, schedule=None)

        assert pixels == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]] * 2
        assert started == [[0, 1, 2, 3, 4, 5], *[[]] * 5]
        assert live_after_forward[2:] == [6] * 4
