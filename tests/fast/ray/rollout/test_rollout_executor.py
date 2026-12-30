import asyncio
import threading
from argparse import Namespace
from collections import defaultdict
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from tests.fast.ray.rollout.conftest import FakeInferenceTopologyProvider, make_args, make_rollout_config, make_sample
from tests.fast.train_parallel_config_utils import make_train_parallel_config
from tests.fast.utils.output_store.test_dropped import sample_owning

from miles.backends.training_utils.types import TrainStepOutcome
from miles.ray.rollout import rollout_executor as rollout_executor_module
from miles.ray.rollout.eval_fleet import EvalFleetInfo, EvalFleetPin
from miles.ray.rollout.output_snapshotter import _RolloutExecutorOutputSnapshotter
from miles.ray.rollout.rollout_data_conversion import postprocess_rollout_data
from miles.ray.rollout.rollout_executor import RolloutExecutor, compute_rollout_checkpoint_dir
from miles.rollout.base_types import (
    BaseRolloutFn,
    RolloutFnConstructorInput,
    RolloutFnEvalInput,
    RolloutFnEvalOutput,
    RolloutFnTrainInput,
    RolloutFnTrainOutput,
)
from miles.rollout.data_source import RolloutDataSource
from miles.rollout.inference_rollout import inference_rollout_common
from miles.rollout.inference_rollout.inference_rollout_common import GenerateState
from miles.utils import http_utils
from miles.utils.args.component_rollout import InferenceRuntimeImmutState, InferenceRuntimeMutState
from miles.utils.async_utils import AsyncLoopThread
from miles.utils.audit_utils.event_analyzer.rules.sample_ownership.models import SampleOwnershipViolation
from miles.utils.audit_utils.event_logger.logger import EventLogger, read_events, set_event_logger
from miles.utils.audit_utils.event_logger.models import (
    DataSourceIssuedSamplesEvent,
    ExplicitlyDroppedSamplesEvent,
    TrainerModelCompanionInfoEvent,
    TrainGroupStepEndEvent,
)
from miles.utils.audit_utils.process_identity import SimpleProcessIdentity
from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.dp_schedule import DPSchedule
from miles.utils.init_once import InitOnce
from miles.utils.object_store import _MooncakeStoreObjectRef
from miles.utils.output_store import dropped
from miles.utils.output_store.dropped import take_dropped_refs
from miles.utils.timer import Timer
from miles.utils.types import Sample
from miles.utils.workers.worker_spec import HostAndPort


def _make_runtime_args(**overrides: Any) -> Namespace:
    values = vars(make_args(**overrides))
    return Namespace(**{key: value for key, value in values.items() if key not in {"load", "requested_load"}})


class FakeInferenceController:
    def __init__(self) -> None:
        self.pins: list[tuple[str, str]] = []
        self.info: EvalFleetInfo | None = None

    async def get_eval_fleet_info(self) -> EvalFleetInfo | None:
        return self.info

    async def pin_eval_fleet(self, *, checkpoint_dir: str, weight_version: str) -> EvalFleetPin:
        self.pins.append((checkpoint_dir, weight_version))
        return EvalFleetPin(skip_reason=None)


class FakeInferenceControllerProvider:
    def __init__(self, controller: FakeInferenceController) -> None:
        self.controller = controller

    def get_handle(self, worker_name: str) -> FakeInferenceController:
        return self.controller


class FakeEvalFunction:
    def __init__(self) -> None:
        self.inputs: list[RolloutFnEvalInput] = []

    def __call__(self, input: RolloutFnEvalInput) -> RolloutFnEvalOutput:
        self.inputs.append(input)
        return RolloutFnEvalOutput(data={})


def _inited_executor() -> RolloutExecutor:
    """An executor built as init leaves it, so dispose tears it down."""
    executor = RolloutExecutor.__new__(RolloutExecutor)
    executor._init_once = InitOnce("RolloutExecutor")
    with executor._init_once.guarding():
        pass
    return executor


class _SynchronousDisposable:
    def __init__(self, disposed: list[str], name: str) -> None:
        self._disposed = disposed
        self._name = name

    def dispose(self) -> None:
        self._disposed.append(self._name)


class TestDispose:
    @pytest.mark.parametrize("issued_rollout_id", [3, 4, 6])
    async def test_shutdown_preserves_grace_without_inventing_drops(
        self, tmp_path: Path, issued_rollout_id: int
    ) -> None:
        """Shutdown defers only immature losses and never fabricates drops for prefetched output."""
        executor = _inited_executor()
        executor._disposed = False
        executor.use_legacy_rollout_v1 = False
        executor.generate_rollout = None
        executor.eval_generate_rollout = None
        executor.data_source = object()
        executor.args = Namespace(
            enable_sample_ownership_checker=True,
            sample_ownership_grace_steps=2,
            ci_test=True,
            enable_event_analyzer=False,
        )
        executor._metric_checker = None
        executor._delete_store_refs = None
        executor._output_snapshotter = _RolloutExecutorOutputSnapshotter(args=_make_runtime_args())
        executor._output_snapshotter.capture(trainer_model_id=None, rollout_id=6, data=[Sample(index=10)], metadata={})
        event_logger = EventLogger(log_dir=tmp_path, source=SimpleProcessIdentity(component="rollout_executor"))
        event_logger.log(
            DataSourceIssuedSamplesEvent,
            dict(
                rollout_id=issued_rollout_id,
                groups=[dict(group_index=0, sample_indices=[10])],
            ),
        )
        event_logger.log(
            TrainerModelCompanionInfoEvent,
            dict(
                rollout_id=5,
                attempt=0,
                cell_index=0,
                sample_counts=[],
                skipped_nonfinite_sample_counts=[],
            ),
        )
        event_logger.log(
            TrainGroupStepEndEvent,
            dict(
                rollout_id=5,
                attempt=0,
                role="actor",
                cell_outcomes={0: [TrainStepOutcome.NORMAL]},
            ),
        )
        set_event_logger(event_logger)
        try:
            if issued_rollout_id == 3:
                with pytest.raises(SampleOwnershipViolation):
                    await executor.dispose()
            else:
                await executor.dispose()
            assert not any(isinstance(event, ExplicitlyDroppedSamplesEvent) for event in read_events(tmp_path))
        finally:
            set_event_logger(None)

    async def test_synchronous_train_and_eval_rollout_disposers_are_accepted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Out-of-tree rollout hooks may tear down synchronously without returning an awaitable."""
        disposed: list[str] = []
        executor = _inited_executor()
        executor._disposed = False
        executor.use_legacy_rollout_v1 = False
        executor.generate_rollout = _SynchronousDisposable(disposed, "train")
        executor.eval_generate_rollout = _SynchronousDisposable(disposed, "eval")
        executor.data_source = object()
        executor.args = Namespace()
        executor._metric_checker = None
        executor._delete_store_refs = None
        monkeypatch.setattr(rollout_executor_module, "CheckpointEvalFn", _SynchronousDisposable)
        monkeypatch.setattr(rollout_executor_module.event_analyzer, "run_analysis_from_args", lambda _args: None)
        monkeypatch.setattr(
            rollout_executor_module.event_analyzer, "run_sample_ownership_analysis", lambda *, args: None
        )

        await executor.dispose()
        await executor.dispose()

        assert disposed == ["train", "eval"]

    async def test_a_run_with_the_output_store_sweeps_it_once_after_the_rest_of_dispose(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Last, so the producers have stopped writing and a failed CI check raises after the other teardown."""
        disposed: list[str] = []
        executor = _inited_executor()
        executor._disposed = False
        executor.use_legacy_rollout_v1 = False
        executor.generate_rollout = _SynchronousDisposable(disposed, "train")
        executor.eval_generate_rollout = _SynchronousDisposable(disposed, "eval")
        executor.data_source = object()
        executor.args = make_args(ci_test=True, fully_async=False, partial_rollout=False)
        executor._metric_checker = None
        executor._delete_store_refs = lambda refs: None
        executor._unreleased_store_refs = {}
        monkeypatch.setattr(rollout_executor_module, "CheckpointEvalFn", _SynchronousDisposable)
        monkeypatch.setattr(rollout_executor_module.event_analyzer, "run_analysis_from_args", lambda _args: None)
        monkeypatch.setattr(
            rollout_executor_module.event_analyzer, "run_sample_ownership_analysis", lambda *, args: None
        )
        monkeypatch.setattr(rollout_executor_module, "sweep_output_store", lambda args: disposed.append("sweep") or 0)

        await executor.dispose()
        await executor.dispose()

        assert disposed == ["train", "eval", "sweep"]

    @pytest.mark.parametrize("analysis_fails", [False, True])
    async def test_dispose_closes_rollout_http_clients_on_their_owning_loops(
        self, monkeypatch: pytest.MonkeyPatch, analysis_fails: bool
    ) -> None:
        """Rollout clients live on both the actor loop and AsyncLoopThread; dispose closes all of them before exit."""
        monkeypatch.setattr(http_utils, "_http_clients", {})
        monkeypatch.setattr(http_utils, "_client_concurrency", 4)

        local_client = http_utils._rollout_client()
        local_client._ensure_session()

        bg = AsyncLoopThread()

        async def _open_on_bg() -> http_utils._AiohttpRolloutClient:
            client = http_utils._rollout_client()
            client._ensure_session()
            return client

        disposed: list[str] = []
        executor = _inited_executor()
        executor._disposed = False
        executor.use_legacy_rollout_v1 = False
        executor.generate_rollout = _SynchronousDisposable(disposed, "train")
        executor.eval_generate_rollout = _SynchronousDisposable(disposed, "eval")
        executor.data_source = object()
        executor.args = make_args(ci_test=False, fully_async=False, partial_rollout=False)
        executor._metric_checker = None
        executor._delete_store_refs = lambda refs: None
        executor._unreleased_store_refs = {}
        monkeypatch.setattr(rollout_executor_module, "CheckpointEvalFn", _SynchronousDisposable)
        monkeypatch.setattr(rollout_executor_module.event_analyzer, "run_analysis_from_args", lambda _args: None)
        monkeypatch.setattr(
            rollout_executor_module.event_analyzer, "run_sample_ownership_analysis", lambda *, args: None
        )

        def _check_closed_before_sweep(_args) -> int:
            assert http_utils._http_clients == {}
            assert local_client.is_closed
            assert bg_client.is_closed
            disposed.append("sweep")
            return 0

        monkeypatch.setattr(rollout_executor_module, "sweep_output_store", _check_closed_before_sweep)

        try:
            bg_client = await asyncio.wrap_future(bg.submit(_open_on_bg()))
            if analysis_fails:

                def fail_analysis(_args):
                    raise RuntimeError("analysis failed")

                monkeypatch.setattr(rollout_executor_module.event_analyzer, "run_analysis_from_args", fail_analysis)
                with pytest.raises(RuntimeError, match="analysis failed"):
                    await executor.dispose()
                assert disposed == ["train"]
                assert http_utils._http_clients == {}
                assert local_client.is_closed and bg_client.is_closed
            else:
                await executor.dispose()
                assert disposed == ["train", "eval", "sweep"]
        finally:
            bg.loop.call_soon_threadsafe(bg.loop.stop)
            bg._thread.join(timeout=5.0)
            bg.loop.close()

    async def test_the_final_ownership_check_runs_before_the_run_ends(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Violations that only mature after the last get would otherwise never be checked."""
        checked: list[Namespace] = []
        executor = _inited_executor()
        executor._disposed = False
        executor.use_legacy_rollout_v1 = False
        executor.generate_rollout = None
        executor.eval_generate_rollout = None
        executor.data_source = object()
        executor.args = Namespace()
        executor._metric_checker = None
        executor._delete_store_refs = None
        monkeypatch.setattr(rollout_executor_module, "CheckpointEvalFn", _SynchronousDisposable)
        monkeypatch.setattr(rollout_executor_module.event_analyzer, "run_analysis_from_args", lambda _args: None)
        monkeypatch.setattr(
            rollout_executor_module.event_analyzer,
            "run_sample_ownership_analysis",
            lambda *, args: checked.append(args),
        )

        await executor.dispose()

        assert checked == [executor.args]


class TestSetEvalFleetInfo:
    async def test_setting_and_clearing_eval_fleet_info_changes_checkpoint_evaluation_routing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Installing a fleet pins checkpoint evals, while clearing it restores unpinned routing."""
        monkeypatch.setattr(inference_rollout_common, "load_tokenizer", lambda *args, **kwargs: object())
        monkeypatch.setattr(inference_rollout_common, "load_processor", lambda *args, **kwargs: object())
        controller = FakeInferenceController()
        provider = FakeInferenceControllerProvider(controller)
        eval_function = FakeEvalFunction()
        executor = _inited_executor()
        executor._disposed = False
        executor.args = make_rollout_config(
            chat_template_path=None,
            custom_eval_rollout_log_function_path=None,
            custom_generate_function_path=None,
            global_batch_size=1,
            hf_checkpoint="unused",
            log_passrate=False,
            n_samples_per_prompt=1,
            rollout_batch_size=1,
            rollout_max_response_len=16,
            rollout_num_gpus=1,
            rollout_num_gpus_per_engine=1,
            rollout_skip_special_tokens=True,
            rollout_stop=None,
            rollout_stop_token_ids=None,
            rollout_temperature=1.0,
            rollout_top_k=-1,
            rollout_top_p=1.0,
            save_debug_rollout_data=None,
            sglang_server_concurrency=2,
            wandb_always_use_train_step=False,
        )
        executor._inference_controller_provider = provider
        executor._eval_fleet = None
        executor._eval_lock = asyncio.Lock()
        executor.eval_generate_rollout = eval_function
        executor.last_get_rollout_id_of_model_id = {None: 9}
        executor._metric_checker = None
        info = EvalFleetInfo(router=HostAndPort(host="10.0.0.2", port=31000), engine_gpu_counts=[1, 1])
        controller.info = info

        await executor.set_eval_fleet_info(info)
        await executor._eval_checkpoint(
            rollout_id=5,
            hf_dir="/snap/step_5",
            export_time_seconds=None,
            require_marker=False,
        )
        await executor.set_eval_fleet_info(None)
        await executor._eval_checkpoint(
            rollout_id=6,
            hf_dir="/snap/step_6",
            export_time_seconds=None,
            require_marker=False,
        )

        assert controller.pins == [("/snap/step_5", "5")]
        first, second = eval_function.inputs
        assert isinstance(first.generate_state, GenerateState)
        assert first.generate_state.args.sglang_router_ip == info.router.host
        assert first.generate_state.args.sglang_router_port == info.router.port
        assert first.generate_state.args.inference_runtime_mut_state == InferenceRuntimeMutState(
            engine_count=2, gpu_count=2
        )
        assert second.generate_state is None


class _FakeDataSource(RolloutDataSource):
    def __init__(self, path: Path) -> None:
        self._path = path
        self.args = Namespace(load=path, rollout_global_dataset=False)
        self.loaded: list[Path] = []

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({"sample_group_index": 1, "sample_index": 1}, directory / "state.pt")

    def load(self, directory: Path) -> None:
        super().load(directory)
        self.loaded.append(directory)


class _CountingRolloutFn:
    def __init__(self, start_index: int = 0) -> None:
        self.next_index = start_index
        self.num_calls = 0

    def __call__(self, args, rollout_id, data_source, evaluation) -> RolloutFnTrainOutput:
        self.num_calls += 1
        self.next_index += 1
        sample = Sample(
            index=self.next_index,
            group_index=self.next_index,
            prompt="p",
            status=Sample.Status.COMPLETED,
        )
        return RolloutFnTrainOutput(samples=[[sample]])


def _load_executor_state(directory: Path, *, rollout_id: int) -> dict:
    path = compute_rollout_checkpoint_dir(directory, rollout_id=rollout_id) / "executor" / "state.pt"
    return torch.load(path, weights_only=False)


class _FakeObjectStore:
    def put(self, *, value, value_spec):
        return value


def _make_executor(tmp_path: Path, rollout_fn: _CountingRolloutFn) -> RolloutExecutor:
    executor = _inited_executor()
    executor.args = _make_runtime_args(load=str(tmp_path), save=str(tmp_path))
    executor.use_legacy_rollout_v1 = True
    executor.generate_rollout = rollout_fn
    executor.eval_generate_rollout = rollout_fn
    executor.data_source = _FakeDataSource(tmp_path)
    executor._train_parallel_configs_of_model_id = {None: make_train_parallel_config()}
    executor._weight_versions_of_model_id = {}
    executor.last_get_rollout_id_of_model_id = {}
    executor._unreleased_store_refs = {}
    executor.custom_convert_samples_to_train_data_func = None
    executor.custom_reward_post_process_func = None
    executor._output_snapshotter = _RolloutExecutorOutputSnapshotter(args=executor.args)
    return executor


@pytest.fixture(autouse=True)
def _stub_rollout_postprocessing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rollout_executor_module, "postprocess_rollout_data", lambda args, data, **kwargs: (data, {}))
    monkeypatch.setattr(rollout_executor_module, "assert_samples_weight_version_sane", lambda args, samples: None)


class TestOutputSnapshotReplay:
    async def test_checkpoint_stage_round_trips_real_event_snapshot_and_replay_pipeline(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """A checkpoint restores issued history without repeating terminal drops from any saved stage."""
        event_dir = tmp_path / "active-events"
        args = _make_runtime_args(
            load=str(tmp_path),
            requested_load=str(tmp_path),
            save=str(tmp_path),
            save_debug_event_data=str(event_dir),
            enable_sample_ownership_checker=True,
            global_batch_size=2,
            rewards_normalization=False,
        )
        raw = [[make_sample(group_index=group, index=group * 10)] for group in range(1, 4)]

        class AsyncRolloutFn(BaseRolloutFn):
            async def __call__(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput:
                return RolloutFnTrainOutput(samples=raw)

        class FailingRolloutFn(BaseRolloutFn):
            async def __call__(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput:
                raise AssertionError("restored raw handoff must replace generation")

        class Store:
            def put(self, *, value, value_spec):
                return _MooncakeStoreObjectRef(payload=value)

        monkeypatch.setattr(rollout_executor_module, "postprocess_rollout_data", postprocess_rollout_data)
        monkeypatch.setattr(rollout_executor_module, "log_rollout_data", lambda *args, **kwargs: None)
        monkeypatch.setattr(rollout_executor_module.object_store, "get_instance", Store)
        monkeypatch.setattr(
            "miles.ray.rollout.train_data_conversion.build_dp_schedule",
            lambda *args, **kwargs: DPSchedule(
                partitions=[[0]],
                micro_batch_indices=[[[0]]],
                num_microbatches=[1],
                num_rollouts=[1],
                num_trained_rollouts=[1],
                num_score_only_microbatches=0,
                num_scored_rollouts=1,
            ),
        )
        event_logger = EventLogger(log_dir=event_dir, source=SimpleProcessIdentity(component="rollout_executor"))
        set_event_logger(event_logger)
        try:
            data_source = _FakeDataSource(tmp_path)
            data_source.get_samples = lambda _num_samples: raw
            SampleOwnershipRecorder.install(args=args, data_source=data_source, current_rollout_id=lambda: 0)
            data_source.get_samples(1)
            rollout_fn = AsyncRolloutFn(RolloutFnConstructorInput(args=args, data_source=data_source))
            executor = _make_executor(tmp_path, _CountingRolloutFn())
            executor.data_source = data_source
            self._configure_async_executor(executor, args=args, rollout_fn=rollout_fn)
            await executor.get(rollout_id=1)
            await executor.save(0)
            (tmp_path / "latest_checkpointed_iteration.txt").write_text("0")

            resumed_fn = FailingRolloutFn(RolloutFnConstructorInput(args=args, data_source=_FakeDataSource(tmp_path)))
            resumed = _make_executor(tmp_path, _CountingRolloutFn())
            self._configure_async_executor(resumed, args=args, rollout_fn=resumed_fn)
            await resumed.load(0, load=str(tmp_path))
            await resumed.get(rollout_id=1)
        finally:
            set_event_logger(None)

        events = read_events(event_logger.log_dir)
        drops = [event for event in events if isinstance(event, ExplicitlyDroppedSamplesEvent)]
        assert [(event.source_sample_indices, event.reason) for event in drops] == [
            ([30], "trim"),
            ([20], "dp_schedule_trim"),
        ]

    @staticmethod
    def _configure_async_executor(executor: RolloutExecutor, *, args: Namespace, rollout_fn: BaseRolloutFn) -> None:
        executor.args = args
        executor._inference_controller_provider = FakeInferenceTopologyProvider(
            InferenceRuntimeImmutState(engine_count=8, gpu_count=8)
        )
        executor.use_legacy_rollout_v1 = False
        executor.generate_rollout = rollout_fn
        executor.eval_generate_rollout = rollout_fn
        executor._rollouts_since_publish_of_model_id = defaultdict(int)
        executor._metric_checker = None
        executor.custom_convert_samples_to_train_data_func = None
        executor.custom_reward_post_process_func = None
        executor._train_parallel_configs_of_model_id = {
            None: make_train_parallel_config(supports_precomputed_schedule=True)
        }

    async def test_a_pending_sample_snapshot_is_replayed_after_a_checkpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checkpoint replay hands a batch the trainer never received to the resumed run."""
        executor = _make_executor(tmp_path, _CountingRolloutFn())
        executor._output_snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})
        await executor.save(2)
        restored = _make_executor(tmp_path, _CountingRolloutFn())
        await restored.load(2, load=str(tmp_path))

        caller_loop = asyncio.get_running_loop()

        def convert(_args, data, **kwargs):
            assert asyncio.get_running_loop() is caller_loop
            return {"sample_indices": [sample.index for sample in data]}

        monkeypatch.setattr(rollout_executor_module, "convert_samples_to_train_data", convert)
        monkeypatch.setattr(rollout_executor_module, "split_train_data_by_dp", lambda *_args: [])
        monkeypatch.setattr(rollout_executor_module.object_store, "get_instance", _FakeObjectStore)
        assert (await restored.get(rollout_id=3)).sample_indices == [7]
        await restored.save(2)
        resumed_again = _make_executor(tmp_path, _CountingRolloutFn())
        await resumed_again.load(2, load=str(tmp_path))
        assert (await resumed_again.get(rollout_id=3)).sample_indices == [7]

    async def test_a_generated_batch_is_captured_before_a_concurrent_save_runs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An await between generation and capture would let a save in that window miss the new batch."""
        executor = _make_executor(tmp_path, _CountingRolloutFn())
        generated = asyncio.Event()

        async def generate_rollout_data(*, rollout_id: int, trainer_model_id: str | None):
            generated.set()
            return [Sample(index=7)], {}

        async def save_once_generated() -> None:
            await generated.wait()
            await executor.save(2)

        monkeypatch.setattr(executor, "_generate_rollout_data", generate_rollout_data)
        monkeypatch.setattr(rollout_executor_module, "convert_samples_to_train_data", lambda *_args, **_kw: {})
        monkeypatch.setattr(rollout_executor_module, "split_train_data_by_dp", lambda *_args: [])
        monkeypatch.setattr(rollout_executor_module.object_store, "get_instance", _FakeObjectStore)
        saving = asyncio.create_task(save_once_generated())
        await asyncio.sleep(0)

        await executor.get(rollout_id=3)
        await saving

        data, _metadata = _load_executor_state(tmp_path, rollout_id=2)[None, 3]
        assert [sample.index for sample in data] == [7]

    async def test_checkpoint_captures_state_without_waiting_for_suspended_get(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checkpointing snapshots current state atomically while generation is suspended."""
        executor = _make_executor(tmp_path, _CountingRolloutFn())
        entered, release = asyncio.Event(), asyncio.Event()

        async def generate_rollout_data(
            *, rollout_id: int, trainer_model_id: str | None
        ) -> tuple[list[Sample], dict[str, object]]:
            entered.set()
            await release.wait()
            return [Sample(index=7)], {}

        monkeypatch.setattr(executor, "_generate_rollout_data", generate_rollout_data)
        monkeypatch.setattr(rollout_executor_module, "convert_samples_to_train_data", lambda *_args, **_kw: {})
        monkeypatch.setattr(rollout_executor_module, "split_train_data_by_dp", lambda *_args: [])
        monkeypatch.setattr(rollout_executor_module.object_store, "get_instance", _FakeObjectStore)
        fetching = asyncio.create_task(executor.get(rollout_id=3))
        await entered.wait()
        await executor.save(2)
        assert _load_executor_state(tmp_path, rollout_id=2) == {}
        release.set()
        await fetching
        await executor.save(2)
        data, _metadata = _load_executor_state(tmp_path, rollout_id=2)[None, 3]
        assert [sample.index for sample in data] == [7]


class TestTrainDataPut:
    async def test_the_batch_is_put_off_the_loop(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The fully-async producer shares this loop, so a slow put must not hold it."""
        executor = _make_executor(tmp_path, _CountingRolloutFn())
        loop_thread = threading.current_thread()

        class Store:
            def put(self, *, value, value_spec):
                assert threading.current_thread() is not loop_thread
                return _MooncakeStoreObjectRef(payload=value)

        async def generate_rollout_data(*, rollout_id: int, trainer_model_id: str | None):
            return [Sample(index=7)], {}

        monkeypatch.setattr(executor, "_generate_rollout_data", generate_rollout_data)
        monkeypatch.setattr(
            rollout_executor_module, "convert_samples_to_train_data", lambda *_args, **_kw: {"sample_indices": [7]}
        )
        monkeypatch.setattr(rollout_executor_module, "split_train_data_by_dp", lambda *_args: [{}])
        monkeypatch.setattr(rollout_executor_module.object_store, "get_instance", Store)

        assert (await executor.get(rollout_id=3)).sample_indices == [7]


class TestSampleOwnershipRolloutId:
    async def test_samples_issued_during_a_get_are_recorded_against_that_rollout_id(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The data source issues samples mid-get, so the recorder must stamp the rollout being served."""
        event_dir = tmp_path / "events"
        executor = _make_executor(tmp_path, _CountingRolloutFn())
        executor.args = _make_runtime_args(
            load=str(tmp_path),
            save=str(tmp_path),
            save_debug_event_data=str(event_dir),
            enable_sample_ownership_checker=True,
        )
        executor.last_get_rollout_id_of_model_id = {}
        executor.data_source.get_samples = lambda _num_samples: [[make_sample(group_index=3, index=10)]]
        SampleOwnershipRecorder.install(
            args=executor.args,
            data_source=executor.data_source,
            current_rollout_id=lambda: rollout_executor_module._single_or_none(
                executor.last_get_rollout_id_of_model_id.values()
            ),
        )

        async def generate_rollout_data(*, rollout_id: int, trainer_model_id: str | None):
            executor.data_source.get_samples(1)
            return [Sample(index=10)], {}

        monkeypatch.setattr(executor, "_generate_rollout_data", generate_rollout_data)
        monkeypatch.setattr(rollout_executor_module, "convert_samples_to_train_data", lambda *_args, **_kw: {})
        monkeypatch.setattr(rollout_executor_module, "split_train_data_by_dp", lambda *_args: [])
        monkeypatch.setattr(rollout_executor_module.object_store, "get_instance", _FakeObjectStore)
        monkeypatch.setattr(
            rollout_executor_module.event_analyzer, "run_sample_ownership_analysis", lambda *, args: None
        )
        set_event_logger(EventLogger(log_dir=event_dir, source=SimpleProcessIdentity(component="rollout_executor")))
        try:
            await executor.get(rollout_id=7)
        finally:
            set_event_logger(None)

        [event] = [x for x in read_events(event_dir) if isinstance(x, DataSourceIssuedSamplesEvent)]
        assert event.rollout_id == 7


class TestGetPhaseTimers:
    async def test_conversion_and_store_put_are_timed_after_generation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A step's post-generation host work on the executor shows up as its own phases, not inside "rollout"."""
        executor = _make_executor(tmp_path, _CountingRolloutFn())
        executor.args = _make_runtime_args(load=str(tmp_path), save=str(tmp_path))
        phases: list[tuple[str, float, float]] = []

        async def generate_rollout_data(*, rollout_id: int, trainer_model_id: str | None):
            return [Sample(index=10)], {}

        monkeypatch.setattr(executor, "_generate_rollout_data", generate_rollout_data)
        monkeypatch.setattr(
            rollout_executor_module, "convert_samples_to_train_data", lambda *_args, **_kw: {"sample_indices": [10]}
        )
        shards = [_MooncakeStoreObjectRef(payload="shard-0"), _MooncakeStoreObjectRef(payload="shard-1")]
        monkeypatch.setattr(rollout_executor_module, "split_train_data_by_dp", lambda *_args: shards)
        monkeypatch.setattr(rollout_executor_module.object_store, "get_instance", _FakeObjectStore)
        monkeypatch.setattr(
            rollout_executor_module.event_analyzer, "run_sample_ownership_analysis", lambda *, args: None
        )
        timers = Timer()
        timers.event_sinks.append(lambda name, t0, t1: phases.append((name, t0, t1)))
        pack = await executor.get(rollout_id=7)

        assert pack.data_ref == shards
        assert [name for name, _t0, _t1 in phases] == ["convert_train_data", "store_train_data"]
        assert phases[0][2] <= phases[1][1]
        assert set(timers.log_dict()) == {"convert_train_data", "store_train_data"}

    async def test_concurrent_gets_of_two_trainer_models_time_their_phases_separately(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Multi-policy runs call get() for each model concurrently; the store put awaits, so both models are inside
        their store phase at once. Each model's phases carry its own timer name, like its "rollout" timer."""
        executor = _make_executor(tmp_path, _CountingRolloutFn())
        executor.args = _make_runtime_args(load=str(tmp_path), save=str(tmp_path))
        executor._train_parallel_configs_of_model_id = {
            model_id: make_train_parallel_config() for model_id in ("policy_a", "policy_b")
        }
        both_putting = threading.Barrier(2, timeout=10)

        class _OverlappingObjectStore:
            def put(self, *, value, value_spec):
                both_putting.wait()
                return value

        async def generate_rollout_data(*, rollout_id: int, trainer_model_id: str | None):
            return [Sample(index=10)], {}

        monkeypatch.setattr(executor, "_generate_rollout_data", generate_rollout_data)
        monkeypatch.setattr(
            rollout_executor_module, "convert_samples_to_train_data", lambda *_args, **_kw: {"sample_indices": [10]}
        )
        monkeypatch.setattr(
            rollout_executor_module,
            "split_train_data_by_dp",
            lambda *_args: [_MooncakeStoreObjectRef(payload="shard-0")],
        )
        monkeypatch.setattr(rollout_executor_module.object_store, "get_instance", _OverlappingObjectStore)
        monkeypatch.setattr(
            rollout_executor_module.event_analyzer, "run_sample_ownership_analysis", lambda *, args: None
        )
        timers = Timer()

        packs = await asyncio.gather(
            executor.get(rollout_id=7, trainer_model_id="policy_a"),
            executor.get(rollout_id=7, trainer_model_id="policy_b"),
        )

        assert [len(pack.data_ref) for pack in packs] == [1, 1]
        assert set(timers.log_dict()) == {
            f"{model_id}/{phase}"
            for model_id in ("policy_a", "policy_b")
            for phase in ("convert_train_data", "store_train_data")
        }


class _CustomDataSource:
    def save(self, directory: Path) -> None:
        pass

    def load(self, directory: Path) -> None:
        pass


class TestOneDirectoryPerRolloutCheckpoint:
    async def test_checkpoint_progress_prunes_each_policy_on_save_and_load(self, tmp_path: Path) -> None:
        """Only the matching model checkpoint can retire an executor snapshot."""
        executor = _make_executor(tmp_path, _CountingRolloutFn())
        for model_id in ["solver", "verifier"]:
            executor._output_snapshotter.capture(
                trainer_model_id=model_id, rollout_id=4, data=[Sample(index=4)], metadata={}
            )
        await executor.save(4, completed_rollout_ids={"solver": 4, "verifier": 2})
        assert set(_load_executor_state(tmp_path, rollout_id=4)) == {("verifier", 4)}

        restored = _make_executor(tmp_path, _CountingRolloutFn())
        await restored.load(4, load=str(tmp_path), completed_rollout_ids={"solver": 4, "verifier": 4})
        assert restored._output_snapshotter.get(trainer_model_id="verifier", rollout_id=4) is None

    async def test_the_directory_appears_only_after_every_component_saved(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A half-written checkpoint under the published name would be restored as if it were whole."""
        executor = _make_executor(tmp_path, _CountingRolloutFn())
        published = compute_rollout_checkpoint_dir(tmp_path, rollout_id=2)
        original = executor._output_snapshotter.save

        def save(directory: Path) -> None:
            assert not published.exists()
            original(directory)

        monkeypatch.setattr(executor._output_snapshotter, "save", save)

        await executor.save(2)

        assert sorted(one.name for one in published.iterdir()) == ["data_source", "executor"]

    async def test_an_interrupted_save_publishes_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A crash mid-save must leave no directory a resume would trust, and no rubbish behind either."""
        executor = _make_executor(tmp_path, _CountingRolloutFn())

        def fail(directory: Path) -> None:
            raise RuntimeError("save interrupted")

        monkeypatch.setattr(executor._output_snapshotter, "save", fail)
        with pytest.raises(RuntimeError, match="save interrupted"):
            await executor.save(2)

        assert not compute_rollout_checkpoint_dir(tmp_path, rollout_id=2).exists()
        assert list((tmp_path / "rollout").glob(".tmp-*")) == []

    async def test_saving_the_same_rollout_again_replaces_the_published_directory(self, tmp_path: Path) -> None:
        """A re-save of one rollout id has to land whole, so the old directory is swapped out, not written into."""
        executor = _make_executor(tmp_path, _CountingRolloutFn())
        await executor.save(2)
        executor._output_snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})

        await executor.save(2)

        data, _metadata = _load_executor_state(tmp_path, rollout_id=2)[None, 3]
        assert [sample.index for sample in data] == [7]

    async def test_a_restored_trainer_requires_the_rollout_directory(self, tmp_path: Path) -> None:
        """A numbered trainer checkpoint cannot resume with absent rollout-side state."""
        executor = _make_executor(tmp_path, _CountingRolloutFn())

        with pytest.raises(AssertionError, match="cannot resume that state"):
            await executor.load(5, load=str(tmp_path))

    async def test_a_step_that_was_never_trained_is_refused(self, tmp_path: Path) -> None:
        """A run whose trainer starts from scratch has no rollout state, and must not be asked for any."""
        executor = _make_executor(tmp_path, _CountingRolloutFn())

        with pytest.raises(AssertionError, match="is not a trained step"):
            await executor.load(-1, load=str(tmp_path))

        assert executor.data_source.loaded == []

    async def test_a_file_missing_from_the_directory_is_refused(self, tmp_path: Path) -> None:
        """The directory is published whole, so a file missing inside it is corruption, not a fresh start."""
        executor = _make_executor(tmp_path, _CountingRolloutFn())
        await executor.save(5)
        (compute_rollout_checkpoint_dir(tmp_path, rollout_id=5) / "executor" / "state.pt").unlink()

        with pytest.raises(AssertionError, match="executor/state.pt"):
            await executor.load(5, load=str(tmp_path))

    async def test_a_custom_data_source_does_not_imply_the_builtin_state_file(self, tmp_path: Path) -> None:
        """A custom source keeps its own checkpoint contract instead of writing the built-in cursor file."""
        executor = _make_executor(tmp_path, _CountingRolloutFn())
        executor.data_source = _CustomDataSource()

        await executor.save(5)
        await executor.load(5, load=str(tmp_path))

        assert not (compute_rollout_checkpoint_dir(tmp_path, rollout_id=5) / "data_source").exists()

    @pytest.mark.parametrize(
        ("store_client", "log"),
        [
            ("works", None),
            ("fails", "Failed to delete 1 output store refs"),
            (None, "Not deleting 1 restored output store refs"),
        ],
        ids=["store", "failing-store", "no-store"],
    )
    async def test_restored_output_store_refs_are_settled_when_loading_ends(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        store_client: str | None,
        log: str | None,
    ) -> None:
        """A dropped restored batch's refs are deleted at load; a failed delete or a run without a client only logs."""
        monkeypatch.setattr(dropped, "_dropped", {})
        saved = _make_executor(tmp_path, _CountingRolloutFn())
        saved._output_snapshotter.capture(
            trainer_model_id=None, rollout_id=6, data=[sample_owning("stored")], metadata={}
        )
        await saved.save(5)

        deleted: list[list[str]] = []

        def delete(refs):
            if store_client == "fails":
                raise RuntimeError("Mooncake remove failed")
            deleted.append([ref.key for ref in refs])

        executor = _make_executor(tmp_path, _CountingRolloutFn())
        executor._delete_store_refs = None if store_client is None else delete
        await executor.load(5, load=str(tmp_path))

        assert deleted == ([["stored"]] if store_client == "works" else [])
        assert take_dropped_refs() == {}
        assert log is None or log in caplog.text

    async def test_a_run_that_saves_nowhere_refuses_to_save(self, tmp_path: Path) -> None:
        """Without --save the orchestration never asks for a checkpoint, so a save is a bug."""
        executor = _make_executor(tmp_path, _CountingRolloutFn())
        executor.args.save = None

        with pytest.raises(AssertionError, match="only saves when --save"):
            await executor.save(2)

        assert not (tmp_path / "rollout").exists()

    async def test_a_configured_event_log_must_reach_the_checkpoint(self, tmp_path: Path) -> None:
        """An accounting-enabled run cannot publish a checkpoint that forgot the issued and terminal events."""
        executor = _make_executor(tmp_path, _CountingRolloutFn())
        executor.args.save_debug_event_data = str(tmp_path / "absent-events")

        with pytest.raises(AssertionError, match="absent-events"):
            await executor.save(5)

        assert not compute_rollout_checkpoint_dir(tmp_path, rollout_id=5).exists()


class TestRolloutCheckpointDir:
    def test_every_rollout_gets_its_own_directory(self, tmp_path: Path) -> None:
        """The rollout id names the directory, so two checkpoints never share one."""
        assert compute_rollout_checkpoint_dir(tmp_path, rollout_id=3) == tmp_path / "rollout" / "3"


class TestRolloutExecutorTryGet:
    @staticmethod
    def _configure(executor: RolloutExecutor, *, args: Namespace, rollout_fn: BaseRolloutFn) -> None:
        executor.args = args
        executor.use_legacy_rollout_v1 = False
        executor.generate_rollout = rollout_fn
        executor.eval_generate_rollout = rollout_fn
        executor._rollouts_since_publish_of_model_id = defaultdict(int)
        executor._weight_versions_of_model_id = {None: 3}
        executor._metric_checker = None
        executor.custom_convert_samples_to_train_data_func = None
        executor.custom_reward_post_process_func = None
        executor._train_parallel_configs_of_model_id = {None: None}

    @pytest.mark.parametrize("get_batch", [RolloutExecutor.get, RolloutExecutor.try_get])
    async def test_rollout_time_includes_sample_reporting_and_debug_dump(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, get_batch
    ) -> None:
        now = 100.0

        class _ReadyRolloutFn(BaseRolloutFn):
            async def __call__(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput:
                nonlocal now
                now += 5.0
                return RolloutFnTrainOutput(samples=[[Sample(index=9)]])

            try_get = __call__

        def spend_one_second(*args, **kwargs) -> None:
            nonlocal now
            now += 1.0

        executor = _make_executor(tmp_path, _CountingRolloutFn())
        args = _make_runtime_args(starts_inference_engines=False, debug_skip_weight_update=True)
        self._configure(
            executor, args=args, rollout_fn=_ReadyRolloutFn(RolloutFnConstructorInput(args, executor.data_source))
        )
        log = Mock()
        monkeypatch.setattr(rollout_executor_module, "time", Namespace(time=lambda: now))
        monkeypatch.setattr(rollout_executor_module, "report_rollout_samples", spend_one_second)
        monkeypatch.setattr(rollout_executor_module, "save_debug_rollout_data", spend_one_second)
        monkeypatch.setattr(rollout_executor_module, "log_rollout_data", log)
        monkeypatch.setattr(executor, "_pack_rollout_data", AsyncMock())

        await get_batch(executor, rollout_id=5)

        log.assert_called_once()
        assert log.call_args.args[4] == 7.0  # 5s generating, 1s reporting, 1s dumping

    async def test_miss_skips_controller_refresh_and_leaves_state_untouched(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _MissRolloutFn(BaseRolloutFn):
            def __call__(self, input):
                raise AssertionError("try_get must not call __call__")

            async def try_get(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput | None:
                return None

        executor = _make_executor(tmp_path, _CountingRolloutFn())
        args = _make_runtime_args(load=str(tmp_path), save=str(tmp_path), starts_inference_engines=True)
        self._configure(
            executor, args=args, rollout_fn=_MissRolloutFn(RolloutFnConstructorInput(args, executor.data_source))
        )
        executor.last_get_rollout_id_of_model_id = {None: 4}
        executor._unreleased_store_refs = {4: {}}
        executor._rollouts_since_publish_of_model_id[None] = 1

        async def fail_refresh() -> None:
            raise AssertionError("try_get must not acquire inference_controller lock via refresh")

        ownership_checks = 0

        def count_ownership(*, args: Any) -> None:
            nonlocal ownership_checks
            ownership_checks += 1

        monkeypatch.setattr(executor, "_refresh_inference_runtime_mut_state", fail_refresh)
        monkeypatch.setattr(rollout_executor_module.event_analyzer, "run_sample_ownership_analysis", count_ownership)

        assert await executor.try_get(rollout_id=5, weight_version=4) is None
        assert executor.last_get_rollout_id_of_model_id == {None: 4}
        assert executor._unreleased_store_refs == {4: {}}
        assert executor._rollouts_since_publish_of_model_id[None] == 1
        assert executor._weight_versions_of_model_id == {None: 3}
        assert ownership_checks == 0

    async def test_hit_uses_target_weight_version_without_mutating_committed_version(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen_inputs: list[RolloutFnTrainInput] = []

        class _HitRolloutFn(BaseRolloutFn):
            def __call__(self, input):
                raise AssertionError("try_get must not call __call__")

            async def try_get(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput | None:
                seen_inputs.append(input)
                return RolloutFnTrainOutput(samples=[[Sample(index=9, response="ok", response_length=1)]], metrics={})

        executor = _make_executor(tmp_path, _CountingRolloutFn())
        args = _make_runtime_args(
            load=str(tmp_path),
            save=str(tmp_path),
            starts_inference_engines=True,
            debug_skip_weight_update=True,
        )
        self._configure(
            executor, args=args, rollout_fn=_HitRolloutFn(RolloutFnConstructorInput(args, executor.data_source))
        )

        async def fail_refresh() -> None:
            raise AssertionError("try_get must not refresh inference state")

        monkeypatch.setattr(executor, "_refresh_inference_runtime_mut_state", fail_refresh)
        monkeypatch.setattr(
            rollout_executor_module.event_analyzer, "run_sample_ownership_analysis", lambda *, args: None
        )
        monkeypatch.setattr(
            rollout_executor_module, "postprocess_rollout_data", lambda _a, groups, **_kw: ([groups[0][0]], {"m": 1})
        )
        monkeypatch.setattr(rollout_executor_module, "log_rollout_data", lambda *_a, **_kw: None)
        monkeypatch.setattr(
            rollout_executor_module,
            "convert_samples_to_train_data",
            lambda _a, data, **_kw: {"sample_indices": [s.index for s in data]},
        )
        monkeypatch.setattr(rollout_executor_module, "split_train_data_by_dp", lambda *_a: [])
        monkeypatch.setattr(rollout_executor_module.object_store, "get_instance", _FakeObjectStore)

        pack = await executor.try_get(rollout_id=5, weight_version=4)
        assert pack is not None and pack.sample_indices == [9]
        assert [(inp.rollout_id, inp.weight_version) for inp in seen_inputs] == [(5, 4)]
        assert executor._weight_versions_of_model_id == {None: 3}
        assert executor.last_get_rollout_id_of_model_id == {None: 5}
        assert executor._rollouts_since_publish_of_model_id[None] == 1
        assert 5 in executor._unreleased_store_refs

    async def test_reuses_restored_snapshot_directly_and_returns_none_for_legacy_or_debug_data(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        saved = _make_executor(tmp_path, _CountingRolloutFn())
        saved._output_snapshotter.capture(trainer_model_id=None, rollout_id=6, data=[Sample(index=12)], metadata={})
        await saved.save(5)

        restored = _make_executor(tmp_path, _CountingRolloutFn())
        await restored.load(5, load=str(tmp_path))

        class _NeverRolloutFn(BaseRolloutFn):
            def __call__(self, input):
                raise AssertionError("must not call __call__")

            async def try_get(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput | None:
                raise AssertionError("must not call rollout_fn.try_get on snapshot replay")

        self._configure(
            restored,
            args=restored.args,
            rollout_fn=_NeverRolloutFn(RolloutFnConstructorInput(restored.args, restored.data_source)),
        )
        monkeypatch.setattr(
            rollout_executor_module.event_analyzer, "run_sample_ownership_analysis", lambda *, args: None
        )
        monkeypatch.setattr(
            rollout_executor_module,
            "convert_samples_to_train_data",
            lambda _a, data, **_kw: {"sample_indices": [s.index for s in data]},
        )
        monkeypatch.setattr(rollout_executor_module, "split_train_data_by_dp", lambda *_a: [])
        monkeypatch.setattr(rollout_executor_module.object_store, "get_instance", _FakeObjectStore)

        pack = await restored.try_get(rollout_id=6, weight_version=2)
        assert pack is not None and pack.sample_indices == [12]
        assert restored._rollouts_since_publish_of_model_id[None] == 0

        restored.use_legacy_rollout_v1 = True
        assert await restored.try_get(rollout_id=7, weight_version=2) is None
        restored.use_legacy_rollout_v1 = False
        restored.args = Namespace(**{**vars(restored.args), "load_debug_rollout_data": str(tmp_path)})
        assert await restored.try_get(rollout_id=7, weight_version=2) is None
