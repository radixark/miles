from __future__ import annotations

import logging
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import ray
from tests.fast.ray.rollout.conftest import (
    FakeInferenceTopologyProvider,
    make_args,
    make_rollout_config,
    make_samples_grouped,
)
from tests.fast.train_parallel_config_utils import make_train_parallel_config

from miles.ray.rollout.debug_data import save_debug_rollout_data
from miles.ray.rollout.rollout_executor import RolloutExecutor, _compute_rollout_function_config
from miles.rollout.base_types import (
    BaseRolloutFn,
    RolloutFnEvalInput,
    RolloutFnEvalOutput,
    RolloutFnTrainInput,
    RolloutFnTrainOutput,
)
from miles.rollout.checkpoint_eval import CheckpointEvalFn
from miles.utils.args.component_rollout import InferenceRuntimeImmutState
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.types import WeightVersionSpan, WeightVersionsPerCall
from miles.utils.weight_version import max_rollouts_without_published_weight_version


@pytest.fixture
def http_client_calls(monkeypatch) -> list[str]:
    import miles.ray.rollout.rollout_executor as rexec

    recorded: list[str] = []
    monkeypatch.setattr(rexec, "init_http_client", lambda args: recorded.append("init_http_client"))
    return recorded


@pytest.fixture
def own_args_resolutions(monkeypatch) -> list[tuple[str, object]]:
    import miles.ray.rollout.rollout_executor as rexec

    recorded: list[tuple[str, object]] = []

    async def _record_router(args, **kwargs):
        recorded.append(("resolve_router_addrs", args))
        return {}

    async def _record_session(args, **kwargs):
        recorded.append(("wait_session_server_ready", args))
        return {}

    monkeypatch.setattr(rexec, "resolve_router_addrs", _record_router)
    monkeypatch.setattr(rexec, "wait_session_server_ready", _record_session)
    return recorded


@pytest.fixture
def patch_low_level(monkeypatch, http_client_calls, own_args_resolutions):
    import miles.ray.rollout.rollout_executor as rexec

    monkeypatch.setattr(rexec, "configure_logger", lambda *a, **kw: None)
    monkeypatch.setattr(rexec, "init_tracking", lambda *a, **kw: None)
    monkeypatch.setattr(rexec, "load_function", lambda path: lambda *a, **kw: None)
    monkeypatch.setattr(rexec, "load_rollout_function", lambda input, path: lambda *a, **kw: None)
    monkeypatch.setattr(rexec, "log_rollout_data", lambda *a, **kw: None)
    monkeypatch.setattr(rexec, "log_eval_rollout_data", lambda *a, **kw: None)
    monkeypatch.setattr(rexec, "save_debug_rollout_data", lambda *a, **kw: None)


class _NeverUsedProvider:
    async def get_addrs(self, worker_name: str):
        raise AssertionError("the stubbed resolution must not ask the provider for an address")


async def _make_executor(args):
    executor = RolloutExecutor(
        args=args,
        router_providers=[_NeverUsedProvider()],
        session_server_provider=None,
        inference_controller_provider=FakeInferenceTopologyProvider(
            InferenceRuntimeImmutState(engine_count=8, gpu_count=8)
        ),
    )
    await executor.init()
    return executor


def _make_test_args(**overrides):
    return make_rollout_config(
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        use_wandb=False,
        use_tensorboard=False,
        use_mlflow=False,
        use_distributed_post=False,
        **overrides,
    )


def _checkpoint_args(tmp_path, **overrides):
    return _make_test_args(save=str(tmp_path), **overrides)


@pytest.mark.asyncio
class TestProcessSetup:
    async def test_initializes_the_http_client(self, ray_local_mode, patch_low_level, http_client_calls):
        """The rollout functions issue their HTTP from this actor, so the client is created here."""
        await _make_executor(_make_test_args())

        assert http_client_calls == ["init_http_client"]

    async def test_initializes_the_http_client_in_debug_train_only(
        self, ray_local_mode, patch_low_level, http_client_calls
    ):
        """A snapshot-eval fleet may exist in this mode; init_http_client itself decides whether there is anything to talk to."""
        args = _make_test_args(debug_train_only=True)

        await _make_executor(args)

        assert http_client_calls == ["init_http_client"]

    async def test_it_resolves_the_router_and_session_servers_on_its_own_args(
        self, ray_local_mode, patch_low_level, own_args_resolutions
    ):
        """The platform builds the executor before the driver resolves anything, so it must resolve for itself."""
        args = _make_test_args()

        executor = await _make_executor(args)

        assert [name for name, _ in own_args_resolutions] == ["resolve_router_addrs", "wait_session_server_ready"]
        assert all(seen is executor.args for _, seen in own_args_resolutions)

    async def test_it_resolves_nothing_in_debug_train_only(
        self, ray_local_mode, patch_low_level, own_args_resolutions
    ):
        """No engines and no session servers exist in this mode, so there is nothing to wait for."""
        args = _make_test_args(debug_train_only=True)

        await _make_executor(args)

        assert own_args_resolutions == []


@pytest.mark.asyncio
class TestRolloutFunctionConstruction:
    async def test_debug_rollout_replay_skips_class_based_rollout_construction(
        self,
        ray_local_mode,
        tmp_path,
        patch_low_level,
        monkeypatch,
    ):
        """Replaying dumped rollout data must not build the rollout functions."""
        import miles.ray.rollout.rollout_executor as rexec

        args = _make_test_args(
            debug_train_only=True, load_debug_rollout_data=str(tmp_path / "rollout-{rollout_id}.pt")
        )
        monkeypatch.delenv("MILES_USE_LEGACY_ROLLOUT_V1", raising=False)

        def fail_if_loaded(*args, **kwargs):
            pytest.fail("debug rollout replay must not construct rollout functions")

        monkeypatch.setattr(rexec, "load_rollout_function", fail_if_loaded)

        executor = await _make_executor(args)

        assert executor.generate_rollout is None
        assert executor.eval_generate_rollout is None

    async def test_debug_train_only_without_replay_constructs_rollout_function(
        self,
        ray_local_mode,
        tmp_path,
        patch_low_level,
        monkeypatch,
    ):
        """Without replay data, debug_train_only still builds both rollout functions."""
        import miles.ray.rollout.rollout_executor as rexec

        args = _make_test_args(debug_train_only=True)
        monkeypatch.delenv("MILES_USE_LEGACY_ROLLOUT_V1", raising=False)
        loaded_paths: list[str] = []

        def record_load(input, path):
            loaded_paths.append(path)
            return lambda *args, **kwargs: None

        monkeypatch.setattr(rexec, "load_rollout_function", record_load)

        executor = await _make_executor(args)

        assert loaded_paths == [args.rollout_function_path, args.eval_function_path]
        assert executor.generate_rollout is not None
        assert executor.eval_generate_rollout is not None


@pytest.mark.asyncio
class TestGenerate:
    async def test_invokes_rollout_fn_with_correct_input_and_returns_dp_split(self, ray_local_mode, patch_low_level):
        """generate passes a train input and returns the samples split per dp rank."""
        args = _make_test_args(global_batch_size=8)

        executor = await _make_executor(args)
        executor.set_train_parallel_config(make_train_parallel_config(dp_size=2))

        captured: list = []

        def fake_rollout_fn(input):
            captured.append(input)
            return RolloutFnTrainOutput(
                samples=[make_samples_grouped(n_groups=2, group_size=4)],
                metrics={"my_metric": 1.23},
            )

        executor.generate_rollout = fake_rollout_fn

        result = await executor.get(rollout_id=42)

        assert len(captured) == 1
        assert isinstance(captured[0], RolloutFnTrainInput)
        assert captured[0].rollout_id == 42
        data_refs = result.data_ref
        assert len(data_refs) == 2
        partitions = ray.get([ref.payload for ref in data_refs])
        for partition in partitions:
            assert "tokens" in partition
            assert "rewards" in partition
            assert "loss_masks" in partition
            assert len(partition["tokens"]) == 4

    async def test_rejects_samples_generated_under_the_default_weight_version(self, ray_local_mode, patch_low_level):
        """A batch carrying the sglang never-updated version must fail get(), not reach training."""
        args = _make_test_args(global_batch_size=8)

        executor = await _make_executor(args)
        executor.set_train_parallel_config(make_train_parallel_config(dp_size=2))

        samples = make_samples_grouped(n_groups=2, group_size=4)
        samples[0].weight_versions = [
            WeightVersionsPerCall(spans=[WeightVersionSpan(version="default", abs_start=0, abs_end=1)])
        ]

        executor.generate_rollout = lambda input: RolloutFnTrainOutput(samples=[samples], metrics=None)

        with pytest.raises(AssertionError, match="never updated"):
            await executor.get(rollout_id=42)

    async def test_a_frozen_weight_version_eventually_fails_the_run(self, ray_local_mode, patch_low_level):
        """A driver that never forwards the version must fail loudly, not silently disable staleness filtering."""
        args = _make_test_args(global_batch_size=8)

        executor = await _make_executor(args)
        executor.set_train_parallel_config(make_train_parallel_config(dp_size=2))
        executor.generate_rollout = lambda input: RolloutFnTrainOutput(
            samples=[make_samples_grouped(n_groups=2, group_size=4)], metrics=None
        )

        with pytest.raises(AssertionError, match="set_weight_version"):
            for rollout_id in range(max_rollouts_without_published_weight_version(args) + 1):
                await executor.get(rollout_id=rollout_id)

    async def test_publishing_a_version_every_step_keeps_the_run_alive(self, ray_local_mode, patch_low_level):
        """The supported driver publishes after each update, which must never trip the staleness assert."""
        args = _make_test_args(global_batch_size=8)

        executor = await _make_executor(args)
        executor.set_train_parallel_config(make_train_parallel_config(dp_size=2))
        executor.generate_rollout = lambda input: RolloutFnTrainOutput(
            samples=[make_samples_grouped(n_groups=2, group_size=4)], metrics=None
        )

        for rollout_id in range(3 * max_rollouts_without_published_weight_version(args)):
            executor.set_weight_version(rollout_id)
            await executor.get(rollout_id=rollout_id)

    async def test_does_not_touch_the_inference_side(self, ray_local_mode, patch_low_level):
        """The controller is a driver-side object the executor cannot reach, so generate must not need it."""
        args = _make_test_args(global_batch_size=4)

        executor = await _make_executor(args)
        executor.set_train_parallel_config(make_train_parallel_config(dp_size=1))
        executor.generate_rollout = lambda input: RolloutFnTrainOutput(
            samples=[make_samples_grouped(n_groups=1, group_size=4)], metrics={}
        )

        await executor.get(rollout_id=7)

        assert not hasattr(executor, "servers")
        assert not hasattr(executor, "_health_monitors")


class _RecordingRolloutFn(BaseRolloutFn):
    def __init__(self, name: str, log: list[tuple[str, str]]) -> None:
        self._name = name
        self._log = log

    def __call__(self, input):
        raise AssertionError("not exercised by the checkpointing tests")

    def save(self, directory: Path) -> None:
        self._log.append((self._name, "save"))

    def load(self, directory: Path) -> None:
        self._log.append((self._name, "load"))


class _RecordingEventLoggerCheckpoint:
    SNAPSHOT_DIRNAME = "debug_events"

    def __init__(self) -> None:
        self.restored: list = []
        self.snapshots: list[tuple] = []

    def restore(self, args) -> None:
        self.restored.append(args)

    def snapshot(self, args: Namespace, directory: Path) -> None:
        self.snapshots.append((args, directory))


@pytest.mark.asyncio
class TestCheckpointing:
    async def test_save_and_load_reach_every_distinct_rollout_function(
        self,
        ray_local_mode,
        patch_low_level,
        monkeypatch,
        tmp_path,
    ):
        """Both the train and the eval instance carry state, so each is written and read back in turn."""
        import miles.ray.rollout.rollout_executor as rexec

        monkeypatch.setattr(rexec, "event_logger_checkpoint", MagicMock())
        args = _checkpoint_args(tmp_path, rollout_global_dataset=False)

        executor = await _make_executor(args)
        executor.use_legacy_rollout_v1 = False
        calls: list[tuple[str, str]] = []
        executor.generate_rollout = _RecordingRolloutFn("train", calls)
        executor.eval_generate_rollout = _RecordingRolloutFn("eval", calls)
        executor.data_source = MagicMock()

        await executor.save(rollout_id=7, loop_settings=None)
        await executor.load(rollout_id=7, load=str(tmp_path))

        assert calls == [
            ("train", "save"),
            ("eval", "save"),
            ("train", "load"),
            ("eval", "load"),
        ]

    async def test_save_forwards_to_the_data_source_for_a_global_dataset(
        self,
        ray_local_mode,
        patch_low_level,
        monkeypatch,
        tmp_path,
    ):
        """With a global dataset both the data source and the rollout functions are checkpointed."""
        import miles.ray.rollout.rollout_executor as rexec

        monkeypatch.setattr(rexec, "event_logger_checkpoint", MagicMock())
        args = _checkpoint_args(tmp_path, rollout_global_dataset=True)

        executor = await _make_executor(args)
        executor.use_legacy_rollout_v1 = False
        calls: list[tuple[str, str]] = []
        executor.generate_rollout = _RecordingRolloutFn("train", calls)
        executor.eval_generate_rollout = _RecordingRolloutFn("eval", calls)
        executor.data_source = MagicMock()

        await executor.save(rollout_id=5, loop_settings=None)

        executor.data_source.save.assert_called_once()
        assert ("train", "save") in calls

    async def test_save_forwards_to_the_data_source_without_a_global_dataset(
        self,
        ray_local_mode,
        patch_low_level,
        monkeypatch,
        tmp_path,
    ):
        """A custom data source is saved as unconditionally as it is loaded, so its state can be restored."""
        import miles.ray.rollout.rollout_executor as rexec

        monkeypatch.setattr(rexec, "event_logger_checkpoint", MagicMock())
        args = _checkpoint_args(tmp_path, rollout_global_dataset=False)

        executor = await _make_executor(args)
        executor.use_legacy_rollout_v1 = False
        calls: list[tuple[str, str]] = []
        executor.generate_rollout = _RecordingRolloutFn("train", calls)
        executor.eval_generate_rollout = _RecordingRolloutFn("eval", calls)
        executor.data_source = MagicMock()

        await executor.save(rollout_id=3, loop_settings=None)
        await executor.load(rollout_id=3, load=str(tmp_path))

        executor.data_source.save.assert_called_once()
        executor.data_source.load.assert_called_once()
        assert ("train", "save") in calls

    async def test_legacy_function_path_does_not_get_save_load(
        self,
        ray_local_mode,
        patch_low_level,
        monkeypatch,
        tmp_path,
    ):
        """Without the experimental flag the rollout functions are bare callables, so they are not checkpointed."""
        import miles.ray.rollout.rollout_executor as rexec

        monkeypatch.setattr(rexec, "event_logger_checkpoint", MagicMock())
        args = _checkpoint_args(tmp_path, rollout_global_dataset=False)

        executor = await _make_executor(args)
        executor.use_legacy_rollout_v1 = True
        executor.generate_rollout = lambda *a, **kw: None
        executor.eval_generate_rollout = lambda *a, **kw: None
        executor.data_source = MagicMock()

        await executor.save(rollout_id=1, loop_settings=None)
        await executor.load(rollout_id=1, load=str(tmp_path))

        executor.data_source.load.assert_called_once()

    async def test_save_snapshots_the_event_log_for_the_rollout_id(
        self,
        ray_local_mode,
        patch_low_level,
        monkeypatch,
        tmp_path,
    ):
        """The audit event log is checkpointed alongside the rollout state it explains."""
        import miles.ray.rollout.rollout_executor as rexec

        recorder = _RecordingEventLoggerCheckpoint()
        monkeypatch.setattr(rexec, "event_logger_checkpoint", recorder)
        args = _checkpoint_args(tmp_path, rollout_global_dataset=False)

        executor = await _make_executor(args)
        executor.use_legacy_rollout_v1 = False
        executor.generate_rollout = _RecordingRolloutFn("train", [])
        executor.eval_generate_rollout = None
        executor.data_source = MagicMock()

        await executor.save(rollout_id=9, loop_settings=None)

        assert [one for one, _ in recorder.snapshots] == [args]


@pytest.mark.asyncio
class TestEval:
    async def test_invokes_eval_fn_with_eval_input(self, ray_local_mode, patch_low_level):
        """eval passes an eval input carrying the rollout id."""
        executor = await _make_executor(_make_test_args())

        captured: list = []

        def fake_eval_fn(input):
            captured.append(input)
            return RolloutFnEvalOutput(data={"my_dataset": {"rewards": [0.5, 1.0]}}, metrics={})

        executor.eval_generate_rollout = fake_eval_fn

        await executor.eval(rollout_id=10)

        assert len(captured) == 1
        assert isinstance(captured[0], RolloutFnEvalInput)
        assert captured[0].rollout_id == 10

    async def test_skipped_in_debug_train_only_mode(self, ray_local_mode, patch_low_level):
        """debug_train_only short-circuits eval before the rollout function runs."""
        args = _make_test_args(debug_train_only=True)

        executor = await _make_executor(args)

        called: list = []
        executor.eval_generate_rollout = lambda inp: called.append(inp)

        await executor.eval(rollout_id=10)

        assert called == []


class _NamedRolloutFn(BaseRolloutFn):
    def __init__(self, path: str) -> None:
        self.path = path

    def __call__(self, input):
        raise AssertionError("not exercised by the loading tests")


@pytest.mark.asyncio
class TestRolloutFunctionLoading:
    async def test_matching_train_and_eval_paths_share_one_rollout_instance(
        self, ray_local_mode, patch_low_level, monkeypatch
    ):
        """One configured path means one stateful object, so train and eval share its state."""
        import miles.ray.rollout.rollout_executor as rexec

        monkeypatch.setattr(rexec, "load_rollout_function", lambda input, path: _NamedRolloutFn(path))
        args = _make_test_args(rollout_function_path="pkg.same_fn", eval_function_path="pkg.same_fn")

        executor = await _make_executor(args)

        assert executor.eval_generate_rollout is executor.generate_rollout

    async def test_distinct_train_and_eval_paths_get_their_own_instance(
        self, ray_local_mode, patch_low_level, monkeypatch
    ):
        """Two configured paths must each be loaded, so eval never silently runs the train function."""
        import miles.ray.rollout.rollout_executor as rexec

        monkeypatch.setattr(rexec, "load_rollout_function", lambda input, path: _NamedRolloutFn(path))
        args = _make_test_args(rollout_function_path="pkg.train_fn", eval_function_path="pkg.eval_fn")

        executor = await _make_executor(args)

        assert executor.generate_rollout.path == CustomFunctionConfig(path="pkg.train_fn")
        assert executor.eval_generate_rollout.path == CustomFunctionConfig(path="pkg.eval_fn")


@pytest.mark.asyncio
class TestCustomHooks:
    async def test_get_converts_the_batch_with_the_configured_conversion_hook(
        self, ray_local_mode, patch_low_level, monkeypatch
    ):
        """The configured conversion hook receives the generated samples and its output is what ships."""
        import miles.ray.rollout.rollout_executor as rexec

        seen_samples: list = []

        def conversion_hook(args, samples):
            seen_samples.append(samples)
            return dict(tokens=[[1, 2], [3, 4]], sample_indices=[70, 71])

        monkeypatch.setattr(
            rexec,
            "load_function",
            lambda path: (
                conversion_hook if path == CustomFunctionConfig(path="pkg.convert") else (lambda *a, **kw: None)
            ),
        )
        args = _make_test_args(global_batch_size=4, custom_convert_samples_to_train_data_path="pkg.convert")

        executor = await _make_executor(args)
        executor.set_train_parallel_config(make_train_parallel_config(dp_size=2))
        executor.generate_rollout = lambda input: RolloutFnTrainOutput(
            samples=[make_samples_grouped(n_groups=1, group_size=4)], metrics={}
        )

        result = await executor.get(rollout_id=1)

        assert [sample.index for sample in seen_samples[0]] == [0, 1, 2, 3]
        assert result.sample_indices == [70, 71]
        partitions = ray.get([box.payload for box in result.data_ref])
        assert [partition["tokens"] for partition in partitions] == [[[1, 2]], [[3, 4]]]

    async def test_get_scores_the_batch_with_the_configured_reward_hook(
        self, ray_local_mode, patch_low_level, monkeypatch
    ):
        """The configured reward post-process hook replaces the built-in reward math."""
        import miles.ray.rollout.rollout_executor as rexec

        seen_samples: list = []

        def reward_hook(args, samples):
            seen_samples.append(samples)
            return [1.0] * len(samples), [9.0] * len(samples)

        monkeypatch.setattr(
            rexec,
            "load_function",
            lambda path: reward_hook if path == CustomFunctionConfig(path="pkg.reward") else (lambda *a, **kw: None),
        )
        args = _make_test_args(global_batch_size=4, custom_reward_post_process_path="pkg.reward")

        executor = await _make_executor(args)
        executor.set_train_parallel_config(make_train_parallel_config(dp_size=2))
        executor.generate_rollout = lambda input: RolloutFnTrainOutput(
            samples=[make_samples_grouped(n_groups=1, group_size=4)], metrics={}
        )

        result = await executor.get(rollout_id=1)

        assert [sample.index for sample in seen_samples[0]] == [0, 1, 2, 3]
        partitions = ray.get([box.payload for box in result.data_ref])
        assert [partition["rewards"] for partition in partitions] == [[9.0, 9.0], [9.0, 9.0]]


@pytest.mark.asyncio
class TestWeightVersion:
    async def test_get_threads_the_latest_weight_version_into_the_train_input(self, ray_local_mode, patch_low_level):
        """The rollout function is told which engine weight version this batch is generated under."""
        args = _make_test_args(global_batch_size=4, indep_dp=False)

        executor = await _make_executor(args)
        executor.set_train_parallel_config(make_train_parallel_config(dp_size=1))
        captured: list = []

        def fake_rollout_fn(input):
            captured.append(input)
            return RolloutFnTrainOutput(samples=[make_samples_grouped(n_groups=1, group_size=4)], metrics={})

        executor.generate_rollout = fake_rollout_fn
        executor.set_weight_version(3)
        executor.set_weight_version(7)

        await executor.get(rollout_id=1)

        assert captured[0].weight_version == 7

    async def test_a_decreasing_weight_version_is_rejected(self, ray_local_mode, patch_low_level):
        """Weight versions only move forward, so a lower one signals a broken update path."""
        executor = await _make_executor(_make_test_args(indep_dp=False))
        executor.set_weight_version(7)

        with pytest.raises(AssertionError, match="went backwards"):
            executor.set_weight_version(3)

        assert executor._weight_versions_of_model_id[None] == 7

    async def test_independent_dp_accepts_a_decreasing_weight_version_with_a_warning(
        self, ray_local_mode, patch_low_level, caplog
    ):
        """Independent-DP fault tolerance may rewind a replica, so the rewind warns instead of failing."""
        executor = await _make_executor(_make_test_args(indep_dp=True))
        executor.set_weight_version(7)

        with caplog.at_level(logging.WARNING):
            executor.set_weight_version(3)

        assert executor._weight_versions_of_model_id[None] == 3
        assert any("went backwards" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
class TestDelayedDpSplit:
    async def test_get_stores_one_unsplit_batch(self, ray_local_mode, patch_low_level):
        """With the split delayed to the training side, one whole-batch reference is published."""
        args = _make_test_args(global_batch_size=4, delay_split_train_data_by_dp=True)

        executor = await _make_executor(args)
        executor.set_train_parallel_config(make_train_parallel_config(dp_size=2))
        executor.generate_rollout = lambda input: RolloutFnTrainOutput(
            samples=[make_samples_grouped(n_groups=1, group_size=4)], metrics={}
        )

        result = await executor.get(rollout_id=1)

        assert not isinstance(result.data_ref, list)
        stored = ray.get(result.data_ref.payload)
        assert len(stored["tokens"]) == 4
        assert result.sample_indices == stored["sample_indices"] == [0, 1, 2, 3]


@pytest.mark.asyncio
class TestDebugRolloutData:
    async def test_recorded_data_is_replayed_instead_of_generated(self, ray_local_mode, patch_low_level, tmp_path):
        """Replaying a recording must not call the rollout function, and its metadata comes back verbatim."""
        template = str(tmp_path / "rollout_{rollout_id}.pt")
        save_debug_rollout_data(
            make_args(save_debug_rollout_data=template),
            make_samples_grouped(n_groups=1, group_size=4),
            rollout_id=3,
            evaluation=False,
            metadata={"dynamic_global_batch_size": 4},
        )
        args = _make_test_args(load_debug_rollout_data=template)

        executor = await _make_executor(args)

        def unreachable(input):
            raise AssertionError("the rollout function must not run when a recording is replayed")

        executor.generate_rollout = unreachable

        data, metadata, metrics = await executor._get_rollout_data(rollout_id=3)

        assert [sample.index for sample in data] == [0, 1, 2, 3]
        assert metadata == {"dynamic_global_batch_size": 4}
        assert metrics is None

    async def test_injected_recording_replaces_the_verified_generated_batch(
        self, ray_local_mode, patch_low_level, tmp_path
    ):
        """CI injection swaps in the recording it verified against, and drops the generated metrics with it."""
        template = str(tmp_path / "inject_{rollout_id}.pt")
        injected = make_samples_grouped(n_groups=1, group_size=4)
        for sample in injected:
            sample.reward = 5.0
        save_debug_rollout_data(
            make_args(save_debug_rollout_data=template),
            injected,
            rollout_id=2,
            evaluation=False,
            metadata={"source": "recording"},
        )
        args = _make_test_args(
            global_batch_size=4,
            ci_inject_rollout_data_path=template,
            ci_inject_rollout_data_start_rollout_id=2,
        )

        executor = await _make_executor(args)
        executor.set_train_parallel_config(make_train_parallel_config(dp_size=1))

        mismatched = make_samples_grouped(n_groups=1, group_size=4)
        for sample in mismatched:
            sample.tokens[-1] = 99
        executor.generate_rollout = lambda input: RolloutFnTrainOutput(
            samples=[mismatched], metrics={"generated": 1.0}
        )

        with pytest.raises(AssertionError, match="generated responses match"):
            await executor._get_rollout_data(rollout_id=2)

        executor.generate_rollout = lambda input: RolloutFnTrainOutput(
            samples=[make_samples_grouped(n_groups=1, group_size=4)], metrics={"generated": 1.0}
        )
        data, metadata, metrics = await executor._get_rollout_data(rollout_id=2)

        assert [sample.reward for sample in data] == [5.0, 5.0, 5.0, 5.0]
        assert metadata == {"source": "recording"}
        assert metrics is None


@pytest.mark.asyncio
class TestLegacyRolloutProtocol:
    async def test_train_generation_keeps_the_legacy_call_signature(self, ray_local_mode, patch_low_level):
        """Without the experimental flag the train fn is still called as (args, rollout_id, data_source)."""
        args = _make_test_args(global_batch_size=4)

        executor = await _make_executor(args)
        executor.use_legacy_rollout_v1 = True
        executor.data_source = SimpleNamespace()
        executor.set_train_parallel_config(make_train_parallel_config(dp_size=1))
        calls: list[tuple] = []

        def legacy_rollout_fn(passed_args, rollout_id, data_source, evaluation):
            calls.append((passed_args, rollout_id, data_source, evaluation))
            return make_samples_grouped(n_groups=1, group_size=4)

        executor.generate_rollout = legacy_rollout_fn

        await executor.get(rollout_id=11)

        fn_args = _compute_rollout_function_config(args, args.rollout_function_path)
        assert calls == [(fn_args, 11, executor.data_source, False)]

    async def test_eval_keeps_the_legacy_call_signature_with_the_evaluation_flag(
        self, ray_local_mode, patch_low_level
    ):
        """Without the experimental flag eval uses the same legacy protocol, flagged as evaluation."""
        args = _make_test_args()

        executor = await _make_executor(args)
        executor.use_legacy_rollout_v1 = True
        executor.data_source = SimpleNamespace()
        calls: list[tuple] = []

        def legacy_eval_fn(passed_args, rollout_id, data_source, evaluation):
            calls.append((passed_args, rollout_id, data_source, evaluation))
            return {"my_dataset": {"rewards": [1.0]}}

        executor.eval_generate_rollout = legacy_eval_fn

        await executor.eval(rollout_id=12)

        fn_args = _compute_rollout_function_config(args, args.eval_function_path)
        assert calls == [(fn_args, 12, executor.data_source, True)]


class _RecordingMetricChecker:
    def __init__(self) -> None:
        self.evaluated: list[dict] = []
        self.disposed = False

    def on_eval(self, metrics: dict) -> None:
        self.evaluated.append(metrics)

    def dispose(self) -> None:
        self.disposed = True


class _RecordingDisposableRolloutFn:
    def __init__(self) -> None:
        self.disposed = False

    async def dispose(self) -> None:
        self.disposed = True


class _RecordingCheckpointEvalFn(CheckpointEvalFn):
    def __init__(self) -> None:
        self.disposed = False

    async def evaluate_checkpoint(self, checkpoint_dir, input):
        raise AssertionError("not exercised by the lifecycle tests")

    async def dispose(self) -> None:
        self.disposed = True


@pytest.mark.asyncio
class TestLifecycle:
    async def test_eval_reports_the_logged_metrics_to_the_metric_checker(
        self, ray_local_mode, patch_low_level, monkeypatch
    ):
        """The CI accuracy checker is fed exactly the eval metrics that were logged."""
        import miles.ray.rollout.rollout_executor as rexec

        monkeypatch.setattr(
            rexec, "log_eval_rollout_data", lambda rollout_id, args, data, metrics: {"eval/accuracy": 0.75}
        )

        executor = await _make_executor(_make_test_args())
        checker = _RecordingMetricChecker()
        executor._metric_checker = checker
        executor.eval_generate_rollout = lambda input: RolloutFnEvalOutput(
            data={"my_dataset": {"rewards": [1.0]}}, metrics={}
        )

        await executor.eval(rollout_id=4)

        assert checker.evaluated == [{"eval/accuracy": 0.75}]

    async def test_dispose_releases_every_executor_owned_resource(self, ray_local_mode, patch_low_level, monkeypatch):
        """Teardown closes the data source, runs event analysis and disposes the checker and both rollout fns."""
        import miles.ray.rollout.rollout_executor as rexec

        analyzed: list = []
        ownership_analyzed: list = []
        monkeypatch.setattr(
            rexec,
            "event_analyzer",
            SimpleNamespace(
                run_analysis_from_args=analyzed.append,
                run_sample_ownership_analysis=lambda args: ownership_analyzed.append(args),
            ),
        )
        args = _make_test_args()

        executor = await _make_executor(args)
        closed: list = []
        executor.data_source = SimpleNamespace(close=lambda: closed.append("closed"))
        checker = _RecordingMetricChecker()
        executor._metric_checker = checker
        eval_fn = _RecordingCheckpointEvalFn()
        executor.eval_generate_rollout = eval_fn
        train_fn = _RecordingDisposableRolloutFn()
        executor.generate_rollout = train_fn
        executor.use_legacy_rollout_v1 = False

        await executor.dispose()

        assert closed == ["closed"]
        assert analyzed == [args]
        assert ownership_analyzed == [args]
        assert checker.disposed
        assert eval_fn.disposed
        assert train_fn.disposed


@pytest.mark.asyncio
class TestNumRolloutPerEpoch:
    async def test_counts_only_complete_global_batches(self, ray_local_mode, patch_low_level):
        """A trailing partial batch is not a rollout, so the epoch length floors the division."""
        executor = await _make_executor(_make_test_args(rollout_global_dataset=True, rollout_batch_size=8))
        executor.data_source = SimpleNamespace(dataset=list(range(20)))

        assert executor.get_num_rollout_per_epoch() == 2

    async def test_rejects_a_non_global_data_source(self, ray_local_mode, patch_low_level):
        """Without a global dataset there is no epoch length to report."""
        executor = await _make_executor(_make_test_args(rollout_global_dataset=False))
        executor.data_source = SimpleNamespace(dataset=list(range(20)))

        with pytest.raises(AssertionError):
            executor.get_num_rollout_per_epoch()


@pytest.mark.asyncio
class TestCheckpointWithoutARolloutFunction:
    async def test_checkpointing_a_replay_run_touches_only_the_data_source(
        self, ray_local_mode, patch_low_level, tmp_path
    ):
        """--load-debug-rollout-data replays recorded samples and builds no rollout function, so there is no rollout state to write or read back."""
        executor = await _make_executor(
            _checkpoint_args(tmp_path, load_debug_rollout_data="/nonexistent/rollout_{rollout_id}.pt")
        )
        executor.data_source = MagicMock()

        await executor.save(3, loop_settings=None)
        await executor.load(3, load=str(tmp_path))

        assert executor.generate_rollout is None
        executor.data_source.save.assert_called_once()
        executor.data_source.load.assert_called_once()

    async def test_a_replay_run_without_a_load_directory_restores_nothing(
        self,
        ray_local_mode,
        patch_low_level,
        monkeypatch,
        tmp_path,
    ):
        """A run without --load names no checkpoint directory, so there is nothing for the data source to read."""
        monkeypatch.delenv("MILES_USE_LEGACY_ROLLOUT_V1", raising=False)
        executor = await _make_executor(
            _make_test_args(save=str(tmp_path), load_debug_rollout_data="/nonexistent/rollout_{rollout_id}.pt")
        )
        executor.data_source = MagicMock()

        await executor.load(0, load=None)

        executor.data_source.load.assert_not_called()

    async def test_saving_a_replay_run_still_snapshots_the_event_log(
        self,
        ray_local_mode,
        patch_low_level,
        monkeypatch,
        tmp_path,
    ):
        """Skipping the absent rollout function must not skip the rest of save, which still snapshots the audit log."""
        import miles.ray.rollout.rollout_executor as rexec

        monkeypatch.delenv("MILES_USE_LEGACY_ROLLOUT_V1", raising=False)
        recorder = _RecordingEventLoggerCheckpoint()
        monkeypatch.setattr(rexec, "event_logger_checkpoint", recorder)
        args = _checkpoint_args(tmp_path, load_debug_rollout_data="/nonexistent/rollout_{rollout_id}.pt")

        executor = await _make_executor(args)
        executor.data_source = MagicMock()

        await executor.save(6, loop_settings=None)

        executor.data_source.save.assert_called_once()
        assert [one for one, _ in recorder.snapshots] == [args]

    async def test_an_absent_train_rollout_function_is_not_replaced_by_the_eval_one(
        self,
        ray_local_mode,
        patch_low_level,
        monkeypatch,
        tmp_path,
    ):
        """With no train rollout function, checkpointing skips it rather than falling back to the eval instance."""
        import miles.ray.rollout.rollout_executor as rexec

        monkeypatch.setattr(rexec, "event_logger_checkpoint", MagicMock())

        executor = await _make_executor(_checkpoint_args(tmp_path))
        executor.use_legacy_rollout_v1 = False
        executor.generate_rollout = None
        calls: list[tuple[str, str]] = []
        executor.eval_generate_rollout = _RecordingRolloutFn("eval", calls)
        executor.data_source = MagicMock()

        await executor.save(rollout_id=2, loop_settings=None)
        await executor.load(rollout_id=2, load=str(tmp_path))

        assert calls == [("eval", "save"), ("eval", "load")]
        executor.data_source.save.assert_called_once()
        executor.data_source.load.assert_called_once()


class _AlwaysEqualRolloutFn(_RecordingRolloutFn):
    def __eq__(self, other: object) -> bool:
        return True

    def __hash__(self) -> int:
        return 0


@pytest.mark.asyncio
class TestCheckpointOfADistinctEvalRolloutFunction:
    async def test_a_separate_eval_instance_is_checkpointed_on_its_own(
        self, ray_local_mode, patch_low_level, tmp_path
    ):
        """A distinct --eval-function-path instance owns its own state, which restore would otherwise silently drop."""
        executor = await _make_executor(_checkpoint_args(tmp_path))
        executor.data_source = MagicMock()
        executor.generate_rollout = MagicMock()
        executor.eval_generate_rollout = MagicMock()

        await executor.save(7, loop_settings=None)
        await executor.load(7, load=str(tmp_path))

        executor.generate_rollout.save.assert_called_once()
        executor.generate_rollout.load.assert_called_once()
        executor.eval_generate_rollout.save.assert_called_once()
        executor.eval_generate_rollout.load.assert_called_once()

    async def test_a_shared_eval_instance_is_checkpointed_once(self, ray_local_mode, patch_low_level, tmp_path):
        """Train and eval reuse one instance when the paths match, so a second hook call would checkpoint it twice."""
        executor = await _make_executor(_checkpoint_args(tmp_path))
        executor.data_source = MagicMock()
        shared = MagicMock()
        executor.generate_rollout = shared
        executor.eval_generate_rollout = shared

        await executor.save(7, loop_settings=None)
        await executor.load(7, load=str(tmp_path))

        shared.save.assert_called_once()
        shared.load.assert_called_once()

    async def test_an_eval_instance_that_compares_equal_is_still_checkpointed_separately(
        self, ray_local_mode, patch_low_level, tmp_path
    ):
        """Two objects that compare equal still hold two independent states, so equality must not stand in for identity."""
        executor = await _make_executor(_checkpoint_args(tmp_path))
        executor.data_source = MagicMock()
        calls: list[tuple[str, str]] = []
        executor.generate_rollout = _AlwaysEqualRolloutFn("train", calls)
        executor.eval_generate_rollout = _AlwaysEqualRolloutFn("eval", calls)

        await executor.save(4, loop_settings=None)
        await executor.load(4, load=str(tmp_path))

        assert calls == [
            ("train", "save"),
            ("eval", "save"),
            ("train", "load"),
            ("eval", "load"),
        ]

    async def test_loading_without_a_load_directory_reaches_no_instance(
        self, ray_local_mode, patch_low_level, tmp_path
    ):
        """A run without --load names no checkpoint directory, so neither instance has anything to restore."""
        executor = await _make_executor(_make_test_args(save=str(tmp_path)))
        executor.data_source = MagicMock()
        calls: list[tuple[str, str]] = []
        executor.generate_rollout = _RecordingRolloutFn("train", calls)
        executor.eval_generate_rollout = _RecordingRolloutFn("eval", calls)

        await executor.load(0, load=None)

        assert calls == []

    async def test_the_legacy_protocol_leaves_a_distinct_eval_function_untouched(
        self, ray_local_mode, patch_low_level, tmp_path
    ):
        """Legacy rollout functions are bare callables with no state, so neither instance is checkpointed."""
        executor = await _make_executor(_checkpoint_args(tmp_path))
        executor.use_legacy_rollout_v1 = True
        executor.data_source = MagicMock()
        calls: list[tuple[str, str]] = []
        executor.generate_rollout = _RecordingRolloutFn("train", calls)
        executor.eval_generate_rollout = _RecordingRolloutFn("eval", calls)

        await executor.save(2, loop_settings=None)
        await executor.load(2, load=str(tmp_path))

        assert calls == []
        executor.data_source.save.assert_called_once()
        executor.data_source.load.assert_called_once()
