from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from miles.utils import profile_utils
from miles.utils.profile_utils import TrainProfiler


class TestBackendProfilerOwnership:
    @pytest.mark.parametrize("start,wait,warmup", [(0, 0, 0), (3, 2, 1)])
    def test_overall_profiler_uses_backend_schedule_and_output_directory(
        self, monkeypatch: pytest.MonkeyPatch, start: int, wait: int, warmup: int
    ) -> None:
        """The profiler uses backend schedule settings and starts only after initialization."""
        sdk = Mock()
        monkeypatch.setattr(profile_utils.torch.profiler, "profile", sdk.profile)
        monkeypatch.setattr(profile_utils.torch.profiler, "schedule", sdk.schedule)
        monkeypatch.setattr(profile_utils.torch.profiler, "tensorboard_trace_handler", sdk.trace_handler)
        monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", lambda: 7)
        args = SimpleNamespace(
            profile_target=["train_overall"],
            backend=SimpleNamespace(
                use_pytorch_profiler=True,
                profile_ranks=[],
                pytorch_profiler_collect_shapes=False,
                pytorch_profiler_collect_callstack=False,
                record_memory_history=False,
                profile_step_start=start,
                profile_step_end=8,
                tensorboard_dir="backend-traces",
            ),
        )

        profiler = profile_utils.TrainProfiler(args)
        sdk.profile.return_value.start.assert_not_called()
        profiler.on_init_end()
        profiler.step(rollout_id=0)

        sdk.schedule.assert_called_once_with(wait=wait, warmup=warmup, active=8 - start, repeat=1)
        sdk.trace_handler.assert_called_once_with("backend-traces", worker_name="train_overall_rank_7", use_gzip=True)
        sdk.profile.assert_called_once_with(
            schedule=sdk.schedule.return_value,
            on_trace_ready=sdk.trace_handler.return_value,
            record_shapes=False,
            with_stack=False,
        )
        sdk.profile.return_value.start.assert_called_once_with()
        sdk.profile.return_value.step.assert_called_once_with()

    @pytest.mark.parametrize("name", ["train_actor", "train_log_probs"])
    @pytest.mark.parametrize("enabled", [False, True])
    def test_profiled_iterators_preserve_values_and_step_each_consumed_item(
        self, monkeypatch: pytest.MonkeyPatch, name: str, enabled: bool
    ) -> None:
        """Loop profiling preserves yielded values while enabling SDK work only for the selected target."""
        sdk = Mock()
        monkeypatch.setattr(profile_utils.torch.profiler, "profile", sdk)
        monkeypatch.setattr(profile_utils.torch.profiler, "schedule", Mock())
        monkeypatch.setattr(profile_utils.torch.profiler, "tensorboard_trace_handler", Mock())
        monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", lambda: 0)
        args = SimpleNamespace(
            profile_target=[name],
            backend=SimpleNamespace(
                use_pytorch_profiler=enabled,
                profile_ranks=[],
                pytorch_profiler_collect_shapes=False,
                pytorch_profiler_collect_callstack=False,
                record_memory_history=False,
                profile_step_start=0,
                profile_step_end=2,
                tensorboard_dir="traces",
            ),
        )
        profiler = profile_utils.TrainProfiler(args)
        values = [object(), object()]
        iterator = (
            profiler.iterate_train_actor(values) if name == "train_actor" else profiler.iterate_train_log_probs(values)
        )

        assert list(iterator) == values
        if enabled:
            sdk.return_value.start.assert_called_once_with()
            assert sdk.return_value.step.call_count == 2
        else:
            sdk.assert_not_called()

    def test_memory_dump_uses_backend_suffix_and_stops_at_requested_rollout(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Memory snapshots retain backend filename ownership and the requested rollout boundary."""
        sdk = Mock()
        monkeypatch.setattr(profile_utils.time, "time", lambda: 123)
        monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", lambda: 4)
        monkeypatch.setattr(profile_utils.torch.cuda.memory, "_record_memory_history", sdk.record)
        monkeypatch.setattr(profile_utils.torch.cuda.memory, "_dump_snapshot", sdk.dump)
        monkeypatch.setattr(profile_utils.torch._C, "_cuda_attach_out_of_memory_observer", sdk.attach, raising=False)
        args = SimpleNamespace(
            profile_target=["train_overall"],
            memory_recorder="torch",
            memory_snapshot_dir=tmp_path,
            memory_snapshot_num_steps=2,
            backend=SimpleNamespace(
                use_pytorch_profiler=False, record_memory_history=True, memory_snapshot_path="backend.pickle"
            ),
        )

        profiler = profile_utils.TrainProfiler(args)
        profiler.step(rollout_id=0)
        sdk.dump.assert_not_called()
        profiler.step(rollout_id=1)

        sdk.dump.assert_called_once_with(tmp_path / "memory_snapshot_time123_rank4_backend.pickle")
        assert sdk.record.call_args_list == [
            call(max_entries=1000000, stacks="all"),
            call(enabled=None),
        ]


@pytest.fixture
def profiles_built(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Records the keyword arguments of every torch profiler built, without starting one."""
    built: list[dict] = []
    stub = SimpleNamespace(start=lambda: None, step=lambda: None)
    monkeypatch.setattr(profile_utils.torch.profiler, "profile", lambda **kwargs: built.append(kwargs) or stub)
    return built


def _args(tmp_path, **overrides) -> SimpleNamespace:
    values = dict(
        use_pytorch_profiler=True,
        profile_ranks=[0, 8],
        profile_step_start=1,
        profile_step_end=2,
        pytorch_profiler_collect_shapes=False,
        pytorch_profiler_collect_callstack=False,
        record_memory_history=False,
        tensorboard_dir=str(tmp_path),
    )
    values.update(overrides)
    return SimpleNamespace(profile_target=["train_overall", "train_actor"], backend=SimpleNamespace(**values))


@pytest.mark.parametrize(
    ("rank", "profile_ranks", "expected_profilers"),
    [(3, [0, 8], 0), (8, [0, 8], 2), (3, [], 2)],
)
def test_only_listed_ranks_build_a_torch_profiler(
    monkeypatch: pytest.MonkeyPatch, tmp_path, profiles_built, rank, profile_ranks, expected_profilers
):
    """Both the train_overall and the per-loop profilers follow --profile-ranks; an empty list traces every rank."""
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    prof = TrainProfiler(_args(tmp_path, profile_ranks=profile_ranks))

    assert list(prof.iterate_train_actor(iter([1, 2]))) == [1, 2]
    assert len(profiles_built) == expected_profilers


@pytest.mark.parametrize("collect", [False, True])
def test_trace_options_follow_the_megatron_flags(monkeypatch: pytest.MonkeyPatch, tmp_path, profiles_built, collect):
    """Shapes and stacks follow --pytorch-profiler-collect-{shapes,callstack}; memory and FLOPs are never recorded."""
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    TrainProfiler(_args(tmp_path, pytorch_profiler_collect_shapes=collect, pytorch_profiler_collect_callstack=collect))

    (kwargs,) = profiles_built
    assert (kwargs["record_shapes"], kwargs["with_stack"]) == (collect, collect)
    assert not kwargs.get("profile_memory") and not kwargs.get("with_flops")


class TestXprofBackend:
    """On a platform whose trace backend is xprof, --use-pytorch-profiler drives libtpu's tracer on the same window."""

    @pytest.fixture
    def tpu_profiler(self, monkeypatch: pytest.MonkeyPatch) -> Mock:
        import sys
        from types import ModuleType

        sdk = Mock()
        sdk.ProfileOptions.side_effect = lambda **levels: dict(levels)
        package = ModuleType("torch_tpu")
        internal = ModuleType("torch_tpu._internal")
        profiler = ModuleType("torch_tpu._internal.profiler")
        profiler._impl = sdk
        package._internal, internal.profiler = internal, profiler
        for name, module in (
            ("torch_tpu", package),
            ("torch_tpu._internal", internal),
            ("torch_tpu._internal.profiler", profiler),
            ("torch_tpu._internal.profiler._impl", sdk),
        ):
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setattr(
            profile_utils, "current_platform", SimpleNamespace(trace_backend="xprof", device_type="tpu")
        )
        monkeypatch.setattr(profile_utils.torch.accelerator, "synchronize", sdk.synchronize)
        monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", lambda: 7)
        monkeypatch.setattr(profile_utils.torch.profiler, "profile", Mock(side_effect=AssertionError("torch")))
        return sdk

    @pytest.mark.parametrize("callstack", [False, True])
    def test_train_overall_traces_the_schedule_window_into_the_tensorboard_dir(
        self, tmp_path: Path, tpu_profiler: Mock, callstack: bool
    ) -> None:
        args = _args(
            tmp_path,
            profile_ranks=[],
            profile_step_start=1,
            profile_step_end=3,
            pytorch_profiler_collect_callstack=callstack,
        )
        args.profile_target, args.num_rollout = ["train_overall"], 100

        profiler = TrainProfiler(args)
        profiler.on_init_end()
        tpu_profiler.start_trace.assert_not_called()
        profiler.step(rollout_id=0)  # step 1 begins: the window opens
        directory = tmp_path / "train_overall_rank_7"
        tpu_profiler.start_trace.assert_called_once_with(
            str(directory), dict(device_tracer_level=1, host_tracer_level=2, python_tracer_level=int(callstack))
        )
        assert directory.is_dir()
        profiler.step(rollout_id=1)  # step 2 begins: still inside the window
        tpu_profiler.stop_trace.assert_not_called()
        profiler.step(rollout_id=2)  # step 3 begins: the window closes after the device finished step 2

        assert tpu_profiler.mock_calls.index(call.synchronize()) < tpu_profiler.mock_calls.index(call.stop_trace())
        tpu_profiler.stop_trace.assert_called_once_with()
        profiler.step(rollout_id=3)
        tpu_profiler.start_trace.assert_called_once()

    def test_a_window_from_step_zero_opens_at_start(self, tmp_path: Path, tpu_profiler: Mock) -> None:
        args = _args(tmp_path, profile_ranks=[], profile_step_start=0, profile_step_end=1)
        args.profile_target, args.num_rollout = ["train_overall"], 100

        TrainProfiler(args).on_init_end()

        tpu_profiler.start_trace.assert_called_once()

    def test_a_run_that_ends_inside_the_window_still_writes_its_trace(self, tmp_path: Path, tpu_profiler: Mock) -> None:
        args = _args(tmp_path, profile_ranks=[], profile_step_start=1, profile_step_end=10)
        args.profile_target, args.num_rollout = ["train_overall"], 3

        profiler = TrainProfiler(args)
        profiler.on_init_end()
        profiler.step(rollout_id=0)
        profiler.step(rollout_id=1)
        tpu_profiler.stop_trace.assert_not_called()
        profiler.step(rollout_id=2)  # the last rollout

        tpu_profiler.start_trace.assert_called_once()
        tpu_profiler.stop_trace.assert_called_once_with()

    @pytest.mark.parametrize("ending", ["exhausted", "closed_early", "error"])
    def test_a_profiled_loop_never_leaves_the_session_open(
        self, tmp_path: Path, tpu_profiler: Mock, ending: str
    ) -> None:
        """libtpu keeps one session per process, so a loop that ends inside the window, normally or not, closes it.

        Argument validation keeps these targets off TPU; this guards a caller that bypasses it.
        """
        args = _args(tmp_path, profile_ranks=[], profile_step_start=1, profile_step_end=10)
        args.profile_target = ["train_actor"]

        def items():
            yield from range(3)
            if ending == "error":
                raise RuntimeError("get_batch failed")

        loop = TrainProfiler(args).iterate_train_actor(items())
        if ending == "closed_early":
            next(loop), next(loop)
            loop.close()
        elif ending == "error":
            with pytest.raises(RuntimeError, match="get_batch failed"):
                list(loop)
        else:
            assert list(loop) == [0, 1, 2]

        tpu_profiler.start_trace.assert_called_once()
        tpu_profiler.stop_trace.assert_called_once_with()

    def test_an_unlisted_rank_builds_no_tracer(self, tmp_path: Path, tpu_profiler: Mock) -> None:
        args = _args(tmp_path, profile_ranks=[0])
        args.profile_target, args.num_rollout = ["train_overall"], 100

        profiler = TrainProfiler(args)
        profiler.on_init_end()
        profiler.step(rollout_id=0)

        tpu_profiler.start_trace.assert_not_called()


class TestValidateProfilerArgs:
    """On TPU only train_overall is traced, into a local --tensorboard-dir; torch.profiler setups pass unchanged."""

    @staticmethod
    def _flat_args(**overrides) -> SimpleNamespace:
        values = dict(use_pytorch_profiler=True, profile_target=["train_overall"], tensorboard_dir="/traces")
        values.update(overrides)
        return SimpleNamespace(**values)

    @pytest.fixture
    def on_tpu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            profile_utils, "current_platform", SimpleNamespace(trace_backend="xprof", device_type="tpu")
        )

    @pytest.mark.usefixtures("on_tpu")
    def test_train_overall_into_a_local_directory_passes(self) -> None:
        profile_utils.validate_profiler_args(self._flat_args())

    @pytest.mark.usefixtures("on_tpu")
    @pytest.mark.parametrize(
        "targets",
        [["train_actor"], ["train_log_probs"], ["train_overall", "train_actor"], ["train_actor", "train_log_probs"]],
    )
    def test_microbatch_loop_targets_are_refused(self, targets: list[str]) -> None:
        with pytest.raises(ValueError, match="not supported with --use-pytorch-profiler on tpu"):
            profile_utils.validate_profiler_args(self._flat_args(profile_target=targets))

    @pytest.mark.usefixtures("on_tpu")
    def test_an_unset_tensorboard_dir_is_refused(self) -> None:
        with pytest.raises(ValueError, match="--tensorboard-dir; set it"):
            profile_utils.validate_profiler_args(self._flat_args(tensorboard_dir=None))

    @pytest.mark.usefixtures("on_tpu")
    def test_a_url_tensorboard_dir_is_refused(self) -> None:
        with pytest.raises(ValueError, match="local directory"):
            profile_utils.validate_profiler_args(self._flat_args(tensorboard_dir="gs://bucket/run"))

    @pytest.mark.usefixtures("on_tpu")
    def test_nothing_is_checked_without_the_profiler(self) -> None:
        profile_utils.validate_profiler_args(
            self._flat_args(use_pytorch_profiler=False, profile_target=["train_actor"], tensorboard_dir=None)
        )

    def test_torch_profiler_platforms_are_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(profile_utils, "current_platform", SimpleNamespace(trace_backend="torch"))
        profile_utils.validate_profiler_args(
            self._flat_args(profile_target=["train_overall", "train_actor"], tensorboard_dir=None)
        )
