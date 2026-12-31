import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from miles import platforms
from miles.platforms import Platform
from miles.platforms.xpu import XpuPlatform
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
            num_rollout=100,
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
        # torch.profiler's defaults on CUDA: CPU and CUDA activities, no experimental config
        sdk.profile.assert_called_once_with(
            activities=None,
            experimental_config=None,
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
        monkeypatch.setattr(profile_utils, "current_platform", Platform())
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
        sdk.attach.assert_called_once()

    def test_memory_history_follows_the_current_platform(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """On a platform without an OOM observer, the memory history is recorded and dumped through its device module."""
        cuda, xpu = Mock(), Mock()
        monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", lambda: 0)
        monkeypatch.setattr(profile_utils.torch.cuda.memory, "_record_memory_history", cuda.record)
        monkeypatch.setattr(profile_utils.torch.cuda.memory, "_dump_snapshot", cuda.dump)
        monkeypatch.setattr(profile_utils.torch.xpu.memory, "_record_memory_history", xpu.record)
        monkeypatch.setattr(profile_utils.torch.xpu.memory, "_dump_snapshot", xpu.dump)
        monkeypatch.setattr(
            profile_utils,
            "current_platform",
            XpuPlatform(),
        )
        args = SimpleNamespace(
            profile_target=["train_overall"],
            memory_recorder="torch",
            memory_snapshot_dir=tmp_path,
            memory_snapshot_num_steps=1,
            backend=SimpleNamespace(
                use_pytorch_profiler=False, record_memory_history=True, memory_snapshot_path="backend.pickle"
            ),
        )

        with caplog.at_level("WARNING"):
            profiler = profile_utils.TrainProfiler(args)
        profiler.step(rollout_id=0)

        assert xpu.record.call_args_list == [call(max_entries=1000000, stacks="all"), call(enabled=None)]
        xpu.dump.assert_called_once()
        cuda.record.assert_not_called()
        cuda.dump.assert_not_called()
        assert "xpu has no OOM observer" in caplog.text

    @pytest.mark.parametrize("num_steps", [None, 0, -1])
    def test_memory_history_without_an_oom_observer_needs_a_snapshot_step(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, num_steps: int | None
    ) -> None:
        """Without an OOM observer, --memory-snapshot-num-steps is the only dump point, so a run without it is refused."""
        monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", lambda: 0)
        record = Mock()
        monkeypatch.setattr(profile_utils.torch.xpu.memory, "_record_memory_history", record)
        monkeypatch.setattr(
            profile_utils,
            "current_platform",
            XpuPlatform(),
        )
        args = SimpleNamespace(
            profile_target=["train_overall"],
            memory_recorder="torch",
            memory_snapshot_dir=tmp_path,
            memory_snapshot_num_steps=num_steps,
            backend=SimpleNamespace(
                use_pytorch_profiler=False, record_memory_history=True, memory_snapshot_path="backend.pickle"
            ),
        )

        with pytest.raises(ValueError, match="--memory-snapshot-num-steps"):
            profile_utils.TrainProfiler(args)
        record.assert_not_called()


@pytest.fixture
def profiles_built(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Records the keyword arguments of every torch profiler built, without starting one."""
    built: list[dict] = []
    stub = SimpleNamespace(start=lambda: None, step=lambda: None, stop=lambda: None)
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


class TestTorchProfilerWindowEnds:
    """torch.profiler writes its trace when the window closes; a window cut short by the loop or the run still does."""

    @pytest.fixture
    def sdk(self, monkeypatch: pytest.MonkeyPatch) -> Mock:
        sdk = Mock()
        monkeypatch.setattr(profile_utils.torch.profiler, "profile", sdk.profile)
        monkeypatch.setattr(profile_utils.torch.profiler, "schedule", sdk.schedule)
        monkeypatch.setattr(profile_utils.torch.profiler, "tensorboard_trace_handler", sdk.trace_handler)
        monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", lambda: 0)
        return sdk

    @pytest.fixture
    def device(self, monkeypatch: pytest.MonkeyPatch, sdk: Mock) -> Mock:
        """The accelerator's synchronize, recorded in the same call log as the profiler's start / step / stop."""
        monkeypatch.setattr(profile_utils.torch.accelerator, "is_available", lambda: True)
        monkeypatch.setattr(profile_utils.torch.accelerator, "synchronize", sdk.synchronize)
        return sdk

    def test_the_device_finishes_the_windows_last_step_before_the_trace_ends(
        self, tmp_path: Path, device: Mock
    ) -> None:
        args = _args(tmp_path, profile_ranks=[], profile_step_start=1, profile_step_end=3)
        args.profile_target, args.num_rollout = ["train_overall"], 100

        profiler = TrainProfiler(args)
        profiler.on_init_end()
        for rollout_id in range(5):
            profiler.step(rollout_id=rollout_id)

        prof = device.profile.return_value
        assert [c for c in device.mock_calls if c[0] in ("synchronize", "profile().step")] == [
            call.profile().step(),  # step 0 ends: warmup
            call.profile().step(),  # step 1 ends: inside the window
            call.synchronize(),  # step 2, the window's last, ends: the trace closes after the device finished it
            call.profile().step(),
            call.profile().step(),
            call.profile().step(),
        ]
        prof.stop.assert_not_called()

    @pytest.mark.parametrize(("items", "syncs"), [(2, 1), (5, 1), (0, 0)])
    def test_a_loop_cut_short_inside_the_window_synchronizes_before_stopping(
        self, tmp_path: Path, device: Mock, items: int, syncs: int
    ) -> None:
        """2 items end inside the window [1, 4): stop() syncs; 5 pass its end (step() synced); 0 never reach it."""
        args = _args(tmp_path, profile_ranks=[], profile_step_start=1, profile_step_end=4)
        args.profile_target = ["train_actor"]

        assert list(TrainProfiler(args).iterate_train_actor(range(items))) == list(range(items))

        assert device.synchronize.call_count == syncs
        if items == 2:
            assert device.mock_calls[-2:] == [call.synchronize(), call.profile().stop()]

    def test_no_accelerator_no_synchronize(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sdk: Mock) -> None:
        monkeypatch.setattr(profile_utils.torch.accelerator, "is_available", lambda: False)
        monkeypatch.setattr(profile_utils.torch.accelerator, "synchronize", sdk.synchronize)
        args = _args(tmp_path, profile_ranks=[], profile_step_start=0, profile_step_end=1)
        args.profile_target = ["train_actor"]

        assert list(TrainProfiler(args).iterate_train_actor(range(3))) == [0, 1, 2]

        sdk.synchronize.assert_not_called()

    @pytest.mark.parametrize("ending", ["exhausted", "closed_early", "error"])
    def test_a_profiled_loop_stops_its_profiler_however_it_ends(self, tmp_path: Path, sdk: Mock, ending: str) -> None:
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

        sdk.profile.return_value.stop.assert_called_once_with()

    @pytest.mark.parametrize(("num_rollout", "stops"), [(3, 1), (100, 0), (None, 0)])
    def test_the_last_rollout_stops_the_overall_profiler_once(
        self, tmp_path: Path, sdk: Mock, num_rollout: int | None, stops: int
    ) -> None:
        args = _args(tmp_path, profile_ranks=[], profile_step_start=1, profile_step_end=10)
        args.profile_target, args.num_rollout = ["train_overall"], num_rollout

        profiler = TrainProfiler(args)
        profiler.on_init_end()
        for rollout_id in range(4):
            profiler.step(rollout_id=rollout_id)

        assert sdk.profile.return_value.stop.call_count == stops
        assert sdk.profile.return_value.step.call_count == (3 if stops else 4)


def _tpu_platform(monkeypatch: pytest.MonkeyPatch) -> Platform:
    """TpuPlatform from its module loaded against a stub torch_tpu, installed as the profiler's platform."""
    monkeypatch.setitem(sys.modules, "torch_tpu", sys.modules.get("torch_tpu", ModuleType("torch_tpu")))
    spec = importlib.util.spec_from_file_location("_test_tpu_platform", Path(platforms.__file__).with_name("tpu.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    platform = module.TpuPlatform()
    monkeypatch.setattr(profile_utils, "current_platform", platform)
    return platform


class TestTorchProfilerOnTpu:
    """On TPU the platform adds torch_tpu's activity and TpuProfilerConfig; schedule, ranks and handler are CUDA's."""

    @pytest.fixture
    def sdk(self, monkeypatch: pytest.MonkeyPatch) -> Mock:
        sdk = Mock()
        sdk.TpuProfilerConfig.side_effect = lambda **options: dict(options)
        tpu, tpu_profiler = ModuleType("torch.tpu"), ModuleType("torch.tpu.profiler")
        tpu_profiler.TpuProfilerConfig = sdk.TpuProfilerConfig
        tpu.profiler = tpu_profiler
        monkeypatch.setitem(sys.modules, "torch.tpu", tpu)
        monkeypatch.setitem(sys.modules, "torch.tpu.profiler", tpu_profiler)
        _tpu_platform(monkeypatch)
        monkeypatch.setattr(profile_utils.torch.profiler, "profile", sdk.profile)
        monkeypatch.setattr(profile_utils.torch.profiler, "schedule", sdk.schedule)
        monkeypatch.setattr(profile_utils.torch.profiler, "tensorboard_trace_handler", sdk.trace_handler)
        monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", lambda: 7)
        return sdk

    @pytest.mark.parametrize("callstack", [False, True])
    def test_train_overall_adds_the_tpu_activity_and_config(self, tmp_path: Path, sdk: Mock, callstack: bool) -> None:
        args = _args(
            tmp_path,
            profile_ranks=[],
            profile_step_start=3,
            profile_step_end=8,
            pytorch_profiler_collect_callstack=callstack,
        )
        args.profile_target, args.num_rollout = ["train_overall"], 100

        profiler = TrainProfiler(args)
        profiler.on_init_end()
        profiler.step(rollout_id=0)

        sdk.TpuProfilerConfig.assert_called_once_with(
            run_dir=str(tmp_path), worker_rank="7", python_tracer_level=int(callstack)
        )
        sdk.schedule.assert_called_once_with(wait=2, warmup=1, active=5, repeat=1)
        sdk.trace_handler.assert_called_once_with(str(tmp_path), worker_name="train_overall_rank_7", use_gzip=True)
        sdk.profile.assert_called_once_with(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.PrivateUse1],
            experimental_config=dict(run_dir=str(tmp_path), worker_rank="7", python_tracer_level=int(callstack)),
            schedule=sdk.schedule.return_value,
            on_trace_ready=sdk.trace_handler.return_value,
            record_shapes=False,
            with_stack=callstack,
        )
        sdk.profile.return_value.start.assert_called_once_with()
        sdk.profile.return_value.step.assert_called_once_with()

    def test_a_run_that_ends_inside_the_window_still_writes_its_trace(self, tmp_path: Path, sdk: Mock) -> None:
        args = _args(tmp_path, profile_ranks=[], profile_step_start=1, profile_step_end=10)
        args.profile_target, args.num_rollout = ["train_overall"], 3

        profiler = TrainProfiler(args)
        profiler.on_init_end()
        for rollout_id in range(3):
            profiler.step(rollout_id=rollout_id)

        sdk.profile.return_value.stop.assert_called_once_with()

    def test_an_unlisted_rank_builds_no_profiler(self, tmp_path: Path, sdk: Mock) -> None:
        args = _args(tmp_path, profile_ranks=[0])
        args.profile_target, args.num_rollout = ["train_overall"], 100

        profiler = TrainProfiler(args)
        profiler.on_init_end()
        profiler.step(rollout_id=0)

        sdk.profile.assert_not_called()
        sdk.TpuProfilerConfig.assert_not_called()


class TestValidateProfilerArgs:
    """On TPU only train_overall is traced, into a local --tensorboard-dir; torch.profiler setups pass unchanged."""

    @staticmethod
    def _flat_args(**overrides) -> SimpleNamespace:
        values = dict(use_pytorch_profiler=True, profile_target=["train_overall"], tensorboard_dir="/traces")
        values.update(overrides)
        return SimpleNamespace(**values)

    @pytest.fixture
    def tpu(self, monkeypatch: pytest.MonkeyPatch) -> Platform:
        return _tpu_platform(monkeypatch)

    def test_train_overall_into_a_local_directory_passes(self, tpu: Platform) -> None:
        tpu.validate_profiler_args(self._flat_args())

    @pytest.mark.parametrize(
        "targets",
        [["train_actor"], ["train_log_probs"], ["train_overall", "train_actor"], ["train_actor", "train_log_probs"]],
    )
    def test_microbatch_loop_targets_are_refused(self, tpu: Platform, targets: list[str]) -> None:
        with pytest.raises(ValueError, match="not supported with --use-pytorch-profiler on tpu"):
            tpu.validate_profiler_args(self._flat_args(profile_target=targets))

    def test_an_unset_tensorboard_dir_is_refused(self, tpu: Platform) -> None:
        with pytest.raises(ValueError, match="--tensorboard-dir; set it"):
            tpu.validate_profiler_args(self._flat_args(tensorboard_dir=None))

    def test_a_url_tensorboard_dir_is_refused(self, tpu: Platform) -> None:
        with pytest.raises(ValueError, match="local directory"):
            tpu.validate_profiler_args(self._flat_args(tensorboard_dir="gs://bucket/run"))

    def test_nothing_is_checked_without_the_profiler(self, tpu: Platform) -> None:
        tpu.validate_profiler_args(
            self._flat_args(use_pytorch_profiler=False, profile_target=["train_actor"], tensorboard_dir=None)
        )

    def test_torch_profiler_platforms_take_every_setup(self) -> None:
        Platform().validate_profiler_args(
            self._flat_args(profile_target=["train_overall", "train_actor"], tensorboard_dir=None)
        )


def test_a_real_torch_profiler_writes_a_window_the_loop_cut_short(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """The loop's stop() makes torch.profiler export what it recorded, on the CPU profiler itself."""
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    args = _args(tmp_path, profile_ranks=[], profile_step_start=1, profile_step_end=10)
    args.profile_target = ["train_actor"]

    for _ in TrainProfiler(args).iterate_train_actor(range(3)):
        torch.ones(8).sum()

    assert list(tmp_path.glob("train_actor_rank_0*.pt.trace.json.gz"))


@pytest.mark.parametrize(("target", "refused"), [("train_overall", False), ("train_actor", True)])
def test_argument_parsing_asks_the_platform_to_vet_the_profiler(
    monkeypatch: pytest.MonkeyPatch, tmp_path, target: str, refused: bool
) -> None:
    """Parsed end to end: the process platform's validate_profiler_args sees the run's profiler flags."""
    from transformers import Qwen3Config

    from miles.utils import arguments

    Qwen3Config(num_hidden_layers=1).save_pretrained(tmp_path)
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    monkeypatch.setattr(arguments, "current_platform", _tpu_platform(monkeypatch))
    argv = ["test", "--train-backend", "torchtitan", "--hf-checkpoint", str(tmp_path), "--rollout-batch-size", "2"]
    argv += ["--num-rollout", "1", "--actor-num-gpus-per-node", "1", "--micro-batch-size", "1"]
    argv += ["--rollout-max-response-len", "1024", "--use-pytorch-profiler", "--profile-target", target]
    argv += ["--tensorboard-dir", str(tmp_path / "traces")]
    monkeypatch.setattr(sys, "argv", argv)

    if not refused:
        arguments.parse_args_and_get_parser()
        return
    with pytest.raises(ValueError, match="--profile-target train_actor is not supported"):
        arguments.parse_args_and_get_parser()
