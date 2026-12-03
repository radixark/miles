import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from miles.utils import profile_utils
from miles.utils.profile_utils import TrainProfiler, TrainProfileRequest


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
            profiler.iterate_train_actor(values)
            if name == "train_actor"
            else profiler.iterate_train_log_probs(values, is_ref=False)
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


class TestRequestedProfile:
    @staticmethod
    def _profiler(monkeypatch: pytest.MonkeyPatch, *, rank: int = 0) -> TrainProfiler:
        monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", lambda: rank)
        monkeypatch.setattr(profile_utils.torch.distributed, "get_world_size", lambda: 4)
        return TrainProfiler(
            SimpleNamespace(
                profile_target=[],
                backend=SimpleNamespace(
                    use_pytorch_profiler=False,
                    profile_ranks=[],
                    record_memory_history=False,
                    profile_step_start=0,
                    profile_step_end=1,
                    pytorch_profiler_collect_shapes=False,
                    pytorch_profiler_collect_callstack=False,
                    tensorboard_dir="unused",
                ),
            )
        )

    @staticmethod
    def _request(tmp_path: Path, **overrides) -> TrainProfileRequest:
        return TrainProfileRequest(
            **{"target": "train_actor", "num_microbatches": 2, "output_dir": str(tmp_path), **overrides}
        )

    def test_a_request_records_one_loop_and_leaves_the_next_unprofiled(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The real torch profiler exports one trace for the requested loop; later loops cost nothing."""
        profiler = self._profiler(monkeypatch, rank=3)
        profiler.request(self._request(tmp_path))

        assert list(profiler.iterate_train_actor(iter(range(6)))) == list(range(6))
        (trace,) = tmp_path.iterdir()
        assert trace.name.startswith("train_actor_rank_3.")

        assert list(profiler.iterate_train_actor(iter(range(6)))) == list(range(6))
        assert list(tmp_path.iterdir()) == [trace]

    def test_the_profiler_stops_after_the_requested_microbatches(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Recording covers the requested microbatches, not the whole rollout."""
        sdk = Mock()
        monkeypatch.setattr(profile_utils.torch.profiler, "profile", sdk)
        profiler = self._profiler(monkeypatch)
        profiler.request(self._request(tmp_path, num_microbatches=2))

        list(profiler.iterate_train_actor(iter(range(10))))

        sdk.assert_called_once()
        assert sdk.return_value.step.call_count == 2
        sdk.return_value.stop.assert_called_once_with()

    def test_a_loop_shorter_than_the_request_still_exports(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        profiler = self._profiler(monkeypatch)
        profiler.request(self._request(tmp_path, num_microbatches=8))

        list(profiler.iterate_train_actor(iter(range(2))))

        assert len(list(tmp_path.iterdir())) == 1

    def test_a_request_waits_for_the_loop_it_targets(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Scoring runs before the optimizer steps, so a train_actor request must survive the log-prob loop."""
        profiler = self._profiler(monkeypatch)
        profiler.request(self._request(tmp_path, target="train_actor"))

        list(profiler.iterate_train_log_probs(iter(range(3)), is_ref=False))
        assert list(tmp_path.iterdir()) == []
        list(profiler.iterate_train_actor(iter(range(3))))
        assert len(list(tmp_path.iterdir())) == 1

    def test_a_rank_outside_the_request_records_nothing(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        profiler = self._profiler(monkeypatch, rank=5)
        profiler.request(self._request(tmp_path, ranks=[0]))

        assert list(profiler.iterate_train_actor(iter(range(3)))) == list(range(3))
        assert list(tmp_path.iterdir()) == []

    def test_a_log_prob_request_skips_the_reference_pass(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The reference model scores first; the requester asked for the actor's own log-prob pass."""
        profiler = self._profiler(monkeypatch)
        profiler.request(self._request(tmp_path, target="train_log_probs"))

        list(profiler.iterate_train_log_probs(iter(range(3)), is_ref=True))
        assert list(tmp_path.iterdir()) == []
        list(profiler.iterate_train_log_probs(iter(range(3)), is_ref=False))
        assert len(list(tmp_path.iterdir())) == 1

    def test_a_step_of_one_microbatch_still_records_its_compute(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A step may hold a single microbatch; a warmup microbatch would leave its trace empty."""
        profiler = self._profiler(monkeypatch)
        profiler.request(self._request(tmp_path, num_microbatches=4))

        for _ in profiler.iterate_train_actor(iter(range(1))):
            torch.ones(8, 8) @ torch.ones(8, 8)

        (trace,) = tmp_path.iterdir()
        with gzip.open(trace, "rt") as file:
            assert any(event.get("name") == "aten::matmul" for event in json.load(file)["traceEvents"])

    def test_a_rank_that_cannot_write_its_trace_refuses_instead_of_failing_the_step(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The export runs inside the training step, so an unreachable directory would end the run."""
        (tmp_path / "file").write_text("")
        profiler = self._profiler(monkeypatch, rank=2)

        assert "rank 2 cannot create" in profiler.request(self._request(tmp_path / "file" / "traces"))
        assert list(profiler.iterate_train_actor(iter(range(3)))) == list(range(3))

    def test_a_request_naming_ranks_the_run_lacks_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """No trainer would record such a rank, so success would point at an empty directory."""
        profiler = self._profiler(monkeypatch)

        assert profiler.request(self._request(tmp_path, ranks=[0, 4])) == "ranks [4] are not among the 4 trainer ranks"
        list(profiler.iterate_train_actor(iter(range(3))))
        assert list(tmp_path.iterdir()) == []
