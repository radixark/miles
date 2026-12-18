import logging
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from miles.platforms import current_platform
from miles.utils.memory_utils import print_memory

if TYPE_CHECKING:
    from miles.utils.args.runtime import TrainerConfig

logger = logging.getLogger(__name__)


class TrainProfiler:
    def __init__(self, args: "TrainerConfig") -> None:
        self.args = args
        self._torch_profiler_overall = None
        self._memory_profiler_overall = None

        if _torch_profiler_enabled(args, name="train_overall"):
            self._torch_profiler_overall = _WindowProfiler(args, name="train_overall")

        if args.backend.record_memory_history and ("train_overall" in args.profile_target):
            self._memory_profiler_overall = _BaseMemoryProfiler.create(args)
            self._memory_profiler_overall.start()

    def on_init_end(self):
        if self._torch_profiler_overall is not None:
            self._torch_profiler_overall.start()

    def step(self, rollout_id: int):
        if self._torch_profiler_overall is not None:
            self._torch_profiler_overall.step()
            if self.args.num_rollout is not None and rollout_id >= self.args.num_rollout - 1:
                # a run that ends inside the window still writes what it recorded
                self._torch_profiler_overall.stop()
                self._torch_profiler_overall = None

        if (
            self._memory_profiler_overall is not None
            and ((s := self.args.memory_snapshot_num_steps) is not None)
            and (rollout_id == s - 1)
        ):
            self._memory_profiler_overall.stop()

    def iterate_train_actor(self, iterator):
        return _profile_simple_loop(iterator, self.args, name="train_actor")

    def iterate_train_log_probs(self, iterator):
        return _profile_simple_loop(iterator, self.args, name="train_log_probs")


def _torch_profiler_enabled(args: "TrainerConfig", name: str) -> bool:
    if not (args.backend.use_pytorch_profiler and name in args.profile_target):
        return False
    # Megatron's --profile-ranks: an empty list profiles every rank.
    return not args.backend.profile_ranks or torch.distributed.get_rank() in args.backend.profile_ranks


def _profile_simple_loop(iterator, args: "TrainerConfig", name: str):
    if not _torch_profiler_enabled(args, name=name):
        yield from iterator
        return

    torch_profiler = _WindowProfiler(args, name=name)
    torch_profiler.start()
    try:
        for item in iterator:
            yield item
            torch_profiler.step()
    finally:
        # the window ends with the loop, even one shorter than the window or cut short by an error: a loop shorter
        # than the window still writes what it recorded, and no session outlives it (one runs per process)
        torch_profiler.stop()


class _WindowProfiler:
    """torch.profiler on the --profile-step-start .. --profile-step-end - 1 window, a step being the work between two
    step() calls counted from start(). The device finishes the window's last step before the trace ends, so the trace
    holds that step's device work and not only its dispatch; stop() inside the window ends and writes the trace."""

    def __init__(self, args: "TrainerConfig", name: str) -> None:
        self._window = range(args.backend.profile_step_start, args.backend.profile_step_end)
        self._steps = 0
        self._profiler = _create_torch_profiler(args, name=name)

    def start(self) -> None:
        self._steps = 0
        self._profiler.start()

    def step(self) -> None:
        self._steps += 1
        if self._window and self._steps == self._window.stop:
            _synchronize_device()
        self._profiler.step()

    def stop(self) -> None:
        if self._steps in self._window:
            _synchronize_device()
        self._profiler.stop()


def _synchronize_device() -> None:
    if torch.accelerator.is_available():
        torch.accelerator.synchronize()


def _create_torch_profiler(args: "TrainerConfig", name: str) -> torch.profiler.profile:
    rank = torch.distributed.get_rank()
    return torch.profiler.profile(
        # the platform's device activity and options (TPU: torch_tpu's Kineto plugin); None on CUDA
        activities=current_platform.profiler_activities(),
        experimental_config=current_platform.profiler_experimental_config(args, rank),
        schedule=torch.profiler.schedule(
            # TODO the train_actor and train_log_probs ones may need to have different args to control step
            wait=max(args.backend.profile_step_start - 1, 0),
            warmup=1 if args.backend.profile_step_start > 0 else 0,
            active=args.backend.profile_step_end - args.backend.profile_step_start,
            repeat=1,
        ),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(
            args.backend.tensorboard_dir,
            worker_name=f"{name}_rank_{rank}",
            use_gzip=True,
        ),
        # As in Megatron's own profiler: shapes and stacks only on request, memory and FLOPs never (no Megatron flag).
        # Per-op recording turns one large-model train step into a trace of tens of GB per rank.
        record_shapes=args.backend.pytorch_profiler_collect_shapes,
        with_stack=args.backend.pytorch_profiler_collect_callstack,
    )


class _BaseMemoryProfiler:
    @staticmethod
    def create(args):
        c = {
            "torch": _TorchMemoryProfiler,
            "memray": _MemrayMemoryProfiler,
        }[args.memory_recorder]
        return c(args)

    def __init__(self, args: "TrainerConfig") -> None:
        self._path_dump = (
            Path(args.memory_snapshot_dir)
            / f"memory_snapshot_time{time.time()}_rank{torch.distributed.get_rank()}_{args.backend.memory_snapshot_path}"
        )

    def start(self):
        raise NotImplementedError

    def stop(self):
        raise NotImplementedError


class _TorchMemoryProfiler(_BaseMemoryProfiler):
    def __init__(self, args: "TrainerConfig") -> None:
        super().__init__(args)
        self._memory = torch.get_device_module(current_platform.device_type).memory
        self._snapshot_num_steps = args.memory_snapshot_num_steps

    def start(self):
        logger.info("Attach OOM dump memory history.")

        def oom_observer(device, alloc, device_alloc, device_free):
            logger.info(
                f"Observe OOM, will dump snapshot to {self._path_dump}. ({device=} {alloc=} {device_alloc=} {device_free=}; stacktrace is as follows)"
            )
            traceback.print_stack()
            self._memory._dump_snapshot(self._path_dump)
            print_memory("when oom")

        if not current_platform.attach_out_of_memory_observer(oom_observer):
            if self._snapshot_num_steps is None or self._snapshot_num_steps < 1:
                raise ValueError(
                    f"{current_platform.device_type} has no OOM observer; "
                    "--memory-snapshot-num-steps must be a positive integer"
                )
            logger.warning(
                f"{current_platform.device_type} has no OOM observer; the memory snapshot is dumped only at "
                "--memory-snapshot-num-steps"
            )

        self._memory._record_memory_history(
            max_entries=1000000,
            # record stack information for the trace events
            # trace_alloc_record_context=True,
            stacks="all",
        )

    def stop(self):
        logger.info(f"Dump memory snapshot to: {self._path_dump}")
        self._memory._dump_snapshot(self._path_dump)
        self._memory._record_memory_history(enabled=None)


class _MemrayMemoryProfiler(_BaseMemoryProfiler):
    def __init__(self, args):
        super().__init__(args)
        assert args.memory_snapshot_num_steps is not None, "In memray, must provide --memory-snapshot-num-steps"

    def start(self):
        logger.info("Memray tracker started.")
        import memray

        self._tracker = memray.Tracker(
            file_name=self._path_dump,
            native_traces=True,
        )
        self._tracker.__enter__()

    def stop(self):
        logger.info(f"Memray tracker stopped and dump snapshot to: {self._path_dump}")
        self._tracker.__exit__(None, None, None)
