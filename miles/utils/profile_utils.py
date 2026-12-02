import logging
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
from pydantic import Field

from miles.utils.memory_utils import print_memory
from miles.utils.pydantic_utils import FrozenStrictBaseModel

if TYPE_CHECKING:
    from miles.utils.args.runtime import TrainerConfig

logger = logging.getLogger(__name__)


class TrainProfileRequest(FrozenStrictBaseModel):
    """One torch profile of a running trainer: the first microbatches of the next loop of ``target``."""

    target: Literal["train_actor", "train_log_probs"]
    # Counted within the target's loop of the rollout's first optimizer step, which may hold fewer.
    num_microbatches: int = Field(gt=0, le=64)
    # An empty list records every rank.
    ranks: list[int] = []
    # Every trainer node writes its ranks' traces here, so it must be an absolute directory they all reach.
    output_dir: str = Field(pattern=r"^/")
    record_shapes: bool = False
    with_stack: bool = False


class TrainProfiler:
    def __init__(self, args: "TrainerConfig") -> None:
        self.args = args
        self._requested: TrainProfileRequest | None = None
        self._torch_profiler_overall = None
        self._memory_profiler_overall = None

        if _torch_profiler_enabled(args, name="train_overall"):
            self._torch_profiler_overall = _create_torch_profiler(args, name="train_overall")

        if args.backend.record_memory_history and ("train_overall" in args.profile_target):
            self._memory_profiler_overall = _BaseMemoryProfiler.create(args)
            self._memory_profiler_overall.start()

    def on_init_end(self):
        if self._torch_profiler_overall is not None:
            self._torch_profiler_overall.start()

    def step(self, rollout_id: int):
        if self._torch_profiler_overall is not None:
            self._torch_profiler_overall.step()

        if (
            self._memory_profiler_overall is not None
            and ((s := self.args.memory_snapshot_num_steps) is not None)
            and (rollout_id == s - 1)
        ):
            self._memory_profiler_overall.stop()

    def request(self, request: TrainProfileRequest) -> str | None:
        """Take a profile for the next loop of its target. Returns why this rank refuses it; raised, it would kill
        the trainer cell."""
        # only the trainers know their world size: the orchestrator's arguments carry no scaling
        if missing_ranks := sorted(set(request.ranks) - set(range(torch.distributed.get_world_size()))):
            return f"ranks {missing_ranks} are not among the {torch.distributed.get_world_size()} trainer ranks"
        if not request.ranks or torch.distributed.get_rank() in request.ranks:
            # the trace is exported inside the training step, where a failure would end the run
            try:
                Path(request.output_dir).mkdir(parents=True, exist_ok=True)
            except OSError as err:
                return f"rank {torch.distributed.get_rank()} cannot create {request.output_dir}: {err}"
        self._requested = request
        return None

    def iterate_train_actor(self, iterator):
        return self._iterate(iterator, name="train_actor")

    def iterate_train_log_probs(self, iterator, *, is_ref: bool):
        # a request is for the actor's own pass, not the reference model's that runs before it
        if is_ref:
            return _profile_simple_loop(iterator, self.args, name="train_log_probs")
        return self._iterate(iterator, name="train_log_probs")

    def _iterate(self, iterator, *, name: str):
        request = self._requested
        if request is None or request.target != name:
            return _profile_simple_loop(iterator, self.args, name=name)
        self._requested = None
        if request.ranks and torch.distributed.get_rank() not in request.ranks:
            return iterator
        return _profile_requested_loop(iterator, request)


def _torch_profiler_enabled(args: "TrainerConfig", name: str) -> bool:
    if not (args.backend.use_pytorch_profiler and name in args.profile_target):
        return False
    # Megatron's --profile-ranks: an empty list profiles every rank.
    return not args.backend.profile_ranks or torch.distributed.get_rank() in args.backend.profile_ranks


def _profile_simple_loop(iterator, args: "TrainerConfig", name: str):
    if not _torch_profiler_enabled(args, name=name):
        yield from iterator
        return

    torch_profiler = _create_torch_profiler(args, name=name)
    torch_profiler.start()
    for item in iterator:
        yield item
        torch_profiler.step()


def _profile_requested_loop(iterator, request: TrainProfileRequest):
    torch_profiler = torch.profiler.profile(
        schedule=torch.profiler.schedule(wait=0, warmup=0, active=request.num_microbatches, repeat=1),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(
            request.output_dir,
            worker_name=f"{request.target}_rank_{torch.distributed.get_rank()}",
            use_gzip=True,
        ),
        record_shapes=request.record_shapes,
        with_stack=request.with_stack,
    )
    num_steps_left = request.num_microbatches
    torch_profiler.start()
    try:
        for item in iterator:
            yield item
            if num_steps_left > 0:
                torch_profiler.step()
                num_steps_left -= 1
                if num_steps_left == 0:
                    # the rest of the loop runs unprofiled
                    torch_profiler.stop()
    finally:
        if num_steps_left > 0:
            # a loop shorter than the request still exports what it recorded
            torch_profiler.stop()


def _create_torch_profiler(args: "TrainerConfig", name: str) -> torch.profiler.profile:
    return torch.profiler.profile(
        schedule=torch.profiler.schedule(
            # TODO the train_actor and train_log_probs ones may need to have different args to control step
            wait=max(args.backend.profile_step_start - 1, 0),
            warmup=1 if args.backend.profile_step_start > 0 else 0,
            active=args.backend.profile_step_end - args.backend.profile_step_start,
            repeat=1,
        ),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(
            args.backend.tensorboard_dir,
            worker_name=f"{name}_rank_{torch.distributed.get_rank()}",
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
    def start(self):
        logger.info("Attach OOM dump memory history.")

        torch.cuda.memory._record_memory_history(
            max_entries=1000000,
            # record stack information for the trace events
            # trace_alloc_record_context=True,
            stacks="all",
        )

        def oom_observer(device, alloc, device_alloc, device_free):
            logger.info(
                f"Observe OOM, will dump snapshot to {self._path_dump}. ({device=} {alloc=} {device_alloc=} {device_free=}; stacktrace is as follows)"
            )
            traceback.print_stack()
            torch.cuda.memory._dump_snapshot(self._path_dump)
            print_memory("when oom")

        torch._C._cuda_attach_out_of_memory_observer(oom_observer)

    def stop(self):
        logger.info(f"Dump memory snapshot to: {self._path_dump}")
        torch.cuda.memory._dump_snapshot(self._path_dump)
        torch.cuda.memory._record_memory_history(enabled=None)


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
