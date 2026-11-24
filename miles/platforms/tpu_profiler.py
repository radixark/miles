"""--use-pytorch-profiler on TPU: libtpu's tracer through torch_tpu, since torch.profiler sees no TPU activity."""

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from miles.utils.args.runtime import TrainerConfig

logger = logging.getLogger(__name__)


def validate_profiler_args(args) -> None:
    """Refuse --use-pytorch-profiler setups the XProf tracer cannot record."""
    if not args.use_pytorch_profiler:
        return
    unsupported = sorted(set(args.profile_target) - {"train_overall"})
    if unsupported:
        # the torchtitan trainer drains the microbatch generator before computing, so a per-microbatch window would
        # count batch fetches; libtpu also allows one trace session per process, so targets cannot overlap
        raise ValueError(
            f"--profile-target {' '.join(unsupported)} is not supported with --use-pytorch-profiler on tpu; "
            "use --profile-target train_overall"
        )
    if args.tensorboard_dir is None:
        raise ValueError("--use-pytorch-profiler on tpu writes its XProf trace under --tensorboard-dir; set it")
    if "://" in args.tensorboard_dir:
        raise ValueError(
            f"--tensorboard-dir {args.tensorboard_dir}: the XProf trace is written to a local directory; "
            "use a local or mounted path and copy the trace afterwards"
        )


class XprofProfiler:
    """libtpu's tracer through torch_tpu, on torch.profiler's schedule and interface (start / step / stop): the trace
    covers steps --profile-step-start .. --profile-step-end - 1 (a step is the work between two step() calls, counted
    from start()) and is written under --tensorboard-dir/<name>_rank_<rank> as an XProf xplane, which TensorBoard's
    profile plugin opens. The device plane is always on; --pytorch-profiler-collect-callstack turns on the Python
    tracer (the expensive one); --pytorch-profiler-collect-shapes has no XProf equivalent. stop() inside the window
    ends the trace and writes it, as torch.profiler's does; outside it, stop() does nothing.
    """

    def __init__(self, args: "TrainerConfig", name: str) -> None:
        self._first_step = args.backend.profile_step_start
        self._end_step = args.backend.profile_step_end
        self._directory = Path(args.backend.tensorboard_dir) / f"{name}_rank_{torch.distributed.get_rank()}"
        self._python_tracer = args.backend.pytorch_profiler_collect_callstack
        self._steps = 0
        self._active = False

    def start(self) -> None:
        self._steps = 0
        self._on_step_boundary()

    def step(self) -> None:
        self._steps += 1
        self._on_step_boundary()

    def stop(self) -> None:
        if not self._active:
            return
        from torch_tpu._internal.profiler import _impl as tpu_profiler

        # the trace ends with the device's work of the last step, not with the host's dispatch of it
        torch.accelerator.synchronize()
        tpu_profiler.stop_trace()
        self._active = False
        logger.info(f"XProf trace of steps {self._first_step}..{self._steps - 1} written to {self._directory}")

    def _on_step_boundary(self) -> None:
        if self._steps == self._first_step and self._first_step < self._end_step:
            self._start_trace()
        elif self._steps == self._end_step:
            self.stop()

    def _start_trace(self) -> None:
        # start_trace/stop_trace live in _impl; torch_tpu's own profile() context manager takes no options
        from torch_tpu._internal.profiler import _impl as tpu_profiler

        self._directory.mkdir(parents=True, exist_ok=True)
        options = tpu_profiler.ProfileOptions(
            device_tracer_level=1, host_tracer_level=2, python_tracer_level=1 if self._python_tracer else 0
        )
        tpu_profiler.start_trace(str(self._directory), options)
        self._active = True
