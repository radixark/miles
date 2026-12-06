"""Profiling-only timers for the CPU side of trainer init and the CPU-offloaded optimizer.

Never merged: it measures where a Kubernetes run of a Megatron test spends the seconds a Ray run does not.
"""

import functools
import logging
import os
import time
from contextlib import contextmanager

import torch
from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer

logger = logging.getLogger(__name__)

_TAG = "[cpu-thread-profile]"


def _rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else -1


def log_cpu_thread_config(where: str) -> None:
    logger.info(
        f"{_TAG} where={where} rank={_rank()} OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} "
        f"torch_num_threads={torch.get_num_threads()} torch_interop_threads={torch.get_num_interop_threads()} "
        f"affinity_cpus={len(os.sched_getaffinity(0))} cpu_count={os.cpu_count()}"
    )


@contextmanager
def timed(name: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        logger.info(f"{_TAG} {name} rank={_rank()} elapsed_s={time.perf_counter() - start:.1f}")


def _wrap(cls, method_name: str) -> None:
    original = getattr(cls, method_name)

    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        with timed(f"HybridDeviceOptimizer.{method_name}"):
            return original(self, *args, **kwargs)

    setattr(cls, method_name, wrapper)


def install_hybrid_optimizer_timers() -> None:
    for method_name in ("__init__", "_init_sub_optimizers", "dummy_step", "step"):
        _wrap(HybridDeviceOptimizer, method_name)
