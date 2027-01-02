import gc
import logging
from contextlib import contextmanager

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def clear_memory(clear_host_memory: bool = False):
    torch.accelerator.synchronize()
    gc.collect()
    torch.accelerator.empty_cache()
    if clear_host_memory:
        torch._C._host_emptyCache()


def available_memory():
    device = torch.accelerator.current_device_index()
    free, total = torch.accelerator.get_memory_info(device)
    return {
        "gpu": str(device),
        "total_GB": _byte_to_gb(total),
        "free_GB": _byte_to_gb(free),
        "used_GB": _byte_to_gb(total - free),
        "allocated_GB": _byte_to_gb(torch.accelerator.memory_allocated(device)),
        "reserved_GB": _byte_to_gb(torch.accelerator.memory_reserved(device)),
    }


def _byte_to_gb(n: int):
    return round(n / (1024**3), 2)


@contextmanager
def report_peak_memory(phase: str):
    """Log the phase's peak allocated/reserved memory, even when the body raises.

    Scopes must not nest: the reset on entry discards an outer scope's peak.
    """
    if not torch.accelerator.is_available():
        yield
        return
    torch.accelerator.reset_peak_memory_stats()
    try:
        yield
    finally:
        logger.info(
            f"[Rank {dist.get_rank()}] Peak-Memory {phase}: "
            f"max_allocated_GB={_byte_to_gb(torch.accelerator.max_memory_allocated())}, "
            f"max_reserved_GB={_byte_to_gb(torch.accelerator.max_memory_reserved())}"
        )


def print_memory(msg, clear_before_print: bool = False):
    if clear_before_print:
        clear_memory()

    memory_info = available_memory()
    # Need to print for all ranks, b/c different rank can have different behaviors
    logger.info(
        f"[Rank {dist.get_rank()}] Memory-Usage {msg}{' (cleared before print)' if clear_before_print else ''}: {memory_info}"
    )
    return memory_info
