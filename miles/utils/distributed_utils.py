import socket
from collections import Counter
from contextlib import contextmanager
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
from packaging.version import parse
from torch.distributed.distributed_c10d import (
    Backend,
    PrefixStore,
    Store,
    _new_process_group_helper,
    _world,
    default_pg_timeout,
    rendezvous,
)

from miles.utils.ft_utils.process_group_utils import GeneralPGUtil

GLOO_GROUP = None


def init_gloo_group():
    """Initialize Gloo group for distributed communication."""
    global GLOO_GROUP
    if GLOO_GROUP is None:
        GLOO_GROUP = dist.new_group(backend="gloo")
    return GLOO_GROUP


def get_gloo_group():
    """Get the Gloo group for distributed communication."""
    global GLOO_GROUP
    if GLOO_GROUP is None:
        raise RuntimeError("Gloo group has not been initialized. Call _init_gloo_group() first.")
    return GLOO_GROUP


@contextmanager
def one_rank_at_a_time():
    for rank in range(dist.get_world_size()):
        if rank == dist.get_rank():
            yield
        dist.barrier(group=get_gloo_group())


@contextmanager
def one_rank_per_node_at_a_time(per_node: bool = True):
    """Like one_rank_at_a_time, but ranks on different nodes take their turns together.

    Ranks that share a node (same hostname) still enter one at a time, so node-local state such as the
    Hugging Face modules cache has one writer at a time. The number of turns is the largest rank count on
    one node instead of the world size, and it does not depend on how ranks are ordered across nodes.
    The ranks agree on the mode: if any rank passes per_node=False, every rank takes one global turn,
    as in one_rank_at_a_time, so all ranks always run the same collectives.
    """
    group = get_gloo_group()
    entries = [None] * dist.get_world_size()
    dist.all_gather_object(entries, (socket.gethostname(), per_node), group=group)
    rank = dist.get_rank()
    if all(entry_per_node for _, entry_per_node in entries):
        hosts = [host for host, _ in entries]
        my_turn = hosts[:rank].count(hosts[rank])
        num_turns = max(Counter(hosts).values())
    else:
        my_turn = rank
        num_turns = len(entries)
    for turn in range(num_turns):
        if turn == my_turn:
            yield
        dist.barrier(group=group)


class RanksFailedError(RuntimeError):
    pass


def raise_if_any_rank_failed(error: BaseException | None, *, context: str = "distributed operation") -> None:
    if isinstance(error, RanksFailedError):
        # every rank raised it from the same agreement; gathering it again would nest N copies of it
        raise error
    errors = [error]
    if dist.is_initialized():
        errors = [None] * dist.get_world_size()
        # waits for every rank; a rank-local failure must not leave the others in a collective
        dist.all_gather_object(
            errors, None if error is None else f"{type(error).__name__}: {error}", group=get_gloo_group()
        )
    ranks_by_error = {}
    for rank, e in enumerate(errors):
        if e is not None:
            ranks_by_error.setdefault(str(e), []).append(str(rank))
    if ranks_by_error:
        message = f"{context} failed: " + "; ".join(
            f"rank {','.join(ranks)}: {e}" for e, ranks in ranks_by_error.items()
        )
        raise RanksFailedError(message) from error


@contextmanager
def agree_on_failure_context(*, context: str = "distributed operation"):
    """Every rank leaves together: a failure on any rank raises ``RanksFailedError`` on all of them."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    raise_if_any_rank_failed(error, context=context)


# Copy from pytorch to allow creating multiple main groups.
# https://github.com/pytorch/pytorch/blob/main/torch/distributed/distributed_c10d.py
def init_process_group(
    backend: str | Backend = None,
    init_method: str | None = None,
    timeout: timedelta | None = None,
    world_size: int = -1,
    rank: int = -1,
    store: Store | None = None,
    group_name: str = None,
    pg_options: Any | None = None,
):
    assert (store is None) or (init_method is None), "Cannot specify both init_method and store."

    if store is not None:
        assert world_size > 0, "world_size must be positive if using store"
        assert rank >= 0, "rank must be non-negative if using store"
    elif init_method is None:
        init_method = "env://"

    if backend:
        backend = Backend(backend)
    else:
        backend = Backend("undefined")

    if timeout is None:
        timeout = default_pg_timeout

    # backward compatible API
    if store is None:
        rendezvous_iterator = rendezvous(init_method, rank, world_size, timeout=timeout)
        store, rank, world_size = next(rendezvous_iterator)
        store.set_timeout(timeout)

        # Use a PrefixStore to avoid accidental overrides of keys used by
        # different systems (e.g. RPC) in case the store is multi-tenant.
        store = PrefixStore(group_name, store)

    # NOTE: The pg_options parameter was renamed into backend_options in PyTorch 2.6.0
    # https://github.com/pytorch/pytorch/commit/a0c7029a75628cd5fa8df83c0de0ea98ee7fd844
    # We need to determine the appropriate parameter name based on PyTorch version
    pg_options_param_name = "backend_options" if parse(torch.__version__) >= parse("2.6") else "pg_options"
    pg, _ = _new_process_group_helper(
        world_size,
        rank,
        [],
        backend,
        store,
        group_name=group_name,
        **{pg_options_param_name: pg_options},
        timeout=timeout,
    )

    _world.pg_group_ranks[pg] = {i: i for i in range(world_size)}

    return pg


def distributed_masked_whiten(
    values: torch.Tensor,
    mask: torch.Tensor,
    process_group: dist.ProcessGroup | None = None,
    shift_mean: bool = True,
    epsilon: float = 1e-8,
):
    """
    Performs whitening on a tensor using global statistics from all participating GPUs.

    It calculates the global mean and variance across all ranks in the default
    process group (the WORLD) and uses these global statistics to normalize the
    local data on each rank.

    Args:
        values (torch.Tensor): The local tensor of values to whiten.
        mask (torch.Tensor): The local mask corresponding to the values.
        process_group: The process group for all_reduce.
                      If None, uses the default world group.
        shift_mean (bool): If True, the output is zero-mean. Defaults to True.
        epsilon (float): A small value for numerical stability.

    Returns:
        torch.Tensor: The locally whitened tensor using global statistics.
    """
    reducer = GeneralPGUtil.create(process_group)
    samples = values.to(torch.promote_types(values.dtype, torch.float32))
    stats = torch.stack([(samples * mask).sum(), mask.sum(dtype=samples.dtype)]).detach()
    reducer.all_reduce(stats, process_group, op=dist.ReduceOp.SUM)
    global_sum, global_mask_sum = stats
    count = global_mask_sum.item()
    if count == 0:
        raise ValueError("The global mask sum across all participating GPUs is zero.")

    # E[x²] - E[x]² can go negative in FP32 for nearly constant advantages.
    # Center first and correct for the rounding error in the first-pass mean.
    global_mean = global_sum / global_mask_sum
    centered = samples - global_mean
    moments = torch.stack([(centered * mask).sum(), (centered.square() * mask).sum()]).detach()
    reducer.all_reduce(moments, process_group, op=dist.ReduceOp.SUM)
    residual, sum_sq = moments
    correction = residual / global_mask_sum
    denominator = global_mask_sum - 1 if count >= 2 else global_mask_sum
    global_var = (sum_sq - residual * correction).clamp_min(0) / denominator

    # Whiten local data using global stats
    whitened_values = (centered - correction) * torch.rsqrt(global_var + epsilon)

    if not shift_mean:
        whitened_values += global_mean + correction

    if values.dtype == torch.float16:
        # Masked outliers do not contribute to the variance and can overflow on the cast back.
        limit = torch.finfo(values.dtype).max
        whitened_values = torch.where(mask == 0, whitened_values.clamp(-limit, limit), whitened_values)

    return whitened_values.to(values.dtype) if values.is_floating_point() else whitened_values
