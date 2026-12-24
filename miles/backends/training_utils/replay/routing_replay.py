"""Replay control for the torch-native trainers: setup, per-rollout data and the stage of every replay manager
(MoE routing and the DSA indexer's top-k), which share one pass structure."""

from contextlib import contextmanager
from functools import partial

from miles.backends.training_utils.replay.data import attach_replay_data, register_replay_list_sequential
from miles.utils.replay_base import BaseReplayManager, all_replay_managers

FALLTHROUGH = "fallthrough"
RECORD = "record"
REPLAY_FORWARD = "replay_forward"
REPLAY_BACKWARD = "replay_backward"


def uses_rollout_replay(args, manager: BaseReplayManager) -> bool:
    return getattr(
        args, f"use_rollout_{manager.name}_replay"
    )  # config-access-exempt: attribute selected at runtime from f'use_rollout_{manager.name}_replay'


def enable(args) -> bool:
    for manager in all_replay_managers:
        manager.enabled = getattr(
            args, f"use_{manager.name}_replay"
        )  # config-access-exempt: attribute selected at runtime from f'use_{manager.name}_replay'
        manager.enable_check_replay_result = manager.enabled and args.ci_test
        manager.register_replay_list_func = register_replay_list_sequential
    return any(manager.enabled for manager in all_replay_managers)


def _align_for_manager(align, manager: BaseReplayManager):
    """MoE routing runs on a rank's sequence-parallel share of the tokens and the DSA indexer on the tokens attention
    gathers back, so only routing replay is split across tensor-parallel ranks."""
    if align is None:
        return None
    return partial(align, shard_tp=manager.if_sp_region)


def attach(args, data_iterators, num_microbatches, rollout_data, output_store=None, align=None) -> None:
    for manager in all_replay_managers:
        if not uses_rollout_replay(args, manager):
            continue

        attach_replay_data(
            manager,
            args=args,
            data_iterator=data_iterators,
            num_microbatches=num_microbatches,
            rollout_data=rollout_data,
            output_store=output_store,
            align=_align_for_manager(align, manager),
        )


@contextmanager
def _stages(names: list[str]):
    previous = [manager.stage for manager in all_replay_managers]
    for manager, name in zip(all_replay_managers, names, strict=True):
        manager.stage = name
    try:
        yield
    finally:
        for manager, name in zip(all_replay_managers, previous, strict=True):
            manager.stage = name


def stage(name: str):
    return _stages([name] * len(all_replay_managers))


def _log_prob_stage(args, manager: BaseReplayManager) -> str:
    if not manager.enabled:
        return FALLTHROUGH
    return REPLAY_FORWARD if uses_rollout_replay(args, manager) else RECORD


def log_prob_stage(args):
    """The actor's log-prob pass: each manager replays the rollout's choices, or records the trainer's own for
    the train pass to replay."""
    return _stages([_log_prob_stage(args, manager) for manager in all_replay_managers])


def rewind() -> None:
    for manager in all_replay_managers:
        manager.clear_all_forward()


def reset() -> None:
    for manager in all_replay_managers:
        manager.clear_all()
