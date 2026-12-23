import contextlib
import functools
import logging
import weakref

import torch
import torch.nn as nn

from miles.backends.training_utils.replay.routing_replay import FALLTHROUGH, REPLAY_BACKWARD, REPLAY_FORWARD
from miles.utils.replay_base import (
    BaseReplayManager,
    Replay,
    all_replay_managers,
    indexer_replay_manager,
    routing_replay_manager,
)

logger = logging.getLogger(__name__)


class RoutingReplayStreams:
    """A model part that runs some decoder layers more than once per forward. ``install`` asks it which of the
    rollout's routing streams each run of a layer's router reads, in run order; other parts read stream
    ``layer index`` once."""

    def routing_replay_streams(self, layer_idx: int) -> list[int]:
        raise NotImplementedError


class IndexerReplayStream:
    """A module whose forward picks a DSA layer's top-k through ``indexer_replay_manager``, once per microbatch.
    ``install`` registers each instance as stream ``indexer_replay_stream`` of the rollout's top-k tensor."""

    indexer_replay_stream: int


def _replay_expert_selection(router: nn.Module) -> None:
    select_experts = router._select_experts

    def selected_experts(scores_TE, top_k, expert_bias_E, router_kwargs):
        return select_experts(scores_TE, expert_bias_E, **router_kwargs)

    replay_topk = routing_replay_manager.get_topk_fn(selected_experts, return_probs=False)

    def replayed_select_experts(scores_TE, expert_bias_E=None, **router_kwargs):
        return replay_topk(scores_TE, router.top_k, expert_bias_E, router_kwargs)

    router._select_experts = replayed_select_experts


_INSTALLED_ATTR = "_miles_replay_installed"

_initializing: dict | None = None


def _part_routers(part: nn.Module) -> list[tuple[int, nn.Module]]:
    from torchtitan.models.common.moe import TokenChoiceTopKRouter

    routers: list[tuple[int, nn.Module]] = []
    for name, module in part.named_modules():
        if not isinstance(module, TokenChoiceTopKRouter):
            continue
        layer_key = next((p for p in name.split(".") if p.isdigit()), None)
        if layer_key is None:
            raise ValueError(f"cannot derive a decoder-layer index from router path {name!r}")
        routers.append((int(layer_key), module))
    return sorted(routers, key=lambda pair: pair[0])


def router_top_k(model_parts: list[nn.Module]) -> int:
    """The experts each token takes, shared by every router here."""
    top_ks = {router.top_k for part in model_parts for _, router in _part_routers(part)}
    assert len(top_ks) == 1, f"expected one top-k shared by every router, got {sorted(top_ks)}"
    return top_ks.pop()


def _allow_forward_side_effects_in_compiled_checkpoints() -> None:
    # the router pre-hook writes Python state inside the block; a compiled checkpoint refuses that
    # unless the write stays out of the recompute, which reuses the saved ids anyway
    torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = True


def _register_routers(part: nn.Module) -> list[Replay]:
    replays = []
    for layer_idx, router in _part_routers(part):
        _replay_expert_selection(router)
        streams = part.routing_replay_streams(layer_idx) if isinstance(part, RoutingReplayStreams) else [layer_idx]
        if len(streams) == 1:
            replays.append(routing_replay_manager.register_to_module(router, "routing_replay", stream_idx=streams[0]))
        else:
            replays += _register_rerun_router(part, router, streams)
    return replays


def _register_rerun_router(part: nn.Module, router: nn.Module, streams: list[int]) -> list[Replay]:
    """A router the part runs ``len(streams)`` times per forward: its n-th run reads its n-th stream."""
    # Only a repeated router needs the torchtitan runtime's checkpoint state.
    import torch_remat as remat

    replays = [routing_replay_manager.create_replay(stream_idx=stream) for stream in streams]
    runs = _RouterRuns()
    _part_router_runs(part).append(runs)

    def select_this_runs_stream(*_):
        # activation recompute keeps the routing it saved; a rerun block there is not another run
        if remat.is_recomputing():
            return
        if runs.count >= len(replays):
            raise RuntimeError(
                f"a router with replay streams {streams} ran more than {len(replays)} times in one forward"
            )
        routing_replay_manager.set_current(replays[runs.count])
        runs.count += 1

    router.register_forward_pre_hook(select_this_runs_stream)
    return replays


class _RouterRuns:
    """How many times a rerun router has run in the part's current forward."""

    def __init__(self):
        self.count = 0


# model part -> the run counters of its rerun routers
_router_runs: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _part_router_runs(part: nn.Module) -> list[_RouterRuns]:
    return _router_runs.setdefault(part, [])


def _register_indexers(part: nn.Module) -> list[Replay]:
    # the indexer's top-k call already goes through the manager; only the stream is registered here
    indexers = [module for module in part.modules() if isinstance(module, IndexerReplayStream)]
    return [
        indexer_replay_manager.register_to_module(indexer, "indexer_replay", stream_idx=indexer.indexer_replay_stream)
        for indexer in sorted(indexers, key=lambda indexer: indexer.indexer_replay_stream)
    ]


_REGISTER = {routing_replay_manager: _register_routers, indexer_replay_manager: _register_indexers}
_NO_STREAM = {
    routing_replay_manager: (
        "routing replay is enabled but this model has no torchtitan TokenChoiceTopKRouter; "
        "R3 applies to MoE models only"
    ),
    indexer_replay_manager: (
        "indexer replay is enabled but this model has no module that replays its indexer top-k "
        "(an IndexerReplayStream)"
    ),
}


def install(model_parts: list[nn.Module]) -> int:
    managers = [manager for manager in all_replay_managers if manager.enabled]
    if not managers:
        return 0
    _allow_forward_side_effects_in_compiled_checkpoints()

    part_replays = [{manager: _REGISTER[manager](part) for manager in managers} for part in model_parts]
    for manager in managers:
        indices = [replay.stream_idx for replays in part_replays for replay in replays[manager]]
        if not indices:
            raise ValueError(_NO_STREAM[manager])
        logger.info(
            f"[titan {manager.name}_replay] registered {len(indices)} streams "
            f"(stream indices {min(indices)}..{max(indices)})"
        )

    for part, replays in zip(model_parts, part_replays, strict=True):
        _bracket_real_forward(part, replays)
        setattr(part, _INSTALLED_ATTR, True)
    return sum(len(manager_replays) for replays in part_replays for manager_replays in replays.values())


def _is_installed(model_parts: list[nn.Module]) -> bool:
    return any(manager.enabled for manager in all_replay_managers) and all(
        getattr(part, _INSTALLED_ATTR, False)
        for part in model_parts  # config-access-exempt: routing replay installation marker is attached to model parts at runtime
    )


def bypass_schedule_initialization(model_parts: list[nn.Module]) -> None:
    global _initializing
    if not _is_installed(model_parts):
        return
    _initializing = {
        "unprobed": {id(part) for part in model_parts},
        "stages": [manager.stage for manager in all_replay_managers],
    }
    for manager in all_replay_managers:
        manager.stage = FALLTHROUGH


def _end_initialization() -> None:
    global _initializing
    if _initializing is None:
        return
    for manager, name in zip(all_replay_managers, _initializing["stages"], strict=True):
        manager.stage = name
    _initializing = None


@contextlib.contextmanager
def consumption_guard(model_parts: list[nn.Module], expected: int):
    if not _is_installed(model_parts):
        yield
        return
    replays = [(manager, replay) for manager in all_replay_managers for replay in manager.replays]
    before = [(replay.forward_index, replay.backward_index) for _, replay in replays]
    try:
        yield
    finally:
        _end_initialization()
    for (manager, replay), (forward_before, backward_before) in zip(replays, before, strict=True):
        advance = replay.forward_index - forward_before
        if advance != expected:
            raise RuntimeError(
                f"{manager.name} replay stream {replay.stream_idx} advanced {advance} times over a pass "
                f"of {expected} microbatches; the queues no longer line up with the microbatches"
            )
        recompute = replay.backward_index - backward_before
        if recompute not in (0, expected):
            raise RuntimeError(
                f"{manager.name} replay stream {replay.stream_idx} recomputed {recompute} times over a "
                f"pass of {expected} microbatches; the recompute pass is replaying the wrong "
                "microbatches"
            )


@contextlib.contextmanager
def _stage_forward_ids(replays: list[Replay], manager: BaseReplayManager = routing_replay_manager):
    """Pop a part's ids for this microbatch before its blocks run, so a compiled block does not pop inside the graph."""
    try:
        for replay in replays:
            manager.wait_filled(replay.forward_index)
            replay.staged_forward_ids = replay.pop_forward()
        yield
    finally:
        # unstaged reads (eager recompute in backward) pop their own
        for replay in replays:
            replay.staged_forward_ids = None


@contextlib.contextmanager
def _replay_as_forward(replays: dict[BaseReplayManager, list[Replay]]):
    """Each manager that is replaying reads this microbatch's staged ids as a forward; one that records or falls
    through is left alone."""
    replaying = [manager for manager in replays if manager.stage in (REPLAY_FORWARD, REPLAY_BACKWARD)]
    previous = [manager.stage for manager in replaying]
    for manager in replaying:
        manager.stage = REPLAY_FORWARD
    try:
        with contextlib.ExitStack() as staged:
            for manager in replaying:
                staged.enter_context(_stage_forward_ids(replays[manager], manager))
            yield
    finally:
        for manager, name in zip(replaying, previous, strict=True):
            manager.stage = name


def _bracket_real_forward(part: nn.Module, replays: dict[BaseReplayManager, list[Replay]]) -> None:
    """Wrap the part's forward: the train pass replays as a forward, with the microbatch's ids staged."""
    inner = part.forward

    @functools.wraps(inner)
    def forward(*args, **kwargs):
        for runs in _part_router_runs(part):
            runs.count = 0
        if _initializing is not None:
            if id(part) in _initializing["unprobed"]:
                _initializing["unprobed"].discard(id(part))
                return inner(*args, **kwargs)
            _end_initialization()
        with _replay_as_forward(replays):
            return inner(*args, **kwargs)

    part.forward = forward
