from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["replay"])

import threading

import pytest
import torch
from torch._dynamo.testing import CompileCounter, CompileCounterWithBackend
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from miles.backends.torchtitan_utils import routing_replay
from miles.utils import replay_base
from miles.utils.replay_base import BaseReplayManager, Replay, RoutingReplayManager


class _FakeReplay:
    def __init__(self, *top_indices):
        self.top_indices = list(top_indices)
        self.staged_forward_ids = None
        self.forward_index = self.backward_index = 0

    def pop_forward(self):
        return self.top_indices.pop(0)

    def pop_backward(self):
        return self.pop_forward()


def _topk(scores, topk):
    return torch.topk(scores, topk, dim=1).indices.to(torch.int32)


def _make_replay_manager(top_indices):
    manager = BaseReplayManager()
    manager.enable_check_replay_result = False
    manager.enabled = True
    manager.stage = "replay_forward"
    manager.set_current(_FakeReplay(top_indices))
    return manager


def test_get_topk_fn_strides_across_noncontiguous_invalid_rows():
    # BSHD padding can recur at the same position in each sample. Stride by
    # invalid-row ordinal so those rows do not alias to the same expert block.
    scores = torch.arange(8, dtype=torch.float32).repeat(8, 1)
    replayed_top_indices = torch.tensor(
        [[6, 7], [6, 7], [6, 7], [-1, -1], [6, 7], [6, 7], [6, 7], [-1, -1]],
        dtype=torch.int32,
    )
    manager = _make_replay_manager(replayed_top_indices)

    topk_fn = manager.get_topk_fn(_topk, return_probs=False)

    expected = torch.tensor(
        [[6, 7], [6, 7], [6, 7], [0, 1], [6, 7], [6, 7], [6, 7], [2, 3]],
        dtype=torch.int32,
    )
    torch.testing.assert_close(topk_fn(scores, 2), expected)


def test_get_topk_fn_preserves_partial_padding():
    # a row with some valid picks keeps its -1 padding (only all-(-1) rows are filled)
    scores = torch.arange(5, dtype=torch.float32).unsqueeze(0)
    replayed_top_indices = torch.tensor([[2, -1, -1]], dtype=torch.int32)
    manager = _make_replay_manager(replayed_top_indices)

    topk_fn = manager.get_topk_fn(_topk, return_probs=False)

    torch.testing.assert_close(topk_fn(scores, 3), replayed_top_indices)


def test_rollout_rows_wider_than_the_forward_topk_drop_their_padding():
    # The engine pads every row to the model's top-k width; a context with fewer keys selects fewer.
    replayed_top_indices = torch.tensor([[3, -1, 1, -1], [-1, -1, -1, -1], [0, 2, -1, -1]], dtype=torch.int32)
    manager = _make_replay_manager(replayed_top_indices)

    expected = torch.tensor([[3, 1], [-1, -1], [0, 2]], dtype=torch.int32)
    torch.testing.assert_close(manager.get_replay_indices(3, 2), expected)


def test_rollout_rows_with_more_picks_than_the_forward_topk_are_refused():
    manager = _make_replay_manager(torch.tensor([[3, 1, 0, -1]], dtype=torch.int32))

    with pytest.raises(AssertionError, match="more picks than the 2 this forward selects"):
        manager.get_replay_indices(1, 2)


def _make_routing_replay_manager(top_indices):
    manager = RoutingReplayManager()
    manager.enabled = True
    manager.stage = "replay_forward"
    manager.set_current(_FakeReplay(top_indices))
    return manager


def test_the_padding_fill_traces_without_a_graph_break():
    """The torchtitan trainer can compile each block with fullgraph=True, where a data-dependent branch fails."""
    scores = torch.tensor([[0.0, 4.0, 1.0, 3.0, 2.0]] * 2)
    manager = _make_routing_replay_manager(torch.tensor([[-1, -1], [2, 0]], dtype=torch.int32))
    topk_fn = torch.compile(manager.get_topk_fn(_topk, return_probs=False), backend="eager", fullgraph=True)

    torch.testing.assert_close(topk_fn(scores, 2), torch.tensor([[1, 0], [2, 0]], dtype=torch.int32))


@pytest.mark.parametrize("replayed", [[[1, 3, 4]], [[4, 1, 3]]], ids=["sorted ids", "router order"])
def test_routing_replay_returns_picks_in_score_order_whatever_the_rollout_row_order(replayed):
    # SGLang's zstd payload sorts each row's ids; the softmax over the picks must still sum
    # them in the order the trainer's own top-k would
    scores = torch.tensor([[0.1, 0.3, 0.0, 0.2, 0.4]])
    manager = _make_routing_replay_manager(torch.tensor(replayed, dtype=torch.int32))

    probs, top_indices = manager.get_topk_fn(lambda s, k: torch.topk(s, k, dim=1), return_probs=True)(scores, 3)

    expected_probs, expected_indices = torch.topk(scores, 3, dim=1)
    torch.testing.assert_close(top_indices, expected_indices.to(torch.int32))
    torch.testing.assert_close(probs, expected_probs, rtol=0, atol=0)


def test_a_staged_forward_replays_without_popping(monkeypatch):
    """torchtitan pops ids before the compiled blocks run; the block reads the staged ids instead of popping."""
    monkeypatch.setattr(replay_base.current_platform, "dynamic_shapes", False)
    monkeypatch.setattr(replay_base.current_platform, "current_device", lambda: torch.device("cpu"))
    manager = RoutingReplayManager()
    manager.enabled = True
    manager.stage = "replay_forward"
    replay = manager.create_replay()
    replay.record(torch.tensor([[3, 1]], dtype=torch.int32))
    replay.record(torch.tensor([[4, 2]], dtype=torch.int32))
    manager.set_current(replay)

    replay.staged_forward_ids = replay.pop_forward()
    topk_fn = manager.get_topk_fn(_topk, return_probs=False)
    scores = torch.zeros(1, 5)

    torch.testing.assert_close(topk_fn(scores, 2), torch.tensor([[3, 1]], dtype=torch.int32))
    torch.testing.assert_close(topk_fn(scores, 2), torch.tensor([[3, 1]], dtype=torch.int32))
    assert replay.forward_index == 1


def test_without_dynamic_shapes_rollout_ids_stay_on_the_host_until_popped(monkeypatch):
    """Without dynamic shapes, record keeps a plain host copy and pop_forward moves only the popped entry."""
    monkeypatch.setattr(replay_base.current_platform, "dynamic_shapes", False)
    monkeypatch.setattr(replay_base.current_platform, "current_device", lambda: torch.device("meta"))
    replay = RoutingReplayManager().create_replay()
    replay.record(torch.tensor([[3, 1]], dtype=torch.int32))

    assert replay.top_indices_list[0].device.type == "cpu"
    assert replay.pop_forward().device.type == "meta"


def test_staged_ids_compile_once_across_microbatches(monkeypatch):
    """A compiled block that pops its own ids guards on forward_index and recompiles every microbatch."""
    monkeypatch.setattr(replay_base.current_platform, "dynamic_shapes", False)
    monkeypatch.setattr(replay_base.current_platform, "current_device", lambda: torch.device("cpu"))
    manager = RoutingReplayManager()
    manager.enabled = True
    manager.stage = "replay_forward"
    topk_fn = manager.get_topk_fn(_topk, return_probs=False)

    class _Router(torch.nn.Module):
        def forward(self, scores):
            return topk_fn(scores, 2)

    routers = [_Router() for _ in range(3)]
    replays = [manager.register_to_module(router, "routing_replay", stream_idx=i) for i, router in enumerate(routers)]
    ids = torch.randint(0, 5, (4, 3, 8, 2), dtype=torch.int32)  # [microbatch, layer, token, topk]
    for microbatch_ids in ids:
        for replay, layer_ids in zip(replays, microbatch_ids, strict=True):
            replay.record(layer_ids)

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = [torch.compile(router, backend=counter, fullgraph=True, dynamic=False) for router in routers]
    scores = torch.rand(8, 5)
    for microbatch_ids in ids:
        with routing_replay._stage_forward_ids(replays):
            for router, layer_ids in zip(compiled, microbatch_ids, strict=True):
                # replay returns each row's ids in score order
                torch.testing.assert_close(router(scores).sort(dim=1).values, layer_ids.sort(dim=1).values)

    assert counter.frame_count == 1, f"{counter.frame_count} compiles for {len(ids)} microbatches"


def test_staged_ids_compile_once_under_activation_checkpointing(monkeypatch):
    """torchtitan compiles each checkpointed block fullgraph: the router pre-hook is a forward side effect
    under the checkpoint, and the recompute in backward runs inside the compiled graph without popping."""
    monkeypatch.setattr(replay_base.current_platform, "dynamic_shapes", False)
    monkeypatch.setattr(replay_base.current_platform, "current_device", lambda: torch.device("cpu"))
    manager = RoutingReplayManager()
    manager.enabled = True
    topk_fn = manager.get_topk_fn(_topk, return_probs=True)

    class _Router(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = torch.nn.Linear(5, 5)

        def forward(self, hidden):
            probs, _ = topk_fn(self.gate(hidden).softmax(dim=-1), 2)
            return probs.sum(dim=-1, keepdim=True) * hidden

    routers = [_Router() for _ in range(3)]
    replays = [manager.register_to_module(router, "routing_replay", stream_idx=i) for i, router in enumerate(routers)]
    ids = torch.randint(0, 5, (4, 3, 8, 2), dtype=torch.int32)  # [microbatch, layer, token, topk]
    for microbatch_ids in ids:
        for replay, layer_ids in zip(replays, microbatch_ids, strict=True):
            replay.record(layer_ids)

    torch._dynamo.reset()
    counter = CompileCounterWithBackend("aot_eager")
    blocks = [checkpoint_wrapper(router) for router in routers]
    for block in blocks:
        block.compile(backend=counter, fullgraph=True, dynamic=False)
    with torch._dynamo.config.patch(skip_fwd_side_effects_in_bwd_under_checkpoint=False):
        routing_replay._allow_forward_side_effects_in_compiled_checkpoints()  # what install() does
        for _ in ids:
            hidden = torch.rand(8, 5, requires_grad=True)
            manager.stage = "replay_forward"
            with routing_replay._stage_forward_ids(replays):
                for block in blocks:
                    hidden = block(hidden)
            manager.stage = "replay_backward"
            hidden.sum().backward()

    assert counter.frame_count == 1, f"{counter.frame_count} compiles for {len(ids)} microbatches"
    assert [replay.backward_index for replay in replays] == [0, 0, 0]


class _QueueReplay:
    """A replay whose entries a fill appends, popped by cursor as `Replay` does."""

    def __init__(self):
        self.top_indices_list = []
        self.forward_index = 0
        self.staged_forward_ids = None

    def pop_forward(self):
        top_indices = self.top_indices_list[self.forward_index]
        self.forward_index += 1
        return top_indices


def test_fills_run_in_order_on_the_worker_and_wait_filled_waits_up_to_the_cursor():
    manager = BaseReplayManager()
    filled, release = [], threading.Event()

    def fill(index):
        if index == 1:
            release.wait(timeout=5)
        filled.append((index, threading.current_thread().name))

    manager.attach(fill, 3)
    manager.wait_filled(0)
    assert [index for index, _ in filled] == [0]
    release.set()
    manager.wait_filled(2)
    manager.wait_filled(1)

    assert [index for index, _ in filled] == [0, 1, 2]
    assert {name.startswith("replay-") for _, name in filled} == {True}


def test_finish_runs_once_on_the_waiting_thread_after_the_last_fill():
    manager = BaseReplayManager()
    finished = []
    manager.attach(lambda index: None, 2, lambda: finished.append(threading.current_thread()))

    manager.wait_filled(0)
    assert finished == []
    manager.wait_filled(1)
    manager.wait_filled(1)

    assert finished == [threading.current_thread()]


def test_a_failed_fill_raises_at_its_pop_and_the_later_fills_are_skipped():
    manager = BaseReplayManager()
    filled = []

    def fill(index):
        if index == 1:
            raise RuntimeError("store read failed")
        filled.append(index)

    manager.attach(fill, 3)
    manager.wait_filled(0)
    with pytest.raises(RuntimeError, match="store read failed"):
        manager.wait_filled(2)
    with pytest.raises(RuntimeError, match="store read failed"):
        manager.wait_filled(1)
    manager.clear_all()

    assert filled == [0]


def test_clear_all_drains_the_running_fill_and_drops_the_queued_ones_and_the_entries():
    manager = BaseReplayManager()
    replay = manager.create_replay()
    filled, release = [], threading.Event()

    def fill(index):
        release.wait(timeout=5)
        replay.top_indices_list.append(torch.zeros(1))
        filled.append(index)

    manager.attach(fill, 2)
    threading.Timer(0.05, release.set).start()
    manager.clear_all()

    assert filled == [0]
    assert replay.top_indices_list == []
    manager.wait_filled(5)


def test_attach_drops_the_previous_step_before_filling_the_next():
    manager = BaseReplayManager()
    replay = manager.create_replay()
    replay.top_indices_list = [torch.zeros(1)]
    first, second = [], []

    manager.attach(first.append, 1)
    assert replay.top_indices_list == []
    manager.wait_filled(0)
    manager.attach(second.append, 2)
    manager.wait_filled(1)

    assert first == [0]
    assert second == [0, 1]


def test_replay_forward_pops_only_after_its_micro_batch_is_filled():
    manager = BaseReplayManager()
    manager.enable_check_replay_result = False
    manager.enabled = True
    manager.stage = "replay_forward"
    replay = _QueueReplay()
    manager.set_current(replay)
    release = threading.Event()
    expected = torch.tensor([[1, 0]], dtype=torch.int32)

    def fill(index):
        release.wait(timeout=5)
        replay.top_indices_list.append(expected)

    manager.attach(fill, 1)
    threading.Timer(0.05, release.set).start()
    topk_fn = manager.get_topk_fn(_topk, return_probs=False)

    torch.testing.assert_close(topk_fn(torch.tensor([[0.1, 0.9]]), 2), expected)


@pytest.fixture
def cpu_device(monkeypatch):
    import miles.utils.replay_base as replay_base

    monkeypatch.setattr(replay_base.current_platform, "current_device", lambda: torch.device("cpu"))


def test_pop_backward_releases_its_entry_and_pop_forward_keeps_it(cpu_device):
    replay = Replay()
    first, second = torch.tensor([[0]], dtype=torch.int32), torch.tensor([[1]], dtype=torch.int32)
    replay.top_indices_list = [first, second]

    torch.testing.assert_close(replay.pop_forward(), first)
    torch.testing.assert_close(replay.pop_backward(), first)
    assert replay.top_indices_list == [None, second]
    torch.testing.assert_close(replay.pop_forward(), second)
    torch.testing.assert_close(replay.pop_backward(), second)

    assert replay.top_indices_list == [None, None]
    replay.forward_index = replay.backward_index = 0
    with pytest.raises(IndexError, match="pop_forward: entry 0 was already released"):
        replay.pop_forward()
    with pytest.raises(IndexError, match="pop_backward: entry 0 was already released"):
        replay.pop_backward()


def test_entries_without_a_backward_pop_live_until_clear_all(cpu_device):
    manager = BaseReplayManager()
    replay = manager.create_replay()
    entries = [torch.tensor([[0]], dtype=torch.int32), torch.tensor([[1]], dtype=torch.int32)]
    replay.top_indices_list = list(entries)

    replay.pop_forward()
    replay.pop_forward()
    manager.clear_all_forward()
    replay.pop_forward()
    assert replay.top_indices_list == entries

    manager.clear_all()

    assert replay.top_indices_list == []
    assert (replay.forward_index, replay.backward_index) == (0, 0)


def test_check_replay_indices_handles_empty_tensor():
    manager = BaseReplayManager()
    empty = torch.empty((0, 4), dtype=torch.int32)
    manager.check_replay_indices(empty, empty)


def test_check_replay_indices_does_not_double_count_duplicate_replayed_ids():
    manager = BaseReplayManager()
    manager.replay_check_min_overlap_ratio = 0.5
    manager.replay_check_max_mismatch_fraction = 0.0
    # True unique set intersection is {0} (1/4 = 0.25 < 0.5), NOT 4/4 from repeating expert 0.
    orig = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    corrupted_replay = torch.tensor([[0, 0, 0, 0]], dtype=torch.int32)
    with pytest.raises(AssertionError, match="R3 mismatch tokens"):
        manager.check_replay_indices(orig, corrupted_replay)


def test_check_replay_indices_explicit_padding_mask_catches_active_all_minus_one():
    manager = BaseReplayManager()
    manager.replay_check_min_overlap_ratio = 1.0
    manager.replay_check_max_mismatch_fraction = 0.0
    orig = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    # Row 0 is active but has all -1 (e.g., uncaptured cache prefix); Row 1 is real padding.
    replay = torch.tensor([[-1, -1], [-1, -1]], dtype=torch.int32)
    padding_mask = torch.tensor([False, True])

    # Legacy call without padding_mask treats both all-(-1) rows as padding
    manager.check_replay_indices(orig, replay)

    # Explicit padding_mask catches active row 0 while still ignoring real padding row 1
    with pytest.raises(AssertionError, match=r"R3 mismatch tokens \(1\)"):
        manager.check_replay_indices(orig, replay, padding_mask=padding_mask)
