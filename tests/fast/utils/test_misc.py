import asyncio
import logging
import socket
import sys
from contextlib import ExitStack
from dataclasses import dataclass

import pytest

from miles.utils import misc
from miles.utils.http_utils import MILES_HOST_IP_ENV
from miles.utils.misc import (
    MutableBox,
    NodeProbeMixin,
    SimpleTicker,
    cancel_and_await_task,
    filter_keys,
    get_current_node_ip,
    get_free_port,
    get_gpu_uuids,
    merge_asserting_consistency,
    partition,
    split_evenly,
    visible_devices,
)


class TestFilterKeys:
    def test_projects_dict_by_keys(self):
        """filter_keys returns only the requested keys with their values."""
        d = {"a": 1, "b": 2, "c": 3}
        assert filter_keys(d, ["a", "c"]) == {"a": 1, "c": 3}

    def test_empty_interest_keys_returns_empty_dict(self):
        """An empty interest list yields an empty dict regardless of input."""
        assert filter_keys({"a": 1, "b": 2}, []) == {}

    def test_preserves_interest_keys_order(self):
        """Result key order follows interest_keys, not the source dict order."""
        d = {"a": 1, "b": 2, "c": 3}
        assert list(filter_keys(d, ["c", "a"]).keys()) == ["c", "a"]

    def test_full_subset_returns_all_entries(self):
        """Requesting every key returns the whole projection."""
        d = {"x": 10, "y": 20}
        assert filter_keys(d, ["x", "y"]) == {"x": 10, "y": 20}

    def test_duplicate_interest_key_collapses_to_single_entry(self):
        """A repeated interest key produces a single dict entry."""
        d = {"a": 1, "b": 2}
        assert filter_keys(d, ["a", "a"]) == {"a": 1}

    def test_missing_key_raises_key_error_and_logs(self, caplog):
        """A missing key raises KeyError and logs the error with context."""
        d = {"a": 1}
        with caplog.at_level(logging.ERROR, logger="miles.utils.misc"):
            with pytest.raises(KeyError):
                filter_keys(d, ["a", "missing"])
        assert any("filter_keys" in record.message for record in caplog.records)


@dataclass(frozen=True)
class _FakeGpuHandle:
    index: int


@dataclass(frozen=True)
class _FakeNvmlUuid:
    text: str

    def __str__(self) -> str:
        return self.text


class _FakeNvml:
    def __init__(
        self,
        *,
        uuid_by_index: dict[int, str],
        init_error: Exception | None = None,
        uuid_error_indices: frozenset[int] = frozenset(),
    ) -> None:
        self._uuid_by_index = uuid_by_index
        self._init_error = init_error
        self._uuid_error_indices = uuid_error_indices

    def nvmlInit(self) -> None:
        if self._init_error is not None:
            raise self._init_error

    def nvmlDeviceGetHandleByIndex(self, index: int) -> _FakeGpuHandle:
        return _FakeGpuHandle(index=index)

    def nvmlDeviceGetUUID(self, handle: _FakeGpuHandle) -> _FakeNvmlUuid:
        if handle.index in self._uuid_error_indices:
            raise RuntimeError(f"nvml uuid lookup failed for {handle.index}")
        return _FakeNvmlUuid(text=self._uuid_by_index[handle.index])


class TestGetGpuUuids:
    def test_get_gpu_uuids_returns_requested_nvml_uuids_in_order(self, monkeypatch) -> None:
        """Each requested gpu index is resolved through NVML, coerced to str, and answered in request order."""
        fake_nvml = _FakeNvml(uuid_by_index={0: "GPU-zero", 1: "GPU-one", 2: "GPU-two"})
        monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)

        uuids = get_gpu_uuids([2, 0])

        assert uuids == ["GPU-two", "GPU-zero"]
        assert all(isinstance(uuid, str) for uuid in uuids)

    def test_get_gpu_uuids_returns_none_per_gpu_when_nvml_fails(self, monkeypatch) -> None:
        """A failing NVML init is swallowed and answered with exactly one None per requested gpu."""
        fake_nvml = _FakeNvml(uuid_by_index={}, init_error=RuntimeError("nvml unavailable"))
        monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)

        assert get_gpu_uuids([0, 1, 3]) == [None, None, None]

    def test_get_gpu_uuids_returns_all_none_when_one_lookup_fails(self, monkeypatch) -> None:
        """A single failing uuid lookup yields all-None rather than a partial or short list."""
        fake_nvml = _FakeNvml(
            uuid_by_index={0: "GPU-zero", 1: "GPU-one"},
            uuid_error_indices=frozenset({1}),
        )
        monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)

        assert get_gpu_uuids([0, 1]) == [None, None]


class TestNodeProbeMixin:
    def test_get_node_external_ip_is_absent_until_the_node_sets_it(self, monkeypatch):
        """A node without the env var reports None, which keeps its placed address in use."""
        monkeypatch.delenv("MILES_NODE_EXTERNAL_IP", raising=False)
        assert NodeProbeMixin._get_node_external_ip() is None

        monkeypatch.setenv("MILES_NODE_EXTERNAL_IP", "")
        assert NodeProbeMixin._get_node_external_ip() is None

        monkeypatch.setenv("MILES_NODE_EXTERNAL_IP", "100.64.0.7")
        assert NodeProbeMixin._get_node_external_ip() == "100.64.0.7"

    def test_get_node_ip_returns_nonempty_string(self):
        """The node ip probe answers with a usable address string."""
        node_ip = NodeProbeMixin._get_node_ip()
        assert isinstance(node_ip, str) and node_ip

    def test_get_free_port_block_returns_bindable_consecutive_ports(self) -> None:
        """A block request returns five ports that can be bound simultaneously."""
        low, high = misc.service_port_range()
        candidate_start: int = get_free_port(start_port=low, consecutive=10, port_range=(low, high))

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied_socket:
            occupied_socket.bind(("", candidate_start + 4))
            occupied_socket.listen()
            first_port: int = NodeProbeMixin._get_free_port_block(start_port=candidate_start, count=5)

            with ExitStack() as stack:
                for port in range(first_port, first_port + 5):
                    available_socket: socket.socket = stack.enter_context(
                        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    )
                    available_socket.bind(("", port))

    def test_the_scan_wraps_instead_of_walking_past_the_last_port(self, monkeypatch):
        """The allocator cursor only grows, so an unbounded scan spun forever and wedged its caller."""
        free_port = 20005
        monkeypatch.setattr(misc, "is_port_available", lambda port: port == free_port)

        assert get_free_port(start_port=65530, consecutive=1) == free_port

    def test_a_range_with_nothing_free_raises(self, monkeypatch):
        """Reporting exhaustion is the whole point: the old loop incremented past 65535 forever."""
        monkeypatch.setattr(misc, "is_port_available", lambda port: False)

        with pytest.raises(RuntimeError, match="consecutive free ports"):
            get_free_port(start_port=65000, consecutive=4)

    def test_a_block_that_cannot_fit_below_the_last_port_is_rejected(self, monkeypatch):
        """Asking for a block that runs off the end is a caller bug, not something to scan for."""
        monkeypatch.setattr(misc, "is_port_available", lambda port: True)

        with pytest.raises(AssertionError):
            get_free_port(start_port=65535, consecutive=2)

    def test_the_scan_stays_inside_the_given_range(self, monkeypatch):
        """A port past the range end is never returned, even when it is the only free one."""
        monkeypatch.setattr(misc, "is_port_available", lambda port: port == 9000)

        with pytest.raises(RuntimeError, match=r"consecutive free ports in \[2000, 8999\]"):
            get_free_port(start_port=8990, consecutive=1, port_range=(2000, 8999))

    def test_a_ranged_scan_wraps_to_the_start_of_its_range(self, monkeypatch):
        """With a range, running off its end continues from its start, not from 20000."""
        monkeypatch.setattr(misc, "is_port_available", lambda port: port == 2005)

        assert get_free_port(start_port=8990, consecutive=1, port_range=(2000, 8999)) == 2005

    @pytest.mark.parametrize("cursor", [None, 1500, 20000, 8998])
    def test_a_block_probe_without_a_usable_cursor_starts_at_the_range_start(self, monkeypatch, cursor):
        """A new node, a cursor outside the node's range, or one with no room left for the block starts over."""
        monkeypatch.setattr(misc, "service_port_range", lambda: (2000, 8999))
        monkeypatch.setattr(misc, "is_port_available", lambda port: True)

        assert NodeProbeMixin._get_free_port_block(start_port=cursor, count=4) == 2000

    def test_a_block_probe_continues_from_a_cursor_inside_the_range(self, monkeypatch):
        """Resetting early would hand out ports that are still in use by live cells."""
        monkeypatch.setattr(misc, "service_port_range", lambda: (2000, 8999))
        monkeypatch.setattr(misc, "is_port_available", lambda port: True)

        assert NodeProbeMixin._get_free_port_block(start_port=8996, count=4) == 8996

    def test_is_port_available_separates_a_bound_port_from_a_free_one(self) -> None:
        """The probe answers False exactly for a port another process is already listening on."""
        free_port: int = get_free_port(start_port=15000, consecutive=2)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied_socket:
            occupied_socket.bind(("", free_port))
            occupied_socket.listen()

            assert NodeProbeMixin._is_port_available(port=free_port) is False
            assert NodeProbeMixin._is_port_available(port=free_port + 1) is True

    def test_get_node_ip_honours_the_host_ip_override(self, monkeypatch):
        """Deployments where the reachable address is not the ray node ip pin it through this env var."""
        monkeypatch.setenv("MILES_HOST_IP", "10.20.30.40")

        assert NodeProbeMixin._get_node_ip() == "10.20.30.40"

    def test_get_node_ip_falls_back_to_the_ray_node_ip(self, monkeypatch):
        """Without an override the worker reports the address ray placed it on."""
        monkeypatch.delenv("MILES_HOST_IP", raising=False)

        assert NodeProbeMixin._get_node_ip() == get_current_node_ip()

    def test_get_node_ip_falls_back_when_the_override_is_set_but_empty(self, monkeypatch):
        """An override exported as an empty string carries no address, so publishing it would advertise nothing."""
        monkeypatch.setenv(MILES_HOST_IP_ENV, "")

        assert NodeProbeMixin._get_node_ip() == get_current_node_ip()

    def test_get_node_ip_follows_an_override_that_changes_between_calls(self, monkeypatch):
        """The probe runs inside the worker at allocation time, so a cached first answer would outlive its address."""
        monkeypatch.setenv(MILES_HOST_IP_ENV, "10.20.30.40")
        assert NodeProbeMixin._get_node_ip() == "10.20.30.40"

        monkeypatch.setenv(MILES_HOST_IP_ENV, "10.20.30.41")

        assert NodeProbeMixin._get_node_ip() == "10.20.30.41"

    def test_get_node_ip_reports_a_bracketed_ipv6_override_bare(self, monkeypatch):
        """Its callers bracket an IPv6 address themselves, and an output store would advertise brackets verbatim."""
        monkeypatch.setenv(MILES_HOST_IP_ENV, "[2001:db8::7]")

        assert NodeProbeMixin._get_node_ip() == "2001:db8::7"

    def test_get_node_ip_publishes_a_non_numeric_override_verbatim(self, monkeypatch):
        """Deployments pin a routable dns name here, so resolving or validating it would drop the reachable address."""
        monkeypatch.setenv(MILES_HOST_IP_ENV, "miles-worker-0.miles.svc.cluster.local")

        assert NodeProbeMixin._get_node_ip() == "miles-worker-0.miles.svc.cluster.local"

    def test_to_local_gpu_ids_passes_ids_through_without_a_visibility_mask(self, monkeypatch):
        """A worker that sees every gpu already got local ids, so remapping them would corrupt them."""
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)

        assert NodeProbeMixin._to_local_gpu_ids(gpu_ids=[4, 5]) == [4, 5]

    def test_to_local_gpu_ids_remaps_physical_ids_under_a_visibility_mask(self, monkeypatch):
        """The probe must run where the mask is, otherwise a masked worker is told to use a device it cannot see."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")

        assert NodeProbeMixin._to_local_gpu_ids(gpu_ids=[4, 6]) == [0, 2]

    def test_to_local_gpu_ids_rejects_an_id_outside_the_visibility_mask(self, monkeypatch):
        """An id belonging to no visible device is a placement bug and must not be silently passed on."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")

        with pytest.raises(RuntimeError, match="not valid under CUDA_VISIBLE_DEVICES"):
            NodeProbeMixin._to_local_gpu_ids(gpu_ids=[7])

    def test_to_local_gpu_ids_falls_back_to_the_rocm_visibility_mask(self, monkeypatch):
        """On an AMD node the mask lives in HIP_VISIBLE_DEVICES, and ignoring it hands out a foreign id."""
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "4,5,6,7")

        assert NodeProbeMixin._to_local_gpu_ids(gpu_ids=[5, 7]) == [1, 3]

    def test_to_local_gpu_ids_prefers_the_cuda_mask_when_both_masks_are_set(self, monkeypatch):
        """Torch honours CUDA_VISIBLE_DEVICES first, so resolving against the rocm mask would disagree with it."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,7")
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "4,5")

        assert NodeProbeMixin._to_local_gpu_ids(gpu_ids=[7]) == [1]

    def test_to_local_gpu_ids_accepts_ids_that_are_already_local_to_the_mask(self, monkeypatch):
        """A caller that resolved its ids elsewhere must not be rejected as out of range."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")

        assert NodeProbeMixin._to_local_gpu_ids(gpu_ids=[0, 1]) == [0, 1]

    def test_to_local_gpu_ids_keeps_the_order_of_the_ids_it_was_given(self, monkeypatch):
        """The first entry becomes the engine base id, so reordering silently moves the engine to another device."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")

        assert NodeProbeMixin._to_local_gpu_ids(gpu_ids=[7, 5]) == [3, 1]

    def test_to_local_gpu_ids_answers_a_worker_that_owns_no_gpu_with_an_empty_list(self, monkeypatch):
        """Every worker is probed, including the gpu-less ones, so no gpu must not mean no answer."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")

        assert NodeProbeMixin._to_local_gpu_ids(gpu_ids=[]) == []

    def test_to_local_gpu_ids_ignores_blank_entries_in_the_visibility_mask(self, monkeypatch):
        """A trailing comma is legal in the mask and must not crash the probe that parses it."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,")

        assert NodeProbeMixin._to_local_gpu_ids(gpu_ids=[5]) == [1]

    def test_to_local_gpu_ids_treats_an_empty_visibility_mask_as_no_mask(self, monkeypatch):
        """An empty mask spans no id space to map into, so the ids have to pass through untouched."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)

        assert NodeProbeMixin._to_local_gpu_ids(gpu_ids=[3]) == [3]

    def test_get_gpu_uuids_returns_one_entry_per_gpu(self):
        """The uuid probe is best-effort: without NVML it still answers per gpu."""
        uuids = NodeProbeMixin._get_gpu_uuids([0, 1, 2])
        assert len(uuids) == 3
        assert all(uuid is None or isinstance(uuid, str) for uuid in uuids)


async def _append(calls: list[int]) -> None:
    calls.append(1)


class TestVisibleDevices:
    @pytest.mark.parametrize(
        ("cuda", "hip", "visible"),
        [
            (None, None, None),
            (None, "", None),
            ("", None, None),
            ("", "", None),
            ("6,7", None, "6,7"),
            ("6,7", "", "6,7"),
            (None, "4,5", "4,5"),
            ("6,7", "4,5", "6,7"),
            ("", "4,5", "4,5"),
        ],
    )
    def test_the_first_variable_that_names_a_gpu_wins(self, monkeypatch, cuda, hip, visible):
        """to_local_gpu_id has always read the masks this way, CUDA's first and an empty one as unset, so every other
        reader of the mask has to agree with it."""
        for name, value in (("CUDA_VISIBLE_DEVICES", cuda), ("HIP_VISIBLE_DEVICES", hip)):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)

        assert visible_devices() == visible


class TestSimpleTicker:
    async def test_it_keeps_calling_its_function(self):
        """The ticked work only makes progress while the loop keeps coming back."""
        calls: list[int] = []

        ticker = SimpleTicker(lambda: _append(calls), interval_seconds=0.0)
        await asyncio.sleep(0.02)
        await ticker.dispose()

        assert len(calls) > 1

    async def test_it_survives_a_failing_call(self):
        """A raising sweep must not silently kill the loop for every later round."""
        calls: list[int] = []

        async def _boom() -> None:
            calls.append(1)
            raise RuntimeError("tick exploded")

        ticker = SimpleTicker(_boom, interval_seconds=0.0)
        await asyncio.sleep(0.02)
        await ticker.dispose()

        assert len(calls) > 1

    async def test_dispose_stops_the_loop(self):
        """A surviving loop would keep working after its owner is gone."""
        calls: list[int] = []

        ticker = SimpleTicker(lambda: _append(calls), interval_seconds=0.0)
        await asyncio.sleep(0.02)
        await ticker.dispose()
        calls_after_dispose = len(calls)
        await asyncio.sleep(0.02)

        assert len(calls) == calls_after_dispose

    async def test_a_task_that_died_of_its_own_error_reports_it_on_dispose(self):
        """Cancelling a task that already failed must surface the failure, not hide it behind the cancellation."""

        async def _explode() -> None:
            raise RuntimeError("ticker died")

        task = asyncio.create_task(_explode())
        await asyncio.sleep(0)

        with pytest.raises(RuntimeError, match="ticker died"):
            await cancel_and_await_task(task)

    async def test_dispose_does_not_swallow_the_callers_cancellation(self):
        """A teardown that eats its caller's cancellation lets the shutdown path run on regardless."""
        ticker = SimpleTicker(lambda: _append([]), interval_seconds=1000.0)
        finished: list[str] = []

        async def _dispose() -> None:
            await ticker.dispose()
            finished.append("returned")

        task = asyncio.create_task(_dispose())
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

        assert task.cancelled() and finished == []

    async def test_disposing_twice_is_harmless(self):
        """Teardown paths overlap, so a second dispose must not raise."""
        ticker = SimpleTicker(lambda: _append([]), interval_seconds=0.0)

        await ticker.dispose()
        await ticker.dispose()


class TestCancelAndAwaitTask:
    async def test_it_swallows_the_cancellation_of_the_task_it_cancelled(self):
        """The cancellation the helper itself asked for is teardown noise, not something to raise at the caller."""
        task = asyncio.create_task(asyncio.Event().wait())
        await asyncio.sleep(0)

        await cancel_and_await_task(task)

        assert task.cancelled()

    async def test_it_returns_only_after_the_task_finished_unwinding(self):
        """Returning while the cancelled task is still unwinding lets it act once more after its owner is gone."""
        unwound: list[str] = []

        async def _slow_teardown() -> None:
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                unwound.append("cleaned")

        task = asyncio.create_task(_slow_teardown())
        await asyncio.sleep(0)

        await cancel_and_await_task(task)

        assert task.done() and unwound == ["cleaned"]

    async def test_it_requests_teardown_before_propagating_the_callers_cancellation(self):
        """Being cancelled mid-teardown must still leave the task cancelled while the caller's cancellation travels on."""
        observed_cancel = asyncio.Event()
        release = asyncio.Event()
        returned: list[str] = []

        async def _absorbs_the_first_cancel() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                observed_cancel.set()
                await release.wait()

        task = asyncio.create_task(_absorbs_the_first_cancel())
        await asyncio.sleep(0)

        async def _caller() -> None:
            await cancel_and_await_task(task)
            returned.append("returned")

        caller = asyncio.create_task(_caller())
        await asyncio.wait_for(observed_cancel.wait(), timeout=2.0)
        caller.cancel()
        await asyncio.gather(caller, return_exceptions=True)
        release.set()
        await task

        assert caller.cancelled() and returned == []

    async def test_a_shutdown_deadline_still_fires_when_the_task_is_slow_to_unwind(self):
        """Eating the deadline's cancellation would let a timed-out shutdown continue as if it had made its deadline."""
        release = asyncio.Event()
        returned: list[str] = []

        async def _absorbs_the_first_cancel() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await release.wait()

        task = asyncio.create_task(_absorbs_the_first_cancel())
        await asyncio.sleep(0)

        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.01):
                await cancel_and_await_task(task)
                returned.append("returned")

        release.set()
        await task

        assert returned == []

    async def test_a_task_that_fails_while_unwinding_reports_its_error(self):
        """A teardown that raises its own error must not be mistaken for the cancellation the helper asked for."""

        async def _fails_on_teardown() -> None:
            try:
                await asyncio.Event().wait()
            finally:
                raise RuntimeError("teardown exploded")

        task = asyncio.create_task(_fails_on_teardown())
        await asyncio.sleep(0)

        with pytest.raises(RuntimeError, match="teardown exploded"):
            await cancel_and_await_task(task)


class TestMergeAssertingConsistency:
    def test_disjoint_keys_are_merged(self):
        """The common case: two views of the same cell describe different fields of it."""
        assert merge_asserting_consistency({"a": 1}, {"b": 2}) == {"a": 1, "b": 2}

    def test_a_key_both_sides_agree_on_is_kept_once(self):
        """Two pods of one cell repeat the cell-wide annotations, which is not a conflict."""
        assert merge_asserting_consistency({"a": 1, "b": 2}, {"b": 2, "c": 3}) == {"a": 1, "b": 2, "c": 3}

    def test_a_key_the_two_sides_disagree_on_is_rejected(self):
        """Silently picking a winner would hand the caller one pod's answer as the whole cell's."""
        with pytest.raises(AssertionError, match="disagree"):
            merge_asserting_consistency({"a": 1}, {"a": 2})


class TestMutableBox:
    def test_a_closure_writes_through_the_box_its_caller_reads(self):
        """A name rebound inside a nested function rebinds nothing its caller can see, which is the point."""
        box: MutableBox[int] = MutableBox(value=0)

        def advance() -> None:
            box.value += 2

        advance()
        advance()

        assert box.value == 4

    def test_a_box_holds_whatever_it_was_opened_with(self):
        """Callers open it on an optional handle as readily as on a counter."""
        assert MutableBox(value=None).value is None
        assert MutableBox(value="a").value == "a"

    def test_two_boxes_of_the_same_value_do_not_share_it(self):
        """Each caller's box is its own; a shared default would let one run's cursor drive another's."""
        first: MutableBox[int] = MutableBox(value=0)
        second: MutableBox[int] = MutableBox(value=0)

        first.value = 7

        assert second.value == 0


class TestPartition:
    def test_the_matching_items_come_back_second(self):
        """The helper answers (falses, trues), so reading it the other way round inverts every caller."""
        assert partition([1, 2, 3, 4], lambda x: x % 2 == 0) == ([1, 3], [2, 4])

    def test_each_side_keeps_the_input_order(self):
        """Callers pair the partitioned cells back against their own ordered bookkeeping."""
        assert partition("bacd", lambda c: c < "c") == (["c", "d"], ["b", "a"])

    def test_an_empty_input_yields_two_empty_lists(self):
        """An update that reached no cell at all must not be mistaken for a missing answer."""
        assert partition([], lambda x: True) == ([], [])

    def test_a_predicate_no_item_matches_leaves_the_true_side_empty(self):
        """Every cell succeeding is the happy path and must produce an empty failure list."""
        assert partition([1, 3], lambda x: x % 2 == 0) == ([1, 3], [])


class TestSplitEvenly:
    def test_a_divisible_total_is_cut_into_equal_parts(self):
        """Four rollout cells over two trainer cells must be two apiece, not a lopsided share."""
        assert split_evenly(4, 2) == [slice(0, 2), slice(2, 4)]

    def test_the_remainder_is_handed_to_the_earliest_parts(self):
        """Spreading the leftovers one per part keeps any two shares within one of each other."""
        assert split_evenly(7, 3) == [slice(0, 3), slice(3, 5), slice(5, 7)]

    def test_every_part_is_produced_even_when_there_is_nothing_to_put_in_it(self):
        """The caller zips the slices against its parts, so a short list would misalign them."""
        assert split_evenly(2, 5) == [slice(0, 1), slice(1, 2), slice(2, 2), slice(2, 2), slice(2, 2)]

    def test_nothing_to_split_yields_one_empty_slice_per_part(self):
        """An update window with no engines must still answer one slice per trainer cell."""
        assert split_evenly(0, 3) == [slice(0, 0), slice(0, 0), slice(0, 0)]

    def test_one_part_takes_the_whole_range(self):
        """A lone surviving trainer cell owns every target."""
        assert split_evenly(5, 1) == [slice(0, 5)]

    def test_the_slices_tile_the_range_without_gaps_or_overlaps(self):
        """A target that lands in two shares would be updated twice, and one in none would be skipped."""
        items = list(range(11))
        parts = [items[s] for s in split_evenly(len(items), 4)]

        assert [x for part in parts for x in part] == items
