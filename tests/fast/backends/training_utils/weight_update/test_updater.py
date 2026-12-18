import asyncio
from argparse import Namespace
from typing import Any

import pytest

from miles.backends.training_utils.weight_update import updater as updater_module
from miles.backends.training_utils.weight_update.rollout_cell_updater import _RolloutCellUpdater

_GLOO_GROUP = object()


class _GatheredVerdicts:
    def __init__(self, verdicts_of_other_ranks: list[list[str]]) -> None:
        self.contributed: list[list[str]] = []
        self._verdicts_of_other_ranks = verdicts_of_other_ranks

    @property
    def world_size(self) -> int:
        return len(self._verdicts_of_other_ranks) + 1

    def all_gather_object(self, object_list: list, obj: Any, group: Any) -> None:
        assert group is _GLOO_GROUP
        self.contributed.append(obj)
        object_list[0] = obj
        for index, verdict in enumerate(self._verdicts_of_other_ranks):
            object_list[index + 1] = verdict


def _install_fake_gloo(monkeypatch: pytest.MonkeyPatch, gathered: _GatheredVerdicts) -> None:
    monkeypatch.setattr(updater_module, "get_gloo_group", lambda: _GLOO_GROUP)
    monkeypatch.setattr(updater_module.dist, "get_world_size", lambda group: gathered.world_size)
    monkeypatch.setattr(updater_module.dist, "all_gather_object", gathered.all_gather_object)


def _make_updaters(cell_ids: list[str]) -> list[_RolloutCellUpdater]:
    return [
        _RolloutCellUpdater(
            args=Namespace(ft_components=["weight_update"], update_weight_engine_request_timeout=10.0),
            cell_id=cell_id,
            api_client=object(),
        )
        for cell_id in cell_ids
    ]


class TestMarkCellsErroredOnAnyRank:
    def test_a_cell_another_rank_could_not_reach_is_given_up_here_too(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An engine holding a half-written model must not be resumed just because this rank reached it."""
        updaters = _make_updaters(["cell-a", "cell-b"])
        _install_fake_gloo(monkeypatch, _GatheredVerdicts([["cell-b"]]))

        updater_module._mark_cells_errored_on_any_rank(updaters)

        assert not updaters[0].is_errored
        assert updaters[1].is_errored
        assert "another trainer rank" in str(updaters[1]._error)

    def test_a_cell_every_rank_reached_stays_updatable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Marking a healthy cell would drop an engine out of service for no reason."""
        updaters = _make_updaters(["cell-a", "cell-b"])
        _install_fake_gloo(monkeypatch, _GatheredVerdicts([[], []]))

        updater_module._mark_cells_errored_on_any_rank(updaters)

        assert not any(u.is_errored for u in updaters)

    def test_this_rank_contributes_exactly_the_cells_it_lost(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The other ranks can only skip a cell this rank lost if this rank reports it."""
        updaters = _make_updaters(["cell-a", "cell-b", "cell-c"])
        updaters[2].mark_errored(RuntimeError("write failed"))
        gathered = _GatheredVerdicts([[]])
        _install_fake_gloo(monkeypatch, gathered)

        updater_module._mark_cells_errored_on_any_rank(updaters)

        assert gathered.contributed == [["cell-c"]]

    def test_one_rank_losing_a_cell_is_enough_to_give_it_up_everywhere(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The verdict is a union, not a vote, because a partial write is enough to break the engine."""
        updaters = _make_updaters(["cell-a", "cell-b", "cell-c"])
        _install_fake_gloo(monkeypatch, _GatheredVerdicts([[], ["cell-a"], []]))

        updater_module._mark_cells_errored_on_any_rank(updaters)

        assert updaters[0].is_errored
        assert not updaters[1].is_errored
        assert not updaters[2].is_errored

    def test_a_cell_that_already_failed_here_keeps_its_original_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Overwriting the local cause with the aggregated verdict would hide why the cell was lost."""
        updaters = _make_updaters(["cell-a"])
        local_error = RuntimeError("rdma write failed")
        updaters[0].mark_errored(local_error)
        _install_fake_gloo(monkeypatch, _GatheredVerdicts([["cell-a"]]))

        updater_module._mark_cells_errored_on_any_rank(updaters)

        assert updaters[0]._error is local_error

    def test_a_cell_id_this_rank_does_not_hold_is_ignored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Ranks talk to different subsets of cells, so an unknown id must not raise."""
        updaters = _make_updaters(["cell-a"])
        _install_fake_gloo(monkeypatch, _GatheredVerdicts([["cell-z"]]))

        updater_module._mark_cells_errored_on_any_rank(updaters)

        assert not updaters[0].is_errored

    def test_an_empty_cell_list_still_takes_part_in_the_gather(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A rank that skips the collective would hang every other trainer rank."""
        gathered = _GatheredVerdicts([["cell-a"]])
        _install_fake_gloo(monkeypatch, gathered)

        failed_cell_ids = updater_module._mark_cells_errored_on_any_rank([])

        assert failed_cell_ids == {"cell-a"}
        assert gathered.contributed == [[]]


class TestGatherLoraChecksums:
    def _gather(self, monkeypatch: pytest.MonkeyPatch, rank: int, manifests: list[dict]) -> dict | None:
        def gather_object(obj: Any, object_list: list | None, dst: int, group: Any) -> None:
            assert group is _GLOO_GROUP and dst == 0
            if object_list is not None:
                object_list[:] = manifests

        monkeypatch.setattr(updater_module, "get_gloo_group", lambda: _GLOO_GROUP)
        monkeypatch.setattr(updater_module.dist, "get_world_size", lambda group: len(manifests))
        monkeypatch.setattr(updater_module.dist, "get_rank", lambda: rank)
        monkeypatch.setattr(updater_module.dist, "gather_object", gather_object)
        return updater_module._gather_lora_checksums(manifests[rank])

    def test_rank_0_gets_the_union_of_every_stage_manifest(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A PP-local sync sends each stage's shard from a different rank; the engine checks the whole adapter."""
        stage_manifests = [{"lora": {"layers.0.lora_A": "a0"}}, {"lora": {"layers.1.lora_A": "a1"}}]

        merged = self._gather(monkeypatch, rank=0, manifests=stage_manifests)

        assert merged == {"lora": {"layers.0.lora_A": "a0", "layers.1.lora_A": "a1"}}

    def test_other_ranks_get_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Only rank 0 passes the manifest to the engines."""
        assert self._gather(monkeypatch, rank=1, manifests=[{"lora": {}}, {"lora": {"x": "h"}}]) is None


class TestVerifyEngineVersion:
    class _FakeEngine:
        def __init__(self, server_url: str, version: str) -> None:
            self.server_url = server_url
            self._version = version
            self.calls = 0

        async def get_weight_version(self) -> str:
            self.calls += 1
            return self._version

    def _make_updater(self, *, timeout: float = 10.0) -> updater_module.WeightUpdater:
        updater = object.__new__(updater_module.WeightUpdater)
        updater.args = Namespace(update_weight_engine_request_timeout=timeout)
        return updater

    def test_verifies_every_engine_when_all_match(self) -> None:
        engines = [
            self._FakeEngine("http://prefill-0:20000", "3"),
            self._FakeEngine("http://decode-0:20001", "3"),
            self._FakeEngine("http://decode-1:20002", "3"),
        ]

        self._make_updater().verify_engine_version(engines, weight_version=3)

        assert [engine.calls for engine in engines] == [1, 1, 1]

    def test_reports_every_stale_engine_among_prefill_and_decode_pools(self) -> None:
        engines = [
            self._FakeEngine("http://prefill-0:20000", "2"),
            self._FakeEngine("http://decode-0:20001", "3"),
            self._FakeEngine("http://decode-1:20002", "4"),
        ]

        with pytest.raises(RuntimeError) as exc_info:
            self._make_updater().verify_engine_version(engines, weight_version=4)

        message = str(exc_info.value)
        assert "http://prefill-0:20000='2'" in message
        assert "http://decode-0:20001='3'" in message
        assert "http://decode-1:20002" not in message
        assert [engine.calls for engine in engines] == [1, 1, 1]

    def test_non_zero_rank_skips_redundant_version_queries(self, monkeypatch: pytest.MonkeyPatch) -> None:
        engines = [
            self._FakeEngine("http://prefill-0:20000", "1"),
            self._FakeEngine("http://decode-0:20001", "1"),
        ]
        monkeypatch.setattr(updater_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(updater_module.dist, "get_rank", lambda: 1)

        self._make_updater().verify_engine_version(engines, weight_version=4)

        assert [engine.calls for engine in engines] == [0, 0]

    def test_empty_engine_list_is_a_noop(self) -> None:
        self._make_updater().verify_engine_version([], weight_version=0)

    def test_verify_engine_version_times_out_on_hanging_engine(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _SlowEngine:
            server_url = "http://prefill-0:20000"

            async def get_weight_version(self) -> str:
                await asyncio.sleep(0.5)
                return "1"

        monkeypatch.setattr(updater_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(updater_module.dist, "get_rank", lambda: 0)
        updater = self._make_updater(timeout=0.05)

        with pytest.raises(TimeoutError):
            updater.verify_engine_version([_SlowEngine()], weight_version=1)

    def test_verify_engine_version_cancels_hanging_peer_when_another_engine_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cancelled = False

        class _FailingEngine:
            server_url = "http://prefill-0:20000"

            async def get_weight_version(self) -> str:
                raise ConnectionError("prefill down")

        class _HangingEngine:
            server_url = "http://decode-0:20001"

            async def get_weight_version(self) -> str:
                nonlocal cancelled
                try:
                    await asyncio.sleep(5.0)
                    return "1"
                except asyncio.CancelledError:
                    cancelled = True
                    raise

        monkeypatch.setattr(updater_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(updater_module.dist, "get_rank", lambda: 0)
        updater = self._make_updater(timeout=5.0)

        with pytest.raises(ConnectionError, match="prefill down"):
            updater.verify_engine_version([_FailingEngine(), _HangingEngine()], weight_version=1)
        assert cancelled is True

    def test_verify_engine_version_timeout_lets_slow_peer_finish_async_cleanup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cleanup_done = False
        double_cancelled = False

        class _FastCancelEngine:
            server_url = "http://prefill-0:20000"

            async def get_weight_version(self) -> str:
                await asyncio.sleep(5.0)
                return "1"

        class _SlowCleanupEngine:
            server_url = "http://decode-0:20001"

            async def get_weight_version(self) -> str:
                nonlocal cleanup_done, double_cancelled
                try:
                    await asyncio.sleep(5.0)
                    return "1"
                finally:
                    try:
                        await asyncio.sleep(0.05)
                        cleanup_done = True
                    except asyncio.CancelledError:
                        double_cancelled = True
                        raise

        monkeypatch.setattr(updater_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(updater_module.dist, "get_rank", lambda: 0)
        updater = self._make_updater(timeout=0.02)

        with pytest.raises(TimeoutError):
            updater.verify_engine_version([_FastCancelEngine(), _SlowCleanupEngine()], weight_version=1)
        assert cleanup_done is True
        assert double_cancelled is False
