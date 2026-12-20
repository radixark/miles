"""Pipeline-parallel engines are paused once around the weight-update connect, by rank 0, for every sender.

A PP engine agrees on a weight-update control request across its stages: the stage that takes the group
init blocks in that collective while the next stage blocks receiving an in-flight micro-batch, so the join
hangs unless no micro-batch is in flight. SGLang's pause is a flag, not a count, so one sender resuming after
its own join would unpause the engines while another sender is still joining."""

import asyncio
from argparse import Namespace
from types import SimpleNamespace

import pytest
from tests.fast.fixtures.sglang_config_fixtures import make_sglang_config

from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.backends.training_utils.weight_update import updater as updater_module
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocols.broadcast import UpdateWeightFromDistributed
from miles.backends.training_utils.weight_update.protocols.cuda_ipc import UpdateWeightFromTensor
from miles.backends.training_utils.weight_update.receiver_pool import ReceiverPools
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.backends.training_utils.weight_update.session import maybe_pause_engines, maybe_resume_engines
from miles.backends.training_utils.weight_update.updater import WeightUpdater


class _Engine:
    def __init__(self, name: str, pp_size: int, events: list[str], *, fail: set[str] = frozenset()) -> None:
        self.server_url, self._pp_size, self._events, self._fail = f"http://{name}", pp_size, events, fail
        self.name = name

    async def get_server_info(self) -> dict:
        return {"pp_size": self._pp_size}

    async def pause_generation(self, mode: str) -> None:
        self._events.append(f"pause:{self.name}:{mode}")
        if "pause" in self._fail:
            raise RuntimeError(f"{self.name} failed to pause")

    async def continue_generation(self) -> None:
        self._events.append(f"continue:{self.name}")
        if "continue" in self._fail:
            raise RuntimeError(f"{self.name} failed to continue")


def _updater(monkeypatch, events: list[str], *, rank: int = 0, joins: bool = True, connect_error=None, **args):
    updater = WeightUpdater.__new__(WeightUpdater)
    updater.args = Namespace(**{"pause_generation_mode": "retract", "fully_async": False, "colocate": False, **args})
    updater.protocol = SimpleNamespace(joins_engine_group=joins)
    updater.conn_status = SimpleNamespace(mark_reconnected=lambda hashes: events.append("mark"))

    def connect(rollout_engines, **kwargs) -> None:
        events.append("join")
        if connect_error is not None:
            raise connect_error

    broadcasts: list[list[bool]] = []

    def broadcast_object_list(values, src, group) -> None:
        if rank != 0:
            values[:] = broadcasts.pop(0)
        events.append(f"broadcast:{values[0]}")

    updater.connect_rollout_engines = connect
    monkeypatch.setattr(updater_module.dist, "get_rank", lambda *args, **kwargs: rank)
    monkeypatch.setattr(updater_module.dist, "barrier", lambda group=None: events.append("barrier"))
    monkeypatch.setattr(updater_module.dist, "broadcast_object_list", broadcast_object_list)
    monkeypatch.setattr(updater_module, "get_gloo_group", lambda: None)
    return updater, broadcasts


def _info(engines) -> SimpleNamespace:
    n = len(engines)
    return SimpleNamespace(
        rollout_engines=engines,
        engine_worker_types=None,
        engine_gpu_counts=[1] * n,
        engine_gpu_offsets=list(range(n)),
        engine_cell_ids=[f"cell-{i}" for i in range(n)],
        snapshot_cell_id_to_hashes={},
    )


def test_pd_reconnect_preserves_roles_without_serializing_in_place_updates(monkeypatch):
    updater, _ = _updater(
        monkeypatch,
        [],
        joins=False,
        fully_async=True,
        pause_generation_mode="in_place",
        ft_components=[],
        update_weight_engine_request_timeout=2.0,
    )
    pause = asyncio.Barrier(2)
    resume = asyncio.Barrier(2)

    class Engine:
        async def pause_generation(self, mode):
            assert mode == "in_place"
            await pause.wait()

        async def continue_generation(self):
            await resume.wait()

    info = _info([Engine(), Engine()])
    info.engine_worker_types = [WorkerType.DECODE, WorkerType.PREFILL]
    cells = create_rollout_cell_updaters(updater.args, info.rollout_engines, info.engine_cell_ids)
    updater.protocol.cell_updaters_of_cell_id = cells
    updater.reconnect(info)

    assert [cell.worker_type for cell in cells.values()] == info.engine_worker_types
    maybe_pause_engines(updater.args, list(cells.values()))
    maybe_resume_engines(updater.args, list(cells.values()))


class TestRankZeroPausesOnceAroundEverySendersJoin:
    def test_only_pipeline_parallel_engines_are_paused_and_resumed_after_the_barrier(self, monkeypatch) -> None:
        """Each engine reports its own pp_size, so an eval fleet or a reference model at PP=1 is left running."""
        events: list[str] = []
        engines = [_Engine("pp2", 2, events), _Engine("pp1", 1, events), _Engine("pp3", 3, events)]
        updater, _ = _updater(monkeypatch, events)

        updater.reconnect(_info(engines))

        paused = [e for e in events if e.startswith("pause")]
        assert sorted(paused) == ["pause:pp2:retract", "pause:pp3:retract"]
        resumed = [e for e in events if e.startswith("continue")]
        assert sorted(resumed) == ["continue:pp2", "continue:pp3"]
        # Paused before the join, told every rank, resumed only after every sender passed the barrier.
        assert events.index("broadcast:True") > max(events.index(e) for e in paused)
        assert events.index("join") > events.index("broadcast:True")
        assert min(events.index(e) for e in resumed) > events.index("barrier")

    def test_another_rank_never_pauses_or_resumes(self, monkeypatch) -> None:
        """A faster sender cannot unpause the engines under a slower one: only rank 0 resumes, after all joins."""
        events: list[str] = []
        updater, broadcasts = _updater(monkeypatch, events, rank=1)
        broadcasts.append([True])

        updater.reconnect(_info([_Engine("pp2", 2, events)]))

        assert events == ["broadcast:True", "join", "mark", "barrier"]

    @pytest.mark.parametrize(
        "joins,args",
        [(False, {}), (True, {"fully_async": True, "colocate": True})],
        ids=["protocol-without-a-group", "driver-owns-the-pause"],
    )
    def test_nothing_is_paused_when_no_group_is_joined_or_the_driver_already_paused(
        self, monkeypatch, joins, args
    ) -> None:
        events: list[str] = []
        updater, _ = _updater(monkeypatch, events, joins=joins, **args)

        updater.reconnect(_info([_Engine("pp2", 2, events)]))

        assert not [e for e in events if e.startswith(("pause", "continue"))]
        assert "join" in events

    def test_engines_without_pipeline_parallelism_are_not_paused(self, monkeypatch) -> None:
        events: list[str] = []
        updater, _ = _updater(monkeypatch, events)

        updater.reconnect(_info([_Engine("a", 1, events), _Engine("b", 1, events)]))

        assert events == ["broadcast:True", "join", "mark", "barrier"]


class TestFailures:
    def test_a_failed_pause_resumes_the_engines_already_paused_and_stops_every_rank(self, monkeypatch) -> None:
        events: list[str] = []
        engines = [_Engine("ok", 2, events), _Engine("bad", 2, events, fail={"pause"})]
        updater, _ = _updater(monkeypatch, events)

        with pytest.raises(RuntimeError, match="bad failed to pause"):
            updater.reconnect(_info(engines))

        assert "continue:ok" in events and "continue:bad" not in events
        assert "broadcast:False" in events and "join" not in events

    def test_another_rank_stops_when_rank_zero_could_not_pause(self, monkeypatch) -> None:
        events: list[str] = []
        updater, broadcasts = _updater(monkeypatch, events, rank=1)
        broadcasts.append([False])

        with pytest.raises(RuntimeError, match="rank 0 failed to pause"):
            updater.reconnect(_info([_Engine("pp2", 2, events)]))

        assert "join" not in events

    def test_a_failed_join_is_raised_even_when_a_resume_fails_too(self, monkeypatch) -> None:
        """An engine that died in the join also fails its resume; that error must not hide the join's."""
        events: list[str] = []
        engines = [_Engine("dead", 2, events, fail={"continue"}), _Engine("alive", 2, events)]
        updater, _ = _updater(monkeypatch, events, connect_error=ValueError("join failed"))

        with pytest.raises(ValueError, match="join failed"):
            updater.reconnect(_info(engines))

        assert {"continue:dead", "continue:alive"} <= set(events)

    def test_a_failed_resume_after_a_good_join_is_raised(self, monkeypatch) -> None:
        events: list[str] = []
        updater, _ = _updater(monkeypatch, events)

        with pytest.raises(RuntimeError, match="failed to continue"):
            updater.reconnect(_info([_Engine("pp2", 2, events, fail={"continue"})]))


@pytest.mark.parametrize("protocol", [UpdateWeightFromDistributed, UpdateWeightFromTensor])
def test_the_nccl_protocols_ask_for_the_pause(protocol) -> None:
    assert protocol.joins_engine_group


_BROADCAST_MODULE = "miles.backends.training_utils.weight_update.protocols.broadcast"
_TENSOR_MODULE = "miles.backends.training_utils.weight_update.protocols.cuda_ipc"


class _PausableEngine(_Engine):
    """Records whether it was paused when the old group was destroyed and when the new one was joined."""

    paused = False

    async def pause_generation(self, mode: str) -> None:
        await super().pause_generation(mode)
        self.paused = True

    async def continue_generation(self) -> None:
        await super().continue_generation()
        self.paused = False


def _real_protocol_updater(monkeypatch, events, protocol) -> WeightUpdater:
    updater, _ = _updater(monkeypatch, events)
    updater.protocol = protocol
    updater.args.sglang = make_sglang_config(speculative_algorithm=None)
    updater.args.update_weight_transfer_mode = "broadcast"
    updater._receiver_pools = ReceiverPools()
    updater.args.enable_mtp_training = False
    updater._registered_adapters = set()
    updater.parallel_state = SimpleNamespace(
        pp=SimpleNamespace(size=1, rank=0), tp=SimpleNamespace(rank=0), intra_dp_cp=SimpleNamespace(rank=0)
    )
    updater._hf_weight_iterator = SimpleNamespace(placement=WeightUpdatePlacement(gather_pp=True))
    # torch.distributed itself: the data-replica rank and the cuda_ipc engine split read it.
    monkeypatch.setattr(updater_module.dist, "get_world_size", lambda *args, **kwargs: 2)
    del updater.connect_rollout_engines  # the real WeightUpdater.connect_rollout_engines -> protocol.connect
    return updater


def _record_group_calls(monkeypatch, module: str, engines, calls: list[tuple[str, list[bool]]]) -> None:
    def disconnect(group_name, groups, rollout_engines) -> None:
        calls.append(("destroy", [engine.paused for engine in engines]))

    def connect(group_name, rollout_engines, engine_gpu_counts) -> object:
        calls.append(("join", [engine.paused for engine in engines]))
        return object()

    monkeypatch.setattr(f"{module}.disconnect_rollout_engines_from_distributed", disconnect)
    monkeypatch.setattr(f"{module}.connect_rollout_engines_from_distributed", connect)
    monkeypatch.setattr(f"{module}.create_rollout_cell_updaters", lambda *args: {})


class TestThroughTheProtocolConnect:
    """The real ``connect`` of each NCCL protocol runs inside the pause: the old group's destroy and the new
    group's init are both cross-stage controls on a PP engine."""

    def test_broadcast(self, monkeypatch) -> None:
        events: list[str] = []
        engines = [_PausableEngine("pp2", 2, events), _PausableEngine("pp1", 1, events)]
        protocol = UpdateWeightFromDistributed.__new__(UpdateWeightFromDistributed)
        protocol.args, protocol._model_update_groups = Namespace(), object()
        calls: list[tuple[str, list[bool]]] = []
        _record_group_calls(monkeypatch, _BROADCAST_MODULE, engines, calls)

        _real_protocol_updater(monkeypatch, events, protocol).reconnect(_info(engines))

        assert calls == [("destroy", [True, False]), ("join", [True, False])]
        assert not any(engine.paused for engine in engines)

    def test_cuda_ipc_remote_engines(self, monkeypatch) -> None:
        """Only the engines past the trainer's GPUs join over NCCL; a PP one among them is paused for it."""
        events: list[str] = []
        engines = [_PausableEngine("colocated", 1, events), _PausableEngine("remote-pp2", 2, events)]
        protocol = UpdateWeightFromTensor.__new__(UpdateWeightFromTensor)
        protocol.args = Namespace(
            colocate=True, train_backend="megatron", rollout_num_gpus_per_engine=2, actor_num_nodes=1,
            actor_num_gpus_per_node=2, check_weight_update_equal=False, offload_rollout=True,
            lora_sync_sends_base=True,
        )  # fmt: skip
        protocol._model_update_groups, protocol.rollout_engines = object(), None
        protocol._ipc_gather_group, protocol._ipc_gather_src = object(), 0
        calls: list[tuple[str, list[bool]]] = []
        _record_group_calls(monkeypatch, _TENSOR_MODULE, engines, calls)
        monkeypatch.setattr(f"{_TENSOR_MODULE}.lora_rollout_enabled", lambda args: False)
        info = _info(engines)
        info.engine_gpu_counts, info.engine_gpu_offsets = [2, 2], [0, 2]

        _real_protocol_updater(monkeypatch, events, protocol).reconnect(info)

        assert calls == [("destroy", [False, True]), ("join", [False, True])]
        assert protocol.distributed_rollout_engines == engines[1:]
        assert not any(engine.paused for engine in engines)
