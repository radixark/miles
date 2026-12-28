from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.fast.fixtures.sglang_config_fixtures import resolve_sglang_config, resolve_sglang_config_and_scaling
from tests.fast.ray.rollout.conftest import make_args, make_serving_registry

from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.backends.sglang_utils.sglang_config import _compute_megatron_num_gpus, _compute_rollout_offset
from miles.ray.rollout.cell_state import CellAddrInfo, StateServing
from miles.ray.rollout.rollout_server import RolloutServer, create_rollout_servers
from miles.ray.rollout.server_cell import ServerCell, ServerCellMetadata
from miles.utils.context_lock import ContextLock
from miles.utils.workers.worker_spec import HostAndPort, NamedHostAndPorts


class TestRolloutServerPureFunctions:
    def test_resolve_sglang_config_yaml_gpu_mismatch_asserts(self, tmp_path: Path) -> None:
        """A YAML fleet whose GPU total disagrees with the CLI allocation is rejected."""
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(
            "sglang:\n"
            "  - name: actor\n"
            "    server_groups:\n"
            "      - worker_type: regular\n"
            "        num_gpus: 4\n"
            "        num_gpus_per_engine: 1\n"
        )
        with pytest.raises(AssertionError, match="total GPUs"):
            resolve_sglang_config(make_args(sglang_config=str(cfg_path), rollout_num_gpus=8))

    def test_eval_fleet_inherits_rollout_engine_settings(self):
        """The eval model carries only what makes it an eval fleet; the rest is inherited."""
        args = make_args(eval_num_gpus=2, eval_num_gpus_per_engine=2)
        config, scaling = resolve_sglang_config_and_scaling(args)

        [eval_model] = [m for m in config.models if m.name == "eval"]
        assert eval_model.update_weights is False
        [group] = eval_model.server_groups
        [group_scaling] = scaling.groups["eval"]
        assert (group_scaling.num_gpus, group.num_gpus_per_engine) == (2, 2)
        # Eval samples never feed training, so the replay side-channels are forced off.
        assert group.overrides["enable_return_routed_experts"] is False
        assert group.overrides["enable_return_indexer_topk"] is False
        assert group.overrides["enable_routed_experts_forcing"] is False

        # The fleet boots on --hf-checkpoint; every eval overwrites those weights anyway.
        assert group.model_path == args.hf_checkpoint

    def test_tp_coupled_sizes_are_not_inherited_across_a_different_eval_tp(self):
        """Inheriting these across a different eval tp gives an engine that will not boot."""
        args = make_args(rollout_num_gpus_per_engine=8, eval_num_gpus=1, eval_num_gpus_per_engine=1)
        [group] = [m for m in resolve_sglang_config(args).models if m.name == "eval"][0].server_groups

        assert {k: group.overrides[k] for k in ("dp_size", "pp_size", "ep_size", "attn_cp_size")} == dict.fromkeys(
            ("dp_size", "pp_size", "ep_size", "attn_cp_size"), 1
        )

    def test_tp_coupled_sizes_are_inherited_when_the_tp_matches(self):
        args = make_args(rollout_num_gpus_per_engine=2, eval_num_gpus=2, eval_num_gpus_per_engine=2)
        [group] = [m for m in resolve_sglang_config(args).models if m.name == "eval"][0].server_groups

        assert "ep_size" not in group.overrides  # left to the shared --sglang-* fill-in

    def test_eval_sglang_overrides_win_over_the_tp_coupled_defaults(self):
        args = make_args(
            rollout_num_gpus_per_engine=8,
            eval_num_gpus=2,
            eval_num_gpus_per_engine=2,
            eval_sglang_ep_size=2,
        )
        [group] = [m for m in resolve_sglang_config(args).models if m.name == "eval"][0].server_groups

        assert group.overrides["ep_size"] == 2

    def test_eval_sglang_overrides_reach_the_eval_group_only(self):
        args = make_args(eval_num_gpus=2, eval_sglang_mem_fraction_static=0.95)
        config = resolve_sglang_config(args)

        by_name = {m.name: m for m in config.models}
        assert by_name["eval"].server_groups[0].overrides["mem_fraction_static"] == 0.95
        assert "mem_fraction_static" not in by_name["default"].server_groups[0].overrides

    def test_debug_train_only_builds_only_the_eval_model(self):
        args = make_args(debug_train_only=True, eval_num_gpus=8, eval_num_gpus_per_engine=1)

        config, scaling = resolve_sglang_config_and_scaling(args)

        assert [model.name for model in config.models] == ["eval"]
        assert sum(group.num_gpus for groups in scaling.groups.values() for group in groups) == 8

    def test_debug_train_only_without_eval_fleet_builds_no_model(self):
        args = make_args(debug_train_only=True, eval_num_gpus=0)

        assert resolve_sglang_config(args).models == []

    def test_yaml_eval_model_is_filled_from_cli_without_clobbering(self, tmp_path):
        """Anything the YAML leaves unset falls through to the eval CLI args."""
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(
            "sglang:\n"
            "  - name: default\n"
            "    server_groups:\n"
            "      - worker_type: regular\n"
            "        num_gpus: 8\n"
            "        num_gpus_per_engine: 1\n"
            "  - name: eval\n"
            "    server_groups:\n"
            "      - worker_type: regular\n"
            "        num_gpus: 2\n"
        )
        args = make_args(
            sglang_config=str(cfg_path),
            rollout_num_gpus=8,
            eval_num_gpus=2,
            eval_num_gpus_per_engine=2,
            eval_sglang_mem_fraction_static=0.95,
        )
        config = resolve_sglang_config(args)

        [eval_model] = [m for m in config.models if m.name == "eval"]
        # Auto-inference would give True here and put the fleet in the broadcast group.
        assert eval_model.update_weights is False
        [group] = eval_model.server_groups
        assert group.num_gpus_per_engine == 2
        assert group.overrides["mem_fraction_static"] == 0.95

    def test_yaml_group_overrides_win_over_eval_cli(self, tmp_path):
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(
            "sglang:\n"
            "  - name: default\n"
            "    server_groups:\n"
            "      - worker_type: regular\n"
            "        num_gpus: 8\n"
            "  - name: eval\n"
            "    server_groups:\n"
            "      - worker_type: regular\n"
            "        num_gpus: 2\n"
            "        num_gpus_per_engine: 1\n"
            "        overrides:\n"
            "          mem_fraction_static: 0.5\n"
        )
        args = make_args(
            sglang_config=str(cfg_path), rollout_num_gpus=8, eval_num_gpus=2, eval_sglang_mem_fraction_static=0.95
        )
        config = resolve_sglang_config(args)

        [eval_model] = [m for m in config.models if m.name == "eval"]
        assert eval_model.server_groups[0].overrides["mem_fraction_static"] == 0.5

    def test_compute_rollout_offset_colocate_returns_zero(self):
        args = make_args(
            colocate=True,
            debug_train_only=False,
            debug_rollout_only=False,
            actor_num_nodes=1,
            actor_num_gpus_per_node=8,
            use_critic=False,
        )
        assert _compute_rollout_offset(args) == 0

    def test_compute_rollout_offset_refuses_the_removed_critic_train_only_field(self):
        args = make_args(colocate=False, debug_train_only=False, debug_rollout_only=False)
        args.critic_train_only = True
        with pytest.raises(AssertionError, match="critic_train_only is not supported"):
            _compute_rollout_offset(args)

    def test_compute_rollout_offset_shared_actor_critic(self):
        args = make_args(
            colocate=False,
            debug_train_only=False,
            debug_rollout_only=False,
            use_critic=True,
            actor_num_nodes=1,
            actor_num_gpus_per_node=8,
            critic_num_nodes=1,
            critic_num_gpus_per_node=4,
        )
        assert _compute_rollout_offset(args) == 8

    def test_compute_megatron_num_gpus_for_actor_only(self):
        args = make_args(
            actor_num_nodes=2,
            actor_num_gpus_per_node=8,
            use_critic=False,
            debug_rollout_only=False,
        )
        assert _compute_megatron_num_gpus(args) == 16

    def test_compute_megatron_num_gpus_with_shared_critic(self):
        args = make_args(
            actor_num_nodes=1,
            actor_num_gpus_per_node=8,
            use_critic=True,
            critic_num_nodes=1,
            critic_num_gpus_per_node=4,
            debug_rollout_only=False,
        )
        assert _compute_megatron_num_gpus(args) == 8

    def test_compute_megatron_num_gpus_zero_when_debug_rollout_only(self):
        args = make_args(debug_rollout_only=True)
        assert _compute_megatron_num_gpus(args) == 0


class TestCreateRolloutServersWiring:
    _CONFIG_YAML = (
        "sglang:\n"
        "  - name: actor\n"
        "    server_groups:\n"
        "      - worker_type: regular\n"
        "        num_gpus: 8\n"
        "        num_gpus_per_engine: 4\n"
        "  - name: ref\n"
        "    model_path: /fake/ref-model\n"
        "    update_weights: false\n"
        "    server_groups:\n"
        "      - worker_type: regular\n"
        "        num_gpus: 4\n"
        "        num_gpus_per_engine: 4\n"
    )

    @pytest.mark.asyncio
    async def test_create_rollout_servers_wires_each_model_and_router_completely(self, tmp_path):
        """Every model gets its own router and its own activeness tracker, and the injected lock and update_weights survive."""

        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(self._CONFIG_YAML)
        args = make_args(sglang_config=str(cfg_path), rollout_num_gpus=12, debug_rollout_only=True)
        lock = ContextLock("InferenceControllerUnderTest")
        router_addrs = {
            name: HostAndPort(host=f"10.0.0.{model_idx + 1}", port=20000 + model_idx)
            for model_idx, name in enumerate(("actor", "ref"))
        }

        servers = await create_rollout_servers(
            args,
            context_lock=lock,
            engine_provider=_StubProvider(),
            router_addrs=router_addrs,
        )

        assert {name: (srv.router_ip, srv.router_port) for name, srv in servers.items()} == {
            "actor": ("10.0.0.1", 20000),
            "ref": ("10.0.0.2", 20001),
        }
        assert [srv.model_name for srv in servers.values()] == ["actor", "ref"]
        assert (servers["actor"].update_weights, servers["ref"].update_weights) == (True, False)
        for srv in servers.values():
            assert srv.context_lock is lock
        servers["actor"].health_checker_activeness.bump_active(False)
        assert not servers["actor"].health_checker_activeness.get().active
        assert servers["ref"].health_checker_activeness.get().active


class TestEngineListOrdering:
    def _server_with_cells(self, num_cells: int) -> RolloutServer:
        cells = {}
        for index in sorted(range(num_cells), key=lambda i: f"inference-engine-0-0-{i}"):
            meta = SimpleNamespace(
                cell_id=f"inference-engine-0-0-{index}",
                num_gpus_per_engine=index + 1,
                gpu_offset=index,
                worker_type=WorkerType.PREFILL if index < 4 else WorkerType.DECODE,
            )
            cells[f"inference-engine-0-0-{index}"] = SimpleNamespace(
                meta=meta, api_client=f"client-{index}", is_errored=False
            )
        return RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells=cells,
            args=SimpleNamespace(),
            context_lock=_make_lock(),
            engine_provider=_StubProvider(),
        )

    @pytest.mark.asyncio
    async def test_engine_lists_are_ordered_by_gpu_offset_not_insertion(self):
        """With 12 cells inserted in string-sorted id order every derived list comes out offset-ordered."""
        srv = self._server_with_cells(12)
        async with srv.context_lock:
            assert srv.engine_gpu_offsets == list(range(12))
            assert srv.api_clients == [f"client-{i}" for i in range(12)]
            assert srv.engine_gpu_counts == [i + 1 for i in range(12)]
            assert srv.engine_cell_ids == [f"inference-engine-0-0-{i}" for i in range(12)]
            assert srv.engine_worker_types == [WorkerType.PREFILL] * 4 + [WorkerType.DECODE] * 8


class TestPublishGroups:
    @staticmethod
    async def _groups(worker_types: str, errored: str = "") -> list[frozenset[str]]:
        """One cell per letter: p(refill), d(ecode) or r(egular), named by its position."""
        type_of = {"p": WorkerType.PREFILL, "d": WorkerType.DECODE, "r": WorkerType.REGULAR}
        cells = {
            str(i): SimpleNamespace(
                meta=SimpleNamespace(cell_id=str(i), worker_type=type_of[letter], gpu_offset=i),
                is_errored=str(i) in errored,
            )
            for i, letter in enumerate(worker_types)
        }
        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells=cells,
            args=SimpleNamespace(),
            context_lock=_make_lock(),
            engine_provider=_StubProvider(),
        )
        async with srv.context_lock:
            return srv.publish_groups

    @pytest.mark.parametrize(
        ("worker_types", "groups"),
        [
            ("ppd", [{"0", "1"}, {"2"}]),
            ("dp", [{"1"}, {"0"}]),
            ("rr", [{"0", "1"}]),
            ("pp", [{"0", "1"}]),
            ("d", [{"0"}]),
            ("", []),
        ],
    )
    async def test_prefill_and_decode_are_separate_groups_only_when_both_exist(self, worker_types, groups):
        assert await self._groups(worker_types) == [frozenset(group) for group in groups]

    async def test_an_errored_cell_cannot_stand_for_its_group(self):
        assert await self._groups("ppd", errored="0") == [frozenset({"1"}), frozenset({"2"})]


class TestAddCellRollback:
    def _make_meta(
        self, *, needs_offload: bool = False, cell_id: str = "inference-engine-0-0-0"
    ) -> ServerCellMetadata:
        return ServerCellMetadata(
            model_id="default",
            worker_type="regular",
            cell_id=cell_id,
            num_gpus_per_engine=1,
            gpu_offset=0,
            sglang_api_key=None,
            worker_name=f"{cell_id}-0",
            needs_offload=needs_offload,
            update_weights=True,
            health_check_timeout_seconds=20,
            workers_hash="pseudo-hash-0",
        )

    @pytest.mark.asyncio
    async def test_disposing_the_server_removes_every_cell_it_tracks(self, monkeypatch):
        """Controller teardown must reach each cell so its health checker task stops with it."""
        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=make_args(colocate=True, ft_components=[]),
            context_lock=_make_lock(),
            engine_provider=_StubProvider(),
        )
        monkeypatch.setattr(ServerCell, "init", _noop_async)

        async with srv.context_lock:
            await srv.add_cell(self._make_meta())
            await srv.dispose()

        assert srv.all_server_cells == {}

    @pytest.mark.asyncio
    async def test_a_failed_add_drops_the_cell_after_disposing_it(self, monkeypatch):
        """A cell kept after a failed init still matches its own observation, so no later sweep ever retries it."""
        disposed: list[ServerCell] = []

        async def _record_dispose(cell: ServerCell) -> None:
            disposed.append(cell)

        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=make_args(colocate=False, ft_components=[]),
            context_lock=_make_lock(),
            engine_provider=_StubProvider(),
        )
        monkeypatch.setattr(ServerCell, "init", _raise_async)
        monkeypatch.setattr(ServerCell, "dispose", _record_dispose)

        async with srv.context_lock:
            with pytest.raises(RuntimeError, match="injected init failure"):
                await srv.add_cell(self._make_meta())

            assert srv.all_server_cells == {}
            assert len(disposed) == 1

    @pytest.mark.asyncio
    async def test_a_failed_add_really_disposes_the_dropped_cell(self, monkeypatch):
        """Forgetting the entry without disposing it leaves the cell's health checker task running for ever."""
        built: list[ServerCell] = []

        async def _record_then_raise(cell: ServerCell) -> None:
            built.append(cell)
            raise RuntimeError("injected init failure")

        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=make_args(colocate=False, ft_components=["rollout"]),
            context_lock=_make_lock(),
            engine_provider=_StubProvider(),
        )
        monkeypatch.setattr(ServerCell, "init", _record_then_raise)

        async with srv.context_lock:
            with pytest.raises(RuntimeError, match="injected init failure"):
                await srv.add_cell(self._make_meta())

        [cell] = built
        assert cell.cell_status().phase == "Suspended"
        cell.__del__()

    @pytest.mark.asyncio
    async def test_a_failed_add_leaves_the_cells_already_tracked_alone(self, monkeypatch):
        """Only the cell that failed may be dropped, or a single bad engine unmanages the healthy ones too."""
        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=make_args(colocate=False, ft_components=[]),
            context_lock=_make_lock(),
            engine_provider=_StubProvider(),
        )
        monkeypatch.setattr(ServerCell, "init", _noop_async)

        async with srv.context_lock:
            await srv.add_cell(self._make_meta())
            monkeypatch.setattr(ServerCell, "init", _raise_async)

            with pytest.raises(RuntimeError, match="injected init failure"):
                await srv.add_cell(self._make_meta(cell_id="inference-engine-0-0-1"))

            assert list(srv.all_server_cells) == ["inference-engine-0-0-0"]
            await srv.dispose()

    @pytest.mark.asyncio
    async def test_a_cell_whose_dispose_also_fails_is_still_dropped(self, monkeypatch):
        """Disposing before forgetting would re-strand the cell in the map whenever teardown itself errors."""
        real_dispose = ServerCell.dispose

        async def _dispose_then_fail(cell: ServerCell) -> None:
            await real_dispose(cell)
            raise RuntimeError("injected dispose failure")

        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=make_args(colocate=False, ft_components=[]),
            context_lock=_make_lock(),
            engine_provider=_StubProvider(),
        )
        monkeypatch.setattr(ServerCell, "init", _raise_async)
        monkeypatch.setattr(ServerCell, "dispose", _dispose_then_fail)

        async with srv.context_lock:
            with pytest.raises(RuntimeError, match="injected dispose failure"):
                await srv.add_cell(self._make_meta())

            assert srv.all_server_cells == {}

    @pytest.mark.asyncio
    async def test_a_dropped_cell_id_can_be_added_again(self, monkeypatch):
        """Retrying is the whole point: the next observation of the same cell must be able to build it again."""
        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=make_args(colocate=False, ft_components=[]),
            context_lock=_make_lock(),
            engine_provider=_StubProvider(),
        )
        monkeypatch.setattr(ServerCell, "init", _raise_async)
        monkeypatch.setattr(ServerCell, "dispose", _noop_async)

        async with srv.context_lock:
            with pytest.raises(RuntimeError, match="injected init failure"):
                await srv.add_cell(self._make_meta())

            monkeypatch.setattr(ServerCell, "init", _noop_async)
            await srv.add_cell(self._make_meta())

            assert list(srv.all_server_cells) == ["inference-engine-0-0-0"]
            await srv.dispose()

    @pytest.mark.asyncio
    async def test_a_successful_add_commits_the_cell(self, monkeypatch):
        """After the failure is gone the same cell id can be added normally."""
        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=make_args(colocate=False, ft_components=[]),
            context_lock=_make_lock(),
            engine_provider=_StubProvider(),
        )
        monkeypatch.setattr(ServerCell, "init", _noop_async)

        async with srv.context_lock:
            await srv.add_cell(self._make_meta())

            assert list(srv.all_server_cells) == ["inference-engine-0-0-0"]
            await srv.dispose()


class TestDuplicateCellId:
    @pytest.mark.asyncio
    async def test_adding_a_duplicate_cell_id_preserves_the_original_cell(self, monkeypatch):
        """Overwriting the entry would drop the first cell's health checker task and router registration on the floor."""
        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=make_args(colocate=True, ft_components=[]),
            context_lock=_make_lock(),
            engine_provider=_StubProvider(),
        )
        monkeypatch.setattr(ServerCell, "init", _noop_async)

        async with srv.context_lock:
            await srv.add_cell(TestAddCellRollback()._make_meta())
            original = srv.all_server_cells["inference-engine-0-0-0"]

            with pytest.raises(AssertionError):
                await srv.add_cell(TestAddCellRollback()._make_meta())

            assert srv.all_server_cells["inference-engine-0-0-0"] is original
            await srv.dispose()


class TestRemoveCellDisposal:
    @pytest.mark.asyncio
    async def test_remove_cell_disposes_it_before_forgetting_it(self, monkeypatch):
        """A forgotten-but-undisposed cell keeps its router registration and health checker task alive forever."""
        dispose_started = asyncio.Event()
        allow_dispose = asyncio.Event()
        real_dispose = ServerCell.dispose

        async def _blocking_dispose(cell: ServerCell) -> None:
            dispose_started.set()
            await allow_dispose.wait()
            await real_dispose(cell)

        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=make_args(colocate=True, ft_components=[]),
            context_lock=_make_lock(),
            engine_provider=_StubProvider(),
        )
        monkeypatch.setattr(ServerCell, "init", _noop_async)
        monkeypatch.setattr(ServerCell, "dispose", _blocking_dispose)

        async with srv.context_lock:
            await srv.add_cell(TestAddCellRollback()._make_meta())
            remove_task = asyncio.create_task(srv.remove_cell("inference-engine-0-0-0"))
            await asyncio.wait_for(dispose_started.wait(), timeout=1)

            assert list(srv.all_server_cells) == ["inference-engine-0-0-0"]
            assert not remove_task.done()

            allow_dispose.set()
            await asyncio.wait_for(remove_task, timeout=1)

        assert srv.all_server_cells == {}


class TestAddCellInitTiming:
    @pytest.mark.asyncio
    async def test_a_disaggregated_cell_is_initialized_as_soon_as_it_appears(self, monkeypatch):
        """Nothing competes for its gpus, so waiting would only delay it becoming servable."""
        initialized: list[str] = []

        async def _record(self) -> None:
            initialized.append(self.meta.cell_id)

        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=make_args(colocate=False, ft_components=[]),
            context_lock=_make_lock(),
            engine_provider=_StubProvider(),
        )
        monkeypatch.setattr(ServerCell, "init", _record)

        async with srv.context_lock:
            await srv.add_cell(TestAddCellRollback()._make_meta())
            await srv.dispose()

        assert initialized == ["inference-engine-0-0-0"]

    @pytest.mark.asyncio
    async def test_a_colocated_cell_is_only_tracked_until_the_weight_update_window(self, monkeypatch):
        """Its engine may not claim gpu memory while the trainer still holds it."""
        initialized: list[str] = []

        async def _record(self) -> None:
            initialized.append(self.meta.cell_id)

        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=make_args(colocate=True, ft_components=[]),
            context_lock=_make_lock(),
            engine_provider=_StubProvider(),
        )
        monkeypatch.setattr(ServerCell, "init", _record)

        async with srv.context_lock:
            await srv.add_cell(TestAddCellRollback()._make_meta(needs_offload=True))

            assert initialized == []
            assert list(srv.all_server_cells) == ["inference-engine-0-0-0"]
            await srv.dispose()

    @pytest.mark.asyncio
    async def test_a_non_offloaded_cell_is_initialized_immediately_even_under_colocate(self, monkeypatch):
        """A dedicated eval cell does not share GPUs with the trainer, so it must not wait for the first weight update."""
        initialized: list[str] = []

        async def _record(self) -> None:
            initialized.append(self.meta.cell_id)

        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=make_args(colocate=True, ft_components=[]),
            context_lock=_make_lock(),
            engine_provider=_StubProvider(),
        )
        monkeypatch.setattr(ServerCell, "init", _record)
        meta_builder = TestAddCellRollback()

        async with srv.context_lock:
            await srv.add_cell(meta_builder._make_meta(needs_offload=True))

            assert initialized == []

            await srv.add_cell(meta_builder._make_meta(needs_offload=False, cell_id="eval-engine-0-0-0"))

            assert initialized == ["eval-engine-0-0-0"]
            await srv.dispose()


class TestDeferredInitMatchesTheStartupBarrier:
    @pytest.mark.parametrize(
        ("colocate", "needs_offload", "deferred"),
        [(False, False, False), (False, True, False), (True, False, False), (True, True, True)],
        ids=["disaggregated_plain", "disaggregated_offloaded", "colocated_eval", "colocated_shared"],
    )
    @pytest.mark.asyncio
    async def test_only_a_cell_sharing_the_trainer_gpus_is_deferred_and_counted_before_it_is_up(
        self, monkeypatch, colocate: bool, needs_offload: bool, deferred: bool
    ):
        """Whichever cells skip startup init are exactly the ones the barrier may pass without an address."""
        initialized: list[str] = []

        async def _record(self) -> None:
            initialized.append(self.meta.cell_id)

        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=make_args(colocate=colocate, ft_components=[]),
            context_lock=_make_lock(),
            engine_provider=_StubProvider(),
        )
        monkeypatch.setattr(ServerCell, "init", _record)

        async with srv.context_lock:
            await srv.add_cell(TestAddCellRollback()._make_meta(needs_offload=needs_offload))

            assert (initialized == []) is deferred
            assert srv._count_startable_cells() == (1 if deferred else 0)
            await srv.dispose()


async def _make_serving_server(monkeypatch, *, num_cells: int) -> RolloutServer:
    """A server whose cells are all registered and serving, without dialling anything."""
    router = _RecordingRouterApiClient()

    srv = RolloutServer(
        serving_registry=make_serving_registry(router),
        all_server_cells={},
        args=make_args(colocate=True, ft_components=[], router="sglang"),
        context_lock=_make_lock(),
        engine_provider=_StubProvider(),
    )
    async with srv.context_lock:
        for cell_index in range(num_cells):
            await srv.add_cell(
                ServerCellMetadata(
                    model_id="default",
                    worker_type="regular",
                    cell_id=f"default-{cell_index}",
                    num_gpus_per_engine=1,
                    gpu_offset=cell_index,
                    sglang_api_key=None,
                    worker_name=f"default-{cell_index}-0",
                    needs_offload=True,
                    update_weights=True,
                    health_check_timeout_seconds=20,
                    workers_hash=f"pseudo-hash-{cell_index}",
                )
            )
            cell = srv.all_server_cells[f"default-{cell_index}"]
            addr_info = CellAddrInfo(
                server_url=f"http://10.0.0.{cell_index + 1}:3000{cell_index}", bootstrap_port=None, gate_url=None
            )
            await cell._register_with_router(addr_info=addr_info)
            cell._state = StateServing(addr_info=addr_info)
    return srv


class _RecordingRouterApiClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def add_worker(self, **kwargs) -> None:
        self.calls.append(("add_worker", kwargs))

    async def remove_worker(self, **kwargs) -> None:
        self.calls.append(("remove_worker", kwargs))


class _StubProvider:
    async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
        raise AssertionError(f"cell startup is patched out in this module ({worker_name=})")

    def expected_num_cells(self, *, group_id: str) -> int | None:
        return None


def _make_lock() -> ContextLock:
    return ContextLock("InferenceController")


async def _raise_async(self):
    raise RuntimeError("injected init failure")


async def _noop_async(self):
    return None


def _fake_cell(*, cell_id: str, gpu_offset: int, errored: bool = False, serving: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        meta=SimpleNamespace(cell_id=cell_id, gpu_offset=gpu_offset, num_gpus_per_engine=gpu_offset + 1),
        api_client=f"client-{cell_id}",
        is_errored=errored,
        is_pending_weights_or_serving=serving and not errored,
    )


def _server_of(cells: dict[str, SimpleNamespace]) -> RolloutServer:
    return RolloutServer(
        serving_registry=make_serving_registry(),
        all_server_cells=cells,
        args=SimpleNamespace(colocate=False),
        context_lock=_make_lock(),
        engine_provider=_StubProvider(),
    )


class TestErroredCellsLeaveTheEngineLists:
    def _server(self) -> RolloutServer:
        return _server_of(
            {
                "engine-0": _fake_cell(cell_id="engine-0", gpu_offset=0),
                "engine-1": _fake_cell(cell_id="engine-1", gpu_offset=1, errored=True),
                "engine-2": _fake_cell(cell_id="engine-2", gpu_offset=2),
            }
        )

    @pytest.mark.asyncio
    async def test_the_normal_view_drops_the_errored_cell_the_full_dict_still_holds(self):
        """Reconcile still has to see the errored cell to replace it, so only the filtered view may lose it."""
        srv = self._server()

        async with srv.context_lock:
            assert sorted(srv.normal_server_cells) == ["engine-0", "engine-2"]
        assert sorted(srv.all_server_cells) == ["engine-0", "engine-1", "engine-2"]

    @pytest.mark.asyncio
    async def test_every_derived_engine_list_skips_the_errored_cell(self):
        """The trainer indexes these lists in parallel, so a cell left in one of them receives weights again."""
        srv = self._server()

        async with srv.context_lock:
            assert srv.engine_cell_ids == ["engine-0", "engine-2"]
            assert srv.api_clients == ["client-engine-0", "client-engine-2"]
            assert srv.engine_gpu_offsets == [0, 2]
            assert srv.engine_gpu_counts == [1, 3]

    @pytest.mark.asyncio
    async def test_an_errored_cell_is_no_longer_addressed_by_the_fan_out_calls(self):
        """Offload, abort and the weight checker would each dial an engine that is on its way out."""
        srv = self._server()

        async with srv.context_lock:
            assert [cell.meta.cell_id for cell in srv._addressable_cells()] == ["engine-0", "engine-2"]

    @pytest.mark.asyncio
    async def test_a_server_whose_cells_all_errored_offers_no_engine_at_all(self):
        """Handing back a stale list would start a weight update against engines nobody may address."""
        srv = _server_of({"engine-0": _fake_cell(cell_id="engine-0", gpu_offset=0, errored=True)})

        async with srv.context_lock:
            assert srv.normal_server_cells == {}
            assert srv.engine_cell_ids == []


class TestServerCellViewLocking:
    @pytest.mark.asyncio
    async def test_the_filtered_view_is_refused_without_the_context_lock(self):
        """It is read while the engine lists are built, which only makes sense inside the update window."""
        srv = _server_of({"engine-0": _fake_cell(cell_id="engine-0", gpu_offset=0)})

        with pytest.raises(AssertionError, match="context lock"):
            _ = srv.normal_server_cells

    @pytest.mark.asyncio
    async def test_the_full_dict_is_readable_without_the_context_lock(self):
        """The startup barrier and the status endpoint both read it before anyone owns the lock."""
        cells = {"engine-0": _fake_cell(cell_id="engine-0", gpu_offset=0)}
        srv = _server_of(cells)

        assert srv.all_server_cells == cells
