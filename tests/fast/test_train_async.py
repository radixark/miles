import asyncio
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest
import train_async as train_async_driver
from tests.fast.fixtures.args_fixtures import parser_defaults, resolve_parse_boundary_configs
from tests.fast.fixtures.driver_fakes import (
    FakeInferenceController,
    FakeObjectStore,
    FakeRemoteMethod,
    FakeRolloutExecutor,
    FakeTrainingModel,
    FakeWorkerManager,
)

from miles.backends.megatron_utils.megatron_config import MegatronTrainerConfig
from miles.backends.training_utils.types import TrainStepOutcome, TrainStepOutput
from miles.ray import placement_group as placement_group_mod
from miles.ray import wiring
from miles.utils import object_store
from miles.utils.async_utils import with_disposer
from miles.utils.data import RolloutDataPack
from miles.utils.orchestration_utils import ArgvOrchestratorStartupInfo
from miles.utils.workers import ray_worker_manager


def _make_args(**overrides: Any) -> SimpleNamespace:
    args = SimpleNamespace(
        **parser_defaults(),
    )
    defaults: dict[str, Any] = dict(
        api_server_host="127.0.0.1",
        api_server_port=None,
        check_weight_update_allow_quant_error=False,
        check_weight_update_equal=False,
        check_weight_update_selector=None,
        check_weight_update_skip_list=None,
        colocate=False,
        debug_exit_after_rollout=None,
        eval_hf_dir=None,
        eval_interval=None,
        eval_max_in_flight=2,
        eval_overflow_policy="skip",
        eval_uses_snapshots=True,
        check_weight_update_replay_dir=None,
        fully_async=False,
        ft_components=[],
        hf_checkpoint=None,
        keep_old_actor=False,
        num_critic_only_steps=0,
        num_rollout=0,
        offload_train=False,
        save_hf=None,
        save=None,
        save_interval=None,
        keep_recent_checkpoints=None,
        save_trigger_sentinel=None,
        custom_checkpointer_path=None,
        skip_eval_before_train=False,
        start_rollout_id=0,
        update_weights_interval=1,
        use_critic=False,
        use_rollout_logprobs=False,
        use_tis=False,
    )
    for key, value in {**defaults, **overrides}.items():
        setattr(args, key, value)
    return resolve_parse_boundary_configs(args)


def _startup_info(args: SimpleNamespace) -> ArgvOrchestratorStartupInfo:
    return ArgvOrchestratorStartupInfo(args=args, all_args=args)


def _install_driver_fakes(
    monkeypatch: pytest.MonkeyPatch, args: SimpleNamespace, events: list[str]
) -> SimpleNamespace:
    components = SimpleNamespace(
        inference_controller=FakeInferenceController(events),
        rollout_executor=FakeRolloutExecutor(events),
        actor_model=FakeTrainingModel(events, "actor"),
        critic_model=FakeTrainingModel(events, "critic") if args.use_critic else None,
        api_server_calls=[],
        cell_operations=object(),
    )
    capability = SimpleNamespace(cell_operations=lambda: components.cell_operations)

    handles = {"actor": components.actor_model}
    if args.use_critic:
        handles["critic"] = components.critic_model

    def create_trainer_handles(
        _args: SimpleNamespace, *, trainer_configs: list[MegatronTrainerConfig], capability: Any
    ) -> dict[str, FakeTrainingModel]:
        assert [config.trainer_id for config in trainer_configs] == list(handles)
        return handles

    async def create_components(
        _args: SimpleNamespace, *, capability: Any, trainer_handles: dict[str, FakeTrainingModel], disposer: Any
    ) -> tuple[Any, Any, Any]:
        assert trainer_handles is handles
        assert handles["actor"] is components.actor_model
        if args.use_critic:
            assert handles["critic"] is components.critic_model
        disposer.add(components.inference_controller, components.rollout_executor)
        disposer.add(components.critic_model, components.actor_model)
        rollout = (components.inference_controller, components.rollout_executor, 4)
        return rollout, components.actor_model, components.critic_model

    async def update_weights(
        _args: Any,
        _model: Any,
        _executor: Any,
        _inference_controller: Any,
        *,
        rollout_id: int | None = None,
        export_dir: str | None = None,
    ) -> None:
        events.append(f"update_weights:{rollout_id}" + ("+export" if export_dir is not None else ""))

    monkeypatch.setattr(train_async_driver, "init_orchestration_script", lambda _startup_info, *, disposer: capability)
    monkeypatch.setattr(train_async_driver, "create_trainer_handles", create_trainer_handles)
    monkeypatch.setattr(train_async_driver, "create_components", create_components)
    monkeypatch.setattr(train_async_driver, "maybe_start_mini_ft_controller", lambda _args: None)
    monkeypatch.setattr(train_async_driver, "update_weights", update_weights)
    monkeypatch.setattr(train_async_driver, "remove_rollout_data_refs", lambda *_args, **_kwargs: None)
    # the driver reaches the server through maybe_start_api_server, whose gate the tests exercise
    monkeypatch.setattr(
        placement_group_mod, "start_api_server", lambda **kwargs: components.api_server_calls.append(kwargs)
    )
    return components


class TestApiServer:
    async def test_api_server_receives_the_refactored_driver_handles(self, monkeypatch: pytest.MonkeyPatch):
        """The API server acts on the live actor and inference controller, so it must be handed those objects."""
        events: list[str] = []
        args = _make_args(api_server_port=8123, ft_components=["rollout"])
        components = _install_driver_fakes(monkeypatch, args, events)

        await with_disposer(train_async_driver.train, _startup_info(args))

        (call,) = components.api_server_calls
        assert list(call["trainer_models"]) == ["actor"]
        assert call["trainer_models"]["actor"] is components.actor_model
        assert call["inference_controller"] is components.inference_controller
        assert call["cell_operations"] is components.cell_operations
        assert call["port"] == 8123
        assert call["ft_components"] == ["rollout"]

    async def test_no_api_server_without_a_port(self, monkeypatch: pytest.MonkeyPatch):
        """An unrequested API server would expose a control plane the operator never asked for."""
        events: list[str] = []
        args = _make_args(api_server_port=None)
        components = _install_driver_fakes(monkeypatch, args, events)

        await with_disposer(train_async_driver.train, _startup_info(args))

        assert components.api_server_calls == []


class TestWeightEqualityCheck:
    async def test_weight_equality_check_is_routed_to_the_inference_controller(self, monkeypatch: pytest.MonkeyPatch):
        """--check-weight-update-equal must reach the inference controller with every comparison option intact."""
        events: list[str] = []
        args = _make_args(
            check_weight_update_equal=True,
            check_weight_update_allow_quant_error=True,
            check_weight_update_selector="layers.0",
            check_weight_update_skip_list=["lm_head", "embed_tokens"],
        )
        components = _install_driver_fakes(monkeypatch, args, events)

        await with_disposer(train_async_driver.train, _startup_info(args))

        assert components.inference_controller.check_weights_calls == [
            dict(
                action="compare",
                allow_quant_error=True,
                selector="layers.0",
                skip_list=["lm_head", "embed_tokens"],
            )
        ]


class TestPipelinedGeneration:
    async def test_inflight_next_rollout_finishes_before_weight_publication(self, monkeypatch: pytest.MonkeyPatch):
        """Generation for the next rollout starts while this one trains, but must settle before new weights ship."""
        events: list[str] = []
        args = _make_args(num_rollout=2, update_weights_interval=1)
        components = _install_driver_fakes(monkeypatch, args, events)
        held_generation = asyncio.Event()
        components.rollout_executor.generation_gates[1] = held_generation

        driver = asyncio.create_task(with_disposer(train_async_driver.train, _startup_info(args)))
        await asyncio.wait_for(components.actor_model.train_started[0].wait(), timeout=10)

        assert "generate_start:1" in events
        assert "generate_done:1" not in events
        assert "update_weights:0" not in events

        held_generation.set()
        await asyncio.wait_for(driver, timeout=10)

        assert events.index("generate_start:1") < events.index("actor_train:0")
        assert events.index("generate_done:1") < events.index("update_weights:0")
        assert components.actor_model.trained == [0, 1]

    async def test_fully_async_next_drain_starts_after_weight_publication(self, monkeypatch: pytest.MonkeyPatch):
        """The persistent producer needs no lookahead drain that captures the previous weight version."""
        events: list[str] = []
        args = _make_args(fully_async=True, num_rollout=2, update_weights_interval=1)
        components = _install_driver_fakes(monkeypatch, args, events)

        await with_disposer(train_async_driver.train, _startup_info(args))

        assert events.index("actor_train:0") < events.index("update_weights:0")
        assert events.index("update_weights:0") < events.index("generate_start:1")
        assert "generate_start:2" not in events
        assert components.actor_model.trained == [0, 1]

    async def test_fully_async_keeps_lookahead_between_weight_updates(self, monkeypatch: pytest.MonkeyPatch):
        """A drain may still overlap training when that step cannot change the current weight version."""
        events: list[str] = []
        args = _make_args(fully_async=True, num_rollout=3, update_weights_interval=2)
        components = _install_driver_fakes(monkeypatch, args, events)

        await with_disposer(train_async_driver.train, _startup_info(args))

        assert events.index("generate_start:1") < events.index("actor_train:0")
        assert events.index("actor_train:1") < events.index("update_weights:1")
        assert events.index("update_weights:1") < events.index("generate_start:2")
        assert components.actor_model.trained == [0, 1, 2]


class TestCheckpointPublication:
    async def test_the_actor_is_saved_during_critic_only_steps(self, monkeypatch: pytest.MonkeyPatch, tmp_path):
        args = _make_args(
            save=str(tmp_path),
            num_rollout=2,
            save_interval=1,
            use_critic=True,
            keep_old_actor=True,
            num_critic_only_steps=1,
            critic_save=str(tmp_path / "critic"),
        )
        components = _install_driver_fakes(monkeypatch, args, [])
        monkeypatch.setattr(train_async_driver, "remove_train_output_refs", lambda _values: None)

        await with_disposer(train_async_driver.train, _startup_info(args))

        assert components.actor_model.saved == [0, 1]
        assert components.critic_model.saved == [0, 1]

    async def test_rollout_save_failure_does_not_publish_a_model_checkpoint(self, monkeypatch: pytest.MonkeyPatch):
        args = _make_args(num_rollout=1, save_interval=20)
        components = _install_driver_fakes(monkeypatch, args, [])

        async def fail_rollout_save(rollout_id, *, save_subdir):
            raise OSError("rollout state write failed")

        components.rollout_executor.save = fail_rollout_save

        with pytest.raises(OSError, match="rollout state write failed"):
            await with_disposer(train_async_driver.train, _startup_info(args))

        assert components.actor_model.saved == []

    @pytest.mark.parametrize("update_weights_interval", [1, 2])
    async def test_scheduled_save_defers_next_rollout_so_next_prepare_failure_keeps_checkpoint(
        self, monkeypatch: pytest.MonkeyPatch, update_weights_interval: int
    ):
        events: list[str] = []
        args = _make_args(num_rollout=2, save_interval=1, update_weights_interval=update_weights_interval)
        components = _install_driver_fakes(monkeypatch, args, events)
        orig_prepare = components.inference_controller.prepare_rollout

        async def fail_next_prepare(rollout_id: int) -> None:
            if rollout_id == 1:
                events.append("prepare_failed:1")
                raise RuntimeError("prepare_rollout failed")
            await orig_prepare(rollout_id)

        components.inference_controller.prepare_rollout = fail_next_prepare

        with pytest.raises(RuntimeError, match="prepare_rollout failed"):
            await with_disposer(train_async_driver.train, _startup_info(args))

        assert events.index("executor_save:0") < events.index("actor_save:0") < events.index("prepare_failed:1")
        assert "update_weights:0" not in events
        assert components.actor_model.saved == [0]

    async def test_scheduled_save_generates_deferred_next_rollout_before_weight_update(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        events: list[str] = []
        args = _make_args(num_rollout=2, save_interval=1, update_weights_interval=1)
        _install_driver_fakes(monkeypatch, args, events)

        await with_disposer(train_async_driver.train, _startup_info(args))

        assert (
            events.index("executor_save:0")
            < events.index("actor_save:0")
            < events.index("generate_start:1")
            < events.index("generate_done:1")
            < events.index("update_weights:0")
        )

    @pytest.mark.parametrize("update_weights_interval", [1, 2])
    async def test_external_save_settles_prefetched_rollout_without_losing_it(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path, update_weights_interval: int
    ):
        sentinel = tmp_path / "save.sentinel"
        events: list[str] = []
        args = _make_args(
            num_rollout=2,
            save_interval=None,
            save_trigger_sentinel=str(sentinel),
            update_weights_interval=update_weights_interval,
        )
        components = _install_driver_fakes(monkeypatch, args, events)
        packs = [RolloutDataPack(sample_indices=[0]), RolloutDataPack(sample_indices=[1])]
        components.rollout_executor.generation_packs = list(packs)
        held_generation = asyncio.Event()
        components.rollout_executor.generation_gates[1] = held_generation

        trained_packs: dict[int, Any] = {}
        orig_train = components.actor_model.train

        async def record_train(rollout_id: int, rollout_data: Any, external_data: Any = None) -> Any:
            trained_packs[rollout_id] = rollout_data
            if rollout_id == 0:
                sentinel.touch()
            return await orig_train(rollout_id, rollout_data, external_data=external_data)

        components.actor_model.train = record_train

        driver = asyncio.create_task(with_disposer(train_async_driver.train, _startup_info(args)))
        await asyncio.wait_for(components.actor_model.train_started[0].wait(), timeout=10)

        assert "generate_start:1" in events
        assert "generate_done:1" not in events
        assert "executor_save:0" not in events

        held_generation.set()
        await asyncio.wait_for(driver, timeout=10)

        assert events.index("generate_done:1") < events.index("executor_save:0") < events.index("actor_save:0")
        assert trained_packs == {0: packs[0], 1: packs[1]}


class TestCriticValuesHandoff:
    async def test_async_critic_outputs_reach_the_actor_and_are_released_after_training(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Pipelined critic value references stay live through the actor step that consumes them."""
        events: list[str] = []
        args = _make_args(num_rollout=1, use_critic=True, keep_old_actor=True)
        components = _install_driver_fakes(monkeypatch, args, events)
        store = FakeObjectStore()
        monkeypatch.setattr(object_store, "_INSTANCE", store)
        ref = store.put("critic-values")
        values = [TrainStepOutput(outcome=TrainStepOutcome.NORMAL, values=ref)]
        components.critic_model.train_outputs[0] = values

        def consume_critic_values(external_data: list[TrainStepOutput]) -> None:
            assert external_data is values
            assert store.get(external_data[0].values).value == "critic-values"

        components.actor_model.consume_external_data = consume_critic_values

        await with_disposer(train_async_driver.train, _startup_info(args))

        assert store.consumed == [ref]
        assert not store.contains(ref)


class TestTerminalLifecycle:
    @pytest.mark.parametrize("audit_fails", [False, True])
    async def test_final_audit_runs_with_live_api_and_cells(
        self, monkeypatch: pytest.MonkeyPatch, audit_fails: bool
    ) -> None:
        """Final audits retain a working observation endpoint even when the audit raises."""
        events: list[str] = []
        args = _make_args()
        components = _install_driver_fakes(monkeypatch, args, events)

        def close_api() -> None:
            events.append("api_closed")

        async def final_audit() -> None:
            assert "api_closed" not in events
            assert "actor_dispose" not in events
            assert "inference_dispose" not in events
            events.append("audit")
            if audit_fails:
                raise RuntimeError("audit failed")

        monkeypatch.setattr(train_async_driver, "maybe_start_api_server", lambda *args, **kwargs: close_api)
        monkeypatch.setattr(components.rollout_executor, "_dispose", final_audit)

        if audit_fails:
            with pytest.raises(RuntimeError, match="audit failed"):
                await with_disposer(train_async_driver.train, _startup_info(args))
        else:
            await with_disposer(train_async_driver.train, _startup_info(args))

        assert events.count("audit") == 1
        assert events.index("audit") < events.index("api_closed") < events.index("actor_dispose")
        assert "inference_dispose" in events

    async def test_model_creation_failure_still_disposes_rollout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Startup failure before the API exists still releases the rollout components."""
        events: list[str] = []
        args = _make_args()
        components = _install_driver_fakes(monkeypatch, args, events)

        async def fail_creation(*args: Any, disposer: Any, **kwargs: Any) -> None:
            # the rollout components exist when the trainers fail, and create_components has handed them over
            disposer.add(components.inference_controller, components.rollout_executor)
            raise RuntimeError("model creation failed")

        monkeypatch.setattr(train_async_driver, "create_components", fail_creation)
        with pytest.raises(RuntimeError, match="model creation failed"):
            await with_disposer(train_async_driver.train, _startup_info(args))

        assert events == ["executor_dispose", "inference_dispose"]

    async def test_async_train_drains_eval_and_disposes_all_component_controllers(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """A run ends only once its in-flight eval has settled and every component it created is disposed."""
        events: list[str] = []
        args = _make_args(use_critic=True, keep_old_actor=True, eval_interval=1, hf_checkpoint="/ckpt/hf")
        _install_driver_fakes(monkeypatch, args, events)

        await with_disposer(train_async_driver.train, _startup_info(args))

        assert "eval:0" in events
        assert sorted(event for event in events if event.endswith("_dispose")) == [
            "actor_dispose",
            "critic_dispose",
            "executor_dispose",
            "inference_dispose",
        ]

    async def test_async_train_releases_its_worker_manager_after_eval_and_component_cleanup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The async driver releases its own manager after eval draining and component cleanup."""
        events: list[str] = []
        args = _make_args(use_critic=True, keep_old_actor=True, eval_interval=1, hf_checkpoint="/ckpt/hf")
        manager = FakeWorkerManager(events)
        _install_driver_fakes(monkeypatch, args, events)

        def init_orchestration_script(_startup_info: ArgvOrchestratorStartupInfo, *, disposer: Any) -> None:
            disposer.add(partial(wiring.shutdown_worker_manager, manager.launched))

        monkeypatch.setattr(train_async_driver, "init_orchestration_script", init_orchestration_script)
        monkeypatch.setattr(ray_worker_manager.ray, "kill", manager.kill)

        await with_disposer(train_async_driver.train, _startup_info(args))

        assert manager.killed == [manager]
        assert events.index("eval:0") < events.index("manager_shutdown")
        assert all(
            events.index(event) < events.index("manager_shutdown") for event in events if event.endswith("_dispose")
        )
        assert events.index("manager_shutdown") < events.index("manager_kill")


class TestOutputStoreRelease:
    async def test_each_rollout_is_released_once_it_has_trained(self, monkeypatch: pytest.MonkeyPatch):
        """The executor may delete a rollout's stored objects only after every trainer read them."""
        events: list[str] = []
        args = _make_args(num_rollout=3)
        components = _install_driver_fakes(monkeypatch, args, events)
        trained_at_release: list[tuple[int, list[int]]] = []

        async def release(rollout_id: int) -> None:
            trained_at_release.append((rollout_id, list(components.actor_model.trained)))

        components.rollout_executor.release = FakeRemoteMethod(release)

        await with_disposer(train_async_driver.train, _startup_info(args))

        assert trained_at_release == [(0, [0]), (1, [0, 1]), (2, [0, 1, 2])]

    async def test_the_release_overlaps_the_weight_update_and_lands_before_the_next_one(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Deleting a trained rollout's objects is bookkeeping the weight update need not wait for, but the
        executor must never hold two outstanding releases, and a save sees the trained rollout released."""
        events: list[str] = []
        args = _make_args(num_rollout=3, save_interval=2, save="/ckpt")
        components = _install_driver_fakes(monkeypatch, args, events)
        release_gates = {rollout_id: asyncio.Event() for rollout_id in range(3)}

        async def release(rollout_id: int) -> None:
            events.append(f"release_start:{rollout_id}")
            await release_gates[rollout_id].wait()
            events.append(f"release_done:{rollout_id}")

        components.rollout_executor.release = FakeRemoteMethod(release)

        driver = asyncio.create_task(with_disposer(train_async_driver.train, _startup_info(args)))
        await asyncio.wait_for(components.actor_model.train_started[1].wait(), timeout=10)

        # step 0's release is still pending while its weight update and step 1's training went ahead
        assert events.index("release_start:0") < events.index("update_weights:0") < events.index("actor_train:1")
        assert "release_done:0" not in events and "release_start:1" not in events

        for gate in release_gates.values():
            gate.set()
        await asyncio.wait_for(driver, timeout=10)

        assert events.index("release_done:0") < events.index("release_start:1")
        # the save at rollout 1 waited for rollout 1's release; the last release landed before disposal
        assert events.index("release_done:1") < events.index("executor_save:1")
        assert events.index("release_done:2") < events.index("executor_dispose")

    async def test_driver_cancellation_during_settle_still_waits_for_release_before_disposal(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """If the driver is cancelled while waiting on a release, the disposer still waits for it to land."""
        events: list[str] = []
        args = _make_args(num_rollout=1)
        components = _install_driver_fakes(monkeypatch, args, events)
        release_started = asyncio.Event()
        release_gate = asyncio.Event()

        async def release(rollout_id: int) -> None:
            events.append(f"release_start:{rollout_id}")
            release_started.set()
            await release_gate.wait()
            events.append(f"release_done:{rollout_id}")

        components.rollout_executor.release = FakeRemoteMethod(release)

        driver = asyncio.create_task(with_disposer(train_async_driver.train, _startup_info(args)))
        await asyncio.wait_for(release_started.wait(), timeout=10)
        # Let eager_create_task return and the driver suspend inside settle_release().
        await asyncio.sleep(0)

        driver.cancel()
        await asyncio.sleep(0)
        assert "executor_dispose" not in events

        release_gate.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(driver, timeout=10)

        assert events.index("release_done:0") < events.index("executor_dispose")


async def test_tpu_sync_coordinator_is_passed_and_closed_on_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    args = _make_args(num_rollout=0)
    _install_driver_fakes(monkeypatch, args, events)
    fake_coord = SimpleNamespace(close=lambda: events.append("coord_close"))
    seen: list[Any] = []

    async def capture_update(_args, _model, _executor, _ic, *, tpu_sync_coordinator=None, **_kw) -> None:
        seen.append(tpu_sync_coordinator)
        events.append("update")

    monkeypatch.setattr(train_async_driver, "create_tpu_sync_coordinator", lambda _args: fake_coord)
    monkeypatch.setattr(train_async_driver, "update_weights", capture_update)

    await with_disposer(train_async_driver.train, _startup_info(args))

    assert seen == [fake_coord]
    assert events.index("update") < events.index("coord_close") < events.index("executor_dispose")


class TestTpuSyncOverlap:
    @staticmethod
    def _patch_overlap(
        monkeypatch: pytest.MonkeyPatch,
        args: SimpleNamespace,
        events: list[str],
        *,
        skip_d2h_by_rid: dict[int, bool] | None = None,
        finish_gates: dict[int, asyncio.Event] | None = None,
        finish_errors: dict[int, BaseException] | None = None,
        set_version_error: BaseException | None = None,
        set_version_gate: asyncio.Event | None = None,
    ) -> SimpleNamespace:
        from miles.ray.placement_group import PendingWeightUpdate
        from miles.ray.rollout.inference_controller import UpdatableEngines
        from miles.ray.train_actor import StagedWeights, WeightUpdateOutput

        components = _install_driver_fakes(monkeypatch, args, events)
        get_refresh_flags: list[tuple[int, bool]] = []
        orig_get = components.rollout_executor._get

        async def _get(rollout_id: int, *, refresh_inference_state: bool = True) -> RolloutDataPack:
            get_refresh_flags.append((rollout_id, refresh_inference_state))
            return await orig_get(rollout_id, refresh_inference_state=refresh_inference_state)

        async def _set_weight_version(version: int) -> None:
            events.append(f"set_version:{version}")
            if set_version_gate is not None:
                await set_version_gate.wait()
            if set_version_error is not None:
                raise set_version_error

        components.rollout_executor.get = FakeRemoteMethod(_get)
        components.rollout_executor.set_weight_version = FakeRemoteMethod(_set_weight_version)
        components.get_refresh_flags = get_refresh_flags

        fake_coord = SimpleNamespace(close=lambda: events.append("coord_close"))
        monkeypatch.setattr(train_async_driver, "create_tpu_sync_coordinator", lambda _args: fake_coord)

        async def _initial_update(_args, _model, _exec, _ic, *, tpu_sync_coordinator=None, **_kw) -> None:
            assert tpu_sync_coordinator is fake_coord
            events.append("initial_update")

        monkeypatch.setattr(train_async_driver, "update_weights", _initial_update)

        async def _start(_args, _actor, _ic, *, coordinator, rollout_id=None, export_dir=None, allow_overlap=False):
            assert allow_overlap is True
            events.append(f"stage:{rollout_id}")
            skip = (skip_d2h_by_rid or {}).get(rollout_id, True)
            version = (rollout_id or 0) + 2
            staged = StagedWeights(manifest=(("w", (2, 2), "bfloat16"),), num_trainer_ranks=1, skip_d2h=skip)
            return PendingWeightUpdate(
                info=UpdatableEngines([], [], [], [], {}),
                staged_output=WeightUpdateOutput(weight_version=version, failed_cell_ids=(), staged_weights=staged),
                staged_weights=staged,
                rollout_id=rollout_id,
                trainer_model_id=None,
                replay_checkpoint_dir=None,
                deadline=1e18,
            )

        async def _finish(
            _args, _actor, _exec, _ic, *, coordinator, pending, notify_rollout_version=True
        ) -> int | None:
            rid = pending.rollout_id
            events.append(f"publish_start:{rid}:{notify_rollout_version}")
            if finish_gates and rid in finish_gates:
                await finish_gates[rid].wait()
            if finish_errors and rid in finish_errors:
                events.append(f"publish_fail:{rid}")
                raise finish_errors[rid]
            events.append(f"publish_done:{rid}")
            return pending.staged_output.weight_version

        monkeypatch.setattr(train_async_driver, "start_coordinated_weight_update", _start)
        monkeypatch.setattr(train_async_driver, "finish_coordinated_weight_update", _finish)
        return components

    async def test_overlaps_train_notifies_version_before_drain_and_settles_before_next_update(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []
        args = _make_args(num_rollout=3, fully_async=True, tpu_sync_return_after_d2h=True)
        gates = {0: asyncio.Event(), 1: asyncio.Event()}
        components = self._patch_overlap(monkeypatch, args, events, finish_gates=gates)

        driver = asyncio.create_task(with_disposer(train_async_driver.train, _startup_info(args)))
        await asyncio.wait_for(components.actor_model.train_started[1].wait(), timeout=10)

        # rollout 0's publish starts before set_weight_version, version is notified before get(1), and train(1) starts.
        assert "publish_done:0" not in events
        assert (
            events.index("stage:0")
            < events.index("publish_start:0:False")
            < events.index("set_version:2")
            < events.index("generate_start:1")
        )
        assert events.index("publish_start:0:False") < events.index("actor_train:1")
        assert "prepare_rollout:1" not in events
        assert (1, False) in components.get_refresh_flags

        gates[0].set()
        await asyncio.wait_for(components.actor_model.train_started[2].wait(), timeout=10)
        assert events.index("publish_done:0") < events.index("prepare_rollout:1") < events.index("stage:1")

        gates[1].set()
        await asyncio.wait_for(driver, timeout=10)
        assert events.index("publish_done:2") < events.index("coord_close") < events.index("executor_dispose")

    async def test_inline_fallback_keeps_prepare_rollout_before_drain(self, monkeypatch: pytest.MonkeyPatch) -> None:
        events: list[str] = []
        args = _make_args(num_rollout=2, fully_async=True, tpu_sync_return_after_d2h=True)
        components = self._patch_overlap(monkeypatch, args, events, skip_d2h_by_rid={0: False, 1: True})

        await with_disposer(train_async_driver.train, _startup_info(args))
        assert events.index("publish_done:0") < events.index("prepare_rollout:1") < events.index("generate_start:1")
        assert (1, True) in components.get_refresh_flags

    async def test_settles_before_eval(self, monkeypatch: pytest.MonkeyPatch) -> None:
        events: list[str] = []
        args = _make_args(
            num_rollout=1,
            fully_async=True,
            tpu_sync_return_after_d2h=True,
            eval_interval=1,
            skip_eval_before_train=True,
            eval_uses_snapshots=False,
        )
        gate = asyncio.Event()
        self._patch_overlap(monkeypatch, args, events, finish_gates={0: gate})
        driver = asyncio.create_task(with_disposer(train_async_driver.train, _startup_info(args)))
        await asyncio.sleep(0.05)
        assert "publish_start:0:False" in events and "prepare_eval" not in events
        gate.set()
        await asyncio.wait_for(driver, timeout=5)
        assert events.index("publish_done:0") < events.index("prepare_eval")

    async def test_settles_before_save(self, monkeypatch: pytest.MonkeyPatch) -> None:
        events: list[str] = []
        args = _make_args(
            num_rollout=2, fully_async=True, tpu_sync_return_after_d2h=True, save_interval=2, save="/ckpt"
        )
        gate = asyncio.Event()
        components = self._patch_overlap(monkeypatch, args, events, finish_gates={0: gate})
        driver = asyncio.create_task(with_disposer(train_async_driver.train, _startup_info(args)))
        await asyncio.wait_for(components.actor_model.train_started[1].wait(), timeout=5)
        await asyncio.sleep(0.05)
        assert "executor_save:1" not in events
        gate.set()
        await asyncio.wait_for(driver, timeout=5)
        assert events.index("publish_done:0") < events.index("executor_save:1")

    async def test_failed_publish_stops_training_even_with_a_ready_batch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []
        args = _make_args(num_rollout=6, update_weights_interval=3, fully_async=True, tpu_sync_return_after_d2h=True)
        components = self._patch_overlap(monkeypatch, args, events, finish_errors={2: TimeoutError("transfer boom")})

        # Both tasks finish before the driver checks the next batch. Waiting until the next update would train
        # three more rollouts despite the failed publish.
        with pytest.raises(TimeoutError, match="transfer boom"):
            await with_disposer(train_async_driver.train, _startup_info(args))

        assert "generate_done:3" in events
        assert components.actor_model.trained == [0, 1, 2]
        assert "stage:5" not in events

    async def test_publish_failure_during_blocked_get_surfaces_without_deadlock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []
        args = _make_args(num_rollout=2, fully_async=True, tpu_sync_return_after_d2h=True)
        gate = asyncio.Event()
        components = self._patch_overlap(
            monkeypatch,
            args,
            events,
            finish_gates={0: gate},
            finish_errors={0: TimeoutError("transfer boom")},
        )
        components.rollout_executor.generation_gates[1] = asyncio.Event()  # stays blocked forever

        driver = asyncio.create_task(with_disposer(train_async_driver.train, _startup_info(args)))
        await asyncio.sleep(0.05)
        gate.set()
        with pytest.raises(TimeoutError, match="transfer boom"):
            await asyncio.wait_for(driver, timeout=5)
        assert "coord_close" in events

    async def test_set_weight_version_failure_settles_started_publish(self, monkeypatch: pytest.MonkeyPatch) -> None:
        events: list[str] = []
        args = _make_args(num_rollout=2, fully_async=True, tpu_sync_return_after_d2h=True)
        gate = asyncio.Event()
        self._patch_overlap(
            monkeypatch, args, events, finish_gates={0: gate}, set_version_error=RuntimeError("rpc down")
        )
        driver = asyncio.create_task(with_disposer(train_async_driver.train, _startup_info(args)))
        await asyncio.sleep(0.05)
        assert "publish_start:0:False" in events
        assert "coord_close" not in events
        gate.set()
        with pytest.raises(RuntimeError, match="rpc down"):
            await asyncio.wait_for(driver, timeout=5)
        assert events.index("publish_done:0") < events.index("coord_close") < events.index("executor_dispose")

    async def test_cancellation_while_notifying_version_settles_publish_before_close(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []
        args = _make_args(num_rollout=2, fully_async=True, tpu_sync_return_after_d2h=True)
        finish_gate = asyncio.Event()
        version_gate = asyncio.Event()
        self._patch_overlap(monkeypatch, args, events, finish_gates={0: finish_gate}, set_version_gate=version_gate)
        driver = asyncio.create_task(with_disposer(train_async_driver.train, _startup_info(args)))
        await asyncio.sleep(0.05)
        assert "publish_start:0:False" in events and "set_version:2" in events
        driver.cancel()
        await asyncio.sleep(0.05)
        assert "coord_close" not in events
        finish_gate.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(driver, timeout=5)
        assert events.index("publish_done:0") < events.index("coord_close") < events.index("executor_dispose")
