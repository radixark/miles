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

    async def start_update_weights(
        _args: Any,
        _model: Any,
        _executor: Any,
        _inference_controller: Any,
        *,
        rollout_id: int | None = None,
        export_dir: str | None = None,
    ) -> Any:
        events.append(f"update_weights:{rollout_id}" + ("+export" if export_dir is not None else ""))
        return None

    monkeypatch.setattr(train_async_driver, "init_orchestration_script", lambda _startup_info, *, disposer: capability)
    monkeypatch.setattr(train_async_driver, "create_trainer_handles", create_trainer_handles)
    monkeypatch.setattr(train_async_driver, "create_components", create_components)
    monkeypatch.setattr(train_async_driver, "maybe_start_mini_ft_controller", lambda _args: None)
    monkeypatch.setattr(train_async_driver, "start_update_weights", start_update_weights)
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


class TestPendingBackgroundWeightUpdate:
    @staticmethod
    def _make_pending(
        events: list[str],
        rollout_id: int | None,
        *,
        weight_version: int | None = None,
        error: BaseException | None = None,
        metrics: dict[str, float] | None = None,
    ) -> Any:
        class _FakePending:
            def __init__(self) -> None:
                self.done = False
                self.rollout_id = rollout_id
                self.weight_version = weight_version

            async def settle(self) -> dict[str, float] | None:
                if not self.done:
                    events.append(f"settle_weight_update:{rollout_id}")
                    self.done = True
                if error is not None:
                    raise error
                return metrics

        return _FakePending()

    async def test_pending_update_settles_after_train_and_before_next_prepare(self, monkeypatch: pytest.MonkeyPatch):
        """In non-fully-async mode, step 1 trains before step 0's pending update settles (no concurrent RPCs)."""
        events: list[str] = []
        args = _make_args(num_rollout=3, update_weights_interval=1)
        _install_driver_fakes(monkeypatch, args, events)

        async def start_update_weights(
            _args: Any,
            _model: Any,
            _executor: Any,
            _inference_controller: Any,
            *,
            rollout_id: int | None = None,
            export_dir: str | None = None,
        ) -> Any:
            events.append(f"start_update_weights:{rollout_id}")
            return self._make_pending(events, rollout_id)

        monkeypatch.setattr(train_async_driver, "start_update_weights", start_update_weights)

        await with_disposer(train_async_driver.train, _startup_info(args))

        assert (
            events.index("start_update_weights:None")
            < events.index("settle_weight_update:None")
            < events.index("actor_train:0")
        )
        assert (
            events.index("start_update_weights:0")
            < events.index("actor_train:1")
            < events.index("settle_weight_update:0")
            < events.index("prepare_rollout:2")
            < events.index("start_update_weights:1")
        )
        assert events.index("start_update_weights:2") < events.index("settle_weight_update:2")

    async def test_pending_update_settles_before_custom_checkpointer_hooks_and_close(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Custom checkpointer after_update_weights and close must observe settled background updates."""
        from miles.utils.function_registry import function_registry

        events: list[str] = []
        args = _make_args(num_rollout=1, update_weights_interval=1, custom_checkpointer_path="test:ckpt")
        _install_driver_fakes(monkeypatch, args, events)

        class _Checkpointer:
            def save_due(self, rollout_id: int) -> bool:
                return False

            def scheduled_save_due(self, rollout_id: int) -> bool:
                return False

            def exports_engine_weights(self, rollout_id: int) -> bool:
                return False

            async def after_train(self, rollout_id: int) -> None:
                events.append(f"ckpt_after_train:{rollout_id}")

            async def engine_weights_export_dir(self, rollout_id: int) -> str | None:
                return None

            async def after_update_weights(self, rollout_id: int) -> None:
                events.append(f"ckpt_after_update_weights:{rollout_id}")

            async def close(self, succeeded: bool) -> None:
                events.append(f"ckpt_close:{succeeded}")

        async def start_update_weights(
            _args: Any,
            _model: Any,
            _executor: Any,
            _inference_controller: Any,
            *,
            rollout_id: int | None = None,
            export_dir: str | None = None,
        ) -> Any:
            events.append(f"start_update_weights:{rollout_id}")
            return self._make_pending(events, rollout_id)

        monkeypatch.setattr(train_async_driver, "start_update_weights", start_update_weights)

        with function_registry.temporary("test:ckpt", lambda _args, _ctx: _Checkpointer()):
            await with_disposer(train_async_driver.train, _startup_info(args))

        assert (
            events.index("start_update_weights:0")
            < events.index("settle_weight_update:0")
            < events.index("ckpt_after_update_weights:0")
            < events.index("ckpt_close:True")
        )

    async def test_pending_update_settles_before_checkpointer_close_on_error(self, monkeypatch: pytest.MonkeyPatch):
        """Error teardown must drain any unsettled background weight update before checkpointer.close()."""
        events: list[str] = []
        args = _make_args(num_rollout=2, update_weights_interval=1, custom_checkpointer_path=None)
        components = _install_driver_fakes(monkeypatch, args, events)
        orig_train = components.actor_model.train
        orig_create_checkpointer = train_async_driver.create_checkpointer

        def spying_create_checkpointer(ckpt_args: Any, context: Any) -> Any:
            checkpointer = orig_create_checkpointer(ckpt_args, context)
            orig_close = checkpointer.close

            async def recording_close(succeeded: bool) -> None:
                events.append(f"ckpt_close:{succeeded}")
                await orig_close(succeeded)

            checkpointer.close = recording_close
            return checkpointer

        monkeypatch.setattr(train_async_driver, "create_checkpointer", spying_create_checkpointer)

        async def fail_step_1(rollout_id: int, *a: Any, **kw: Any) -> Any:
            if rollout_id == 1:
                events.append("fail_step_1")
                raise RuntimeError("step 1 boom")
            return await orig_train(rollout_id, *a, **kw)

        components.actor_model.train = fail_step_1

        async def start_update_weights(
            _args: Any,
            _model: Any,
            _executor: Any,
            _inference_controller: Any,
            *,
            rollout_id: int | None = None,
            export_dir: str | None = None,
        ) -> Any:
            events.append(f"start_update_weights:{rollout_id}")
            return self._make_pending(events, rollout_id)

        monkeypatch.setattr(train_async_driver, "start_update_weights", start_update_weights)

        with pytest.raises(RuntimeError, match="step 1 boom"):
            await with_disposer(train_async_driver.train, _startup_info(args))

        assert events.index("fail_step_1") < events.index("settle_weight_update:0") < events.index("ckpt_close:False")

    async def test_colocate_settles_pending_update_before_onload_kv_and_continue_generation(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Under --colocate, onload_kv and continue_generation acquire context_lock, so pending updates settle first."""
        events: list[str] = []
        args = _make_args(
            colocate=True,
            fully_async=True,
            offload_rollout=True,
            num_rollout=1,
            update_weights_interval=1,
        )
        components = _install_driver_fakes(monkeypatch, args, events)

        async def pause_generation(*, mode: Any = None) -> None:
            events.append("pause_generation")

        async def flush_cache() -> None:
            events.append("flush_cache")

        async def offload_kv() -> None:
            events.append("offload_kv")

        async def offload_weights() -> None:
            events.append("offload_weights")

        async def continue_generation() -> None:
            events.append("continue_generation")

        components.inference_controller.pause_generation = pause_generation
        components.inference_controller.flush_cache = flush_cache
        components.inference_controller.offload_kv = offload_kv
        components.inference_controller.offload_weights = offload_weights
        components.inference_controller.continue_generation = continue_generation

        async def start_update_weights(
            _args: Any,
            _model: Any,
            _executor: Any,
            _inference_controller: Any,
            *,
            rollout_id: int | None = None,
            export_dir: str | None = None,
        ) -> Any:
            events.append(f"start_update_weights:{rollout_id}")
            return self._make_pending(events, rollout_id)

        monkeypatch.setattr(train_async_driver, "start_update_weights", start_update_weights)

        await with_disposer(train_async_driver.train, _startup_info(args))

        start_idx = events.index("start_update_weights:0")
        assert (
            start_idx
            < events.index("settle_weight_update:0", start_idx)
            < events.index("onload_kv", start_idx)
            < events.index("continue_generation", start_idx)
        )

    async def test_fully_async_try_get_hit_overlaps_train_and_restores_prepare_rollout(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Consecutive try_get hits overlap training with pending updates, avoid double gets, and restore prepare_rollout."""
        events: list[str] = []
        logged: list[tuple[dict[str, Any], str]] = []
        args = _make_args(fully_async=True, num_rollout=3, update_weights_interval=1)
        components = _install_driver_fakes(monkeypatch, args, events)
        components.rollout_executor.try_get_results = [
            RolloutDataPack(sample_indices=[1]),
            RolloutDataPack(sample_indices=[2]),
        ]
        monkeypatch.setattr(
            placement_group_mod.tracking, "log", lambda _args, metrics, *, step_key: logged.append((metrics, step_key))
        )

        next_version = 0

        async def start_update_weights(
            _args: Any,
            _model: Any,
            _executor: Any,
            _inference_controller: Any,
            *,
            rollout_id: int | None = None,
            export_dir: str | None = None,
        ) -> Any:
            nonlocal next_version
            events.append(f"start_update_weights:{rollout_id}")
            if rollout_id is not None:
                next_version += 1
            return self._make_pending(events, rollout_id, weight_version=next_version)

        monkeypatch.setattr(train_async_driver, "start_update_weights", start_update_weights)

        await with_disposer(train_async_driver.train, _startup_info(args))

        assert components.rollout_executor.try_get_calls == [(1, 1), (2, 2)]
        assert "generate_start:1" not in events
        assert "generate_start:2" not in events
        assert events.count("prepare_rollout:1") == 1
        assert events.count("prepare_rollout:2") == 1
        assert (
            events.index("start_update_weights:0")
            < events.index("try_get_hit:1")
            < events.index("actor_train:1")
            < events.index("settle_weight_update:0")
            < events.index("prepare_rollout:1")
            < events.index("start_update_weights:1")
            < events.index("try_get_hit:2")
            < events.index("actor_train:2")
            < events.index("settle_weight_update:1")
            < events.index("prepare_rollout:2")
            < events.index("start_update_weights:2")
            < events.index("settle_weight_update:2")
        )
        assert [step_key for _, step_key in logged] == ["rollout/step"] * 3
        assert [row["rollout/step"] for row, _ in logged] == [0, 1, 2]
        assert logged[0][0]["rollout/fully_async/pending_try_get_hit"] == 1.0
        assert logged[0][0]["rollout/fully_async/pending_try_get_hit_rate"] == 1.0
        assert logged[0][0]["perf/pending_try_get_time"] >= 0.0
        assert logged[1][0]["rollout/fully_async/pending_try_get_hit"] == 1.0
        assert logged[1][0]["rollout/fully_async/pending_try_get_hit_rate"] == 1.0
        assert logged[1][0]["perf/pending_try_get_time"] >= 0.0
        assert "rollout/fully_async/pending_try_get_hit" not in logged[2][0]
        assert "perf/pending_try_get_time" not in logged[2][0]
        for row, _ in logged:
            assert row["perf/background_weight_update_exposed_time"] == pytest.approx(
                row["perf/background_weight_update_start_time"]
                + row.get("perf/pending_try_get_time", 0.0)
                + row["perf/background_weight_update_settle_wait_time"]
            )

    async def test_exposed_time_includes_pending_try_get_time(self, monkeypatch: pytest.MonkeyPatch):
        """perf/background_weight_update_exposed_time includes the try_get RPC wait so overlap savings are not overstated."""
        events: list[str] = []
        logged: list[dict[str, Any]] = []
        args = _make_args(fully_async=True, num_rollout=2, update_weights_interval=1)
        components = _install_driver_fakes(monkeypatch, args, events)
        monkeypatch.setattr(placement_group_mod.tracking, "log", lambda _args, metrics, **_kw: logged.append(metrics))
        clock = {"now": 10.0}
        monkeypatch.setattr(train_async_driver.time, "perf_counter", lambda: clock["now"])

        async def _slow_try_get(_rollout_id: int, **_kw: Any) -> RolloutDataPack:
            clock["now"] += 0.25
            return RolloutDataPack(sample_indices=[1])

        components.rollout_executor.try_get = FakeRemoteMethod(_slow_try_get)

        class _TimedPending:
            def __init__(self, rollout_id: int | None, version: int) -> None:
                self.rollout_id = rollout_id
                self.weight_version = version
                self.done = False

            async def settle(self) -> None:
                clock["now"] += 0.5
                self.done = True

        async def start_update_weights(
            _args: Any,
            _model: Any,
            _executor: Any,
            _inf: Any,
            *,
            rollout_id: int | None = None,
            export_dir: Any = None,
        ) -> Any:
            if rollout_id == 0:
                clock["now"] += 1.0
                return _TimedPending(0, 1)
            return None

        monkeypatch.setattr(train_async_driver, "start_update_weights", start_update_weights)
        await with_disposer(train_async_driver.train, _startup_info(args))

        assert len(logged) == 1
        assert logged[0]["perf/background_weight_update_start_time"] == pytest.approx(1.0)
        assert logged[0]["perf/pending_try_get_time"] == pytest.approx(0.25)
        assert logged[0]["perf/background_weight_update_settle_wait_time"] == pytest.approx(0.5)
        assert logged[0]["perf/background_weight_update_exposed_time"] == pytest.approx(1.75)

    async def test_fully_async_try_get_miss_settles_before_get_and_tracks_hit_rate(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """A try_get miss settles before falling back to prepare_and_generate and keeps rollout/step monotonic."""
        events: list[str] = []
        logged: list[dict[str, Any]] = []
        args = _make_args(fully_async=True, num_rollout=3, update_weights_interval=1)
        components = _install_driver_fakes(monkeypatch, args, events)
        components.rollout_executor.try_get_results = [RolloutDataPack(sample_indices=[1]), None]
        monkeypatch.setattr(placement_group_mod.tracking, "log", lambda _args, metrics, **_kw: logged.append(metrics))

        async def start_update_weights(
            _args: Any,
            _model: Any,
            _executor: Any,
            _inference_controller: Any,
            *,
            rollout_id: int | None = None,
            export_dir: str | None = None,
        ) -> Any:
            events.append(f"start_update_weights:{rollout_id}")
            return self._make_pending(
                events,
                rollout_id,
                weight_version=None if rollout_id is None else rollout_id + 1,
                metrics=None if rollout_id is None else {"stage_s": 0.1 + rollout_id, "publish_s": 5.0 + rollout_id},
            )

        monkeypatch.setattr(train_async_driver, "start_update_weights", start_update_weights)

        await with_disposer(train_async_driver.train, _startup_info(args))

        assert (
            events.index("start_update_weights:1")
            < events.index("try_get_miss:2")
            < events.index("settle_weight_update:1")
            < events.index("prepare_rollout:2")
            < events.index("generate_start:2")
            < events.index("actor_train:2")
        )
        assert [row["rollout/step"] for row in logged] == [0, 1, 2]
        # A hit, immediate settle on a miss, and the final drain all belong to their own update.
        assert [row["publish_s"] for row in logged] == [5.0, 6.0, 7.0]
        assert [row["stage_s"] for row in logged] == [0.1, 1.1, 2.1]
        assert logged[0]["rollout/fully_async/pending_try_get_hit_rate"] == pytest.approx(1.0)
        assert logged[1]["rollout/fully_async/pending_try_get_hit"] == 0.0
        assert logged[1]["rollout/fully_async/pending_try_get_hit_rate"] == pytest.approx(0.5)

    async def test_fully_async_try_get_hit_with_interval_gt_1_defers_prefetch_without_double_get(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """When update_weights_interval > 1, a hit overlaps step k+1 without settling early or prefetching twice."""
        events: list[str] = []
        args = _make_args(fully_async=True, num_rollout=4, update_weights_interval=2)
        components = _install_driver_fakes(monkeypatch, args, events)
        components.rollout_executor.try_get_results = [RolloutDataPack(sample_indices=[2])]

        async def start_update_weights(
            _args: Any,
            _model: Any,
            _executor: Any,
            _inference_controller: Any,
            *,
            rollout_id: int | None = None,
            export_dir: str | None = None,
        ) -> Any:
            events.append(f"start_update_weights:{rollout_id}")
            return self._make_pending(events, rollout_id, weight_version=None if rollout_id is None else 2)

        monkeypatch.setattr(train_async_driver, "start_update_weights", start_update_weights)

        await with_disposer(train_async_driver.train, _startup_info(args))

        assert "generate_start:2" not in events
        assert events.count("generate_start:3") == 1
        assert (
            events.index("start_update_weights:1")
            < events.index("try_get_hit:2")
            < events.index("actor_train:2")
            < events.index("settle_weight_update:1")
            < events.index("prepare_rollout:2")
            < events.index("prepare_rollout:3")
            < events.index("generate_start:3")
            < events.index("actor_train:3")
        )

    @pytest.mark.parametrize(
        ("overrides", "expected_after"),
        [
            (
                dict(num_rollout=2, eval_interval=1, eval_uses_snapshots=False, skip_eval_before_train=True),
                "prepare_eval",
            ),
            (dict(num_rollout=3, debug_exit_after_rollout=1), "executor_dispose"),
        ],
        ids=["eval-due", "debug-exit-due"],
    )
    async def test_fully_async_skips_try_get_when_eval_or_debug_exit_is_due(
        self, monkeypatch: pytest.MonkeyPatch, overrides: dict[str, Any], expected_after: str
    ):
        """Steps that must settle immediately for eval or debug exit skip try_get instead of prefetching."""
        events: list[str] = []
        args = _make_args(fully_async=True, update_weights_interval=1, **overrides)
        components = _install_driver_fakes(monkeypatch, args, events)

        async def start_update_weights(
            _args: Any,
            _model: Any,
            _executor: Any,
            _inference_controller: Any,
            *,
            rollout_id: int | None = None,
            export_dir: str | None = None,
        ) -> Any:
            events.append(f"start_update_weights:{rollout_id}")
            return self._make_pending(events, rollout_id, weight_version=1)

        monkeypatch.setattr(train_async_driver, "start_update_weights", start_update_weights)

        await with_disposer(train_async_driver.train, _startup_info(args))

        assert components.rollout_executor.try_get_calls == []
        assert events.index("settle_weight_update:0") < events.index(expected_after)

    async def test_fully_async_save_after_train_settles_and_restores_prepare_rollout(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ):
        """A scheduled save after an overlapped step settles the pending update and restores prepare_rollout first."""
        events: list[str] = []
        args = _make_args(
            fully_async=True,
            num_rollout=2,
            update_weights_interval=1,
            save=str(tmp_path),
            save_interval=2,
        )
        components = _install_driver_fakes(monkeypatch, args, events)
        components.rollout_executor.try_get_results = [RolloutDataPack(sample_indices=[1])]

        async def start_update_weights(
            _args: Any,
            _model: Any,
            _executor: Any,
            _inference_controller: Any,
            *,
            rollout_id: int | None = None,
            export_dir: str | None = None,
        ) -> Any:
            events.append(f"start_update_weights:{rollout_id}")
            return self._make_pending(events, rollout_id, weight_version=1)

        monkeypatch.setattr(train_async_driver, "start_update_weights", start_update_weights)

        await with_disposer(train_async_driver.train, _startup_info(args))

        assert (
            events.index("actor_train:1")
            < events.index("settle_weight_update:0")
            < events.index("prepare_rollout:1")
            < events.index("executor_save:1")
        )

    async def test_fully_async_settle_failure_skips_deferred_prepare_rollout(self, monkeypatch: pytest.MonkeyPatch):
        """If settling the pending update fails, deferred prepare_rollout is not invoked."""
        events: list[str] = []
        args = _make_args(fully_async=True, num_rollout=2, update_weights_interval=1)
        components = _install_driver_fakes(monkeypatch, args, events)
        components.rollout_executor.try_get_results = [RolloutDataPack(sample_indices=[1])]

        async def start_update_weights(
            _args: Any,
            _model: Any,
            _executor: Any,
            _inference_controller: Any,
            *,
            rollout_id: int | None = None,
            export_dir: str | None = None,
        ) -> Any:
            events.append(f"start_update_weights:{rollout_id}")
            err = RuntimeError("bg boom") if rollout_id == 0 else None
            return self._make_pending(events, rollout_id, weight_version=1, error=err)

        monkeypatch.setattr(train_async_driver, "start_update_weights", start_update_weights)

        with pytest.raises(RuntimeError, match="bg boom"):
            await with_disposer(train_async_driver.train, _startup_info(args))

        assert events.index("actor_train:1") < events.index("settle_weight_update:0")
        assert "prepare_rollout:1" not in events

    async def test_fully_async_try_get_error_drains_pending_on_exit(self, monkeypatch: pytest.MonkeyPatch):
        """An error from try_get still drains the pending update during disposer teardown without prepare_rollout."""
        events: list[str] = []
        args = _make_args(fully_async=True, num_rollout=2, update_weights_interval=1)
        components = _install_driver_fakes(monkeypatch, args, events)

        async def failing_try_get(*_args: Any, **_kwargs: Any) -> Any:
            events.append("try_get_failed:1")
            raise RuntimeError("worker dead")

        components.rollout_executor.try_get = FakeRemoteMethod(failing_try_get)

        async def start_update_weights(
            _args: Any,
            _model: Any,
            _executor: Any,
            _inference_controller: Any,
            *,
            rollout_id: int | None = None,
            export_dir: str | None = None,
        ) -> Any:
            events.append(f"start_update_weights:{rollout_id}")
            return self._make_pending(events, rollout_id, weight_version=1)

        monkeypatch.setattr(train_async_driver, "start_update_weights", start_update_weights)

        with pytest.raises(RuntimeError, match="worker dead"):
            await with_disposer(train_async_driver.train, _startup_info(args))

        assert (
            events.index("try_get_failed:1")
            < events.index("settle_weight_update:0")
            < events.index("executor_dispose")
        )
        assert "prepare_rollout:1" not in events
