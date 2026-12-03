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
from miles.utils.ft_utils.api_server.models import LoopSettingsPatch
from miles.utils.orchestration_utils import ArgvOrchestratorStartupInfo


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
        fully_async=False,
        ft_components=[],
        hf_checkpoint=None,
        keep_old_actor=False,
        load=None,
        num_critic_only_steps=0,
        num_rollout=0,
        offload_train=False,
        save_hf=None,
        save_interval=None,
        keep_recent_checkpoints=None,
        save_trigger_sentinel=None,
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
        _args: Any, _model: Any, _executor: Any, _inference_controller: Any, *, rollout_id: int | None = None
    ) -> None:
        events.append(f"update_weights:{rollout_id}")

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
    async def test_rollout_save_failure_does_not_publish_a_model_checkpoint(self, monkeypatch: pytest.MonkeyPatch):
        args = _make_args(num_rollout=1, save_interval=20)
        components = _install_driver_fakes(monkeypatch, args, [])

        async def fail_rollout_save(rollout_id, *, loop_settings):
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
            disposer.add(partial(wiring.shutdown_worker_manager, manager))

        monkeypatch.setattr(train_async_driver, "init_orchestration_script", init_orchestration_script)
        monkeypatch.setattr(wiring.ray, "kill", manager.kill)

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


class TestRequestedCheckpoint:
    async def test_a_checkpoint_requested_over_the_api_is_saved_at_the_next_step_boundary(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """A request saves once, off the periodic schedule, and reports the step it saved."""
        events: list[str] = []
        args = _make_args(num_rollout=2, save="/ckpt", save_interval=None, api_server_port=8123)
        components = _install_driver_fakes(monkeypatch, args, events)
        requested = []
        monkeypatch.setattr(
            placement_group_mod,
            "start_api_server",
            lambda **kwargs: requested.append(
                (kwargs["run_operations"], kwargs["run_operations"].submit("checkpoint"))
            ),
        )

        await with_disposer(train_async_driver.train, _startup_info(args))

        ((run_operations, operation),) = requested
        assert components.actor_model.saved == [0]
        assert run_operations.get(operation.id).phase == "Succeeded"
        assert run_operations.get(operation.id).result == {"rollout_id": 0, "save": "/ckpt"}


class TestRequestedProfile:
    _SPEC = {"target": "train_actor", "num_microbatches": 2, "output_dir": "/shared/profile"}

    async def _run(self, monkeypatch: pytest.MonkeyPatch, *, refusals: list[str]):
        events: list[str] = []
        args = _make_args(
            num_rollout=2,
            api_server_port=8123,
            train_backend="fsdp",
            raw_fsdp=SimpleNamespace(use_pytorch_profiler=False),
        )
        components = _install_driver_fakes(monkeypatch, args, events)
        components.actor_model.profile_refusals = refusals
        requested = []
        monkeypatch.setattr(
            placement_group_mod,
            "start_api_server",
            lambda **kwargs: requested.append(
                (kwargs["run_operations"], kwargs["run_operations"].submit("profile", spec=self._SPEC))
            ),
        )

        await with_disposer(train_async_driver.train, _startup_info(args))

        ((run_operations, operation),) = requested
        return events, run_operations.get(operation.id)

    async def test_a_requested_profile_reaches_the_trainers_before_the_rollout_they_record(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """The trainers must hold the request before training starts, and only one rollout is profiled."""
        events, operation = await self._run(monkeypatch, refusals=[])

        assert [event for event in events if "request_profile" in event] == ["actor_request_profile:train_actor"]
        assert events.index("actor_request_profile:train_actor") < events.index("actor_train:0")
        assert operation.phase == "Succeeded"
        assert operation.result == {"rollout_id": 0, "output_dir": "/shared/profile"}

    async def test_a_profile_a_rank_refuses_fails_with_its_reason(self, monkeypatch: pytest.MonkeyPatch):
        """A refused profile must not read as recorded: the requester would wait for traces that never come."""
        events, operation = await self._run(monkeypatch, refusals=["rank 3 cannot create /shared/profile"])

        assert "actor_train:0" in events
        assert (operation.phase, operation.message) == ("Failed", "rank 3 cannot create /shared/profile")


class TestPatchedLoopSettings:
    async def test_a_save_interval_patched_mid_run_decides_the_remaining_saves(self, monkeypatch: pytest.MonkeyPatch):
        """The loop reads its settings each rollout, so a patch during training takes effect without a restart."""
        events: list[str] = []
        args = _make_args(
            num_rollout=6, save="/ckpt", save_interval=6, api_server_port=8123, eval_uses_snapshots=False
        )
        components = _install_driver_fakes(monkeypatch, args, events)
        loop_settings = []
        monkeypatch.setattr(
            placement_group_mod, "start_api_server", lambda **kwargs: loop_settings.append(kwargs["loop_settings"])
        )
        train = components.actor_model.train

        async def train_patching_during_rollout_1(rollout_id: int, *args, **kwargs):
            if rollout_id == 1:
                loop_settings[0].patch(LoopSettingsPatch(save_interval=2))
            return await train(rollout_id, *args, **kwargs)

        monkeypatch.setattr(components.actor_model, "train", train_patching_during_rollout_1)

        await with_disposer(train_async_driver.train, _startup_info(args))

        # the loop reads its settings when a rollout starts, so the patch decides from rollout 2 on
        assert components.actor_model.saved == [3, 5]

    async def test_a_relaunch_keeps_the_save_interval_patched_before_its_checkpoint(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """A breakpoint or crash relaunch with unchanged arguments must not fall back to the launch interval."""
        launch = dict(save="/ckpt", save_interval=6, api_server_port=8123, eval_uses_snapshots=False)
        first_args = _make_args(num_rollout=4, **launch)
        first = _install_driver_fakes(monkeypatch, first_args, [])
        loop_settings = []
        monkeypatch.setattr(
            placement_group_mod, "start_api_server", lambda **kwargs: loop_settings.append(kwargs["loop_settings"])
        )
        loop_settings_patched = False
        train = first.actor_model.train

        async def train_patching_first(rollout_id: int, *args, **kwargs):
            nonlocal loop_settings_patched
            if not loop_settings_patched:
                loop_settings[0].patch(LoopSettingsPatch(save_interval=3))
                loop_settings_patched = True
            return await train(rollout_id, *args, **kwargs)

        monkeypatch.setattr(first.actor_model, "train", train_patching_first)
        await with_disposer(train_async_driver.train, _startup_info(first_args))
        assert first.actor_model.saved == [2, 3]

        relaunch_args = _make_args(num_rollout=10, start_rollout_id=4, load="/ckpt", **launch)
        second = _install_driver_fakes(monkeypatch, relaunch_args, [])
        second.rollout_executor.saved_loop_settings = first.rollout_executor.saved_loop_settings
        await with_disposer(train_async_driver.train, _startup_info(relaunch_args))

        # every 3rd rollout plus the epoch ends and the last one; the launch interval would skip rollout 8
        assert second.actor_model.saved == [5, 7, 8, 9]
