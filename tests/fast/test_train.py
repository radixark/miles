import logging
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest
import train as train_driver
from tests.fast.fixtures.args_fixtures import parser_defaults, resolve_parse_boundary_configs
from tests.fast.fixtures.driver_fakes import (
    FakeInferenceController,
    FakeObjectStore,
    FakeRemoteMethod,
    FakeRolloutExecutor,
    FakeTrainingModel,
    FakeWorkerManager,
    install_old_actor_weights,
)

from miles.backends.megatron_utils.megatron_config import MegatronTrainerConfig
from miles.backends.training_utils.types import TrainStepOutcome, TrainStepOutput
from miles.ray import placement_group, wiring
from miles.utils import object_store
from miles.utils.async_utils import with_disposer
from miles.utils.function_registry import function_registry
from miles.utils.orchestration_utils import ArgvOrchestratorStartupInfo
from miles.utils.workers import ray_worker_manager


def _make_args(**overrides: Any) -> SimpleNamespace:
    args = SimpleNamespace(**parser_defaults())
    defaults: dict[str, Any] = dict(
        ft_components=[],
        hf_checkpoint="/base/checkpoint",
        num_rollout=0,
        start_rollout_id=0,
    )
    for key, value in {**defaults, **overrides}.items():
        setattr(args, key, value)
    return resolve_parse_boundary_configs(args)


def _startup_info(args: SimpleNamespace) -> ArgvOrchestratorStartupInfo:
    return ArgvOrchestratorStartupInfo(args=args, all_args=args)


def _install_driver_fakes(
    monkeypatch: pytest.MonkeyPatch,
    args: SimpleNamespace,
    events: list[str],
    *,
    num_rollout_per_epoch: int = 4,
) -> SimpleNamespace:
    components = SimpleNamespace(
        inference_controller=FakeInferenceController(events),
        rollout_executor=FakeRolloutExecutor(events),
        actor_model=FakeTrainingModel(events, "actor"),
        critic_model=FakeTrainingModel(events, "critic") if args.use_critic else None,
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
        rollout = (components.inference_controller, components.rollout_executor, num_rollout_per_epoch)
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

    monkeypatch.setattr(train_driver, "init_orchestration_script", lambda _startup_info, *, disposer: capability)
    monkeypatch.setattr(train_driver, "create_trainer_handles", create_trainer_handles)
    monkeypatch.setattr(train_driver, "create_components", create_components)
    monkeypatch.setattr(train_driver, "maybe_start_mini_ft_controller", lambda _args: None)
    monkeypatch.setattr(train_driver, "update_weights", update_weights)
    monkeypatch.setattr(train_driver, "remove_rollout_data_refs", lambda *_args, **_kwargs: None)
    return components


class TestEvalOnlyRun:
    async def test_eval_only_prepares_inference_and_runs_exactly_one_eval(self, monkeypatch: pytest.MonkeyPatch):
        """A run with no rollouts but an eval interval evaluates once and generates or trains nothing."""
        events: list[str] = []
        args = _make_args(num_rollout=0, eval_interval=2)
        components = _install_driver_fakes(monkeypatch, args, events)

        await with_disposer(train_driver.train, _startup_info(args))

        assert events.count("prepare_eval") == 1
        assert events.count("eval:0") == 1
        assert events.index("prepare_eval") < events.index("eval:0")
        assert components.actor_model.trained == []
        assert not [event for event in events if event.startswith(("prepare_rollout", "generate_start"))]


class TestEvalBeforeTrain:
    async def test_fresh_run_evaluates_the_initial_checkpoint_at_step_zero(self, monkeypatch: pytest.MonkeyPatch):
        events: list[str] = []
        args = _make_args(num_rollout=2, eval_interval=1)
        _install_driver_fakes(monkeypatch, args, events)

        await with_disposer(train_driver.train, _startup_info(args))

        assert events.index("eval:0") < events.index("prepare_rollout:0")

    async def test_resumed_run_evaluates_the_completed_rollout_not_the_next_one(self, monkeypatch: pytest.MonkeyPatch):
        """start_rollout_id is the loaded checkpoint's rollout plus one, so dispatching it
        would ask for a checkpoint that does not exist yet and, in staging mode, export
        into the directory the first resumed iteration goes on to overwrite."""
        events: list[str] = []
        args = _make_args(num_rollout=5, eval_interval=1, start_rollout_id=3)
        _install_driver_fakes(monkeypatch, args, events)

        await with_disposer(train_driver.train, _startup_info(args))

        assert events.index("eval:2") < events.index("prepare_rollout:3")
        assert "eval:3" not in events[: events.index("prepare_rollout:3")]


class TestFinalEval:
    async def test_the_last_rollout_is_always_evaluated_even_off_cadence(self, monkeypatch: pytest.MonkeyPatch):
        """The final point carries force=True because training is over and backpressure is
        free, but the cadence check has to reach it first: with num_rollout not a multiple
        of eval_interval, the final weights would otherwise never be measured."""
        events: list[str] = []
        args = _make_args(num_rollout=3, eval_interval=2)
        _install_driver_fakes(monkeypatch, args, events)

        await with_disposer(train_driver.train, _startup_info(args))

        assert [event for event in events if event.startswith("eval:")] == ["eval:0", "eval:1", "eval:2"]

    async def test_an_off_cadence_final_eval_follows_the_last_handoff(self, monkeypatch: pytest.MonkeyPatch):
        """The last rollout skips its handoff only when no final eval follows; an off-cadence
        final eval must still see the engine onloaded with the trained weights."""
        events: list[str] = []
        args = _make_args(num_rollout=3, eval_interval=2, offload_rollout=True)
        _install_driver_fakes(monkeypatch, args, events)

        await with_disposer(train_driver.train, _startup_info(args))

        final = events[events.index("actor_train:2") : events.index("eval:2")]
        assert final.index("onload_weights") < final.index("update_weights:2") < final.index("onload_kv")

    async def test_the_last_rollout_skips_the_handoff_without_an_eval(self, monkeypatch: pytest.MonkeyPatch):
        events: list[str] = []
        args = _make_args(num_rollout=3, offload_rollout=True)
        _install_driver_fakes(monkeypatch, args, events)

        await with_disposer(train_driver.train, _startup_info(args))

        assert "update_weights:1" in events
        assert "update_weights:2" not in events
        assert "onload_weights" not in events[events.index("actor_train:2") :]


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

        await with_disposer(train_driver.train, _startup_info(args))

        assert components.inference_controller.check_weights_calls == [
            dict(
                action="compare",
                allow_quant_error=True,
                selector="layers.0",
                skip_list=["lm_head", "embed_tokens"],
            )
        ]

    async def test_no_weight_comparison_without_the_flag(self, monkeypatch: pytest.MonkeyPatch):
        """The comparison reloads weights on every engine, so an ordinary run must never trigger it."""
        events: list[str] = []
        args = _make_args(check_weight_update_equal=False)
        components = _install_driver_fakes(monkeypatch, args, events)

        await with_disposer(train_driver.train, _startup_info(args))

        assert components.inference_controller.check_weights_calls == []


class TestKeepOldActor:
    async def test_keep_old_actor_at_interval_1_logs_a_warning_and_the_run_trains(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ):
        """The run starts as before; the warning says that this loop's old actor is one update behind."""
        events: list[str] = []
        args = _make_args(num_rollout=3, keep_old_actor=True)
        components = _install_driver_fakes(monkeypatch, args, events)

        with caplog.at_level(logging.WARNING, logger=train_driver.__name__):
            await with_disposer(train_driver.train, _startup_info(args))

        warnings = [record.getMessage() for record in caplog.records if record.name == train_driver.__name__]
        assert len(warnings) == 1
        assert warnings[0].startswith("--keep-old-actor with --update-weights-interval 1:")
        assert "one update older than the weights that generated it" in warnings[0]
        assert warnings[0].endswith("train_async.py without --fully-async keeps the two matched from a fresh start.")
        assert components.actor_model.trained == [0, 1, 2]

    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason=(
            "Known limit: this loop generates rollout N+1 after the update that follows train(N), and the "
            "Megatron actor's interval-1 queue gives train(N+1) the weights of the update before it"
        ),
    )
    async def test_old_actor_holds_the_weights_that_generated_each_rollout(self, monkeypatch: pytest.MonkeyPatch):
        """--keep-old-actor recomputes the ratio's denominator with old_actor: at every train step it must be
        the weights the engines served when that rollout's generation started."""
        events: list[str] = []
        args = _make_args(num_rollout=3, keep_old_actor=True)
        components = _install_driver_fakes(monkeypatch, args, events)
        weights = install_old_actor_weights(monkeypatch, train_driver, components, args)

        await with_disposer(train_driver.train, _startup_info(args))

        assert weights.denominators == weights.generators

    async def test_keep_old_actor_above_interval_1_is_matched_and_logs_no_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ):
        """This loop updates the engines after every train step, and above interval 1 the Megatron actor copies
        each update's weights to its old actor: the old actor is the generator of the next rollout."""
        events: list[str] = []
        args = _make_args(num_rollout=3, keep_old_actor=True, update_weights_interval=2)
        components = _install_driver_fakes(monkeypatch, args, events)
        weights = install_old_actor_weights(monkeypatch, train_driver, components, args)

        with caplog.at_level(logging.WARNING, logger=train_driver.__name__):
            await with_disposer(train_driver.train, _startup_info(args))

        assert not [record for record in caplog.records if record.name == train_driver.__name__]
        assert weights.denominators == weights.generators == [0, 1, 2]

    async def test_the_actor_holds_the_weights_that_generated_each_rollout(self, monkeypatch: pytest.MonkeyPatch):
        """Without --keep-old-actor the denominator comes from the actor, which generated the rollout."""
        events: list[str] = []
        args = _make_args(num_rollout=3)
        components = _install_driver_fakes(monkeypatch, args, events)
        weights = install_old_actor_weights(monkeypatch, train_driver, components, args)

        await with_disposer(train_driver.train, _startup_info(args))

        assert weights.denominators == weights.generators == [0, 1, 2]

    async def test_keep_old_actor_on_a_backend_without_an_old_actor_logs_no_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ):
        """Only the Megatron actor reads --keep-old-actor, so the warning has nothing to say on another backend."""
        events: list[str] = []
        args = _make_args(num_rollout=3, keep_old_actor=True)
        args.train_backend = "fsdp"
        components = _install_driver_fakes(monkeypatch, args, events)

        with caplog.at_level(logging.WARNING, logger=train_driver.__name__):
            await with_disposer(train_driver.train, _startup_info(args))

        assert not [record for record in caplog.records if record.name == train_driver.__name__]
        assert components.actor_model.trained == [0, 1, 2]

    @pytest.mark.parametrize("get_mismatch_metrics", [False, True])
    async def test_rollout_logprobs_get_the_warning_only_when_the_old_actor_still_scores(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, get_mismatch_metrics: bool
    ):
        """With --use-rollout-logprobs the Megatron actor runs its old actor only for --get-mismatch-metrics."""
        events: list[str] = []
        args = _make_args(
            num_rollout=3, keep_old_actor=True, use_rollout_logprobs=True, get_mismatch_metrics=get_mismatch_metrics
        )
        components = _install_driver_fakes(monkeypatch, args, events)

        with caplog.at_level(logging.WARNING, logger=train_driver.__name__):
            await with_disposer(train_driver.train, _startup_info(args))

        warnings = [record for record in caplog.records if record.name == train_driver.__name__]
        assert len(warnings) == int(get_mismatch_metrics)
        assert components.actor_model.trained == [0, 1, 2]


class TestCriticValuesHandoff:
    async def test_critic_outputs_reach_the_actor_and_are_released_after_training(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Critic value references reach actor training and remain live until it consumes them."""
        events: list[str] = []
        args = _make_args(num_rollout=1, use_critic=True)
        components = _install_driver_fakes(monkeypatch, args, events)
        store = FakeObjectStore()
        monkeypatch.setattr(object_store, "_INSTANCE", store)
        ref = store.put({"values": ["critic-values"]})
        values = [TrainStepOutput(outcome=TrainStepOutcome.NORMAL, values=ref)]
        components.critic_model.train_outputs[0] = values

        def consume_critic_values(external_data: list[TrainStepOutput]) -> None:
            assert external_data is values
            assert store.get(external_data[0].values).value == {"values": ["critic-values"]}

        components.actor_model.consume_external_data = consume_critic_values

        await with_disposer(train_driver.train, _startup_info(args))

        assert store.consumed == [ref]
        assert not store.contains(ref)


class TestApiServerWiring:
    async def test_api_server_receives_the_sync_driver_handles(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Only an enabled API server receives the live actor and inference controller handles."""
        started_with: list[dict[str, Any]] = []
        monkeypatch.setattr(placement_group, "start_api_server", lambda **kwargs: started_with.append(kwargs))
        disabled_events: list[str] = []
        disabled_args = _make_args(api_server_port=None)
        _install_driver_fakes(monkeypatch, disabled_args, disabled_events)
        await with_disposer(train_driver.train, _startup_info(disabled_args))
        assert started_with == []

        enabled_events: list[str] = []
        enabled_args = _make_args(api_server_port=8080)
        components = _install_driver_fakes(monkeypatch, enabled_args, enabled_events)
        await with_disposer(train_driver.train, _startup_info(enabled_args))

        assert len(started_with) == 1
        assert started_with[0]["trainer_models"] == {"actor": components.actor_model}
        assert started_with[0]["inference_controller"] is components.inference_controller
        assert started_with[0]["cell_operations"] is components.cell_operations


class TestCheckpointPublication:
    async def test_checkpoint_and_eval_share_the_completed_rollout_cadence(self, monkeypatch: pytest.MonkeyPatch):
        events: list[str] = []
        args = _make_args(num_rollout=40, save_interval=20, eval_interval=20, skip_eval_before_train=True)
        components = _install_driver_fakes(monkeypatch, args, events, num_rollout_per_epoch=100)

        await with_disposer(train_driver.train, _startup_info(args))

        assert components.actor_model.saved == [19, 39]
        assert [event for event in events if event.startswith("eval:")] == ["eval:19", "eval:39"]
        for rollout_id in components.actor_model.saved:
            assert (
                events.index(f"executor_save:{rollout_id}")
                < events.index(f"actor_save:{rollout_id}")
                < events.index(f"eval:{rollout_id}")
            )

    async def test_rollout_save_failure_does_not_publish_a_model_checkpoint(self, monkeypatch: pytest.MonkeyPatch):
        """A resumable model checkpoint must not precede its matching data progress."""
        events: list[str] = []
        args = _make_args(num_rollout=1, save_interval=20)
        components = _install_driver_fakes(monkeypatch, args, events)

        async def fail_rollout_save(rollout_id, *, save_subdir):
            raise OSError("rollout state write failed")

        components.rollout_executor.save = fail_rollout_save

        with pytest.raises(OSError, match="rollout state write failed"):
            await with_disposer(train_driver.train, _startup_info(args))

        assert components.actor_model.saved == []


class _ExportingCheckpointer:
    """Saves nothing and exports on every rollout, recording the calls the loop makes."""

    def __init__(self, context, export_root) -> None:
        self.context = context
        self.export_root = export_root
        self.calls: list = []

    def save_due(self, rollout_id: int) -> bool:
        return False

    def scheduled_save_due(self, rollout_id: int) -> bool:
        return False

    def exports_engine_weights(self, rollout_id: int) -> bool:
        return True

    async def after_train(self, rollout_id: int) -> None:
        self.calls.append(("after_train", rollout_id))

    async def engine_weights_export_dir(self, rollout_id: int) -> str:
        return f"{self.export_root}/{rollout_id}"

    async def after_update_weights(self, rollout_id: int) -> None:
        self.calls.append(("after_update_weights", rollout_id))

    async def close(self, succeeded: bool) -> None:
        self.calls.append(("close", succeeded))


class TestInstalledCheckpointer:
    async def test_an_installed_checkpointer_gets_the_trainers_and_drives_the_export(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ):
        """The last rollout updates the engines only for the export, which rides on that update."""
        events: list[str] = []
        installed: list[_ExportingCheckpointer] = []
        args = _make_args(num_rollout=1, custom_checkpointer_path="tests.fast.exporting_checkpointer")
        components = _install_driver_fakes(monkeypatch, args, events)

        def factory(factory_args, context):
            installed.append(_ExportingCheckpointer(context, tmp_path))
            return installed[-1]

        with function_registry.temporary("tests.fast.exporting_checkpointer", factory):
            await with_disposer(train_driver.train, _startup_info(args))

        (checkpointer,) = installed
        assert checkpointer.context.trainers == [components.actor_model]
        assert checkpointer.context.weights_exporter is components.actor_model
        assert "update_weights:0+export" in events
        assert checkpointer.calls == [("after_train", 0), ("after_update_weights", 0), ("close", True)]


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

        monkeypatch.setattr(train_driver, "maybe_start_api_server", lambda *args, **kwargs: close_api)
        monkeypatch.setattr(components.rollout_executor, "_dispose", final_audit)

        if audit_fails:
            with pytest.raises(RuntimeError, match="audit failed"):
                await with_disposer(train_driver.train, _startup_info(args))
        else:
            await with_disposer(train_driver.train, _startup_info(args))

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

        monkeypatch.setattr(train_driver, "create_components", fail_creation)
        with pytest.raises(RuntimeError, match="model creation failed"):
            await with_disposer(train_driver.train, _startup_info(args))

        assert events == ["executor_dispose", "inference_dispose"]

    async def test_train_disposes_all_created_component_controllers(self, monkeypatch: pytest.MonkeyPatch):
        """Every component the driver created must be disposed, or its watchers outlive the run."""
        events: list[str] = []
        args = _make_args(use_critic=True)
        _install_driver_fakes(monkeypatch, args, events)

        await with_disposer(train_driver.train, _startup_info(args))

        assert sorted(event for event in events if event.endswith("_dispose")) == [
            "actor_dispose",
            "critic_dispose",
            "executor_dispose",
            "inference_dispose",
        ]

    async def test_train_releases_its_worker_manager_after_component_disposal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The driver releases its own manager only after every component has been disposed."""
        events: list[str] = []
        args = _make_args(use_critic=True)
        manager = FakeWorkerManager(events)
        _install_driver_fakes(monkeypatch, args, events)

        def init_orchestration_script(_startup_info: ArgvOrchestratorStartupInfo, *, disposer: Any) -> None:
            disposer.add(partial(wiring.shutdown_worker_manager, manager.launched))

        monkeypatch.setattr(train_driver, "init_orchestration_script", init_orchestration_script)
        monkeypatch.setattr(ray_worker_manager.ray, "kill", manager.kill)

        await with_disposer(train_driver.train, _startup_info(args))

        assert manager.killed == [manager]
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

        await with_disposer(train_driver.train, _startup_info(args))

        assert trained_at_release == [(0, [0]), (1, [0, 1]), (2, [0, 1, 2])]
