from pathlib import Path

import pytest
from tests.e2e.ft import test_random_crash_fully_async__kill_train_rollout__dp2_cp2 as fully_async_entry
from tests.e2e.ft.conftest_ft import scenario_random_crash, scenario_random_crash_fully_async
from tests.e2e.ft.conftest_ft.modes import MODES, FTTestMode
from tests.fast.e2e.scenario_harness import SCENARIO_RUN_ID, ScenarioHarness, parse_fault_tolerance_args
from tests.utils.ft.launch import DETERMINISTIC_ENV_VARS, MEGATRON_PATH
from tests.utils.soak.core.config import SoakTailConfig, SoakTargetConfig
from tests.utils.soak.core.events import LaunchOutcome, SoakLaunchFinishedEvent
from tests.utils.soak.core.utils import API_SERVER_PORT, DATA_DIR
from tests.utils.soak.ft import fault_triggers
from tests.utils.soak.ft.actions.factory import create_cell_fault_forms
from tests.utils.soak.ft.types import ACTOR_CELL_TYPE, ROLLOUT_CELL_TYPE, FaultTrigger

from miles.utils.workers.types import ClusterBackend

_TRAIN_ONLY_MODE = "kill_train__dp2_cp2"
_ROLLOUT_ONLY_MODE = "kill_rollout__dp4"
_MIXED_MODE = "kill_train_rollout__dp2_cp2"
_FAKE_ROLLOUT_MODE = "kill_train__dp4_cp2__fake_rollout__moe_5layer"


@pytest.fixture
def harness(scenario_harness: ScenarioHarness, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ScenarioHarness:
    monkeypatch.setattr(scenario_random_crash, "prepare", scenario_harness.record_prepare)
    monkeypatch.setattr(
        scenario_random_crash, "materialize_cyclic_debug_rollout_data", lambda count: str(tmp_path / f"cyclic-{count}")
    )
    monkeypatch.setattr(fault_triggers, "assert_hook_evidence", scenario_harness.recorder("assert_hook_evidence"))
    monkeypatch.setattr(scenario_random_crash, "assert_healing", scenario_harness.recorder("assert_healing"))
    return scenario_harness


class TestTheSoakARandomCrashRunSchedules:
    def test_a_trainer_only_mode_soaks_only_actor_cells_at_the_trainer_cadence(self, harness: ScenarioHarness) -> None:
        """A rollout schedule in a trainer-only mode would draw targets the mode never made fault tolerant."""
        _run(_TRAIN_ONLY_MODE, seed=7, num_steps=9)

        (soak,) = harness.soaks
        runner_config = soak["runner_config"]
        assert runner_config.seed == 7
        assert runner_config.target_configs == {
            ACTOR_CELL_TYPE: SoakTargetConfig(expected_count=2, mean_interval_seconds=11.0)
        }
        assert runner_config.tail == SoakTailConfig.create(num_rollout=9)
        assert set(soak["forms"]) == {ACTOR_CELL_TYPE}

    def test_a_rollout_only_mode_expects_one_target_per_engine_at_the_rollout_cadence(
        self, harness: ScenarioHarness
    ) -> None:
        """The expected count is what the end-state check compares against, so it must be the engine count."""
        _run(_ROLLOUT_ONLY_MODE, seed=7, num_steps=9)

        (soak,) = harness.soaks
        assert soak["runner_config"].target_configs == {
            ROLLOUT_CELL_TYPE: SoakTargetConfig(expected_count=4, mean_interval_seconds=13.0)
        }
        assert set(soak["forms"]) == {ROLLOUT_CELL_TYPE}

    def test_a_mixed_mode_keeps_each_kind_on_its_own_count_and_cadence(self, harness: ScenarioHarness) -> None:
        """Swapping the two cadences or counts would soak each kind at the rate meant for the other."""
        _run(_MIXED_MODE, seed=7, num_steps=9)

        (soak,) = harness.soaks
        assert soak["runner_config"].target_configs == {
            ACTOR_CELL_TYPE: SoakTargetConfig(expected_count=2, mean_interval_seconds=11.0),
            ROLLOUT_CELL_TYPE: SoakTargetConfig(expected_count=4, mean_interval_seconds=13.0),
        }

    def test_the_forms_are_the_ones_of_the_resolved_triggers_for_this_backend(self, harness: ScenarioHarness) -> None:
        """Forms built for other triggers would inject faults the run was never configured to survive."""
        _run(_MIXED_MODE, seed=7, num_steps=9, requested_triggers=[FaultTrigger.TIMER])

        (soak,) = harness.soaks
        expected = create_cell_fault_forms(soak["config"], triggers=frozenset({FaultTrigger.TIMER}))
        assert {kind: [form.name for form in forms] for kind, forms in soak["forms"].items()} == {
            kind: [form.name for form in expected[kind]] for kind in (ACTOR_CELL_TYPE, ROLLOUT_CELL_TYPE)
        }

    def test_the_observer_watches_the_api_server_the_run_is_launched_with(self, harness: ScenarioHarness) -> None:
        """An observer polling another port would see no cells, and the soak would never draw a target."""
        _run(_MIXED_MODE, seed=7, num_steps=9)

        (soak,) = harness.soaks
        (launch,) = harness.launches
        observer = soak["observer"]
        assert observer.base_url == f"http://localhost:{API_SERVER_PORT}"
        assert int(launch.value_of("--api-server-port")) == API_SERVER_PORT
        assert {ACTOR_CELL_TYPE, ROLLOUT_CELL_TYPE} <= observer.cell_types


class TestOneRunIdentityAcrossTheScenario:
    def test_prepare_the_launch_and_the_soak_share_one_ray_submission(self, harness: ScenarioHarness) -> None:
        """A second default config would mint another submission id, and teardown would stop a job nobody ran."""
        _run(_TRAIN_ONLY_MODE, seed=7, num_steps=9)

        (soak,) = harness.soaks
        (launch,) = harness.launches
        (prepared,) = harness.prepared
        assert launch.config is soak["config"] is prepared["config"]
        assert launch.config.cluster_backend is ClusterBackend.RAY
        assert launch.config.ray_submission_id.startswith("miles-soak-")

    def test_the_dumps_and_evidence_of_the_run_sit_under_its_run_id(self, harness: ScenarioHarness) -> None:
        """Evidence written beside another run's dumps would be archived as that run's proof."""
        _run(_TRAIN_ONLY_MODE, seed=7, num_steps=9)

        (soak,) = harness.soaks
        (launch,) = harness.launches
        dump_dir = harness.dumps_root / SCENARIO_RUN_ID / f"random_crash_{_TRAIN_ONLY_MODE}"
        assert soak["dump_dir"] == dump_dir
        assert soak["evidence_dir"].parent == dump_dir.with_name(f"{dump_dir.name}-soak")
        assert soak["event_log"].path == soak["evidence_dir"] / "events.jsonl"
        assert Path(launch.value_of("--save-debug-event-data")).parent == dump_dir

    def test_a_trigger_subset_gets_a_dump_directory_of_its_own(self, harness: ScenarioHarness) -> None:
        """A timer-only rerun sharing the default name would refuse to start on the default run's dumps."""
        _run(_MIXED_MODE, seed=7, num_steps=9, requested_triggers=[FaultTrigger.TIMER])

        (soak,) = harness.soaks
        assert soak["dump_dir"].name == f"random_crash_timer_{_MIXED_MODE}"


class TestTheLaunchedTrainArguments:
    @pytest.mark.parametrize("mode_name", sorted(MODES))
    def test_every_mode_launches_arguments_the_fault_tolerance_parser_gate_accepts(
        self, harness: ScenarioHarness, mode_name: str
    ) -> None:
        """A mode whose generated args fail the real partial-target gate cannot start, whatever the soak checks."""
        mode = MODES[mode_name]

        hooks_unsupported = mode.has_real_rollout and mode.num_cells > mode.rollout_num_engines
        _run(mode_name, seed=7, num_steps=9, requested_triggers=[FaultTrigger.TIMER] if hooks_unsupported else None)

        (launch,) = harness.launches
        parsed = parse_fault_tolerance_args(launch.request.train_args)
        extra = ["rollout"] if mode.has_real_rollout and "rollout" not in mode.ft_components else []
        expected_components = [*mode.ft_components, *extra]
        if mode.has_real_rollout:
            expected_components.append("weight_update")
        assert parsed.ft_components == expected_components
        assert parsed.mini_ft_controller_enable
        if "train" in mode.ft_components:
            assert launch.value_of("--trainer-heartbeat-checker-first-wait") == "0"
        else:
            assert "--trainer-heartbeat-checker-first-wait" not in launch.argv
        if mode.has_real_rollout:
            assert launch.value_of("--eval-interval") == "9"
            assert "--skip-eval-before-train" in launch.argv
            assert launch.value_of("--eval-prompt-data") == "gsm8k"
            assert launch.value_of("--n-samples-per-eval-prompt") == "1"
            assert launch.value_of("--eval-max-response-len") == "200"
            assert launch.value_of("--eval-top-k") == "1"
        else:
            assert "--eval-interval" not in launch.argv
        assert not parsed.namespace.colocate
        assert "rollout" not in parsed.ft_components or parsed.partial_target_weight_update
        _assert_the_gpu_layout_is_the_modes(launch.request.num_gpus_per_node, parsed.namespace, mode=mode)

    def test_the_hook_forms_leave_out_the_all_gather_hook(self, harness: ScenarioHarness) -> None:
        """Every real-rollout random_crash topology is CP-only, so an all-gather hook fault would never fire."""
        _run(_MIXED_MODE, seed=7, num_steps=9, requested_triggers=[FaultTrigger.HOOK])

        (soak,) = harness.soaks
        expected = create_cell_fault_forms(
            soak["config"], triggers=frozenset({FaultTrigger.HOOK}), weight_update_all_gathers=False
        )
        assert {kind: [form.name for form in forms] for kind, forms in soak["forms"].items()} == {
            kind: [form.name for form in expected[kind]] for kind in (ACTOR_CELL_TYPE, ROLLOUT_CELL_TYPE)
        }

    def test_a_real_rollout_run_carries_the_hook_timeout_and_p2p_update(self, harness: ScenarioHarness) -> None:
        """Hook faults hold a weight update open, and the default timeout would fail it before the fault fires."""
        _run(_MIXED_MODE, seed=7, num_steps=9)

        (launch,) = harness.launches
        assert launch.value_of("--update-weights-timeout") == "600"
        assert launch.value_of("--update-weight-transfer-mode") == "p2p"
        assert "--sglang-remote-instance-weight-loader-start-seed-via-transfer-engine" in launch.argv
        assert launch.value_of("--num-rollout") == "9"
        assert launch.request.train_script.endswith("/train.py")

    def test_the_launch_carries_the_shared_eager_deterministic_environment(self, harness: ScenarioHarness) -> None:
        """A respawned cell recompiling under torch.compile can OOM, so every soak launch must run eager."""
        _run(_TRAIN_ONLY_MODE, seed=7, num_steps=9)

        (launch,) = harness.launches
        env = launch.request.extra_env_vars
        assert DETERMINISTIC_ENV_VARS.items() <= env.items()
        assert (env["TORCHDYNAMO_DISABLE"], env["RAY_DEDUP_LOGS"]) == ("1", "0")
        assert (env["MOONCAKE_PROTOCOL"], env["MC_FORCE_TCP"]) == ("tcp", "1")
        assert launch.request.megatron_path == MEGATRON_PATH
        assert launch.request.megatron_model_type == MODES[_TRAIN_ONLY_MODE].megatron_model_type

    def test_a_fake_rollout_run_trains_off_the_materialized_cyclic_data_without_hooks(
        self, harness: ScenarioHarness, tmp_path: Path
    ) -> None:
        """Without engines no update reaches a hook, and the data must cover every one of the steps."""
        _run(_FAKE_ROLLOUT_MODE, seed=7, num_steps=9)

        (launch,) = harness.launches
        (soak,) = harness.soaks
        assert launch.value_of("--load-debug-rollout-data") == f"{tmp_path / 'cyclic-9'}/{{rollout_id}}.pt"
        assert "--update-weights-timeout" not in launch.argv
        assert "--update-weight-transfer-mode" not in launch.argv
        assert "--sglang-remote-instance-weight-loader-start-seed-via-transfer-engine" not in launch.argv
        expected = create_cell_fault_forms(soak["config"], triggers=frozenset({FaultTrigger.TIMER}))
        assert [form.name for form in soak["forms"][ACTOR_CELL_TYPE]] == [
            form.name for form in expected[ACTOR_CELL_TYPE]
        ]

    def test_a_fully_async_run_launches_the_async_driver_under_a_name_of_its_own(
        self, harness: ScenarioHarness
    ) -> None:
        """The sync driver ignores --fully-async, so the soak would test a mode that never ran."""
        _run(_MIXED_MODE, seed=7, num_steps=9, fully_async=True)

        (launch,) = harness.launches
        (soak,) = harness.soaks
        assert launch.request.train_script.endswith("/train_async.py")
        assert "--fully-async" in launch.argv
        assert launch.value_of("--pause-generation-mode") == "in_place"
        assert launch.value_of("--trainer-heartbeat-checker-first-wait") == "0"
        assert launch.value_of("--eval-interval") == "9"
        assert "--skip-eval-before-train" in launch.argv
        assert launch.value_of("--eval-prompt-data") == "gsm8k"
        assert f"{DATA_DIR}/gsm8k/test.parquet" in launch.argv
        assert launch.value_of("--n-samples-per-eval-prompt") == "1"
        assert launch.value_of("--eval-max-response-len") == "200"
        assert launch.value_of("--eval-top-k") == "1"
        assert soak["dump_dir"].name == f"random_crash_fully_async_{_MIXED_MODE}"

    @pytest.mark.parametrize("fully_async", [False, True])
    def test_kubernetes_runs_carry_the_same_probe_grace_and_final_eval_as_ray(
        self, harness: ScenarioHarness, monkeypatch: pytest.MonkeyPatch, fully_async: bool
    ) -> None:
        """Without the zero first-wait and final eval, Kubernetes soaks end before a healed cell is ready again."""
        monkeypatch.setenv("MILES_SCRIPT_CLUSTER_BACKEND", ClusterBackend.KUBERNETES.value)
        monkeypatch.setenv("MILES_SCRIPT_NAMESPACE", "ci-test")
        _run(_MIXED_MODE, seed=7, num_steps=9, fully_async=fully_async)

        (launch,) = harness.launches
        assert launch.config.cluster_backend is ClusterBackend.KUBERNETES
        assert launch.value_of("--trainer-heartbeat-checker-first-wait") == "0"
        assert launch.value_of("--eval-interval") == "9"
        assert "--skip-eval-before-train" in launch.argv
        assert launch.value_of("--eval-prompt-data") == "gsm8k"
        assert f"{DATA_DIR}/gsm8k/test.parquet" in launch.argv
        assert launch.value_of("--n-samples-per-eval-prompt") == "1"
        assert launch.value_of("--eval-max-response-len") == "200"
        assert launch.value_of("--eval-top-k") == "1"

    def test_the_fully_async_entry_soaks_trainers_and_real_engines_through_the_async_driver(
        self, harness: ScenarioHarness
    ) -> None:
        """Killing an engine that keeps generating across updates is the fault only this entry can produce."""
        scenario_random_crash_fully_async.run_ci(fully_async_entry._MODE)

        (launch,) = harness.launches
        (soak,) = harness.soaks
        assert launch.request.train_script.endswith("/train_async.py")
        assert set(soak["runner_config"].target_configs) == {ACTOR_CELL_TYPE, ROLLOUT_CELL_TYPE}
        assert MODES[fully_async_entry._MODE].has_real_rollout

    def test_a_fully_async_fake_rollout_run_is_refused_before_anything_is_prepared(
        self, harness: ScenarioHarness
    ) -> None:
        """Training off recorded data proves nothing about generating while training, so it must not start."""
        with pytest.raises(AssertionError, match="fully-async soak"):
            _run(_FAKE_ROLLOUT_MODE, seed=7, num_steps=9, fully_async=True)

        assert harness.prepared == []
        assert harness.launches == []

    def test_hook_faults_with_more_trainer_cells_than_engines_are_refused_before_anything_is_prepared(
        self, harness: ScenarioHarness
    ) -> None:
        """A trainer cell that sends to no engine never reaches a weight-update hook, so its hook fault could only expire."""
        with pytest.raises(AssertionError, match="need every trainer cell to send weights to an engine"):
            _run("kill_train__dp4_cp2_tp2_pp2_ep2_etp2__moe_full", seed=7, num_steps=9)

        assert harness.prepared == []
        assert harness.launches == []

    def test_hook_faults_on_a_fake_rollout_run_are_refused_before_anything_is_prepared(
        self, harness: ScenarioHarness
    ) -> None:
        """No weight update ever reaches a hook without engines, so every hook fault could only expire."""
        with pytest.raises(AssertionError, match="hook-triggered faults"):
            _run(_FAKE_ROLLOUT_MODE, seed=7, num_steps=9, requested_triggers=[FaultTrigger.HOOK])

        assert harness.prepared == []
        assert harness.launches == []


class TestWhatTheSoakIsJudgedBy:
    def test_the_checkers_read_the_events_and_forms_of_this_soak(self, harness: ScenarioHarness) -> None:
        """Checking another event log or form set would pass a soak on evidence it never produced."""
        _run(_MIXED_MODE, seed=7, num_steps=9)

        (soak,) = harness.soaks
        events = soak["event_log"].events
        assert harness.checker_names == ["assert_hook_evidence", "assert_healing"]
        ((hook_args, hook_kwargs),) = harness.calls_of("assert_hook_evidence")
        assert hook_args == ()
        assert hook_kwargs == {"forms": soak["forms"], "events": events, "dump_dir": str(soak["dump_dir"])}
        ((healing_args, healing_kwargs),) = harness.calls_of("assert_healing")
        assert healing_args == (("train", "rollout"),)
        assert healing_kwargs["events"] == events
        assert healing_kwargs["forms"] is soak["forms"]
        assert healing_kwargs["context"] == f"random_crash {_MIXED_MODE}"

    def test_the_launch_outcome_is_recorded_in_the_soak_event_log(self, harness: ScenarioHarness) -> None:
        """The runner decides the soak ended from this event, so a launch that finished must be written there."""
        _run(_TRAIN_ONLY_MODE, seed=7, num_steps=9)

        (soak,) = harness.soaks
        (event,) = soak["event_log"].events
        assert isinstance(event, SoakLaunchFinishedEvent)
        assert (event.request_id, event.outcome, event.error) == (None, LaunchOutcome.FINISHED, None)

    def test_a_failed_launch_is_raised_recorded_and_never_graded(self, harness: ScenarioHarness) -> None:
        """A failed run must fail the soak rather than be graded as though it had trained."""
        harness.launch_error = RuntimeError("the job exited 1")

        with pytest.raises(RuntimeError, match="the job exited 1"):
            _run(_TRAIN_ONLY_MODE, seed=7, num_steps=9)

        (soak,) = harness.soaks
        (event,) = soak["event_log"].events
        assert event.outcome is LaunchOutcome.FAILED
        assert harness.checks == []

    def test_a_soak_that_injected_nothing_fails_the_real_healing_check(
        self, scenario_harness: ScenarioHarness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A run nothing was injected into proves no recovery, so the scenario must fail and not pass."""
        monkeypatch.setattr(scenario_random_crash, "prepare", scenario_harness.record_prepare)

        with pytest.raises(AssertionError, match="Soak proved too little"):
            _run(_TRAIN_ONLY_MODE, seed=7, num_steps=9, requested_triggers=[FaultTrigger.TIMER])


def _run(
    mode: str,
    *,
    seed: int,
    num_steps: int,
    fully_async: bool = False,
    requested_triggers: list[FaultTrigger] | None = None,
) -> None:
    scenario_random_crash.run_ci(
        mode=mode,
        seed=seed,
        num_steps=num_steps,
        trainer_crash_interval_seconds=11.0,
        rollout_crash_interval_seconds=13.0,
        fully_async=fully_async,
        requested_triggers=requested_triggers,
    )


def _assert_the_gpu_layout_is_the_modes(num_gpus_per_node: int, namespace: object, *, mode: FTTestMode) -> None:
    assert num_gpus_per_node == mode.train_gpus_per_node + mode.rollout_num_engines * mode.rollout_gpus_per_engine
    assert namespace.actor_num_gpus_per_node == mode.train_gpus_per_node
    assert namespace.actor_num_nodes == mode.train_num_nodes
    if mode.has_real_rollout:
        assert namespace.rollout_num_gpus == mode.total_rollout_gpus
        assert namespace.rollout_num_gpus_per_engine == mode.rollout_gpus_per_engine


# ============================ fault triggers ============================


class TestFaultTriggersOfTheFullyAsyncEntry:
    def test_the_fully_async_wrapper_passes_the_requested_triggers_through(self, harness: ScenarioHarness) -> None:
        """Dropping the option in the wrapper would silently soak the async driver with both triggers."""
        scenario_random_crash_fully_async.run_ci(fully_async_entry._MODE, requested_triggers=[FaultTrigger.TIMER])

        (soak,) = harness.soaks
        expected = create_cell_fault_forms(soak["config"], triggers=frozenset({FaultTrigger.TIMER}))
        assert {kind: [form.name for form in forms] for kind, forms in soak["forms"].items()} == {
            kind: [form.name for form in expected[kind]] for kind in soak["forms"]
        }
        assert soak["dump_dir"].name == f"random_crash_timer_fully_async_{fully_async_entry._MODE}"
        ((_hook_args, hook_kwargs),) = harness.calls_of("assert_hook_evidence")
        assert hook_kwargs["forms"] is soak["forms"]
