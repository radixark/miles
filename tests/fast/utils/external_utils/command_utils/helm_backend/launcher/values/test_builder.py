import pytest
import yaml
from tests.fast.utils.external_utils.command_utils.helm_backend.launcher.values.utils import (
    LAYOUT,
    SCALING,
    build_values_as_launched,
    engine,
    router,
    session_client,
    session_server,
    trainer,
)
from tests.fast.utils.workers.worker_provider.kubernetes.run_specs import _RELEASE, make_engine_spec, make_trainer_spec

from miles.utils.args.runtime import TrainerConfig
from miles.utils.external_utils.command_utils.helm_backend import naming
from miles.utils.external_utils.command_utils.helm_backend.launcher.values import builder
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.misc import LaunchPlan
from miles.utils.workers.connection_config import build_static_conn_config
from miles.utils.workers.serving.worker_config import ServeWorkerConfig
from miles.utils.workers.worker_spec import BaseSpec

_STAMP = "2026-08-12T09:00:00+00:00"


def _stamped(*components: str) -> LaunchPlan:
    return LAYOUT.model_copy(update=dict(restart_at=_STAMP, stamped_components=frozenset(components)))


class TestBuildValues:
    def test_keeps_everything_it_computes_under_one_key(self):
        """The infra values own every other top-level key, and a run must not be able to reach them."""
        assert list(build_values_as_launched([], LAYOUT, scaling=SCALING).as_values()) == ["run"]

    def test_records_the_run_id_the_run_directory_is_named_after(self):
        """The wrapper writes its exit file under this id, and the launcher polls the same path."""
        assert build_values_as_launched([], LAYOUT, scaling=SCALING).as_values()["run"]["id"] == "260101-000000-000"

    def test_hands_the_orchestrator_the_command_that_starts_the_run(self):
        """Nothing else launches training, so an empty orchestrator command is a run that never starts."""
        built = build_values_as_launched([], LAYOUT, scaling=SCALING).as_values()

        assert built["run"]["orchestrator"] == {"command": ["python", "train.py"]}

    def test_hands_the_chart_the_import_paths_the_run_adds(self):
        """The chart alone sets PYTHONPATH, so this key is a run's only way to put a tree on it."""
        plan = LAYOUT.model_copy(update={"extra_python_paths": ("/root/sglang/python", "/root/verifiers")})

        built = build_values_as_launched([], plan, scaling=SCALING).as_values()

        assert built["run"]["extraPythonPaths"] == ["/root/sglang/python", "/root/verifiers"]

    def test_a_run_that_adds_no_import_path_leaves_the_chart_its_own(self):
        """An empty list would still render a leading `:` onto every pod's PYTHONPATH."""
        assert "extraPythonPaths" not in build_values_as_launched([], LAYOUT, scaling=SCALING).as_values()["run"]

    def test_hands_the_orchestrator_the_restart_stamp_the_plan_carries(self):
        """This is the only path from the plan to the annotation whose change rolls the orchestrator pod."""
        built = build_values_as_launched([], _stamped(naming.ORCHESTRATOR_COMPONENT), scaling=SCALING).as_values()

        assert built["run"]["orchestrator"]["restartAt"] == _STAMP

    def test_an_orchestrator_the_launch_does_not_stamp_is_given_no_stamp(self):
        """A launch that carries a stamp for another component must not roll the orchestrator pod as well."""
        built = build_values_as_launched([], _stamped("rollout-executor"), scaling=SCALING).as_values()

        assert "restartAt" not in built["run"]["orchestrator"]

    def test_an_orchestrator_of_a_launch_that_restarts_nothing_is_given_no_stamp(self):
        """A stamp on an ordinary launch would roll the pods of every run that relaunches."""
        built = build_values_as_launched([], LAYOUT, scaling=SCALING).as_values()

        assert "restartAt" not in built["run"]["orchestrator"]

    def test_files_every_spec_under_its_own_section(self):
        """Each section renders a different workload kind, so a misfiled spec deploys the wrong shape."""
        built = build_values_as_launched([router(), engine(), trainer()], LAYOUT, scaling=SCALING).as_values()["run"]

        assert [entry["name"] for entry in built["staticWorkers"]] == ["inference-router-0"]
        assert [entry["name"] for entry in built["inferenceEngines"]] == ["inference-engine-0-0"]
        assert [entry["name"] for entry in built["trainerEngines"]] == ["trainer-engine-actor"]

    def test_deploys_nothing_for_a_spec_a_run_has_turned_off(self):
        """A session server the run disabled asks for no cells, and a pod for it would serve nobody."""
        built = build_values_as_launched([router(), session_server(num_cells=0)], LAYOUT, scaling=SCALING).as_values()[
            "run"
        ]

        assert [entry["name"] for entry in built["staticWorkers"]] == ["inference-router-0"]

    def test_leaves_the_addresses_of_a_disabled_spec_out_of_its_readers_commands(self):
        """A url of a pod nobody deploys would send every request of the run into a black hole."""
        built = build_values_as_launched([session_server(num_cells=0)], LAYOUT, scaling=SCALING).as_values()["run"]

        assert built["staticWorkers"] == []

    def test_gives_a_single_cell_pool_the_replica_count_it_asks_for(self):
        """An omitted count reads as an unmanaged field, and elastic then refuses to scale the pool_id at all."""
        built = build_values_as_launched(
            [engine(num_cells=1, gpus_per_engine=8), trainer(num_cells=1)], LAYOUT, scaling=SCALING
        ).as_values()

        assert built["run"]["inferenceEngines"][0]["replicas"] == 1
        assert built["run"]["trainerEngines"][0]["replicas"] == 1

    def test_gives_a_static_worker_one_instance_per_cell(self):
        """Two session servers are two addresses, and one statefulset pod could answer only one of them."""
        built = build_values_as_launched([session_server(num_cells=2)], LAYOUT, scaling=SCALING).as_values()["run"]

        assert built["staticWorkers"][0]["replicas"] == 2

    def test_addresses_each_static_cell_by_its_own_hostname(self):
        """The rollout executor resolves a list of session server urls, which pod zero cannot all be."""
        built = build_values_as_launched(
            [session_server(num_cells=2), session_client()], LAYOUT, scaling=SCALING
        ).as_values()["run"]
        command = built["staticWorkers"][1]["command"]

        assert command[-1] == (
            "http://r-miles-run-session-server-0.r-miles-run-session-server:8000,"
            "http://r-miles-run-session-server-1.r-miles-run-session-server:8000"
        )

    def test_sizes_an_engine_group_by_its_nodes(self):
        """A 32-gpu engine spans four 8-gpu nodes, which is four pods in one group."""
        built = build_values_as_launched([engine()], LAYOUT, scaling=SCALING).as_values()["run"]["inferenceEngines"][0]

        assert (built["replicas"], built["size"]) == (2, 4)
        assert built["resources"] == {"limits": {"nvidia.com/gpu": 8}}

    def test_binds_a_pod_own_listener_on_every_interface(self):
        """A pod has its own network namespace, so it need not guess which address it will get."""
        worker = build_values_as_launched([router()], LAYOUT, scaling=SCALING).as_values()["run"]["staticWorkers"][0]

        assert worker["command"][worker["command"].index("--host") + 1] == "0.0.0.0"

    def test_supervises_one_trainer_rank_per_gpu_in_the_pod(self):
        """A trainer worker is a rank, and a pod holding eight gpus has to run eight of them."""
        built = build_values_as_launched([trainer()], LAYOUT, scaling=SCALING).as_values()["run"]["trainerEngines"][0]

        assert built["command"][built["command"].index("--num-subprocesses") + 1] == "8"
        assert (built["replicas"], built["size"]) == (2, 2)

    def test_passes_the_sliced_config_to_every_served_worker(self):
        """A pod rebuilds its worker from the config its spec was sliced from rather than a pickled namespace."""
        spec = trainer()
        built = build_values_as_launched([spec], LAYOUT, scaling=SCALING).as_values()["run"]["trainerEngines"][0]

        assert built["command"][-2] == "--config"
        assert _served_config(built["command"]).args == spec.args.model_dump(mode="json")

    def test_serves_a_single_rank_trainer_without_a_supervisor(self):
        """One rank needs no supervisor, and adding one would bury its logs a level deeper."""
        built = build_values_as_launched([trainer(num_cells=1, gpus_per_cell=1)], LAYOUT, scaling=SCALING).as_values()[
            "run"
        ]

        assert "--num-subprocesses" not in built["trainerEngines"][0]["command"]

    def test_renames_ports_kubernetes_would_reject(self):
        """A port name may not hold an underscore and stops at fifteen characters."""
        built = build_values_as_launched([engine()], LAYOUT, scaling=SCALING).as_values()["run"]["inferenceEngines"][0]

        assert [port["name"] for port in built["ports"]] == ["primary", "dist-init", "engine-info-boo"]

    def test_a_served_pool_carries_only_the_thread_default(self):
        """A trainer worker's env depends on which worker it is, which no values entry can know."""
        built = build_values_as_launched([trainer()], LAYOUT, scaling=SCALING).as_values()["run"]["trainerEngines"][0]

        assert built["env"] == {"OMP_NUM_THREADS": "1"}
        assert "--config" in built["command"]

    def test_refuses_a_command_pool_whose_environment_depends_on_its_rank(self):
        """Such a value would be rendered once for the whole pool and then be wrong for every cell but one."""
        spec = engine().model_copy(update={"env_vars": lambda ctx: {"HOME_OF": str(ctx.cell_index)}})

        with pytest.raises(AssertionError, match="builds its environment out of the cell and worker"):
            build_values_as_launched([spec], LAYOUT, scaling=SCALING).as_values()

    def test_keeps_the_environment_a_command_pool_states_outright(self):
        """An engine's env is the same for every cell, so the chart may carry it."""
        built = build_values_as_launched([engine()], LAYOUT, scaling=SCALING).as_values()["run"]["inferenceEngines"][0]

        assert built["env"] == {"NVSHMEM_DISABLE_NCCL": "1", "OMP_NUM_THREADS": "1"}

    def test_omits_an_empty_environment(self):
        """An empty env block in the values would render an empty env list into the pod."""
        plan = LAYOUT.model_copy(update={"env": {"OMP_NUM_THREADS": "4"}})

        assert (
            "env"
            not in build_values_as_launched([router()], plan, scaling=SCALING).as_values()["run"]["staticWorkers"][0]
        )

    @pytest.mark.parametrize(
        "num_cpus_per_worker, spec_env, plan_update, expected",
        [
            pytest.param(0, {}, {}, "1", id="no-cpu"),
            pytest.param(0.4, {}, {}, "1", id="fraction"),
            pytest.param(2.5, {}, {}, "2", id="whole-cpus"),
            pytest.param(0.4, {"OMP_NUM_THREADS": "3"}, {}, "3", id="pool-env-wins"),
            pytest.param(0.4, {}, {"env": {"OMP_NUM_THREADS": "3"}}, None, id="run-env-wins"),
            pytest.param(0.4, {}, {"infra_env": {"OMP_NUM_THREADS": "3"}}, None, id="infra-env-wins"),
        ],
    )
    def test_gives_each_pool_the_thread_count_ray_would(self, num_cpus_per_worker, spec_env, plan_update, expected):
        """Ray caps an actor's OpenMP threads at its CPUs unless its env already sets them; an uncapped torch
        process takes every core of the node, and the ranks sharing it slow each other down many times over."""
        spec = router().model_copy(
            update={
                "env_vars": lambda ctx: spec_env,
                "fixed_scheduling": router().fixed_scheduling.model_copy(
                    update={"num_cpus_per_worker": num_cpus_per_worker}
                ),
            }
        )
        plan = LAYOUT.model_copy(update=plan_update)

        built = build_values_as_launched([spec], plan, scaling=SCALING).as_values()["run"]["staticWorkers"][0]

        assert built.get("env", {}).get("OMP_NUM_THREADS") == expected

    def test_rejects_a_cell_that_is_not_a_whole_number_of_nodes(self):
        """Such a cell would leave its trailing ranks with no pod to run in."""
        spec = engine().model_copy(
            update={
                "fixed_scheduling": engine().fixed_scheduling.model_copy(
                    update={"num_workers_per_cell": 3, "num_gpu_slots_per_worker": 5}
                )
            }
        )

        with pytest.raises(AssertionError, match="whole number"):
            build_values_as_launched([spec], LAYOUT, scaling=SCALING).as_values()


class TestServedWorkerBootstrap:
    def test_oversized_served_payload_is_rejected_before_installation(self) -> None:
        """Serve commands reject configs that a Linux pod cannot exec as one argument."""
        spec = trainer(num_cells=1, gpus_per_cell=1)
        spec = spec.model_copy(update={"args": TrainerConfig.model_construct(env_report="x" * 131072)})

        with pytest.raises(AssertionError, match="ServeWorkerConfig.*bytes in one command argument"):
            build_values_as_launched([spec], LAYOUT, scaling=SCALING)

    def test_names_the_spec_the_pod_has_to_rebuild(self):
        """A served pod constructs its worker from the spec, which its command is the only record of."""
        command = build_values_as_launched(
            [trainer(num_cells=1, gpus_per_cell=1)], LAYOUT, scaling=SCALING
        ).as_values()["run"]["trainerEngines"][0]["command"]

        assert _served_config(command).worker_type == trainer().worker_type

    def test_hands_the_pod_the_static_connections_the_launcher_rendered(self):
        """The pod no longer parses the run's argv, so the statically addressed pools reach it only here."""
        specs = [router(), trainer(num_cells=1, gpus_per_cell=1)]
        command = build_values_as_launched(specs, LAYOUT, scaling=SCALING).as_values()["run"]["trainerEngines"][0][
            "command"
        ]

        assert _served_config(command).static_connections == build_static_conn_config(specs=specs, scaling=SCALING)

    def test_supervises_a_shared_pod_into_the_ranks_its_spec_packs_there(self):
        """The ranks of one pod run the same command, and only the supervisor knows how many to start."""
        command = build_values_as_launched(
            [trainer(num_cells=1, gpus_per_cell=8)], LAYOUT, scaling=SCALING
        ).as_values()["run"]["trainerEngines"][0]["command"]

        assert command[command.index("--num-subprocesses") + 1] == "8"

    def test_a_supervised_pod_runs_the_single_rank_serve_command_behind_its_separator(self):
        """Everything after the separator is what each rank runs, so it must be the pod's whole serve command."""
        supervised = build_values_as_launched(
            [trainer(num_cells=1, gpus_per_cell=8)], LAYOUT, scaling=SCALING
        ).as_values()["run"]["trainerEngines"][0]["command"]
        single = build_values_as_launched(
            [trainer(num_cells=1, gpus_per_cell=1)], LAYOUT, scaling=SCALING
        ).as_values()["run"]["trainerEngines"][0]["command"]

        assert supervised[supervised.index("--") + 1 :] == single


class TestObjectNames:
    def test_every_pool_entry_carries_the_object_name_the_chart_must_render(self):
        """The chart computes no names, so an entry without one renders an object called nothing."""
        built = build_values_as_launched([router(), engine(), trainer()], LAYOUT, scaling=SCALING).as_values()["run"]

        assert built["staticWorkers"][0]["objectName"] == "r-miles-run-inference-router-0"
        assert built["inferenceEngines"][0]["objectName"] == "r-miles-run-inference-engine-0-0"
        assert built["trainerEngines"][0]["objectName"] == "r-miles-run-trainer-engine-actor"

    def test_the_fixed_components_are_named_whether_or_not_they_are_enabled(self):
        """A schema-required field the launcher only sometimes writes would refuse half the runs."""
        assert build_values_as_launched([], LAYOUT, scaling=SCALING).as_values()["run"]["objectNames"] == {
            "orchestrator": "r-miles-run-orchestrator",
            "platformRead": "r-miles-run-platform-read",
            "platformReadDelete": "r-miles-run-platform-read-delete",
            "mooncakeMaster": "r-miles-run-mooncake-master",
            "colocatePairing": "r-miles-run-colocate-pairing",
            "uninstall": "r-miles-run-uninstall",
            "uninstallManifest": "r-miles-run-uninstall-manifest",
        }

    def test_leaves_the_self_uninstall_section_to_the_chart(self):
        """The chart default arms it and a user values file may turn it off; the launcher has no say."""
        assert "autoUninstall" not in build_values_as_launched([], LAYOUT, scaling=SCALING).as_values()["run"]


class TestADeploymentWithoutTheOrchestrationScript:
    @staticmethod
    def _plan() -> LaunchPlan:
        return LAYOUT.model_copy(update=dict(state_file="", orchestrator_command=[], mooncake_plan=None))

    def test_renders_no_orchestrator_command_so_the_chart_installs_no_orchestrator(self):
        """A trainer release starts no training, so an orchestrator pod in it would run a second run."""
        built = build_values_as_launched([trainer()], self._plan(), scaling=SCALING).as_values()["run"]

        assert built["orchestrator"] == {"command": []}

    def test_names_no_exit_file_because_this_release_reaches_no_verdict(self):
        """Only the release carrying the orchestration script has a training outcome to publish."""
        built = build_values_as_launched([trainer()], self._plan(), scaling=SCALING).as_values()["run"]

        assert "stateFile" not in built

    def test_disarms_the_self_uninstall_job(self):
        """Nothing here ever finishes, so an armed uninstall could only fire on a healthy deployment."""
        built = build_values_as_launched([trainer()], self._plan(), scaling=SCALING).as_values()["run"]

        assert built["autoUninstall"] == {"enabled": False}

    def test_refuses_an_exit_file_without_the_script_that_writes_it(self):
        """A watched file nobody writes makes the launcher wait for a verdict that never comes."""
        with pytest.raises(AssertionError, match="orchestration script"):
            build_values_as_launched(
                [trainer()], LAYOUT.model_copy(update=dict(orchestrator_command=[])), scaling=SCALING
            )

    def test_refuses_the_script_without_the_exit_file_it_publishes(self):
        """The launcher learns the run's outcome by reading that file, so the pair is inseparable."""
        with pytest.raises(AssertionError, match="orchestration script"):
            build_values_as_launched([trainer()], LAYOUT.model_copy(update=dict(state_file="")), scaling=SCALING)


class TestRelaunching:
    def test_relaunching_the_same_run_writes_byte_identical_values(self):
        """helm upgrade replaces an object in place only while its name is unchanged."""
        specs = [router(), engine(), trainer()]

        first = yaml.safe_dump(build_values_as_launched(specs, LAYOUT, scaling=SCALING).as_values(), sort_keys=True)
        second = yaml.safe_dump(build_values_as_launched(specs, LAYOUT, scaling=SCALING).as_values(), sort_keys=True)

        assert first == second


class TestDecidedAddresses:
    def test_a_command_reading_another_pool_gets_the_final_host_and_port(self):
        """Nothing expands a placeholder inside a container command, so the address is baked in."""
        built = build_values_as_launched(
            [session_server(num_cells=1), session_client()], LAYOUT, scaling=SCALING
        ).as_values()["run"]

        assert built["staticWorkers"][1]["command"][-1] == (
            "http://r-miles-run-session-server-0.r-miles-run-session-server:8000"
        )

    def test_only_a_statically_addressed_pool_is_in_the_address_book(self):
        """A pool's pods are named by its workload controller, so the launcher decides no address for it."""
        specs = [router(), engine(), trainer()]

        assert sorted(builder._compute_addresses(specs, "r", scaling=SCALING)) == ["inference-router-0"]


class TestRanksPerPod:
    def test_the_supervisor_starts_the_ranks_the_provider_will_look_for(self):
        """The provider fans a pod out into the ranks its own command started, so the two cannot drift."""
        spec = make_trainer_spec(num_workers_per_cell=24, num_gpus_per_node=8)

        assert _launched_workers_per_pod(spec) == spec.scheduling(SCALING).workers_per_pod()

    def test_an_engine_pod_runs_one_command_and_therefore_holds_one_rank(self):
        """An engine pod is a single server process spanning its gpus, whatever its spec counts as a worker."""
        spec = make_engine_spec()

        assert _launched_workers_per_pod(spec) == 1
        assert spec.scheduling(SCALING).workers_per_pod() == 1


class TestPodsPerCell:
    def test_the_chart_deploys_the_pods_the_provider_expects_to_observe(self):
        """A cell rendered into fewer pods than the provider counts would never look complete."""
        spec = make_trainer_spec(num_workers_per_cell=24, num_gpus_per_node=8)

        assert _rendered_pods_per_cell(spec) == spec.scheduling(SCALING).pods_per_cell()

    def test_a_cell_of_one_pod_is_rendered_without_a_size(self):
        """The chart's default is a single pod, and both sides have to read that absence the same way."""
        spec = make_engine_spec()

        assert _rendered_pods_per_cell(spec) == spec.scheduling(SCALING).pods_per_cell() == 1


def _served_config(command: list[str]) -> ServeWorkerConfig:
    return ServeWorkerConfig.model_validate_json(command[command.index("--config") + 1])


def _launched_workers_per_pod(spec: BaseSpec) -> int:
    command = _rendered_entry(spec)["command"]
    if "--num-subprocesses" not in command:
        return 1
    return int(command[command.index("--num-subprocesses") + 1])


def _rendered_pods_per_cell(spec: BaseSpec) -> int:
    return _rendered_entry(spec).get("size", 1)


def _rendered_entry(spec: BaseSpec) -> dict:
    values = build_values_as_launched(
        [spec],
        LaunchPlan(
            run_id="260101-000000-000",
            state_file="/cluster-storage/miles_data/miles-runs/run/state/orchestrator-260101-000000-000001.state",
            release=_RELEASE,
            namespace="rl",
            orchestrator_command=["python", "train.py"],
            worker_argv=[],
        ),
        scaling=SCALING,
    ).as_values()
    return next(
        entry
        for section in ("trainerEngines", "inferenceEngines", "staticWorkers")
        for entry in values["run"][section]
        if entry["poolId"] == spec.name
    )
