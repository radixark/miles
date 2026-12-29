import shlex
from typing import Any, Self

import pydantic
import pytest
from tests.fast.utils.external_utils.command_utils.helm_backend.launcher.values.utils import (
    LAYOUT,
    SCALING,
    build_values_as_launched,
    engine,
    router,
    session_server,
    trainer,
)

from miles.ray.specs.rollout import ROLLOUT_EXECUTOR_POOL_ID
from miles.utils.args.configs.scaling import ScalingConfig
from miles.utils.args.runtime_base import BaseLeafConfig
from miles.utils.external_utils.command_utils.helm_backend.launcher.values import placeholders, pool_entry
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.colocate_placement import ColocatePlacement
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.helm_values_types import PortEntry
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.misc import LaunchPlan
from miles.utils.workers.connection_config import StaticConnConfig
from miles.utils.workers.types import KubernetesColocateMode, PlatformAccess
from miles.utils.workers.worker_spec import BaseSpec, SchedulingSpec

STAMP = "2026-08-12T09:00:00+00:00"

RESTARTED_LAYOUT = LAYOUT.model_copy(
    update=dict(restart_at=STAMP, stamped_components=frozenset({ROLLOUT_EXECUTOR_POOL_ID}))
)


class _UnlaunchableSpec(BaseSpec):
    args: Any = None

    @classmethod
    def slice_configs(cls, args: Any) -> list[Any]:
        return [args]

    @classmethod
    def create(cls, config: Any) -> Self:
        raise NotImplementedError(f"{cls.__name__} is built directly by the test that uses it")

    def scheduling(self, scaling: ScalingConfig) -> SchedulingSpec:
        return SchedulingSpec.single(num_gpus_per_worker=0)


class _NotedArgs(BaseLeafConfig):
    note: str


def _unprepared_trainer_command(spec: BaseSpec) -> list[str]:
    return build_values_as_launched([spec], LAYOUT, scaling=SCALING).as_values()["run"]["trainerEngines"][0]["command"]


PREPARE_CMD = "mkdir -p /scratch/dataset && rsync -a /cluster-storage/dataset/ /scratch/dataset"

PREPARE_LAYOUT = LaunchPlan(
    run_id="260101-000000-000",
    state_file="/cluster-storage/miles_data/miles-runs/run/state/orchestrator-260101-000000-000001.state",
    release="r",
    namespace="rl",
    orchestrator_command=["python", "train.py"],
    worker_argv=["--foo", "bar"],
    prepare_cmd={"trainer": PREPARE_CMD},
)


def _prepared(section: str, spec: BaseSpec) -> list[str]:
    return build_values_as_launched([spec], PREPARE_LAYOUT, scaling=SCALING).as_values()["run"][section][0]["command"]


class TestBuildEntry:
    def test_refuses_a_spec_with_no_launch_mechanism(self):
        """A pool without a command or RPC server cannot launch a worker."""
        spec = _UnlaunchableSpec(name="unsupported-worker", port_infos=[])

        with pytest.raises(AssertionError, match="neither launched by a command nor served over rpc"):
            pool_entry.build_entry(
                spec,
                plan=LAYOUT,
                addresses={},
                placement=ColocatePlacement(),
                static_connections=StaticConnConfig(),
                scaling=SCALING,
            )

    def test_refuses_to_build_an_entry_for_a_spec_that_wants_no_cell(self):
        """Every entry renders at least one pod, so a zero-cell spec reaching conversion is a silent deploy."""
        with pytest.raises(AssertionError, match="cells"):
            pool_entry.build_entry(
                session_server(num_cells=0),
                plan=LAYOUT,
                addresses={},
                placement=ColocatePlacement(),
                static_connections=StaticConnConfig(),
                scaling=SCALING,
            )

    def test_points_a_master_port_at_the_group_leader(self):
        """A rank cannot know its leader's address until it is scheduled, but kubelet does."""
        command = build_values_as_launched([engine()], LAYOUT, scaling=SCALING).as_values()["run"]["inferenceEngines"][
            0
        ]["command"]

        assert command[command.index("--dist-init-addr") + 1] == f"{placeholders.LEADER_ADDRESS_PLACEHOLDER}:9000"

    def test_renders_a_sub_node_gpu_sentinel_in_the_pool_environment(self) -> None:
        """An environment value derived from the assigned base GPU must remain a kubelet variable."""
        spec = engine(num_cells=2, gpus_per_engine=4).model_copy(
            update={"env_vars": lambda context: {"BASE_GPU": str(context.gpu_ids[0])}}
        )
        layout = LAYOUT.model_copy(update={"colocate_mode": KubernetesColocateMode.PAIRING})

        entry = build_values_as_launched(
            [spec, trainer(num_cells=1, gpus_per_cell=8)], layout, scaling=SCALING
        ).as_values()["run"]["inferenceEngines"][0]

        assert entry["env"]["BASE_GPU"] == placeholders._BASE_GPU_ID_PLACEHOLDER


class TestPortEntry:
    @pytest.mark.parametrize("name", ["9000", "bad_name", "trailing-"])
    def test_refuses_a_name_that_is_not_an_iana_service_name(self, name: str):
        """The chart writes these straight into containerPort names, and the api server rejects the rest."""
        with pytest.raises(pydantic.ValidationError, match="String should match pattern"):
            PortEntry(name=name, port=9000)

    def test_accepts_the_names_the_launcher_computes(self):
        """A name compute_port_name produced must never be turned away by the model that carries it."""
        assert PortEntry(name="engine-info-boo", port=9000).name == "engine-info-boo"


class TestPrepareCmd:
    def test_a_trainer_runs_the_command_before_it_starts(self):
        """Every trainer rank reads the dataset every step, and the shared filesystem cannot serve that."""
        command = _prepared("trainerEngines", trainer())

        assert command[:2] == ["bash", "-c"]
        assert command[2].startswith(f"{PREPARE_CMD} && exec ")

    def test_an_engine_is_launched_without_the_command(self):
        """An sglang engine loads weights the trainer sends it, so the copy would move gigabytes nothing reads."""
        command = _prepared("inferenceEngines", engine())

        assert command[:2] != ["bash", "-c"]
        assert "/scratch/dataset" not in " ".join(command)

    def test_a_static_worker_is_launched_without_the_command(self):
        """A router holds no data of its own, and the copy would only delay the run's first request."""
        command = _prepared("staticWorkers", router())

        assert command[:2] != ["bash", "-c"]
        assert "/scratch/dataset" not in " ".join(command)

    def test_a_trainer_keeps_the_command_it_would_have_run(self):
        """The preparation prefixes the launch; a rewritten command would start the wrong worker."""
        command = _prepared("trainerEngines", trainer())

        assert command[2].endswith(shlex.join(_unprepared_trainer_command(trainer())))

    def test_quotes_the_command_it_wraps(self):
        """An argument carrying json or spaces would otherwise be re-split by the shell that runs the pair."""
        spec = trainer(num_cells=1, gpus_per_cell=8).model_copy(update={"args": _NotedArgs(note='a "b" c')})

        command = _prepared("trainerEngines", spec)

        assert shlex.split(command[2].split(" && exec ", 1)[1]) == _unprepared_trainer_command(spec)

    def test_refuses_a_trainer_whose_pods_can_share_a_node(self):
        """Two pods of one node would run the copy against the same node-local path at the same time."""
        with pytest.raises(AssertionError, match="can land on one node"):
            build_values_as_launched(
                [trainer(num_cells=1, gpus_per_cell=4)], PREPARE_LAYOUT, scaling=SCALING
            ).as_values()

    def test_accepts_a_trainer_that_takes_whole_nodes(self):
        """A pod holding every gpu of its node is the only pod there, so the copy cannot race itself."""
        command = _prepared("trainerEngines", trainer(num_cells=1, gpus_per_cell=8))

        assert command[:2] == ["bash", "-c"]

    def test_a_run_that_prepares_nothing_leaves_every_command_alone(self):
        """Most runs read from the shared filesystem directly, and a bash wrapper would hide their exit codes."""
        command = build_values_as_launched([trainer()], LAYOUT, scaling=SCALING).as_values()["run"]["trainerEngines"][
            0
        ]["command"]

        assert command[:2] != ["bash", "-c"]


class TestTheRestartStamp:
    @staticmethod
    def _entry(spec: BaseSpec, *, plan: LaunchPlan) -> dict:
        return build_values_as_launched([spec], plan, scaling=SCALING).as_values()["run"]["staticWorkers"][0]

    @staticmethod
    def _executor() -> BaseSpec:
        return router().model_copy(update={"name": ROLLOUT_EXECUTOR_POOL_ID})

    def test_a_pool_the_launch_replaces_carries_the_stamp(self):
        """This is the only path from the plan to the annotation whose change rolls the executor pod."""
        assert self._entry(self._executor(), plan=RESTARTED_LAYOUT)["restartAt"] == STAMP

    def test_a_pool_the_launch_does_not_replace_carries_none(self):
        """Stamping any other pool would roll pods this launch promises to keep alive."""
        assert "restartAt" not in self._entry(router(), plan=RESTARTED_LAYOUT)

    def test_an_ordinary_launch_stamps_no_pool_at_all(self):
        """A stamp appearing without a restart would roll the executor of every run that relaunches."""
        assert "restartAt" not in self._entry(self._executor(), plan=LAYOUT)

    def test_stamping_a_pool_whose_template_renders_no_annotation_is_refused(self):
        """The engine template carries no annotation, so a stamp there rolls nothing while the launch believes it did."""
        plan = LAYOUT.model_copy(update=dict(restart_at=STAMP, stamped_components=frozenset({"inference-engine-0-0"})))

        with pytest.raises(AssertionError, match="renders a restart stamp"):
            build_values_as_launched([engine()], plan, scaling=SCALING).as_values()

    def test_stamping_a_trainer_pool_is_refused(self):
        """A trainer pool a hot restart promises to keep alive must never be handed a stamp at all."""
        plan = LAYOUT.model_copy(update=dict(restart_at=STAMP, stamped_components=frozenset({"trainer-engine-actor"})))

        with pytest.raises(AssertionError, match="renders a restart stamp"):
            build_values_as_launched([trainer()], plan, scaling=SCALING).as_values()


class TestTheAccountAPoolRunsUnder:
    def test_a_pool_that_only_reads_the_platform_gets_the_account_that_may_read_it(self):
        """Only these workers reconcile against pods, and the namespace default cannot list one."""
        spec = session_server(num_cells=1).model_copy(update={"platform_access": PlatformAccess.READ})

        entry = build_values_as_launched([spec], LAYOUT, scaling=SCALING).as_values()["run"]["staticWorkers"][0]

        assert entry["serviceAccountName"] == "r-miles-run-platform-read"

    def test_a_pool_that_also_deletes_platform_pods_gets_the_account_that_may_delete_them(self):
        """A trainer controller suspends cells by deleting pods and must retain that existing capability."""
        spec = session_server(num_cells=1).model_copy(update={"platform_access": PlatformAccess.READ_DELETE})

        entry = build_values_as_launched([spec], LAYOUT, scaling=SCALING).as_values()["run"]["staticWorkers"][0]

        assert entry["serviceAccountName"] == "r-miles-run-platform-read-delete"

    def test_every_other_pool_stays_on_the_namespace_default(self):
        """An engine talks to no api server, and an account it never needs is one it could misuse."""
        entry = build_values_as_launched([session_server(num_cells=1)], LAYOUT, scaling=SCALING).as_values()["run"][
            "staticWorkers"
        ][0]

        assert "serviceAccountName" not in entry

    def test_refuses_a_pool_whose_template_renders_no_account_at_all(self):
        """The engine template ignores the key, so the pod would run on the default and 403 far from here."""
        spec = engine(num_cells=1, gpus_per_engine=8).model_copy(update={"platform_access": PlatformAccess.READ})

        with pytest.raises(AssertionError, match="renders a service account"):
            build_values_as_launched([spec], LAYOUT, scaling=SCALING).as_values()


class TestSplitTrainerMooncakeSegmentEnv:
    def test_split_ft_trainer_controller_receives_kubernetes_segment_bounds_in_env(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ):
        """A split K8s FT trainer controller reports its pod segment bounds to primary via env."""
        from megatron.training import arguments as megatron_arguments
        from tests.fast.fixtures.args_fixtures import parse_megatron_test_config
        from tests.fast.utils.external_utils.command_utils.helm_backend.launcher.values.test_misc import (
            RUN_CHART_DIR,
            _written,
        )

        from miles.ray.specs.train import TrainerControllerSpec, TrainerSpec
        from miles.utils.external_utils.command_utils.helm_backend.launcher.values.misc import (
            InfraInfo,
            pod_environment,
        )
        from miles.utils.object_store_config import (
            MOONCAKE_TRAINER_MAX_SEGMENTS_PER_CELL_ENV,
            MOONCAKE_TRAINER_TOTAL_SEGMENTS_ENV,
            mooncake_trainer_segment_env,
        )

        monkeypatch.setattr(megatron_arguments, "get_device_arch_version", lambda: 10)
        args = parse_megatron_test_config(
            "--cluster-backend",
            "kubernetes",
            "--deploy-component",
            "trainer",
            "--run-uuid",
            "0123456789abcdef",
            "--object-store-backend",
            "mooncake",
            "--mooncake-store-init-kwargs",
            '{"master_server_address": "master:50051"}',
            "--use-fault-tolerance",
            "--ft-components",
            "train",
            "--use-dynamic-batch-size",
            "--max-tokens-per-gpu",
            "1024",
            "--trainer-init-expected-num-cells",
            "2",
            "--actor-num-nodes",
            "4",
            "--actor-num-gpus-per-node",
            "8",
            "--tensor-model-parallel-size",
            "8",
            "--pipeline-model-parallel-size",
            "2",
            "--num-layers",
            "2",
            "--num-attention-heads",
            "8",
            "--mooncake-replica-num",
            "3",
        )
        [spec] = [TrainerControllerSpec.create(cfg) for cfg in TrainerControllerSpec.slice_configs(args)]
        trainer_spec = TrainerSpec.create(spec.args)
        plan = LAYOUT.model_copy(update={"orchestrator_command": [], "state_file": ""})
        scaling = ScalingConfig.slice_from(args)
        initial = build_values_as_launched([spec, trainer_spec], plan, scaling=scaling).run
        expanded = build_values_as_launched(
            [spec, trainer_spec], plan, scaling=scaling.model_copy(update={"actor_num_nodes": 6})
        ).run

        assert initial.trainer_engines[0].replicas == 2
        assert expanded.trainer_engines[0].replicas == 3
        assert initial.static_workers == expanded.static_workers
        [entry] = initial.static_workers
        for key, expected in mooncake_trainer_segment_env(total_segments=4, max_segments_per_cell=2).items():
            assert entry.env is not None and entry.env[key] == expected

        # Helm's infra.env wins over run.env. Neither inherits a launcher-only variable.
        key = "MOONCAKE_GLOBAL_SEGMENT_SIZE"
        monkeypatch.setenv(key, "0")
        assert build_values_as_launched([spec], plan, scaling=scaling).run.static_workers == [entry]
        zero_plan = plan.model_copy(update={"infra_env": {key: "0"}, "env": {key: "1gb"}})
        monkeypatch.delenv(key)
        [zero_entry] = build_values_as_launched([spec], zero_plan, scaling=scaling).run.static_workers
        assert zero_entry.env[MOONCAKE_TRAINER_TOTAL_SEGMENTS_ENV] == "0"
        assert zero_entry.env[MOONCAKE_TRAINER_MAX_SEGMENTS_PER_CELL_ENV] == "0"

        values = _written(tmp_path, {"run": {"env": {key: "0"}}})
        infra, run_env = InfraInfo.load_with_run_env(RUN_CHART_DIR, [values])
        from_file = plan.model_copy(update={"values_run_env": run_env, "infra_env": infra.env or {}})
        [file_entry] = build_values_as_launched([spec], from_file, scaling=scaling).run.static_workers
        assert file_entry.env[MOONCAKE_TRAINER_TOTAL_SEGMENTS_ENV] == "0"
        assert pod_environment(env={key: "1gb"}, infra_env={}, values_run_env=run_env)[key] == "1gb"

        client = TrainerControllerSpec.create(
            spec.args.model_copy(
                update={
                    "mooncake_store_init_kwargs": {"master_server_address": "master:50051", "global_segment_size": 0}
                }
            )
        )
        [client_entry] = build_values_as_launched([client], plan, scaling=scaling).run.static_workers
        assert client_entry.env[MOONCAKE_TRAINER_TOTAL_SEGMENTS_ENV] == "0"
        assert client_entry.env[MOONCAKE_TRAINER_MAX_SEGMENTS_PER_CELL_ENV] == "0"

        unsplit = parse_megatron_test_config("--cluster-backend", "kubernetes")
        [unsplit_spec] = [TrainerControllerSpec.create(cfg) for cfg in TrainerControllerSpec.slice_configs(unsplit)]
        unsplit_entry = pool_entry.build_entry(
            unsplit_spec,
            plan=LAYOUT,
            addresses={},
            placement=ColocatePlacement(),
            static_connections=StaticConnConfig(),
            scaling=ScalingConfig.slice_from(unsplit),
        )
        assert MOONCAKE_TRAINER_TOTAL_SEGMENTS_ENV not in (unsplit_entry.env or {})
        assert MOONCAKE_TRAINER_MAX_SEGMENTS_PER_CELL_ENV not in (unsplit_entry.env or {})
