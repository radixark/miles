from __future__ import annotations

from miles.utils.args.configs.scaling import ScalingConfig
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.misc import (
    INFERENCE_ENGINES_SECTION,
    SECTION_OF_CATEGORY,
    TRAINER_ENGINES_SECTION,
    LaunchPlan,
)
from miles.utils.pydantic_utils import FrozenStrictBaseModel
from miles.utils.workers.argv_utils import config_json_for_argv, python_argv_prefix
from miles.utils.workers.connection_config import (
    WORKER_METADATA_ANNOTATION,
    WorkerPodMetadata,
    build_worker_annotations,
)
from miles.utils.workers.env_vars import OMP_NUM_THREADS_ENV_VAR
from miles.utils.workers.hosted_layout import HOSTED_PORT_BASE, HostedLayout, HostedPool, hosted_slots
from miles.utils.workers.serving.hosted_pod import HostedPodConfig
from miles.utils.workers.worker_spec import BaseSpec, NamedHostAndPorts

_HOSTED_POD_MODULE = "miles.utils.workers.serving.hosted_pod"


class HostedEngines(FrozenStrictBaseModel):
    trainer_pool_id: str
    layout: HostedLayout
    pod_config: HostedPodConfig

    @property
    def pool_ids(self) -> frozenset[str]:
        return frozenset(pool.pool_id for pool in self.layout.pools)

    def trainer_pod_command(self, trainer_command: list[str], *, prepare_script: str | None) -> list[str]:
        return [
            *python_argv_prefix(),
            "-m",
            _HOSTED_POD_MODULE,
            "--config",
            config_json_for_argv(self.pod_config.model_copy(update={"prepare_script": prepare_script})),
            "--",
            *trainer_command,
        ]


def compute_hosted_engines(
    specs: list[BaseSpec],
    plan: LaunchPlan,
    *,
    scaling: ScalingConfig,
    addresses: dict[str, dict[str, NamedHostAndPorts]],
) -> HostedEngines | None:
    """The engines a colocated run's trainer pods run as their own processes, or None when there are none.

    Colocated engines share the trainer's gpus. Kubernetes gives a gpu to one pod, so the pools that start inside the
    trainer's gpus get no pods of their own: the trainer pods host them.
    """
    engines = [spec for spec in specs if SECTION_OF_CATEGORY[spec.category] == INFERENCE_ENGINES_SECTION]
    if not plan.colocate or not engines:
        return None

    trainers = [spec for spec in specs if SECTION_OF_CATEGORY[spec.category] == TRAINER_ENGINES_SECTION]
    assert len(trainers) == 1, (
        f"colocate hosts the engines in one trainer pool's pods, but this run has {len(trainers)} trainer pools; "
        f"which one an engine pool shares gpus with would be undefined"
    )
    trainer = trainers[0]
    trainer_scheduling = trainer.scheduling(scaling)
    assert trainer_scheduling.num_cells == 1, (
        f"colocate on Kubernetes takes one trainer cell, but '{trainer.name}' has {trainer_scheduling.num_cells}: "
        f"the engines die and come back with the trainer pods that host them, and a trainer cell restarting alone "
        f"would take its engines away from a run that still counts on them"
    )

    hosted = [spec for spec in engines if spec.scheduling(scaling).pg_slot_offset < trainer_scheduling.gpus_per_cell()]
    assert hosted, (
        f"colocate puts engine pools on the trainer's gpus, but every pool of {[spec.name for spec in engines]} "
        f"starts past the trainer's {trainer_scheduling.gpus_per_cell()} gpus"
    )
    assert plan.all_args, (
        "a colocated trainer pod builds the commands of the engines it hosts from the run's args, and this launch "
        "carries none"
    )
    layout = HostedLayout(
        gpus_per_trainer_pod=trainer_scheduling.gpus_per_pod(),
        pods_per_trainer_cell=trainer_scheduling.pods_per_cell(),
        pools=[_hosted_pool(spec, scaling=scaling) for spec in hosted],
    )
    _assert_layout_is_hostable(layout, trainer=trainer)

    return HostedEngines(
        trainer_pool_id=trainer.name,
        layout=layout,
        pod_config=HostedPodConfig(
            all_args=plan.all_args,
            pool_addrs={pool_id: list(cells.values()) for pool_id, cells in addresses.items()},
            env_of_pool={spec.name: _default_env_of_pool(spec, plan=plan, scaling=scaling) for spec in hosted},
            prepare_script=None,
        ),
    )


def _hosted_pool(spec: BaseSpec, *, scaling: ScalingConfig) -> HostedPool:
    scheduling = spec.scheduling(scaling)
    return HostedPool(
        pool_id=spec.name,
        num_cells=scheduling.num_cells,
        num_workers_per_cell=scheduling.num_workers_per_cell,
        gpus_per_worker=scheduling.num_gpu_slots_per_worker,
        gpu_offset=scheduling.pg_slot_offset,
        worker_metadata=WorkerPodMetadata.model_validate_json(
            build_worker_annotations(spec=spec, scaling=scaling)[WORKER_METADATA_ANNOTATION]
        ),
    )


def _assert_layout_is_hostable(layout: HostedLayout, *, trainer: BaseSpec) -> None:
    for pool in layout.pools:
        assert pool.gpus_per_worker <= layout.gpus_per_trainer_pod, (
            f"an engine of '{pool.pool_id}' takes {pool.gpus_per_worker} gpus on one node, but a pod of "
            f"'{trainer.name}' holds {layout.gpus_per_trainer_pod}; pass --num-gpus-per-node "
            f"{layout.gpus_per_trainer_pod} so the engine spans whole trainer pods as a multi-node engine"
        )
    hosted_slots(layout)
    for port in trainer.port_infos:
        assert port.static_port + port.num_consecutive <= HOSTED_PORT_BASE, (
            f"'{trainer.name}' serves '{port.name}' from port {port.static_port}, which reaches the ports from "
            f"{HOSTED_PORT_BASE} that the engines hosted in its pods listen on"
        )


def _default_env_of_pool(spec: BaseSpec, *, plan: LaunchPlan, scaling: ScalingConfig) -> dict[str, str]:
    # a hosted engine inherits the trainer container's OMP_NUM_THREADS, which is the trainer's default unless the
    # run set one; give the engine its own default in that case, as a pool of its own would have had
    if OMP_NUM_THREADS_ENV_VAR in {**plan.infra_env, **plan.env}:
        return {}
    return {OMP_NUM_THREADS_ENV_VAR: str(spec.scheduling(scaling).default_omp_num_threads())}
