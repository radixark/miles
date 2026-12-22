from __future__ import annotations

from miles.utils.args.configs.scaling import ScalingConfig
from miles.utils.external_utils.colocate_pairing.config import PairingConfig, PairingLayout
from miles.utils.external_utils.command_utils.helm_backend import naming
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.colocate import pairing_config
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.helm_values_types import (
    AutoUninstallSection,
    MilesRunChartValues,
    ObjectNames,
    OrchestratorSection,
    PoolEntry,
    RunValues,
)
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.hosted import (
    HostedEngines,
    compute_hosted_engines,
)
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.misc import (
    INFERENCE_ENGINES_SECTION,
    SECTION_OF_CATEGORY,
    STATIC_WORKERS_SECTION,
    TRAINER_ENGINES_SECTION,
    LaunchPlan,
    MooncakeInfo,
)
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.pool_entry import build_entry
from miles.utils.external_utils.command_utils.helm_backend.naming import RunNames
from miles.utils.pydantic_utils import FrozenStrictBaseModel
from miles.utils.workers.connection_config import StaticConnConfig, build_static_conn_config
from miles.utils.workers.naming import compute_cell_id
from miles.utils.workers.serving.utils import override_env
from miles.utils.workers.types import KubernetesColocateMode, PlatformAccess
from miles.utils.workers.worker_provider.kubernetes.helm.naming import static_cell_addrs
from miles.utils.workers.worker_spec import RPC_PORT_NAME, BaseServeSpec, BaseSpec, NamedHostAndPorts

_COLOCATE_PAIRING_COMPONENT = "colocate-pairing"


def build_values(
    specs: list[BaseSpec], plan: LaunchPlan, *, scaling: ScalingConfig, static_connections: StaticConnConfig
) -> MilesRunChartValues:
    with override_env(plan.env):
        return MilesRunChartValues(
            run=_build_run_values(specs, plan, scaling=scaling, static_connections=static_connections),
            extra_manifests=plan.extra_manifests or None,
        )


def compute_static_connections(specs: list[BaseSpec], *, scaling: ScalingConfig) -> StaticConnConfig:
    return build_static_conn_config(specs=_deployed_specs(specs, scaling=scaling), scaling=scaling)


def _build_run_values(
    specs: list[BaseSpec], plan: LaunchPlan, *, scaling: ScalingConfig, static_connections: StaticConnConfig
) -> RunValues:
    assert bool(plan.orchestrator_command) == bool(plan.state_file), (
        "The orchestration script and the exit file it writes come together: a release carries both, or it carries "
        "neither and is a deployment of workers that outlives any one run"
    )
    specs = _deployed_specs(specs, scaling=scaling)
    for spec in specs:
        if isinstance(spec, BaseServeSpec):
            _assert_worker_ports_fit(spec, scaling=scaling)
    addresses = _compute_addresses(specs, plan.release, scaling=scaling)

    placement = _compute_colocate_placement(specs, plan, scaling=scaling, addresses=addresses)

    entries: dict[str, list[PoolEntry]] = {
        STATIC_WORKERS_SECTION: [],
        INFERENCE_ENGINES_SECTION: [],
        TRAINER_ENGINES_SECTION: [],
    }
    for spec in specs:
        if placement.hosts_in_trainer_pods(spec.name):
            continue
        section = SECTION_OF_CATEGORY[spec.category]
        entry = build_entry(
            spec,
            plan=plan,
            addresses=addresses,
            pairing_layout=placement.pairing_layout_of(spec.name),
            hosted_engines=placement.engines_hosted_by(spec.name),
            static_connections=static_connections,
            scaling=scaling,
        )
        assert section == STATIC_WORKERS_SECTION or entry.restart_at is None, (
            f"only the {STATIC_WORKERS_SECTION} template renders a restart stamp, so stamping {spec.name} in "
            f"{section} would roll nothing while this launch believes it rolled a pod"
        )
        assert section == STATIC_WORKERS_SECTION or entry.service_account_name is None, (
            f"only the {STATIC_WORKERS_SECTION} template renders a service account, so naming one for "
            f"{spec.name} in {section} would leave its pods on the namespace default; they would run until "
            f"the first api call and fail with a 403 nothing connects back to this spec"
        )
        entries[section].append(entry)

    return RunValues(
        id=plan.run_id,
        state_file=plan.state_file or None,
        launch_record=plan.launch_record,
        object_names=_object_names(plan.release),
        orchestrator=OrchestratorSection(
            command=plan.orchestrator_command,
            restart_at=plan.rendered_restart_at(naming.ORCHESTRATOR_COMPONENT),
        ),
        auto_uninstall=None if plan.orchestrator_command else AutoUninstallSection(enabled=False),
        static_workers=entries[STATIC_WORKERS_SECTION],
        inference_engines=entries[INFERENCE_ENGINES_SECTION],
        trainer_engines=entries[TRAINER_ENGINES_SECTION],
        env=dict(plan.env) or None,
        extra_python_paths=list(plan.extra_python_paths) or None,
        mooncake=MooncakeInfo.section(plan.mooncake_plan) if plan.mooncake_plan is not None else None,
        colocate=placement.pairing,
    )


class _ColocatePlacement(FrozenStrictBaseModel):
    """Where a run's colocated engines go. Only the field of the run's colocate mode is set, and neither is when no
    engine is colocated."""

    hosted_engines: HostedEngines | None = None
    pairing: PairingConfig | None = None

    def hosts_in_trainer_pods(self, pool_id: str) -> bool:
        return self.hosted_engines is not None and pool_id in self.hosted_engines.pool_ids

    def engines_hosted_by(self, pool_id: str) -> HostedEngines | None:
        if self.hosted_engines is None or pool_id != self.hosted_engines.trainer_pool_id:
            return None
        return self.hosted_engines

    def pairing_layout_of(self, pool_id: str) -> PairingLayout | None:
        if self.pairing is None:
            return None
        return next((pool.layout for pool in self.pairing.inference_pools if pool.pool_id == pool_id), None)


def _compute_colocate_placement(
    specs: list[BaseSpec],
    plan: LaunchPlan,
    *,
    scaling: ScalingConfig,
    addresses: dict[str, dict[str, NamedHostAndPorts]],
) -> _ColocatePlacement:
    if not any(SECTION_OF_CATEGORY[spec.category] == INFERENCE_ENGINES_SECTION for spec in specs):
        return _ColocatePlacement()
    match plan.colocate_mode:
        case None:
            return _ColocatePlacement()
        case KubernetesColocateMode.SAME_POD:
            return _ColocatePlacement(
                hosted_engines=compute_hosted_engines(specs, plan, scaling=scaling, addresses=addresses)
            )
        case KubernetesColocateMode.PAIRING:
            return _ColocatePlacement(pairing=pairing_config(specs, plan, scaling=scaling))


def _object_names(release: str) -> ObjectNames:
    return ObjectNames(
        orchestrator=naming.component_name(release, naming.ORCHESTRATOR_COMPONENT),
        platform_read=naming.platform_account_name(release=release, access=PlatformAccess.READ),
        platform_read_delete=naming.platform_account_name(release=release, access=PlatformAccess.READ_DELETE),
        mooncake_master=MooncakeInfo.master_object_name(release),
        colocate_pairing=naming.component_name(release, _COLOCATE_PAIRING_COMPONENT),
        uninstall=RunNames.uninstall_job(release=release),
        uninstall_manifest=RunNames.uninstall_manifest(release=release),
    )


def _deployed_specs(specs: list[BaseSpec], *, scaling: ScalingConfig) -> list[BaseSpec]:
    return [spec for spec in specs if spec.scheduling(scaling).num_cells > 0]


def _compute_addresses(
    specs: list[BaseSpec], release: str, *, scaling: ScalingConfig
) -> dict[str, dict[str, NamedHostAndPorts]]:
    return {
        spec.name: {
            compute_cell_id(pool_id=spec.name, cell_index=cell_index): static_cell_addrs(
                spec=spec, release=release, cell_index=cell_index
            )
            for cell_index in range(spec.scheduling(scaling).num_cells)
        }
        for spec in specs
        if SECTION_OF_CATEGORY[spec.category] == STATIC_WORKERS_SECTION
    }


def _assert_worker_ports_fit(spec: BaseServeSpec, *, scaling: ScalingConfig) -> None:
    workers_per_pod = spec.scheduling(scaling).workers_per_pod()
    rpc_port = next(port.static_port for port in spec.port_infos if port.name == RPC_PORT_NAME)
    for port in spec.port_infos:
        if port.name == RPC_PORT_NAME:
            continue
        assert rpc_port + workers_per_pod <= port.static_port or port.static_port + port.num_consecutive <= rpc_port, (
            f"Spec '{spec.name}' serves {workers_per_pod} workers per pod from {RPC_PORT_NAME} port {rpc_port} "
            f"upwards, which reaches into the {port.num_consecutive} port(s) '{port.name}' claims from "
            f"{port.static_port}"
        )
