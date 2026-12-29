from __future__ import annotations

import json
import logging
import re
import shlex
from pathlib import Path
from typing import Any

import yaml

from miles.ray.specs.entrypoint import compute_specs
from miles.ray.specs.train import (
    TRAINER_CONTROLLER_ADDRS_FLAG,
    TrainerControllerSpec,
    compute_trainer_controller_pool_id,
    compute_trainer_ids,
)
from miles.utils.args.configs.scaling import ScalingConfig
from miles.utils.args.runtime import OrchestratorConfig
from miles.utils.arguments import parse_args
from miles.utils.env_report.launcher_report import LAUNCHER_REPORT_ENV_VAR
from miles.utils.external_utils.command_utils.base_backend import (
    CLUSTER_BACKEND_FLAG,
    ExecuteTrainConfig,
    ExecuteTrainRequest,
    LaunchGuard,
)
from miles.utils.external_utils.command_utils.common import (
    MOONCAKE_INIT_KWARGS_FLAG,
    ArgvManipulator,
    chart_dir,
    repo_base_dir,
    train_env_vars,
)
from miles.utils.external_utils.command_utils.helm_backend import naming
from miles.utils.external_utils.command_utils.helm_backend.launcher import manifest_diff
from miles.utils.external_utils.command_utils.helm_backend.launcher.command_wrapper import Helm, Kubectl, ci_selector
from miles.utils.external_utils.command_utils.helm_backend.launcher.hot_restart import (
    compute_orchestrator_object_key,
    plan_hot_restart,
)
from miles.utils.external_utils.command_utils.helm_backend.launcher.launch_record import (
    LaunchRecord,
    installed_launch_record_file,
)
from miles.utils.external_utils.command_utils.helm_backend.launcher.manifest_types import Manifest, ManifestObjectKey
from miles.utils.external_utils.command_utils.helm_backend.launcher.observability import farewell, with_observability
from miles.utils.external_utils.command_utils.helm_backend.launcher.observability.diagnosis import collect_diagnosis
from miles.utils.external_utils.command_utils.helm_backend.launcher.observability.pod_facts import observed_pod
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.builder import (
    build_values,
    compute_static_connections,
)
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.misc import (
    InfraInfo,
    LaunchPlan,
    MooncakeInfo,
    MooncakePlan,
    pod_environment,
)
from miles.utils.external_utils.command_utils.helm_backend.naming import ReleaseName, RunFiles, RunNames
from miles.utils.external_utils.command_utils.helm_backend.orchestrator.observer import wait_for_run
from miles.utils.external_utils.model_args_utils import shell_safe_model_args
from miles.utils.file_utils import atomic_write_text
from miles.utils.object_store_config import ObjectStoreBackend
from miles.utils.run_uuid import generate_run_uuid, validate_run_uuid
from miles.utils.workers.argv_utils import ORCHESTRATOR_CONFIG_FLAG, config_json_for_argv
from miles.utils.workers.connection_config import StaticConnConfig
from miles.utils.workers.naming import DNS_LABEL_PATTERN
from miles.utils.workers.serving.utils import override_argv, override_env, override_sys_path
from miles.utils.workers.serving.worker_config import OrchestratorWorkerConfig
from miles.utils.workers.types import ClusterBackend, DeployComponent, KubernetesColocateMode
from miles.utils.workers.worker_provider.kubernetes.helm.naming import static_cell_addrs
from miles.utils.workers.worker_spec import RPC_PORT_NAME

logger = logging.getLogger(__name__)

_RUN_UUID_FLAG = "--run-uuid"
_ENV_REPORT_FLAG = "--env-report"
_RUN_ID_PATTERN = re.compile(DNS_LABEL_PATTERN)
_DEFAULT_LAUNCH_GUARD = LaunchGuard()


class RunExitedError(SystemExit):
    def __init__(self, exit_code: int) -> None:
        super().__init__(exit_code)
        self.exit_code = exit_code


def execute_train(
    *, request: ExecuteTrainRequest, config: ExecuteTrainConfig, guard: LaunchGuard | None = None
) -> None:
    guard = _DEFAULT_LAUNCH_GUARD if guard is None else guard
    run_id = config.run_id
    assert _RUN_ID_PATTERN.fullmatch(
        run_id
    ), f"run_id {run_id!r} names every object this run installs, so it has to match {_RUN_ID_PATTERN.pattern}"

    namespace = config.namespace
    release = ReleaseName(
        run_id=run_id,
        deploy_component=config.deploy_component,
        deploy_instance_id=config.deploy_instance_id,
    ).serialize()
    installed_manifest = guard.get_manifest(release, namespace)
    installed_payload = _installed_orchestrator_payload(installed_manifest, release=release)
    run_uuid = _resolve_run_uuid(config, installed_payload=installed_payload)
    env = train_env_vars(request, {}, config=config)
    chart = chart_dir(repo_base_dir=repo_base_dir)
    infra, values_run_env = InfraInfo.load_with_run_env(chart, list(config.helm_values))
    shared_root = InfraInfo.shared_root(infra, namespace=namespace)
    worker_argv, args = _compute_train_argv(
        request,
        run_uuid=run_uuid,
        installed_payload=installed_payload,
        release=release,
        namespace=namespace,
        env=env,
        trainer_pod_env=pod_environment(env=env, infra_env=infra.env or {}, values_run_env=values_run_env),
        ci_event_root=Path(shared_root),
    )
    deploy_component = DeployComponent(args.deploy_component)
    assert (deploy_component, args.deploy_instance_id) == (config.deploy_component, config.deploy_instance_id), (
        f"the run's pods are told {deploy_component.value}/{args.deploy_instance_id!r}, the release is named "
        f"{config.deploy_component.value}/{config.deploy_instance_id!r}"
    )
    deploys_orchestration_script = deploy_component.deploys_orchestration_script()

    run_directory = RunFiles.run_dir(shared_root=shared_root, run_id=run_id)

    scaling = ScalingConfig.slice_from(args)
    with override_env(env), override_sys_path(request.extra_python_paths):
        specs = compute_specs(args)
        static_connections = compute_static_connections(specs, scaling=scaling)

    if config.ci_runner:
        _uninstall_leftover_ci_releases(namespace, ci_runner=config.ci_runner, keep_run_id=run_id)
    Helm.build_dependencies(chart)

    orchestrator_command = (
        _compute_orchestrator_command(request.train_script, args=args, static_connections=static_connections)
        if deploys_orchestration_script
        else []
    )
    hot_restart_plan = plan_hot_restart(
        components=config.parsed_hot_restart,
        deploy_component=deploy_component,
        release=release,
        installed_manifest=installed_manifest,
    )
    reachable_at = (
        _compute_trainer_controller_addrs(args, release=release, namespace=namespace)
        if deploy_component is DeployComponent.TRAINER
        else {}
    )
    colocate_mode = (
        None if args.kubernetes_colocate_mode is None else KubernetesColocateMode(args.kubernetes_colocate_mode)
    )
    values_path = RunFiles.new_values_file(run_directory=run_directory)
    values_files: list[str | Path] = [*config.helm_values, values_path]
    record_path = RunFiles.new_record_file(run_directory=run_directory)

    def render_and_propose(state_file: Path | None) -> tuple[LaunchRecord, Manifest]:
        plan = LaunchPlan(
            run_id=run_id,
            release=release,
            namespace=namespace,
            state_file=str(state_file) if state_file is not None else "",
            orchestrator_command=orchestrator_command,
            worker_argv=worker_argv,
            env=env,
            extra_python_paths=request.extra_python_paths,
            infra_env=infra.env or {},
            values_run_env=values_run_env,
            colocate_mode=colocate_mode,
            all_args=_dump_args_for_trainer_pod(args) if colocate_mode is KubernetesColocateMode.SAME_POD else {},
            mooncake_plan=_compute_mooncake_plan(args),
            prepare_cmd=request.prepare_cmd,
            extra_manifests=request.extra_manifests,
            restart_at=hot_restart_plan.restart_at,
            stamped_components=hot_restart_plan.stamped_components,
        )
        computed = LaunchRecord.compute(plan=plan, values_file=values_path, reachable_at=reachable_at)
        rendered = plan.model_copy(
            update={
                "launch_record": _compute_pod_record_file(
                    installed_manifest=installed_manifest, record_path=record_path
                ),
            }
        )
        _write_helm_values(
            values_path,
            build_values(specs, rendered, scaling=scaling, static_connections=static_connections).as_values(),
        )
        return computed, Helm.render_upgrade(
            release=release, namespace=namespace, chart=chart, values_files=values_files
        )

    carried_state_file = (
        _carried_state_file(installed_manifest=installed_manifest, release=release)
        if deploys_orchestration_script
        else None
    )

    rebuilds_orchestrator = True
    if installed_manifest is not None:
        _, carried_manifest = render_and_propose(carried_state_file)
        carried_diff = manifest_diff.diff_manifests(
            before=installed_manifest,
            after=carried_manifest,
            allow_diff_object_keys=hot_restart_plan.allow_diff_object_keys,
        )
        rebuilds_orchestrator = carried_diff.rebuilds(key=compute_orchestrator_object_key(release))
    state_file = (
        RunFiles.new_state_file(run_directory=run_directory)
        if rebuilds_orchestrator and deploys_orchestration_script
        else carried_state_file
    )
    record, proposed_manifest = render_and_propose(state_file)

    if installed_manifest is not None:
        _assert_upgrade_is_allowed(
            diff=(
                carried_diff
                if state_file == carried_state_file
                else manifest_diff.diff_manifests(
                    before=installed_manifest,
                    after=proposed_manifest,
                    allow_diff_object_keys=hot_restart_plan.allow_diff_object_keys,
                )
            ),
            release=release,
            skip_upgrade_check=config.skip_upgrade_check,
            allow_diff_object_keys=hot_restart_plan.allow_diff_object_keys,
        )
    if rebuilds_orchestrator:
        guard.before_defuse(
            release, namespace=namespace, superseded_state_file=carried_state_file, state_file=state_file
        )
        _defuse_previous_generation(
            release,
            namespace=namespace,
            superseded_state_file=carried_state_file,
            state_file=state_file,
            guard=guard,
        )

    record.write(path=record_path)
    logger.info(f"What this launch launched is recorded under {record_path}")

    guard.upgrade(
        release=release,
        namespace=namespace,
        chart=chart,
        values_files=values_files,
        ci_runner=config.ci_runner,
    )

    if not deploys_orchestration_script:
        logger.info(
            f"Installed {release}, which carries no orchestration script: it has no training to finish, so it stays "
            f"up until you uninstall it with `helm uninstall {release} --namespace {namespace}`"
        )
        if reachable_at:
            logger.info(f"Reach it with {_describe_trainer_controller_addrs(reachable_at)}")
        return

    if deploy_component.is_split():
        logger.info(
            f"The other deployments of this run share the object store of {release}, so give each of them "
            f"{_describe_shared_object_store(_compute_mooncake_plan(args), release=release, namespace=namespace)}"
        )

    _follow_until_finished(release=release, namespace=namespace, state_file=state_file)


def _compute_trainer_controller_addrs(args: Any, *, release: str, namespace: str) -> dict[str, str]:
    specs = map(TrainerControllerSpec.create, TrainerControllerSpec.slice_configs(args))
    specs_by_pool_id = {spec.name: spec for spec in specs}
    addrs = {}
    for trainer_id in compute_trainer_ids(args):
        spec = specs_by_pool_id[compute_trainer_controller_pool_id(trainer_id)]
        addr = static_cell_addrs(spec=spec, release=release, cell_index=0)[RPC_PORT_NAME]
        host = RunNames.service_fqdn(name=addr.host, namespace=namespace)
        addrs[trainer_id] = f"{host}:{addr.port}"
    return addrs


def _describe_trainer_controller_addrs(reachable_at: dict[str, str]) -> str:
    entries = " ".join(f"{trainer_id}={addr}" for trainer_id, addr in reachable_at.items())
    return f"{TRAINER_CONTROLLER_ADDRS_FLAG} {entries}"


def _describe_shared_object_store(plan: MooncakePlan | None, *, release: str, namespace: str) -> str:
    assert plan is not None, (
        f"{release} carries the orchestration script of a split run, so it runs the object store master the other "
        f"deployments redeem their references at, and a run without one shares nothing"
    )
    init_kwargs = MooncakeInfo.cluster_init_kwargs(plan, host=MooncakeInfo.master_service_host(release, namespace))
    return (
        f"--object-store-backend {ObjectStoreBackend.MOONCAKE.value} "
        f"{MOONCAKE_INIT_KWARGS_FLAG} {shlex.quote(json.dumps(init_kwargs))}"
    )


def _follow_until_finished(*, release: str, namespace: str, state_file: Path) -> None:
    logger.info(f"Following every pod of {release}; ctrl+c stops watching, not the run")
    orchestrator_workload = naming.component_name(release, naming.ORCHESTRATOR_COMPONENT)

    try:
        with with_observability(namespace=namespace, selector=Kubectl.release_selector(release)):
            outcome = wait_for_run(
                state_file=state_file,
                read_pod=lambda: observed_pod(namespace, orchestrator_workload),
                read_active_state_file=lambda: _active_state_file(release=release, namespace=namespace),
            )

        if outcome.exit_code != 0:
            _collect_diagnosis(release=release, namespace=namespace, state_file=state_file)
            raise RunExitedError(outcome.exit_code)
    finally:
        logger.info(farewell(namespace=namespace, release=release, workload=orchestrator_workload))


def _installed_orchestrator_payload(installed_manifest: Manifest | None, *, release: str) -> dict[str, Any] | None:
    if installed_manifest is None:
        return None

    serialized = installed_manifest.flag_value(
        ORCHESTRATOR_CONFIG_FLAG,
        stateful_set=RunNames.orchestrator_object(release=release),
        container=naming.ORCHESTRATOR_COMPONENT,
    )
    return json.loads(serialized) if serialized is not None else None


def _resolve_run_uuid(config: ExecuteTrainConfig, *, installed_payload: dict[str, Any] | None) -> str:
    if (given := config.run_uuid) is not None:
        return validate_run_uuid(given)

    assert not config.deploy_component.is_split(), (
        f"--deploy-component {config.deploy_component.value} installs one part of a run whose other parts are "
        f"installed by other launches, and they are joined by nothing but the run uuid, so the layer that deploys "
        f"them all has to name it with --run-uuid"
    )

    if installed_payload is not None:
        return installed_payload["args"]["run_uuid"]

    return generate_run_uuid()


def _resolve_wandb_run_id(args: Any, *, installed_payload: dict[str, Any] | None) -> str | None:
    if not args.use_wandb:
        return None

    if (given := args.wandb_run_id) is not None:
        return given

    if installed_payload is not None and (installed := installed_payload["args"]["wandb_run_id"]) is not None:
        return installed

    return _generate_wandb_run_id()


def _compute_train_argv(
    request: ExecuteTrainRequest,
    *,
    run_uuid: str,
    installed_payload: dict[str, Any] | None,
    release: str,
    namespace: str,
    env: dict[str, str],
    trainer_pod_env: dict[str, str],
    ci_event_root: Path | None = None,
) -> tuple[list[str], Any]:
    argv = [*shlex.split(shell_safe_model_args(request.megatron_model_type)), *shlex.split(request.train_args)]
    assert not ArgvManipulator.is_defined(argv, _ENV_REPORT_FLAG), (
        f"{_ENV_REPORT_FLAG} is what this launcher tells the pods about the launch that installed them, and an "
        f"argument of that name outranks it, so the pods would report a launch that never happened; drop it"
    )
    if not ArgvManipulator.is_defined(argv, CLUSTER_BACKEND_FLAG):
        argv = ArgvManipulator.set(argv, CLUSTER_BACKEND_FLAG, ClusterBackend.KUBERNETES.value)
    if not ArgvManipulator.is_defined(argv, _RUN_UUID_FLAG):
        argv = ArgvManipulator.set(argv, _RUN_UUID_FLAG, run_uuid)
    if ci_event_root is not None and not ArgvManipulator.is_defined(argv, "--ci-event-root"):
        argv = ArgvManipulator.set(argv, "--ci-event-root", str(ci_event_root))

    # parsing imports every custom function the args name, and the pods find those on extra_python_paths;
    # sglang and Megatron are imported before this, so the parser stays the image's even when a path leads with its own
    with override_argv(argv), override_env(env), override_sys_path(request.extra_python_paths):
        args = parse_args(trainer_pod_env=trainer_pod_env)
    assert LAUNCHER_REPORT_ENV_VAR not in args.train_env_vars

    wandb_run_id = _resolve_wandb_run_id(args, installed_payload=installed_payload)
    if wandb_run_id is not None:
        args.wandb_run_id = wandb_run_id

    mooncake_plan = _compute_mooncake_plan(args)
    mooncake_host = MooncakeInfo.master_service_host(release, namespace)
    if mooncake_plan is not None:
        args = args.model_copy(
            update={"mooncake_store_init_kwargs": MooncakeInfo.cluster_init_kwargs(mooncake_plan, host=mooncake_host)}
        )
    return argv, args


def _compute_orchestrator_command(train_script: str, *, args: Any, static_connections: StaticConnConfig) -> list[str]:
    payload = OrchestratorWorkerConfig(
        args=OrchestratorConfig.slice_from(args).model_dump(mode="json", exclude={"env_report"}),
        static_connections=static_connections,
    )
    return ["python", train_script, ORCHESTRATOR_CONFIG_FLAG, config_json_for_argv(payload)]


def _dump_args_for_trainer_pod(args: Any) -> dict[str, Any]:
    # env_report is a path on the launcher's side; the pod reads its own from the environment
    return args.model_dump(mode="json", exclude={"env_report"})


def _generate_wandb_run_id() -> str:
    from wandb.sdk.lib.runid import generate_id

    return generate_id()


def _compute_mooncake_plan(args) -> MooncakePlan | None:
    if not DeployComponent(args.deploy_component).deploys_orchestration_script():
        return None
    return MooncakeInfo.plan_of_args(args)


def _compute_pod_record_file(*, installed_manifest: Manifest | None, record_path: Path) -> str | None:
    if installed_manifest is None:
        return str(record_path)
    return installed_launch_record_file(manifest=installed_manifest)


def _carried_state_file(*, installed_manifest: Manifest | None, release: str) -> Path | None:
    if installed_manifest is None:
        return None

    attached_state_file = installed_manifest.state_file(
        stateful_set=RunNames.orchestrator_object(release=release), container=naming.ORCHESTRATOR_COMPONENT
    )
    assert attached_state_file is not None, (
        f"Run {release} is installed but its orchestrator names no state file, so this launch cannot tell what it "
        f"is watching; uninstall it, or launch under a new run id"
    )
    return attached_state_file


def _active_state_file(*, release: str, namespace: str) -> Path | None:
    object_name = RunNames.orchestrator_object(release=release)
    result = Kubectl.run_raw("get", "statefulset", object_name, "--namespace", namespace, "--output", "yaml")
    if result.returncode != 0:
        error = (result.stderr + result.stdout).lower()
        if "not found" in error or "notfound" in error:
            return None
        raise RuntimeError(
            f"Cannot read the active orchestrator generation of {release}: "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )

    manifest = Manifest.parse(result.stdout, namespace=namespace)
    return _carried_state_file(installed_manifest=manifest, release=release)


def _assert_upgrade_is_allowed(
    *,
    diff: manifest_diff.ManifestDiffs,
    release: str,
    skip_upgrade_check: bool,
    allow_diff_object_keys: frozenset[ManifestObjectKey],
) -> None:
    if diff.is_allowed:
        logger.info(
            f"Run {release} already exists; upgrading it with these allowed changes:\n{diff.summarize_allowed_changes()}"
        )
        return

    allowed = ", ".join(sorted(f"{key.kind}/{key.name}" for key in allow_diff_object_keys))
    rebuildable = f", and more than the objects this launch is allowed to rebuild ({allowed})" if allowed else ""
    message = (
        f"Run {release} already exists and the relaunch would change more than its size{rebuildable}:\n"
        f"{diff.describe()}\n"
        f"launch under a new run id, or pass --skip-upgrade-check to apply this anyway and accept the restarts"
    )
    if not skip_upgrade_check:
        raise SystemExit(message)
    logger.warning(f"upgrade check skipped: {message}")


def _belongs_to_run(release: str, *, run_id: str) -> bool:
    try:
        return (parsed := ReleaseName.parse(release)) is not None and parsed.run_id == run_id
    except Exception:
        logger.info(
            f"Release {release} does not follow the Miles naming rules, so it belongs to no run", exc_info=True
        )
        return False


def _uninstall_leftover_ci_releases(namespace: str, *, ci_runner: str, keep_run_id: str) -> list[str]:
    listed = Helm.list_releases(namespace=namespace, selector=ci_selector(ci_runner))
    releases = [release for release in listed if not _belongs_to_run(release, run_id=keep_run_id)]
    for release in releases:
        logger.info(f"Uninstalling the leftover ci release {release} before this run installs its own")
        Helm.uninstall(release=release, namespace=namespace)
    return releases


def _defuse_previous_generation(
    release: str,
    *,
    namespace: str,
    superseded_state_file: Path | None,
    state_file: Path | None,
    guard: LaunchGuard = _DEFAULT_LAUNCH_GUARD,
) -> None:
    if superseded_state_file is not None:
        marker = RunFiles.superseded_marker(state_file=superseded_state_file)
        logger.info(
            f"Writing {marker}, so the orchestrator of {superseded_state_file} leaves the uninstall of {release} "
            f"to the generation this launch installs"
        )
        marker.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(marker, f"{state_file}\n")

    job = RunNames.uninstall_job(release=release)
    logger.info(f"Deleting {job} if it is pending, so it cannot uninstall the release this launch installs")
    guard.delete_uninstall_job(job, namespace=namespace, check=True)


def _collect_diagnosis(*, release: str, namespace: str, state_file: Path) -> None:
    releases = _releases_of_run(release=release, namespace=namespace)
    if len(releases) > 1:
        logger.info(
            f"This run is deployed as {len(releases)} releases, and a deployment other than {release} can be what "
            f"failed, so the diagnosis covers all of them: {', '.join(releases)}"
        )

    try:
        diagnosis = collect_diagnosis(
            namespace=namespace,
            output_dir=state_file.parent,
            selector=Kubectl.releases_selector(releases),
            state_file=state_file,
        )
    except Exception:
        logger.warning("Could not collect a diagnosis of the failed run", exc_info=True)
        return

    logger.info(f"The pods of this failed run are described under {diagnosis.directory}")
    if not diagnosis.is_complete:
        logger.warning(f"The diagnosis is incomplete, these could not be collected: {', '.join(diagnosis.missing)}")


def _releases_of_run(*, release: str, namespace: str) -> list[str]:
    parsed = ReleaseName.parse(release)
    if parsed is None:
        return [release]

    try:
        listed = Helm.list_releases(
            namespace=namespace, name_filter=f"^{re.escape(ReleaseName.run_prefix(run_id=parsed.run_id))}"
        )
    except Exception:
        logger.warning(f"Could not list what else run {parsed.run_id} installed; diagnosing {release} alone")
        logger.debug("Listing the releases of the run failed", exc_info=True)
        return [release]

    return sorted({one for one in listed if _belongs_to_run(one, run_id=parsed.run_id)} | {release})


def _write_helm_values(path: Path, values: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.dump(values, Dumper=_HelmValuesDumper, default_flow_style=False, sort_keys=True))


class _HelmValuesDumper(yaml.SafeDumper):
    def represent_mapping(self, tag: str, mapping: Any, flow_style: bool | None = None) -> yaml.MappingNode:
        node = super().represent_mapping(tag, mapping, flow_style=flow_style)
        for key, _ in node.value:
            key.style = None
        return node


def _represent_helm_value_str(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style="'")


_HelmValuesDumper.add_representer(str, _represent_helm_value_str)
