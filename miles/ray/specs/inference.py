import os
import shlex
from typing import Any, ClassVar

from typing_extensions import Self

from miles.backends.sglang_utils.arguments import sglang_num_dp_ranks
from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.backends.sglang_utils.sglang_config import EngineKind, ModelConfig, ServerGroupConfig
from miles.backends.sglang_utils.sglang_engine import (
    compute_diffusion_engine_launch_cmd,
    compute_engine_launch_cmd,
    compute_health_check_timeout_seconds,
)
from miles.backends.sglang_utils.sglang_scaling_config import ServerGroupScalingConfig
from miles.ray.utils import NOSET_VISIBLE_DEVICES_ENV_VARS_LIST
from miles.rollout.session.config import compute_session_server_config
from miles.router.backend import make_router_backend
from miles.router.dynamo import sidecar as dynamo_launch
from miles.utils.args.configs.scaling import ScalingConfig
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.args.runtime import InferenceControllerConfig
from miles.utils.function_registry import load_function
from miles.utils.workers.argv_utils import config_to_argv, python_argv_prefix
from miles.utils.workers.backend_capability.base import BackendCapability
from miles.utils.workers.launch_gate import GATE_PORT_NAME
from miles.utils.workers.naming import compute_worker_name
from miles.utils.workers.registration.hub import RegistrationHub
from miles.utils.workers.registration.reporter import RegistrationReporter
from miles.utils.workers.types import DeployComponent, PlatformAccess
from miles.utils.workers.worker_handle import BaseWorkerHandle
from miles.utils.workers.worker_provider.base import BaseWorkerProvider
from miles.utils.workers.worker_provider.static import StaticWorkerProvider, parse_host_and_port
from miles.utils.workers.worker_spec import (
    BaseCommandSpec,
    BaseServeSpec,
    LaunchCommandContext,
    PortInfo,
    SchedulingSpec,
    StaticMeta,
    WorkerCtorContext,
    WorkerLaunchContext,
)

POOL_CATEGORY_INFERENCE_ENGINE = "inference_engine"

ENGINE_POOL_ID_PREFIX = "inference-engine"
INFERENCE_CONTROLLER_ADDR_FLAG = "--inference-controller-addr"
INFERENCE_CONTROLLER_POOL_ID = "inference-controller"
SESSION_SERVER_POOL_ID = "session-server"
INFERENCE_CONTROLLER_WORKER_CLASS = "miles.ray.rollout.inference_controller.InferenceController"
INFERENCE_REGISTRATION_REPORTER_POOL_ID = "inference-registration-reporter"
INFERENCE_REGISTRATION_REPORTER_WORKER_CLASS = "miles.utils.workers.registration.reporter.RegistrationReporterWorker"


class InferenceControllerSpec(BaseServeSpec):
    worker_type: ClassVar[str] = "inference_controller"
    config_class = InferenceControllerConfig
    args: InferenceControllerConfig
    name: str = INFERENCE_CONTROLLER_POOL_ID
    platform_access: PlatformAccess = PlatformAccess.READ
    worker_class: str = INFERENCE_CONTROLLER_WORKER_CLASS

    @classmethod
    def create(cls, config: InferenceControllerConfig) -> Self:
        return cls(args=config)

    def scheduling(self, scaling: ScalingConfig) -> SchedulingSpec:
        return SchedulingSpec(
            num_cells=1,
            num_workers_per_cell=1,
            num_gpus_per_worker=0,
            num_cpus_per_worker=1,
            pin_to_head=self.args.pin_rollout_manager_to_head,
        )

    def ctor_kwargs(self, ctx: WorkerCtorContext) -> dict[str, Any]:
        return dict(
            args=ctx.args,
            engine_provider=_compute_controller_engine_provider(ctx.args, capability=ctx.capability),
            router_providers=compute_router_providers(ctx.args, capability=ctx.capability),
        )


class InferenceRegistrationReporterSpec(BaseServeSpec):
    worker_type: ClassVar[str] = "inference_registration_reporter"
    config_class = InferenceControllerConfig
    args: InferenceControllerConfig
    name: str = INFERENCE_REGISTRATION_REPORTER_POOL_ID
    deploy_component: DeployComponent = DeployComponent.INFERENCE
    platform_access: PlatformAccess = PlatformAccess.READ
    worker_class: str = INFERENCE_REGISTRATION_REPORTER_WORKER_CLASS

    @classmethod
    def slice_configs(cls, args: Any) -> list[InferenceControllerConfig]:
        if DeployComponent(args.deploy_component) is not DeployComponent.INFERENCE:
            return []
        return [InferenceControllerConfig.slice_from(args)]

    @classmethod
    def create(cls, config: InferenceControllerConfig) -> Self:
        return cls(args=config)

    def scheduling(self, scaling: ScalingConfig) -> SchedulingSpec:
        return SchedulingSpec(
            num_cells=1,
            num_workers_per_cell=1,
            num_gpus_per_worker=0,
            num_cpus_per_worker=1,
            pin_to_head=self.args.pin_rollout_manager_to_head,
        )

    def ctor_kwargs(self, ctx: WorkerCtorContext) -> dict[str, Any]:
        return dict(
            args=ctx.args,
            reporter=_create_inference_registration_reporter(ctx.args, capability=ctx.capability),
        )


def _compute_controller_engine_provider(args, *, capability: BackendCapability) -> BaseWorkerProvider:
    if DeployComponent(args.deploy_component).deploys_own_inference_engines():
        return compute_engine_provider(args, capability=capability)
    return RegistrationHub(run_uuid=args.run_uuid)


def _create_inference_registration_reporter(args, *, capability: BackendCapability) -> RegistrationReporter:
    controller_provider = compute_inference_controller_provider(args, capability=capability)
    return RegistrationReporter(
        run_uuid=args.run_uuid,
        reporter_id=args.deploy_instance_id,
        hub_endpoint=controller_provider.get_handle(inference_controller_worker_name()),
        worker_provider=compute_engine_provider(args, capability=capability),
    )


def compute_engine_provider(args, *, capability: BackendCapability) -> BaseWorkerProvider:
    path = args.custom_inference_engine_provider_path
    fn = load_function(path)
    fn_args = compute_custom_function_config(args, path)
    return fn(fn_args, capability=capability)


def backend_inference_engine_provider(args, *, capability: BackendCapability) -> BaseWorkerProvider:
    return capability.dynamic_worker_provider(pool_ids=None, category=POOL_CATEGORY_INFERENCE_ENGINE)


def compute_router_providers(args, *, capability: BackendCapability) -> list[BaseWorkerProvider]:
    config = args.sglang
    return [
        capability.static_worker_provider(pool_id=compute_router_pool_id(model_idx))
        for model_idx in range(len(config.models))
    ]


def create_inference_controller_handle(*, capability: BackendCapability) -> BaseWorkerHandle:
    worker_name = inference_controller_worker_name()
    provider = capability.static_worker_provider(pool_id=INFERENCE_CONTROLLER_POOL_ID)
    return provider.get_handle(worker_name)


def compute_inference_controller_provider(args, *, capability: BackendCapability) -> BaseWorkerProvider:
    if (entry := args.inference_controller_addr) is not None:
        return StaticWorkerProvider.of_rpc_addrs(
            pool_id=INFERENCE_CONTROLLER_POOL_ID,
            addrs=[parse_host_and_port(entry)],
            worker_class=INFERENCE_CONTROLLER_WORKER_CLASS,
        )
    return capability.static_worker_provider(pool_id=INFERENCE_CONTROLLER_POOL_ID)


def session_server_worker_name(cell_index: int) -> str:
    return compute_worker_name(pool_id=SESSION_SERVER_POOL_ID, cell_index=cell_index)


def inference_controller_worker_name() -> str:
    return compute_worker_name(pool_id=INFERENCE_CONTROLLER_POOL_ID)


class RouterSpec(BaseCommandSpec):
    model_cfg: ModelConfig
    interpreter_prefix: list[str]

    @classmethod
    def create(cls, config: Any) -> list[Self]:
        return [
            _compute_spec_router(config, model_idx=model_idx, model_cfg=model_cfg)
            for model_idx, model_cfg in enumerate(config.sglang.models)
        ]

    def scheduling(self, scaling: ScalingConfig) -> SchedulingSpec:
        return SchedulingSpec.single(
            num_gpus_per_worker=0,
            # TODO: refactor the flag
            pin_to_head=self.args.pin_rollout_manager_to_head,
        )

    def launch_command(self, ctx: LaunchCommandContext) -> str:
        backend = make_router_backend(ctx.args)
        return shlex.join(
            backend.launch_argv(ctx, model_cfg=self.model_cfg, interpreter_prefix=self.interpreter_prefix)
        )

    def env_var(self, ctx: WorkerLaunchContext) -> dict[str, str]:
        return make_router_backend(ctx.args).env_var(ctx)


def compute_router_pool_id(model_idx: int) -> str:
    return f"inference-router-{model_idx}"


def compute_router_worker_name(model_idx: int) -> str:
    return compute_worker_name(pool_id=compute_router_pool_id(model_idx))


def _compute_spec_router(args, model_idx: int, model_cfg: ModelConfig) -> RouterSpec:
    return RouterSpec(
        args=args,
        model_cfg=model_cfg,
        interpreter_prefix=python_argv_prefix(),
        name=compute_router_pool_id(model_idx),
        port_infos=[
            _compute_router_primary_port_info(args, model_idx=model_idx),
            PortInfo(name="prometheus", static_port=9000, allow_dynamic=True),
        ],
    )


def _compute_router_primary_port_info(args, model_idx: int) -> PortInfo:
    if args.sglang_router_port is None:
        return PortInfo(name="primary", static_port=8000, allow_dynamic=True)
    return PortInfo(name="primary", static_port=args.sglang_router_port + model_idx)


class SessionServerSpec(BaseCommandSpec):
    interpreter_prefix: list[str]

    @classmethod
    def create(cls, config: Any) -> Self:
        return _compute_spec_session_server(config)

    def scheduling(self, scaling: ScalingConfig) -> SchedulingSpec:
        args = self.args
        return SchedulingSpec(
            num_cells=(args.session_server_workers if args.use_session_server and args.sglang.models else 0),
            num_workers_per_cell=1,
            num_gpus_per_worker=0,
            num_cpus_per_worker=0,
            # one external host for every instance only reaches them while they all sit on the head
            pin_to_head=args.pin_rollout_manager_to_head or bool(args.session_server_external_host),
        )

    def launch_command(self, ctx: LaunchCommandContext) -> str:
        args = ctx.args
        interpreter_prefix = self.interpreter_prefix
        (router_addrs,) = ctx.pool_addrs[compute_router_pool_id(args.sglang.primary_model_index)]
        session_config = compute_session_server_config(
            args,
            host=args.session_server_ip or ctx.self_addrs["primary"].host,
            port=ctx.self_addrs["primary"].port,
            instance_id=compute_session_server_instance_id(args, ctx.cell_index_in_command),
            backend_url=router_addrs["primary"].addr,
        )
        launch_argv = [*interpreter_prefix, "-m", "miles.rollout.session.server", *config_to_argv(session_config)]
        return shlex.join(launch_argv)


def _compute_spec_session_server(args: Any) -> SessionServerSpec:
    return SessionServerSpec(
        args=args,
        interpreter_prefix=python_argv_prefix(),
        name=SESSION_SERVER_POOL_ID,
        port_infos=[
            _compute_session_server_primary_port_info(args),
        ],
    )


def _compute_session_server_primary_port_info(args) -> PortInfo:
    if args.session_server_port is None:
        return PortInfo(name="primary", static_port=8000, allow_dynamic=True)
    return PortInfo(name="primary", static_port=args.session_server_port, offset_by_cell=True)


def compute_session_server_instance_id(args, instance_index: str) -> str:
    return f"{args.run_uuid}-{instance_index}"


def compute_engine_pool_id(args, *, model_idx: int, group_index: int) -> str:
    segment = args.deploy_instance_id or DeployComponent(args.deploy_component).value
    return f"{ENGINE_POOL_ID_PREFIX}-{segment}-{model_idx}-{group_index}"


class InferenceEngineSpec(BaseCommandSpec):
    category: str = POOL_CATEGORY_INFERENCE_ENGINE
    deploy_component: DeployComponent = DeployComponent.INFERENCE
    model_cfg: ModelConfig
    server_group_config: ServerGroupConfig
    group_index: int
    interpreter_prefix: list[str]

    @classmethod
    def create(cls, config: Any) -> list[Self]:
        if config.rollout_external:
            return []
        return [
            _compute_spec_inference_engine(
                config,
                model_idx=model_idx,
                group_index=group_index,
                model_cfg=model_cfg,
                server_group_config=server_group_config,
                group_scaling=config.sglang_scaling.group(model_name=model_cfg.name, group_index=group_index),
            )
            for model_idx, model_cfg in enumerate(config.sglang.models)
            for group_index, server_group_config in enumerate(model_cfg.server_groups)
            if server_group_config.worker_type != WorkerType.PLACEHOLDER
        ]

    def scheduling(self, scaling: ScalingConfig) -> SchedulingSpec:
        return _compute_inference_engine_scheduling(
            self.args,
            server_group_config=self.server_group_config,
            group_scaling=scaling.sglang_scaling.group(model_name=self.model_cfg.name, group_index=self.group_index),
        )

    def compute_static_meta(self, scaling: ScalingConfig) -> StaticMeta:
        scheduling = self.scheduling(scaling)
        return self.partial_static_meta.model_copy(
            update=dict(
                gpu_offset_base=scheduling.pg_slot_offset,
                gpu_offset_stride_per_cell=scheduling.num_workers_per_cell * scheduling.num_gpu_slots_per_worker,
            )
        )

    def env_var(self, ctx: WorkerLaunchContext) -> dict[str, str]:
        envs = compute_inference_engine_env_vars(
            ctx.args,
            pp_size=self.server_group_config.pp_size,
            health_check_timeout_seconds=self.partial_static_meta.values["health_check_timeout_seconds"],
        )
        if (dynamo := ctx.args.dynamo_config) is not None:
            envs = (
                dynamo_launch.sidecar_env(
                    dynamo, api_key=ctx.args.sglang.get_value("api_key", group=self.server_group_config)
                )
                | envs
            )
        return envs

    def check_placed_gpus(self, ctx: LaunchCommandContext) -> None:
        """sglang.launch_server takes GPUs base..base+n-1 at stride 1, whatever its TP and PP split."""
        overrides = self.server_group_config.overrides or {}
        # A group that sets its own base or stride addresses its GPUs itself, as before this check.
        if {"base_gpu_id", "gpu_id_step"} & overrides.keys():
            return
        if self.server_group_config.engine_kind == EngineKind.DIFFUSION or not ctx.local_gpu_ids:
            return
        base = ctx.local_gpu_ids[0]
        addressed = list(range(base, base + len(ctx.local_gpu_ids)))
        if sorted(ctx.local_gpu_ids) != addressed:
            raise ValueError(
                f"text engine {self.name} cell {ctx.cell_index} holds GPUs {ctx.local_gpu_ids} in its process, but "
                f"SGLang would use {addressed} from its base GPU {base}"
            )

    def launch_command(self, ctx: LaunchCommandContext) -> str:
        args = ctx.args
        server_group_config = self.server_group_config
        num_workers_per_cell = ctx.num_workers_per_cell
        group_scaling = ctx.scaling.sglang_scaling.group(model_name=self.model_cfg.name, group_index=self.group_index)
        interpreter_prefix = self.interpreter_prefix
        dist_init = ctx.self_addrs["dist_init"]
        if server_group_config.engine_kind == EngineKind.DIFFUSION:
            return compute_diffusion_engine_launch_cmd(
                interpreter_prefix=interpreter_prefix,
                gpu_ids=ctx.local_gpu_ids,
                sglang_overrides=server_group_config.overrides,
                host=ctx.self_addrs["primary"].host,
                port=ctx.self_addrs["primary"].port,
                master_port=dist_init.port,
            )
        # TODO: only node 0's seed is used by sglang; node != 0 should get node 0's number
        random_seed = (
            args.seed + group_scaling.engine_offset + ctx.cell_index * num_workers_per_cell + ctx.worker_in_cell_index
        )
        overrides = server_group_config.overrides
        dynamo = args.dynamo_config
        if dynamo is not None:
            overrides = dynamo_launch.sidecar_overrides(dynamo, sglang=args.sglang, group=server_group_config, ctx=ctx)
        command = compute_engine_launch_cmd(
            args=args,
            interpreter_prefix=interpreter_prefix,
            # TODO: make the indexing it k8s native compatible
            node_rank=ctx.worker_in_cell_index,
            worker_type=server_group_config.worker_type,
            base_gpu_id=ctx.local_gpu_ids[0],
            sglang_overrides=overrides,
            num_gpus_per_engine=server_group_config.num_gpus_per_engine,
            tp_size=server_group_config.tp_size,
            pp_size=server_group_config.pp_size,
            dist_init_addr=f"{dist_init.host}:{dist_init.port}",
            nccl_port=ctx.self_addrs["nccl"].port,
            host=ctx.self_addrs["primary"].host,
            reachable_host=ctx.reachable_host,
            port=ctx.self_addrs["primary"].port,
            disaggregation_bootstrap_port=d.port if (d := ctx.self_addrs.get("disaggregation_bootstrap")) else None,
            engine_info_bootstrap_port=ctx.self_addrs["engine_info_bootstrap"].port,
            gated_launch_port=ctx.self_addrs[GATE_PORT_NAME].port,
            random_seed=random_seed,
        )
        if dynamo is not None:
            command = dynamo_launch.sidecar_command(
                command,
                ctx=ctx,
                config=dynamo,
                api_key=args.sglang.get_value("api_key", group=server_group_config),
            )
        return command


def _compute_inference_engine_scheduling(
    args, *, server_group_config: ServerGroupConfig, group_scaling: ServerGroupScalingConfig
) -> SchedulingSpec:
    return SchedulingSpec(
        num_cells=group_scaling.num_gpus // server_group_config.num_gpus_per_engine,
        num_workers_per_cell=max(1, server_group_config.num_gpus_per_engine // args.num_gpus_per_node),
        # TODO: may need real num for k8s native mode
        num_gpus_per_worker=0.2,
        num_gpu_slots_per_worker=min(server_group_config.num_gpus_per_engine, args.num_gpus_per_node),
        num_gpus_per_node=args.num_gpus_per_node,
        pg_name="rollout",
        pg_slot_offset=group_scaling.gpu_offset,
    )


def _compute_spec_inference_engine(
    args,
    model_idx: int,
    group_index: int,
    model_cfg: ModelConfig,
    server_group_config: ServerGroupConfig,
    group_scaling: ServerGroupScalingConfig,
) -> InferenceEngineSpec:
    num_gpus_per_engine = server_group_config.num_gpus_per_engine
    assert num_gpus_per_engine <= args.num_gpus_per_node or num_gpus_per_engine % args.num_gpus_per_node == 0, (
        f"group '{server_group_config.worker_type.value}' wants {num_gpus_per_engine=} which neither fits in one node of "
        f"{args.num_gpus_per_node} gpus nor tiles whole nodes, so its ranks would never all be launched"
    )

    scheduling = _compute_inference_engine_scheduling(
        args, server_group_config=server_group_config, group_scaling=group_scaling
    )

    num_workers_total = group_scaling.num_gpus // scheduling.num_gpu_slots_per_worker
    assert num_workers_total % scheduling.num_workers_per_cell == 0, (
        f"group '{server_group_config.worker_type.value}' has {num_workers_total=} which is not a whole number of "
        f"{scheduling.num_workers_per_cell}-worker engines; the trailing engine would have no node to run its "
        f"remaining ranks"
    )

    num_dp_ranks = sglang_num_dp_ranks(
        dp_size=args.sglang.get_value("dp_size", group=server_group_config),
        attn_dp_size=args.sglang.get_value("attn_dp_size", group=server_group_config),
    )
    is_diffusion = server_group_config.engine_kind == EngineKind.DIFFUSION

    return InferenceEngineSpec(
        args=args,
        model_cfg=model_cfg,
        server_group_config=server_group_config,
        group_index=group_index,
        interpreter_prefix=python_argv_prefix(),
        name=compute_engine_pool_id(args, model_idx=model_idx, group_index=group_index),
        category=POOL_CATEGORY_INFERENCE_ENGINE,
        deploy_component=DeployComponent.INFERENCE,
        port_infos=[
            # sglang.multimodal_gen also binds its offline-request broker on port + 1.
            PortInfo(name="primary", static_port=8000, allow_dynamic=True, num_consecutive=2 if is_diffusion else 1),
            PortInfo(
                name="dist_init",
                static_port=9000,
                mode="master",
                allow_dynamic=True,
                num_consecutive=30 + num_dp_ranks,
            ),
            # sglang.multimodal_gen picks its own NCCL port.
            *([] if is_diffusion else [PortInfo(name="nccl", static_port=10000, allow_dynamic=True)]),
            *(
                [PortInfo(name="disaggregation_bootstrap", static_port=11000, allow_dynamic=True)]
                if server_group_config.worker_type == WorkerType.PREFILL
                else []
            ),
            # sglang.multimodal_gen serves neither; its cell then skips activating a gate.
            *(
                []
                if is_diffusion
                else [
                    PortInfo(name="engine_info_bootstrap", static_port=12000, mode="master", allow_dynamic=True),
                    PortInfo(name=GATE_PORT_NAME, static_port=13000, mode="master", allow_dynamic=True),
                ]
            ),
            *(dynamo_launch.sidecar_ports(dp_size=num_dp_ranks) if args.dynamo_config is not None else []),
        ],
        # TODO: reduce complexity around passing around configs later during arguments refactor
        partial_static_meta=StaticMeta(
            values=dict(
                model_id=model_cfg.name,
                worker_type=server_group_config.worker_type.value,
                num_gpus_per_engine=server_group_config.num_gpus_per_engine,
                sglang_api_key=args.sglang.get_value("api_key", group=server_group_config),
                sglang_admin_api_key=args.sglang.get_value("admin_api_key", group=server_group_config),
                needs_offload=server_group_config.needs_offload,
                update_weights=model_cfg.update_weights,
                health_check_timeout_seconds=compute_health_check_timeout_seconds(pp_size=server_group_config.pp_size),
            ),
        ),
    )


def compute_inference_engine_env_vars(args, *, pp_size: int, health_check_timeout_seconds: int) -> dict[str, str]:
    env_vars = {name: "1" for name in NOSET_VISIBLE_DEVICES_ENV_VARS_LIST} | {
        key: os.environ.get(key, default_val)
        for key, default_val in {
            # DeepEP/NVSHMEM's internal NCCL conflicts with our NCCL and hangs under CUDA graphs.
            "NVSHMEM_DISABLE_NCCL": "1",
            "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "false",
            "SGLANG_DG_CACHE_DIR_PER_PROCESS": "1",
            "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "false",
            "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "true",
            "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT": "true",
            "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
            "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "false",
            # Keep server-side idle closure well after the HTTP client's default 5s expiry. Engines Miles does not
            # launch (--rollout-external-engine-addrs, custom providers) keep SGLang's 5s and can still race the
            # client: https://github.com/radixark/miles/pull/3982
            "SGLANG_TIMEOUT_KEEP_ALIVE": "60",
            "SGLANG_EXPOSE_OWN_ENV_VARS": "1",
        }.items()
    }
    # The cell's startup probe waits on this same budget.
    env_vars["SGLANG_HEALTH_CHECK_TIMEOUT"] = str(health_check_timeout_seconds)
    if args.sglang_pp_layer_partition is not None and pp_size > 1:
        env_vars["SGLANG_PP_LAYER_PARTITION"] = args.sglang_pp_layer_partition
    if args.dumper_enable or args.dumper_inference:
        from miles.utils import dumper_utils

        env_vars.update(dumper_utils.get_sglang_env(args))
    # Match the trainer's temperature-scaled logprobs on every worker,
    # overriding inherited environment and dumper settings.
    env_vars["SGLANG_RETURN_ORIGINAL_LOGPROB"] = "0"
    return env_vars
