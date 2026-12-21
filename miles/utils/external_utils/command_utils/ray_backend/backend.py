import os
import shlex

from miles.utils.external_utils.command_utils.base_backend import (
    BaseCommandBackend,
    ExecuteTrainConfig,
    ExecuteTrainRequest,
    LaunchGuard,
    resolve_extra_env_vars,
)
from miles.utils.external_utils.command_utils.common import (
    MOONCAKE_BACKEND_NAME,
    OBJECT_STORE_BACKEND_FLAG,
    ArgvManipulator,
    _pythonpath_with_sources,
    get_bool_env_var,
    get_mooncake_master_port,
    run_shell_command,
    train_env_vars,
)
from miles.utils.external_utils.command_utils.ray_backend.command import (
    exec_command_all_ray_nodes,
    start_mooncake_master,
)
from miles.utils.external_utils.model_args_utils import shell_safe_model_args
from miles.utils.external_utils.ray_job import run_ray_job
from miles.utils.port_range import ray_worker_port_args


# SIGTERM, then SIGKILL only after the grace period; ray's default waits 16 s
_GRACEFUL_RAY_STOP = "ray stop --grace-period 60"


class RayCommandBackend(BaseCommandBackend):
    def _execute_train_inner(
        self, *, request: ExecuteTrainRequest, config: ExecuteTrainConfig, guard: LaunchGuard | None
    ) -> None:
        assert not request.extra_manifests, (
            "extra_manifests are objects a helm release installs beside the run, and a ray launch installs no "
            "release; launch onto kubernetes, or start what they describe yourself"
        )
        external_ray = get_bool_env_var("MILES_SCRIPT_EXTERNAL_RAY")
        master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
        mooncake_master_port = (
            None if config.external_mooncake else self._resolve_mooncake_master_port(request.train_args)
        )
        job_env_vars = resolve_extra_env_vars(request.extra_env_vars, config)

        self._clean_up_previous_run(external_ray=external_ray, graceful=config.graceful_ray_stop)

        if not external_ray:
            # TPU uses Ray's auto-detected TPU resource rather than fake --num-gpus slots (avoid importing
            # TpuPlatform, which pulls in torch_tpu on CPU-only launcher hosts); neuron still uses "GPU".
            accelerator = job_env_vars.get("MILES_ACCELERATOR") or os.environ.get("MILES_ACCELERATOR")
            gpu_args = "" if accelerator == "tpu" else f" --num-gpus {request.num_gpus_per_node}"
            self.exec_command_cpu(
                # will prevent ray from buffering stdout/stderr
                f"export PYTHONUNBUFFERED=1 && "
                f"ray start --head --node-ip-address {master_addr}{gpu_args} --disable-usage-stats"
                f"{ray_worker_port_args()}"
            )

        if mooncake_master_port is not None:
            start_mooncake_master(rpc_port=mooncake_master_port, run_command=self.exec_command_cpu)

        for cmd in request.prepare_cmd.values():
            self.exec_command_multi_node(cmd)

        if (f := request.before_ray_job_submit) is not None:
            f()

        runtime_env_vars = train_env_vars(
            request, self._ray_env_vars(master_addr=master_addr, job_env_vars=job_env_vars), config=config
        )
        runtime_env_vars["PYTHONPATH"] = _pythonpath_with_sources(
            request.megatron_path, runtime_env_vars.get("PYTHONPATH"), leading=request.extra_python_paths
        )

        if get_bool_env_var("MILES_SCRIPT_ENABLE_RAY_SUBMIT", "1"):
            model_args = shell_safe_model_args(request.megatron_model_type)
            try:
                run_ray_job(
                    entrypoint=f"python3 {shlex.quote(request.train_script)} {model_args} {request.train_args}",
                    runtime_env={"env_vars": runtime_env_vars},
                    job_lifetime=request.job_lifetime,
                    submission_id=config.ray_submission_id,
                )
            finally:
                if request.job_lifetime == "launcher" and not external_ray:
                    self.exec_command_cpu(_GRACEFUL_RAY_STOP if config.graceful_ray_stop else "ray stop --force")

    def _resolve_mooncake_master_port(self, train_args: str) -> int | None:
        train_argv = shlex.split(train_args)
        if ArgvManipulator.get_effective(train_argv, OBJECT_STORE_BACKEND_FLAG) != MOONCAKE_BACKEND_NAME:
            return None

        return get_mooncake_master_port(train_argv)

    def _exec_command_gpu_inner(
        self, cmd: str, capture_output: bool = False, num_gpus_per_node: int | None = None
    ) -> str | None:
        return run_shell_command(cmd, capture_output=capture_output)

    def _exec_command_multi_node_inner(
        self,
        cmd: str,
        capture_output: bool = False,
        num_nodes: int | None = None,
        num_gpus_per_node: int | None = None,
    ) -> list[str | None]:
        return exec_command_all_ray_nodes(cmd, capture_output=capture_output, num_nodes=num_nodes)

    def _clean_up_previous_run(self, external_ray: bool, graceful: bool) -> None:
        if graceful:
            if not external_ray:
                self.exec_command_cpu(_GRACEFUL_RAY_STOP)
            return
        self.exec_command_cpu(
            "pkill -9 sglang; "
            "sleep 3; "
            f"{'' if external_ray else 'ray stop --force; '}"
            f"{'' if external_ray else 'pkill -9 ray; '}"
            # cannot be run in CI, o/w kill the parent script
            # TODO: do we really need this kill? (or can we instead kill miles)
            # "pkill -9 python; "
            "pkill -9 miles; "
            "sleep 3; "
            f"{'' if external_ray else 'pkill -9 ray; '}"
            # "pkill -9 python; "
            "pkill -9 miles; "
            "pkill -9 redis; "
            "true; "
        )

    def _check_has_nvlink(self) -> bool:
        output = self.exec_command_gpu(
            "nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l", capture_output=True
        )
        return int(output) > 0

    def _ray_env_vars(self, master_addr: str, *, job_env_vars: dict[str, str]) -> dict[str, str]:
        return {
            # a get() default is evaluated eagerly, which would probe even when already decided; the job env
            # outranks this value in train_env_vars anyway, so naming it there is enough to skip the probe
            "NCCL_NVLS_ENABLE": job_env_vars.get("NCCL_NVLS_ENABLE")
            or os.environ.get("NCCL_NVLS_ENABLE")
            or str(int(self._check_has_nvlink())),
            **{
                k: os.environ[k]
                for k in ("NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "NCCL_DEBUG", "NCCL_DEBUG_FILE")
                if k in os.environ
            },
            "no_proxy": f"127.0.0.1,{master_addr}",
            # This is needed by megatron / torch distributed in multi-node setup
            "MASTER_ADDR": master_addr,
        }
