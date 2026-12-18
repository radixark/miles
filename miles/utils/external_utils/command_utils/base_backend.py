from __future__ import annotations

import fcntl
import logging
import os
import re
import shlex
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Literal, get_args

from miles.utils.audit_utils.config_snapshot.enabled import SNAPSHOT_TESTING_ENABLED
from miles.utils.external_utils.command_utils.common import (
    ArgvManipulator,
    _parse_extra_env_vars,
    _pythonpath_with_sources,
    create_run_id,
    detect_hardware,
    repo_base_dir,
    run_shell_command,
)
from miles.utils.external_utils.command_utils.helm_backend.launcher.command_wrapper import Helm, Kubectl
from miles.utils.external_utils.command_utils.helm_backend.launcher.manifest_types import Manifest
from miles.utils.external_utils.model_args_utils import shell_safe_model_args
from miles.utils.port_range import ray_worker_port_args
from miles.utils.pydantic_utils import FrozenStrictBaseModel
from miles.utils.test_utils.snapshot import SNAPSHOT_RECORD_DIR_ENV_VAR
from miles.utils.typer_utils import dataclass_from_env
from miles.utils.workers.types import ClusterBackend, DeployComponent, HotRestartComponent, parse_hot_restart

logger = logging.getLogger(__name__)
_CONFIG_SNAPSHOT_LAUNCH_COUNTS: dict[str, int] = {}


CONVERSION_VERSION_FILE = "miles_conversion_version.txt"
# Bump when a conversion this checkout writes would not load on a checkout holding another value:
# the skip path trusts a cache only when the stamp equals the running checkout's value, so every
# weight layout change bumps it. Values 1 and 2 were written briefly by an earlier numbering and
# are never trusted. 3: the layouts before the head-sharded linear-attention layer.
# 4: Qwen3.5 / Qwen3-Next GDN weights in group-major rows. 5: Kimi-K3 KDA under linear_attn.*.
CONVERSION_VERSION = "6"


class LaunchGuard:
    def before_defuse(
        self, release: str, *, namespace: str, superseded_state_file: Path | None, state_file: Path | None
    ) -> None:
        pass

    def delete_uninstall_job(self, name: str, *, namespace: str, check: bool = False) -> None:
        Kubectl.delete_job(name, namespace=namespace, check=check)

    def upgrade(
        self, *, release: str, namespace: str, chart: str | Path, values_files: list[str | Path], ci_runner: str
    ) -> None:
        Helm.upgrade(release=release, namespace=namespace, chart=chart, values_files=values_files, ci_runner=ci_runner)

    def get_manifest(self, release: str, namespace: str) -> Manifest | None:
        return Helm.get_manifest(release, namespace)


@dataclass
class CommandUtilConfig:
    cluster_backend: ClusterBackend = ClusterBackend.RAY
    namespace: str = ""
    helm_values: tuple[str, ...] = ()
    # The CI runner whose job launches this; empty outside CI. A runner takes one job at a time, so a CI release
    # that carries its name and is not this run's is a leftover.
    ci_runner: str = ""

    @classmethod
    def from_env(cls, **kwargs: Any) -> CommandUtilConfig:
        return dataclass_from_env(cls, overrides=kwargs)

    def create_backend(self) -> BaseCommandBackend:
        match self.cluster_backend:
            case ClusterBackend.KUBERNETES:
                from miles.utils.external_utils.command_utils.helm_backend.backend import KubernetesCommandBackend

                return KubernetesCommandBackend(self)
            case ClusterBackend.RAY:
                from miles.utils.external_utils.command_utils.ray_backend.backend import RayCommandBackend

                return RayCommandBackend(self)
            case ClusterBackend.MONARCH:
                from miles.utils.external_utils.command_utils.monarch_backend.backend import MonarchCommandBackend

                return MonarchCommandBackend(self)


# This class can be extended by concrete scripts
@dataclass
class ExecuteTrainConfig(CommandUtilConfig):
    cuda_core_dump: bool = False
    num_nodes: int = field(default_factory=lambda: int(os.environ.get("SLURM_JOB_NUM_NODES", "1")))
    extra_env_vars: str = ""
    # os.pathsep-separated; ahead of execute_train's extra_python_paths, as --extra-env-vars wins over its env
    extra_python_paths: str = ""
    output_dir: str = "/root/shared_data"
    deploy_component: DeployComponent = DeployComponent.ALL
    deploy_instance_id: str | None = None
    hot_restart: str = ""
    run_id: str = field(default_factory=create_run_id)
    run_uuid: str | None = None
    skip_upgrade_check: bool = False
    external_mooncake: bool = False
    ray_submission_id: str | None = None
    # stop ray with SIGTERM and a grace period, and skip the pkill -9 sweep: a SIGKILL of a process holding a TPU can
    # take the host's TPU session, and an engine sharing it, down with it
    graceful_ray_stop: bool = False

    @property
    def parsed_hot_restart(self) -> list[HotRestartComponent]:
        return parse_hot_restart(self.hot_restart)


def default_config(config_class: type = ExecuteTrainConfig) -> ExecuteTrainConfig:
    return dataclass_from_env(config_class)


class ExecuteTrainRequest(FrozenStrictBaseModel):
    train_args: str
    num_gpus_per_node: int
    megatron_model_type: str | None
    train_script: str
    train_backend_fsdp: bool
    extra_env_vars: dict[str, str]
    # source trees the training job imports ahead of the backend's own; each is looked up where the job runs
    extra_python_paths: tuple[str, ...] = ()
    megatron_path: str
    before_ray_job_submit: Callable[[], None] | None
    job_lifetime: Literal["independent", "launcher"] = "independent"
    prepare_cmd: dict[str, str]
    extra_manifests: list[str]


CLUSTER_BACKEND_FLAG = "--cluster-backend"
_DEPLOY_COMPONENT_FLAG = "--deploy-component"
_RUN_UUID_FLAG = "--run-uuid"

TRAINER_ROLE = "trainer"
_PREPARE_CMD_ROLES = frozenset({TRAINER_ROLE})


_DELEGATING_METHODS = ("execute_train", "exec_command_cpu", "exec_command_gpu", "exec_command_multi_node")


class BaseCommandBackend(ABC):
    def __init__(self, config: CommandUtilConfig) -> None:
        from miles.utils.logging_utils import configure_logger_raw

        assert isinstance(config, CommandUtilConfig), "config must be a CommandUtilConfig"
        configure_logger_raw("launcher")
        self.config = config

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        for name in _DELEGATING_METHODS:
            assert name not in vars(cls), (
                f"{cls.__name__} defines its own {name}, but every command any backend runs has to pass through "
                f"the one BaseCommandBackend defines, so that stubbing that single method out cannot be bypassed "
                f"by a backend nobody remembered to name; implement _{name}_inner instead"
            )

    def execute_train(
        self,
        train_args: str,
        num_gpus_per_node: int,
        megatron_model_type: str | None,
        train_script: str = "train.py",
        before_ray_job_submit: Callable[[], None] | None = None,
        extra_env_vars: dict[str, str] | None = None,
        extra_python_paths: Sequence[str] = (),
        megatron_path: str = "/root/Megatron-LM",
        job_lifetime: Literal["independent", "launcher"] = "independent",
        prepare_cmd: dict[str, str] | None = None,
        extra_manifests: list[str] | None = None,
        config: ExecuteTrainConfig | None = None,
        guard: LaunchGuard | None = None,
    ) -> None:
        if config is None:
            assert isinstance(
                self.config, ExecuteTrainConfig
            ), "execute_train requires an ExecuteTrainConfig, either as config or as the backend's config"
            config = self.config

        assert config.cluster_backend is self.config.cluster_backend, (
            f"This backend was built to talk to {self.config.cluster_backend.value}, but the launch it is handed "
            f"describes a run on {config.cluster_backend.value}, so everything this launch installs would be named "
            f"for one cluster and installed onto the other; build the backend from the config of the launch"
        )

        assert job_lifetime in ("independent", "launcher")
        extra_env_vars = extra_env_vars if extra_env_vars is not None else {}
        # nothing reads this variable any more, so an old export would be ignored without a word
        if "MILES_ROUTER_EXTERNAL_HOST" in {**os.environ, **resolve_extra_env_vars(extra_env_vars, config)}:
            raise ValueError(
                "MILES_ROUTER_EXTERNAL_HOST is no longer read. Pass --session-server-external-host for one host that "
                "reaches every session server, or set MILES_NODE_EXTERNAL_IP on each node to its own address."
            )
        assert not (
            config.parsed_hot_restart and config.cluster_backend is not ClusterBackend.KUBERNETES
        ), "--hot-restart is only supported on the kubernetes backend"

        prepare_cmd = prepare_cmd if prepare_cmd is not None else {}
        assert set(prepare_cmd) <= _PREPARE_CMD_ROLES, (
            f"prepare_cmd names the roles {sorted(set(prepare_cmd) - _PREPARE_CMD_ROLES)}, but a backend only "
            f"knows how to run a preparation command for {sorted(_PREPARE_CMD_ROLES)}"
        )
        if not os.path.isabs(train_script):
            train_script = f"{repo_base_dir}/{train_script}"
        extra_python_paths = (*filter(None, config.extra_python_paths.split(os.pathsep)), *extra_python_paths)
        relative = [path for path in extra_python_paths if not os.path.isabs(path)]
        assert not relative, f"extra_python_paths {relative} are relative, but the job resolves them in its own cwd"
        # the chart refuses a `..` segment, so both backends get the path it names
        extra_python_paths = tuple(os.path.normpath(path) for path in extra_python_paths)

        train_argv = shlex.split(train_args)
        train_backend_megatron = ArgvManipulator.get_effective(train_argv, "--train-backend") in (None, "megatron")
        assert train_backend_megatron == (megatron_model_type is not None), (
            f"megatron_model_type must be set for a Megatron run and omitted otherwise "
            f"(megatron={train_backend_megatron}, megatron_model_type={megatron_model_type!r})"
        )
        _assert_train_args_name_no_other_backend(train_argv, cluster_backend=config.cluster_backend.value)
        _assert_train_args_name_no_other_deploy_component(train_argv, deploy_component=config.deploy_component.value)
        train_args = f"{train_args} {_DEPLOY_COMPONENT_FLAG} {config.deploy_component.value}"
        if config.deploy_instance_id is not None:
            train_args = f"{train_args} --deploy-instance-id {config.deploy_instance_id}"
        if config.run_uuid is not None:
            _assert_train_args_name_no_other_run_uuid(train_argv, run_uuid=config.run_uuid)
            train_args = f"{train_args} {_RUN_UUID_FLAG} {config.run_uuid}"

        if SNAPSHOT_TESTING_ENABLED:
            train_args = _add_config_snapshot_name(train_args)
        self._execute_train_inner(
            request=ExecuteTrainRequest(
                train_args=train_args,
                num_gpus_per_node=num_gpus_per_node,
                megatron_model_type=megatron_model_type,
                train_script=train_script,
                train_backend_fsdp=not train_backend_megatron,
                extra_env_vars=extra_env_vars if extra_env_vars is not None else {},
                extra_python_paths=extra_python_paths,
                megatron_path=megatron_path,
                before_ray_job_submit=before_ray_job_submit,
                job_lifetime=job_lifetime,
                prepare_cmd=prepare_cmd,
                extra_manifests=extra_manifests if extra_manifests is not None else [],
            ),
            config=config,
            guard=guard,
        )

    def convert_checkpoint(
        self,
        model_name,
        megatron_model_type,
        num_gpus_per_node: int,
        multinode: bool = False,
        num_nodes: int | None = None,
        extra_args: str = "",
        dir_dst: str = "/root/models",
        hf_checkpoint: str | None = None,
        megatron_path: str = "/root/Megatron-LM",
        command_env_vars: dict[str, str] | None = None,
    ):
        hf_checkpoint = hf_checkpoint or f"/root/models/{model_name}"

        path_dst = f"{dir_dst}/{model_name}_torch_dist"
        with exclusive_path_lock(path_dst):
            tracker = Path(path_dst) / "latest_checkpointed_iteration.txt"
            stamp = Path(path_dst) / CONVERSION_VERSION_FILE
            cached = tracker.exists() and tracker.read_text().strip() == "release"
            if cached and stamp.exists() and stamp.read_text().strip() == CONVERSION_VERSION:
                logger.info(f"convert_checkpoint skip {path_dst} since tracker is 'release'")
                return
            if cached:
                logger.info(f"convert_checkpoint redo {path_dst}: converted before layout {CONVERSION_VERSION}")

            multinode_args = ""
            if multinode:
                multinode_args = (
                    "--master-addr {{master_addr}} "
                    "--master-port 23456 "
                    "--nnodes={{nnodes}} "
                    "--node-rank {{node_rank}} "
                )

            if multinode:
                fn = partial(self.exec_command_multi_node, num_nodes=num_nodes, num_gpus_per_node=num_gpus_per_node)
            else:
                fn = partial(self.exec_command_gpu, num_gpus_per_node=num_gpus_per_node)
            pythonpath = shlex.quote(_pythonpath_with_sources(megatron_path))
            fn(
                f"PYTHONPATH={pythonpath} "
                f"torchrun "
                f"--nproc-per-node {num_gpus_per_node} "
                f"{multinode_args}"
                f"{repo_base_dir}/tools/convert_hf_to_torch_dist.py "
                f"{shell_safe_model_args(megatron_model_type)} "
                f"--hf-checkpoint {hf_checkpoint} "
                f"--save {path_dst} "
                f"{extra_args}",
                command_env_vars=command_env_vars,
            )
            stamp.parent.mkdir(parents=True, exist_ok=True)
            stamp.write_text(CONVERSION_VERSION)

    def ssh_start_ray_workers(
        self,
        master_addr: str,
        num_gpus_per_node: int,
        hostfile: str = "/root/mpi_rack_hostfile",
        head_host: str | None = None,
    ):
        """Join every host in an MPI-style hostfile to the ray cluster over ssh, in parallel.

        Ray itself cannot bring up the workers: the head is already running locally and the
        workers have no agent yet. Pass this as `execute_train(before_ray_job_submit=...)` so
        the cluster is complete before the job is submitted.
        """
        head_host = head_host or master_addr
        self.exec_command_cpu(
            f"for worker_ip in $(awk '{{print $1}}' {hostfile}); do "
            f'if [ "$worker_ip" = {shlex.quote(head_host)} ]; then continue; fi; '
            'echo "Starting Ray worker on $worker_ip"; '
            'ssh root@"$worker_ip" '
            '"pkill -9 sglang ; ray stop --force ; pkill -9 miles ; '
            f"{_escape_for_double_quotes(_ray_token_auth_env_assignments())}"
            f"ray start --address={master_addr}:6379 --num-gpus {num_gpus_per_node} "
            f'--node-ip-address $worker_ip --disable-usage-stats{ray_worker_port_args()}" & '
            "done; wait"
        )

    def hf_download_dataset(self, full_name: str, data_dir: str = "/root/datasets"):
        _, partial_name = full_name.split("/")
        self.exec_command_cpu(f"hf download --repo-type dataset {full_name} --local-dir {data_dir}/{partial_name}")

    def fp8_cast_bf16(self, path_src, path_dst):
        with exclusive_path_lock(path_dst):
            sentinel = Path(path_dst) / "model.safetensors.index.json"
            if sentinel.exists():
                logger.info(f"fp8_cast_bf16 skip {path_dst} since {sentinel} exists")
                return

            self.exec_command_gpu(
                f"python {repo_base_dir}/tools/fp8_cast_bf16.py "
                f"--input-fp8-hf-path {path_src} "
                f"--output-bf16-hf-path {path_dst} "
            )

    def exec_command_gpu_once(self, cmd: str, path_dst: str, command_env_vars: dict[str, str] | None = None):
        """Run `cmd`, which writes `path_dst`, unless an earlier run on this host finished it.

        The converters copy the source's index files first, so nothing inside `path_dst`
        marks completion; a sibling `<path_dst>.done` written after `cmd` succeeds does.
        """
        done = Path(f"{path_dst}.done")
        with exclusive_path_lock(path_dst):
            if done.exists():
                logger.info(f"exec_command_gpu_once skip {path_dst} since {done} exists")
                return

            self.exec_command_cpu(f"rm -rf {shlex.quote(path_dst)}")
            self.exec_command_gpu(cmd, command_env_vars=command_env_vars)
            done.touch()

    def api_server_host(self, config: ExecuteTrainConfig) -> str:
        return "localhost"

    @abstractmethod
    def _execute_train_inner(
        self, *, request: ExecuteTrainRequest, config: ExecuteTrainConfig, guard: LaunchGuard | None
    ) -> None: ...

    # `command_env_vars` is the one way to hand a command variables: a GPU or multi-node command runs in a Kubernetes
    # pod or on another ray node, neither of which ever sees this process's os.environ.
    def exec_command_cpu(
        self, cmd: str, capture_output: bool = False, command_env_vars: dict[str, str] | None = None
    ) -> str | None:
        return self._exec_command_cpu_inner(
            _with_command_env_vars(cmd, command_env_vars), capture_output=capture_output
        )

    def exec_command_gpu(
        self,
        cmd: str,
        capture_output: bool = False,
        num_gpus_per_node: int | None = None,
        command_env_vars: dict[str, str] | None = None,
    ) -> str | None:
        return self._exec_command_gpu_inner(
            _with_command_env_vars(cmd, command_env_vars),
            capture_output=capture_output,
            num_gpus_per_node=num_gpus_per_node,
        )

    def exec_command_multi_node(
        self,
        cmd: str,
        capture_output: bool = False,
        num_nodes: int | None = None,
        num_gpus_per_node: int | None = None,
        command_env_vars: dict[str, str] | None = None,
    ) -> list[str | None]:
        return self._exec_command_multi_node_inner(
            _with_command_env_vars(cmd, command_env_vars),
            capture_output=capture_output,
            num_nodes=num_nodes,
            num_gpus_per_node=num_gpus_per_node,
        )

    def _exec_command_cpu_inner(self, cmd: str, capture_output: bool = False) -> str | None:
        return run_shell_command(cmd, capture_output=capture_output)

    @abstractmethod
    def _exec_command_gpu_inner(
        self, cmd: str, capture_output: bool = False, num_gpus_per_node: int | None = None
    ) -> str | None: ...

    @abstractmethod
    def _exec_command_multi_node_inner(
        self,
        cmd: str,
        capture_output: bool = False,
        num_nodes: int | None = None,
        num_gpus_per_node: int | None = None,
    ) -> list[str | None]: ...


def _with_command_env_vars(cmd: str, command_env_vars: dict[str, str] | None) -> str:
    if not command_env_vars:
        return cmd
    # a value is quoted, so a placeholder in it would reach a Kubernetes pod as `${JOB_COMPLETION_INDEX}`, unexpanded
    templated = sorted(name for name, value in command_env_vars.items() if "{{" in value)
    assert (
        not templated
    ), f"command_env_vars {templated} hold a {{{{...}}}} placeholder: put it in the command itself instead"
    assignments = " ".join(f"{name}={shlex.quote(value)}" for name, value in command_env_vars.items())
    return f"export {assignments} && {cmd}"


def resolve_extra_env_vars(extra_env_vars: dict[str, str], config: ExecuteTrainConfig) -> dict[str, str]:
    return {
        **extra_env_vars,
        **_parse_extra_env_vars(config.extra_env_vars),
    }


@contextmanager
def exclusive_path_lock(path_dst: str):
    """Serialize prepare steps racing on a cache dir shared between runners on one host."""
    path = Path(path_dst)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        yield


def resolve_hardware(config: ExecuteTrainConfig) -> str:
    """`auto` asks the node the launcher runs on; anything explicit overrides it."""
    if config.hardware == "auto":
        hardware = detect_hardware()
        print(f"detected --hardware {hardware}", file=sys.stderr, flush=True)
    else:
        hardware = config.hardware
    supported = get_args(config.__dataclass_fields__["hardware"].type)
    assert hardware in supported, f"{type(config).__name__} has no verified profile for {hardware}"
    return hardware


# not RAY_AUTH_TOKEN: the token itself would land on a command line
_RAY_TOKEN_AUTH_ENV_VARS = ("RAY_AUTH_MODE", "RAY_AUTH_TOKEN_PATH")


def _ray_token_auth_env_assignments() -> str:
    """Shell assignments that start a `ray start` on another host with this process's Ray token settings.

    ssh does not carry the environment over, and a worker started without them cannot join a head that requires a token.
    """
    if os.environ.get("RAY_AUTH_MODE") == "token" and "RAY_AUTH_TOKEN" in os.environ:
        raise ValueError(
            "RAY_AUTH_TOKEN holds the token itself, and starting a worker over ssh would write it into a command line "
            "and into the launcher's log. Write the token to a file that every node can read and set "
            "RAY_AUTH_TOKEN_PATH to that file instead."
        )
    return "".join(
        f"{name}={shlex.quote(os.environ[name])} " for name in _RAY_TOKEN_AUTH_ENV_VARS if name in os.environ
    )


def _escape_for_double_quotes(text: str) -> str:
    return re.sub(r'([\\"$`])', r"\\\1", text)


def _assert_train_args_name_no_other_deploy_component(train_argv: list[str], *, deploy_component: str) -> None:
    conflicting = sorted(set(ArgvManipulator.get(train_argv, _DEPLOY_COMPONENT_FLAG)) - {deploy_component})
    assert not conflicting, (
        f"This launch deploys the {deploy_component} part of the run, and everything it installs is named after "
        f"that, so its pods cannot be told {_DEPLOY_COMPONENT_FLAG} {conflicting}; set "
        f"ExecuteTrainConfig.deploy_component instead of naming it in the train arguments"
    )


def _assert_train_args_name_no_other_run_uuid(train_argv: list[str], *, run_uuid: str) -> None:
    conflicting = sorted(set(ArgvManipulator.get(train_argv, _RUN_UUID_FLAG)) - {run_uuid})
    assert (
        not conflicting
    ), f"the train arguments already say {_RUN_UUID_FLAG} {conflicting}, but this launch drives run {run_uuid}"


def _add_config_snapshot_name(train_args: str) -> str:
    if not os.environ.get(SNAPSHOT_RECORD_DIR_ENV_VAR):
        return train_args
    argv = shlex.split(train_args)
    if not ArgvManipulator.is_defined(argv=argv, flag="--ci-test"):
        return train_args
    if ArgvManipulator.is_defined(argv=argv, flag="--ci-disable-config-snapshot"):
        return train_args
    if ArgvManipulator.is_defined(argv=argv, flag="--config-snapshot-name"):
        return train_args

    script = Path(sys.argv[0]).resolve()
    relative = script.relative_to(repo_base_dir)
    name = relative.with_suffix("").as_posix()
    index = _CONFIG_SNAPSHOT_LAUNCH_COUNTS.get(name, 0)
    _CONFIG_SNAPSHOT_LAUNCH_COUNTS[name] = index + 1
    return f"{train_args} --config-snapshot-name {shlex.quote(f'{name}/run-{index:04d}')}"


def _declared_cluster_backends(train_argv: list[str]) -> list[str]:
    return ArgvManipulator.get(train_argv, CLUSTER_BACKEND_FLAG)


def _assert_train_args_name_no_other_backend(train_argv: list[str], *, cluster_backend: str) -> None:
    conflicting = sorted(set(_declared_cluster_backends(train_argv)) - {cluster_backend})
    assert not conflicting, (
        f"This run is launched onto {cluster_backend}, so its pods have to be told {CLUSTER_BACKEND_FLAG} "
        f"{cluster_backend}, but the train args already say {conflicting}; drop that flag or launch with the "
        f"backend it names"
    )
