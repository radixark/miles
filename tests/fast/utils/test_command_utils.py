import json
import os
import platform
import shlex
import subprocess
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from tests.fast.launch_scripts.py_harness import launcher_hardware_literals
from tests.fast.utils.command_recorder import patch_helper, record_commands

import miles.utils.external_utils.command_utils as command_utils
from miles.utils.audit_utils.config_snapshot.generated_value_registry import (
    GENERATED_VALUES_ENV_VAR,
    generated_value_registry,
)
from miles.utils.external_utils.command_utils import base_backend, common
from miles.utils.external_utils.command_utils.base_backend import ExecuteTrainRequest
from miles.utils.external_utils.command_utils.helm_backend import command_job
from miles.utils.external_utils.command_utils.helm_backend.backend import KubernetesCommandBackend
from miles.utils.external_utils.command_utils.ray_backend import backend as ray_backend
from miles.utils.external_utils.command_utils.ray_backend import command as ray_command
from miles.utils.external_utils.command_utils.ray_backend.backend import RayCommandBackend
from miles.utils.external_utils.model_args_utils import load_model_args
from miles.utils.file_arg_utils import resolve_file_arg
from miles.utils.test_utils.snapshot import SNAPSHOT_RECORD_DIR_ENV_VAR
from miles.utils.tracking_utils.ci_history import RECORD_DIR_ENV as CI_GATE_RECORD_DIR_ENV
from miles.utils.typer_utils import SCRIPT_ENV_VAR_PREFIX


def _backend():
    return command_utils.default_config().create_backend()


@pytest.fixture(autouse=True)
def bare_environment(monkeypatch):
    """Every test here launches onto ray, and a workbench pod exports variables that choose another backend."""
    for name in [key for key in os.environ if key.startswith(SCRIPT_ENV_VAR_PREFIX)]:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def commands(monkeypatch):
    recorded = record_commands(monkeypatch)
    patch_helper(monkeypatch, "_check_has_nvlink", lambda self: False, backend_class=RayCommandBackend)
    for name in ("RAY_ADDRESS", "NCCL_NVLS_ENABLE", "WANDB_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MILES_SCRIPT_ENABLE_RAY_SUBMIT", "1")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    return recorded


def _runtime_env(submit_command):
    arg = next(arg for arg in shlex.split(submit_command) if arg.startswith("--runtime-env-json="))
    return json.loads(arg.split("=", 1)[1])["env_vars"]


def _submit(commands):
    submits = [command for command in commands if "ray job submit" in command]
    assert submits, f"no ray job submit was recorded, only {commands}"
    return submits[-1]


class TestTheRecorderCoversEveryBackendTheEnvironmentCanChoose:
    @pytest.fixture
    def submitted_jobs(self, monkeypatch) -> list[str]:
        """Stand in for the cluster: record what would have been installed instead of installing it."""
        from miles.utils.external_utils.command_utils.helm_backend import command_job

        submitted: list[str] = []

        def fake_run_on_nodes(context, cmd: str, **kwargs) -> list[str | None]:
            submitted.append(cmd)
            return [None]

        monkeypatch.setattr(command_job, "run_on_nodes", fake_run_on_nodes)
        return submitted

    @pytest.fixture
    def kubernetes_environment(self, monkeypatch) -> None:
        """A workbench pod exports exactly these, and dataclass_from_env reads them like command line options."""
        monkeypatch.setenv("MILES_SCRIPT_CLUSTER_BACKEND", "kubernetes")
        monkeypatch.setenv("MILES_SCRIPT_NAMESPACE", "miles-someones-namespace")

    @pytest.fixture
    def recorded(self, monkeypatch, kubernetes_environment, submitted_jobs) -> list[str]:
        return record_commands(monkeypatch)

    def test_a_kubernetes_environment_records_a_gpu_command_instead_of_installing_a_job(
        self, recorded, submitted_jobs
    ):
        """A stub naming only the ray backend leaves the kubernetes one live, and a fast test then takes real gpus."""
        _backend().exec_command_gpu("nvidia-smi", num_gpus_per_node=8)

        assert submitted_jobs == []
        assert recorded == ["nvidia-smi"]

    def test_a_kubernetes_environment_records_a_multi_node_command_instead_of_installing_a_job(
        self, recorded, submitted_jobs
    ):
        """The multi-node form is the one convert_checkpoint reaches, i.e. the one that really installed a Job."""
        _backend().exec_command_multi_node("torchrun --nnodes={{nnodes}}", num_nodes=2, num_gpus_per_node=8)

        assert submitted_jobs == []
        assert recorded == ["[multi_node num_nodes=2] torchrun --nnodes={{nnodes}}"]

    def test_a_kubernetes_environment_converts_a_checkpoint_without_reaching_the_cluster(
        self, recorded, submitted_jobs, tmp_path
    ):
        """This is the observed incident: the recorded tmp_path showed up in a Job installed on a real namespace."""
        _backend().convert_checkpoint(
            model_name="Qwen3-4B",
            megatron_model_type="qwen3-4B",
            num_gpus_per_node=8,
            multinode=True,
            num_nodes=2,
            dir_dst=str(tmp_path),
        )

        assert submitted_jobs == []
        assert len(recorded) == 1

    def test_a_backend_added_later_is_refused_the_override_that_caused_this(self):
        """Enumerating backends in the stub is what rotted, so the ban has to be enforced where they are declared."""
        with pytest.raises(AssertionError, match="implement _exec_command_gpu_inner instead"):

            class SlurmCommandBackend(base_backend.BaseCommandBackend):
                def exec_command_gpu(self, cmd, capture_output=False, num_gpus_per_node=None): ...


class TestExecuteTrainConfig:
    def test_num_nodes_reads_the_slurm_allocation_when_the_config_is_built(self, monkeypatch):
        """A plain class-level default would bake in the allocation at import and ignore later changes."""
        monkeypatch.setenv("SLURM_JOB_NUM_NODES", "8")
        assert command_utils.ExecuteTrainConfig().num_nodes == 8

        monkeypatch.delenv("SLURM_JOB_NUM_NODES")
        assert command_utils.ExecuteTrainConfig().num_nodes == 1


class TestConvertCheckpoint:
    @pytest.mark.parametrize("multinode", [False, True])
    @pytest.mark.parametrize("directory", ["model cache", "model's cache", "model $HOME"])
    def test_preserves_literal_paths_in_the_shell(self, monkeypatch, tmp_path, multinode, directory):
        commands = []
        repo = tmp_path / directory / "miles"
        source = tmp_path / directory / "source"
        destination = tmp_path / directory / "output"
        monkeypatch.setattr(base_backend, "repo_base_dir", repo)
        patch_helper(monkeypatch, "exec_command_gpu", lambda self, cmd, **kwargs: commands.append(cmd))
        patch_helper(monkeypatch, "exec_command_multi_node", lambda self, cmd, **kwargs: commands.append(cmd))

        _backend().convert_checkpoint(
            model_name="Qwen3-4B",
            megatron_model_type="qwen3-4B",
            num_gpus_per_node=1,
            multinode=multinode,
            num_nodes=2,
            dir_dst=str(destination),
            hf_checkpoint=str(source),
        )

        # Capture the arguments after real shell parsing without launching a converter or requiring GPUs.
        result = subprocess.run(
            ["bash", "-c", "torchrun() { printf '%s\\0' \"$@\"; }; " + commands[0]],
            check=True,
            capture_output=True,
            text=True,
        )
        argv = result.stdout.rstrip("\0").split("\0")
        assert str(repo / "tools/convert_hf_to_torch_dist.py") in argv
        assert argv[argv.index("--hf-checkpoint") + 1] == str(source)
        assert argv[argv.index("--save") + 1] == str(destination / "Qwen3-4B_torch_dist")

    def test_preserves_source_paths_on_the_pythonpath(self, monkeypatch, tmp_path):
        """The converter runs out-of-process, so miles and megatron must be on its PYTHONPATH."""
        commands = []
        monkeypatch.setenv("PYTHONPATH", "/sglang:/existing")
        patch_helper(
            monkeypatch,
            "exec_command_gpu",
            lambda self, cmd, capture_output=False, **kwargs: commands.append(cmd),
        )

        _backend().convert_checkpoint(
            model_name="model",
            megatron_model_type="qwen3-4B",
            num_gpus_per_node=1,
            dir_dst=str(tmp_path),
            megatron_path="/megatron",
        )

        expected = os.pathsep.join([str(command_utils.repo_base_dir), "/megatron", "/sglang", "/existing"])
        assert f"PYTHONPATH={shlex.quote(expected)} " in commands[0]

    def test_env_vars_travel_in_the_command(self, commands, tmp_path):
        """A Kubernetes Job or another node runs the converter and never sees this process's os.environ."""
        _backend().convert_checkpoint(
            model_name="model",
            megatron_model_type="qwen3-4B",
            num_gpus_per_node=1,
            dir_dst=str(tmp_path),
            command_env_vars={"CONVERT_KEEP_PP1": "1", "CUDA_DEVICE_MAX_CONNECTIONS": "1"},
        )

        assert commands[0].startswith("export CONVERT_KEEP_PP1=1 CUDA_DEVICE_MAX_CONNECTIONS=1 && PYTHONPATH=")

    def test_defaults_the_hf_checkpoint_to_the_model_name(self, commands, tmp_path):
        """Callers that only pass a model name get /root/models/<model_name> as the source."""
        _backend().convert_checkpoint(
            model_name="Qwen3-4B", megatron_model_type="qwen3-4B", num_gpus_per_node=8, dir_dst=str(tmp_path)
        )

        assert "--hf-checkpoint /root/models/Qwen3-4B " in commands[0]
        assert f"--save {tmp_path}/Qwen3-4B_torch_dist " in commands[0]

    def test_an_explicit_hf_checkpoint_wins_over_the_default(self, commands, tmp_path):
        """Callers converting a checkpoint that does not live under /root/models must be honoured."""
        _backend().convert_checkpoint(
            model_name="Qwen3-4B",
            megatron_model_type="qwen3-4B",
            num_gpus_per_node=8,
            dir_dst=str(tmp_path),
            hf_checkpoint="/elsewhere/Qwen3-4B",
        )

        assert "--hf-checkpoint /elsewhere/Qwen3-4B " in commands[0]
        assert "/root/models" not in commands[0]

    def test_skips_an_already_released_destination(self, commands, tmp_path):
        """A tracker reading 'release' plus the current layout stamp means the conversion already finished."""
        dst = tmp_path / "Qwen3-4B_torch_dist"
        dst.mkdir()
        (dst / "latest_checkpointed_iteration.txt").write_text("release\n")
        (dst / base_backend.CONVERSION_VERSION_FILE).write_text(base_backend.CONVERSION_VERSION)

        _backend().convert_checkpoint(
            model_name="Qwen3-4B", megatron_model_type="qwen3-4B", num_gpus_per_node=8, dir_dst=str(tmp_path)
        )

        assert commands == []

    def test_a_fresh_conversion_stamps_the_layout(self, commands, tmp_path):
        """The stamp the skip path reads is written once the conversion has run."""
        _backend().convert_checkpoint(
            model_name="Qwen3-4B", megatron_model_type="qwen3-4B", num_gpus_per_node=8, dir_dst=str(tmp_path)
        )

        stamp = tmp_path / "Qwen3-4B_torch_dist" / base_backend.CONVERSION_VERSION_FILE
        assert stamp.read_text() == base_backend.CONVERSION_VERSION

    @pytest.mark.parametrize("stamp_text", [None, "0"], ids=["unstamped", "stale"])
    def test_reconverts_a_release_written_before_the_current_layout(self, commands, tmp_path, stamp_text):
        """A cached conversion from before a layout change would load scrambled, so it is redone."""
        dst = tmp_path / "Qwen3-4B_torch_dist"
        dst.mkdir()
        (dst / "latest_checkpointed_iteration.txt").write_text("release\n")
        if stamp_text is not None:
            (dst / base_backend.CONVERSION_VERSION_FILE).write_text(stamp_text)

        _backend().convert_checkpoint(
            model_name="Qwen3-4B", megatron_model_type="qwen3-4B", num_gpus_per_node=8, dir_dst=str(tmp_path)
        )

        assert len(commands) == 1

    def test_reruns_when_the_tracker_holds_an_iteration(self, commands, tmp_path):
        """Only the literal 'release' marker counts as done; an iteration number does not."""
        dst = tmp_path / "Qwen3-4B_torch_dist"
        dst.mkdir()
        (dst / "latest_checkpointed_iteration.txt").write_text("42")

        _backend().convert_checkpoint(
            model_name="Qwen3-4B", megatron_model_type="qwen3-4B", num_gpus_per_node=8, dir_dst=str(tmp_path)
        )

        assert len(commands) == 1

    def test_multinode_uses_torchrun_rendezvous_placeholders(self, commands, tmp_path):
        """Multi-node conversion must template the placeholders exec_command_multi_node substitutes."""
        _backend().convert_checkpoint(
            model_name="Qwen3-4B",
            megatron_model_type="qwen3-4B",
            num_gpus_per_node=8,
            multinode=True,
            num_nodes=2,
            dir_dst=str(tmp_path),
            extra_args="--extra 1",
        )

        assert "--master-addr {{master_addr}}" in commands[0]
        assert "--nnodes={{nnodes}}" in commands[0]
        assert "--node-rank {{node_rank}}" in commands[0]
        assert commands[0].endswith("--extra 1")

    def test_single_node_omits_the_rendezvous_placeholders(self, commands, tmp_path):
        """A single-node conversion has nothing to rendezvous with."""
        _backend().convert_checkpoint(
            model_name="Qwen3-4B", megatron_model_type="qwen3-4B", num_gpus_per_node=8, dir_dst=str(tmp_path)
        )

        assert "--master-addr" not in commands[0]


class TestEnvVarsReachTheCommand:
    """A GPU or multi-node command may run in a Kubernetes pod or on another ray node, never under os.environ."""

    @pytest.fixture
    def shell(self, monkeypatch):
        ran: list[str] = []

        def run(cmd, capture_output=False, **kwargs):
            ran.append(cmd)
            return [None] * kwargs.get("completions", 1)

        monkeypatch.setattr(base_backend, "run_shell_command", run)
        monkeypatch.setattr(ray_backend, "run_shell_command", run)
        monkeypatch.setattr(ray_backend, "exec_command_all_ray_nodes", run)
        monkeypatch.setattr(command_job, "run_on_nodes", lambda context, cmd, **kwargs: run(cmd, **kwargs))
        return ran

    @pytest.mark.parametrize("backend_class", [RayCommandBackend, KubernetesCommandBackend])
    @pytest.mark.parametrize("method", ["exec_command_cpu", "exec_command_gpu", "exec_command_multi_node"])
    def test_every_command_exports_them_in_its_own_shell(self, shell, backend_class, method):
        backend = backend_class(command_utils.ExecuteTrainConfig(namespace="rl"))
        nodes = {"num_nodes": 1} if method == "exec_command_multi_node" else {}
        value = "it's here"

        getattr(backend, method)("python3 probe.py", command_env_vars={"PROBE": value, "RANK": "0"}, **nodes)

        assert shell == [f"export PROBE={shlex.quote(value)} RANK=0 && python3 probe.py"]

    def test_a_placeholder_in_a_value_is_refused(self, shell):
        """Quoted, it would expand on Ray but reach a Kubernetes pod literally."""
        backend = KubernetesCommandBackend(command_utils.ExecuteTrainConfig(namespace="rl"))

        with pytest.raises(AssertionError, match=r"\['RANK'\] hold a \{\{\.\.\.\}\} placeholder"):
            backend.exec_command_multi_node(
                "python3 probe.py", num_nodes=2, command_env_vars={"RANK": "{{node_rank}}"}
            )
        assert shell == []


class TestExecCommandGpuOnce:
    def test_a_finished_run_is_not_repeated(self, commands, tmp_path):
        dst = str(tmp_path / "Qwen3-30B-A3B-INT4")

        _backend().exec_command_gpu_once("convert", dst)
        _backend().exec_command_gpu_once("convert", dst)

        assert commands == [f"rm -rf {dst}", "convert"]
        assert (tmp_path / "Qwen3-30B-A3B-INT4.done").exists()

    def test_env_vars_reach_the_converter(self, commands, tmp_path):
        """The converter may run in a Kubernetes Job, which never sees this process's os.environ."""
        dst = str(tmp_path / "GLM-NVFP4")

        _backend().exec_command_gpu_once("convert", dst, command_env_vars={"NVTE_NVFP4_4OVER6": "all"})

        assert commands == [f"rm -rf {dst}", "export NVTE_NVFP4_4OVER6=all && convert"]

    def test_a_failed_run_leaves_no_marker(self, commands, monkeypatch, tmp_path):
        def fail(self, cmd, capture_output=False, **kwargs):
            raise RuntimeError("converter died")

        patch_helper(monkeypatch, "exec_command_gpu", fail)
        dst = str(tmp_path / "Qwen3-30B-A3B-INT4")

        with pytest.raises(RuntimeError):
            _backend().exec_command_gpu_once("convert", dst)

        assert not (tmp_path / "Qwen3-30B-A3B-INT4.done").exists()


class TestRsyncCmd:
    def test_creates_the_destination_before_copying(self):
        """rsync fails on a missing destination, so the mkdir has to precede it."""
        assert command_utils.rsync_cmd("/src", "/dst") == "mkdir -p /dst && rsync -a --info=progress2 /src/ /dst"

    def test_copies_the_contents_rather_than_nesting_the_source(self):
        """Without the trailing slash rsync would land the tree at /dst/src and every reader would miss it."""
        assert command_utils.rsync_cmd("/src", "/dst").endswith(" /src/ /dst")


class TestHfDownloadDataset:
    def test_strips_the_namespace_from_the_local_dir(self, commands):
        """The local directory is named after the dataset, not after owner/dataset."""
        _backend().hf_download_dataset("zhuzilin/dapo-math-17k", data_dir="/data")

        assert commands == ["hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /data/dapo-math-17k"]


class TestFp8CastBf16:
    def test_skips_when_the_output_index_already_exists(self, commands, tmp_path):
        """A safetensors index in the destination means the cast already ran."""
        (tmp_path / "model.safetensors.index.json").write_text("{}")

        _backend().fp8_cast_bf16("/src", str(tmp_path))

        assert commands == []

    def test_runs_when_the_output_is_absent(self, commands, tmp_path):
        """Without the index file the cast must actually be invoked."""
        _backend().fp8_cast_bf16("/src", str(tmp_path))

        assert "--input-fp8-hf-path /src " in commands[0]
        assert f"--output-bf16-hf-path {tmp_path} " in commands[0]


class TestStartMooncakeMaster:
    @pytest.fixture
    def unready_master(self, monkeypatch):
        monkeypatch.setattr(ray_command, "_is_tcp_server_ready", lambda host, port: False)
        monkeypatch.setattr(ray_command, "run_shell_command", lambda *args, **kwargs: None)
        monkeypatch.setattr(ray_command, "wait_for_server_ready", lambda *args, **kwargs: None)

    def test_the_backend_routes_startup_through_its_command_boundary(self, commands, monkeypatch):
        """Backend recorders must see Mooncake startup instead of letting a fast test execute it on the host."""
        direct_commands: list[str] = []
        monkeypatch.setattr(ray_command, "_is_tcp_server_ready", lambda host, port: False)
        monkeypatch.setattr(ray_command, "run_shell_command", direct_commands.append)
        monkeypatch.setattr(ray_command, "wait_for_server_ready", lambda *args, **kwargs: None)

        _backend().execute_train(
            train_args="--object-store-backend mooncake",
            num_gpus_per_node=1,
            megatron_model_type="qwen3-4B",
        )

        assert direct_commands == []
        assert any("mooncake_master --rpc_port" in command for command in commands)

    def test_a_remote_master_the_caller_configured_is_left_alone(self, commands, unready_master):
        """The endpoint is the caller's to run, and probing localhost would replace an unrelated process."""
        _backend().execute_train(
            train_args=(
                "--object-store-backend mooncake "
                '--mooncake-store-init-kwargs \'{"master_server_address": "mooncake-host:60051"}\''
            ),
            num_gpus_per_node=1,
            megatron_model_type="qwen3-4B",
            config=command_utils.ExecuteTrainConfig(external_mooncake=True),
        )

        assert not any("mooncake_master --rpc_port" in command for command in commands)

    def test_a_local_master_is_started_on_the_port_the_caller_named(self, commands, unready_master):
        """Starting the default port instead would leave the run pointing at a master nobody runs."""
        _backend().execute_train(
            train_args=(
                "--object-store-backend mooncake "
                '--mooncake-store-init-kwargs=\'{"master_server_address": "127.0.0.1:60051"}\''
            ),
            num_gpus_per_node=1,
            megatron_model_type="qwen3-4B",
        )

        assert any("mooncake_master --rpc_port 60051" in command for command in commands)

    def test_an_address_whose_port_is_not_a_number_fails_the_launch(self, commands, unready_master):
        """A typo in the caller's address names no endpoint at all, so the launch must fail before it starts."""
        with pytest.raises(AssertionError, match="must be host:port"):
            _backend().execute_train(
                train_args=(
                    "--object-store-backend mooncake "
                    '--mooncake-store-init-kwargs \'{"master_server_address": "mooncake-host:notaport"}\''
                ),
                num_gpus_per_node=1,
                megatron_model_type="qwen3-4B",
            )

        assert commands == []

    def test_a_local_master_named_by_an_ipv6_literal_is_started(self, commands, unready_master):
        """`[::1]:port` is the only way to write a loopback IPv6 endpoint, and it names this host too."""
        _backend().execute_train(
            train_args=(
                "--object-store-backend mooncake "
                '--mooncake-store-init-kwargs=\'{"master_server_address": "[::1]:60051"}\''
            ),
            num_gpus_per_node=1,
            megatron_model_type="qwen3-4B",
        )

        assert any("mooncake_master --rpc_port 60051" in command for command in commands)

    def test_reuses_a_ready_server(self, monkeypatch):
        """An already listening master must not be restarted out from under its clients."""
        commands = []
        waits = []
        monkeypatch.setattr(
            "miles.utils.external_utils.command_utils.ray_backend.command._is_tcp_server_ready",
            lambda host, port: True,
        )
        monkeypatch.setattr(
            "miles.utils.external_utils.command_utils.ray_backend.command.run_shell_command", commands.append
        )
        monkeypatch.setattr(
            "miles.utils.external_utils.command_utils.ray_backend.command.wait_for_server_ready",
            lambda *args, **kwargs: waits.append((args, kwargs)),
        )

        ray_command.start_mooncake_master()

        assert commands == []
        assert waits == []

    def test_lets_the_os_choose_the_metrics_port(self, monkeypatch):
        """Binding port zero atomically avoids collisions with other listeners."""
        commands = []
        waits = []
        monkeypatch.setattr(
            "miles.utils.external_utils.command_utils.ray_backend.command._is_tcp_server_ready",
            lambda host, port: False,
        )
        monkeypatch.setattr(
            "miles.utils.external_utils.command_utils.ray_backend.command.run_shell_command", commands.append
        )
        monkeypatch.setattr(
            "miles.utils.external_utils.command_utils.ray_backend.command.wait_for_server_ready",
            lambda *args, **kwargs: waits.append((args, kwargs)),
        )

        ray_command.start_mooncake_master()

        assert len(commands) == 1
        assert "mooncake_master --rpc_port 50051 --metrics_port 0" in commands[0]
        assert waits == [(("127.0.0.1", 50051), {"timeout": 30})]

    def test_restarts_and_waits_until_ready(self, monkeypatch, tmp_path):
        """A dead master is replaced and the caller blocks until the new one answers."""
        commands = []
        waits = []
        log_path = tmp_path / "mooncake master.log"
        monkeypatch.setattr(
            "miles.utils.external_utils.command_utils.ray_backend.command._is_tcp_server_ready",
            lambda host, port: False,
        )
        monkeypatch.setattr(
            "miles.utils.external_utils.command_utils.ray_backend.command.run_shell_command", commands.append
        )
        monkeypatch.setattr(
            "miles.utils.external_utils.command_utils.ray_backend.command.wait_for_server_ready",
            lambda *args, **kwargs: waits.append((args, kwargs)),
        )

        ray_command.start_mooncake_master(rpc_port=50151, metrics_port=50152, timeout=12, log_path=log_path)

        assert len(commands) == 1
        assert "pkill -f '^mooncake_master --rpc_port 50151 '" in commands[0]
        assert "mooncake_master --rpc_port 50151 --metrics_port 50152" in commands[0]
        assert f"> {shlex.quote(str(log_path))} 2>&1 &" in commands[0]
        assert waits == [(("127.0.0.1", 50151), {"timeout": 12})]

    def test_reports_the_log_when_startup_fails(self, monkeypatch, tmp_path):
        """The log is the only clue about why the master refused to come up."""
        log_path = tmp_path / "mooncake_master.log"
        log_path.write_text("bind failed\nfatal startup error\n")
        commands = []
        monkeypatch.setattr(
            "miles.utils.external_utils.command_utils.ray_backend.command._is_tcp_server_ready",
            lambda host, port: False,
        )
        monkeypatch.setattr(
            "miles.utils.external_utils.command_utils.ray_backend.command.run_shell_command", commands.append
        )

        def fail_wait(*args, **kwargs):
            raise RuntimeError("not ready")

        monkeypatch.setattr(
            "miles.utils.external_utils.command_utils.ray_backend.command.wait_for_server_ready", fail_wait
        )

        with pytest.raises(RuntimeError, match="fatal startup error"):
            ray_command.start_mooncake_master(log_path=log_path)

        assert len(commands) == 2
        assert all("pkill -f '^mooncake_master --rpc_port 50051 '" in command for command in commands)


class TestPrepareCmd:
    def test_runs_the_command_on_every_node_before_submitting_the_job(self, commands):
        """The trainers read what the command stages, so a job submitted first would read nothing."""
        _backend().execute_train(
            train_args="", num_gpus_per_node=1, megatron_model_type="qwen3-4B", prepare_cmd={"trainer": "cp a b"}
        )

        prepared = next(index for index, command in enumerate(commands) if command.endswith("cp a b"))
        submitted = next(index for index, command in enumerate(commands) if "ray job submit" in command)
        assert commands[prepared].startswith("[multi_node ")
        assert prepared < submitted

    def test_runs_the_command_after_ray_is_up(self, commands):
        """exec_command_multi_node reaches the nodes through ray, which a preceding command cannot use."""
        _backend().execute_train(
            train_args="", num_gpus_per_node=1, megatron_model_type="qwen3-4B", prepare_cmd={"trainer": "cp a b"}
        )

        started = next(index for index, command in enumerate(commands) if "ray start --head" in command)
        prepared = next(index for index, command in enumerate(commands) if command.endswith("cp a b"))
        assert started < prepared

    def test_leaves_the_run_alone_when_nothing_is_asked_for(self, commands):
        """A run that stages nothing must not gain an empty command on every node."""
        _backend().execute_train(train_args="", num_gpus_per_node=1, megatron_model_type="qwen3-4B")

        assert not any(command.startswith("[multi_node ") for command in commands)

    def test_rejects_a_role_no_backend_knows_how_to_prepare(self, commands):
        """A misspelled role would be silently dropped and the run would read unstaged data."""
        with pytest.raises(AssertionError, match="rollout"):
            _backend().execute_train(
                train_args="",
                num_gpus_per_node=1,
                megatron_model_type="qwen3-4B",
                prepare_cmd={"rollout": "cp a b"},
            )


class TestExtraManifests:
    def test_a_ray_launch_refuses_the_manifests_it_could_only_ignore(self, commands):
        """Nothing installs them without a helm release, and a silently missing engine looks like a hang."""
        with pytest.raises(AssertionError, match="extra_manifests"):
            _backend().execute_train(
                train_args="",
                num_gpus_per_node=1,
                megatron_model_type="qwen3-4B",
                extra_manifests=["apiVersion: v1\nkind: Service\n"],
            )


class TestExecuteTrain:
    @pytest.mark.parametrize("external_ray", [False, True])
    def test_launcher_failure_stops_only_a_cluster_it_owns(
        self,
        commands: list[str],
        monkeypatch: pytest.MonkeyPatch,
        unavailable_ray_job_client: None,
        external_ray: bool,
    ) -> None:
        """A failed launcher-owned job cleans up local Ray without stopping a borrowed cluster."""
        monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", str(int(external_ray)))

        with pytest.raises(RuntimeError, match="Ray job service unavailable"):
            _backend().execute_train(
                train_args="", num_gpus_per_node=1, megatron_model_type="qwen3-4B", job_lifetime="launcher"
            )

        assert ("ray stop --force" in commands) is not external_ray
        assert not any("ray job submit" in command for command in commands)

    def test_removed_router_env_is_checked_in_the_launch_override(self, commands: list[str]) -> None:
        """A per-launch config cannot bypass rejection of an obsolete router address."""
        config = command_utils.ExecuteTrainConfig(extra_env_vars="MILES_ROUTER_EXTERNAL_HOST=trainer.tailnet")

        with pytest.raises(ValueError, match="--session-server-external-host"):
            _backend().execute_train(train_args="", num_gpus_per_node=1, megatron_model_type="qwen3-4B", config=config)

        assert commands == []

    def test_a_leftover_router_external_host_fails_before_launching(self, commands, monkeypatch):
        """Nothing reads the removed variable, so an old export would silently send agents to the placed address."""
        monkeypatch.setenv("MILES_ROUTER_EXTERNAL_HOST", "trainer.tailnet")

        with pytest.raises(ValueError, match="--session-server-external-host"):
            _backend().execute_train(train_args="", num_gpus_per_node=1, megatron_model_type="qwen3-4B")

        assert commands == []

    def test_exports_unbuffered_python_to_ray(self, commands):
        """Ray start and job submit must export the correctly spelled PYTHONUNBUFFERED."""

        _backend().execute_train(
            train_args="",
            num_gpus_per_node=1,
            megatron_model_type="qwen3-4B",
        )

        exports = [command for command in commands if "export PYTHONUNBUFFERED" in command]
        assert len(exports) == 2
        assert not any("PYTHONBUFFERED" in command for command in commands)
        assert all("export PYTHONUNBUFFERED=1 &&" in command for command in exports)

    def test_unbuffers_the_ray_workers_too(self, commands, monkeypatch):
        """An export only reaches the submitting client; the ray workers read the runtime environment."""
        monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")

        _backend().execute_train(train_args="", num_gpus_per_node=1, megatron_model_type="qwen3-4B")

        runtime_env_arg = next(arg for arg in shlex.split(_submit(commands)) if arg.startswith("--runtime-env-json="))
        assert json.loads(runtime_env_arg.split("=", 1)[1])["env_vars"]["PYTHONUNBUFFERED"] == "1"

    def test_preserves_source_paths_in_the_ray_runtime(self, commands, monkeypatch):
        """A caller-supplied PYTHONPATH must be prepended to, not replace, the checkouts miles needs."""
        monkeypatch.setenv("PYTHONPATH", "/sglang:/existing")
        monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")

        _backend().execute_train(
            train_args="",
            num_gpus_per_node=1,
            megatron_model_type="qwen3-4B",
            megatron_path="/megatron",
            extra_env_vars={"PYTHONPATH": "/custom:/sglang", "QUOTED_VALUE": "it's preserved"},
        )

        submit_command = _submit(commands)
        runtime_env_arg = next(arg for arg in shlex.split(submit_command) if arg.startswith("--runtime-env-json="))
        runtime_env = json.loads(runtime_env_arg.split("=", 1)[1])
        expected = os.pathsep.join([str(command_utils.repo_base_dir), "/megatron", "/custom", "/sglang", "/existing"])
        assert runtime_env["env_vars"]["PYTHONPATH"] == expected
        assert runtime_env["env_vars"]["QUOTED_VALUE"] == "it's preserved"

    def test_extra_python_paths_go_ahead_of_the_checkouts(self, commands, monkeypatch):
        """A launcher's own source tree has to win over the image's copy, and a CLI path over the launcher's."""
        monkeypatch.setenv("PYTHONPATH", "/existing")
        monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
        config = command_utils.ExecuteTrainConfig(extra_python_paths=f"/from-cli{os.pathsep}/also/../cli")

        _backend().execute_train(
            train_args="",
            num_gpus_per_node=1,
            megatron_model_type="qwen3-4B",
            megatron_path="/megatron",
            extra_python_paths=["/k3-sglang"],
            config=config,
        )

        expected = ["/from-cli", "/cli", "/k3-sglang", str(command_utils.repo_base_dir), "/megatron", "/existing"]
        assert _runtime_env(_submit(commands))["PYTHONPATH"] == os.pathsep.join(expected)

    def test_a_relative_extra_python_path_is_refused(self, commands):
        """It would resolve against the cwd of each process the job starts, which no launcher controls."""
        with pytest.raises(AssertionError, match=r"extra_python_paths \['sglang/python'\] are relative"):
            _backend().execute_train(
                train_args="",
                num_gpus_per_node=1,
                megatron_model_type="qwen3-4B",
                extra_python_paths=["sglang/python"],
            )

        assert commands == []

    def test_rejects_fsdp_with_a_megatron_model_type(self, commands):
        """FSDP runs have no megatron model config, so a model type means the launcher is confused."""
        with pytest.raises(AssertionError):
            _backend().execute_train(
                train_args="--train-backend fsdp", num_gpus_per_node=8, megatron_model_type="qwen"
            )

    def test_rejects_megatron_without_a_model_type(self, commands):
        """Without a model type the submitted job would carry no architecture flags at all."""
        with pytest.raises(AssertionError):
            _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type=None)

    def test_starts_a_local_ray_cluster_by_default(self, commands):
        """Without MILES_SCRIPT_EXTERNAL_RAY the launcher owns the ray cluster lifecycle."""
        _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B")

        assert "ray stop --force; " in commands[0]
        assert "ray start --head --node-ip-address 127.0.0.1 --num-gpus 8 --disable-usage-stats" in commands[1]

    def test_the_local_ray_cluster_keeps_worker_ports_out_of_the_ephemeral_range(self, commands, monkeypatch):
        """On a host whose ephemeral range covers Ray's worker ports, the head starts with kernel-assigned ones."""
        monkeypatch.setattr(
            "miles.utils.external_utils.command_utils.ray_backend.backend.ray_worker_port_args",
            lambda: " --min-worker-port 0 --max-worker-port 0",
        )

        _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B")

        assert "--disable-usage-stats --min-worker-port 0 --max-worker-port 0" in commands[1]

    def test_leaves_an_external_ray_cluster_alone(self, commands, monkeypatch):
        """With an external cluster we must neither stop nor start ray."""
        monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")

        _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B")

        assert not any("ray stop" in command or "ray start" in command for command in commands)
        assert not any("pkill -9 ray" in command for command in commands)

    def test_runs_the_callback_before_submitting(self, commands):
        """before_ray_job_submit exists to prepare state the job will read."""
        _backend().execute_train(
            train_args="",
            num_gpus_per_node=8,
            megatron_model_type="qwen3-4B",
            before_ray_job_submit=lambda: commands.append("CALLBACK"),
        )

        assert "ray start --head" in commands[commands.index("CALLBACK") - 1]
        assert commands.index("CALLBACK") < commands.index(_submit(commands))

    def test_can_skip_the_ray_job_submit(self, commands, monkeypatch):
        """Preparation-only runs leave the prepared Ray cluster intact for the later submission stage."""
        monkeypatch.setenv("MILES_SCRIPT_ENABLE_RAY_SUBMIT", "0")

        _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B")

        assert not any("ray job submit" in command for command in commands)
        assert "ray start --head" in commands[-1]

    def test_a_finished_run_does_not_sweep_every_process_on_the_host(self, commands):
        """Run-owned workers clean themselves up, so the launcher must not kill unrelated concurrent processes."""
        _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B")

        assert "ray job submit" in commands[-1]
        assert sum("pkill -9 sglang" in command for command in commands) == 1

    def test_a_graceful_run_stops_ray_without_sigkill(self, commands):
        """A SIGKILL of a process holding a TPU can take the host's TPU session, the engine included, down."""
        config = command_utils.default_config()
        config.graceful_ray_stop = True
        config.create_backend().execute_train(
            train_args="--rollout-external-engine-addrs host:30000",
            num_gpus_per_node=8,
            megatron_model_type="qwen3-4B",
        )

        assert not any("pkill -9" in command or "ray stop --force" in command for command in commands)
        assert sum("ray stop --grace-period" in command for command in commands) == 1

    def test_expands_the_model_config_into_the_submitted_command(self, commands):
        """The megatron model type is expanded into the argv its model script declares."""
        _backend().execute_train(train_args="--x 1", num_gpus_per_node=8, megatron_model_type="qwen3-4B")

        submit = _submit(commands)
        assert "--num-layers 36 " in submit
        assert "source" not in submit
        assert submit.endswith("--x 1 --deploy-component all")

    def test_quotes_the_model_args_the_shell_would_otherwise_reinterpret(self, commands):
        """--moe-layer-freq [1,1,1] is a glob; an unquoted token expands against the launch directory."""
        _backend().execute_train(train_args="--x 1", num_gpus_per_node=8, megatron_model_type="deepseek-v3-5layer")

        submit = _submit(commands)
        assert "--moe-layer-freq '[0,0,0,1,1]'" in submit
        assert shlex.split(submit)[shlex.split(submit).index("--moe-layer-freq") + 1] == "[0,0,0,1,1]"

    def test_model_args_survive_a_shell_round_trip_unchanged(self, commands):
        """Quoting is only correct if the training process still receives exactly the declared argv."""
        _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="deepseek-v3-5layer")

        declared = load_model_args("deepseek-v3-5layer").split()
        submitted = shlex.split(_submit(commands))
        model_argv = submitted[: len(submitted) - 2]

        assert submitted[len(submitted) - 2 :] == ["--deploy-component", "all"]
        assert model_argv[len(model_argv) - len(declared) :] == declared

    def test_omits_the_model_args_for_fsdp(self, commands):
        """FSDP has no megatron model config to expand."""
        _backend().execute_train(train_args="--train-backend fsdp", num_gpus_per_node=8, megatron_model_type=None)

        assert "--num-layers" not in _submit(commands)

    def test_drops_cuda_device_max_connections_for_fsdp(self, commands):
        """Pinning it to 1 breaks computation/communication overlap on FSDP."""
        _backend().execute_train(train_args="--train-backend fsdp", num_gpus_per_node=8, megatron_model_type=None)

        assert "CUDA_DEVICE_MAX_CONNECTIONS" not in _runtime_env(_submit(commands))

    def test_pins_cuda_device_max_connections_for_megatron(self, commands):
        """Megatron requires the serialized copy engine ordering."""
        _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B")

        assert _runtime_env(_submit(commands))["CUDA_DEVICE_MAX_CONNECTIONS"] == "1"

    def test_derives_nvls_from_nvlink_detection(self, commands, monkeypatch):
        """NCCL_NVLS_ENABLE follows the detected topology when it is not preset."""
        patch_helper(monkeypatch, "_check_has_nvlink", lambda self: True, backend_class=RayCommandBackend)

        _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B")

        assert _runtime_env(_submit(commands))["NCCL_NVLS_ENABLE"] == "1"

    def test_lets_the_environment_override_nvls(self, commands, monkeypatch):
        """An explicit NCCL_NVLS_ENABLE wins over topology detection."""
        patch_helper(monkeypatch, "_check_has_nvlink", lambda self: True, backend_class=RayCommandBackend)
        monkeypatch.setenv("NCCL_NVLS_ENABLE", "0")

        _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B")

        assert _runtime_env(_submit(commands))["NCCL_NVLS_ENABLE"] == "0"

    def test_skips_the_nvlink_probe_for_a_value_the_job_env_names(self, commands, monkeypatch):
        """A launcher hands NCCL_NVLS_ENABLE through extra_env_vars, which reaches both backends, not os.environ."""

        def probe(self):
            raise AssertionError("the job env already decided NCCL_NVLS_ENABLE")

        patch_helper(monkeypatch, "_check_has_nvlink", probe, backend_class=RayCommandBackend)

        _backend().execute_train(
            train_args="",
            num_gpus_per_node=8,
            megatron_model_type="qwen3-4B",
            extra_env_vars={"NCCL_NVLS_ENABLE": "0"},
        )

        assert _runtime_env(_submit(commands))["NCCL_NVLS_ENABLE"] == "0"

    def test_forwards_selected_nccl_variables_only_when_present(self, commands, monkeypatch):
        """Optional debug knobs are passed through, and absent ones must not appear as empty strings."""
        monkeypatch.setenv("NCCL_SOCKET_IFNAME", "eth0")
        monkeypatch.delenv("NCCL_DEBUG", raising=False)

        _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B")

        runtime_env = _runtime_env(_submit(commands))
        assert runtime_env["NCCL_SOCKET_IFNAME"] == "eth0"
        assert "NCCL_DEBUG" not in runtime_env

    def test_bypasses_the_proxy_for_the_master_node(self, commands, monkeypatch):
        """Routing intra-cluster traffic through a proxy hangs the job."""
        monkeypatch.setenv("MASTER_ADDR", "10.0.0.1")

        _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B")

        runtime_env = _runtime_env(_submit(commands))
        assert runtime_env["no_proxy"] == "127.0.0.1,10.0.0.1"
        assert runtime_env["MASTER_ADDR"] == "10.0.0.1"

    def test_enables_cuda_core_dumps_on_request(self, commands):
        """The core dump knobs only appear when the config asks for them."""
        config = command_utils.ExecuteTrainConfig(cuda_core_dump=True, output_dir="/out")

        config.create_backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B")

        runtime_env = _runtime_env(_submit(commands))
        assert runtime_env["CUDA_ENABLE_COREDUMP_ON_EXCEPTION"] == "1"
        assert runtime_env["CUDA_COREDUMP_FILE"] == "/out/cuda_coredump_%h.%p.%t"

    def test_omits_cuda_core_dumps_by_default(self, commands):
        """Core dumps are expensive, so they must stay off unless asked for."""
        _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B")

        assert "CUDA_ENABLE_COREDUMP_ON_EXCEPTION" not in _runtime_env(_submit(commands))

    def test_lets_config_extra_env_vars_win_over_the_argument(self, commands):
        """The CLI-supplied overrides are applied last so an operator can always override a script."""
        config = command_utils.ExecuteTrainConfig(extra_env_vars="MY_VAR=from_config")

        config.create_backend().execute_train(
            train_args="",
            num_gpus_per_node=8,
            megatron_model_type="qwen3-4B",
            extra_env_vars={"MY_VAR": "from_argument", "OTHER": "kept"},
        )

        runtime_env = _runtime_env(_submit(commands))
        assert runtime_env["MY_VAR"] == "from_config"
        assert runtime_env["OTHER"] == "kept"

    def test_addresses_the_local_dashboard_unless_ray_address_is_set(self, commands, monkeypatch):
        """RAY_ADDRESS already tells the ray CLI where to go; passing --address too would conflict."""
        _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B")
        assert '--address="http://127.0.0.1:8265"' in _submit(commands)

        monkeypatch.setenv("RAY_ADDRESS", "http://10.0.0.1:8265")
        _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B")
        assert "--address=" not in _submit(commands)

    def test_resolves_a_relative_train_script_against_the_repo(self, commands):
        """Launchers pass train.py, which only makes sense relative to the checkout."""
        _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B")

        assert f"-- python3 {command_utils.repo_base_dir}/train.py " in _submit(commands)

    def test_keeps_an_absolute_train_script(self, commands):
        """An absolute path is already unambiguous and must not be rewritten."""
        _backend().execute_train(
            train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B", train_script="/opt/train.py"
        )

        assert "-- python3 /opt/train.py " in _submit(commands)


class TestBuildTrainEnvVars:
    @staticmethod
    def _request(**overrides):
        defaults = dict(
            train_args="",
            num_gpus_per_node=8,
            megatron_model_type="qwen3-4B",
            train_script="/opt/train.py",
            train_backend_fsdp=False,
            extra_env_vars={},
            megatron_path="/root/Megatron-LM",
            before_ray_job_submit=None,
            prepare_cmd={},
            extra_manifests=[],
        )
        return ExecuteTrainRequest(**{**defaults, **overrides})

    @pytest.mark.parametrize("record_dir", [None, "/ci/metrics"])
    def test_keeps_the_backend_vars_where_the_serialized_order_expects_them(self, monkeypatch, record_dir):
        """The ray backend serializes this dict verbatim, so the launch snapshots pin its key order."""
        monkeypatch.delenv("MILES_UPDATE_SNAPSHOTS", raising=False)
        monkeypatch.delenv("MILES_SNAPSHOT_RECORD_DIR", raising=False)
        if record_dir is None:
            monkeypatch.delenv(CI_GATE_RECORD_DIR_ENV, raising=False)
        else:
            monkeypatch.setenv(CI_GATE_RECORD_DIR_ENV, record_dir)
        env = common.train_env_vars(
            self._request(),
            {"NCCL_NVLS_ENABLE": "0", "MASTER_ADDR": "10.0.0.1"},
            config=command_utils.ExecuteTrainConfig(run_id="explicit-id"),
        )

        expected_keys = [
            "PYTHONUNBUFFERED",
            "CUDA_DEVICE_MAX_CONNECTIONS",
            "NCCL_NVLS_ENABLE",
            "MASTER_ADDR",
        ]
        if record_dir is not None:
            expected_keys.append(CI_GATE_RECORD_DIR_ENV)
            assert env[CI_GATE_RECORD_DIR_ENV] == record_dir
        assert list(env) == expected_keys
        assert "MILES_UPDATE_SNAPSHOTS" not in env
        assert "MILES_SNAPSHOT_RECORD_DIR" not in env

    @pytest.mark.skip(reason="Snapshot testing is disabled by op48-277")
    def test_generated_run_provenance_reaches_the_worker_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A real generated run ID is passed to workers without changing metadata or backend key order."""
        monkeypatch.setenv(SNAPSHOT_RECORD_DIR_ENV_VAR, "/snapshot/records")
        config = command_utils.ExecuteTrainConfig()
        env = common.train_env_vars(self._request(), {"MASTER_ADDR": "10.0.0.1"}, config=config)

        assert [(value.kind, value.value) for value in generated_value_registry.read()] == [("run_id", config.run_id)]
        assert json.loads(env[GENERATED_VALUES_ENV_VAR]) == [
            value.model_dump() for value in generated_value_registry.read()
        ]
        assert list(env) == [
            "PYTHONUNBUFFERED",
            "MILES_UPDATE_SNAPSHOTS",
            "MILES_SNAPSHOT_RECORD_DIR",
            GENERATED_VALUES_ENV_VAR,
            "CUDA_DEVICE_MAX_CONNECTIONS",
            "MASTER_ADDR",
        ]

    def test_omits_the_connection_limit_for_fsdp(self):
        """Capping the connections breaks FSDP's computation and communication overlap."""
        env = common.train_env_vars(
            self._request(train_backend_fsdp=True), {}, config=command_utils.ExecuteTrainConfig()
        )

        assert "CUDA_DEVICE_MAX_CONNECTIONS" not in env

    def test_lets_the_caller_override_a_backend_var(self):
        """extra_env_vars is merged last so a script can win over anything the backend chose."""
        env = common.train_env_vars(
            self._request(extra_env_vars={"MASTER_ADDR": "caller"}),
            {"MASTER_ADDR": "backend"},
            config=command_utils.ExecuteTrainConfig(),
        )

        assert env["MASTER_ADDR"] == "caller"

    def test_lets_the_config_override_the_caller(self):
        """The operator's --extra-env-vars is the last word, above what the script hardcoded."""
        env = common.train_env_vars(
            self._request(extra_env_vars={"A": "from-script"}),
            {},
            config=command_utils.ExecuteTrainConfig(extra_env_vars="A=from-operator"),
        )

        assert env["A"] == "from-operator"

    def test_adds_the_coredump_vars_only_when_asked(self):
        """Core dumps are large, so they stay off until a run opts in."""
        config = command_utils.ExecuteTrainConfig(cuda_core_dump=True, output_dir="/runs")

        env = common.train_env_vars(self._request(), {}, config=config)

        assert env["CUDA_ENABLE_COREDUMP_ON_EXCEPTION"] == "1"
        assert env["CUDA_COREDUMP_FILE"] == "/runs/cuda_coredump_%h.%p.%t"
        assert "CUDA_ENABLE_COREDUMP_ON_EXCEPTION" not in common.train_env_vars(
            self._request(), {}, config=command_utils.ExecuteTrainConfig()
        )


class TestParseExtraEnvVars:
    @pytest.mark.parametrize(
        "text, expected",
        [
            ('{"A": "1", "B": "2"}', {"A": "1", "B": "2"}),
            ("A=1 B=2", {"A": "1", "B": "2"}),
            ("", {}),
            ("   ", {}),
        ],
    )
    def test_accepts_json_and_shell_style(self, text, expected):
        """Operators pass either a JSON object or plain KEY=VALUE pairs."""
        assert common._parse_extra_env_vars(text) == expected


class TestCheckHasNvlink:
    @pytest.fixture
    def nvlink_probe(self, monkeypatch):
        def install(output: str) -> list[bool]:
            captured = []

            def fake_exec_command(self, cmd: str, capture_output: bool = False, **kwargs) -> str:
                captured.append(capture_output)
                return output

            patch_helper(monkeypatch, "exec_command_gpu", fake_exec_command)
            return captured

        return install

    def test_reports_true_when_links_are_counted(self, nvlink_probe):
        """A non-zero NVLink count from nvidia-smi means NVLink is present."""
        captured = nvlink_probe("4\n")

        assert _backend()._check_has_nvlink() is True
        assert captured == [True]

    def test_reports_false_without_links(self, nvlink_probe):
        """Without capture_output the real helper returns None and int(None) would abort the launch."""
        captured = nvlink_probe("0\n")

        assert _backend()._check_has_nvlink() is False
        assert captured == [True]


class TestGetDefaultWandbArgs:
    def test_is_empty_without_an_api_key(self, monkeypatch):
        """Unconfigured wandb must not inject half-populated flags."""
        monkeypatch.delenv("WANDB_API_KEY", raising=False)

        assert command_utils.get_default_wandb_args("tests/fast/utils/test_thing.py") == ""

    def test_names_the_project_after_the_test_file(self, monkeypatch):
        """The project name is how runs are found later, so it tracks the test file."""
        monkeypatch.setenv("WANDB_API_KEY", "secret")
        monkeypatch.delenv("GITHUB_COMMIT_NAME", raising=False)

        args = command_utils.get_default_wandb_args("tests/e2e/megatron/test_qwen3_4b.py", run_id="RUNID")

        assert "--use-wandb " in args
        assert "--wandb-project miles-test_qwen3_4b " in args
        assert "--wandb-group RUNID " in args
        assert "--wandb-key 'secret' " in args

    def test_qualifies_a_short_test_name_with_its_directory(self, monkeypatch):
        """Short stems like 'run.py' are ambiguous on their own."""
        monkeypatch.setenv("WANDB_API_KEY", "secret")

        args = command_utils.get_default_wandb_args("tests/e2e/megatron/run.py", run_id="RUNID")

        assert "--wandb-project miles-megatron_run " in args

    def test_decorates_the_group_with_commit_and_prefix(self, monkeypatch):
        """CI runs need the commit in the group name, and callers may add their own prefix."""
        monkeypatch.setenv("WANDB_API_KEY", "secret")
        monkeypatch.setenv("GITHUB_COMMIT_NAME", "abc123")

        args = command_utils.get_default_wandb_args("tests/e2e/megatron/test_qwen3_4b.py", "myprefix", run_id="RUNID")

        assert "--wandb-group myprefix_RUNID_abc123 " in args


class TestCreateRunId:
    def test_is_a_timestamp_with_a_random_suffix(self):
        """Concurrent runs on one machine must not collide on the run id."""
        date_part, time_part, random_part = command_utils.create_run_id().split("-")

        assert len(date_part) == 6 and date_part.isdigit()
        assert len(time_part) == 6 and time_part.isdigit()
        assert len(random_part) == 4 and set(random_part) <= set(common._RUN_ID_SUFFIX_ALPHABET)

    def test_varies_within_the_same_second(self):
        """Runs launched together in one second must not share a wandb group or dump directory."""
        suffixes = {command_utils.create_run_id().split("-")[2] for _ in range(50)}

        assert len(suffixes) > 1


class TestGetBoolEnvVar:
    @pytest.mark.parametrize(
        "value, expected",
        [("true", True), ("TRUE", True), ("1", True), ("false", False), ("0", False), ("maybe", False)],
    )
    def test_understands_the_usual_spellings(self, monkeypatch, value, expected):
        """Anything not recognizably truthy is treated as false rather than raising."""
        monkeypatch.setenv("SOME_FLAG", value)

        assert command_utils.get_bool_env_var("SOME_FLAG") is expected

    def test_falls_back_to_the_supplied_default(self, monkeypatch):
        """An unset variable takes the default, which is itself parsed as a string."""
        monkeypatch.delenv("SOME_FLAG", raising=False)

        assert command_utils.get_bool_env_var("SOME_FLAG") is False
        assert command_utils.get_bool_env_var("SOME_FLAG", "1") is True


class TestGetEnvEnableInfiniteRun:
    def test_defaults_to_off(self, monkeypatch):
        """Infinite runs must be opt-in; a stuck CI job is expensive."""
        monkeypatch.delenv("MILES_TEST_ENABLE_INFINITE_RUN", raising=False)
        assert command_utils.get_env_enable_infinite_run() is False

        monkeypatch.setenv("MILES_TEST_ENABLE_INFINITE_RUN", "true")
        assert command_utils.get_env_enable_infinite_run() is True


class TestEncodePseudoFile:
    def test_round_trips_through_resolve_file_arg(self):
        """The encoded argument is what the training process will be asked to resolve."""
        encoded = command_utils.encode_pseudo_file("hello: world")

        assert resolve_file_arg(encoded) == "hello: world"

    def test_is_deterministic(self):
        """A hot restart must recompute the identical launch command."""
        assert command_utils.encode_pseudo_file("hello: world") == command_utils.encode_pseudo_file("hello: world")

    def test_survives_a_command_line_round_trip(self):
        """The value is interpolated into a shell command, so it must not need quoting."""
        encoded = command_utils.encode_pseudo_file("a: 1\nb: 'two words'\n")

        assert shlex.split(f"--custom-config-path {encoded}")[1] == encoded


def _hardware_launchers_accept() -> set[str]:
    """Every value any launcher's `--hardware` takes, minus the sentinel that stands for "ask the node"."""
    return set().union(*launcher_hardware_literals().values()) - {"auto"}


class TestHardwareTables:
    def test_every_hardware_a_launcher_accepts_declares_its_gpus_per_node(self):
        """A launcher whose hardware is missing here raises KeyError before doing anything."""
        assert _hardware_launchers_accept() <= command_utils.NUM_GPUS_OF_HARDWARE.keys()

    def test_every_hardware_with_a_generation_also_has_a_gpu_count(self):
        """Every launcher reads the GPU count, while only some read the generation."""
        assert command_utils.GENERATION_HARDWARE.keys() <= command_utils.NUM_GPUS_OF_HARDWARE.keys()

    def test_rejects_torchtitan_with_a_megatron_model_type(self, commands):
        with pytest.raises(AssertionError):
            _backend().execute_train(
                train_args="--train-backend torchtitan", num_gpus_per_node=8, megatron_model_type="qwen"
            )

    def test_an_unknown_backend_is_not_classified_as_megatron(self, commands):
        """The classification is an allowlist, so a backend added later is not read as
        Megatron and handed Megatron's checkpoint conversion and TP-overlap env var."""
        with pytest.raises(AssertionError):
            _backend().execute_train(
                train_args="--train-backend somethingnew", num_gpus_per_node=8, megatron_model_type="qwen"
            )

    def test_tp_overlap_env_var_is_megatron_only(self, commands):
        """CUDA_DEVICE_MAX_CONNECTIONS=1 serializes copy engines, which costs the
        torch-native backends the compute/communication overlap they rely on."""

        def last_runtime_env():
            submit = next(c for c in reversed(commands) if "--runtime-env-json=" in c)
            return _runtime_env(submit)

        _backend().execute_train(train_args="", num_gpus_per_node=8, megatron_model_type="qwen3-4B")
        assert last_runtime_env()["CUDA_DEVICE_MAX_CONNECTIONS"] == "1"

        for backend in ("fsdp", "torchtitan"):
            _backend().execute_train(
                train_args=f"--train-backend {backend}", num_gpus_per_node=8, megatron_model_type=None
            )
            assert "CUDA_DEVICE_MAX_CONNECTIONS" not in last_runtime_env()


def _fake_torch(monkeypatch, *, capability, machine, total_memory=141 * 1024**3, name="fake", hip=None):
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            version=SimpleNamespace(hip=hip),
            cuda=SimpleNamespace(
                is_available=lambda: True,
                get_device_name=lambda: name,
                get_device_capability=lambda: capability,
                get_device_properties=lambda device: SimpleNamespace(total_memory=total_memory),
            ),
        ),
    )


class TestDetectHardware:
    @pytest.mark.parametrize(
        ("capability", "machine", "expected"),
        [
            ((10, 0), "x86_64", "B200"),
            ((10, 0), "aarch64", "GB200"),
            ((10, 3), "x86_64", "B300"),
            ((10, 3), "aarch64", "GB300"),
        ],
    )
    def test_grace_is_what_separates_the_superchip_from_the_pcie_part(
        self, monkeypatch, capability, machine, expected
    ):
        """GB200/GB300 carry the same die as B200/B300, so the host CPU is the only signal."""
        _fake_torch(monkeypatch, capability=capability, machine=machine)

        assert command_utils.detect_hardware() == expected

    @pytest.mark.parametrize(("total_memory", "expected"), [(80 * 1024**3, "H100"), (141 * 1024**3, "H200")])
    def test_hopper_is_split_by_memory(self, monkeypatch, total_memory, expected):
        """H100 and H200 share sm90; only the HBM capacity tells them apart."""
        _fake_torch(monkeypatch, capability=(9, 0), machine="x86_64", total_memory=total_memory)

        assert command_utils.detect_hardware() == expected

    def test_sm107_is_rubin(self, monkeypatch):
        _fake_torch(monkeypatch, capability=(10, 7), machine="aarch64")

        assert command_utils.detect_hardware() == "Rubin"
        assert command_utils.NUM_GPUS_OF_HARDWARE["Rubin"] == 4
        assert command_utils.GENERATION_HARDWARE["Rubin"] == "Rubin"

    @pytest.mark.parametrize(
        ("capability", "expected"),
        [((9, 4), "MI300X"), ((9, 4), "MI325X"), ((9, 5), "MI350X"), ((9, 5), "MI355X")],
    )
    def test_rocm_reads_the_device_name(self, monkeypatch, capability, expected):
        _fake_torch(monkeypatch, capability=capability, machine="x86_64", name=f"AMD Instinct {expected}", hip="6.4")

        assert command_utils.detect_hardware() == expected

    def test_an_unrecognized_device_asks_for_an_explicit_hardware(self, monkeypatch):
        """Silently guessing the wrong profile costs a whole run; a launcher flag is one word."""
        _fake_torch(monkeypatch, capability=(12, 0), machine="x86_64", name="NVIDIA GeForce RTX 5090")

        with pytest.raises(AssertionError, match="pass --hardware"):
            command_utils.detect_hardware()

    def test_every_detectable_hardware_is_a_table_entry(self, monkeypatch):
        """A detected name the tables do not carry is a KeyError at the first lookup."""
        for capability in ((9, 0), (10, 0), (10, 3), (10, 7)):
            for machine in ("x86_64", "aarch64"):
                _fake_torch(monkeypatch, capability=capability, machine=machine)
                assert command_utils.detect_hardware() in command_utils.NUM_GPUS_OF_HARDWARE


class TestFromEnv:
    def test_the_environment_fills_the_launcher_fields(self, monkeypatch):
        """A workbench exports MILES_SCRIPT_* and a config built from the environment reads them."""
        monkeypatch.setenv("MILES_SCRIPT_CLUSTER_BACKEND", "kubernetes")
        monkeypatch.setenv("MILES_SCRIPT_NAMESPACE", "miles-someones-namespace")

        config = command_utils.ExecuteTrainConfig.from_env(output_dir="/tmp/out")

        assert config.cluster_backend is base_backend.ClusterBackend.KUBERNETES
        assert config.namespace == "miles-someones-namespace"
        assert config.output_dir == "/tmp/out"

    def test_keyword_arguments_override_the_environment(self, monkeypatch):
        """A recipe that names a launcher field wins over the environment."""
        monkeypatch.setenv("MILES_SCRIPT_NAMESPACE", "miles-someones-namespace")

        assert command_utils.ExecuteTrainConfig.from_env(namespace="other").namespace == "other"

    def test_keyword_arguments_reach_the_derivations_of_post_init(self):
        """A recipe derives checkpoint paths from the model name it names, not from the field's default."""

        @dataclass
        class _Config(command_utils.ExecuteTrainConfig):
            model_name: str = "Inkling"
            hf_checkpoint: str | None = None

            def __post_init__(self):
                if self.hf_checkpoint is None:
                    self.hf_checkpoint = f"/root/models/{self.model_name}"

        assert _Config.from_env(model_name="Inkling-Small-4layer").hf_checkpoint == "/root/models/Inkling-Small-4layer"
