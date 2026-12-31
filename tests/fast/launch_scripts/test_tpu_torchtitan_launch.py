import os
import re
import shlex
import signal
import subprocess
import time
from pathlib import Path

import pytest
from tests.fast.launch_scripts.py_harness import (
    REPO_ROOT,
    call_entrypoint,
    freeze_environment,
    import_launch_script,
    install_command_recorder,
)

_DENSE = "scripts/tpu/run_qwen3_4b_torchtitan.py"
_ENV_SCRIPT = "/sgl-workspace/sglang/benchmark/tpu/common_env.sh"


def _record(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, script: str, entrypoint: str, **overrides):
    freeze_environment(monkeypatch)
    recording = install_command_recorder(monkeypatch)
    call_entrypoint(import_launch_script(REPO_ROOT / script), entrypoint, overrides, sandbox=tmp_path)
    return recording.commands


def _flag(tokens: list[str], flag: str) -> str:
    return tokens[tokens.index(flag) + 1]


class TestSubHostEngines:
    @pytest.mark.parametrize("engine_tp", [1, 2])
    def test_the_engine_devices_split_into_servers_with_their_own_ranks_and_ports(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, engine_tp: int
    ) -> None:
        """Server k drives devices 4 + k*tp .., sits at the slice ranks behind the trainer's 4, and takes port
        30000 + 10k with the rendezvous port derived from it, so two servers never draw the same one."""
        (command,) = _record(monkeypatch, tmp_path, _DENSE, "sglang", engine_tp=engine_tp)
        # "source env.sh || exit 1; (server 0) & (server 1) > sglang-30010.log 2>&1 & ... wait -n; ..."
        servers = re.findall(r"\((SGLANG_TPU_SHARED_SLICE=.*?)\)( > sglang-\d+\.log 2>&1)? & ", command)
        num_engines = 4 // engine_tp

        assert len(servers) == num_engines
        # sourced by this shell, so every server inherits it, and each server is a direct job the kill reaches
        assert command.startswith(
            f"source {_ENV_SCRIPT} || exit 1; trap 'kill $(jobs -p) 2> /dev/null' EXIT INT TERM; ("
        )
        assert command.endswith("wait -n; status=$?; kill $(jobs -p) 2> /dev/null; wait; exit $status")
        for index, (server, log_redirect) in enumerate(servers):
            tokens = shlex.split(server)
            offset = 4 + index * engine_tp
            assert f"SGLANG_TPU_SHARED_SLICE={offset},8,localhost:30108" in tokens
            assert _flag(tokens, "--tp-size") == str(engine_tp)
            assert _flag(tokens, "--base-gpu-id") == str(offset)
            assert _flag(tokens, "--port") == str(30000 + 10 * index)
            assert _flag(tokens, "--nccl-port") == str(30466 + 10 * index)
            # the first server keeps the terminal; the others log next to it
            assert log_redirect == ("" if index == 0 else f" > sglang-{30000 + 10 * index}.log 2>&1")

    @pytest.mark.parametrize(("sglang_port", "pinned"), [(32280, [32746, 32756, 32766, None]), (40000, [None] * 4)])
    def test_the_rendezvous_port_is_pinned_only_below_the_ephemeral_range(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sglang_port: int, pinned: list
    ) -> None:
        """sglang keeps its rendezvous port below 32768; past that a server draws its own, as without the pin."""
        (command,) = _record(monkeypatch, tmp_path, _DENSE, "sglang", engine_tp=1, sglang_port=sglang_port)
        servers = re.findall(r"\((SGLANG_TPU_SHARED_SLICE=.*?)\)(?: > sglang-\d+\.log 2>&1)? & ", command)
        nccl_ports = [
            int(_flag(tokens, "--nccl-port")) if "--nccl-port" in tokens else None
            for tokens in map(shlex.split, servers)
        ]
        assert nccl_ports == pinned

    @pytest.mark.parametrize("engine_tp", [1, 2])
    def test_the_trainer_drives_every_server_as_an_engine_of_that_size(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, engine_tp: int
    ) -> None:
        tokens = shlex.split(_record(monkeypatch, tmp_path, _DENSE, "train", engine_tp=engine_tp)[-1])
        num_engines = 4 // engine_tp

        addrs = tokens[tokens.index("--rollout-external-engine-addrs") + 1 :][:num_engines]
        assert addrs == [f"http://localhost:{30000 + 10 * index}" for index in range(num_engines)]
        assert _flag(tokens, "--rollout-num-gpus") == "4"
        assert _flag(tokens, "--rollout-num-gpus-per-engine") == str(engine_tp)
        assert _flag(tokens, "--update-weight-transfer-mode") == "custom"
        assert (
            _flag(tokens, "--custom-weight-transfer-protocol-path")
            == "tpu_weight_sync.integrations.miles.ici.UpdateWeightIci"
        )

    def test_one_tp4_server_is_the_default_and_pins_no_rendezvous_port(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The single-server command is what it was (the launch-script snapshots hold the full text)."""
        (command,) = _record(monkeypatch, tmp_path, _DENSE, "sglang")
        tokens = shlex.split(command)

        assert " & " not in command and "--nccl-port" not in tokens
        assert "SGLANG_TPU_SHARED_SLICE=4,8,localhost:30108" in tokens
        assert (_flag(tokens, "--tp-size"), _flag(tokens, "--base-gpu-id"), _flag(tokens, "--port")) == (
            "4",
            "4",
            "30000",
        )
        train = shlex.split(_record(monkeypatch, tmp_path, _DENSE, "train")[-1])
        assert _flag(train, "--rollout-external-engine-addrs") == "http://localhost:30000"
        assert _flag(train, "--rollout-num-gpus-per-engine") == "4"

    @pytest.mark.parametrize("entrypoint", ["sglang", "train"])
    def test_a_size_that_does_not_split_the_engine_devices_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, entrypoint: str
    ) -> None:
        with pytest.raises(ValueError, match="--engine-tp 3 must be 1, 2 or 4"):
            _record(monkeypatch, tmp_path, _DENSE, entrypoint, engine_tp=3)

    @pytest.mark.parametrize("entrypoint", ["sglang", "train"])
    def test_opd_with_several_servers_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, entrypoint: str
    ) -> None:
        """Server 1 would take --sglang-port + 10, the teacher's default port."""
        with pytest.raises(ValueError, match="--opd serves the policy as one server"):
            _record(monkeypatch, tmp_path, _DENSE, entrypoint, engine_tp=2, opd=True)

    @pytest.mark.parametrize(
        ("sig", "to_group"), [(signal.SIGINT, True), (signal.SIGTERM, False)], ids=["ctrl-c", "sigterm-to-shell"]
    )
    def test_a_signal_to_the_command_stops_every_server(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sig: signal.Signals, to_group: bool
    ) -> None:
        """Runs the generated command in bash with each server swapped for a sleep that, like a background job of a
        shell without job control, ignores SIGINT. Without the trap a Ctrl-C (SIGINT to the process group) or a
        SIGTERM to the shell alone would leave the servers holding their devices."""
        (command,) = _record(monkeypatch, tmp_path, _DENSE, "sglang", engine_tp=1)
        pid_file = tmp_path / "pids"
        fake_server = f"(trap '' INT; echo $BASHPID >> {pid_file}; exec sleep 300)"
        script = re.sub(r"\(SGLANG_TPU_SHARED_SLICE=.*?\)(?= (?:> sglang-\d+\.log 2>&1 )?& )", fake_server, command)
        script = script.replace(f"source {_ENV_SCRIPT}", "source /dev/null")
        assert script.count(fake_server) == 4

        shell = subprocess.Popen(["bash", "-c", script], cwd=tmp_path, start_new_session=True)
        pids: list[int] = []
        try:
            deadline = time.monotonic() + 10
            while len(pids) < 4 and time.monotonic() < deadline:
                pids = [int(line) for line in pid_file.read_text().split()] if pid_file.exists() else []
                time.sleep(0.05)
            assert len(pids) == 4
            if to_group:
                os.killpg(shell.pid, sig)
            else:
                shell.send_signal(sig)
            shell.wait(timeout=10)
            assert not [pid for pid in pids if _alive(pid)]
        finally:
            for pid in pids:
                if _alive(pid):
                    os.kill(pid, signal.SIGKILL)
            if shell.poll() is None:
                shell.kill()
                shell.wait()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
