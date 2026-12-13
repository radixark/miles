"""Unit tests for scripts/tpu/run_multislice_tpu_sync.py."""

from __future__ import annotations

import os
import shlex

import pytest
from tests.fast.launch_scripts.py_harness import freeze_environment, import_launch_script, install_command_recorder
from tests.fast.launch_scripts.sh_harness import REPO_ROOT

_LAUNCHER_PATH = REPO_ROOT / "scripts/tpu/run_multislice_tpu_sync.py"


def _load_launcher(monkeypatch: pytest.MonkeyPatch):
    freeze_environment(monkeypatch)
    rec = install_command_recorder(monkeypatch)
    return import_launch_script(_LAUNCHER_PATH), rec


def test_multihost_35b_fp8_async_train_and_sglang_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, rec = _load_launcher(monkeypatch)
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "test-admin-key")

    kwargs = dict(
        model_name="Qwen3.5-35B-A3B",
        recipe="bench",
        num_nodes=4,
        head_ip="10.0.0.1",
        trainer_hosts="10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4",
        rollout_hosts="10.0.1.1,10.0.1.2",
        fully_async=True,
    )
    launcher.sglang(**kwargs)
    assert len(rec.commands) == 1
    sglang_cmd = rec.commands[0]
    # 8 devices / TP=2 => 4 independent engines sharing the 2x2x1 rollout host with fail-fast wait -n.
    assert "SGLANG_TPU_SHARED_SLICE=0,8,127.0.0.1:30108" in sglang_cmd
    assert "SGLANG_TPU_SHARED_SLICE=6,8,127.0.0.1:30108" in sglang_cmd
    assert "wait -n; rc=$?;" in sglang_cmd
    assert "exec python3 -m sglang.launch_server" in sglang_cmd
    assert "--ep-size 2" in sglang_cmd
    assert "--quantization fp8 --tpu-fp8-runtime channelwise" in sglang_cmd
    assert "--mem-fraction-static 0.32" in sglang_cmd
    assert "--port 30000" in sglang_cmd and "--port 30030" in sglang_cmd

    rec.commands.clear()
    launcher.train(**kwargs)
    assert os.environ["MASTER_ADDR"] == "10.0.0.1"
    assert os.environ["MILES_RAY_NODE_RANK"] == "0"
    submit_cmds = [c for c in rec.commands if "ray job submit" in c]
    assert len(submit_cmds) == 1
    submit = submit_cmds[0]
    assert "train_async.py" in submit
    assert "--fully-async" in submit
    assert "--rollout-external " not in submit
    assert "--rollout-external-engine-addrs http://10.0.1.1:30000" in submit
    assert "http://10.0.1.2:30030" in submit
    assert "--rollout-num-gpus 16" in submit
    assert "--rollout-num-gpus-per-engine 2" in submit
    assert "--sglang-ep-size 2" in submit
    assert "--rollout-external-engine-discovery-timeout 1800.0" in submit
    assert "--update-weight-transfer-mode tpu-sync" in submit
    assert "--update-weight-engine-request-timeout 600.0" in submit
    assert "--update-weights-timeout 1920.0" in submit
    assert "--tpu-sync-parallelism 8" in submit
    assert "--tpu-sync-group-size 16" in submit
    assert "--tpu-sync-release-staging-hbm" in submit
    assert "--actor-num-nodes 4" in submit
    assert "--actor-num-gpus-per-node 8" in submit
    assert "--num-gpus-per-node 8" in submit
    assert '"TORCH_TPU_TOPOLOGY": "2,2,4,2"' in submit
    assert "10.0.0.4:30107" in submit
    assert "MILES_TPU_SHARED_SLICE" not in submit
    assert any("ray status" in c for c in rec.commands)


def test_external_ray_skips_ray_start_and_worker_derives_node_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, rec = _load_launcher(monkeypatch)
    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")

    launcher.train(model_name="Qwen3.5-0.8B", recipe="two_step", head_ip="10.0.0.1", rollout_hosts="10.0.1.1")
    assert not any("ray start --head" in c for c in rec.commands)
    submit = [c for c in rec.commands if "ray job submit" in c][0]
    assert "train.py" in submit
    assert "--rm-type dapo" in submit
    assert "--num-rollout 2" in submit

    # Worker derives both head_ip and rank from --trainer-hosts (no redundant --head-ip, --num-nodes, or --node-rank).
    rec.commands.clear()
    monkeypatch.setattr(launcher, "_resolve_local_ip", lambda _head_ip: "10.0.0.3")
    launcher.worker(trainer_hosts="10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4")
    ray_worker = rec.commands[-1]
    assert "PYTHONUNBUFFERED=1 MILES_RAY_NODE_RANK=2" in ray_worker
    assert "ray start --address=10.0.0.1:6379 --num-gpus=8" in ray_worker
    assert any("socket.create_connection((sys.argv[1], 6379)" in c and "10.0.0.1" in c for c in rec.commands)

    # Explicit --worker-ip and matching --node-rank are accepted.
    rec.commands.clear()
    launcher.worker(
        head_ip="10.0.0.1",
        trainer_hosts="10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4",
        worker_ip="10.0.0.4",
        node_rank=3,
    )
    assert "PYTHONUNBUFFERED=1 MILES_RAY_NODE_RANK=3" in rec.commands[-1]

    # Explicit --node-rank without --trainer-hosts also works.
    rec.commands.clear()
    launcher.worker(head_ip="10.0.0.1", node_rank=2)
    assert "PYTHONUNBUFFERED=1 MILES_RAY_NODE_RANK=2" in rec.commands[-1]


def test_validation_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, _ = _load_launcher(monkeypatch)
    with pytest.raises(ValueError, match="--trainer-hosts"):
        launcher.ScriptArgs(num_nodes=4)
    with pytest.raises(ValueError, match="--trainer-hosts"):
        launcher.ScriptArgs(num_nodes=2, head_ip="10.0.0.1", trainer_hosts="10.0.0.1")
    with pytest.raises(ValueError, match="must match --head-ip"):
        launcher.ScriptArgs(head_ip="10.0.0.1", trainer_hosts="10.0.0.2,10.0.0.1")
    with pytest.raises(ValueError, match="duplicate"):
        launcher.ScriptArgs(head_ip="10.0.0.1", trainer_hosts="10.0.0.1,10.0.0.1")
    with pytest.raises(ValueError, match="duplicate"):
        launcher.ScriptArgs(model_name="Qwen3-4B", rollout_hosts="10.0.1.1,10.0.1.1")
    with pytest.raises(ValueError, match="--trainer-topology"):
        launcher.ScriptArgs(num_nodes=3, head_ip="10.0.0.1", trainer_hosts="10.0.0.1,10.0.0.2,10.0.0.3")
    with pytest.raises(ValueError, match="has 16 devices, expected 32"):
        launcher.ScriptArgs(
            model_name="Qwen3-4B",
            trainer_hosts="10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4",
            trainer_topology="2,2,2,2",
        )
    with pytest.raises(ValueError, match="multiple of 8"):
        launcher.ScriptArgs(model_name="Qwen3-4B", tp_size=12, ep_size=1)
    with pytest.raises(ValueError, match="--max-running-requests"):
        launcher.ScriptArgs(model_name="Qwen3-4B", max_running_requests=0)
    with pytest.raises(ValueError, match="--ep-size"):
        launcher.ScriptArgs(model_name="Qwen3-4B", tp_size=4, ep_size=2)
    with pytest.raises(ValueError, match="--train-fp8 requires --rollout-fp8"):
        launcher.ScriptArgs(model_name="Qwen3-4B", rollout_fp8=False, train_fp8=True)
    with pytest.raises(ValueError, match="--update-weights-timeout"):
        launcher.ScriptArgs(update_weights_timeout=0.0)
    with pytest.raises(ValueError, match="Pass --head-ip or --trainer-hosts"):
        launcher.train(model_name="Qwen3-4B", rollout_hosts="10.0.1.1")
    with pytest.raises(ValueError, match="Pass --head-ip or --trainer-hosts"):
        launcher.worker(node_rank=1)
    with pytest.raises(ValueError, match="train requires --rollout-hosts"):
        launcher.train(model_name="Qwen3-4B", head_ip="10.0.0.1")
    with pytest.raises(ValueError, match="worker requires --trainer-hosts"):
        launcher.worker(head_ip="10.0.0.1")
    with pytest.raises(ValueError, match="worker --node-rank"):
        launcher.worker(head_ip="10.0.0.1", node_rank=0)
    with pytest.raises(ValueError, match="run `train` here, not `worker`"):
        launcher.worker(head_ip="10.0.0.1", trainer_hosts="10.0.0.1,10.0.0.2", worker_ip="10.0.0.1")
    with pytest.raises(ValueError, match="disagrees with --trainer-hosts index"):
        launcher.worker(head_ip="10.0.0.1", trainer_hosts="10.0.0.1,10.0.0.2", worker_ip="10.0.0.2", node_rank=2)
    with pytest.raises(ValueError, match="not in --trainer-hosts"):
        launcher.worker(head_ip="10.0.0.1", trainer_hosts="10.0.0.1,10.0.0.2", worker_ip="10.0.0.9")


def test_sglang_command_parses_cleanly_for_single_tp8_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, rec = _load_launcher(monkeypatch)

    launcher.sglang(model_name="Qwen3-4B", tp_size=8, ep_size=1)
    assert len(rec.commands) == 1
    cmd = rec.commands[0]
    assert "SGLANG_TPU_SHARED_SLICE" not in cmd
    assert "wait -n" not in cmd
    assert "--tp-size 8" in shlex.join(shlex.split(cmd))


def test_epoch_recipe_and_sglang_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, rec = _load_launcher(monkeypatch)
    launcher.sglang(
        model_name="Qwen3.5-35B-A3B",
        max_running_requests=256,
        sglang_extra_args="--enable-fp32-lm-head",
    )
    cmd = rec.commands[0]
    assert "--max-running-requests 256 --torch-compile-max-bs 256" in cmd
    assert "--enable-fp32-lm-head" in cmd

    rec.commands.clear()
    launcher.train(
        model_name="Qwen3-4B",
        recipe="epoch",
        head_ip="10.0.0.1",
        rollout_hosts="10.0.1.1",
    )
    submit = [c for c in rec.commands if "ray job submit" in c][0]
    assert "--num-epoch 1" in submit
    assert "--num-rollout" not in submit
    assert "--eval-interval 10" in submit


def test_wait_for_head_port_times_out_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    from miles.utils.external_utils.command_utils.base_backend import BaseCommandBackend

    launcher, _ = _load_launcher(monkeypatch)
    seen: list[str] = []

    def fake_exec(self, cmd: str, capture_output: bool = False, **kwargs) -> str | None:
        seen.append(cmd)
        return "1" if capture_output else None

    monkeypatch.setattr(BaseCommandBackend, "exec_command_cpu", fake_exec)
    with pytest.raises(TimeoutError, match="10.0.0.1:6379"):
        launcher.worker(head_ip="10.0.0.1", node_rank=1)
    assert not any("ray start" in cmd for cmd in seen)
    assert sum(1 for cmd in seen if "socket.create_connection" in cmd) == 60


def test_multihost_tp16_qwen3_4b_engine_and_train(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, rec = _load_launcher(monkeypatch)
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "test-admin-key")

    # 2 multi-host TP=16/EP=1 engines across 4 rollout hosts; inspect node 1 of the second engine.
    launcher.sglang(
        model_name="Qwen3-4B",
        tp_size=16,
        ep_size=1,
        rollout_hosts="10.0.1.1,10.0.1.2,10.0.1.3,10.0.1.4",
        worker_ip="10.0.1.4",
        compile_cache_dir="/shared/cache",
        sglang_extra_args="--enable-fp32-lm-head",
    )
    assert len(rec.commands) == 1
    cmd = rec.commands[0]
    # Multi-host strips Megascale/task GKE vars while preserving TPU_HOST_BOUNDS /
    # TPU_CHIPS_PER_HOST_BOUNDS / TPU_WORKER_ID.
    assert (
        "unset TPU_VISIBLE_CHIPS TPU_NAME MEGASCALE_COORDINATOR_ADDRESS "
        "MEGASCALE_NUM_SLICES MEGASCALE_PORT MEGASCALE_SLICE_ID CLOUD_TPU_TASK_ID &&" in cmd
    )
    assert "TPU_HOST_BOUNDS" not in cmd
    assert "TORCH_TPU_TOPOLOGY" not in cmd
    assert "TORCH_TPU_SLICEBUILDER_ADDRESSES" not in cmd
    assert "SGLANG_TPU_SHARED_SLICE" not in cmd
    assert "TPU_WORKER_HOSTNAMES=10.0.1.3,10.0.1.4" in cmd
    assert "TPU_TOPOLOGY=2x2x2" in cmd
    assert "TPU_DISABLE_DIAGNOSTIC_COORDINATOR=1" in cmd
    assert "TPU_ENABLE_TELEMETRY=0" in cmd
    assert 'if [ -n "${TPU_WORKER_ID:-}" ] && [ "$TPU_WORKER_ID" != "1" ]' in cmd
    assert "--tp-size 16" in cmd
    assert "--ep-size" not in cmd
    assert "--base-gpu-id 0" in cmd
    assert "--nnodes 2 --node-rank 1 --dist-init-addr 10.0.1.3:10011 --no-tpu-node-normalization" in cmd
    assert "--enable-fp32-lm-head" in cmd
    assert "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=/shared/cache/engine_node1" in cmd

    # Explicit node_rank=0 with custom --rollout-topology and --sglang-dist-port.
    rec.commands.clear()
    launcher.sglang(
        model_name="Qwen3-4B",
        tp_size=16,
        ep_size=1,
        rollout_hosts="10.0.1.1,10.0.1.2",
        node_rank=0,
        rollout_topology="2x4x1",
        sglang_dist_port=10022,
        max_running_requests=256,
    )
    node0_cmd = rec.commands[0]
    assert "TPU_TOPOLOGY=2x4x1" in node0_cmd
    assert "--nnodes 2 --node-rank 0 --dist-init-addr 10.0.1.1:10022 --no-tpu-node-normalization" in node0_cmd
    assert "--max-running-requests 256 --torch-compile-max-bs 256" in node0_cmd

    # Train registers HTTP endpoints only for node 0 of each multi-host engine (10.0.1.1 and 10.0.1.3).
    rec.commands.clear()
    launcher.train(
        model_name="Qwen3-4B",
        tp_size=16,
        ep_size=1,
        head_ip="10.0.0.1",
        rollout_hosts="10.0.1.1,10.0.1.2,10.0.1.3,10.0.1.4",
        recipe="two_step",
    )
    submit = [c for c in rec.commands if "ray job submit" in c][0]
    assert "--rollout-external-engine-addrs http://10.0.1.1:30000 http://10.0.1.3:30000" in submit
    assert "10.0.1.2" not in submit and "10.0.1.4" not in submit
    assert "--rollout-num-gpus 32" in submit
    assert "--rollout-num-gpus-per-engine 16" in submit
    assert "--sglang-ep-size" not in submit


def test_multihost_tp16_ep16_35b_command_rendering(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, rec = _load_launcher(monkeypatch)
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "test-admin-key")

    # Exercises the EP > 1 branch on a 2-host TP=16/EP=16 rollout engine (matching #5323 run22 layout).
    launcher.sglang(
        model_name="Qwen3.5-35B-A3B",
        tp_size=16,
        ep_size=16,
        rollout_hosts="10.0.1.1,10.0.1.2",
        node_rank=1,
        routing_replay=True,
    )
    cmd = rec.commands[0]
    assert "TPU_WORKER_HOSTNAMES=10.0.1.1,10.0.1.2" in cmd
    assert "TPU_TOPOLOGY=2x2x2" in cmd
    assert "--tp-size 16" in cmd
    assert "--ep-size 16" in cmd
    assert "--quantization fp8 --tpu-fp8-runtime channelwise" in cmd
    assert "--enable-return-routed-experts" in cmd
    assert "--nnodes 2 --node-rank 1 --dist-init-addr 10.0.1.1:10011 --no-tpu-node-normalization" in cmd

    rec.commands.clear()
    launcher.train(
        model_name="Qwen3.5-35B-A3B",
        tp_size=16,
        ep_size=16,
        trainer_hosts="10.0.0.1,10.0.0.2",
        rollout_hosts="10.0.1.1,10.0.1.2",
        recipe="two_step",
        routing_replay=True,
    )
    submit = [c for c in rec.commands if "ray job submit" in c][0]
    assert "--rollout-external-engine-addrs http://10.0.1.1:30000" in submit
    assert "10.0.1.2" not in submit
    assert "--rollout-num-gpus 16" in submit
    assert "--rollout-num-gpus-per-engine 16" in submit
    assert "--sglang-ep-size 16" in submit
    assert "--use-rollout-routing-replay" in submit


def test_multihost_validation_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, _ = _load_launcher(monkeypatch)
    with pytest.raises(ValueError, match="not divisible by hosts_per_engine=2"):
        launcher.ScriptArgs(
            model_name="Qwen3-4B",
            tp_size=16,
            ep_size=1,
            rollout_hosts="10.0.1.1,10.0.1.2,10.0.1.3",
        )
    with pytest.raises(ValueError, match="requires --rollout-hosts"):
        launcher.sglang(model_name="Qwen3-4B", tp_size=16, ep_size=1)
    with pytest.raises(ValueError, match="--node-rank must be in 0..1"):
        launcher.sglang(
            model_name="Qwen3-4B",
            tp_size=16,
            ep_size=1,
            rollout_hosts="10.0.1.1,10.0.1.2",
            node_rank=2,
        )
    with pytest.raises(ValueError, match="disagrees with engine node rank"):
        launcher.sglang(
            model_name="Qwen3-4B",
            tp_size=16,
            ep_size=1,
            rollout_hosts="10.0.1.1,10.0.1.2,10.0.1.3,10.0.1.4",
            worker_ip="10.0.1.4",
            node_rank=0,
        )
    with pytest.raises(ValueError, match="--sglang-dist-port"):
        launcher.ScriptArgs(model_name="Qwen3-4B", sglang_dist_port=0)
    with pytest.raises(ValueError, match="has 16 chips \\(32 devices.*expected --tp-size 16"):
        launcher.ScriptArgs(model_name="Qwen3-4B", tp_size=16, ep_size=1, rollout_topology="2x2x4")
    with pytest.raises(ValueError, match="'x'-separated positive integers"):
        launcher.ScriptArgs(model_name="Qwen3-4B", tp_size=16, ep_size=1, rollout_topology="2,2,2")
    with pytest.raises(ValueError, match="'x'-separated positive integers"):
        launcher.ScriptArgs(model_name="Qwen3-4B", tp_size=16, ep_size=1, rollout_topology="2x0x2")
    with pytest.raises(ValueError, match="--rollout-topology is only used for multi-host"):
        launcher.ScriptArgs(model_name="Qwen3-4B", tp_size=4, ep_size=1, rollout_topology="2x2x1")
