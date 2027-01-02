"""Unit tests for scripts/tpu/run_multislice_tpu_sync.py."""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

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
    assert "--update-weight-transfer-mode custom" in submit
    assert (
        "--custom-weight-transfer-protocol-path tpu_weight_sync.integrations.miles.raiden.UpdateWeightTpuSync"
        in submit
    )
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
    with pytest.raises(ValueError, match="--tp-size"):
        launcher.ScriptArgs(model_name="Qwen3-4B", tp_size=16, ep_size=1)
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
    assert "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false" in cmd
    assert "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=false" in cmd
    assert "SGLANG_TIMEOUT_KEEP_ALIVE=60" in cmd
    assert "SGLANG_RETURN_ORIGINAL_LOGPROB=0" in cmd
    assert "--tp-size 8" in shlex.join(shlex.split(cmd))


def test_sglang_external_engine_env_honors_caller_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, rec = _load_launcher(monkeypatch)
    monkeypatch.setenv("SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION", "true")
    monkeypatch.setenv("SGLANG_TIMEOUT_KEEP_ALIVE", "120")
    monkeypatch.setenv("SGLANG_RETURN_ORIGINAL_LOGPROB", "1")

    launcher.sglang(model_name="Qwen3-4B", tp_size=8, ep_size=1)
    cmd = rec.commands[0]
    assert "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=true" in cmd
    assert "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=false" in cmd
    assert "SGLANG_TIMEOUT_KEEP_ALIVE=120" in cmd
    assert "SGLANG_RETURN_ORIGINAL_LOGPROB=0" in cmd


def test_epoch_recipe_and_sglang_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, rec = _load_launcher(monkeypatch)
    launcher.sglang(
        model_name="Qwen3.5-35B-A3B",
        max_running_requests=256,
        sglang_extra_args="--enable-fp32-lm-head",
    )
    cmd = rec.commands[0]
    assert "--max-running-requests 256 --torch-compile-max-bs 256" in cmd
    assert "--disable-radix-cache" in cmd
    assert "--enable-fp32-lm-head" in cmd

    rec.commands.clear()
    launcher.sglang(model_name="Qwen3.5-35B-A3B", disable_radix_cache=False)
    assert "--disable-radix-cache" not in rec.commands[0]

    rec.commands.clear()
    launcher.sglang(model_name="Qwen3-4B")
    assert "--disable-radix-cache" not in rec.commands[0]

    rec.commands.clear()
    launcher.sglang(model_name="Qwen3-4B", disable_radix_cache=True)
    assert "--disable-radix-cache" in rec.commands[0]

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


@pytest.mark.parametrize(
    "model_name,tp_size,ep_size",
    [
        ("Qwen3.5-35B-A3B", 2, 2),  # 4 engines (multi-engine wrapper)
        ("Qwen3-4B", 8, 1),  # 1 engine (single-engine exec)
    ],
)
def test_sglang_exits_nonzero_with_zero_launches_when_env_script_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_name: str,
    tp_size: int,
    ep_size: int,
) -> None:
    launcher, rec = _load_launcher(monkeypatch)
    launch_log = tmp_path / "launches.log"
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    python_stub = stub_bin / "python3"
    python_stub.write_text(f'#!/usr/bin/env bash\necho "$*" >> {shlex.quote(str(launch_log))}\nexit 0\n')
    python_stub.chmod(0o755)
    missing_env = tmp_path / "missing_common_env.sh"

    launcher.sglang(
        model_name=model_name,
        tp_size=tp_size,
        ep_size=ep_size,
        sglang_env_script=str(missing_env),
    )
    assert len(rec.commands) == 1

    env = os.environ.copy()
    env["PATH"] = f"{stub_bin}:{env.get('PATH', '')}"
    proc = subprocess.run(["bash", "-c", rec.commands[0]], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode != 0
    assert not launch_log.exists()

    # Positive control: with an existing env script, the stub engine(s) actually run.
    ok_env = tmp_path / "ok_common_env.sh"
    ok_env.write_text("export SGLANG_ENV_LOADED=1\n")
    rec.commands.clear()
    launcher.sglang(
        model_name=model_name,
        tp_size=tp_size,
        ep_size=ep_size,
        sglang_env_script=str(ok_env),
    )
    proc_ok = subprocess.run(["bash", "-c", rec.commands[0]], env=env, capture_output=True, text=True, check=False)
    assert proc_ok.returncode == 0
    assert len(launch_log.read_text().splitlines()) >= 1


def test_tpu_delta_protocol_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, rec = _load_launcher(monkeypatch)
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "test-admin-key")

    with pytest.raises(ValueError, match="tpu-delta supports BF16-to-BF16"):
        launcher.ScriptArgs(
            model_name="Qwen3-4B",
            weight_transfer_protocol="tpu-delta",
            rollout_fp8=True,
            train_fp8=True,
        )
    with pytest.raises(ValueError, match="tpu-delta supports BF16-to-BF16"):
        launcher.ScriptArgs(
            model_name="Qwen3-4B",
            weight_transfer_protocol="tpu-delta",
            rollout_fp8=True,
        )
    with pytest.raises(ValueError, match="tpu-delta supports BF16-to-BF16"):
        launcher.ScriptArgs(
            model_name="Qwen3.5-35B-A3B",
            weight_transfer_protocol="tpu-delta",
        )
    with pytest.raises(ValueError, match="--tpu-sync-return-after-d2h"):
        launcher.ScriptArgs(
            model_name="Qwen3-4B",
            weight_transfer_protocol="tpu-sync",
            tpu_sync_return_after_d2h=True,
        )
    with pytest.raises(ValueError, match="--weight-transfer-protocol"):
        launcher.ScriptArgs(model_name="Qwen3-4B", weight_transfer_protocol="invalid")

    launcher.train(
        model_name="Qwen3-4B",
        recipe="smoke",
        weight_transfer_protocol="tpu-delta",
        head_ip="10.0.0.1",
        rollout_hosts="10.0.1.1",
    )
    submit = [c for c in rec.commands if "ray job submit" in c][0]
    assert "--update-weight-transfer-mode custom" in submit
    assert (
        "--custom-weight-transfer-protocol-path tpu_weight_sync.integrations.miles.delta.UpdateWeightTpuDelta"
        in submit
    )
    assert "--tpu-sync-registration-timeout 120.0" in submit
    assert "--no-tpu-sync-return-after-d2h" in submit
    assert "--tpu-sync-parallelism" not in submit
    assert "--tpu-sync-group-size" not in submit
    assert "--tpu-sync-release-staging-hbm" not in submit

    rec.commands.clear()
    launcher.train(
        model_name="Qwen3-4B",
        recipe="smoke",
        weight_transfer_protocol="tpu-delta",
        tpu_sync_return_after_d2h=True,
        head_ip="10.0.0.1",
        rollout_hosts="10.0.1.1",
    )
    submit_overlap = [c for c in rec.commands if "ray job submit" in c][0]
    assert "--tpu-sync-return-after-d2h" in submit_overlap
    assert "--no-tpu-sync-return-after-d2h" not in submit_overlap


def _train_argv(commands: list[str]) -> list[str]:
    """train.py's argv in the one `ray job submit` the train role issues."""
    (submit,) = [command for command in commands if "ray job submit" in command]
    argv = shlex.split(submit)
    script = next(index for index, token in enumerate(argv) if token.endswith("/train.py"))
    return argv[script + 1 :]


def _flag(argv: list[str], flag: str) -> list[str]:
    """The values `flag` takes in `argv`, where it must appear exactly once."""
    assert argv.count(flag) == 1, f"{flag} appears {argv.count(flag)} times"
    start = argv.index(flag) + 1
    end = next((index for index in range(start, len(argv)) if argv[index].startswith("--")), len(argv))
    return argv[start:end]


def test_qwen3_06b_gsm8k_smoke_resolves_its_workload(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, rec = _load_launcher(monkeypatch)

    launcher.prepare(model_name="Qwen3-0.6B")
    assert "hf download Qwen/Qwen3-0.6B --local-dir /root/models/Qwen3-0.6B" in rec.commands
    assert "hf download --repo-type dataset zhuzilin/gsm8k --local-dir /root/datasets/gsm8k" in rec.commands

    # Each 2x2x1 rollout host serves 8 TP1 BF16 engines with a 4096-token context.
    rec.commands.clear()
    launcher.sglang(model_name="Qwen3-0.6B")
    (sglang_cmd,) = rec.commands
    for engine_flag in (
        "python3 -m sglang.launch_server --model-path /root/models/Qwen3-0.6B ",
        "--dtype bfloat16 ",
        "--context-length 4096 ",
        "--tp-size 1 ",
        "--max-running-requests 128 ",
    ):
        assert sglang_cmd.count(engine_flag) == 8, engine_flag
    for slot in range(8):
        assert f"SGLANG_TPU_SHARED_SLICE={slot},8,127.0.0.1:30108" in sglang_cmd
        assert f"--base-gpu-id {slot} " in sglang_cmd
        assert f"--port {30000 + 10 * slot} " in sglang_cmd
    for absent in ("--quantization", "--ep-size", "--disable-radix-cache"):
        assert absent not in sglang_cmd

    # The smoke trains twice on 8 prompts x 4 samples read in file order; train.py syncs the first update to
    # every engine before the second rollout.
    rec.commands.clear()
    launcher.train(model_name="Qwen3-0.6B", recipe="two_step", head_ip="10.0.0.1", rollout_hosts="10.0.1.1,10.0.1.2")
    argv = _train_argv(rec.commands)
    expected = {
        "--hf-checkpoint": ["/root/models/Qwen3-0.6B"],
        "--prompt-data": ["/root/datasets/gsm8k/train.parquet"],
        "--input-key": ["messages"],
        "--label-key": ["label"],
        "--apply-chat-template": [],
        "--apply-chat-template-kwargs": ['{"enable_thinking":false}'],
        "--no-rollout-shuffle": [],
        "--rm-type": ["math"],
        "--num-rollout": ["2"],
        "--rollout-batch-size": ["8"],
        "--n-samples-per-prompt": ["4"],
        "--global-batch-size": ["32"],
        "--rollout-max-prompt-len": ["512"],
        "--rollout-max-response-len": ["2048"],
        "--rollout-temperature": ["1"],
        "--rollout-external-engine-addrs": [
            f"http://{host}:{30000 + 10 * slot}" for host in ("10.0.1.1", "10.0.1.2") for slot in range(8)
        ],
        "--rollout-num-gpus": ["16"],
        "--rollout-num-gpus-per-engine": ["1"],
        "--update-weight-transfer-mode": ["custom"],
        "--custom-weight-transfer-protocol-path": ["tpu_weight_sync.integrations.miles.raiden.UpdateWeightTpuSync"],
        "--train-backend": ["torchtitan"],
        "--titan-model-name": ["qwen3"],
        "--titan-model-flavor": ["0.6B"],
        "--seq-length": ["4096"],
        "--max-tokens-per-gpu": ["4096"],
        "--actor-num-nodes": ["1"],
        "--actor-num-gpus-per-node": ["8"],
    }
    assert {flag: _flag(argv, flag) for flag in expected} == expected
    for absent in ("--rollout-shuffle", "--eval-interval", "--sglang-ep-size", "--fully-async", "--titan-fp8-recipe"):
        assert absent not in argv

    # bench runs the preset's full shapes; the eval recipes evaluate on the GSM8K test split.
    rec.commands.clear()
    launcher.train(model_name="Qwen3-0.6B", recipe="bench", head_ip="10.0.0.1", rollout_hosts="10.0.1.1")
    argv = _train_argv(rec.commands)
    shape_flags = ("--num-rollout", "--rollout-batch-size", "--n-samples-per-prompt", "--global-batch-size")
    assert [_flag(argv, flag) for flag in shape_flags] == [["4"], ["128"], ["16"], ["2048"]]

    rec.commands.clear()
    launcher.train(model_name="Qwen3-0.6B", recipe="full", head_ip="10.0.0.1", rollout_hosts="10.0.1.1")
    argv = _train_argv(rec.commands)
    assert _flag(argv, "--eval-prompt-data") == ["gsm8k", "/root/datasets/gsm8k/test.parquet"]
    assert _flag(argv, "--eval-max-response-len") == ["2048"]


@pytest.mark.parametrize(
    "model_name,max_prompt_len,eval_data",
    [
        ("Qwen3-4B", "1024", "aime-2024"),
        ("Qwen3.5-0.8B", "4096", "aime-2024-dapo"),
        ("Qwen3.5-35B-A3B", "12288", "aime-2024-dapo"),
    ],
)
def test_dapo_presets_keep_their_prompt_set(
    monkeypatch: pytest.MonkeyPatch, model_name: str, max_prompt_len: str, eval_data: str
) -> None:
    launcher, rec = _load_launcher(monkeypatch)
    launcher.train(model_name=model_name, recipe="epoch", head_ip="10.0.0.1", rollout_hosts="10.0.1.1")
    argv = _train_argv(rec.commands)
    assert _flag(argv, "--prompt-data") == ["/root/datasets/dapo-math-17k/dapo-math-17k.jsonl"]
    assert _flag(argv, "--input-key") == ["prompt"]
    assert _flag(argv, "--rollout-shuffle") == []
    assert _flag(argv, "--rollout-max-prompt-len") == [max_prompt_len]
    assert _flag(argv, "--eval-prompt-data") == ["aime", f"/root/datasets/{eval_data}/{eval_data}.jsonl"]
    assert "--no-rollout-shuffle" not in argv
    assert not any("gsm8k" in command for command in rec.commands)
