"""Unit tests for scripts/tpu/run_multislice_tpu_sync.py."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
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


_AGENT_KWARGS = dict(
    model_name="Qwen3.5-0.8B",
    recipe="two_step",
    head_ip="10.0.0.1",
    rollout_hosts="10.0.1.1",
    custom_agent_function_path="my_agent.run",
    agent_prompt_data="/root/datasets/agent/messages.jsonl",
    use_session_server="v1",
    tito_model="qwen35",
    extra_args="--custom-rm-path my_agent.reward",
)
_MATH_ONLY_FLAGS = ("--label-key", "--apply-chat-template ", "--rm-type", "--reward-key", "--rollout-max-prompt-len")
_AGENT_ONLY_FLAGS = ("--custom-agent-function-path", "--use-session-server", "--tito-model", "--max-seq-len")


def _train_submit(launcher, rec, **kwargs) -> str:
    rec.commands.clear()
    launcher.train(**kwargs)
    (submit,) = [c for c in rec.commands if "ray job submit" in c]
    return submit


def test_agent_run_train_command(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, rec = _load_launcher(monkeypatch)

    submit = _train_submit(
        launcher,
        rec,
        **{**_AGENT_KWARGS, "extra_args": "--custom-rm-path my_agent.reward --custom-agent-function-mode inline"},
        extra_env_vars='{"MY_AGENT_ENDPOINT": "http://10.0.2.1:8000"}',
    )
    assert "--prompt-data /root/datasets/agent/messages.jsonl --input-key messages " in submit
    assert "--custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate " in submit
    assert "--custom-agent-function-path my_agent.run --use-session-server v1 --tito-model qwen35 " in submit
    # seq_len 8192 less the preset's 4096-token response
    assert "--rollout-max-response-len 4096 --max-seq-len 4096 " in submit
    for flag in _MATH_ONLY_FLAGS:
        assert flag not in submit
    assert "dapo-math-17k.jsonl" not in submit.split("ray job submit")[1]
    assert "--eval-interval" not in submit
    # the trainer and weight-sync halves are the math run's
    assert "--seq-length 8192" in submit
    assert "--update-weight-transfer-mode custom" in submit
    assert (
        "--custom-weight-transfer-protocol-path tpu_weight_sync.integrations.miles.raiden.UpdateWeightTpuSync"
        in submit
    )
    # --extra-args follows every flag the launcher writes, so its train.py flags win
    extra_args = "--custom-rm-path my_agent.reward --custom-agent-function-mode inline"
    assert submit.index("--tito-model") < submit.index("--num-gpus-per-node 8") < submit.index(extra_args)
    # --extra-env-vars reaches the job the agent runs in
    assert '"MY_AGENT_ENDPOINT": "http://10.0.2.1:8000"' in submit


def test_agent_max_seq_len_follows_the_response_length(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, rec = _load_launcher(monkeypatch)

    def agent_submit(extra_args: str) -> str:
        return _train_submit(launcher, rec, **{**_AGENT_KWARGS, "extra_args": f"--custom-rm-path r {extra_args}"})

    # A longer response in --extra-args lowers the default budget so prompt + response stay in the 8192 context.
    for override in ("--rollout-max-response-len 6144", "--rollout-max-response-len=6144"):
        submit = agent_submit(override)
        assert "--rollout-max-response-len 4096 --max-seq-len 2048 " in submit
        assert submit.index("--max-seq-len 2048") < submit.index(override)
    # An explicit budget is kept as given; the launcher writes none of its own.
    submit = agent_submit("--rollout-max-response-len 6144 --max-seq-len 8192")
    assert submit.count("--max-seq-len") == 1
    assert "--max-seq-len 8192" in submit
    # A response that fills the context leaves no prompt: refused before anything runs.
    rec.commands.clear()
    with pytest.raises(
        ValueError, match="--rollout-max-response-len 8192 leaves no room for a prompt in the 8192-token"
    ):
        launcher.ScriptArgs(**{**_AGENT_KWARGS, "extra_args": "--custom-rm-path r --rollout-max-response-len 8192"})
    assert not rec.commands

    # The math run's prompt budget does not move: the dataset's prompts are bounded on their own.
    submit = _train_submit(
        launcher,
        rec,
        model_name="Qwen3.5-0.8B",
        recipe="two_step",
        head_ip="10.0.0.1",
        rollout_hosts="10.0.1.1",
        extra_args="--rollout-max-response-len 6144",
    )
    assert "--rollout-max-response-len 4096 --rollout-max-prompt-len 4096 " in submit
    assert "--max-seq-len" not in submit


_MATH_DATASET_STEPS = ("dapo-math-17k", "aime-2024", "tools/add_dapo_answer_instruction.py")


def test_agent_run_prepares_the_checkpoint_only(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, rec = _load_launcher(monkeypatch)

    # `prepare` and `train` (which prepares first) fetch the checkpoint; the prompts come from --agent-prompt-data.
    for role in (launcher.prepare, launcher.train):
        rec.commands.clear()
        role(**_AGENT_KWARGS)
        assert "hf download Qwen/Qwen3.5-0.8B --local-dir /root/models/Qwen3.5-0.8B" in rec.commands
        setup = [c for c in rec.commands if "ray " not in c]
        for step in _MATH_DATASET_STEPS:
            assert not [c for c in setup if step in c], (step, setup)

    # The math run of the same model still downloads both sets and derives the DAPO eval set.
    rec.commands.clear()
    launcher.prepare(model_name="Qwen3.5-0.8B")
    assert rec.commands == [
        "mkdir -p /root/models /root/datasets",
        "hf download Qwen/Qwen3.5-0.8B --local-dir /root/models/Qwen3.5-0.8B",
        "hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/datasets/dapo-math-17k",
        "hf download --repo-type dataset zhuzilin/aime-2024 --local-dir /root/datasets/aime-2024",
        "[ -f /root/datasets/aime-2024-dapo/aime-2024-dapo.jsonl ] || python3 tools/add_dapo_answer_instruction.py "
        "--src /root/datasets/aime-2024/aime-2024.jsonl --dst /root/datasets/aime-2024-dapo/aime-2024-dapo.jsonl",
    ]


def test_math_run_has_no_agent_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, rec = _load_launcher(monkeypatch)

    submit = _train_submit(
        launcher, rec, model_name="Qwen3.5-0.8B", recipe="two_step", head_ip="10.0.0.1", rollout_hosts="10.0.1.1"
    )
    for flag in (*_AGENT_ONLY_FLAGS, "--custom-generate-function-path"):
        assert flag not in submit
    assert (
        "--prompt-data /root/datasets/dapo-math-17k/dapo-math-17k.jsonl --input-key prompt --label-key label "
        "--apply-chat-template --apply-chat-template-kwargs '{\"enable_thinking\":false}' --rollout-shuffle "
        "--rm-type dapo --reward-key score --eval-reward-key acc --num-rollout 2 "
    ) in submit
    assert "--rollout-max-response-len 4096 --rollout-max-prompt-len 4096 --rollout-temperature 1 " in submit

    rec.commands.clear()
    launcher.sglang(model_name="Qwen3.5-0.8B")
    assert "-parser" not in rec.commands[0]


def test_math_run_does_not_import_the_tito_tokenizer() -> None:
    # The TITO registry loads sglang and torch; only --tito-model may pull them into the launcher's process.
    probe = (
        "import sys; from scripts.tpu import run_multislice_tpu_sync as launcher; "
        "launcher.ScriptArgs({kwargs}); "
        "print('miles.utils.chat_template_utils.tito_tokenizer' in sys.modules)"
    )
    for kwargs, loaded in (("", "False"), ("tito_model='qwen35'", "True")):
        proc = subprocess.run(
            [sys.executable, "-c", probe.format(kwargs=kwargs)], cwd=REPO_ROOT, capture_output=True, text=True
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip().splitlines()[-1] == loaded


def test_sglang_serves_the_parsers_bound_to_tito_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from miles.utils.chat_template_utils import resolve_reasoning_and_tool_call_parser

    launcher, rec = _load_launcher(monkeypatch)
    reasoning_parser, tool_call_parser = resolve_reasoning_and_tool_call_parser("qwen35")
    bound = f"--reasoning-parser {reasoning_parser} --tool-call-parser {tool_call_parser} "

    # The flags of the train role are accepted as they are; four TP2 engines keep their device offsets.
    launcher.sglang(**_AGENT_KWARGS, disable_radix_cache=False)
    cmd = rec.commands[0]
    assert cmd.count(bound) == 4
    assert "--disable-radix-cache" not in cmd
    for offset in (0, 2, 4, 6):
        assert f"SGLANG_TPU_SHARED_SLICE={offset},8,127.0.0.1:30108" in cmd
        assert f"--base-gpu-id {offset} " in cmd

    # --tito-model alone is enough for this role; a parser --sglang-extra-args names is not repeated.
    rec.commands.clear()
    launcher.sglang(
        model_name="Qwen3-4B", tp_size=8, tito_model="qwen3", sglang_extra_args="--tool-call-parser=qwen --foo"
    )
    cmd = rec.commands[0]
    assert "--reasoning-parser qwen3 --tool-call-parser=qwen --foo --host" in cmd
    assert cmd.count("--tool-call-parser") == 1

    # A family that binds no parser adds none.
    rec.commands.clear()
    launcher.sglang(model_name="Qwen3-4B", tp_size=8, tito_model="default")
    assert "-parser" not in rec.commands[0]

    rec.commands.clear()
    with pytest.raises(ValueError, match="tool-call-parser='qwen' disagrees .* tito_model='qwen35': 'qwen3_coder'"):
        launcher.sglang(model_name="Qwen3.5-0.8B", tito_model="qwen35", sglang_extra_args="--tool-call-parser qwen")
    with pytest.raises(ValueError, match="reasoning-parser='glm45' disagrees"):
        launcher.sglang(model_name="Qwen3.5-0.8B", tito_model="qwen35", sglang_extra_args="--reasoning-parser glm45")
    assert not rec.commands


def test_agent_validation_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher, rec = _load_launcher(monkeypatch)

    def without(*names: str) -> dict:
        return {key: value for key, value in _AGENT_KWARGS.items() if key not in names}

    with pytest.raises(ValueError, match="--custom-agent-function-path requires --use-session-server$"):
        launcher.ScriptArgs(**without("use_session_server"))
    with pytest.raises(ValueError, match="--custom-agent-function-path requires --agent-prompt-data, --tito-model$"):
        launcher.ScriptArgs(**without("agent_prompt_data", "tito_model"))
    with pytest.raises(ValueError, match="^--use-session-server requires --custom-agent-function-path$"):
        launcher.ScriptArgs(use_session_server="v2")
    with pytest.raises(ValueError, match="^--agent-prompt-data, --use-session-server requires"):
        launcher.ScriptArgs(**without("custom_agent_function_path"))
    with pytest.raises(ValueError, match="needs a reward: --custom-rm-path or --rm-type in --extra-args"):
        launcher.ScriptArgs(**{**_AGENT_KWARGS, "extra_args": "--num-rollout 3"})
    # Either reward flag, in the space or the equals form, as RewardModelConfig reads them.
    for reward in (
        "--rm-type dapo",
        "--rm-type=dapo",
        "--custom-rm-path my_agent.reward",
        "--custom-rm-path=my_agent.reward",
    ):
        launcher.ScriptArgs(**{**_AGENT_KWARGS, "extra_args": f"--num-rollout 3 {reward} --rollout-shuffle"})
    # A reward flag without a value is refused at launch, as argparse would refuse it in the job.
    for bare in (
        "--custom-rm-path",
        "--rm-type",
        "--custom-rm-path=",
        "--custom-rm-path --num-rollout 3",
        "--rm-type ''",
    ):
        flag = bare.split("=")[0].split()[0]
        with pytest.raises(ValueError, match=f"^--extra-args {flag} needs a value: `{flag} V` or `{flag}=V`$"):
            launcher.ScriptArgs(**{**_AGENT_KWARGS, "extra_args": bare})
    with pytest.raises(ValueError, match="--tito-model 'qwen35-typo': expected one of"):
        launcher.ScriptArgs(tito_model="qwen35-typo")
    with pytest.raises(ValueError, match="--use-session-server 'v3': expected v1 or v2"):
        launcher.ScriptArgs(**{**_AGENT_KWARGS, "use_session_server": "v3"})
    for recipe in ("full", "epoch"):
        with pytest.raises(ValueError, match=f"--recipe {recipe} evaluates on a single-turn math set"):
            launcher.ScriptArgs(**{**_AGENT_KWARGS, "recipe": recipe})
    # --tito-model alone configures engines; the train role would submit a math run and drop it.
    with pytest.raises(ValueError, match="train: --tito-model requires --custom-agent-function-path"):
        launcher.train(model_name="Qwen3.5-0.8B", head_ip="10.0.0.1", rollout_hosts="10.0.1.1", tito_model="qwen35")
    assert not rec.commands
