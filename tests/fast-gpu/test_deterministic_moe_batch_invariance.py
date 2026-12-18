"""A deterministic rollout engine must give a prompt the same logprobs whatever else is in its batch."""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=300, suite="stage-c-4-gpu-b200", num_gpus=1, labels=["sglang"], hardware=["blackwell"])

import os
import subprocess
import sys
from pathlib import Path

import pytest
from huggingface_hub import snapshot_download

_WORKER = Path(__file__).with_name("_deterministic_moe_batch_invariance_worker.py")


def test_bf16_moe_logprobs_do_not_depend_on_the_batch(tmp_path: Path) -> None:
    config_dir = tmp_path / "config"
    snapshot_download("Qwen/Qwen3-30B-A3B", allow_patterns=["config.json"], local_dir=config_dir)
    result = subprocess.run(
        [sys.executable, str(_WORKER), "--config-dir", str(config_dir), "--model-dir", str(tmp_path / "model")],
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        capture_output=True,
        text=True,
        timeout=900,
    )
    print(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout, result.stdout


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
