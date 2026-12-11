"""CPU unit tests for --rollout-external-engine-discovery-timeout forwarding and validation."""

from __future__ import annotations

import sys
from typing import Any

import pytest
import torch
from tests.fast.ray.rollout.conftest import make_args

from miles.ray.rollout import external_engine_provider as external_engine_provider_module
from miles.ray.rollout.external_engine_provider import StaticInferenceEngineWorkerProvider
from miles.utils.arguments import parse_args_and_get_parser


async def test_external_engine_discovery_timeout_launch_arg_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_timeouts: list[float] = []

    async def _fetch(url: str, *, api_key: str | None, timeout_seconds: float) -> dict[str, Any]:
        seen_timeouts.append(timeout_seconds)
        return dict(internal_states=[dict(world_size=2)], disaggregation_mode="null", pp_size=1)

    monkeypatch.setattr(external_engine_provider_module, "_fetch_server_info_with_retry", _fetch)
    args = make_args(
        rollout_external=True,
        rollout_external_engine_addrs=["host1:8000"],
        rollout_num_gpus=2,
        rollout_num_gpus_per_engine=2,
        rollout_external_engine_discovery_timeout=1800.0,
    )
    provider = StaticInferenceEngineWorkerProvider(args=args)
    await provider.init()
    assert seen_timeouts == [1800.0]


def test_external_engine_discovery_timeout_validated_at_startup(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers import Qwen3Config

    Qwen3Config(num_hidden_layers=1).save_pretrained(tmp_path)
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    monkeypatch.setenv("MILES_TPU_SHARED_SLICE", "0,8,localhost:29600")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test",
            "--train-backend",
            "torchtitan",
            "--hf-checkpoint",
            str(tmp_path),
            "--update-weight-transfer-mode",
            "ici",
            "--rollout-external-engine-discovery-timeout",
            "0",
            "--actor-num-gpus-per-node",
            "4",
            "--rollout-num-gpus",
            "4",
            "--rollout-num-gpus-per-engine",
            "4",
            "--rollout-batch-size",
            "2",
            "--num-rollout",
            "1",
            "--micro-batch-size",
            "1",
            "--rollout-max-response-len",
            "1024",
        ],
    )
    with pytest.raises(AssertionError, match="--rollout-external-engine-discovery-timeout"):
        parse_args_and_get_parser()
