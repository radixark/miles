import sys
from argparse import ArgumentParser

import pytest
import torch

from miles.utils.arguments import parse_args_and_get_parser


@pytest.mark.parametrize(
    ("flags", "skip"),
    [([], False), (["--skip-actor-forward-only", "--use-tis"], True), (["--no-skip-actor-forward-only"], False)],
)
def test_torchtitan_returns_its_parser_after_validation(monkeypatch: pytest.MonkeyPatch, flags, skip) -> None:
    """Parser capture must preserve TorchTitan startup and expose backend options."""
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "snapshot-test",
            "--train-backend",
            "torchtitan",
            "--rollout-batch-size",
            "2",
            "--global-batch-size",
            "2",
            "--num-rollout",
            "1",
            "--actor-num-gpus-per-node",
            "1",
            "--micro-batch-size",
            "1",
            "--rollout-max-response-len",
            "1024",
            *flags,
        ],
    )
    args, parser = parse_args_and_get_parser()

    assert args.train_backend == "torchtitan"
    assert args.skip_actor_forward_only is skip
    assert isinstance(parser, ArgumentParser)
    assert parser.parse_args(sys.argv[1:] + ["--titan-model-flavor", "8B"]).titan_model_flavor == "8B"


@pytest.mark.parametrize(
    ("extra_flags", "match"),
    [
        (["--fully-async"], "requires --update-weight-transfer-mode=tpu-sync"),
        (["--update-weight-transfer-mode", "tpu-sync"], "requires --fully-async"),
    ],
)
def test_tpu_sync_return_after_d2h_validation(monkeypatch: pytest.MonkeyPatch, extra_flags, match: str) -> None:
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "snapshot-test",
            "--train-backend",
            "torchtitan",
            "--rollout-batch-size",
            "2",
            "--global-batch-size",
            "2",
            "--num-rollout",
            "1",
            "--actor-num-gpus-per-node",
            "1",
            "--micro-batch-size",
            "1",
            "--rollout-max-response-len",
            "1024",
            "--tpu-sync-return-after-d2h",
            *extra_flags,
        ],
    )
    with pytest.raises(AssertionError, match=match):
        parse_args_and_get_parser()


def test_tpu_sync_return_after_d2h_accepts_fully_async_rollout_function_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "snapshot-test",
            "--train-backend",
            "torchtitan",
            "--rollout-batch-size",
            "2",
            "--global-batch-size",
            "2",
            "--num-rollout",
            "1",
            "--actor-num-gpus-per-node",
            "1",
            "--micro-batch-size",
            "1",
            "--rollout-max-response-len",
            "1024",
            "--update-weight-transfer-mode",
            "tpu-sync",
            "--tpu-sync-return-after-d2h",
            "--rollout-function-path",
            "miles.rollout.fully_async_rollout.FullyAsyncRolloutFn",
        ],
    )
    args, _ = parse_args_and_get_parser()
    assert args.fully_async is True
    assert args.tpu_sync_return_after_d2h is True
