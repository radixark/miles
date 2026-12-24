"""--async-save on the FSDP and torchtitan backends: every step saved in the background is published, and a resume
from the last one continues at the next rollout."""

import os
from pathlib import Path

from tests.ci.ci_register import register_cuda_ci
from tests.e2e.torchtitan import _common as titan

from miles.utils.external_utils import command_utils

register_cuda_ci(
    est_time=1000,
    suite="stage-c-2-gpu-h200",
    labels=["ckpt", "fsdp", "torchtitan"],
    hardware=["hopper"],
    num_gpus=2,
)

NUM_GPUS = 2
NUM_SAVED_ROLLOUTS = 3
# container-local: /root/models is a host directory shared by every runner on the host
SAVE_ROOT = "/root/checkpoints/Qwen3-0.6B_async_save"

# one optimizer step per rollout (rollout batch 8 x 4 samples = global batch 32), so step N follows rollout N - 1
CASE = titan.CaseConfig(
    model_repo="Qwen/Qwen3-0.6B",
    titan_model_name="qwen3",
    titan_model_flavor="0.6B",
    num_gpus=NUM_GPUS,
    seq_len=2048,
    max_response_len=1024,
)


def _fsdp_step_file(save_dir: str, step: int) -> Path:
    # written by the publish after the background DCP writes finish
    return Path(save_dir) / f"iter_{step:07d}" / "meta.json"


def _torchtitan_step_file(save_dir: str, step: int) -> Path:
    # DCP writes .metadata last
    return Path(save_dir) / "torchtitan" / "actor" / "checkpoint" / f"step-{step}" / ".metadata"


def _fsdp_train_args(save_dir: str, *, num_rollout: int, resume: bool) -> str:
    # the torchtitan case's rollout and optimizer flags, with the FSDP backend instead of torchtitan's
    shared, marker, _ = titan.build_train_args(CASE, wandb_file=__file__).partition("--train-backend torchtitan")
    assert marker, "the torchtitan case no longer starts its backend flags with --train-backend torchtitan"
    return (
        f"{shared} --ci-test --ci-disable-kl-checker --no-enable-sample-ownership-checker "
        f"--hf-checkpoint {CASE.model_dir} --actor-num-nodes 1 --actor-num-gpus-per-node {NUM_GPUS} --colocate "
        "--train-backend fsdp --use-dynamic-batch-size --max-tokens-per-gpu 16384 "
        f"{_save_args(save_dir, num_rollout=num_rollout, resume=resume)}"
    )


def _save_args(save_dir: str, *, num_rollout: int, resume: bool) -> str:
    args = f"--save {save_dir} --save-interval 1 --async-save --num-rollout {num_rollout} "
    return args + (f"--load {save_dir} " if resume else "")


def _run(backend: str, save_dir: str, *, num_rollout: int, resume: bool) -> None:
    U = command_utils.default_config().create_backend()
    if backend == "fsdp":
        U.execute_train(
            train_args=_fsdp_train_args(save_dir, num_rollout=num_rollout, resume=resume),
            num_gpus_per_node=NUM_GPUS,
            megatron_model_type=None,
        )
        return
    case = titan.CaseConfig(
        **{**vars(CASE), "extra_args": _save_args(save_dir, num_rollout=num_rollout, resume=resume)}
    )
    titan.execute(case, wandb_file=__file__)


def _check_backend(backend: str, step_file) -> None:
    save_dir = f"{SAVE_ROOT}/{backend}"
    command_utils.default_config().create_backend().exec_command_cpu(f"rm -rf {save_dir}")

    _run(backend, save_dir, num_rollout=NUM_SAVED_ROLLOUTS, resume=False)
    saved = range(1, NUM_SAVED_ROLLOUTS + 1)
    missing = [step for step in saved if not step_file(save_dir, step).is_file()]
    assert not missing, f"{backend}: async saves never published for steps {missing}"
    written_at = {step: step_file(save_dir, step).stat().st_mtime_ns for step in saved}

    _run(backend, save_dir, num_rollout=NUM_SAVED_ROLLOUTS + 1, resume=True)
    # a resume that started over would rewrite the saved steps
    rewritten = [step for step in saved if step_file(save_dir, step).stat().st_mtime_ns != written_at[step]]
    assert not rewritten, f"{backend}: the resume rewrote steps {rewritten} instead of continuing after them"
    assert step_file(save_dir, NUM_SAVED_ROLLOUTS + 1).is_file(), f"{backend}: the resumed rollout was not saved"


if __name__ == "__main__":
    titan.prepare(CASE)
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    _check_backend("fsdp", _fsdp_step_file)
    _check_backend("torchtitan", _torchtitan_step_file)
