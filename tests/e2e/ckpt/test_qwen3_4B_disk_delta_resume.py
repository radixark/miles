import json
import os
import subprocess

from tests.ci.ci_register import register_cuda_ci

from miles.utils.external_utils import command_utils

MODEL_NAME = "Qwen3-4B"
MODEL_TYPE = "qwen3-4B"
NUM_GPUS = 4
# Container-local: /root/models is a host directory shared by every runner on the host.
SAVE_DIR = f"/root/checkpoints/{MODEL_NAME}_disk_delta_resume"
DELTA_DIR = "/root/delta-resume-updates"
LOCAL_CHECKPOINT_DIR = "/root/delta-resume-local-ckpt"

register_cuda_ci(
    est_time=900,
    suite="stage-c-4-gpu-h200",
    labels=["ckpt", "weight-update"],
    hardware=["hopper", "blackwell"],
    num_gpus=4,
)


# The first run exits here: rollout 1 is trained and saved, and its weights have not been synced yet.
CRASH_ROLLOUT_ID = 1
_CRASH_FAULT_HOOKS = json.dumps(
    [
        {
            "request_id": "crash_before_sync",
            "hook_name": "orchestrator_step_end",
            "action": {"kind": "exit_process"},
            "rollout_id": CRASH_ROLLOUT_ID,
        }
    ]
)


def prepare():
    U = command_utils.default_config().create_backend()
    U.exec_command_cpu("mkdir -p /root/models /root/datasets")
    U.exec_command_cpu("hf download Qwen/Qwen3-4B --local-dir /root/models/Qwen3-4B")
    U.hf_download_dataset("zhuzilin/dapo-math-17k")
    U.convert_checkpoint(model_name=MODEL_NAME, megatron_model_type=MODEL_TYPE, num_gpus_per_node=NUM_GPUS)
    U.exec_command_cpu(f"rm -rf {SAVE_DIR} {DELTA_DIR} {LOCAL_CHECKPOINT_DIR}")


def execute(mode: str):
    U = command_utils.default_config().create_backend()
    ckpt_args = (
        f"--hf-checkpoint /root/models/{MODEL_NAME}/ "
        f"--ref-load /root/models/{MODEL_NAME}_torch_dist "
        f"--save {SAVE_DIR} "
        "--save-interval 1 "
        # a checkpoint of this model with its optimizer state is about 50 GB
        "--keep-recent-checkpoints 1 "
        "--keep-checkpoint-every 100 "
    )
    if mode == "resume":
        ckpt_args += f"--load {SAVE_DIR} "

    rollout_args = (
        "--prompt-data /root/datasets/dapo-math-17k/dapo-math-17k.jsonl "
        "--input-key prompt "
        "--label-key label "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--rm-type deepscaler "
        "--num-rollout 4 "
        "--rollout-batch-size 4 "
        "--n-samples-per-prompt 2 "
        "--rollout-max-response-len 100 "
        "--rollout-temperature 0.8 "
        "--global-batch-size 8 "
        "--balance-data "
    )

    perf_args = (
        "--tensor-model-parallel-size 2 "
        "--sequence-parallel "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--use-dynamic-batch-size "
        "--max-tokens-per-gpu 2048 "
    )

    grpo_args = (
        "--advantage-estimator grpo "
        "--kl-loss-coef 0.00 "
        "--kl-loss-type low_var_kl "
        # A gradient that does not depend on the reward: with these short answers every reward is 0, the weights
        # would never change, every delta would be empty and a stale local checkpoint would hold the right bytes.
        "--entropy-coef 0.01 "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
    )

    optimizer_args = (
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
    )

    sglang_args = (
        "--rollout-num-gpus-per-engine 1 " f"--rollout-num-gpus {NUM_GPUS // 2} " "--sglang-mem-fraction-static 0.8 "
    )

    ci_args = "--ci-test "
    if mode == "crash":
        ci_args += f"--ci-fault-hooks '{_CRASH_FAULT_HOOKS}' "

    # The resumed run keeps the rollout host's local checkpoint, which the crashed run left one sync behind the
    # checkpoint it resumes from: the replay check fails unless the new stream replaces it.
    misc_args = (
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 "
        "--attention-backend flash "
        "--actor-num-nodes 1 "
        f"--actor-num-gpus-per-node {NUM_GPUS // 2} "
        f"--update-weight-buffer-size {1 * 1024 ** 3} "
        "--update-weight-transfer-mode disk-delta "
        f"--update-weight-disk-dir {DELTA_DIR} "
        f"--update-weight-local-checkpoint-dir {LOCAL_CHECKPOINT_DIR} "
        "--check-weight-update-replay-dir /root/delta-resume-replay-check "
    )

    train_args = (
        f"{ckpt_args} "
        f"{rollout_args} "
        f"{optimizer_args} "
        f"{grpo_args} "
        f"{command_utils.get_default_wandb_args(__file__)} "
        f"{perf_args} "
        f"{sglang_args} "
        f"{ci_args} "
        f"{misc_args} "
    )

    U.execute_train(
        train_args=train_args,
        num_gpus_per_node=NUM_GPUS,
        megatron_model_type=MODEL_TYPE,
        train_script="train_async.py",
    )


if __name__ == "__main__":
    prepare()
    try:
        execute("crash")
    except subprocess.CalledProcessError:
        pass
    else:
        raise AssertionError("the first run was meant to exit at the fault hook")
    crash_checkpoint = f"{SAVE_DIR}/iter_{CRASH_ROLLOUT_ID:07d}"
    assert os.path.isdir(crash_checkpoint), f"the first run died before saving {crash_checkpoint}"
    execute("resume")
