"""Heterogeneous disaggregated PD weight update over P2P (1T + 1P TP1 <-> 2D TP2, fully-async in_place)."""

import os

from tests.ci.ci_register import register_cuda_ci

from miles.utils.external_utils import command_utils

register_cuda_ci(
    est_time=400,
    suite="stage-c-4-gpu-h200",
    labels=["megatron", "weight-update"],
    hardware=["hopper", "blackwell"],
    num_gpus=4,
)

MODEL_NAME = "Qwen2.5-0.5B-Instruct"
MODEL_TYPE = "qwen2.5-0.5B"
ACTOR_NUM_GPUS = 1
ROLLOUT_NUM_GPUS = 3

# Heterogeneous PD layout on 3 rollout GPUs:
#   Prefill: 1 GPU  (TP1)
#   Decode:  2 GPUs (TP2)
SGLANG_CONFIG_YAML = """\
sglang:
  - name: default
    server_groups:
      - worker_type: prefill
        num_gpus: 1
        num_gpus_per_engine: 1
        overrides:
          disaggregation_transfer_backend: nixl
      - worker_type: decode
        num_gpus: 2
        num_gpus_per_engine: 2
        overrides:
          disaggregation_transfer_backend: nixl
          disaggregation_decode_enable_radix_cache: true
"""


def prepare():
    U = command_utils.default_config().create_backend()
    U.exec_command_cpu("mkdir -p /root/models /root/datasets")
    U.exec_command_cpu(f"hf download Qwen/{MODEL_NAME} --local-dir /root/models/{MODEL_NAME}")
    U.hf_download_dataset("zhuzilin/gsm8k")


def execute():
    U = command_utils.default_config().create_backend()
    config_arg = command_utils.encode_pseudo_file(SGLANG_CONFIG_YAML)

    ckpt_args = f"--hf-checkpoint /root/models/{MODEL_NAME}/ " f"--ref-load /root/models/{MODEL_NAME}/ "

    rollout_args = (
        "--prompt-data /root/datasets/gsm8k/train.parquet "
        "--input-key messages "
        "--label-key label "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--rm-type math "
        "--num-rollout 2 "
        "--rollout-batch-size 8 "
        "--n-samples-per-prompt 4 "
        "--rollout-max-response-len 512 "
        "--rollout-temperature 0.8 "
        "--global-batch-size 32 "
        "--balance-data "
    )

    perf_args = (
        "--tensor-model-parallel-size 1 "
        "--sequence-parallel "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        "--expert-model-parallel-size 1 "
        "--expert-tensor-parallel-size 1 "
        "--use-dynamic-batch-size "
        "--max-tokens-per-gpu 4096 "
    )

    grpo_args = (
        "--advantage-estimator grpo "
        "--use-kl-loss "
        "--kl-loss-coef 0.00 "
        "--kl-loss-type low_var_kl "
        "--entropy-coef 0.00 "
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

    # Re-enable --sglang-api-key and --sglang-enable-prefill-weight-versions once
    # sgl-project/sglang#59196 and radixark/sgl-router-for-miles#38 land in the CI image.
    sglang_args = (
        "--rollout-num-gpus-per-engine 1 "
        "--sglang-mem-fraction-static 0.65 "
        "--sglang-cuda-graph-max-bs-decode 32 "
        "--sglang-remote-instance-weight-loader-start-seed-via-transfer-engine "
        f"--sglang-config {config_arg} "
    )

    ci_args = "--ci-test "

    misc_args = (
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 "
        "--attention-backend flash "
        "--actor-num-nodes 1 "
        f"--actor-num-gpus-per-node {ACTOR_NUM_GPUS} "
        f"--rollout-num-gpus {ROLLOUT_NUM_GPUS} "
        "--fully-async "
        "--pause-generation-mode in_place "
        "--update-weight-transfer-mode p2p "
        "--megatron-to-hf-mode bridge "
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
        num_gpus_per_node=ACTOR_NUM_GPUS + ROLLOUT_NUM_GPUS,
        megatron_model_type=MODEL_TYPE,
        train_script="train_async.py",
        # CI hosts lack nvidia_peermem; use dmabuf. Never leak expandable_segments:True to SGLang P2P engines.
        extra_env_vars={"WITH_NVIDIA_PEERMEM": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"},
    )


if __name__ == "__main__":
    prepare()
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    execute()
