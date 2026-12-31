import os

from tests.ci.ci_register import register_cuda_ci

from miles.utils.external_utils import command_utils

# Two launches: the HF processor on the rollout side, then trie packing in token space. An upper bound, twice the
# one launch's 800 s, until CI measures it.
register_cuda_ci(
    est_time=1600, suite="stage-c-2-gpu-h200", labels=["fsdp", "multimodal"], hardware=["hopper"], num_gpus=2
)

ENABLE_EVAL = bool(int(os.environ.get("MILES_TEST_ENABLE_EVAL", "1")))
NUM_GPUS = 2

MODEL_NAME = "Qwen3-VL-4B-Instruct"
DATASET_NAME = "chenhegu/geo3k_imgurl"


def prepare():
    U = command_utils.default_config().create_backend()
    U.exec_command_cpu("mkdir -p /root/models /root/datasets")
    U.exec_command_cpu(f"hf download Qwen/{MODEL_NAME} --local-dir /root/models/{MODEL_NAME}")
    U.hf_download_dataset(DATASET_NAME)


def execute(*, token_space: bool = False, trie_packing: bool = False):
    """``token_space``: SGLang expands the images and every trainer rank rebuilds the same tensors from the shared
    image files (--multimodal-token-space-processing), instead of the HF processor on the rollout side.
    ``trie_packing``: each micro-batch is one trie row, a shared image stored and fed once (--trie-packing, which
    takes media in token space only)."""
    U = command_utils.default_config().create_backend()
    ckpt_args = f"--hf-checkpoint /root/models/{MODEL_NAME} "

    rollout_args = (
        "--prompt-data /root/datasets/geo3k_imgurl/train.parquet "
        "--input-key problem "
        "--label-key answer "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--rm-type math "
        "--num-rollout 2 "
        "--rollout-batch-size 8 "
        "--n-samples-per-prompt 8 "
        "--rollout-max-response-len 4096 "
        "--rollout-temperature 1 "
        "--global-batch-size 32 "
    )

    # multimodal keys required for vlm datasets
    multimodal_args = '--multimodal-keys \'{"image": "images"}\' '
    if token_space:
        multimodal_args += (
            f"--shared-media-dir /root/datasets/{DATASET_NAME.split('/')[-1]}/media "
            "--multimodal-token-space-processing "
            "--sglang-enable-token-space-processor "
        )
    if trie_packing:
        multimodal_args += "--trie-packing --use-dynamic-batch-size --max-tokens-per-gpu 16384 --qkv-format thd "

    eval_args = (
        f"{'--eval-interval 20 ' if ENABLE_EVAL else ''}"
        "--eval-prompt-data geo3k /root/datasets/geo3k_imgurl/test.parquet "
        "--n-samples-per-eval-prompt 1 "
        "--eval-max-response-len 4096 "
    )

    fsdp_args = "--train-backend fsdp " "--gradient-checkpointing " "--update-weight-buffer-size 536870912 "

    grpo_args = (
        "--advantage-estimator grpo "
        "--kl-loss-coef 0.00 "
        "--kl-loss-type low_var_kl "
        "--kl-coef 0.00 "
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

    sglang_args = (
        "--rollout-num-gpus-per-engine 1 "
        "--sglang-mem-fraction-static 0.6 "
        "--sglang-decode-log-interval 1000 "
        "--sglang-enable-metrics "
        "--sglang-attention-backend fa3 "
        "--attn-implementation flash_attention_3 "
    )

    ci_args = "--ci-test --no-enable-sample-ownership-checker "

    misc_args = "--actor-num-nodes 1 " f"--actor-num-gpus-per-node {NUM_GPUS} " "--colocate "

    train_args = (
        f"{ckpt_args} "
        f"{rollout_args} "
        f"{multimodal_args} "
        f"{optimizer_args} "
        f"{grpo_args} "
        f"{command_utils.get_default_wandb_args(__file__)} "
        f"{fsdp_args} "
        f"{eval_args} "
        f"{sglang_args} "
        f"{ci_args} "
        f"{misc_args} "
    )

    extra_env_vars = {
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    }

    U.execute_train(
        train_args=train_args,
        num_gpus_per_node=NUM_GPUS,
        megatron_model_type=None,
        extra_env_vars=extra_env_vars,
    )


if __name__ == "__main__":
    prepare()
    os.environ.pop("http_proxy", None)
    os.environ.pop("https_proxy", None)
    os.environ.pop("HTTP_PROXY", None)
    os.environ.pop("HTTPS_PROXY", None)
    execute()
    execute(token_space=True, trie_packing=True)
