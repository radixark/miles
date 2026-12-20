import os

from tests.ci.ci_register import register_cuda_ci
from tests.utils.gpu_delta import check_gpu_delta_performance

from miles.utils.external_utils import command_utils

register_cuda_ci(
    est_time=2400,
    suite="stage-c-8-gpu-b200",
    labels=["megatron", "model-scripts"],
    hardware=["blackwell"],
    num_gpus=8,
)

MODEL_ORG = "Qwen"
MODEL_NAME = "Qwen4-35B-A3B"
MODEL_TYPE = "qwen4-35B-A3B"
NVFP4_MODEL_NAME = f"{MODEL_NAME}-NVFP4-w4a16"
NUM_GPUS = 8
ACTOR_NUM_GPUS = 4
ROLLOUT_NUM_GPUS = 4
ROLLOUT_GPUS_PER_ENGINE = 2
RUN_ID = command_utils.create_run_id()

MODEL_DIR = "/root/models"
DATA_DIR = "/root/datasets"
MEGATRON_PATH = "/root/TransformerEngine:/root/Megatron-LM"

EXTRA_HIGH_PRECISION_LAYERS_HF = (".shared_expert.",)
EXTRA_HIGH_PRECISION_LAYERS_MEGATRON = (
    ".shared_experts.linear_fc1",
    ".shared_experts.linear_fc2",
)

NVFP4_ENV = {
    "OPEN_TRAINING_NVFP4_FAKE_QAT_FLAG": "1",
    "OPEN_TRAINING_INT4_FAKE_QAT_FLAG": "0",
    "SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16": "1",
    "SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION": "0",
    "SGLANG_MOE_NVFP4_DISPATCH": "0",
    "SGLANG_FLASHINFER_MOE_FUSED_FINALIZE": "0",
    "NVTE_NVFP4_DISABLE_2D_QUANTIZATION": "1",
    "NVTE_NVFP4_DISABLE_RHT": "1",
    "NVTE_NVFP4_DISABLE_STOCHASTIC_ROUNDING": "1",
    "NVTE_NVFP4_ROW_SCALED_ACTIVATION": "0",
    "NVTE_USE_FAST_MATH": "0",
    # Qwen4 starts from BF16 weights, so use E4M3 max 448 (USE_256=none/0) for full dynamic range.
    "NVTE_NVFP4_4OVER6": "weights",
    "NVTE_NVFP4_4OVER6_E4M3_USE_256": "none",
    "NVTE_NVFP4_4OVER6_ERR_MODE": "MSE",
    "NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH": "1",
    "FLASHINFER_NVFP4_4OVER6": "1",
    "FLASHINFER_NVFP4_4OVER6_E4M3_USE_256": "0",
    "FLASHINFER_NVFP4_4OVER6_ERR_MODE": "MSE",
    "FLASHINFER_NVFP4_4OVER6_ERR_USE_FAST_MATH": "1",
    "TRTLLM_DISABLE_FP4_QUANT_FAST_MATH": "1",
    "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH": "1",
}

# Stochastically round the host FP32 masters into the BF16 weights after each optimizer step.
BF16_SR_ENV = {
    "OPEN_TRAINING_BF16_STOCHASTIC_ROUNDING_FLAG": "1",
}

QWEN4_ENV = {
    "NVSHMEM_DISABLE_NCCL": "1",
    # Copy rank-local MoE slices into contiguous CPU buffers before H2D during weight loading.
    "SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D": "1",
    "SGLANG_DISABLE_MULTIMEM_AG": "1",
    "SGLANG_ENABLE_SPEC_V2": "1",
    "SGLANG_HEALTH_CHECK_TIMEOUT": "120",
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
}

# Fake QDQ supplies NVFP4 expert weights; TE runs BF16 forward and backward GEMMs.
TE_PRECISION_CONFIG = """
configs:
    bf16:
        transformer_engine_config_type: "TEQuantizationParams"
        training_recipe: {}
matchers:
    default_bf16:
        type: "glob"
        enabled: true
        pattern: "*"
        config: "bf16"
""".strip()


def _extra_high_precision_layers_hf_args() -> str:
    return "--extra-high-precision-layers-hf " + " ".join(EXTRA_HIGH_PRECISION_LAYERS_HF) + " "


def _extra_high_precision_layers_megatron_args() -> str:
    return "--extra-high-precision-layers-megatron " + " ".join(EXTRA_HIGH_PRECISION_LAYERS_MEGATRON) + " "


def prepare():
    U = command_utils.default_config().create_backend()
    U.exec_command_cpu(f"mkdir -p {MODEL_DIR} {DATA_DIR}")
    U.exec_command_cpu(f"hf download {MODEL_ORG}/{MODEL_NAME} --local-dir {MODEL_DIR}/{MODEL_NAME}")
    U.hf_download_dataset("zhuzilin/dapo-math-17k", data_dir=DATA_DIR)

    U.exec_command_gpu_once(
        f"python tools/convert_hf_to_nvfp4.py "
        f"--model-dir {MODEL_DIR}/{MODEL_NAME} "
        f"--save-dir {MODEL_DIR}/{NVFP4_MODEL_NAME} "
        f"{_extra_high_precision_layers_hf_args()}",
        f"{MODEL_DIR}/{NVFP4_MODEL_NAME}",
        # the quantizer reads the NVFP4 recipe from its env
        command_env_vars=NVFP4_ENV,
    )

    U.convert_checkpoint(
        model_name=MODEL_TYPE,
        megatron_model_type=MODEL_TYPE,
        num_gpus_per_node=ACTOR_NUM_GPUS,
        dir_dst=MODEL_DIR,
        hf_checkpoint=f"{MODEL_DIR}/{MODEL_NAME}",
        megatron_path=MEGATRON_PATH,
        extra_args="--tensor-model-parallel-size 2 --pipeline-model-parallel-size 1",
        command_env_vars={**NVFP4_ENV, "CONVERT_KEEP_PP1": "1", "CUDA_DEVICE_MAX_CONNECTIONS": "1"},
    )


def execute():
    U = command_utils.default_config().create_backend()
    os.environ.setdefault("RAY_TMPDIR", "/tmp/ray")  # backend-parity-exempt: ray start reads it
    te_precision_config_path = command_utils.encode_pseudo_file(TE_PRECISION_CONFIG)

    ckpt_args = (
        f"--hf-checkpoint {MODEL_DIR}/{NVFP4_MODEL_NAME}/ "
        f"--ref-load {MODEL_DIR}/{MODEL_TYPE}_torch_dist "
        f"--save /root/shared_data/{RUN_ID}/checkpoints --save-interval 2 "
        "--save-engine-weights-interval 2 "
        "--save-engine-weights-format gpu-delta "
        "--megatron-to-hf-mode raw "
        "--model-name qwen4_exp "
    )

    rollout_args = (
        f"--prompt-data {DATA_DIR}/dapo-math-17k/dapo-math-17k.jsonl "
        "--input-key prompt "
        "--label-key label "
        "--apply-chat-template "
        "--apply-chat-template-kwargs '{\"enable_thinking\":true}' "
        "--rollout-shuffle "
        "--balance-data "
        "--rm-type deterministic_random "
        # Three rollouts: v1 initial sync (no-op), v2 cold delta, v3 warm delta for the perf gate.
        "--num-rollout 3 "
        "--rollout-batch-size 4 "
        "--n-samples-per-prompt 4 "
        "--rollout-max-response-len 256 "
        "--rollout-temperature 1 "
        "--num-steps-per-rollout 1 "
        "--global-batch-size 16 "
        "--use-dynamic-global-batch-size "
    )

    perf_args = (
        "--tensor-model-parallel-size 1 "
        "--sequence-parallel "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        f"--expert-model-parallel-size {ACTOR_NUM_GPUS} "
        "--expert-tensor-parallel-size 1 "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--use-dynamic-batch-size "
        "--max-tokens-per-gpu 8192 "
        "--log-probs-chunk-size 16384 "
    )

    grpo_args = (
        "--advantage-estimator grpo "
        "--use-kl-loss "
        "--kl-loss-coef 0.0 "
        "--kl-loss-type low_var_kl "
        "--entropy-coef 0.0 "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
    )

    optimizer_args = (
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.0 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
        "--chunked-optimizer-state-offload "
        "--optimizer-state-offload-chunk-size-mb 256 "
        "--optimizer-state-offload-fraction 1.0 "
    )

    sglang_args = (
        "--sglang-mem-fraction-static 0.7 "
        f"--rollout-num-gpus-per-engine {ROLLOUT_GPUS_PER_ENGINE} "
        "--sglang-dtype bfloat16 "
        "--sglang-quantization modelopt_fp4 "
        "--sglang-moe-runner-backend flashinfer_cutedsl "
        "--sglang-moe-a2a-backend none "
        # Each engine shards attention, routed experts, and BF16 shared experts across TP2.
        "--sglang-ep-size 1 "
        "--sglang-attn-dp-size 1 "
        f"--sglang-moe-dense-tp-size {ROLLOUT_GPUS_PER_ENGINE} "
        "--sglang-enable-fp32-lm-head "
        "--sglang-linear-attn-prefill-backend flashinfer "
        "--sglang-bf16-gemm-backend cutedsl "
        "--sglang-disable-flashinfer-autotune "
        "--sglang-disable-shared-experts-fusion "
        "--sglang-max-running-requests 16 "
        f"--sglang-chunked-prefill-size {2048 * ROLLOUT_GPUS_PER_ENGINE} "
        "--sglang-mamba-radix-cache-strategy extra_buffer "
        # Frozen, unquantized bundled MTP drafter (EAGLE): Qwen4ExpForCausalLMMTP drops
        # serialized modelopt_fp4 automatically so the bundled BF16 MTP layer stays unquantized.
        "--sglang-speculative-algorithm EAGLE "
        "--sglang-speculative-num-steps 3 "
        "--sglang-speculative-eagle-topk 1 "
        "--sglang-speculative-num-draft-tokens 4 "
        "--sglang-speculative-draft-load-format auto "
        "--sglang-speculative-moe-runner-backend triton "
        "--sglang-speculative-moe-a2a-backend none "
        # Prefetch checkpoint shards once into shared OS page cache across ranks.
        "--sglang-weight-loader-prefetch-checkpoints "
        "--sglang-weight-loader-prefetch-num-threads 4 "
        "--sglang-watchdog-timeout 3600 "
        "--router-health-success-threshold 1 "
        "--router-health-check-interval-secs 15 "
        "--router-health-failure-threshold 40 "
    )

    ci_args = "--ci-test --ci-disable-logprobs-checker --ci-disable-weight-update-checker "

    mixed_precision_args = (
        "--transformer-impl transformer_engine "
        "--bf16 "
        f"{_extra_high_precision_layers_hf_args()}"
        f"{_extra_high_precision_layers_megatron_args()}"
        f"--te-precision-config-file {te_precision_config_path} "
    )

    misc_args = (
        "--qkv-format thd "
        "--linear-attention-backend flashqla "
        "--custom-model-provider-path "
        "miles_plugins.models.qwen3_8_next.model_provider.get_qwen3_8_next_model_provider "
        "--use-rollout-routing-replay "
        "--use-miles-router "
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 "
        "--moe-router-use-torch-mm "
        "--update-weight-transfer-mode custom "
        "--custom-weight-transfer-protocol-path miles_gpu_delta.trainer.protocol.UpdateWeightFromGpuDelta "
        f"--update-weight-disk-dir /root/delta-updates/{RUN_ID}/gpu_delta "
        "--custom-update-weight-post-write-path tests.utils.gpu_delta.assert_gpu_delta_weights_changed "
        f"--update-weight-buffer-size {2 * 1024 ** 3} "
        "--actor-num-nodes 1 "
        f"--actor-num-gpus-per-node {ACTOR_NUM_GPUS} "
        f"--num-gpus-per-node {NUM_GPUS} "
        f"--rollout-num-gpus {ROLLOUT_NUM_GPUS} "
        "--moe-enable-deepep "
        "--moe-token-dispatcher-type flex "
        "--rollout-health-check-interval 300 "
        "--distributed-timeout-minutes 60 "
        "--rollout-health-check-timeout 300 "
        # Event logging requests weight checksums that SGLang does not support for NVFP4.
        f"--save-debug-rollout-data /root/shared_data/{RUN_ID}/dump_details/rollout_data/{{rollout_id}}.pt "
        f"--save-debug-train-data /root/shared_data/{RUN_ID}/dump_details/train_data/{{rollout_id}}_{{rank}}.pt "
        f"--save-debug-trajectory-data /root/shared_data/{RUN_ID}/dump_details/trajectory/{{rollout_id}}.jsonl "
    )

    train_args = (
        f"{ckpt_args} "
        f"{rollout_args} "
        f"{optimizer_args} "
        f"{grpo_args} "
        f"{command_utils.get_default_wandb_args(__file__, run_id=RUN_ID)} "
        f"{perf_args} "
        f"{sglang_args} "
        f"{ci_args} "
        f"{mixed_precision_args} "
        f"{misc_args} "
    )

    extra_env_vars = {
        **NVFP4_ENV,
        **BF16_SR_ENV,
        **QWEN4_ENV,
        "SGLANG_NVFP4_CKPT_FP8_GEMM_IN_ATTN": "0",
        "SGLANG_FLASHINFER_WORKSPACE_SIZE": "805306368",
    }
    for cache_var in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE"):
        cache_dir = os.environ.get(cache_var)
        if cache_dir:
            extra_env_vars[cache_var] = cache_dir

    U.execute_train(
        train_args=train_args,
        num_gpus_per_node=NUM_GPUS,
        megatron_model_type=MODEL_TYPE,
        megatron_path=MEGATRON_PATH,
        extra_env_vars=extra_env_vars,
    )
    check_gpu_delta_performance(
        U,
        f"/root/delta-updates/{RUN_ID}/gpu_delta",
        max_prepare_s=1.0,
        max_pause_s=0.1,
        max_apply_and_resume_s=0.15,
        max_encoding_stage_wall_s=1.0,
        checkpoint_dir=f"/root/shared_data/{RUN_ID}/checkpoints",
    )


if __name__ == "__main__":
    prepare()
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    execute()
