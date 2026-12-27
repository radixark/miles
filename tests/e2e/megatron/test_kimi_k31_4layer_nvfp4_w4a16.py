import json
import os
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
from tests.ci.ci_register import register_cuda_ci
from tests.utils.gpu_delta import check_gpu_delta_performance

from miles.utils.external_utils import command_utils

register_cuda_ci(
    est_time=1600, suite="stage-c-8-gpu-b200", labels=["megatron", "model-scripts"], hardware=["blackwell"], num_gpus=8
)

MODEL_ORG = "RadixArk"
MODEL_NAME = "Kimi-K3.1-4layer-64experts"
MODEL_TYPE = "kimi-k31-4layer-64experts"
BF16_MODEL_NAME = f"{MODEL_NAME}-bf16"
NVFP4_MODEL_NAME = f"{MODEL_NAME}-NVFP4-w4a16"
DFLASH_ORG = "RadixArk"
DFLASH_MODEL_NAME = "Kimi-K3.1-Dflash2-Preview"
DFLASH_4LAYER_MODEL_NAME = f"{DFLASH_MODEL_NAME}-4layer"
DFLASH_TARGET_LAYER_IDS = [0, 1, 2, 3]
NUM_GPUS = 8
ACTOR_NUM_GPUS = 4
ROLLOUT_NUM_GPUS = 4
ROLLOUT_GPUS_PER_ENGINE = 2
RUN_ID = command_utils.create_run_id()

MODEL_DIR = "/root/models"
DATA_DIR = "/root/datasets"
MEGATRON_PATH = "/root/TransformerEngine:/root/Megatron-LM"

EXTRA_HIGH_PRECISION_LAYERS_HF = (".shared_experts.",)
EXTRA_HIGH_PRECISION_LAYERS_MEGATRON = (
    ".shared_experts.linear_fc1",
    ".shared_experts.linear_fc2",
)

NVFP4_ENV = {
    "OPEN_TRAINING_NVFP4_FAKE_QAT_FLAG": "1",
    "SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16": "1",
    "SGLANG_FLASHINFER_MOE_FUSED_FINALIZE": "0",
    "NVTE_NVFP4_DISABLE_2D_QUANTIZATION": "1",
    "NVTE_NVFP4_DISABLE_RHT": "1",
    "NVTE_NVFP4_DISABLE_STOCHASTIC_ROUNDING": "1",
    "NVTE_USE_FAST_MATH": "0",
    "NVTE_NVFP4_4OVER6": "weights",
    "NVTE_NVFP4_4OVER6_E4M3_USE_256": "weights",
    "NVTE_NVFP4_4OVER6_ERR_MODE": "MSE",
    "NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH": "1",
}

# Stochastically round the host FP32 masters into the BF16 weights after each optimizer step.
BF16_SR_ENV = {
    "OPEN_TRAINING_BF16_STOCHASTIC_ROUNDING_FLAG": "1",
}

KIMI_K31_ENV = {
    "SGLANG_JIT_ROUTE_RADIX": "1",
    # Online weight updates require disabling K3's TP-sharded MoE front copy.
    "SGLANG_K3_SHARDED_MOE": "0",
    "NVSHMEM_DISABLE_NCCL": "1",
    # Copy rank-local MoE slices into contiguous CPU buffers before H2D during weight loading.
    "SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D": "1",
    # Rollout DSA and tie-break contract: keep short prefills on absorbed flashmla_kv and enforce
    # exact smallest-logical-index tie-breaking across both prefill (topk_transform_ragged_v2) and
    # DCP decode/verify (DcpTopKMerge / topk_transform_paged_v2 deterministic=True).
    "SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD": "0",
    "SGLANG_DSA_FUSE_TOPK": "1",
    "SGLANG_OPT_USE_TOPK_V2": "1",
    "SGLANG_TOPK_V2_MODE": "2",
    "SGLANG_ENABLE_DSA_DCP_FUSED_TOPK": "0",
    "SGLANG_OPT_USE_PREFILL_LITE_TOPK": "0",
    # Trainer FlashInfer DSA top-k contract: tie_break="small" matches SGLang topk_v2 mode=2 /
    # DcpTopKMerge; deterministic=0 avoids unnecessary output-index sorting while keeping the
    # selected index set exact and identical.
    "SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC": "0",
    "SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK": "small",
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


def _validate_kimi_k31_checkpoint():
    config_path = Path(MODEL_DIR) / MODEL_NAME / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"{config_path} not found")

    with open(config_path) as f:
        config = json.load(f)

    text_config = config.get("text_config") or {}
    quant_config = text_config.get("quantization_config") or {}
    dsa_config = text_config.get("dsa_config") or {}
    if (
        config.get("model_type") != "kimi_k31"
        or config.get("architectures") != ["KimiK31ForConditionalGeneration"]
        or text_config.get("num_hidden_layers") != 4
        or text_config.get("num_experts") != 64
        or quant_config.get("format") != "mxfp4-pack-quantized"
        or 4 not in (dsa_config.get("dsa_layers") or ())
        or dsa_config.get("index_topk") != 2048
        or dsa_config.get("index_num_heads") != 32
        or dsa_config.get("index_head_dim") != 128
        or dsa_config.get("index_rope_dim", 0) != 0
    ):
        raise RuntimeError(
            f"{config_path} must use native Kimi-K3.1 4-layer 64-expert MXFP4 DSA config with "
            "model_type=kimi_k31, architectures=[KimiK31ForConditionalGeneration], "
            "text_config.num_hidden_layers=4, text_config.num_experts=64, "
            "text_config.quantization_config.format=mxfp4-pack-quantized, and "
            "text_config.dsa_config for layer 4 (index_topk=2048, index_num_heads=32, "
            "index_head_dim=128, index_rope_dim=0)"
        )


def _prepare_dflash_4layer_draft():
    """Adapt RadixArk/Kimi-K3.1-Dflash2-Preview's 6-layer target taps to the 4-layer pruned K3.1 target.

    Every tensor keeps its shipped BF16 dtype without any quantization or dtype conversion;
    only fc.weight's input columns are sliced from 6 * hidden_size to 4 * hidden_size to
    match target_layer_ids=[0, 1, 2, 3].
    """
    src_dir = Path(MODEL_DIR) / DFLASH_MODEL_NAME
    dst_dir = Path(MODEL_DIR) / DFLASH_4LAYER_MODEL_NAME
    done = Path(f"{dst_dir}.done")
    with command_utils.exclusive_path_lock(str(dst_dir)):
        if done.exists():
            return
        _write_dflash_4layer_draft(src_dir, dst_dir)
        done.touch()


def _write_dflash_4layer_draft(src_dir: Path, dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    with open(src_dir / "config.json") as f:
        config = json.load(f)

    hidden_size = int(config["hidden_size"])
    num_taps = len(DFLASH_TARGET_LAYER_IDS)
    config["num_target_layers"] = num_taps
    dflash_config = dict(config.get("dflash_config") or {})
    dflash_config["target_layer_ids"] = list(DFLASH_TARGET_LAYER_IDS)
    config["dflash_config"] = dflash_config
    with open(dst_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    for src_file in src_dir.iterdir():
        if src_file.is_dir() or src_file.name in ("config.json", "model.safetensors"):
            continue
        dst_file = dst_dir / src_file.name
        if not dst_file.exists():
            shutil.copy2(src_file, dst_file)

    tensors = {}
    with safe_open(src_dir / "model.safetensors", framework="pt", device="cpu") as f:
        metadata = f.metadata()
        for name in f.keys():
            tensor = f.get_tensor(name)
            if name == "fc.weight":
                tensor = tensor[:, : num_taps * hidden_size].contiguous()
            tensors[name] = tensor
    save_file(tensors, dst_dir / "model.safetensors", metadata=metadata)


def prepare():
    U = command_utils.default_config().create_backend()
    U.exec_command_cpu(f"mkdir -p {MODEL_DIR} {DATA_DIR}")
    U.exec_command_cpu(f"hf download {MODEL_ORG}/{MODEL_NAME} --local-dir {MODEL_DIR}/{MODEL_NAME}")
    U.exec_command_cpu(f"hf download {DFLASH_ORG}/{DFLASH_MODEL_NAME} --local-dir {MODEL_DIR}/{DFLASH_MODEL_NAME}")
    U.hf_download_dataset("zhuzilin/gsm8k", data_dir=DATA_DIR)

    _validate_kimi_k31_checkpoint()
    _prepare_dflash_4layer_draft()
    U.exec_command_gpu_once(
        f"python tools/convert_mxfp4_to_bf16.py "
        f"--model-dir {MODEL_DIR}/{MODEL_NAME} "
        f"--save-dir {MODEL_DIR}/{BF16_MODEL_NAME} "
        "--device cuda",
        f"{MODEL_DIR}/{BF16_MODEL_NAME}",
    )

    U.exec_command_gpu_once(
        f"python tools/convert_hf_to_nvfp4.py "
        f"--model-dir {MODEL_DIR}/{BF16_MODEL_NAME} "
        f"--save-dir {MODEL_DIR}/{NVFP4_MODEL_NAME} "
        f"{_extra_high_precision_layers_hf_args()}",
        f"{MODEL_DIR}/{NVFP4_MODEL_NAME}",
        # the quantizer reads the NVFP4 recipe from its env
        command_env_vars=NVFP4_ENV,
    )

    U.convert_checkpoint(
        model_name=BF16_MODEL_NAME,
        megatron_model_type=MODEL_TYPE,
        num_gpus_per_node=ACTOR_NUM_GPUS,
        extra_args=(
            "--bf16 "
            "--tensor-model-parallel-size 1 "
            "--expert-tensor-parallel-size 1 "
            "--pipeline-model-parallel-size 1 "
            "--context-parallel-size 1 "
            f"--expert-model-parallel-size {ACTOR_NUM_GPUS} "
            "--megatron-to-hf-mode raw "
        ),
        dir_dst=MODEL_DIR,
        hf_checkpoint=f"{MODEL_DIR}/{BF16_MODEL_NAME}",
        megatron_path=MEGATRON_PATH,
        command_env_vars=NVFP4_ENV,
    )


def execute():
    U = command_utils.default_config().create_backend()
    os.environ.setdefault("RAY_TMPDIR", "/tmp/ray")  # backend-parity-exempt: ray start reads it
    te_precision_config_path = command_utils.encode_pseudo_file(TE_PRECISION_CONFIG)

    ckpt_args = (
        f"--hf-checkpoint {MODEL_DIR}/{NVFP4_MODEL_NAME}/ "
        f"--ref-load {MODEL_DIR}/{BF16_MODEL_NAME}_torch_dist "
        f"--save /root/shared_data/{RUN_ID}/checkpoints --save-interval 2 "
        "--save-engine-weights-interval 2 "
        "--save-engine-weights-format gpu-delta "
        "--megatron-to-hf-mode raw "
        "--model-name kimi_k3 "
    )

    rollout_args = (
        f"--prompt-data {DATA_DIR}/gsm8k/train.parquet "
        "--input-key messages "
        "--label-key label "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--balance-data "
        "--rm-type deterministic_random "
        # Three rollouts: v1 initial sync (no-op), v2 cold delta, v3 warm delta for the perf gate.
        "--num-rollout 3 "
        "--rollout-batch-size 4 "
        "--n-samples-per-prompt 4 "
        "--rollout-max-response-len 256 "
        "--rollout-temperature 1 "
        "--global-batch-size 16 "
        "--use-dynamic-global-batch-size "
    )

    perf_args = (
        "--tensor-model-parallel-size 2 "
        "--sequence-parallel "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 2 "
        f"--expert-model-parallel-size {ACTOR_NUM_GPUS} "
        "--expert-tensor-parallel-size 1 "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--use-dynamic-batch-size "
        "--max-tokens-per-gpu 2048 "
        "--data-pad-size-multiplier 1024 "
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
        "--sglang-dsa-prefill-backend flashmla_kv "
        "--sglang-dsa-decode-backend flashmla_kv "
        "--sglang-dsa-topk-backend sgl-kernel "
        "--sglang-kv-cache-dtype fp8_e4m3 "
        "--sglang-linear-attn-prefill-backend triton "
        f"--rollout-num-gpus-per-engine {ROLLOUT_GPUS_PER_ENGINE} "
        "--sglang-quantization modelopt_fp4 "
        "--sglang-moe-runner-backend flashinfer_cutedsl "
        "--sglang-moe-a2a-backend none "
        # Each engine shards attention, routed experts, and BF16 shared experts across TP2.
        "--sglang-ep-size 1 "
        "--sglang-attn-dp-size 1 "
        f"--sglang-moe-dense-tp-size {ROLLOUT_GPUS_PER_ENGINE} "
        f"--sglang-dcp-size {ROLLOUT_GPUS_PER_ENGINE} "
        "--sglang-dcp-replicate-q-proj "
        "--sglang-enable-fp32-lm-head "
        "--sglang-bf16-gemm-backend cutedsl "
        "--sglang-disable-flashinfer-autotune "
        "--sglang-max-running-requests 16 "
        f"--sglang-chunked-prefill-size {2048 * ROLLOUT_GPUS_PER_ENGINE} "
        # Prefetch checkpoint shards once into shared OS page cache across ranks.
        "--sglang-weight-loader-prefetch-checkpoints "
        "--sglang-weight-loader-prefetch-num-threads 4 "
        "--sglang-watchdog-timeout 3600 "
        # Frozen DFLASH2 MLA drafter retains its shipped BF16 weights without conversion.
        "--sglang-speculative-algorithm DFLASH "
        f"--sglang-speculative-draft-model-path {MODEL_DIR}/{DFLASH_4LAYER_MODEL_NAME} "
        "--sglang-speculative-dflash-block-size 8 "
        "--sglang-speculative-draft-kv-cache-dtype fp8_e4m3 "
        "--sglang-speculative-draft-attention-backend cutedsl_mla "
        "--sglang-speculative-draft-model-quantization unquant "
    )

    # Match test_glm5_2_744b_a40b_5layer_nvfp4_w4a16.py: FlashInfer top-k with deterministic=0
    # preserves the exact selected index set without sorting output order, so forward-only and
    # train passes can accumulate sparse attention in different order (|ppo_kl| ~ 4e-5 > 1e-8).
    ci_args = "--ci-test --ci-disable-logprobs-checker --ci-disable-weight-update-checker --ci-disable-kl-checker "

    mixed_precision_args = (
        "--transformer-impl transformer_engine "
        "--bf16 "
        f"{_extra_high_precision_layers_hf_args()}"
        f"{_extra_high_precision_layers_megatron_args()}"
        f"--te-precision-config-file {te_precision_config_path} "
    )

    misc_args = (
        "--qkv-format thd "
        "--use-rollout-routing-replay "
        "--use-miles-router "
        "--sglang-disable-shared-experts-fusion "
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 "
        "--moe-router-use-torch-mm "
        "--attention-backend flash "
        "--miles-dsa-topk-backend flashinfer "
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
        "--no-check-for-nan-in-loss-and-grad "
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
        **KIMI_K31_ENV,
        "SGLANG_NVFP4_CKPT_FP8_GEMM_IN_ATTN": "0",
        # DCP2 doubles this to 1.5 GiB; FlashInfer autotune needs more than 1 GiB.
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
        max_prepare_s=0.6,
        max_pause_s=0.07,
        max_apply_and_resume_s=0.1,
        max_encoding_stage_wall_s=0.75,
        checkpoint_dir=f"/root/shared_data/{RUN_ID}/checkpoints",
    )


if __name__ == "__main__":
    prepare()
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    execute()
