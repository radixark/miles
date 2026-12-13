import json
import os
import shlex
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
from tests.ci.ci_register import register_cuda_ci

from miles.utils.external_utils import command_utils

register_cuda_ci(
    est_time=1600, suite="stage-c-8-gpu-b200", labels=["megatron", "model-scripts"], hardware=["blackwell"], num_gpus=8
)

MODEL_ORG = "Pinaster"
MODEL_NAME = "Kimi-K3-4layer-64experts"
MODEL_TYPE = "kimi-k3-4layer-64experts"
BF16_MODEL_NAME = f"{MODEL_NAME}-bf16"
NVFP4_MODEL_NAME = f"{MODEL_NAME}-NVFP4-w4a16"
DSPARK_ORG = "RadixArk"
DSPARK_MODEL_NAME = "Kimi-K3-DSpark"
DSPARK_4LAYER_MODEL_NAME = f"{DSPARK_MODEL_NAME}-4layer"
DSPARK_TARGET_LAYER_IDS = [0, 1, 2, 3]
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

KIMI_K3_ENV = {
    "SGLANG_JIT_ROUTE_RADIX": "1",
    # Online weight updates require disabling K3's TP-sharded MoE front copy.
    "SGLANG_K3_SHARDED_MOE": "0",
    # Kimi-K3 DCP + DSPARK requires static ragged verify mode.
    "SGLANG_RAGGED_VERIFY_MODE": "static",
    "NVSHMEM_DISABLE_NCCL": "1",
    # Copy rank-local MoE slices into contiguous CPU buffers before H2D during weight loading.
    "SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D": "1",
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


def _gpu_delta_env():
    # Ray jobs receive an explicit environment, not every variable in this shell.
    return {
        "GPU_DELTA_SKIP_PAYLOAD_HASH": os.environ.get("GPU_DELTA_SKIP_PAYLOAD_HASH", "0"),
        "SGLANG_NVFP4_CKPT_FP8_GEMM_IN_ATTN": "0",
    }


def _install_gpu_delta_performance_check(args):
    from miles.backends.training_utils.weight_update.protocols.gpu_delta import session
    from miles.utils.gpu_delta.publication import configured_codec

    activate = session.activate_publication
    ordinary_codec = configured_codec()
    seen, engines, updates = set(), {}, []
    encoding_seen, encoding_updates = set(), {}
    report_path = Path(args.update_weight_disk_dir) / "ci-performance.json"

    async def checked_activate(clients, cohort, publication, session_id=None, weight_version=None, **kwargs):
        result = await activate(clients, cohort, publication, session_id, weight_version, **kwargs)
        receipts = result["resumed_receipts"]
        codec, version = publication["codec"], publication["target_version"]
        for group in cohort.participants:
            assert sorted(identity["tp_rank"] for identity in group) == list(range(ROLLOUT_GPUS_PER_ENGINE))
            assert all(identity["dp_rank"] == 0 for identity in group)
            engines[group[0]["engine_id"]] = {"ranks": [r["rank_id"] for r in group], "version": version}
        warm = []
        for receipt in receipts:
            rank = receipt["identity"]["rank_id"]
            timing = receipt["result"]["timings"]
            if timing["compressed_batches"] > 0:
                key = rank, codec
                if key in seen and version > 1:
                    scheduler = receipt["scheduler_timing"]
                    warm.append(
                        {
                            "rank": rank,
                            "prepare_s": timing["host_prepare_s"],
                            "pause_s": (scheduler["resumed_ns"] - scheduler["pause_started_ns"]) / 1e9,
                            "apply_kernel_cache_misses": timing["apply_kernel_cache_misses"],
                        }
                    )
                seen.add(key)
        if warm:
            warm_ranks = {rank["rank"] for rank in warm}
            warm_engines = [
                {
                    "engine": timing["engine_id"],
                    "apply_and_resume_s": timing["apply_s"] + timing["resume_s"],
                }
                for timing in result["engine_timings"]
                if set(engines[timing["engine_id"]]["ranks"]).issubset(warm_ranks)
            ]
            updates.append({"version": version, "codec": codec, "ranks": warm, "engines": warm_engines})
        if (
            codec == ordinary_codec
            and version > 1
            and version not in encoding_updates
            and "producer_metrics" in publication
        ):
            owners = []
            for owner in publication["producer_metrics"]:
                key = owner["owner_rank"], codec
                nonempty = (
                    owner["encoder_batches"] > 0 and owner["changed_bytes"] > 0 and owner["matrix_payload_bytes"] > 0
                )
                owners.append(
                    {
                        "owner_rank": owner["owner_rank"],
                        "nonempty": nonempty,
                        "warm": nonempty and key in encoding_seen,
                        "encoding_stage_wall_s": owner["encode_tensor_wall_sum_s"] + owner["finalize_wall_s"],
                    }
                )
                if nonempty:
                    encoding_seen.add(key)
            encoding_updates[version] = {"codec": codec, "owners": owners}
        report_path.write_text(
            json.dumps(
                {
                    "last_version": args.num_rollout,
                    "engines": engines,
                    "ordinary_codec": ordinary_codec,
                    "updates": updates,
                    "encoding_updates": encoding_updates,
                },
                allow_nan=False,
            )
        )
        return result

    session.activate_publication = checked_activate


def _assert_gpu_delta_performance(report_path):
    report = json.loads(Path(report_path).read_text())
    engines = report["engines"]
    assert len(engines) == ROLLOUT_NUM_GPUS // ROLLOUT_GPUS_PER_ENGINE
    current_ranks = set()
    for engine in engines.values():
        assert engine["version"] == report["last_version"]
        assert len(engine["ranks"]) == ROLLOUT_GPUS_PER_ENGINE
        current_ranks.update(engine["ranks"])
    assert len(current_ranks) == ROLLOUT_NUM_GPUS
    missing = current_ranks - {
        rank["rank"]
        for update in report["updates"]
        if update["codec"] == report["ordinary_codec"]
        for rank in update["ranks"]
    }
    assert not missing, f"GPU-delta CI has no nonempty warm ordinary-codec update for {len(missing)} current ranks"
    warm = [rank for update in report["updates"] for rank in update["ranks"]]
    assert warm, "GPU-delta CI did not validate any nonempty warm update"
    assert all(
        rank["apply_kernel_cache_misses"] == 0 for rank in warm
    ), "GPU-delta CI warm updates must reuse the prepared Triton kernels"
    for name, limit in (("prepare_s", 1.5), ("pause_s", 0.15)):
        failures = [rank[name] for rank in warm if not 0 <= rank[name] < limit]
        assert not failures, f"GPU-delta CI warm {name} must be <{limit}s; violations={failures}"
    warm_engines = [engine for update in report["updates"] for engine in update["engines"]]
    assert set(engines) == {
        engine["engine"] for engine in warm_engines
    }, "GPU-delta CI requires warm all-TP apply/resume timing for every engine"
    failures = [engine["apply_and_resume_s"] for engine in warm_engines if not 0 <= engine["apply_and_resume_s"] < 0.2]
    assert not failures, f"GPU-delta CI warm engine apply/resume must be <0.2s; violations={failures}"
    owners = [owner for update in report["encoding_updates"].values() for owner in update["owners"]]
    nonempty_owners = {owner["owner_rank"] for owner in owners if owner["nonempty"]}
    warm_owners = [owner for owner in owners if owner["warm"]]
    assert nonempty_owners and nonempty_owners == {
        owner["owner_rank"] for owner in warm_owners
    }, "GPU-delta CI requires nonempty warm ordinary encoding for every matrix-producing owner"
    encoding_limit_s = 1.5
    failures = [
        owner["encoding_stage_wall_s"]
        for owner in warm_owners
        if not 0 <= owner["encoding_stage_wall_s"] < encoding_limit_s
    ]
    assert not failures, f"GPU-delta CI warm encoding_stage_wall_s must be <{encoding_limit_s}s; violations={failures}"
    print(
        f"GPU-delta CI warm ranks={len(current_ranks)} checks={len(warm)} "
        f"prepare_max_s={max(rank['prepare_s'] for rank in warm)} "
        f"scheduler_pause_max_s={max(rank['pause_s'] for rank in warm)} "
        f"engine_apply_and_resume_max_s={max(engine['apply_and_resume_s'] for engine in warm_engines)} "
        f"encoding_owners={len(nonempty_owners)} "
        f"encoding_stage_wall_max_s={max(owner['encoding_stage_wall_s'] for owner in warm_owners)}",
        flush=True,
    )


def _assert_gpu_delta_weights_changed(args, version_dir, _rollout_engines):
    """Reject a successful-looking E2E whose learned publications were all no-ops."""
    import torch.distributed as dist

    from miles.utils.gpu_delta.publication import read_publication_metadata

    if dist.get_rank() != 0 or not Path(version_dir).name.startswith("weight_v"):
        return
    version_dir = Path(version_dir)
    current = json.loads((version_dir / "manifest.json").read_text())
    if current["target_version"] == 1:
        _install_gpu_delta_performance_check(args)
    startup_publications = 1
    last_version = startup_publications + args.num_rollout - 1
    if current["target_version"] != last_version:
        return
    changed_bytes = []
    for version in range(1, last_version + 1):
        manifest = read_publication_metadata(version_dir.parent / f"weight_v{version:06d}/manifest.json")
        assert manifest["stream_id"] == current["stream_id"]
        assert manifest["base_version"] == version - 1 and manifest["target_version"] == version
        if version > startup_publications:
            changed_bytes.append(sum(tensor["changed_bytes"] for tensor in manifest["tensors"]))
    assert any(count > 0 for count in changed_bytes), (
        f"GPU-delta E2E produced only no-op learned publications: {changed_bytes}. "
        "Version changes alone do not exercise a learned weight delta."
    )
    print(f"GPU-delta E2E learned publication changed bytes: {changed_bytes}", flush=True)


def _validate_kimi_k3_checkpoint():
    config_path = Path(MODEL_DIR) / MODEL_NAME / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"{config_path} not found")

    with open(config_path) as f:
        config = json.load(f)

    text_config = config.get("text_config") or {}
    quant_config = text_config.get("quantization_config") or {}
    if (
        config.get("model_type") != "kimi_k3"
        or config.get("architectures") != ["KimiK3ForConditionalGeneration"]
        or text_config.get("num_hidden_layers") != 4
        or text_config.get("num_experts") != 64
        or quant_config.get("format") != "mxfp4-pack-quantized"
    ):
        raise RuntimeError(
            f"{config_path} must use native Kimi-K3 4-layer 64-expert MXFP4 config with "
            "model_type=kimi_k3, architectures=[KimiK3ForConditionalGeneration], "
            "text_config.num_hidden_layers=4, text_config.num_experts=64, and "
            "text_config.quantization_config.format=mxfp4-pack-quantized"
        )


def _prepare_dspark_4layer_draft():
    """Adapt RadixArk/Kimi-K3-DSpark's 5-layer target taps to the 4-layer pruned K3 target.

    Every tensor keeps its shipped BF16 dtype without any quantization or dtype conversion;
    only fc.weight's input columns are sliced from 5 * hidden_size to 4 * hidden_size to
    match target_layer_ids=[0, 1, 2, 3].
    """
    src_dir = Path(MODEL_DIR) / DSPARK_MODEL_NAME
    dst_dir = Path(MODEL_DIR) / DSPARK_4LAYER_MODEL_NAME
    done = Path(f"{dst_dir}.done")
    with command_utils.exclusive_path_lock(str(dst_dir)):
        if done.exists():
            return
        _write_dspark_4layer_draft(src_dir, dst_dir)
        done.touch()


def _write_dspark_4layer_draft(src_dir: Path, dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    with open(src_dir / "config.json") as f:
        config = json.load(f)

    hidden_size = int(config["hidden_size"])
    num_taps = len(DSPARK_TARGET_LAYER_IDS)
    config["num_target_layers"] = num_taps
    dflash_config = dict(config.get("dflash_config") or {})
    dflash_config["target_layer_ids"] = list(DSPARK_TARGET_LAYER_IDS)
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
    U.exec_command_cpu(f"hf download {DSPARK_ORG}/{DSPARK_MODEL_NAME} --local-dir {MODEL_DIR}/{DSPARK_MODEL_NAME}")
    U.hf_download_dataset("zhuzilin/gsm8k", data_dir=DATA_DIR)

    _validate_kimi_k3_checkpoint()
    _prepare_dspark_4layer_draft()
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
    weight_transfer_args = (
        "--update-weight-transfer-mode gpu-delta "
        f"--update-weight-disk-dir /root/delta-updates/{RUN_ID}/gpu_delta "
        "--custom-update-weight-post-write-path "
        "tests.e2e.megatron.test_kimi_k3_4layer_nvfp4_w4a16._assert_gpu_delta_weights_changed "
    )
    delta_env = _gpu_delta_env()
    os.environ.setdefault("RAY_TMPDIR", "/tmp/ray")  # backend-parity-exempt: ray start reads it
    te_precision_config_path = command_utils.encode_pseudo_file(TE_PRECISION_CONFIG)

    ckpt_args = (
        f"--hf-checkpoint {MODEL_DIR}/{NVFP4_MODEL_NAME}/ "
        f"--ref-load {MODEL_DIR}/{BF16_MODEL_NAME}_torch_dist "
        f"--save /root/shared_data/{RUN_ID}/checkpoints --save-interval 2 "
        "--megatron-to-hf-mode raw "
        "--model-name kimi_k3 "
    )

    # Mirror tests/e2e/megatron/model_scripts/test_kimi_k3_4layer_ci.py workload and GRPO setup.
    rollout_args = (
        f"--prompt-data {DATA_DIR}/gsm8k/train.parquet "
        "--input-key messages "
        "--label-key label "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--balance-data "
        "--rm-type deterministic_random "
        # Exercise repeated warm ordinary-codec updates on every TP rank.
        "--num-rollout 5 "
        "--rollout-batch-size 4 "
        "--n-samples-per-prompt 4 "
        "--rollout-max-response-len 256 "
        "--rollout-temperature 1 "
        "--global-batch-size 16 "
        "--use-dynamic-global-batch-size "
    )

    perf_args = (
        "--tensor-model-parallel-size 1 "
        "--pipeline-model-parallel-size 1 "
        f"--context-parallel-size {ACTOR_NUM_GPUS} "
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
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
        "--chunked-optimizer-state-offload "
        "--optimizer-state-offload-chunk-size-mb 256 "
        "--optimizer-state-offload-fraction 1.0 "
    )

    sglang_args = (
        "--sglang-mem-fraction-static 0.7 "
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
        "--sglang-cuda-graph-backend-prefill breakable "
        "--sglang-cuda-graph-max-bs-decode 256 "
        "--sglang-max-running-requests 64 "
        f"--sglang-chunked-prefill-size {2048 * ROLLOUT_GPUS_PER_ENGINE} "
        # Prefetch checkpoint shards once into shared OS page cache across ranks.
        "--sglang-weight-loader-prefetch-checkpoints "
        "--sglang-weight-loader-prefetch-num-threads 4 "
        # Leave headroom above SGLang's 300 s default watchdog for gpu-delta edge cases.
        "--sglang-watchdog-timeout 600 "
        # Frozen DSPARK drafter retains its shipped BF16 weights without conversion.
        "--sglang-speculative-algorithm DSPARK "
        f"--sglang-speculative-draft-model-path {MODEL_DIR}/{DSPARK_4LAYER_MODEL_NAME} "
        "--sglang-speculative-dspark-block-size 7 "
        "--sglang-enable-linear-replayssm-spec "
        "--sglang-speculative-draft-model-quantization unquant "
        "--sglang-speculative-moe-runner-backend triton "
    )

    # Mirror test_kimi_k3_4layer_ci.py (keep KL checker enabled; pruned 4-layer entropy exceeds 0.7).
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
        "--use-rollout-routing-replay "
        "--use-miles-router "
        "--sglang-disable-shared-experts-fusion "
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 "
        "--moe-router-use-torch-mm "
        "--attention-backend flash "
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
        f"{weight_transfer_args} "
    )

    extra_env_vars = {
        **NVFP4_ENV,
        **BF16_SR_ENV,
        **KIMI_K3_ENV,
        **delta_env,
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
    check = (
        "from tests.e2e.megatron.test_kimi_k3_4layer_nvfp4_w4a16 import _assert_gpu_delta_performance; "
        f"_assert_gpu_delta_performance('/root/delta-updates/{RUN_ID}/gpu_delta/ci-performance.json')"
    )
    U.exec_command_cpu(f"python -c {shlex.quote(check)}")


if __name__ == "__main__":
    prepare()
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    execute()
