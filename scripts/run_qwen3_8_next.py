"""Qwen3.8-Flash-Next DAPO training on an already-running ray cluster (MILES_SCRIPT_EXTERNAL_RAY=1).

python scripts/run_qwen3_8_next.py train --num-nodes 8 --num-gpus-per-node 4
python scripts/run_qwen3_8_next.py train --model-name Qwen3.8-Flash-Next-4layer --num-nodes 1 --num-gpus-per-node 8
python scripts/run_qwen3_8_next.py train --model-name Qwen4-35B-A3B --num-nodes 1 --num-gpus-per-node 4
python scripts/run_qwen3_8_next.py train --model-name Qwen4-35B-A3B --train-mode lora --num-nodes 1 --num-gpus-per-node 4
python scripts/run_qwen3_8_next.py train --model-name Qwen4-35B-A3B --hf-checkpoint /root/models/Qwen4-35B-A3B-FP8 --num-nodes 1 --num-gpus-per-node 8
"""

import json
import os
import sys
from dataclasses import dataclass
from typing import Literal

import typer

import miles.utils.external_utils.command_utils as U

app = typer.Typer()

_MODEL_REGISTRY = {
    "Qwen3.8-Flash-Next": "qwen3.8-flash-next",
    "Qwen3.8-Flash-Next-4layer": "qwen3.8-flash-next-4layer",
    "Qwen4-35B-A3B": "qwen4-35B-A3B",
}


def _is_fp8_checkpoint(hf_checkpoint: str) -> bool:
    config_path = os.path.join(hf_checkpoint, "config.json")
    if not os.path.isfile(config_path):
        return False
    with open(config_path, encoding="utf-8") as f:
        quant_cfg = json.load(f).get("quantization_config") or {}
    return quant_cfg.get("quant_method") == "fp8"


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    model_name: Literal["Qwen3.8-Flash-Next", "Qwen3.8-Flash-Next-4layer", "Qwen4-35B-A3B"] = "Qwen3.8-Flash-Next"
    train_mode: Literal["full", "lora"] = "full"
    lora_rank: int = 16
    lora_alpha: int = 32
    target_modules: str = "attn,mlp"
    num_nodes: int = 8
    num_gpus_per_node: int = 4
    run_id: str = U.create_run_id()
    hf_checkpoint: str | None = None
    model_dir: str = "/root/models"
    ckpt_dir: str = "/root/ckpt"
    data_dir: str = "/root/datasets"
    save_dir: str = "/root/shared_data"
    megatron_path: str = "/root/Megatron-LM"
    train_offload_dir: str = "/root/train_offload"
    num_rollout: int = 5
    rollout_max_response_len: int = 4096
    check_weight_update_equal: bool = True
    sglang_moe_runner_backend: str | None = None
    enable_r3: bool = False
    skip_saving: bool = True
    extra_args: str = ""

    def __post_init__(self):
        if self.hf_checkpoint is None:
            self.hf_checkpoint = f"{self.model_dir}/{self.model_name}"
        # native LoRA registers qwen4_moe only; the Qwen3.8-Next checkpoints are unvalidated
        assert (
            self.train_mode == "full" or self.model_name == "Qwen4-35B-A3B"
        ), f"--train-mode lora supports Qwen4-35B-A3B only, got {self.model_name}"


def _train(args: ScriptArgs):
    megatron_model_type = _MODEL_REGISTRY[args.model_name]
    is_lora = args.train_mode == "lora"

    ckpt_args = (
        f"--hf-checkpoint {args.hf_checkpoint} " f"--ref-load {args.ckpt_dir}/{megatron_model_type}_torch_dist "
    )

    lora_args = ""
    if is_lora:
        lora_args = (
            "--megatron-to-hf-mode raw "
            f"--lora-rank {args.lora_rank} "
            f"--lora-alpha {args.lora_alpha} "
            f'--target-modules "{args.target_modules}" '
            "--experts-shared-outer-loras "
            "--no-gradient-accumulation-fusion "
            "--lora-base-cpu-backup "
            "--check-lora-weight-equal "
        )
    if not args.skip_saving:
        load_save_path = f"{args.save_dir}/{args.run_id}/checkpoints"
        ckpt_args += (
            f"--load {load_save_path} --save {load_save_path} --save-interval 10 "
            "--no-save-optim --no-save-rng --no-load-optim --no-load-rng "
        )

    rollout_args = (
        "--label-key label "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--rm-type math "
        f"--num-rollout {args.num_rollout} "
        "--rollout-batch-size 4 "
        "--n-samples-per-prompt 8 "
        "--rollout-temperature 0.8 "
        "--num-steps-per-rollout 1 "
        "--balance-data "
        f"--prompt-data {args.data_dir}/dapo-math-17k/dapo-math-17k.jsonl "
        "--input-key prompt "
        f"--rollout-max-response-len {args.rollout_max_response_len} "
    )
    if args.model_name == "Qwen4-35B-A3B":
        rollout_args += "--apply-chat-template-kwargs '{\"enable_thinking\":true}' "
    else:
        rollout_args += '--apply-chat-template-kwargs \'{"thinking_mode":"thinking"}\' '

    num_gpus = args.num_nodes * args.num_gpus_per_node
    if args.model_name == "Qwen3.8-Flash-Next":
        assert num_gpus == 32, f"the full-model layout is validated on 32 GPUs, got {num_gpus}"
        pipeline_parallel_size, engine_gpus = 8, 8
    elif args.model_name == "Qwen4-35B-A3B":
        assert num_gpus in (4, 8), f"the Qwen4-35B-A3B layout is validated on 4 or 8 GPUs, got {num_gpus}"
        pipeline_parallel_size, engine_gpus = (1, 2) if num_gpus == 4 else (2, 4)
    else:
        assert num_gpus in (4, 8), f"the 4-layer layout is validated on 4 or 8 GPUs, got {num_gpus}"
        pipeline_parallel_size, engine_gpus = 2, 4
    tensor_parallel_size = 1 if args.model_name == "Qwen4-35B-A3B" else 2
    parallel_args = (
        f"--tensor-model-parallel-size {tensor_parallel_size} "
        "--sequence-parallel "
        f"--pipeline-model-parallel-size {pipeline_parallel_size} "
        "--context-parallel-size 1 "
        f"--expert-model-parallel-size {num_gpus // pipeline_parallel_size} "
        "--expert-tensor-parallel-size 1 "
    )
    engine_args = (
        f"--rollout-num-gpus-per-engine {engine_gpus} --sglang-tp-size {engine_gpus} --sglang-ep-size {engine_gpus} "
    )

    perf_args = (
        f"{parallel_args}"
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--micro-batch-size 1 "
        "--max-tokens-per-gpu 8192 "
    )

    grpo_args = (
        "--advantage-estimator grpo "
        "--kl-loss-coef 0.00 "
        "--kl-loss-type low_var_kl "
        "--entropy-coef 0.00 "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
    )

    optimizer_args = (
        "--optimizer adam "
        f"--lr {'1e-5' if is_lora else '1e-6'} "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
    )

    moe_runner_backend = args.sglang_moe_runner_backend or (
        "deep_gemm" if _is_fp8_checkpoint(args.hf_checkpoint) else "triton"
    )
    sglang_args = (
        f"{engine_args}"
        "--sglang-linear-attn-prefill-backend flashinfer "
        f"--sglang-moe-runner-backend {moe_runner_backend} "
        "--sglang-chunked-prefill-size 8192 "
        "--sglang-disable-radix-cache "
        "--router-health-success-threshold 1 "
        "--router-health-check-interval-secs 15 "
        "--router-health-failure-threshold 40 "
    )
    if is_lora:
        sglang_args += (
            "--sglang-lora-backend triton " "--sglang-lora-strict-loading " f"--sglang-max-lora-rank {args.lora_rank} "
        )

    misc_args = (
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--attention-softmax-in-fp32 "
        "--accumulate-allreduce-grads-in-fp32 "
        f"--update-weight-buffer-size {1 * 1024**3} "
        f"--actor-num-nodes {args.num_nodes} "
        f"--actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        "--train-memory-margin-bytes 3221225472 "
        "--offload-train-target disk "
        f"--offload-train-disk-dir {args.train_offload_dir} "
        "--sglang-mem-fraction-static 0.7 "
        "--colocate "
        "--model-name qwen4_exp "
        "--qkv-format thd "
        "--linear-attention-backend flashqla "
        "--custom-model-provider-path "
        "miles_plugins.models.qwen3_8_next.model_provider.get_qwen3_8_next_model_provider "
        "--rollout-health-check-interval 300 "
        "--distributed-timeout-minutes 60 "
        "--rollout-health-check-timeout 300 "
    )
    if args.model_name == "Qwen4-35B-A3B" and not is_lora:
        misc_args += "--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer "
    if args.check_weight_update_equal:
        misc_args += "--check-weight-update-equal " "--check-weight-update-skip-list visual. ple_embedding. "
    if args.enable_r3 or args.model_name == "Qwen4-35B-A3B":
        misc_args += "--use-rollout-routing-replay "

    train_args = (
        f"{ckpt_args}{lora_args} {rollout_args} {optimizer_args} {grpo_args} "
        f"{U.get_default_wandb_args(__file__, run_id=args.run_id)} "
        f"{perf_args} {sglang_args} {misc_args} {args.extra_args} "
    )

    extra_env_vars = {
        "SGLANG_HEALTH_CHECK_TIMEOUT": "120",
        "SGLANG_DISABLE_MULTIMEM_AG": "1",
        # inductor's subprocess compile pool deadlocks under the torch_memory_saver LD_PRELOAD
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
    }
    # ray's runtime_env replaces the actor env; without the JIT cache dirs the kernels recompile every run
    for cache_var in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        cache_dir = os.environ.get(cache_var)
        if cache_dir:
            extra_env_vars[cache_var] = cache_dir

    args.create_backend().execute_train(
        train_args=train_args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=megatron_model_type,
        extra_env_vars=extra_env_vars,
        megatron_path=args.megatron_path,
    )


@app.command()
@U.dataclass_cli
def train(args: ScriptArgs):
    _train(args)


if __name__ == "__main__":
    # Typer flattens a single command. Both the original CLI and the documented train form are in use.
    app(args=sys.argv[2:] if sys.argv[1:2] == ["train"] else None)
