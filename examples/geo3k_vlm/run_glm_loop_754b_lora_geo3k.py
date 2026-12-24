"""Single-turn geo3k VLM score-centering LoRA launcher for GLM LoopLM 754B (torchtitan, FSDP + EP, 4 nodes x 8 H200).

Trains LM LoRA adapters on ``chenhegu/geo3k_imgurl`` with the frozen BF16 vision tower and 3D interleaved M-RoPE in
token space (``--multimodal-token-space-processing`` + ``--sglang-enable-token-space-processor``): SGLang expands
image placeholders and every trainer rank rebuilds identical media features and mRoPE positions from shared image
files. The model layout matches ``scripts/run_glm_loop_754b_lora.py`` with W8A16 FP8 base weights, adapter-only
weight sync, score centering with TIS, and inline rollout routing replay.

Requires:
  * the FP8 checkpoint at ``{model_dir}/GLM-5.4-FP8`` on every node, which the base launcher converts from
    ``zai-org/GLM-5.4-BF16`` (``prepare --engine-base fp8 --train-backend torchtitan --train-base fp8``);
  * ``--data-dir`` on shared storage reachable by every node so ``--shared-media-dir`` resolves on all trainer and
    engine ranks;
  * for more than one node, a Ray cluster spanning the nodes (``MILES_SCRIPT_EXTERNAL_RAY=1``);
  * the repository root on ``PYTHONPATH`` (the layout is imported from ``scripts``).

Args:
    --mode: ``normal`` or ``debug_rollout_only`` (eval + rollouts, no training).
    --model-name: ``GLM-5.4`` (754B, 4 nodes) or ``GLM-5.4-15layer-16experts-bf16`` (1 node).
    --num-rollout, --rollout-batch-size, --n-samples-per-prompt, --global-batch-size: step sizing.
    --rollout-max-response-len, --max-seq-len: generation length and trainer rotary table / truncation cap.
    --length-penalty-coeff, --length-penalty-min-tokens: when coeff > 0, correct answers' rewards are divided by
        ``max(1, tokens / max(min_tokens, shortest_correct)) ** coeff`` while wrong/truncated answers stay 0 and
        ``rollout/raw_reward`` keeps the unshaped accuracy.
    --eval-interval, --n-samples-per-eval-prompt: geo3k test-split eval; ``--eval-interval 0`` disables eval.
    --save-interval / --skip-saving: adapter checkpoints under ``{output_dir}/{run_id}/checkpoints``.

Example:
    python examples/geo3k_vlm/run_glm_loop_754b_lora_geo3k.py prepare --data-dir /shared/datasets
    MILES_SCRIPT_EXTERNAL_RAY=1 python examples/geo3k_vlm/run_glm_loop_754b_lora_geo3k.py train \
        --model-dir /scratch --data-dir /shared/datasets
    python examples/geo3k_vlm/run_glm_loop_754b_lora_geo3k.py train \
        --model-name GLM-5.4-15layer-16experts-bf16 --model-dir /scratch --data-dir /shared/datasets
"""

import json
import os
import shlex
from dataclasses import dataclass
from typing import Literal

import typer
from scripts.run_glm_loop_754b_lora import RECIPES, TARGET_MODULES, Recipe

from miles.utils.external_utils import command_utils as U

DATASET = "chenhegu/geo3k_imgurl"
# Base launcher targets plus routed experts.
_ROUTED_EXPERT_MODULES = ",".join(
    f"model.language_model.layers.*.mlp.experts.{name}" for name in ("gate_up_proj", "down_proj")
)

app = typer.Typer()


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    run_id: str = U.create_run_id()
    mode: Literal["normal", "debug_rollout_only"] = "normal"
    model_name: Literal["GLM-5.4", "GLM-5.4-15layer-16experts-bf16"] = "GLM-5.4"
    hardware: Literal["auto", "H200"] = "auto"

    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"

    num_rollout: int = 100
    rollout_batch_size: int = 16
    n_samples_per_prompt: int = 16
    global_batch_size: int = 256
    rollout_max_response_len: int = 1024
    max_seq_len: int = 8192
    length_penalty_coeff: float = 0.1
    length_penalty_min_tokens: int = 128
    n_samples_per_eval_prompt: int = 1
    eval_interval: int = 20

    lora_rank: int = 16
    lora_alpha: int = 32
    lr: float = 5e-5
    check_lora_weight_equal: bool = False

    save_interval: int = 20
    skip_saving: bool = False

    extra_args: str = ""

    def __post_init__(self):
        self.hardware = U.resolve_hardware(self)
        self.num_gpus_per_node = U.NUM_GPUS_OF_HARDWARE[self.hardware]
        assert self.max_seq_len > self.rollout_max_response_len, "max_seq_len must leave room for image + text prompt"
        assert self.length_penalty_coeff >= 0, "length_penalty_coeff must be non-negative"
        assert self.length_penalty_min_tokens >= 1, "length_penalty_min_tokens must be >= 1"

    @property
    def recipe(self) -> Recipe:
        return RECIPES[self.model_name]

    @property
    def checkpoint(self) -> str:
        # the 754B recipe is sized for an FP8 base; the 15-layer cut has a bf16 checkpoint only
        return f"{self.model_dir}/{self.recipe.fp8_checkpoint or self.recipe.bf16_checkpoint}"

    @property
    def engine_base(self) -> str:
        return "fp8" if self.recipe.fp8_checkpoint else "bf16"


def _prepare(args: ScriptArgs) -> None:
    backend = args.create_backend()
    backend.exec_command_cpu(f"mkdir -p {args.data_dir}")
    backend.hf_download_dataset(DATASET, data_dir=args.data_dir)


def _train(args: ScriptArgs) -> None:
    recipe = args.recipe
    dataset_dir = f"{args.data_dir}/geo3k_imgurl"

    # One checkpoint for engines and trainer: trainer keeps an FP8 base in FP8 (W8A16) and loads the BF16 vision tower.
    ckpt_args = f"--hf-checkpoint {args.checkpoint} "
    if not args.skip_saving:
        ckpt_args += f"--save {args.output_dir}/{args.run_id}/checkpoints --save-interval {args.save_interval} "

    rollout_args = (
        f"--prompt-data {dataset_dir}/train.parquet "
        "--input-key problem "
        "--label-key answer "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--rm-type math "
        f"--num-rollout {args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--rollout-max-response-len {args.rollout_max_response_len} "
        f"--max-seq-len {args.max_seq_len} "
        "--rollout-temperature 1.0 "
        # score centering reads the rollout's full distribution
        "--rollout-top-p 1.0 "
        "--rollout-top-k -1 "
        f"--global-batch-size {args.global_batch_size} "
        "--balance-data "
    )
    if args.length_penalty_coeff > 0:
        rollout_args += f"--length-penalty-coeff {args.length_penalty_coeff} "
        if args.length_penalty_min_tokens > 1:
            rollout_args += f"--length-penalty-min-tokens {args.length_penalty_min_tokens} "

    multimodal_args = (
        """--multimodal-keys '{"image": "images"}' """
        f"--shared-media-dir {dataset_dir}/media "
        "--multimodal-token-space-processing "
        "--sglang-enable-token-space-processor "
    )

    eval_args = ""
    if args.eval_interval > 0:
        eval_args = (
            f"--eval-interval {args.eval_interval} "
            f"--eval-prompt-data geo3k {dataset_dir}/test.parquet "
            f"--n-samples-per-eval-prompt {args.n_samples_per_eval_prompt} "
            f"--eval-max-response-len {args.rollout_max_response_len} "
            "--eval-temperature 1.0 "
            "--eval-top-p 1 "
        )

    train_env_vars = {
        # Variable sequence lengths and MoE routing skew fragment the default CUDA caching allocator.
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    if recipe.num_nodes > 1:
        # See scripts/run_glm_loop_754b_lora.py: PXN deadlocks the first all_to_all after checkpoint load.
        train_env_vars["NCCL_PXN_DISABLE"] = "1"

    perf_args = (
        "--train-backend torchtitan "
        "--titan-model-name glm_loop "
        f"--titan-model-flavor {args.model_name} "
        f"--seq-length {args.max_seq_len} "
        "--tensor-model-parallel-size 1 "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        f"--expert-model-parallel-size {recipe.ep_size} "
        "--micro-batch-size 1 "
        "--use-dynamic-batch-size "
        "--max-tokens-per-gpu 12288 "
        "--gradient-checkpointing "
        # Cap the lm_head + fp32 log-prob peak during training.
        "--log-probs-chunk-size 512 "
        f"--update-weight-buffer-size {512 * 1024 * 1024} "
        f"--train-env-vars {shlex.quote(json.dumps(train_env_vars))} "
    )
    if args.rollout_batch_size * args.n_samples_per_prompt == args.global_batch_size:
        # score_centering uses rollout_log_probs directly, so the actor forward-only pass is unused.
        perf_args += "--skip-actor-forward-only "

    algo_args = (
        "--advantage-estimator grpo "
        "--loss-type score_centering "
        "--score-centering-is tis "
        "--rollout-top-logprobs-num 128 "
        "--use-rollout-logprobs "
        "--disable-grpo-std-normalization "
        "--calculate-per-token-loss "
        "--kl-loss-coef 0.00 "
        "--kl-coef 0.00 "
        "--entropy-coef 0.00 "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
        "--use-rollout-routing-replay "
    )

    optimizer_args = (
        "--optimizer adam "
        f"--lr {args.lr} "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
    )

    lora_args = (
        f"--lora-rank {args.lora_rank} "
        f"--lora-alpha {args.lora_alpha} "
        f"--target-modules {TARGET_MODULES},{_ROUTED_EXPERT_MODULES} "
        "--lora-base-cpu-backup "
    )
    if args.check_lora_weight_equal:
        lora_args += "--check-lora-weight-equal "

    sglang_args = (
        recipe.sglang_args(lora_rank=args.lora_rank, engine_base=args.engine_base, multimodal=True)
        + "--sglang-max-total-tokens 65536 "
        "--sglang-swa-full-tokens-ratio 0.16 "
        "--sglang-mm-processor-worker-num 8 "
        "--sglang-speculative-algorithm EAGLE "
        "--sglang-speculative-num-steps 3 "
        "--sglang-speculative-eagle-topk 1 "
        "--sglang-speculative-num-draft-tokens 4 "
    )

    misc_args = (
        f"--actor-num-nodes {recipe.num_nodes} "
        f"--actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        "--colocate "
    )
    if args.mode == "debug_rollout_only":
        misc_args += "--debug-rollout-only "

    args.create_backend().execute_train(
        train_args=(
            f"{ckpt_args} "
            f"{rollout_args} "
            f"{multimodal_args} "
            f"{eval_args} "
            f"{perf_args} "
            f"{algo_args} "
            f"{optimizer_args} "
            f"{lora_args} "
            f"{sglang_args} "
            f"{misc_args} "
            f"{U.get_default_wandb_args(__file__, run_id=args.run_id)} "
            f"{args.extra_args} "
        ),
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=None,
        extra_env_vars={
            "PYTHONPATH": os.pathsep.join(filter(None, [str(U.repo_base_dir), os.environ.get("PYTHONPATH")])),
        },
    )


@app.command()
@U.dataclass_cli
def prepare(args: ScriptArgs):
    """Download the geo3k_imgurl dataset (the checkpoint is expected under --model-dir)."""
    _prepare(args)


@app.command()
@U.dataclass_cli
def train(args: ScriptArgs):
    """Run geo3k VLM LoRA training on GLM LoopLM."""
    _train(args)


if __name__ == "__main__":
    app()
