"""tau2-bench score-centering LoRA launcher for GLM LoopLM 754B (torchtitan, FSDP + EP, 4 nodes x 8 H200).

Trains on the train splits of airline / retail / telecom and evaluates every domain's test split
(``eval/<domain>`` is that domain's pass^1). The model layout is the one of
``scripts/run_glm_loop_754b_lora.py`` with ``--engine-base fp8 --train-backend torchtitan --train-base fp8``: the
engines serve the FP8 checkpoint, the trainer keeps it as its frozen base (W8A16), a weight sync sends the adapters
only, and training replays the rollout's expert routing.

Each episode is one tau2 simulation driven by ``tau2_agent_function.run``. Set ``TAU2_USER_LLM`` /
``TAU2_JUDGE_LLM`` (and ``TAU2_USER_API_BASE`` / ``TAU2_JUDGE_API_BASE``) to point the user simulator and
NL-assertion judge at a fixed external model.

Requires:
  * everything ``scripts/run_glm_loop_754b_lora.py`` requires with those flags (the FP8 checkpoint that its
    ``prepare`` converts, an external Ray cluster over the nodes, ``--object-store-host``);
  * the repository root on ``PYTHONPATH`` (the layout is imported from ``scripts``);
  * tau2 on the head node: ``pip install -e <tau2-bench checkout> --no-deps`` plus its missing deps (see the
    README), then ``prepare`` to write the prompt data.

Args:
    --mode: ``normal`` or ``debug_rollout_only`` (eval + rollouts, no training).
    --model-name: ``GLM-5.4`` (754B, 4 nodes) or the 15-layer cut (1 node, plumbing only).
    --num-rollout, --rollout-batch-size, --n-samples-per-prompt, --global-batch-size: the size of a step.
    --rollout-max-response-len: the token budget of one agent turn.
    --max-seq-len: the longest episode that trains whole; a longer one is cut there. Also the trainer's
        ``--seq-length``.
    --eval-interval, --n-samples-per-eval-prompt: eval also runs before step 0; ``--eval-interval 0`` runs none.
    --save-interval / --skip-saving: adapters go under ``{output_dir}/{run_id}/checkpoints``.

Usage:
    python run_glm_loop_754b_lora_tau2.py prepare
    MILES_SCRIPT_EXTERNAL_RAY=1 python run_glm_loop_754b_lora_tau2.py train --mode debug_rollout_only \
        --num-rollout 1 --object-store-host <head ip>
    MILES_SCRIPT_EXTERNAL_RAY=1 python run_glm_loop_754b_lora_tau2.py train --object-store-host <head ip>
"""

import json
import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import typer
from scripts.run_glm_loop_754b_lora import RECIPES, TARGET_MODULES, Recipe

from miles.utils.external_utils import command_utils as U

# not ``__file__``: a harness may run a copy of this file from elsewhere
_TAU2_DIR = Path(U.repo_base_dir) / "examples" / "experimental" / "tau2-bench"
_DOMAINS = ("airline", "retail", "telecom")
_FORWARDED_ENV = (
    "TAU2_USER_LLM",
    "TAU2_USER_API_BASE",
    "TAU2_JUDGE_LLM",
    "TAU2_JUDGE_API_BASE",
    "TAU2_MAX_STEPS",
    "TAU2_EPISODE_TIMEOUT_S",
    "TAU2_COMMUNICATE_SCORER",
)
# the base launcher's targets plus the routed experts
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
    data_dir: str = "/root/datasets/tau2"
    object_store_host: str = "127.0.0.1"

    num_rollout: int = 100
    rollout_batch_size: int = 8
    n_samples_per_prompt: int = 8
    global_batch_size: int = 64
    rollout_max_response_len: int = 8192
    # measured on 4 x 8 H200 with W8A16: 16K episodes peak at 85.5 GiB training / 95.9 GiB rollout (143.8 GiB/GPU)
    max_seq_len: int = 16384
    n_samples_per_eval_prompt: int = 2
    eval_interval: int = 10

    lora_rank: int = 16
    lora_alpha: int = 32
    lr: float = 1e-4
    check_lora_weight_equal: bool = False

    save_interval: int = 20
    skip_saving: bool = False

    extra_args: str = ""

    def __post_init__(self):
        self.hardware = U.resolve_hardware(self)
        self.num_gpus_per_node = U.NUM_GPUS_OF_HARDWARE[self.hardware]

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
    backend.exec_command_cpu(f"python {_TAU2_DIR}/make_tau2_data.py --output-dir {args.data_dir}")


def _train(args: ScriptArgs) -> None:
    recipe = args.recipe

    # one checkpoint for the engines and the trainer: the trainer keeps an FP8 base in FP8 (W8A16)
    ckpt_args = f"--hf-checkpoint {args.checkpoint} "
    if not args.skip_saving:
        ckpt_args += f"--save {args.output_dir}/{args.run_id}/checkpoints --save-interval {args.save_interval} "

    rollout_args = (
        f"--prompt-data {args.data_dir}/all_train.jsonl "
        "--input-key prompt "
        "--metadata-key metadata "
        "--rollout-shuffle "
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

    eval_args = ""
    if args.eval_interval > 0:
        eval_args = (
            f"--eval-interval {args.eval_interval} "
            "--eval-prompt-data "
            + " ".join(f"{domain} {args.data_dir}/{domain}_test.jsonl" for domain in _DOMAINS)
            + f" --n-samples-per-eval-prompt {args.n_samples_per_eval_prompt} "
            f"--eval-max-response-len {args.rollout_max_response_len} "
            "--eval-temperature 1.0 "
            "--eval-top-p 1 "
        )

    train_env_vars = {
        # variable episode lengths and MoE routing skew fragment the default CUDA caching allocator
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    if recipe.num_nodes > 1:
        # see scripts/run_glm_loop_754b_lora.py: PXN deadlocks the first all_to_all after the checkpoint load
        train_env_vars["NCCL_PXN_DISABLE"] = "1"

    perf_args = (
        "--train-backend torchtitan "
        "--titan-model-name glm_loop "
        f"--titan-model-flavor {args.model_name} "
        # the rotary tables cover the longest episode that trains
        f"--seq-length {args.max_seq_len} "
        "--tensor-model-parallel-size 1 "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        f"--expert-model-parallel-size {recipe.ep_size} "
        "--micro-batch-size 1 "
        "--use-dynamic-batch-size "
        "--max-tokens-per-gpu 12288 "
        "--gradient-checkpointing "
        # chunk full-vocab fp32 score-centering log-probs to cap the lm_head + loss memory peak
        "--log-probs-chunk-size 1024 "
        f"--update-weight-buffer-size {512 * 1024 * 1024} "
        f"--train-env-vars {shlex.quote(json.dumps(train_env_vars))} "
    )
    if args.rollout_batch_size * args.n_samples_per_prompt == args.global_batch_size:
        # score_centering uses rollout_log_probs directly, so the actor forward-only pass is unused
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
        recipe.sglang_args(lora_rank=args.lora_rank, engine_base=args.engine_base)
        # an episode's context outgrows the base recipe's pool; the later value wins
        + "--sglang-max-total-tokens 65536 "
        "--sglang-swa-full-tokens-ratio 0.16 "
        "--sglang-speculative-algorithm EAGLE "
        "--sglang-speculative-num-steps 3 "
        "--sglang-speculative-eagle-topk 1 "
        "--sglang-speculative-num-draft-tokens 4 "
        "--sglang-tool-call-parser glm47 "
        "--sglang-reasoning-parser glm45 "
    )

    agent_args = (
        "--custom-generate-function-path tau2_generate.generate "
        "--custom-agent-function-path tau2_agent_function.run "
        "--custom-rm-path tau2_generate.reward_func "
        "--dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_no_aborted "
        "--use-session-server "
        "--session-server-port 30000 "
        "--session-server-workers 32 "
        # glm53 keeps reasoning_effort fixed across the turns of a session, which this template renders
        "--tito-model glm53 "
        # tau2 replays assistant turns without reasoning_content
        "--session-message-matcher role_content_only "
    )

    misc_args = (
        f"--actor-num-nodes {recipe.num_nodes} "
        f"--actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        "--colocate "
        f"{U.get_mooncake_object_store_args(master_host=args.object_store_host, global_segment_size=recipe.object_store_segment)}"
        "--use-output-store "
    )
    if args.mode == "debug_rollout_only":
        misc_args += "--debug-rollout-only "

    args.create_backend().execute_train(
        train_args=(
            f"{ckpt_args} "
            f"{rollout_args} "
            f"{eval_args} "
            f"{perf_args} "
            f"{algo_args} "
            f"{optimizer_args} "
            f"{lora_args} "
            f"{sglang_args} "
            f"{agent_args} "
            f"{misc_args} "
            f"{U.get_default_wandb_args(__file__, run_id=args.run_id)} "
            f"{args.extra_args} "
        ),
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=None,
        extra_env_vars={
            # the tau2 modules are imported by name; the caller's PYTHONPATH carries the source checkouts
            "PYTHONPATH": os.pathsep.join(
                filter(None, [str(_TAU2_DIR), str(U.repo_base_dir), os.environ.get("PYTHONPATH")])
            ),
            **{key: os.environ[key] for key in _FORWARDED_ENV if key in os.environ},
        },
    )


@app.command()
@U.dataclass_cli
def prepare(args: ScriptArgs):
    """Write the tau2 prompt data (the checkpoint is prepared by scripts/run_glm_loop_754b_lora.py)."""
    _prepare(args)


@app.command()
@U.dataclass_cli
def train(args: ScriptArgs):
    """Run tau2 LoRA training (eval before step 0 and every --eval-interval steps)."""
    _train(args)


@app.callback()
def _callback() -> None:
    pass


if __name__ == "__main__":
    app()
