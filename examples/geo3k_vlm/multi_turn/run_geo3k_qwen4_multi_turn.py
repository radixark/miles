"""Multi-turn Geo3K GRPO for Qwen4-35B-A3B with a frozen vision tower and packed THD training.

Use a dedicated eight-GPU node (validated on B300), Megatron with FlashQLA and an SGLang build
with Qwen4 reasoning and tool parsers and token-space image processing. The default run downloads
the checkpoint and dataset, converts the weights and starts Ray. All workers need the same output
directory for session media.

Args:
    --model-dir, --data-dir, --output-dir: Roots for checkpoints, Geo3K and per-run files.
    --skip-prepare: Reuse the downloaded data, HF model and converted Megatron checkpoint.
    --num-rollout: Number of GRPO updates, one per rollout.
    --rollout-batch-size, --n-samples-per-prompt: Prompt groups and responses per group.
    --max-turns: Limit on assistant turns per session.
    --dry-run: Print the model and training flags without preparing data or starting Ray.

Example:
    python examples/geo3k_vlm/multi_turn/run_geo3k_qwen4_multi_turn.py --num-rollout 10
"""

from dataclasses import dataclass, field
from shlex import quote

import typer

import miles.utils.external_utils.command_utils as U
from miles.utils.external_utils.model_args_utils import shell_safe_model_args

MODEL_NAME = "Qwen4-35B-A3B"
MEGATRON_MODEL_TYPE = "qwen4-35B-A3B"
DATASET = "VeraIsHere/geo3k_imgurl_processed"
_TRAIN_GPUS = 4
_MICRO_BATCH_SIZE = 2
_MAX_SEQ_LEN = 6144


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    run_id: str = field(default_factory=U.create_run_id)
    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"
    megatron_path: str = "/root/Megatron-LM"
    num_gpus_per_node: int = 8
    num_rollout: int = 10
    rollout_batch_size: int = 4
    n_samples_per_prompt: int = 4
    max_turns: int = 3
    graceful_ray_stop: bool = True
    skip_prepare: bool = False
    dry_run: bool = False

    def __post_init__(self):
        if self.num_nodes != 1 or self.num_gpus_per_node != 8:
            raise ValueError("Qwen4 Geo3K requires one node with 4 training and 4 rollout GPUs.")
        if self.num_rollout < 1 or self.rollout_batch_size < 1 or self.max_turns < 1:
            raise ValueError("--num-rollout, --rollout-batch-size and --max-turns must be positive.")
        if self.n_samples_per_prompt < 2:
            raise ValueError("GRPO requires --n-samples-per-prompt >= 2.")
        # With TP, PP and CP all 1, each training rank needs whole packed microbatches.
        multiple = _TRAIN_GPUS * _MICRO_BATCH_SIZE
        if (self.rollout_batch_size * self.n_samples_per_prompt) % multiple:
            raise ValueError(f"--rollout-batch-size times --n-samples-per-prompt must be divisible by {multiple}.")

    @property
    def hf_checkpoint(self) -> str:
        return f"{self.model_dir}/{MODEL_NAME}"


def prepare(args: ScriptArgs):
    backend = args.create_backend()
    backend.exec_command_cpu(f"mkdir -p {quote(args.model_dir)} {quote(args.data_dir)}")
    backend.exec_command_cpu(f"hf download Qwen/{MODEL_NAME} --local-dir {quote(args.hf_checkpoint)}")
    backend.hf_download_dataset(DATASET, data_dir=args.data_dir)
    backend.convert_checkpoint(
        model_name=MODEL_NAME,
        megatron_model_type=MEGATRON_MODEL_TYPE,
        num_gpus_per_node=2,
        extra_args="--tensor-model-parallel-size 2 --pipeline-model-parallel-size 1",
        command_env_vars={"CONVERT_KEEP_PP1": "1"},
        dir_dst=args.model_dir,
        hf_checkpoint=args.hf_checkpoint,
        megatron_path=args.megatron_path,
    )


def execute(args: ScriptArgs):
    run_dir = f"{args.output_dir}/{args.run_id}"
    data_dir = f"{args.data_dir}/{DATASET.split('/')[-1]}"
    ckpt_args = (
        f"--hf-checkpoint {quote(args.hf_checkpoint)} "
        f"--ref-load {quote(args.hf_checkpoint + '_torch_dist')} "
        f"--load {quote(run_dir + '/checkpoints')} "
        "--megatron-to-hf-mode raw "
        "--custom-model-provider-path miles_plugins.models.qwen3_8_next.mm_towers.qwen4_mm_model_provider "
        "--model-name qwen4_exp --qkv-format thd --no-rope-fusion --linear-attention-backend flashqla"
    )
    rollout_args = (
        f"--prompt-data {quote(data_dir + '/train.parquet')} "
        """--input-key problem --label-key answer --multimodal-keys '{"image":"images"}' """
        f"--shared-media-dir {quote(run_dir + '/media')} --rm-type math "
        """--apply-chat-template-kwargs '{"enable_thinking":false}'"""
    )
    session_args = (
        "--use-session-server v2 --session-fit-max-seq-len --tito-model qwen4 "
        "--custom-generate-function-path examples.geo3k_vlm.multi_turn.session_rollout.generate "
        "--custom-agent-function-path examples.geo3k_vlm.multi_turn.session_rollout.run_agent "
        f"--custom-agent-function-mode inline --max-turns {args.max_turns} "
        "--rollout-interaction-env-path examples.geo3k_vlm.multi_turn.env_geo3k"
    )
    sampling_args = (
        f"--num-rollout {args.num_rollout} --rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} --num-steps-per-rollout 1 "
        "--rollout-shuffle --balance-data --rollout-temperature 0.8 "
        f"--rollout-max-response-len 4096 --max-seq-len {_MAX_SEQ_LEN} --multimodal-token-space-processing"
    )
    perf_args = (
        f"--num-gpus-per-node {args.num_gpus_per_node} --actor-num-nodes {args.num_nodes} "
        f"--actor-num-gpus-per-node {_TRAIN_GPUS} "
        "--tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 "
        f"--expert-model-parallel-size {_TRAIN_GPUS} --expert-tensor-parallel-size 1 "
        f"--micro-batch-size {_MICRO_BATCH_SIZE} "
        "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
        "--attention-dropout 0.0 --hidden-dropout 0.0 --attention-softmax-in-fp32 --attention-backend flash "
        "--grad-reduce-in-bf16 --use-rollout-routing-replay --log-probs-backend fused_lm_head"
    )
    grpo_args = "--advantage-estimator grpo --kl-loss-coef 0 --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.28"
    optimizer_args = (
        "--optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 "
        "--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer"
    )
    sglang_args = (
        f"--rollout-num-gpus {args.num_gpus_per_node - _TRAIN_GPUS} --rollout-num-gpus-per-engine 1 "
        "--sglang-enable-token-space-processor --sglang-mem-fraction-static 0.7 "
        f"--sglang-context-length {_MAX_SEQ_LEN} --sglang-moe-runner-backend triton "
        "--sglang-linear-attn-prefill-backend flashinfer --sglang-chunked-prefill-size 8192 "
        "--sglang-mamba-radix-cache-strategy extra_buffer --router miles"
    )
    train_args = (
        f"{ckpt_args} {rollout_args} {session_args} {sampling_args} "
        f"{perf_args} {grpo_args} {optimizer_args} {sglang_args}"
    )
    if args.dry_run:
        print(shell_safe_model_args(MEGATRON_MODEL_TYPE), train_args)
        return

    args.create_backend().execute_train(
        train_args=f"{train_args} {U.get_default_wandb_args(__file__, run_id=args.run_id)}".rstrip(),
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=MEGATRON_MODEL_TYPE,
        megatron_path=args.megatron_path,
        extra_env_vars={"SGLANG_DISABLE_MULTIMEM_AG": "1", "TORCHINDUCTOR_COMPILE_THREADS": "1"},
    )


@U.dataclass_cli
def main(args: ScriptArgs):
    if not args.skip_prepare and not args.dry_run:
        prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
