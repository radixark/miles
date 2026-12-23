"""DaisyRose-27B forecasting RL: the policy researches a question in an Epochal Time Portal sandbox.

DaisyRose-27B keeps the architecture, tokenizer and chat template of Qwen3.8-27B, so it uses that model definition.
The default is one 8-GPU node with the trainer and the engines sharing GPUs. With ``--num-nodes N`` the first node
trains and the other N-1 serve the policy.

Requires: an Epochal API key in the file named by EPOCHAL_API_KEY_FILE (default ~/.config/epochal/api_key), readable
at the same path on every node.

Args:
    --questions                      JSONL of resolved questions (see make_forecast_data.py); default: made-up ones
    --model-dir / --data-dir         checkpoint and prompt file directories
    --output-dir                     training checkpoints and rollout dumps
    --num-rollout                    training steps
    --rollout-batch-size / --n-samples-per-prompt   questions per step and forecasts per question
    --extra-args                     appended verbatim to the train.py argv

Usage:
    python examples/experimental/time_portal_forecasting/run_daisyrose_27b_forecasting.py prepare
    python examples/experimental/time_portal_forecasting/run_daisyrose_27b_forecasting.py train --num-rollout 2
"""

import os
from dataclasses import dataclass
from pathlib import Path

import typer

from examples.experimental.time_portal_forecasting.time_portal import DEFAULT_KEY_FILE, KEY_FILE_ENV, read_key
from miles.utils.external_utils import command_utils

app = typer.Typer()

_HERE = Path(__file__).resolve().parent
_MODULE = "examples.experimental.time_portal_forecasting"
_MODEL = "DaisyRose-27B"
_MEGATRON_MODEL_TYPE = "qwen3.8-27B"


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    questions: str = str(_HERE / "example_questions.jsonl")
    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"
    megatron_path: str = "/root/Megatron-LM"
    num_gpus_per_node: int = 8

    num_rollout: int = 10
    rollout_batch_size: int = 8
    n_samples_per_prompt: int = 8
    max_seq_len: int = 65536
    max_tokens_per_turn: int = 16384
    lr: float = 1e-6
    # a checkpoint with optimizer state is several hundred GB; 0 saves none
    save_interval: int = 0
    extra_args: str = ""

    @property
    def hf_checkpoint(self) -> str:
        return f"{self.model_dir}/{_MODEL}"

    @property
    def prompt_data(self) -> str:
        return f"{self.data_dir}/time-portal-forecasting/train.jsonl"

    @property
    def run_dir(self) -> str:
        return f"{self.output_dir}/time-portal-forecasting/{self.run_id}"


@app.command()
@command_utils.dataclass_cli
def prepare(args: ScriptArgs):
    """Download and convert the checkpoint, and write the prompt file."""
    U = args.create_backend()
    U.exec_command_cpu(f"mkdir -p {args.model_dir} {args.data_dir}")
    U.exec_command_cpu(f"hf download RadixArk/{_MODEL} --local-dir {args.hf_checkpoint}")
    U.convert_checkpoint(
        model_name=_MODEL,
        megatron_model_type=_MEGATRON_MODEL_TYPE,
        num_gpus_per_node=args.num_gpus_per_node,
        dir_dst=args.model_dir,
        hf_checkpoint=args.hf_checkpoint,
        megatron_path=args.megatron_path,
    )
    U.exec_command_cpu(f"python {_HERE}/make_forecast_data.py --questions {args.questions} --out {args.prompt_data}")


@app.command()
@command_utils.dataclass_cli
def train(args: ScriptArgs):
    """Run GRPO with the Brier reward."""
    read_key()  # fail before any GPU is claimed
    U = args.create_backend()

    ckpt_args = f"--hf-checkpoint {args.hf_checkpoint} --ref-load {args.hf_checkpoint}_torch_dist "
    if args.save_interval > 0:
        ckpt_args += (
            f"--load {args.run_dir}/checkpoints --save {args.run_dir}/checkpoints "
            f"--save-interval {args.save_interval} "
        )

    rollout_args = (
        f"--prompt-data {args.prompt_data} --input-key prompt --label-key label --metadata-key metadata "
        "--custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate "
        f"--custom-agent-function-path {_MODULE}.agent.run "
        f"--custom-rm-path {_MODULE}.reward.reward "
        f"--custom-rollout-log-function-path {_MODULE}.reward.log_rollout "
        # an episode whose sandbox never booted is dropped with its group, not scored 0
        "--dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_no_aborted "
        "--use-session-server v2 --session-fit-max-seq-len --tito-model qwen38small "
        "--rollout-shuffle --balance-data "
        f"--num-rollout {args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--global-batch-size {args.rollout_batch_size * args.n_samples_per_prompt} "
        f"--max-seq-len {args.max_seq_len} "
        f"--rollout-max-response-len {args.max_tokens_per_turn} "
        "--rollout-temperature 1.0 "
    )

    # Plain advantages: dividing by the group's standard deviation blows up small differences between forecasts that
    # nearly agree, which pushes them towards 0% and 100%.
    algo_args = (
        "--advantage-estimator grpo --disable-grpo-std-normalization "
        "--entropy-coef 0.00 --eps-clip 0.2 --use-rollout-entropy "
    )

    optimizer_args = (
        f"--optimizer adam --lr {args.lr} --lr-decay-style constant "
        "--weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 "
        "--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer "
    )

    # An episode longer than --max-tokens-per-gpu trains as a micro-batch of its own.
    perf_args = (
        "--tensor-model-parallel-size 4 --sequence-parallel --pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
        "--use-dynamic-batch-size --max-tokens-per-gpu 8192 "
    )

    # Without the parsers a tool call comes back as plain text and every episode ends at its first reply.
    sglang_args = (
        "--rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.8 "
        f"--sglang-context-length {args.max_seq_len} "
        "--sglang-reasoning-parser qwen3 --sglang-tool-call-parser qwen3_coder "
        # keeps the turns of one episode on the engine that caches them
        "--sglang-router-policy manual --router-assignment-mode min_load "
    )

    misc_args = (
        "--attention-dropout 0.0 --hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --attention-backend flash "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        f"--actor-num-nodes 1 --actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--dump-details {args.run_dir}/dump "
    )
    if args.num_nodes == 1:
        misc_args += "--colocate "
    else:
        misc_args += f"--rollout-num-gpus {(args.num_nodes - 1) * args.num_gpus_per_node} "

    train_args = (
        f"{ckpt_args} {rollout_args} {algo_args} {optimizer_args} {perf_args} {sglang_args} {misc_args} "
        f"{command_utils.get_default_wandb_args(__file__, run_id=args.run_id)} {args.extra_args} "
    )

    U.execute_train(
        train_args=train_args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=_MEGATRON_MODEL_TYPE,
        megatron_path=args.megatron_path,
        extra_env_vars={
            "MILES_DASHBOARD": "1",
            # the path only: the job's environment is echoed into logs
            KEY_FILE_ENV: str(Path(os.environ.get(KEY_FILE_ENV) or DEFAULT_KEY_FILE).expanduser()),
        },
    )


if __name__ == "__main__":
    app()
