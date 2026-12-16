"""GRPO for Qwen3.8-27B as a computer-use agent: Harbor's computer-1 works a Lite.OSWorld desktop, one screenshot a turn.

Each rollout is one Harbor trial (``cua_agent_function.run``): computer-1 shows the policy the screen, the policy
answers with one JSON action, and the task's own evaluator scores the desktop's end state. The screenshots reach
the trainer as session images: the tree session server keeps them in token space, SGLang expands them, and every
trainer rank rebuilds the same tensors from the media files.

The defaults are the validated recipe (README): thinking off, 30 turns, replies of up to 1,024 tokens in a 32k
window, 32 prompts x 8 samples per rollout with two optimizer steps, lr 1e-6, TIS, no KL, on one 8-GPU node.

Needs the Harbor install and sandbox backend of ``examples/experimental/harbor``, and the desktop template, task
dirs and JSONL files that ``lite_osworld/`` builds.

Args:
    --prompt-data / --eval-prompt-data: training and held-out JSONL (no evaluation when the latter is empty).
    --harbor-tasks-dir: one Harbor task dir per ``metadata.instance_id``.
    --harbor-env-type: the sandbox backend (``e2b`` for E2B or AgentENV).
    --max-response-len / --max-seq-len / --max-turns: the reply cap, window and turn cap, for trainer and agent alike.
    --agent-worker: URL of an agent worker that runs the trials off the GPU box.
    --media-dir / --inline-media: where the screenshots go between engines and trainer.
    --skip-prepare: skip downloading the model into ``--model-dir``.

Example:
    HARBOR_ENV_TYPE=e2b python examples/experimental/cua/run_qwen3_8_27b_cua.py \\
        --eval-prompt-data /root/datasets/cua/eval.libreoffice.jsonl --session-server-external-host "$HEAD_NODE_ADDRESS"
"""

import os
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

import typer

from miles.utils.external_utils import command_utils

CUA_DIR = Path(__file__).resolve().parent
# the Harbor example's modules import each other by bare name, as its own launcher runs them
sys.path.insert(0, str(CUA_DIR.parent / "harbor"))
import launch_common  # noqa: E402

MODEL_NAME = "Qwen3.8-27B"
MEGATRON_MODEL_TYPE = "qwen3.8-27B"
TITO_MODEL = "qwen38small"


def _from_env(var: str, default: str):
    return field(default_factory=lambda: os.environ.get(var, default))


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    num_gpus_per_node: int = 8
    model_dir: str = "/root/models"
    megatron_path: str = "/root/Megatron-LM"
    skip_prepare: bool = False

    prompt_data: str = "/root/datasets/cua/train.libreoffice.jsonl"
    eval_prompt_data: str = ""
    num_rollout: int = 30
    rollout_batch_size: int = 32
    n_samples_per_prompt: int = 8
    num_steps_per_rollout: int = 2
    max_response_len: int = 1024
    max_seq_len: int = 32768
    max_turns: int = 30
    max_tokens_per_gpu: int = 8192
    eval_interval: int = 5
    n_samples_per_eval_prompt: int = 8
    save_interval: int = 5
    media_dir: str = ""
    inline_media: bool = False
    extra_args: str = ""

    # read by the Harbor example's launcher wiring; see examples/experimental/harbor/harbor_agent_function.py
    harbor_env_type: str = _from_env("HARBOR_ENV_TYPE", "")
    harbor_env_kwargs: str = _from_env("HARBOR_ENV_KWARGS", '{"prebuilt_template_id": "miles-lite-osworld"}')
    harbor_tasks_dir: str = _from_env("HARBOR_TASKS_DIR", "/root/datasets/cua/tasks")
    harbor_trials_dir: str = _from_env("HARBOR_TRIALS_DIR", "/tmp/harbor_trials")
    agent_model_name: str = _from_env("AGENT_MODEL_NAME", "model")
    agent_timeout: int = field(default_factory=lambda: int(os.environ.get("AGENT_TIMEOUT", "900")))
    daytona_api_key_file: str = _from_env("DAYTONA_API_KEY_FILE", "")
    e2b_api_key_file: str = _from_env("E2B_API_KEY_FILE", "")
    modal_config_file: str = _from_env("MODAL_CONFIG_PATH", "")
    novita_api_key_file: str = _from_env("NOVITA_API_KEY_FILE", "")

    session_server_workers: int = 4
    session_server_external_host: str = ""
    agent_worker: str = ""


# the launcher hands these to the trainer and to computer-1 alike, so an override of one side is refused
_SHARED_WITH_THE_AGENT = {
    "--max-seq-len": "--max-seq-len",
    "--rollout-max-response-len": "--max-response-len",
    "AGENT_MAX_INPUT_TOKENS": "--max-seq-len",
    "AGENT_MAX_OUTPUT_TOKENS": "--max-response-len",
    "HARBOR_AGENT_MAX_ITERATIONS": "--max-turns",
}


def _agent_limits(args: ScriptArgs) -> dict[str, str]:
    return {
        "AGENT_MAX_INPUT_TOKENS": str(args.max_seq_len),
        "AGENT_MAX_OUTPUT_TOKENS": str(args.max_response_len),
        "HARBOR_AGENT_MAX_ITERATIONS": str(args.max_turns),
    }


def _check_overrides(args: ScriptArgs) -> None:
    overrides = (
        [("--extra-args", token.partition("=")[0]) for token in shlex.split(args.extra_args)]
        + [("--extra-env-vars", var) for var in command_utils.resolve_extra_env_vars({}, args)]
        + [
            ("the shell", var)
            for var, value in _agent_limits(args).items()
            if os.getenv(var, "").strip() not in ("", value)
        ]
    )
    for option, name in overrides:
        if name in _SHARED_WITH_THE_AGENT:
            raise ValueError(
                f"{option} sets {name}, which the trainer and computer-1 must both see; pass the launcher's "
                f"{_SHARED_WITH_THE_AGENT[name]} instead"
            )


def _media_args(args: ScriptArgs) -> str:
    if not args.inline_media:
        return f"--shared-media-dir {args.media_dir or f'{args.output_dir}/{args.run_id}/media'} "
    if args.media_dir:
        raise ValueError("--media-dir and --inline-media are alternatives: pick one way to carry the screenshots")
    return "--inline-media "


def _worker_env(args: ScriptArgs) -> dict[str, str]:
    """The Harbor example's worker env, this launcher's limits, and any HARBOR_CUA_* the shell sets."""
    return {
        **launch_common.harbor_env_vars(args, agent_worker=bool(args.agent_worker)),
        **{var: value for var, value in os.environ.items() if var.startswith("HARBOR_CUA_") and value.strip()},
        **_agent_limits(args),
    }


def prepare(args: ScriptArgs):
    U = args.create_backend()
    U.exec_command_cpu(f"mkdir -p {args.model_dir}")
    U.exec_command_cpu(f"hf download Qwen/{MODEL_NAME} --local-dir {args.model_dir}/{MODEL_NAME}")


def execute(args: ScriptArgs):
    _check_overrides(args)
    U = args.create_backend()
    run_dir = f"{args.output_dir}/{args.run_id}"

    # Bridge mode reads the HF weights directly: a fresh --load directory starts from --ref-load.
    ckpt_args = (
        f"--hf-checkpoint {args.model_dir}/{MODEL_NAME} "
        f"--ref-load {args.model_dir}/{MODEL_NAME} "
        f"--load {run_dir}/checkpoints "
        f"--save {run_dir}/checkpoints "
        f"--save-interval {args.save_interval} "
        f"--save-hf {run_dir}/hf/iter_{{rollout_id}} "
        "--megatron-to-hf-mode bridge "
    )

    rollout_args = (
        f"--prompt-data {args.prompt_data} "
        "--input-key prompt "
        f"--metadata-key {launch_common.METADATA_KEY} "
        "--apply-chat-template "
        """--apply-chat-template-kwargs '{"enable_thinking": false}' """
        "--rollout-shuffle "
        f"--num-rollout {args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--num-steps-per-rollout {args.num_steps_per_rollout} "
        f"--rollout-max-response-len {args.max_response_len} "
        "--rollout-temperature 1.0 "
        "--rollout-top-p 1.0 "
        "--rollout-top-k -1 "
        f"--max-seq-len {args.max_seq_len} "
    )

    eval_args = (
        (
            f"--eval-interval {args.eval_interval} "
            f"--eval-prompt-data heldout {args.eval_prompt_data} "
            f"--n-samples-per-eval-prompt {args.n_samples_per_eval_prompt} "
            "--eval-temperature 1.0 "
            "--eval-top-p 1.0 "
        )
        if args.eval_prompt_data
        else ""
    )

    # The reward hook and metrics come from the agent-server example, as in the Harbor example.
    agent_args = (
        "--custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate "
        "--custom-agent-function-path cua_agent_function.run "
        "--custom-rm-path generate.reward_func "
        "--rollout-function-path generate.RolloutFn "
        f"--tito-model {TITO_MODEL} "
        "--session-server-port 30000 "
        f"--session-server-workers {args.session_server_workers} "
        + (
            f"--session-server-external-host {args.session_server_external_host} "
            if args.session_server_external_host
            else ""
        )
        + (
            f"--custom-agent-function-mode worker --custom-agent-function-worker {args.agent_worker} "
            if args.agent_worker
            else ""
        )
    )

    # Screenshots ride the tree session server in token space; SGLang expands them, the trainer rebuilds them.
    session_image_args = (
        "--use-session-server v2 "
        "--multimodal-token-space-processing "
        "--sglang-enable-token-space-processor "
        f"{_media_args(args)}"
    )

    grpo_args = (
        "--advantage-estimator grpo "
        "--kl-loss-coef 0.00 "
        "--kl-loss-type low_var_kl "
        "--kl-coef 0.00 "
        "--entropy-coef 0.00 "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
        "--eps-clip-c 3.0 "
        "--use-tis "
    )

    optimizer_args = (
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
        "--use-distributed-optimizer "
    )

    # One GPU per engine keeps the vision tower unsharded, as the trainer runs it.
    sglang_args = "--rollout-num-gpus-per-engine 1 " "--sglang-mem-fraction-static 0.6 "

    perf_args = (
        "--tensor-model-parallel-size 4 "
        "--sequence-parallel "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--use-dynamic-batch-size "
        f"--max-tokens-per-gpu {args.max_tokens_per_gpu} "
    )

    misc_args = (
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 "
        "--attention-backend flash "
        # a rollout of screenshot episodes takes rank 0 past the default NCCL watchdog while it dispatches
        "--distributed-timeout-minutes 60 "
        "--update-weight-buffer-size 536870912 "
        f"--actor-num-nodes {args.num_nodes} "
        f"--actor-num-gpus-per-node {args.num_gpus_per_node} "
        "--colocate "
    )

    train_args = (
        f"{ckpt_args} "
        f"{rollout_args} "
        f"{eval_args} "
        f"{agent_args} "
        f"{session_image_args} "
        f"{grpo_args} "
        f"{optimizer_args} "
        f"{command_utils.get_default_wandb_args(__file__, run_id=args.run_id)} "
        f"{perf_args} "
        f"{sglang_args} "
        f"{misc_args} "
        f"{args.extra_args} "
    )

    if not args.agent_worker:  # the worker host reads its own task dirs
        for data in filter(None, (args.prompt_data, args.eval_prompt_data)):
            launch_common.preflight_task_dirs(data, args.harbor_tasks_dir)
    U.execute_train(
        train_args=train_args,
        config=args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=MEGATRON_MODEL_TYPE,
        megatron_path=args.megatron_path,
        extra_env_vars=_worker_env(args),
        extra_python_paths=[str(CUA_DIR), *launch_common.agentic_pythonpath_dirs()],
    )


@command_utils.dataclass_cli
def main(args: ScriptArgs):
    _check_overrides(args)
    if not args.skip_prepare:
        prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
