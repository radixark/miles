"""GRPO for Qwen3.8-27B as a computer-use agent: Harbor's computer-1 drives a desktop sandbox, one screenshot per turn.

Each rollout runs one Harbor trial in-process (``cua_agent_function.run``): computer-1 reads the screen, the
policy answers with one JSON action clicking on Qwen's 0..999 grid, and the task's verifier scores the end state.
The screenshots reach the trainer as session images: the tree session server keeps them in token space, SGLang
expands them, and every trainer rank rebuilds the same tensors from the media they share.

The defaults are the validated Lite.OSWorld recipe (see README): thinking off, 30 turns, replies up to 1,024
tokens in a 32k window, 32 prompts x 8 samples per rollout and two optimizer steps on each, lr 1e-6, TIS, no KL.

Needs: the Harbor fork and a sandbox backend (``examples/experimental/harbor/README.md``), Harbor task dirs whose
image runs the desktop, and a JSONL whose rows carry ``prompt`` and ``metadata.instance_id``; ``lite_osworld/``
builds the template, task dirs and JSONL files of the validated recipe.

Args:
    --prompt-data: Training JSONL, one row per task.
    --eval-prompt-data: Held-out JSONL, evaluated every ``--eval-interval`` rollouts (none when empty).
    --harbor-tasks-dir: One Harbor task dir per ``metadata.instance_id``.
    --harbor-env-type: Harbor environment type the sandboxes run on (``e2b``, ``agentenv``, ``daytona``, ...).
    --agent-worker: URL of an agent worker running the trials off the GPU box (README section "Agent worker").
    --media-dir: Directory every engine and trainer rank reads; ``--inline-media`` carries the images instead.
    --skip-prepare: Skip downloading the model into ``--model-dir``.

Example (the README's launch section has the full environment):
    HARBOR_ENV_TYPE=e2b HARBOR_CUA_DESKTOP=existing python examples/experimental/cua/run_qwen3_8_27b_cua.py \\
        --eval-prompt-data /root/datasets/cua/eval.libreoffice.jsonl \\
        --harbor-tasks-dir /root/datasets/cua/tasks --session-server-external-host "$HEAD_NODE_ADDRESS"
"""

import os
import shlex
from dataclasses import dataclass

import typer
from cua_launch import METADATA_KEY, cua_env_vars, cua_pythonpath_dirs, cua_train_args, preflight_task_dirs

from miles.utils.external_utils import command_utils

MODEL_NAME = "Qwen3.8-27B"
MEGATRON_MODEL_TYPE = "qwen3.8-27B"
# the TITO family of the Qwen3.8 chat template
TITO_MODEL = "qwen38small"


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    run_id: str = command_utils.create_run_id()
    num_gpus_per_node: int = 8
    model_dir: str = "/root/models"
    megatron_path: str = "/root/Megatron-LM"
    skip_prepare: bool = False

    # Data
    prompt_data: str = "/root/datasets/cua/train.libreoffice.jsonl"
    eval_prompt_data: str = ""

    # Training
    num_rollout: int = 30
    rollout_batch_size: int = 32
    n_samples_per_prompt: int = 8
    num_steps_per_rollout: int = 2
    # one reply's token cap, and the window a trial's whole conversation must fit
    max_response_len: int = 1024
    max_seq_len: int = 32768
    max_tokens_per_gpu: int = 8192
    eval_interval: int = 5
    n_samples_per_eval_prompt: int = 8
    save_interval: int = 5
    extra_args: str = ""

    # Session images: a directory every engine and trainer rank reads, or inline in the session
    media_dir: str = ""
    inline_media: bool = False

    # Harbor (see examples/experimental/harbor/harbor_agent_function.py for what each does)
    harbor_env_type: str = os.environ.get("HARBOR_ENV_TYPE", "")
    harbor_env_kwargs: str = os.environ.get("HARBOR_ENV_KWARGS", "")
    harbor_tasks_dir: str = os.environ.get("HARBOR_TASKS_DIR", "/root/datasets/cua/tasks")
    harbor_trials_dir: str = os.environ.get("HARBOR_TRIALS_DIR", "/tmp/harbor_trials")
    agent_model_name: str = os.environ.get("AGENT_MODEL_NAME", "model")
    agent_timeout: int = int(os.environ.get("AGENT_TIMEOUT", "900"))
    daytona_api_key_file: str = os.environ.get("DAYTONA_API_KEY_FILE", "")
    e2b_api_key_file: str = os.environ.get("E2B_API_KEY_FILE", "")
    modal_config_file: str = os.environ.get("MODAL_CONFIG_PATH", "")
    novita_api_key_file: str = os.environ.get("NOVITA_API_KEY_FILE", "")

    # computer-1 (see cua_agent_function.py and computer_1_patches.py)
    max_turns: int = int(os.environ.get("HARBOR_AGENT_MAX_ITERATIONS", "30"))
    coordinate_space: str = os.environ.get("HARBOR_CUA_COORDINATE_SPACE", "normalized_0_999")

    session_server_workers: int = 4
    session_server_external_host: str = ""
    agent_worker: str = ""
    miles_host_ip: str = os.environ.get("MILES_HOST_IP", "")


# what the launcher tells both the trainer and computer-1, so an override of one side alone is refused
_SHARED_WITH_THE_AGENT = {
    "--max-seq-len": "--max-seq-len",
    "--rollout-max-response-len": "--max-response-len",
    "AGENT_MAX_INPUT_TOKENS": "--max-seq-len",
    "AGENT_MAX_OUTPUT_TOKENS": "--max-response-len",
}


def _check_overrides(args: ScriptArgs) -> None:
    overrides = [("--extra-args", token.partition("=")[0]) for token in shlex.split(args.extra_args)] + [
        ("--extra-env-vars", var) for var in command_utils.resolve_extra_env_vars({}, args)
    ]
    for option, name in overrides:
        if name in _SHARED_WITH_THE_AGENT:
            raise ValueError(
                f"{option} sets {name}, which the trainer and computer-1 must both see; pass the launcher's "
                f"{_SHARED_WITH_THE_AGENT[name]} instead"
            )


def _media_dir(args: ScriptArgs) -> str:
    if args.inline_media:
        if args.media_dir:
            raise ValueError("--media-dir and --inline-media are alternatives: pick one way to carry the screenshots")
        return ""
    return args.media_dir or f"{args.output_dir}/{args.run_id}/media"


def _worker_env(args: ScriptArgs) -> dict[str, str]:
    env = cua_env_vars(args, agent_worker=bool(args.agent_worker))
    # the launcher's values win over the same vars exported in its shell, which seed their defaults
    env.update(
        {
            "AGENT_MAX_INPUT_TOKENS": str(args.max_seq_len),
            "AGENT_MAX_OUTPUT_TOKENS": str(args.max_response_len),
            "HARBOR_AGENT_MAX_ITERATIONS": str(args.max_turns),
            "HARBOR_CUA_COORDINATE_SPACE": args.coordinate_space,
        }
    )
    if args.miles_host_ip:
        env["MILES_HOST_IP"] = args.miles_host_ip
    return env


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
        f"--metadata-key {METADATA_KEY} "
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

    agent_args = cua_train_args(
        tito_model=TITO_MODEL,
        session_server_workers=args.session_server_workers,
        shared_media_dir=_media_dir(args),
        session_server_external_host=args.session_server_external_host,
        agent_worker=args.agent_worker,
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
            preflight_task_dirs(data, args.harbor_tasks_dir)
    U.execute_train(
        train_args=train_args,
        config=args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=MEGATRON_MODEL_TYPE,
        megatron_path=args.megatron_path,
        extra_env_vars=_worker_env(args),
        extra_python_paths=cua_pythonpath_dirs(),
    )


@command_utils.dataclass_cli
def main(args: ScriptArgs):
    if not args.skip_prepare:
        prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
