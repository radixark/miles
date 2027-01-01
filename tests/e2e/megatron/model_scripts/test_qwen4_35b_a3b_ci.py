import os

from scripts.run_qwen3_8_next import _MODEL_REGISTRY, ScriptArgs, _train

from tests.ci.ci_register import register_cuda_ci
from tests.ci.metric_history import register_ci_gate


register_cuda_ci(
    est_time=1200,
    suite="stage-c-4-gpu-h200",
    labels=["megatron", "model-scripts"],
    hardware=["hopper"],
    num_gpus=4,
)

register_ci_gate(metric_key="train/grad_norm")
register_ci_gate(metric_key="train/ppo_kl")
register_ci_gate(metric_key="train/train_rollout_logprob_abs_diff")
register_ci_gate(metric_key="train/train_rollout_kl")
# 32 samples per step (4x8) with enable_thinking capped at 1024 tokens are 50-81% truncated;
# use a wide lower band so step-4 reward collapse still fails without binomial false positives.
register_ci_gate(metric_key="rollout/raw_reward", constraint={"rel_down": 0.6, "abs_floor_down": 0.2})
register_ci_gate(metric_key="perf/actor_train_mfu")


def _args() -> ScriptArgs:
    return ScriptArgs.from_env(
        model_name="Qwen4-35B-A3B",
        ckpt_dir="/root/models",
        num_nodes=1,
        num_gpus_per_node=4,
        num_rollout=5,
        rollout_max_response_len=1024,
        skip_saving=True,
        check_weight_update_equal=False,
        extra_args="--ci-test --ci-disable-kl-checker --ci-disable-logprobs-checker --ci-disable-weight-update-checker ",
    )


def prepare(args: ScriptArgs):
    U = args.create_backend()
    U.exec_command_cpu(f"mkdir -p {args.model_dir} {args.ckpt_dir} {args.data_dir}")
    U.exec_command_cpu(f"hf download Qwen/{args.model_name} --local-dir {args.hf_checkpoint}")
    U.hf_download_dataset("zhuzilin/dapo-math-17k", data_dir=args.data_dir)
    U.convert_checkpoint(
        model_name=_MODEL_REGISTRY[args.model_name],
        megatron_model_type=_MODEL_REGISTRY[args.model_name],
        num_gpus_per_node=args.num_gpus_per_node,
        dir_dst=args.ckpt_dir,
        hf_checkpoint=args.hf_checkpoint,
        megatron_path=args.megatron_path,
        extra_args="--tensor-model-parallel-size 2 --pipeline-model-parallel-size 1",
        command_env_vars={"CONVERT_KEEP_PP1": "1", "CUDA_DEVICE_MAX_CONNECTIONS": "1"},
    )


def execute(args: ScriptArgs):
    _train(args)


if __name__ == "__main__":
    args = _args()
    prepare(args)
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    execute(args)
