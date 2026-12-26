import os

from scripts.run_ergo import ScriptArgs, _prepare_download, _prepare_torch_dist, _train
from tests.ci.ci_register import register_cuda_ci
from tests.ci.metric_history import register_ci_gate

# Smoke test for scripts/run_ergo.py --train-mode lora on the 4-layer, 64-expert slice: online-MXFP8 DeepGEMM
# experts (Blackwell only), one TP4/EP4 engine, attention / shared-expert / routed-expert adapters synced every
# rollout and verified by checksum, rollout routing replay on. Functionality, not accuracy.

register_cuda_ci(
    est_time=1440,
    suite="stage-c-4-gpu-b200",
    labels=["megatron", "model-scripts", "lora"],
    hardware=["blackwell"],
    num_gpus=4,
)

register_ci_gate(metric_key="train/grad_norm")
register_ci_gate(metric_key="train/ppo_kl")
register_ci_gate(metric_key="train/train_rollout_logprob_abs_diff")
register_ci_gate(metric_key="train/train_rollout_kl")
# deterministic_random scores each sample by a hash bit, so raw_reward is a coin flip over 16
# samples with nothing to regress; track it instead of judging it
register_ci_gate(metric_key="rollout/raw_reward", constraint=None)
register_ci_gate(metric_key="perf/actor_train_mfu")


def _args() -> ScriptArgs:
    return ScriptArgs.from_env(
        model_name="Ergo-4layer-64experts",
        train_mode="lora",
        lora_routed_experts=True,
        task="gsm8k",
        # the pruned model scores 0 on gsm8k, which zeroes every advantage; a fixed pseudo-random
        # reward keeps the adapter moving so the weight sync carries real deltas
        reward_model="deterministic_random",
        num_nodes=1,
        num_gpus_per_node=4,
        lora_rank=32,
        lora_alpha=64,
        num_rollout=2,
        rollout_batch_size=4,
        n_samples_per_prompt=4,
        global_batch_size=16,
        rollout_max_response_len=256,
        check_lora_weight_equal=True,
        skip_saving=True,
        extra_args=(
            "--ci-test --no-enable-sample-ownership-checker "
            # the trainer's own forward is not bitwise repeatable on this MoE, so step-0 ppo_kl is not 0
            "--ci-disable-kl-checker "
            # online-MXFP8 rollout vs bf16 trainer sits above the checker's 0.03 tolerance
            "--ci-disable-logprobs-checker "
        ),
    )


def prepare(args: ScriptArgs):
    _prepare_download(args)
    _prepare_torch_dist(args)


def execute(args: ScriptArgs):
    _train(args)


if __name__ == "__main__":
    args = _args()
    prepare(args)
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    execute(args)
