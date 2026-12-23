import dataclasses

from tests.ci.ci_register import register_cuda_ci
from tests.e2e.torchtitan._common import execute
from tests.e2e.torchtitan.test_glm_loop_15layer_ep import CASE as FULL_PARAMETER_CASE
from tests.e2e.torchtitan.test_glm_loop_15layer_ep import prepare

register_cuda_ci(
    est_time=1200,
    suite="stage-c-8-gpu-h200",
    labels=["torchtitan", "replay", "lora"],
    hardware=["hopper"],
    num_gpus=8,
    disabled="needs a CI image with the GLM LoopLM engine and the unpublished checkpoint under /root/models",
)

# The full-parameter 15-layer GLM LoopLM case with rank-16 adapters instead: on the four attention projections
# that take one, the dense MLPs and the shared experts of every checkpoint layer. Routed experts, kv_b_proj, the
# indexer, the routers and the damp gates stay frozen. A loop layer's adapter is one set of weights used in
# both cycles. Each sync streams the adapters to the engines, and --check-lora-weight-equal checksums every
# streamed tensor.
_LAYERS = "model.language_model.layers.*"
_TARGETS = ",".join(
    [f"{_LAYERS}.self_attn.{name}" for name in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj")]
    + [f"{_LAYERS}.mlp.{name}" for name in ("gate_proj", "up_proj", "down_proj")]
    + [f"{_LAYERS}.mlp.shared_experts.{name}" for name in ("gate_proj", "up_proj", "down_proj")]
)

CASE = dataclasses.replace(
    FULL_PARAMETER_CASE,
    extra_args=FULL_PARAMETER_CASE.extra_args
    + (
        f"--lora-rank 16 --lora-alpha 32 --target-modules {_TARGETS} --lr 1e-5 "
        "--check-lora-weight-equal "
        # the engines keep the frozen base on the host across the rollout / training swap, so a sync sends only
        # the adapters
        "--lora-base-cpu-backup "
        # the engine serves adapters on the Triton MoE runner with the shared expert kept apart from the routed ones
        "--sglang-lora-backend triton "
        "--sglang-max-lora-rank 16 "
        "--sglang-moe-runner-backend triton "
        "--sglang-disable-shared-experts-fusion "
    ),
)


if __name__ == "__main__":
    prepare()
    execute(CASE, wandb_file=__file__)
