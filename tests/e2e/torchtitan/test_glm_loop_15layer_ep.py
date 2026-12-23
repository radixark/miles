import os

from tests.ci.ci_register import register_cuda_ci
from tests.e2e.torchtitan._common import CaseConfig, execute

import miles.utils.external_utils.command_utils.legacy as U

register_cuda_ci(
    est_time=1200,
    suite="stage-c-8-gpu-h200",
    labels=["torchtitan", "replay"],
    hardware=["hopper"],
    num_gpus=8,
    disabled="needs a CI image with the GLM LoopLM engine and the unpublished checkpoint under /root/models",
)

# A 15-layer cut of GLM LoopLM (7 prelude + 4 loop + 4 coda layers, 16 routed experts, the loop run twice) on
# the glm_loop package, which supports FSDP + EP only. Full-parameter training; the damp gates train too.
# Responses up to 3072 tokens take sequences past index_topk = 2048 and past the 128-token window of the
# second cycle, so both attention banks of that cycle are sparse.
#
# Training replays the rollout's expert routing and indexer top-k, read back from the output store, and
# --ci-test compares every replayed pick with the trainer's own. A loop layer's router runs once per cycle
# and replays one stream per run. A pruned checkpoint solves no task, so rewards are random: every step
# updates and re-syncs the weights.
#
# The checkpoint is not published. Cast the FP8 cut to bf16 with tools/fp8_cast_bf16.py, drop
# quantization_config from its config.json, and link the result at CASE.model_dir.
CASE = CaseConfig(
    model_repo="GLM-5.4-15layer-16experts-bf16",
    titan_model_name="glm_loop",
    titan_model_flavor="15layer",
    num_gpus=8,
    ep_size=8,
    rollout_num_gpus_per_engine=2,
    seq_len=4096,
    max_response_len=3072,
    use_r3=True,
    num_rollout=3,
    extra_args=(
        "--use-rollout-indexer-replay "
        "--rm-type random "
        # a partial model's rollout is 16 samples
        "--rollout-batch-size 4 "
        "--global-batch-size 16 "
        # a rollout's replay arrays: 16 responses x up to 4096 tokens x 156 KB of indexer top-k per token
        f"{U.get_output_store_args(global_segment_size='16gb')}"
        "--sglang-attn-dp-size 2 "
        "--sglang-ep-size 2 "
        "--sglang-moe-dense-tp-size 1 "
        "--sglang-enable-dp-lm-head "
        # the DSA backends the loop model was checked with against the HF reference: the engine's defaults
        # (sparse prefill and decode over a bf16 KV cache) and the flashinfer top-k
        "--sglang-dsa-topk-backend flashinfer "
        # the checkpoint carries a vision tower, which the text-only run never calls
        "--sglang-mm-attention-backend triton_attn "
        # the engine pins 19 slots x 2048 int32 ids = 156 KB of indexer top-k per KV token and engine rank
        "--sglang-max-total-tokens 65536 "
        # a pruned checkpoint samples near-uniform tokens, so the checker's entropy bound cannot hold
        "--ci-disable-logprobs-checker "
    ),
)


def prepare() -> None:
    if not os.path.isdir(CASE.model_dir):
        raise FileNotFoundError(f"{CASE.model_dir} is not there: the checkpoint is not published, see above")
    U.exec_command_cpu("mkdir -p /root/datasets")
    U.hf_download_dataset("zhuzilin/dapo-math-17k")


if __name__ == "__main__":
    prepare()
    execute(CASE, wandb_file=__file__)
