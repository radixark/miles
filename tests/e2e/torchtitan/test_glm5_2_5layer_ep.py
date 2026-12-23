from tests.ci.ci_register import register_cuda_ci
from tests.e2e.torchtitan._common import CaseConfig, execute, prepare

import miles.utils.external_utils.command_utils.legacy as U

register_cuda_ci(
    est_time=900, suite="stage-c-8-gpu-h200", labels=["torchtitan", "replay"], hardware=["hopper"], num_gpus=8
)

# GLM-5.2's first 5 layers (3 dense + 2 MoE) on the glm_moe_dsa package, which supports FSDP + EP only. With
# Adam state on the GPUs, four H200s run out of memory from the second step on, so the trainer spans eight.
# Layers 1-3 run the DSA indexer and layers 4-5 reuse layer 3's top-k. Responses up to 3072 tokens take
# sequences past index_topk = 2048, so training attends sparsely. The engines use the GLM-5.2 recipe's DSA
# backends, at the size of the Megatron 5-layer case's engine.
#
# Training replays the rollout's expert routing, read back from the output store, and --ci-test compares every
# replayed pick with the trainer's own. A pruned checkpoint solves no task, and all-zero rewards leave GRPO
# without a gradient, so rewards are random: every step updates and re-syncs the weights.
#
# Indexer replay stays off: the SGLang in the image returns the top-k of prefill rows in prefill-batch positions
# instead of sequence positions, which no trainer can replay. The engines are already laid out for it (SGLang
# captures the top-k under DP attention only, and pins a host buffer for it per KV token), so enabling it is
# adding --use-rollout-indexer-replay.
CASE = CaseConfig(
    model_repo="Pinaster/GLM-5.2_5layer",
    titan_model_name="glm_moe_dsa",
    titan_model_flavor="5layer",
    num_gpus=8,
    ep_size=8,
    rollout_num_gpus_per_engine=2,
    seq_len=4096,
    max_response_len=3072,
    use_r3=True,
    num_rollout=3,
    extra_args=(
        "--rm-type random "
        # a partial model's rollout is 16 samples
        "--rollout-batch-size 4 "
        "--global-batch-size 16 "
        # sized for the indexer top-k: 5 layers x 2048 int32 ids per token, about 2.1 GiB for 16 responses of 3k tokens
        f"{U.get_output_store_args(global_segment_size='8gb')}"
        "--sglang-attn-dp-size 2 "
        "--sglang-ep-size 2 "
        "--sglang-moe-dense-tp-size 1 "
        "--sglang-enable-dp-lm-head "
        "--sglang-attention-backend nsa "
        "--sglang-dsa-prefill-backend flashmla_sparse "
        "--sglang-dsa-decode-backend flashmla_kv "
        "--sglang-kv-cache-dtype fp8_e4m3 "
        "--sglang-page-size 64 "
        # the indexer top-k host buffer is 41 KB per KV token and engine rank here
        "--sglang-max-total-tokens 500000 "
        # a pruned checkpoint samples near-uniform tokens, so the checker's entropy bound cannot hold (as in the
        # Megatron 5-layer case)
        "--ci-disable-logprobs-checker "
    ),
)


if __name__ == "__main__":
    prepare(CASE)
    execute(CASE, wandb_file=__file__)
