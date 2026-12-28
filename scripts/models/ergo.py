from model_args_utils import moe_layer_freq


def model_args(nlayers: int = 64, num_experts: int = 256) -> str:
    return (
        "--custom-model-provider-path miles_plugins.models.ergo.ergo_model_provider "
        "--disable-bias-linear "
        f"--num-layers {nlayers} "
        "--hidden-size 8192 "
        # the leading dense block; the MoE widths are below
        "--ffn-hidden-size 32768 "
        "--squared-relu "
        "--num-attention-heads 64 "
        "--group-query-attention "
        "--num-query-groups 8 "
        "--kv-channels 128 "
        "--normalization RMSNorm "
        "--norm-epsilon 1e-12 "
        "--qk-layernorm "
        "--fp32-residual-connection "
        "--hidden-dropout 0 "
        "--attention-dropout 0 "
        "--attention-softmax-in-fp32 "
        "--untie-embeddings-and-output-weights "
        "--vocab-size 262144 "
        "--make-vocab-size-divisible-by 128 "
        # every 4th layer is global: full causal attention without positions; the others see themselves
        # and the 511 tokens before them, with interleaved RoPE
        "--position-embedding-type rope "
        "--rotary-base 1000000 "
        "--rotary-interleaved "
        "--no-rope-freq 4 "
        "--window-size 511,0 "
        "--window-attn-skip-freq 4 "
        f"--num-experts {num_experts} "
        f"--moe-layer-freq {moe_layer_freq(nlayers=nlayers, first_k_dense_replace=1)} "
        "--moe-ffn-hidden-size 4096 "
        "--moe-shared-expert-intermediate-size 8192 "
        "--moe-router-topk 8 "
        "--moe-router-score-function sigmoid "
        "--moe-router-enable-expert-bias "
        "--moe-router-topk-scaling-factor 2.8284271247461903 "
        "--moe-router-load-balancing-type none "
        "--moe-aux-loss-coeff 0 "
        "--moe-router-bias-update-rate 0 "
        "--moe-router-dtype fp32 "
        "--moe-token-dispatcher-type alltoall "
        "--moe-grouped-gemm "
        # each expert's output is RMS-normalized before its routing weight applies at the combine
        "--moe-combine-in-fp32 "
    )
