from model_args_utils import moe_layer_freq


def model_args(
    prelude_layers: int = 26,
    loop_layers: int = 28,
    loop_cycles: int = 2,
    coda_layers: int = 24,
    n_dense_layers: int = 3,
    hidden_size: int = 6144,
    ffn_hidden_size: int = 12288,
    num_attention_heads: int = 64,
    num_experts: int = 256,
    moe_router_topk: int = 8,
    moe_ffn_hidden_size: int = 2048,
    q_lora_rank: int = 2048,
    qk_head_dim: int = 192,
    v_head_dim: int = 256,
    vocab_size: int = 154880,
    rotary_base: int = 8000000,
) -> str:
    # Megatron builds one layer per effective slot: the loop layers run loop_cycles times, and the
    # later-cycle slots are parameter-free aliases of the first cycle's layers.
    num_slots = prelude_layers + loop_cycles * loop_layers + coda_layers
    return (
        "--spec miles_plugins.models.glm_loop.glm_loop get_glm_loop_spec "
        f"--num-layers {num_slots} "
        f"--moe-layer-freq {moe_layer_freq(nlayers=num_slots, first_k_dense_replace=n_dense_layers)} "
        # MoE
        f"--num-experts {num_experts} "
        f"--moe-shared-expert-intermediate-size {moe_ffn_hidden_size} "
        f"--moe-router-topk {moe_router_topk} "
        "--moe-grouped-gemm "
        "--moe-permute-fusion "
        f"--moe-ffn-hidden-size {moe_ffn_hidden_size} "
        "--moe-router-score-function sigmoid "
        "--moe-router-pre-softmax "
        "--moe-router-enable-expert-bias "
        "--moe-router-bias-update-rate 0 "
        "--moe-router-load-balancing-type seq_aux_loss "
        "--moe-router-topk-scaling-factor 2.5 "
        "--moe-aux-loss-coeff 0 "
        "--moe-router-dtype fp32 "
        # backbone
        "--make-vocab-size-divisible-by 16 "
        f"--hidden-size {hidden_size} "
        f"--ffn-hidden-size {ffn_hidden_size} "
        f"--num-attention-heads {num_attention_heads} "
        "--disable-bias-linear "
        "--swiglu "
        "--untie-embeddings-and-output-weights "
        "--normalization RMSNorm "
        f"--vocab-size {vocab_size} "
        # attention: MLA with DSA; text-only interleaved MRoPE is 1D RoPE
        "--position-embedding-type rope "
        "--no-position-embedding "
        f"--rotary-base {rotary_base} "
        "--qk-layernorm "
        "--multi-latent-attention "
        f"--q-lora-rank {q_lora_rank} "
        "--kv-lora-rank 512 "
        f"--qk-head-dim {qk_head_dim} "
        f"--v-head-dim {v_head_dim} "
        f"--kv-channels {qk_head_dim} "
        "--qk-pos-emb-head-dim 64 "
        "--enable-experimental "
    )
