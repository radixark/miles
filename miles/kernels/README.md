# miles.kernels

```
activation/        swiglu_fp32 (optional per-token scale and SiLU-output clamp) · short_conv_fp32
attention/
  dense/           dense_attention_backward
  dsa/             sparse_attention · lightning_indexer · indexer_logits[_sbhd] · indexer_topk_scores · kpool · topk
    tilelang/      one indexer + sparse attention pair; RoPE tail and attention sink are compile-time parameters
    triton/        indexer scores on tensor-core MMA (wgmma / tcgen05); IndexerConfig picks it per arch
  qsa/             qsa_sparse_attention · qsa_block_sparse_attention
  region_sparse/   sparse_region_attention (per-KV-group 8-token regions, head dim 192) · layout: query_blocks · token_region_bitmap · region_unions
embedding/         gather_ple_rows · ple_gate_conv
hyper_connection/  hc: hc_mix_inject · hc_combine    mhc: mhc_mix · mhc_aggregate
linear/            batch_invariant_linear (BF16 x @ w.T, FP64-GEMM rounding, independent of batch)
moe/               fused_experts
norm/              grouped_rmsnorm (device helpers shared by hc and ple)
position/          rope: apply_rotary_emb
quant/             fp8_blockwise_cast · act_quant · fake_quant_{fp8,fp4,compressed_kv} · fused_nvfp4_qdq · int4_fake/ (CUDA) ·
                   stochastic_round_to_bf16
softmax/           token_log_softmax
neuron/            flash_attention (causal within each packed segment; nkilib attention_cte / attention_bwd) ·
                   routed_experts (SwiGLU experts; NKI blockwise MoE kernels from torchtitan-neuron)
tpu/               flash_attention (causal within each segment; JAX's Pallas splash kernel through torch_tpu) · gated_delta_rule (Qwen3.5's gated delta-net per segment; plain torch)
```

- Only kernels we write (Triton, TileLang, CuTe, CUDA). A third-party kernel we merely call stays with its caller.
- Kernels for torch-neuronx (nkilib / NKI, through torch_neuronx's custom ops) live under `neuron/`, named by op inside
  it; only Neuron code paths import them. Their tests are in `tests/manual/neuron/` (on a trn host).
- Kernels for torch_tpu (Pallas, through torch_tpu's JAX bridge) live under `tpu/`, named by op inside it; they need
  jax and torch_tpu, so only TPU code paths import them. Their tests are in `tests/manual/tpu/` (on a TPU host) and
  `tests/fast/kernels/` (CPU, Pallas interpret mode).
- One directory per op. Names say what is computed, never the backend; a backend gets a subdirectory only when two coexist.
- Callers import the entry from the op's module or package, never an implementation file.
- No Megatron, no process groups, no env policy. Parallelism lives in `miles_plugins/models`.
- Variants are parameters, not copies.
- Every op has a torch-reference test in `tests/fast-gpu/kernels/<area>/`.
