"""Kimi-K3.1's DSA attention under zigzag context parallelism against the same layer at CP 1.

    torchrun --nproc_per_node=2 tests/fast-gpu/test_kimi_k31_dsa_cp.py

One packed batch, with a sequence longer than the index top-k, runs at CP 1 on every rank and then split
over CP 2. Feeding both runs the CP-1 top-k pins the gathered KV to global packed key positions, the space
rollout indexer replay rebases into; the native run pins the gathered index-K.
"""

import os
import sys
from datetime import timedelta

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.experimental_attention_variant import dsa_cudnn_kernels
from megatron.core.transformer.transformer_config import MLATransformerConfig
from tests.ci.ci_register import register_cuda_ci

from miles.utils.replay_base import indexer_replay_manager
from miles_plugins.models.kimi_k3.model import configure_kimi_k3
from miles_plugins.models.kimi_k31.model import KimiK31DSAAttention, KimiK31NativeDSAAttention, configure_kimi_k31_dsa

register_cuda_ci(est_time=100, suite="stage-b-2-gpu-h200", labels=["precision"], hardware=["hopper"], num_gpus=2)

SEQLENS = [3072, 1024]
TOLERANCE = 2e-2
GRAD_WEIGHTS = ("q_a_proj.weight", "kv_a_proj_with_mqa.weight", "kv_b_proj.weight", "o_proj.weight")
DSA_CONFIG = {
    "dsa_layers": [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 93],
    "index_topk": 2048,
    "index_head_dim": 128,
    "index_num_heads": 32,
}


def _config(cp: int, native_cudnn: bool = False) -> MLATransformerConfig:
    extra = {}
    if native_cudnn:
        extra = dict(
            experimental_attention_variant="dsa",
            dsa_kernel_backend="cudnn",
            dsa_indexer_n_heads=DSA_CONFIG["index_num_heads"],
            dsa_indexer_head_dim=DSA_CONFIG["index_head_dim"],
            dsa_indexer_topk=DSA_CONFIG["index_topk"],
            dsa_indexer_topk_backend="flashinfer",
            dsa_indexer_topk_deterministic=False,
            dsa_indexer_topk_tie_break=1,
            dsa_indexer_rope_interleaved=False,
            dsa_indexer_rotate_activation=False,
            dsa_indexer_k_norm_epsilon=1e-5,
            dsa_indexer_k_norm_fp32=True,
            dsa_indexer_loss_coeff=0.0,
            cp_comm_type="allgather",
        )
    config = MLATransformerConfig(
        num_layers=4,
        hidden_size=7168,
        ffn_hidden_size=33792,
        num_attention_heads=96,
        num_query_groups=96,
        kv_channels=256,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_head_dim=128,
        qk_pos_emb_head_dim=64,
        v_head_dim=128,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        add_bias_linear=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        num_moe_experts=64,
        moe_ffn_hidden_size=3072,
        moe_latent_size=3584,
        context_parallel_size=cp,
        **extra,
    )
    configure_kimi_k3(config)
    configure_kimi_k31_dsa(config, DSA_CONFIG, topk_backend="torch")
    return config


def _load_native_state(layer: KimiK31NativeDSAAttention, miles_state: dict[str, torch.Tensor]) -> None:
    rename = {
        "indexer.wq_b.weight": "core_attention.indexer.linear_wq_b.weight",
        "indexer.wk.weight": "core_attention.indexer.linear_wk.weight",
        "indexer.k_norm.weight": "core_attention.indexer.k_norm.weight",
        "indexer.k_norm.bias": "core_attention.indexer.k_norm.bias",
        "indexer.weights_proj.weight": "core_attention.indexer.linear_weights_proj.weight",
    }
    native_state = {rename.get(k, k): v.clone() for k, v in miles_state.items() if not k.endswith("_extra_state")}
    missing, unexpected = layer.load_state_dict(native_state, strict=False)
    missing = [k for k in missing if not k.endswith("_extra_state")]
    assert not missing and not unexpected, f"state_dict mismatch: missing={missing}, unexpected={unexpected}"


def _setup(cp: int):
    parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(context_parallel_size=cp)
    model_parallel_cuda_manual_seed(1234)


def _zigzag(full: torch.Tensor, rank: int, size: int) -> torch.Tensor:
    parts = []
    for segment in full.split(SEQLENS):
        chunks = segment.chunk(2 * size)
        parts += [chunks[rank], chunks[2 * size - 1 - rank]]
    return torch.cat(parts)


def _rel_err(ref: torch.Tensor, out: torch.Tensor) -> float:
    return ((out.float() - ref.float()).norm() / ref.float().norm()).item()


def _run(layer, x, grad, params):
    x = x.unsqueeze(1).contiguous().requires_grad_()
    out, _ = layer(x, packed_seq_params=params)
    out.backward(grad.unsqueeze(1))
    named = dict(layer.named_parameters())
    return out[:, 0].detach(), x.grad[:, 0], {name: named[name].grad.clone() for name in GRAD_WEIGHTS}


def _non_native_causal_topk(topk: int) -> torch.Tensor:
    """Valid causal global packed key positions picking the oldest keys per segment, distinct from native top-k."""
    rows, start = [], 0
    for seg_len in SEQLENS:
        q = torch.arange(seg_len, device="cuda", dtype=torch.int32).unsqueeze(1)
        cols = torch.arange(topk, device="cuda", dtype=torch.int32).unsqueeze(0)
        rows.append(torch.where(cols <= q, start + cols, -1))
        start += seg_len
    return torch.cat(rows, dim=0)


def _fail_indexer(*_args, **_kwargs):
    raise AssertionError("frozen indexer should not run during pure replay")


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=300))
    world = dist.get_world_size()
    cu_seqlens = torch.tensor([0, *torch.tensor(SEQLENS).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=max(SEQLENS),
        max_seqlen_kv=max(SEQLENS),
    )
    torch.manual_seed(0)
    x = torch.randn(sum(SEQLENS), 7168, device="cuda", dtype=torch.bfloat16) * 0.5
    grad = torch.randn_like(x)
    replayed_topk = _non_native_causal_topk(DSA_CONFIG["index_topk"])

    _setup(cp=1)
    indexer_replay_manager.enabled = False
    indexer_replay_manager.replays.clear()
    reference = KimiK31DSAAttention(_config(cp=1), layer_number=4).cuda()
    state = {name: tensor.clone() for name, tensor in reference.state_dict().items()}
    refs = {"native": _run(reference, x, grad, params)}

    fused_calls = []
    orig_fused = dsa_cudnn_kernels.run_fused_dsa_attention

    def _spy_fused(*args, **kwargs):
        result = orig_fused(*args, **kwargs)
        fused_calls.append(result is not None)
        return result

    dsa_cudnn_kernels.run_fused_dsa_attention = _spy_fused
    try:
        native_cp1 = KimiK31NativeDSAAttention(
            _config(cp=1, native_cudnn=True), layer_number=4, cp_comm_type="allgather"
        ).cuda()
        _load_native_state(native_cp1, state)
        refs["megatron_cudnn"] = _run(native_cp1, x, grad, params)
    finally:
        dsa_cudnn_kernels.run_fused_dsa_attention = orig_fused
    assert fused_calls == [True], f"Kimi-K3.1 native Megatron cuDNN CP=1 must hit fused cuDNN path: {fused_calls}"

    indexer_replay_manager.enabled = True
    indexer_replay_manager.enable_check_replay_result = False
    indexer_replay_manager.stage = "replay_forward"
    indexer_replay_manager.replays.clear()
    ref_replay = KimiK31DSAAttention(_config(cp=1), layer_number=4).cuda()
    ref_replay.load_state_dict(state)
    ref_replay.indexer.forward = _fail_indexer
    ref_replay.indexer_replay.record(replayed_topk)
    refs["replayed"] = _run(ref_replay, x, grad, params)
    assert (
        _rel_err(refs["native"][0], refs["replayed"][0]) > TOLERANCE
    ), "non-native replayed indices must produce an output distinguishable from native top-k"

    _setup(cp=world)
    rank, cp_group = parallel_state.get_context_parallel_rank(), parallel_state.get_context_parallel_group()
    errors = {}
    out_m, dx_m, grads_m = refs["megatron_cudnn"]
    out_n, dx_n, grads_n = refs["native"]
    errors["cp1_megatron_vs_miles_out"] = _rel_err(out_n, out_m)
    errors["cp1_megatron_vs_miles_dx"] = _rel_err(dx_n, dx_m)
    for name in GRAD_WEIGHTS:
        errors[f"cp1_megatron_vs_miles_d[{name}]"] = _rel_err(grads_n[name], grads_m[name])

    for case in ("replayed", "native", "megatron_cudnn"):
        indexer_replay_manager.enabled = case == "replayed"
        indexer_replay_manager.enable_check_replay_result = False
        indexer_replay_manager.stage = "replay_forward" if case == "replayed" else "fallthrough"
        indexer_replay_manager.replays.clear()
        if case == "megatron_cudnn":
            fused_calls.clear()
            dsa_cudnn_kernels.run_fused_dsa_attention = _spy_fused
            try:
                layer = KimiK31NativeDSAAttention(
                    _config(cp=world, native_cudnn=True), layer_number=4, cp_comm_type="allgather"
                ).cuda()
                _load_native_state(layer, state)
                out, dx, grads = _run(layer, _zigzag(x, rank, world), _zigzag(grad, rank, world), params)
            finally:
                dsa_cudnn_kernels.run_fused_dsa_attention = orig_fused
            assert fused_calls == [
                True
            ], f"Kimi-K3.1 native Megatron cuDNN CP={world} must hit fused path: {fused_calls}"
        else:
            layer = KimiK31DSAAttention(_config(cp=world), layer_number=4, cp_comm_type="p2p").cuda()
            layer.load_state_dict(state)
            if case == "replayed":
                assert layer.indexer_replay.supports_zigzag_cp
                layer.indexer.forward = _fail_indexer
                layer.indexer_replay.record(_zigzag(replayed_topk, rank, world))
            out, dx, grads = _run(layer, _zigzag(x, rank, world), _zigzag(grad, rank, world), params)
        out_ref, dx_ref, grads_ref = refs[case]
        errors[f"{case}_out"] = _rel_err(_zigzag(out_ref, rank, world), out)
        errors[f"{case}_dx"] = _rel_err(_zigzag(dx_ref, rank, world), dx)
        for name, g in grads.items():
            dist.all_reduce(g, group=cp_group)
            errors[f"{case}_d[{name}]"] = _rel_err(grads_ref[name], g)
    indexer_replay_manager.enabled = False
    indexer_replay_manager.stage = "fallthrough"
    indexer_replay_manager.replays.clear()
    parallel_state.destroy_model_parallel()
    if rank == 0:
        print("  ".join(f"{k}={v:.2e}" for k, v in errors.items()))
    bad = {k: v for k, v in errors.items() if not (v <= TOLERANCE)}
    dist.destroy_process_group()
    if bad:
        print(f"FAILED: {bad}")
        sys.exit(1)
    if rank == 0:
        print(f"Kimi-K3.1 DSA at CP {world} matches CP 1")


if __name__ == "__main__":
    if "RANK" not in os.environ:
        os.execvp("torchrun", ["torchrun", "--nproc_per_node=2", __file__])
    main()
