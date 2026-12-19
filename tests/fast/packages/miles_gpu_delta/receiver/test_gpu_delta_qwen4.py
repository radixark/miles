"""CPU tests for Triton unquantized MoE layout and Qwen4-Exp / Qwen4-MoE model mapping."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from miles_gpu_delta.receiver import bindings as byte_layout
from miles_gpu_delta.receiver import layout
from miles_gpu_delta.receiver.bindings import CanonicalShadows, prepare_raw_xor
from miles_gpu_delta.receiver.checkpoint import CanonicalCheckpoint
from miles_gpu_delta.receiver.kernel_backends import identify_expert_layout
from miles_gpu_delta.receiver.kernel_backends.triton import TritonUnquantizedLayout
from miles_gpu_delta.receiver.models import model_mapping, qwen4_exp
from miles_gpu_delta.utils import publication
from sglang.srt.layers import linear as sglang_linear
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.layers.hyperconnection import GatedResidual, GroupedGemmaRMSNorm
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.models.qwen2_moe import Qwen2MoeMLP, Qwen2MoeSparseMoeBlock
from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpAttentionDecoderLayer,
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpLinearDecoderLayer,
    Qwen4ExpPLELayer,
    Qwen4ExpVLModel,
)


def _byte_view(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().contiguous().reshape(tensor.shape or (1,)).view(torch.uint8)


def _xor_mask(before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
    return _byte_view(before) ^ _byte_view(after)


def _apply_binding(binding, mask: torch.Tensor) -> None:
    if binding.is_raw:
        prepared = prepare_raw_xor([(binding, mask.reshape(-1))])
        for target, physical, _ in prepared:
            target.detach().view(torch.uint8).reshape(-1).bitwise_xor_(physical)
        return
    for view in binding.apply_bindings():
        selected = view.selected_bytes(mask.reshape(-1))
        for destination in view.destinations:
            destination.bitwise_xor_(selected.reshape(destination.shape))


def _sglang_linear(cls, tp_size, tp_rank, *args, **kwargs):
    group = None if tp_size == 1 else sglang_linear._LogicalGroup(tp_rank, tp_size)
    with patch.object(sglang_linear, "_resolve_linear_group", lambda parallel_group: group):
        return cls(*args, **kwargs)


def _bare(cls, **attrs):
    obj = cls.__new__(cls)
    if issubclass(cls, torch.nn.Module):
        torch.nn.Module.__init__(obj)
    obj.__dict__.update(attrs)
    return obj


def _triton_moe_layer(
    num_local_experts: int,
    hidden: int,
    inter_per_part: int,
    *,
    moe_ep_rank: int = 0,
    moe_tp_rank: int = 0,
    moe_tp_size: int = 1,
    gated: bool = True,
    interleaved: bool = False,
    with_bias: bool = False,
    use_flashinfer_trtllm_moe: bool = False,
    aiter_runner=None,
):
    method = type("UnquantizedFusedMoEMethod", (), {})()
    method.__dict__.update(
        runner=SimpleNamespace(runner_backend=SimpleNamespace(value="triton")),
        _aiter_runner=aiter_runner,
        use_flashinfer_trtllm_moe=use_flashinfer_trtllm_moe,
        use_flashinfer_cutlass=False,
        use_deep_gemm=False,
        w13_swiglu_interleaved=interleaved,
        with_bias=with_bias,
        load_up_proj_weight_first=False,
    )
    w13_rows = (2 if gated else 1) * inter_per_part
    layer = torch.nn.Module()
    layer.quant_method = method
    layer.moe_runner_config = SimpleNamespace(is_gated=gated)
    layer.moe_tp_size = moe_tp_size
    layer.moe_tp_rank = moe_tp_rank
    layer.use_padded_loading = False
    layer.use_presharded_weights = False
    layer.intermediate_size_per_partition = inter_per_part
    layer.w13_weight = torch.nn.Parameter(
        torch.empty(num_local_experts, w13_rows, hidden, dtype=torch.bfloat16), requires_grad=False
    )
    layer.w2_weight = torch.nn.Parameter(
        torch.empty(num_local_experts, hidden, inter_per_part, dtype=torch.bfloat16), requires_grad=False
    )
    start = moe_ep_rank * num_local_experts
    layer._map_global_expert_id_to_local_expert_id = (
        lambda expert: expert - start if start <= expert < start + num_local_experts else -1
    )
    return layer


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("moe_tp_size,moe_tp_rank", [(1, 0), (2, 1)])
def test_triton_unquantized_layout_handles_plain_and_interleaved_bf16(interleaved, moe_tp_size, moe_tp_rank):
    hidden, inter = 8, 12
    inter_part = inter // moe_tp_size
    layer = _triton_moe_layer(
        2, hidden, inter_part, moe_ep_rank=1, moe_tp_rank=moe_tp_rank, moe_tp_size=moe_tp_size, interleaved=interleaved
    )
    moe_layout = identify_expert_layout(layer, "triton")
    assert isinstance(moe_layout, TritonUnquantizedLayout) and moe_layout.interleaved is interleaved

    before = {
        "gate": torch.randn(inter, hidden, dtype=torch.bfloat16),
        "up": torch.randn(inter, hidden, dtype=torch.bfloat16),
        "down": torch.randn(hidden, inter, dtype=torch.bfloat16),
    }
    after = {k: torch.randn_like(v) for k, v in before.items()}
    s = slice(moe_tp_rank * inter_part, (moe_tp_rank + 1) * inter_part)

    def pack_w13(weights):
        packed = torch.cat([weights["gate"][s], weights["up"][s]], dim=0)
        if interleaved:
            out = torch.empty_like(packed)
            out[0::2] = weights["gate"][s]
            out[1::2] = weights["up"][s]
            return out
        return packed

    layer.w13_weight.data[1].copy_(pack_w13(before))
    layer.w2_weight.data[1].copy_(before["down"][:, s])

    for proj, shape in (("gate", [inter, hidden]), ("up", [inter, hidden]), ("down", [hidden, inter])):
        binding = byte_layout._moe_binding(
            f"model.layers.0.mlp.experts.3.{proj}_proj.weight",
            {"dtype": "BF16", "shape": shape, "encoding": "xor_bytes"},
            layer,
            3,
            proj,
            "weight",
            moe_layout,
        )
        _apply_binding(binding, _xor_mask(before[proj], after[proj]))
    assert (
        byte_layout._moe_binding(
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            {"dtype": "BF16", "shape": [inter, hidden], "encoding": "xor_bytes"},
            layer,
            0,
            "gate",
            "weight",
            moe_layout,
        )
        is None
    )
    assert torch.equal(_byte_view(layer.w13_weight[1]), _byte_view(pack_w13(after)))
    assert torch.equal(_byte_view(layer.w2_weight[1]), _byte_view(after["down"][:, s]))


def test_triton_unquantized_layout_rejects_unsupported_configurations():
    for kwargs, pattern in (
        ({"with_bias": True}, "biased Triton"),
        ({"use_flashinfer_trtllm_moe": True}, "non-Triton"),
        ({"aiter_runner": object()}, "AITER"),
        ({"gated": False, "interleaved": True}, "non-gated Triton"),
    ):
        with pytest.raises(ValueError, match=pattern):
            identify_expert_layout(_triton_moe_layer(1, 8, 4, **kwargs), "triton")
    quantized = SimpleNamespace(
        quant_method=type("Fp8MoEMethod", (), {})(),
        moe_runner_config=SimpleNamespace(is_gated=True),
    )
    with pytest.raises(ValueError, match="unsupported Triton expert quantization: Fp8MoEMethod"):
        identify_expert_layout(quantized, "triton")


def test_qwen4_sglang_name_and_route():
    assert qwen4_exp.sglang_name("model.language_model.embed_tokens.weight") == "model.embed_tokens.weight"
    assert (
        qwen4_exp.sglang_name("model.language_model.layers.3.self_attn.q_proj.weight") == "model.layers.3.q_proj.weight"
    )
    assert (
        qwen4_exp.sglang_name("model.language_model.layers.3.self_attn.indexer.q_layernorm.weight")
        == "model.layers.3.indexer.q_layernorm.weight"
    )
    assert qwen4_exp.route("model.hyper_connection_mixer.input_mix_weight_up.weight", None) == "hc_mix_up"
    assert qwen4_exp.route("model.layers.0.linear_attn.in_proj_qkv.weight", "linear_attention") == "gdn_qkv"
    assert qwen4_exp.route("model.layers.0.linear_attn.conv1d.weight", "linear_attention") == "gdn_conv"
    assert qwen4_exp.route("model.layers.0.linear_attn.A_log", "linear_attention") == "gdn_head_vec"
    assert qwen4_exp.route("model.layers.1.ple.conv1d.weight", "linear_attention") == "ple"
    assert qwen4_exp.route("model.layers.3.q_proj.weight", "full_attention") == "qkv"
    assert qwen4_exp.route("model.layers.3.q_norm.weight", "full_attention") == "gemma_norm"
    assert qwen4_exp.route("model.layers.3.indexer.k_layernorm.weight", "full_attention") == "indexer_gemma_norm"
    for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
        assert qwen4_exp.route(f"model.layers.0.mlp.experts.7.gate_proj.{suffix}", "linear_attention") == "expert"
        assert qwen4_exp.route(f"model.layers.3.mlp.experts.7.down_proj.{suffix}", "full_attention") == "expert"
    for bad_live, attn in (
        ("model.layers.0.q_proj.weight", "linear_attention"),
        ("model.layers.3.linear_attn.A_log", "full_attention"),
        ("model.visual.pos_embed.weight", None),
        ("model.layers.1.ple.ple_embedding.layer_multipliers", "linear_attention"),
        ("mtp.layers.0.mlp.gate.weight", None),
    ):
        with pytest.raises(ValueError, match="unclassified Qwen4"):
            qwen4_exp.route(bad_live, attn)


def _permute_pad_up(w_up: torch.Tensor, hc_count: int, pad_cols: int) -> torch.Tensor:
    k, lowrank = w_up.shape
    hidden = k // hc_count
    padded = torch.zeros((k, pad_cols), dtype=w_up.dtype)
    padded[:, :lowrank] = w_up
    src = torch.arange(k)
    perm = torch.empty(k, dtype=torch.long)
    perm[(src % hidden) * hc_count + (src // hidden)] = src
    return padded[perm].contiguous()


def _make_hc(hc_count: int, hidden: int, lowrank: int, use_combine: bool, jit_mix: bool, pad_cols: int):
    hc = _bare(
        GatedResidual,
        hc_count=hc_count,
        hidden_size=hidden,
        _jit_mix_ok=jit_mix,
        _mix_up_weight_padded=None,
        _mix_flydsl_weights=None,
        _mix_flydsl_weight_key=None,
    )
    wide = hc_count * hidden
    hc.hc_norm = _bare(GroupedGemmaRMSNorm)
    hc.hc_norm.weight = torch.nn.Parameter(torch.randn(wide, dtype=torch.bfloat16), requires_grad=False)
    hc.input_mix_weight_down = torch.nn.Linear(wide, lowrank, bias=False, dtype=torch.bfloat16)
    hc.input_mix_weight_up = torch.nn.Linear(lowrank, wide, bias=False, dtype=torch.bfloat16)
    if use_combine:
        hc.block_inject_weight = torch.nn.Linear(wide, hc_count, bias=False, dtype=torch.bfloat16)
    if jit_mix:
        hc._mix_up_weight_padded = _permute_pad_up(hc.input_mix_weight_up.weight.data, hc_count, pad_cols)
    return hc


def _make_moe(hidden: int, inter: int, tp_size: int, tp_rank: int, interleaved: bool):
    mlp = _bare(Qwen2MoeSparseMoeBlock, enable_shared_expert_fusion=False, num_fused_shared_experts=0)
    mlp.gate = _sglang_linear(ReplicatedLinear, 1, 0, hidden, 4, bias=False, params_dtype=torch.bfloat16)
    mlp.shared_expert_gate = torch.nn.Linear(hidden, 1, bias=False, dtype=torch.bfloat16)
    shared = _bare(Qwen2MoeMLP, _enable_silu_fp4_quant_fusion=False, _down_input_scale_inv_1d=None)
    shared.gate_up_proj = _sglang_linear(
        MergedColumnParallelLinear, tp_size, tp_rank, hidden, [inter, inter], bias=False, params_dtype=torch.bfloat16
    )
    shared.down_proj = _sglang_linear(
        RowParallelLinear, tp_size, tp_rank, inter, hidden, bias=False, params_dtype=torch.bfloat16
    )
    mlp.shared_expert = shared
    mlp.experts = _triton_moe_layer(
        2, hidden, inter // tp_size, moe_ep_rank=0, moe_tp_rank=tp_rank, moe_tp_size=tp_size, interleaved=interleaved
    )
    return mlp


def _build_qwen4_model(tp_size: int = 2, tp_rank: int = 1, jit_mix: bool = True, fuse_gdn: bool = True):
    hidden, hc_count, lowrank, inter = 8, 2, 4, 8
    key_dim, val_dim, num_v_heads, kernel_size = 8, 16, 4, 4
    head_dim, total_q_heads, total_kv_heads = 4, 8, 2
    group = None if tp_size == 1 else sglang_linear._LogicalGroup(tp_rank, tp_size)

    model = _bare(Qwen4ExpForConditionalGeneration)
    model.config = SimpleNamespace(
        architectures=None,
        model_type="qwen4_exp_text",
        tie_word_embeddings=False,
    )
    model.lm_head = _sglang_linear(ColumnParallelLinear, tp_size, tp_rank, hidden, 16, bias=False, params_dtype=torch.bfloat16)
    vl = _bare(Qwen4ExpVLModel)
    vl.embed_tokens = _sglang_linear(ColumnParallelLinear, tp_size, tp_rank, hidden, 16, bias=False, params_dtype=torch.bfloat16)
    vl.hyper_connection_mixer = _make_hc(hc_count, hidden, lowrank, use_combine=False, jit_mix=jit_mix, pad_cols=8)

    # Layer 0: linear_attention + PLE
    l0 = _bare(Qwen4ExpLinearDecoderLayer)
    l0.attn_hyper_connection = _make_hc(hc_count, hidden, lowrank, use_combine=True, jit_mix=jit_mix, pad_cols=8)
    l0.mlp_hyper_connection = _make_hc(hc_count, hidden, lowrank, use_combine=True, jit_mix=jit_mix, pad_cols=8)
    l0.mlp = _make_moe(hidden, inter, tp_size, tp_rank, interleaved=True)

    ple = _bare(Qwen4ExpPLELayer)
    ple.key_proj = _sglang_linear(ReplicatedLinear, 1, 0, hidden, hc_count * hidden, bias=False, params_dtype=torch.bfloat16)
    ple.value_proj = _sglang_linear(ReplicatedLinear, 1, 0, hidden, hidden, bias=False, params_dtype=torch.bfloat16)
    ple.conv1d = torch.nn.Conv1d(
        hc_count * hidden, hc_count * hidden, kernel_size, groups=hc_count * hidden, bias=False, dtype=torch.bfloat16
    )
    for norm_name in ("norm_conv", "norm_key", "norm_query"):
        norm = torch.nn.Module()
        norm.weight = torch.nn.Parameter(torch.randn(hc_count * hidden, dtype=torch.bfloat16), requires_grad=False)
        setattr(ple, norm_name, norm)
    l0.ple = ple

    gdn = _bare(
        Qwen3_5GatedDeltaNet,
        attn_tp_rank=tp_rank,
        attn_tp_size=tp_size,
        key_dim=key_dim,
        value_dim=val_dim,
        conv_kernel_size=kernel_size,
        _fused_in_proj_weight=None,
        _fused_in_proj_qkvz_width=0,
        _fused_in_proj_scale=None,
        _fused_in_proj_sources=None,
        _derived_weight_cache_error=None,
    )
    gdn.in_proj_qkvz = _sglang_linear(
        MergedColumnParallelLinear,
        tp_size,
        tp_rank,
        hidden,
        [key_dim, key_dim, val_dim, val_dim],
        bias=False,
        params_dtype=torch.bfloat16,
    )
    gdn.in_proj_ba = _sglang_linear(
        MergedColumnParallelLinear,
        tp_size,
        tp_rank,
        hidden,
        [num_v_heads, num_v_heads],
        bias=False,
        params_dtype=torch.bfloat16,
    )
    if fuse_gdn:
        fused = torch.cat([gdn.in_proj_qkvz.weight.data, gdn.in_proj_ba.weight.data], dim=0).contiguous()
        gdn._fused_in_proj_qkvz_width = gdn.in_proj_qkvz.weight.shape[0]
        gdn.in_proj_qkvz.weight.data = fused[: gdn._fused_in_proj_qkvz_width]
        gdn.in_proj_ba.weight.data = fused[gdn._fused_in_proj_qkvz_width :]
        gdn._fused_in_proj_weight = fused
    gdn.conv1d = _sglang_linear(
        ColumnParallelLinear, tp_size, tp_rank, kernel_size, 2 * key_dim + val_dim, bias=False, params_dtype=torch.bfloat16
    )
    gdn.conv1d.weight.data = gdn.conv1d.weight.data.unsqueeze(1)
    gdn.A_log = torch.nn.Parameter(torch.randn(num_v_heads // tp_size, dtype=torch.bfloat16).float(), requires_grad=False)
    gdn.dt_bias = torch.nn.Parameter(torch.randn(num_v_heads // tp_size, dtype=torch.bfloat16), requires_grad=False)
    gdn.attn = SimpleNamespace(
        conv_weights=gdn.conv1d.weight.view(gdn.conv1d.weight.size(0), gdn.conv1d.weight.size(2)),
        A_log=gdn.A_log,
        dt_bias=gdn.dt_bias,
        bias=None,
    )
    gdn.norm = torch.nn.Module()
    gdn.norm.weight = torch.nn.Parameter(torch.randn(4, dtype=torch.bfloat16), requires_grad=False)
    gdn.out_proj = _sglang_linear(RowParallelLinear, tp_size, tp_rank, val_dim, hidden, bias=False, params_dtype=torch.bfloat16)
    for mod in (gdn.in_proj_qkvz, gdn.in_proj_ba, gdn.conv1d, gdn.out_proj):
        mod.tp_group = group
    l0.linear_attn = gdn

    # Layer 1: full_attention + QSA indexer
    l1 = _bare(Qwen4ExpAttentionDecoderLayer, is_qsa=True, ple=None)
    l1.attn_hyper_connection = _make_hc(hc_count, hidden, lowrank, use_combine=True, jit_mix=jit_mix, pad_cols=8)
    l1.mlp_hyper_connection = _make_hc(hc_count, hidden, lowrank, use_combine=True, jit_mix=jit_mix, pad_cols=8)
    l1.mlp = _make_moe(hidden, inter, tp_size, tp_rank, interleaved=False)
    l1.qkv_proj = _sglang_linear(
        QKVParallelLinear,
        tp_size,
        tp_rank,
        hidden,
        head_dim,
        total_q_heads,
        total_kv_heads,
        bias=False,
        params_dtype=torch.bfloat16,
    )
    l1.o_proj = _sglang_linear(
        RowParallelLinear, tp_size, tp_rank, (total_q_heads // 2) * head_dim, hidden, bias=False, params_dtype=torch.bfloat16
    )
    l1.q_norm = GemmaRMSNorm(head_dim)
    l1.k_norm = GemmaRMSNorm(head_dim)
    l1.q_norm.weight.data = torch.randn(head_dim, dtype=torch.bfloat16)
    l1.q_norm.gemma_weight = l1.q_norm.weight.data.clone().add_(1.0)
    l1.k_norm.weight.data = torch.randn(head_dim, dtype=torch.bfloat16)
    l1.k_norm.gemma_weight = l1.k_norm.weight.data.clone().add_(1.0)

    indexer = _bare(QSAIndexer)
    indexer.index_qk_proj = _sglang_linear(ReplicatedLinear, 1, 0, hidden, 12, bias=False, params_dtype=torch.bfloat16)
    indexer.q_layernorm = GemmaRMSNorm(head_dim)
    indexer.k_layernorm = GemmaRMSNorm(head_dim)
    for norm in (indexer.q_layernorm, indexer.k_layernorm):
        norm.weight.data = torch.randn(head_dim, dtype=torch.bfloat16)
        norm.gemma_weight = norm.weight.data.clone().add_(1.0)
    l1.indexer = indexer

    vl.layers = torch.nn.ModuleList([l0, l1])
    model.model = vl
    return model


@pytest.mark.parametrize("fuse_gdn", [True, False])
def test_qwen4_mapping_binds_and_roundtrips_gdn_qsa_hc_ple_and_moe(fuse_gdn):
    tp_size, tp_rank = 2, 1
    model = _build_qwen4_model(tp_size=tp_size, tp_rank=tp_rank, jit_mix=True, fuse_gdn=fuse_gdn)
    l0, l1 = model.model.layers[0], model.model.layers[1]
    gdn = l0.linear_attn

    # Build canonical before/after tensors matching the loaded live parameters on tp_rank=1.
    canonical_before = {}
    canonical_after = {}

    def add_full(name, tensor):
        canonical_before[name] = tensor.clone()
        canonical_after[name] = torch.randn_like(tensor)

    # Set live params from canonical_before for multi-segment and TP-sharded tensors.
    qkv_before = torch.randn(8 + 8 + 16, 8, dtype=torch.bfloat16)
    z_before = torch.randn(16, 8, dtype=torch.bfloat16)
    b_before = torch.randn(4, 8, dtype=torch.bfloat16)
    a_before = torch.randn(4, 8, dtype=torch.bfloat16)
    gdn.in_proj_qkvz.weight.data[:4].copy_(qkv_before[4:8])
    gdn.in_proj_qkvz.weight.data[4:8].copy_(qkv_before[12:16])
    gdn.in_proj_qkvz.weight.data[8:16].copy_(qkv_before[24:32])
    gdn.in_proj_qkvz.weight.data[16:24].copy_(z_before[8:16])
    gdn.in_proj_ba.weight.data[:2].copy_(b_before[2:4])
    gdn.in_proj_ba.weight.data[2:4].copy_(a_before[2:4])
    conv_before = torch.randn(32, 1, 4, dtype=torch.bfloat16)
    gdn.conv1d.weight.data[:4].copy_(conv_before[4:8])
    gdn.conv1d.weight.data[4:8].copy_(conv_before[12:16])
    gdn.conv1d.weight.data[8:16].copy_(conv_before[24:32])
    a_log_before = torch.randn(4, dtype=torch.bfloat16)
    dt_bias_before = torch.randn(4, dtype=torch.bfloat16)
    gdn.A_log.data.copy_(a_log_before[2:4].float())
    gdn.dt_bias.data.copy_(dt_bias_before[2:4])

    add_full("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", qkv_before)
    add_full("model.language_model.layers.0.linear_attn.in_proj_z.weight", z_before)
    add_full("model.language_model.layers.0.linear_attn.in_proj_b.weight", b_before)
    add_full("model.language_model.layers.0.linear_attn.in_proj_a.weight", a_before)
    add_full("model.language_model.layers.0.linear_attn.conv1d.weight", conv_before)
    add_full("model.language_model.layers.0.linear_attn.A_log", a_log_before)
    add_full("model.language_model.layers.0.linear_attn.dt_bias", dt_bias_before)
    add_full("model.language_model.layers.0.linear_attn.norm.weight", gdn.norm.weight.data)

    # Full-attention QKV + GemmaRMSNorm + indexer
    q_before = torch.randn(32, 8, dtype=torch.bfloat16)
    k_before = torch.randn(8, 8, dtype=torch.bfloat16)
    v_before = torch.randn(8, 8, dtype=torch.bfloat16)
    l1.qkv_proj.weight.data[:16].copy_(q_before[16:32])
    l1.qkv_proj.weight.data[16:20].copy_(k_before[4:8])
    l1.qkv_proj.weight.data[20:24].copy_(v_before[4:8])
    add_full("model.language_model.layers.1.self_attn.q_proj.weight", q_before)
    add_full("model.language_model.layers.1.self_attn.k_proj.weight", k_before)
    add_full("model.language_model.layers.1.self_attn.v_proj.weight", v_before)
    add_full("model.language_model.layers.1.self_attn.q_norm.weight", l1.q_norm.weight.data)
    add_full("model.language_model.layers.1.self_attn.k_norm.weight", l1.k_norm.weight.data)
    add_full("model.language_model.layers.1.self_attn.indexer.index_qk_proj.weight", l1.indexer.index_qk_proj.weight.data)
    add_full("model.language_model.layers.1.self_attn.indexer.q_layernorm.weight", l1.indexer.q_layernorm.weight.data)
    add_full("model.language_model.layers.1.self_attn.indexer.k_layernorm.weight", l1.indexer.k_layernorm.weight.data)

    # HC mixer & per-layer HC up weights (with _mix_up_weight_padded)
    add_full(
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        model.model.hyper_connection_mixer.input_mix_weight_up.weight.data,
    )
    add_full(
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        l0.attn_hyper_connection.input_mix_weight_up.weight.data,
    )
    add_full("model.language_model.layers.0.ple.conv1d.weight", l0.ple.conv1d.weight.data)
    add_full("model.language_model.layers.0.ple.key_proj.weight", l0.ple.key_proj.weight.data)
    add_full("model.language_model.layers.0.mlp.gate.weight", l0.mlp.gate.weight.data)
    add_full("model.language_model.layers.0.mlp.shared_expert_gate.weight", l0.mlp.shared_expert_gate.weight.data)

    # Routed expert 0 (local) and expert 3 (remote)
    e0_gate = torch.randn(8, 8, dtype=torch.bfloat16)
    e0_up = torch.randn(8, 8, dtype=torch.bfloat16)
    l0.mlp.experts.w13_weight.data[0, 0::2].copy_(e0_gate[4:8])
    l0.mlp.experts.w13_weight.data[0, 1::2].copy_(e0_up[4:8])
    add_full("model.language_model.layers.0.mlp.experts.0.gate_proj.weight", e0_gate)
    add_full("model.language_model.layers.0.mlp.experts.0.up_proj.weight", e0_up)
    add_full("model.language_model.layers.0.mlp.experts.3.gate_proj.weight", torch.randn(8, 8, dtype=torch.bfloat16))

    inventory = {
        name: {"dtype": "BF16", "shape": list(tensor.shape)}
        for name, tensor in canonical_before.items()
    }
    policy = publication.static_policy(
        {"architectures": ["Qwen4MoeForConditionalGeneration"], "text_config": {"num_hidden_layers": 2}}
    )
    ckpt = CanonicalCheckpoint(inventory=inventory, policy=policy, locations={}, content_digest="a" * 64)
    ctx = SimpleNamespace(
        get_platform=lambda: SimpleNamespace(is_cuda=True),
        get_exec=lambda: SimpleNamespace(
            moe=SimpleNamespace(
                enable_eplb=False,
                elastic_ep_backend=None,
                init_expert_location="trivial",
                ep_num_redundant_experts=0,
                moe_a2a_backend="none",
                moe_runner_backend="triton",
            )
        ),
    )
    with patch.dict(sys.modules, {"sglang.srt.runtime_context": ctx}):
        plan = layout.GpuDeltaLayout(model, ckpt, CanonicalShadows({}, create=True))
        mapping = plan._mapping
        mapping.finish()
        plan._reject_overlaps(mapping.parameters.aliases)

    assert plan.excluded == {"model.language_model.layers.0.mlp.experts.3.gate_proj.weight": byte_layout.REMOTE_EXPERT}
    assert len(mapping.derived) == 4  # q_norm, k_norm, indexer.q_layernorm, indexer.k_layernorm

    # Apply forward XOR masks across every bound tensor and refresh GemmaRMSNorm ComputedImages.
    for binding in plan.bindings:
        _apply_binding(binding, _xor_mask(canonical_before[binding.name], canonical_after[binding.name]))
    ok = torch.tensor(True)
    for image in mapping.derived:
        image.refresh(ok)
    plan.check_identity()

    # Verify GDN fused/unfused views, conv1d multi-segment, A_log BF16->FP32 lossless widening.
    qkv_after = canonical_after["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"]
    z_after = canonical_after["model.language_model.layers.0.linear_attn.in_proj_z.weight"]
    b_after = canonical_after["model.language_model.layers.0.linear_attn.in_proj_b.weight"]
    a_after = canonical_after["model.language_model.layers.0.linear_attn.in_proj_a.weight"]
    expected_qkvz = torch.cat([qkv_after[4:8], qkv_after[12:16], qkv_after[24:32], z_after[8:16]], dim=0)
    expected_ba = torch.cat([b_after[2:4], a_after[2:4]], dim=0)
    assert torch.equal(_byte_view(gdn.in_proj_qkvz.weight), _byte_view(expected_qkvz))
    assert torch.equal(_byte_view(gdn.in_proj_ba.weight), _byte_view(expected_ba))
    if fuse_gdn:
        assert torch.equal(_byte_view(gdn._fused_in_proj_weight), _byte_view(torch.cat([expected_qkvz, expected_ba])))
    conv_after = canonical_after["model.language_model.layers.0.linear_attn.conv1d.weight"]
    expected_conv = torch.cat([conv_after[4:8], conv_after[12:16], conv_after[24:32]], dim=0)
    assert torch.equal(_byte_view(gdn.conv1d.weight), _byte_view(expected_conv))
    assert torch.equal(_byte_view(gdn.attn.conv_weights), _byte_view(expected_conv.view(16, 4)))
    assert torch.equal(gdn.A_log, canonical_after["model.language_model.layers.0.linear_attn.A_log"][2:4].float())
    assert torch.equal(gdn.dt_bias, canonical_after["model.language_model.layers.0.linear_attn.dt_bias"][2:4])

    # Verify QKVParallelLinear and GemmaRMSNorm gemma_weight.
    expected_qkv = torch.cat(
        [
            canonical_after["model.language_model.layers.1.self_attn.q_proj.weight"][16:32],
            canonical_after["model.language_model.layers.1.self_attn.k_proj.weight"][4:8],
            canonical_after["model.language_model.layers.1.self_attn.v_proj.weight"][4:8],
        ],
        dim=0,
    )
    assert torch.equal(_byte_view(l1.qkv_proj.weight), _byte_view(expected_qkv))
    for norm, name in (
        (l1.q_norm, "model.language_model.layers.1.self_attn.q_norm.weight"),
        (l1.k_norm, "model.language_model.layers.1.self_attn.k_norm.weight"),
        (l1.indexer.q_layernorm, "model.language_model.layers.1.self_attn.indexer.q_layernorm.weight"),
        (l1.indexer.k_layernorm, "model.language_model.layers.1.self_attn.indexer.k_layernorm.weight"),
    ):
        assert torch.equal(_byte_view(norm.weight), _byte_view(canonical_after[name]))
        assert torch.equal(_byte_view(norm.gemma_weight), _byte_view(canonical_after[name] + 1.0))

    # Verify GatedResidual._mix_up_weight_padded updated bit-for-bit identically to permute_pad_up_weight.
    mixer_after = canonical_after["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"]
    expected_padded = _permute_pad_up(mixer_after, hc_count=2, pad_cols=8)
    assert torch.equal(_byte_view(model.model.hyper_connection_mixer._mix_up_weight_padded), _byte_view(expected_padded))

    # Verify interleaved Triton routed expert updated bit-for-bit.
    assert torch.equal(
        _byte_view(l0.mlp.experts.w13_weight[0, 0::2]),
        _byte_view(canonical_after["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"][4:8]),
    )
    assert torch.equal(
        _byte_view(l0.mlp.experts.w13_weight[0, 1::2]),
        _byte_view(canonical_after["model.language_model.layers.0.mlp.experts.0.up_proj.weight"][4:8]),
    )


def test_qwen4_mapping_rejects_unwarmed_or_corrupted_hc_mix_cache():
    model = _build_qwen4_model(tp_size=1, tp_rank=0, jit_mix=True)
    ctx = SimpleNamespace(get_platform=lambda: SimpleNamespace(is_cuda=True))
    with patch.dict(sys.modules, {"sglang.srt.runtime_context": ctx}):
        # Unwarmed _jit_mix_ok=True with _mix_up_weight_padded=None must fail closed at admission.
        model.model.hyper_connection_mixer._mix_up_weight_padded = None
        mapping = model_mapping(model, CanonicalShadows({}, create=True))
        with pytest.raises(ValueError, match="_mix_up_weight_padded must be warmed"):
            mapping.bind(
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                {"dtype": "BF16", "shape": [16, 4], "encoding": "xor_bytes"},
            )
        # Corrupted padded cache fails admission verification in finish().
        model.model.hyper_connection_mixer._mix_up_weight_padded = torch.zeros(16, 8, dtype=torch.bfloat16)
        mapping = model_mapping(model, CanonicalShadows({}, create=True))
        mapping.bind(
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
            {"dtype": "BF16", "shape": [16, 4], "encoding": "xor_bytes"},
        )
        with pytest.raises(ValueError, match="_mix_up_weight_padded does not match"):
            mapping.finish()
