"""Kimi-K3.1: Kimi K3 with DSA on every MLA layer, a lightning indexer that keeps the top-k keys per query.

The indexer is NoPE, keys use a LayerNorm, and there is no Hadamard rotation. The core attention
runs absorbed over the 512-wide KV latent plus K3's 64-wide unrotated key extra, through the
shared DSA kernels in `miles.kernels.attention.dsa`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from megatron.core.extensions.transformer_engine import TELinear, TENorm
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
)
from megatron.core.transformer.enums import AttnBackend, AttnMaskType
from megatron.core.transformer.experimental_attention_variant import dsa_cudnn_kernels
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexer,
    DSAIndexerSubmodules,
    DSAttention,
    DSAttentionSubmodules,
)
from megatron.core.transformer.spec_utils import ModuleSpec

from miles.kernels.attention.dsa import causal_ranges, get_dsa_topk_fn, indexer_logits, sparse_attention
from miles.kernels.attention.dsa.topk import flashinfer_tie_break_value
from miles.utils.hf_utils.config import load_hf_config
from miles.utils.replay_base import indexer_replay_manager
from miles_plugins.models.cp_utils import zigzag_gather_layout
from miles_plugins.models.kimi_k3.layers import KimiK3Attention, _linear
from miles_plugins.models.kimi_k3.model import KIMI_K3_MLA_LAYERS, get_kimi_k3_spec


def _cudnn_flash_mla_padded_heads(local_num_heads: int, config) -> int:
    """Pad TP-local query heads when Megatron's cuDNN FlashMLA head-count check would otherwise decline.

    Kimi-K3.1 has 96 attention heads (TP1=96, TP2=48, TP4=24, TP8=12), none of which divide 64 or 128 on
    SM100/SM90, so Megatron's ``_flash_mla_head_padding`` returns None and falls back to unfused PyTorch
    attention. Zero-padding query and V-up weights along the head axis to 64 or 128 is exact when the
    indexer KL loss is disabled (padded heads receive zero upstream gradient, so their dKV contribution
    is zero).
    """
    if config.dsa_kernel_backend != "cudnn":
        return local_num_heads
    if config.attention_backend in (AttnBackend.unfused, "unfused"):
        return local_num_heads
    if (config.dsa_indexer_loss_coeff or 0.0) > 0:
        return local_num_heads
    if not torch.cuda.is_available():
        return local_num_heads
    if dsa_cudnn_kernels._flash_mla_head_padding(local_num_heads) is not None:
        return local_num_heads
    sm_major, _ = torch.cuda.get_device_capability()
    if sm_major >= 10:
        if local_num_heads <= 64:
            return 64
        return ((local_num_heads + 127) // 128) * 128
    if sm_major >= 9:
        return ((local_num_heads + 63) // 64) * 64
    return local_num_heads


class KimiK31NativeDSAIndexer(DSAIndexer):
    """Native Megatron DSAIndexer specialization for Kimi-K3.1 (NoPE, no Hadamard rotation)."""

    def forward_before_topk(
        self, x: torch.Tensor, qr: torch.Tensor, packed_seq_params: PackedSeqParams | None = None
    ):
        del packed_seq_params
        if self.config.sequence_parallel and self.pg_collection.tp.size() > 1:
            x = gather_from_sequence_parallel_region(x, group=self.pg_collection.tp)
            qr = gather_from_sequence_parallel_region(qr, group=self.pg_collection.tp)

        seqlen, bsz, _ = x.size()
        q, _ = self.linear_wq_b(qr)
        q = q.reshape(seqlen, bsz, self.index_n_heads, self.index_head_dim)

        k, _ = self.linear_wk(x)
        if self.config.dsa_indexer_k_norm_fp32:
            k_dtype = k.dtype
            k = self.k_norm(k.float()).to(dtype=k_dtype)
        else:
            k = self.k_norm(k)

        weights, _ = self.linear_weights_proj(x)
        scale = self.index_n_heads**-0.5 * self.softmax_scale
        # BF16 GEMM then FP32 scaling matches SGLang's K3.1 bf16 head gate and cuDNN's FP32 forward-scoring
        # head-weight support; cuDNN's indexer backward still requires BF16 weights.
        if (
            self.training
            and torch.is_grad_enabled()
            and (self.config.dsa_indexer_loss_coeff or 0.0) > 0
            and self.config.dsa_kernel_backend == "cudnn"
        ):
            weights = (weights * scale).to(dtype=x.dtype)
        else:
            weights = weights.float() * scale
        return q, k, weights


class KimiK31NativeDSAAttention(KimiK3Attention):
    """Kimi-K3.1 MLA layer backed by Megatron's native DSAttention (--dsa-impl megatron)."""

    def _init_core_attention(self, config):
        cp_comm_type = self.cp_comm_type
        if cp_comm_type is None:
            cfg_cp = config.cp_comm_type
            cp_comm_type = cfg_cp[self.layer_idx] if isinstance(cfg_cp, list) else cfg_cp
        # KimiK3Attention.forward already gathers hidden_states from sequence-parallel before calling
        # _forward_mla, so pass self.linear_config (sequence_parallel=False) to DSAttention and its indexer.
        return DSAttention(
            config=self.linear_config,
            submodules=DSAttentionSubmodules(
                indexer=ModuleSpec(
                    module=KimiK31NativeDSAIndexer,
                    submodules=DSAIndexerSubmodules(
                        linear_wq_b=TELinear,
                        linear_wk=TELinear,
                        k_norm=TENorm,
                        linear_weights_proj=TELinear,
                    ),
                )
            ),
            layer_number=self.layer_idx + 1,
            attn_mask_type=AttnMaskType.causal,
            attention_type="self",
            softmax_scale=self.q_head_dim**-0.5,
            k_channels=self.kv_lora_rank + self.qk_extra_head_dim,
            v_channels=self.kv_lora_rank,
            cp_comm_type=cp_comm_type,
            pg_collection=self.pg_collection,
        )

    def _forward_mla(self, hidden_states: torch.Tensor, packed_seq_params: PackedSeqParams | None) -> torch.Tensor:
        assert (
            packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
        ), "Kimi-K3.1 DSA runs on packed (thd) sequences"
        assert hidden_states.shape[1] == 1
        x = hidden_states.squeeze(1)

        q_lora = self.q_a_layernorm(_linear(self.q_a_proj, x))
        query = _linear(self.q_b_proj, q_lora).view(-1, self.local_num_heads, self.q_head_dim)
        query_nope, query_extra = torch.split(query, [self.qk_nope_head_dim, self.qk_extra_head_dim], dim=-1)

        kv_latent, key_extra = torch.split(
            _linear(self.kv_a_proj_with_mqa, x), [self.kv_lora_rank, self.qk_extra_head_dim], dim=-1
        )
        # the latent bypasses kv_b_proj's input copy, so sum its gradient over TP here
        kv = copy_to_tensor_model_parallel_region(
            torch.cat((self.kv_a_layernorm(kv_latent), key_extra), dim=-1), group=self.tp_group
        )
        w_kc, w_vc = self.kv_b_proj.weight.unflatten(0, (-1, self.qk_nope_head_dim + self.v_head_dim)).split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=1
        )
        query = torch.cat((torch.einsum("thd,hdm->thm", query_nope, w_kc), query_extra), dim=-1)

        query_sbhd = query.unsqueeze(1)
        kv_sbhd = kv.unsqueeze(1).unsqueeze(2)
        padded_heads = _cudnn_flash_mla_padded_heads(self.local_num_heads, self.config)
        if padded_heads > self.local_num_heads:
            head_pad = padded_heads - self.local_num_heads
            query_sbhd = F.pad(query_sbhd, (0, 0, 0, head_pad))
            w_vc = F.pad(w_vc, (0, 0, 0, 0, 0, head_pad))

        output = self.core_attention(
            query_sbhd,
            kv_sbhd,
            None,
            None,
            x=hidden_states,
            qr=q_lora.unsqueeze(1),
            attn_mask_type=AttnMaskType.causal,
            packed_seq_params=packed_seq_params,
            up_v_weight=w_vc,
        )
        if padded_heads > self.local_num_heads:
            output = output[..., : self.local_num_heads * self.v_head_dim].contiguous()
        output = output * torch.sigmoid(_linear(self.g_proj, hidden_states))
        return _linear(self.o_proj, output)


class KimiK31Indexer(nn.Module):
    """Frozen indexer: RL trains no indexer objective, so its weights never change."""

    def __init__(self, config) -> None:
        super().__init__()
        device = torch.cuda.current_device()
        dtype = config.params_dtype
        self.num_heads = config.kimi_dsa_index_num_heads
        self.head_dim = config.kimi_dsa_index_head_dim
        self.eps = config.layernorm_epsilon
        self.wq_b = nn.Linear(
            config.q_lora_rank, self.num_heads * self.head_dim, bias=False, device=device, dtype=dtype
        )
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False, device=device, dtype=dtype)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=self.eps, device=device, dtype=dtype)
        self.weights_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False, device=device, dtype=dtype)
        self.requires_grad_(False)

    def forward(self, q_lora: torch.Tensor, hidden: torch.Tensor):
        """q_lora [T, q_lora_rank], hidden [T, H] -> q [T, heads, head_dim], k [T, head_dim], weights [T, heads]."""
        query = self.wq_b(q_lora).view(-1, self.num_heads, self.head_dim)
        key = F.layer_norm(
            self.wk(hidden).float(),
            (self.head_dim,),
            self.k_norm.weight.float(),
            self.k_norm.bias.float(),
            self.eps,
        ).to(hidden.dtype)
        # bf16 GEMM, then fp32 scaling: SGLang's bf16 head gate for K3.1
        weights = self.weights_proj(hidden).float() * (self.num_heads**-0.5 * self.head_dim**-0.5)
        return query, key, weights


class KimiK31DSAAttention(KimiK3Attention):
    """K3's MLA layer with DSA: the indexer picks each query's top-k keys, the rest run sparse."""

    def __init__(self, config, layer_number: int, *args, **kwargs) -> None:
        super().__init__(config, layer_number, *args, **kwargs)
        self.index_topk = config.kimi_dsa_index_topk
        self.topk_fn = get_dsa_topk_fn(config.miles_dsa_topk_backend)
        self.indexer = KimiK31Indexer(config)
        # SGLang returns one top-k stream per DSA layer, in layer order
        indexer_replay_manager.register_to_module(
            self, "indexer_replay", stream_idx=config.kimi_dsa_layers.index(layer_number), supports_zigzag_cp=True
        )

    def _select_topk(self, q_lora, hidden, cu_seqlens, cp_layout, num_kv: int) -> torch.Tensor:
        if not indexer_replay_manager.enable_check_replay_result:
            replay_indices = indexer_replay_manager.get_replay_indices(q_lora.shape[0], self.index_topk)
            if replay_indices is not None:
                return indexer_replay_manager.fill_replay_padding(replay_indices, num_kv)
        index_q, index_k, weights = self.indexer(q_lora.detach(), hidden.detach())
        positions = None
        if cp_layout is not None:
            gather_order, positions = cp_layout
            index_k = gather_from_sequence_parallel_region(index_k, group=self.cp_group).index_select(0, gather_order)
        starts, ends = causal_ranges(cu_seqlens, positions)
        starts_i32, ends_i32 = starts.to(torch.int32), ends.to(torch.int32)
        logits = indexer_logits(index_q, index_k, weights, starts_i32, ends_i32)
        topk_fn = indexer_replay_manager.get_topk_fn(self.topk_fn, return_probs=False)
        return topk_fn(logits, self.index_topk, starts_i32, ends_i32)

    def _forward_mla(self, hidden_states: torch.Tensor, packed_seq_params: PackedSeqParams | None) -> torch.Tensor:
        assert (
            packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
        ), "Kimi-K3.1 DSA runs on packed (thd) sequences"
        assert hidden_states.shape[1] == 1
        x = hidden_states.squeeze(1)

        q_lora = self.q_a_layernorm(_linear(self.q_a_proj, x))
        query = _linear(self.q_b_proj, q_lora).view(-1, self.local_num_heads, self.q_head_dim)
        query_nope, query_extra = torch.split(query, [self.qk_nope_head_dim, self.qk_extra_head_dim], dim=-1)

        kv_latent, key_extra = torch.split(
            _linear(self.kv_a_proj_with_mqa, x), [self.kv_lora_rank, self.qk_extra_head_dim], dim=-1
        )
        # the latent bypasses kv_b_proj's input copy, so sum its gradient over TP here
        kv = copy_to_tensor_model_parallel_region(
            torch.cat((self.kv_a_layernorm(kv_latent), key_extra), dim=-1), group=self.tp_group
        )
        cp_layout = None
        if self.cp_size > 1:
            # queries stay on this rank's zigzag rows; keys (and top-k indices) span the whole packed stream
            cp_layout = zigzag_gather_layout(
                packed_seq_params.cu_seqlens_q, self.cp_group.rank(), self.cp_size, x.shape[0]
            )
            kv = gather_from_sequence_parallel_region(kv, group=self.cp_group).index_select(0, cp_layout[0])

        w_kc, w_vc = self.kv_b_proj.weight.unflatten(0, (-1, self.qk_nope_head_dim + self.v_head_dim)).split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=1
        )
        query = torch.cat((torch.einsum("thd,hdm->thm", query_nope, w_kc), query_extra), dim=-1)

        topk_indices = self._select_topk(q_lora, x, packed_seq_params.cu_seqlens_q, cp_layout, kv.shape[0])
        latent = sparse_attention(
            query.unsqueeze(0),
            kv.unsqueeze(0).unsqueeze(2),
            topk_indices.unsqueeze(1).unsqueeze(0),
            self.q_head_dim**-0.5,
            d_v=self.kv_lora_rank,
        ).squeeze(0)
        output = torch.einsum("thm,hdm->thd", latent, w_vc).reshape(x.shape[0], 1, -1)
        output = output * torch.sigmoid(_linear(self.g_proj, hidden_states))
        return _linear(self.o_proj, output)


def configure_kimi_k31_dsa(config, dsa_config: dict, topk_backend: str) -> None:
    """K3.1 adds a NoPE, LayerNorm-key indexer on every MLA layer; SGLang rejects other variants."""
    dsa_layers = sorted(dsa_config["dsa_layers"])
    assert len(dsa_layers) == len(set(dsa_layers)) and set(dsa_layers).issubset(
        KIMI_K3_MLA_LAYERS
    ), f"Unexpected Kimi-K3.1 DSA layers: {dsa_layers}"
    active_dsa_layers = [n for n in dsa_layers if n <= config.num_layers]
    expected_mla_layers = [n for n in KIMI_K3_MLA_LAYERS if n <= config.num_layers]
    assert active_dsa_layers == expected_mla_layers, (
        f"Kimi-K3.1 expects DSA on every MLA layer up to {config.num_layers} "
        f"({expected_mla_layers}), got {active_dsa_layers}"
    )
    assert dsa_config.get("index_topk_freq", 1) == 1 and dsa_config.get("index_rope_dim", 0) == 0
    assert dsa_config.get("index_k_norm_type", "layernorm") == "layernorm"
    config.kimi_dsa_layers = active_dsa_layers
    config.kimi_dsa_index_topk = dsa_config["index_topk"]
    config.kimi_dsa_index_num_heads = dsa_config["index_num_heads"]
    config.kimi_dsa_index_head_dim = dsa_config["index_head_dim"]
    config.miles_dsa_topk_backend = topk_backend


def get_kimi_k31_spec(args, config, vp_stage):
    hf_config = load_hf_config(args.hf_checkpoint)
    configure_kimi_k31_dsa(config, hf_config.text_config.dsa_config, args.miles_dsa_topk_backend)
    if args.dsa_impl == "megatron":
        # Resolve inside the training worker so --train-env-vars and Ray's runtime
        # environment select exactly the same tie policy as the Miles indexer.
        if config.dsa_indexer_topk_backend == "flashinfer":
            from sglang.srt.environ import envs

            config.dsa_indexer_topk_deterministic = envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.get()
            config.dsa_indexer_topk_tie_break = flashinfer_tie_break_value()
        return get_kimi_k3_spec(args, config, vp_stage, mla_attention=KimiK31NativeDSAAttention)
    return get_kimi_k3_spec(args, config, vp_stage, mla_attention=KimiK31DSAAttention)
