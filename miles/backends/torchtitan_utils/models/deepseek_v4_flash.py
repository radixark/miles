"""DeepSeek V4 Flash with the native compressor, mHC and hash router on TPU."""

from dataclasses import dataclass, fields
from typing import NamedTuple

import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models import deepseek_v4
from torchtitan.models.deepseek_v4.attention import DSV4InnerAttention
from torchtitan.models.deepseek_v4.mhc import HcPre

from miles import platforms
from miles.backends.torchtitan_utils.models.glm5_next.layers import ClampedSwiGLU, _sinkhorn
from miles.kernels.tpu.sparse_attention import latent_attention, select_pools


def mix_branches(module, x):
    flat = x.flatten(-2).float()
    proj = torch.nn.functional.linear(flat, module.hc_fn.float()) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + module.norm_eps
    )
    scale, bias = module.hc_scale.float(), module.hc_base.float()
    eps = module.sinkhorn.eps
    pre = (proj[..., :4] * scale[0] + bias[:4]).sigmoid() + eps
    post = 2 * (proj[..., 4:8] * scale[1] + bias[4:8]).sigmoid()
    logits = (proj[..., 8:] * scale[2] + bias[8:]).unflatten(-1, (4, 4))
    # The rollout adds eps to every row probability before the first column normalization.
    return pre, post, _sinkhorn(logits, module.sinkhorn.sinkhorn_iters, eps)


class PackedHcPre(HcPre):
    @dataclass(kw_only=True, slots=True)
    class Config(HcPre.Config):
        pass

    def forward(self, x):
        pre, post, comb = mix_branches(self, x)
        return (x.float() * pre.unsqueeze(-1)).sum(-2).to(x.dtype), post, comb


def configure_experts(layer, text):
    for experts in (layer.feed_forward.routed_experts, layer.feed_forward.shared_experts):
        experts.activation_fn = ClampedSwiGLU.Config(swiglu_limit=text.swiglu_limit)


def _packed_pre(config):
    return PackedHcPre.Config(
        **{f.name: getattr(config, f.name) for f in fields(config) if f.init}
    )  # config-access-exempt: Preserve the native hyperconnection configuration and sharding.


class PackedDocuments(NamedTuple):
    positions: torch.Tensor
    cu_seq_q: torch.Tensor


class PackedV4Attention(DSV4InnerAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(DSV4InnerAttention.Config):
        def build_attention_metadata(self, positions, **kwargs):
            # The compressor accepts empty documents. Pad with repeated end offsets to keep static shapes.
            positions = positions.int()
            tokens = torch.arange(positions.numel(), dtype=torch.int32, device=positions.device)
            starts = torch.where(positions == 0, tokens, tokens.numel()).sort().values
            return PackedDocuments(positions, torch.nn.functional.pad(starts, (0, 1), value=tokens.numel()))

    def forward(self, q, kv, *args, attention_metadata, **kwargs):
        positions = attention_metadata.positions
        tokens = torch.arange(q.size(0), device=q.device, dtype=torch.int32)
        starts = tokens - positions
        distance = tokens[:, None] - tokens
        visible = (starts[:, None] == starts) & (distance >= 0) & (distance < self.window_size)
        ratio = self.compress_ratio
        if ratio > 1:
            compressed = args[0]
            # Titan packs only complete groups, in document order, then pads the unused slots.
            ends = torch.where((positions + 1) % ratio == 0, tokens, tokens.numel()).sort().values
            ends = ends[: compressed.size(0)]
            eligible = (ends[None] >= starts[:, None]) & (ends[None] <= tokens[:, None])
            if ratio == 4:
                iq, ik, weights = args[1:4]
                scores = ((iq @ ik.T).float().relu() * weights.float().unsqueeze(-1)).sum(1)
                eligible = select_pools(scores, eligible, self.index_topk)
            visible = torch.cat((visible, eligible), dim=1)
            kv = torch.cat((kv, compressed))
        return latent_attention(q, kv, visible, self.softmax_scale, sink=args[-1])


def build_model_config(
    flavor: str, *, parallelism: ParallelismConfig, seq_len: int, attn_backend: str = "flex", hf_config
):
    text = hf_config.get_text_config()
    config = flash_config(parallelism, seq_len)
    if text.num_hidden_layers != len(config.layers):
        raise ValueError("Expected a full DeepSeek V4 Flash checkpoint")
    return configure_packed_layers(config, text)


def flash_config(parallelism, seq_len):
    return deepseek_v4.build_model_config(
        "deepseek_v4_flash", parallelism=parallelism, seq_len=seq_len, indexer_loss_coeff=0.0
    )


def configure_packed_layers(config, text):
    platform = platforms.current_platform
    if PackedV4Attention.Config not in platform.titan_passthrough_attention_types():
        raise ValueError(f"Packed DeepSeek V4 Flash attention is unsupported on {platform.device_type}")

    expected = [
        "hash_moe" if layer.feed_forward.router.layer_id < layer.feed_forward.router.n_hash_layers else "moe"
        for layer in config.layers
    ]
    if text.mlp_layer_types != expected or text.hc_mult != config.hc_mult:
        raise ValueError("Expected V4 Flash mHC and matching hash and learned routers")
    kinds = {1: "sliding_attention", 4: "compressed_sparse_attention", 128: "heavily_compressed_attention"}
    if [kinds[ratio] for ratio in config.compress_ratios] != text.layer_types:
        raise ValueError("V4 compression schedule differs from the selected source layers")
    config.n_layers = len(config.layers)
    for i, layer in enumerate(config.layers):
        configure_experts(layer, text)
        layer.hc_attn_pre = _packed_pre(layer.hc_attn_pre)
        layer.hc_ffn_pre = _packed_pre(layer.hc_ffn_pre)
        router = layer.feed_forward.router
        inner = layer.attention.inner_attention
        if (text.index_topk, text.sliding_window, text.num_experts_per_tok) != (
            inner.index_topk,
            inner.window_size,
            router.top_k,
        ):
            raise ValueError("V4 attention or routing settings differ from the selected decoder")
        router.layer_id = i
        router.n_hash_layers = text.mlp_layer_types.count("hash_moe")
        if i < router.n_hash_layers:
            # Hash routers have a token-to-expert table instead of a load-balancing bias.
            layer.feed_forward.load_balance_coeff = None
        layer.attention.inner_attention = PackedV4Attention.Config(
            window_size=inner.window_size,
            compress_ratio=inner.compress_ratio,
            softmax_scale=inner.softmax_scale,
            index_topk=inner.index_topk,
        )
    return config
