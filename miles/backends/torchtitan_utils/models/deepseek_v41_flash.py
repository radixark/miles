"""DeepSeek V4.1 four-layer BF16 fixture for short packed documents."""

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from torchtitan.models.base.module import Module
from torchtitan.models.common.decoder_sharding import replicated_state_sharding_config
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.deepseek_v4 import flavors
from torchtitan.models.deepseek_v4.model import DeepSeekV4Model, DeepSeekV4TransformerBlock

from miles.kernels.tpu.sparse_attention import latent_attention
from miles.utils.processing_utils import load_tokenizer

from .deepseek_v4_flash import PackedV4Attention, configure_experts, flash_config, mix_branches


_DOCUMENT_SIZE = 512
_WINDOW_SIZE = 128


class FrozenEngram:
    def __init__(self, root, text):
        # Only checkpoint loading requires the companion SGLang TPU Engram implementation.
        from sglang.srt.layers.engram import EngramHasher, EngramLayout, compute_engram_hash_ids

        self.hash_ids = compute_engram_hash_ids

        tokenizer = load_tokenizer(root, local_files_only=True)
        self.hasher = EngramHasher(
            EngramLayout.from_config(text), tokenizer, text.engram_pad_token_id, text.engram_compressed_vocab_size
        )
        weights = json.loads((Path(root) / "model.safetensors.index.json").read_text())["weight_map"]

        def read(part):
            key = "layers.0.engram.embed." + part
            with safe_open(Path(root) / weights[key], framework="pt", device="cpu") as f:
                return f.get_tensor(key).view(torch.uint8)

        self.rows, self.scales = read("weight"), read("scale")
        if len(self.rows) != text.engram_num_embeddings[0] or self.scales.shape != (len(self.rows), 8):
            raise ValueError("Engram rows and MXFP8 scales disagree")

    def __call__(self, tokens, positions):
        h = self.hasher
        pos = positions.cpu().reshape(-1)
        if pos.max().item() >= _DOCUMENT_SIZE:
            raise ValueError(f"The short V4.1 path requires documents no longer than index_topk={_DOCUMENT_SIZE}")
        back = torch.arange(4)
        offsets = torch.arange(pos.numel())[:, None] - back
        window = tokens.cpu().long().reshape(-1)[offsets.clamp_min(0)]
        ids = self.hash_ids(window, pos[:, None] < back, h.pad_id, h.token_map, h.multipliers, h.primes, h.offsets)
        weights = self.rows[ids].view(torch.float8_e4m3fn).float().unflatten(-1, (-1, 32))
        scale = self.scales[ids].view(torch.float8_e8m0fnu).float()
        return (weights * scale.unsqueeze(-1)).flatten(1).to(device=tokens.device, dtype=torch.bfloat16)


def _collapse(x, pre):
    return (x.float() * pre.unsqueeze(-1)).sum(1).to(x.dtype)


def _rotate(rope, x, positions, inverse=False):
    rotated = rope(x[..., -64:], positions=positions, inverse=inverse)
    return torch.cat((x[..., :-64], rotated), dim=-1)


def _compressed_kv(x):
    """Mirror the TPU CSA2 record format with straight-through gradients."""
    values = x.detach().float()
    scale = values.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448
    decoded = (values / scale).to(torch.float8_e4m3fn).float() * scale
    return decoded.to(x.dtype) + (x - x.detach())


def _tiled_attention(q, kv, positions, scale, sink, *, compressed=None, pairs_only=False):
    """Bound the key ranges for a tile by the window and the maximum document length."""
    t = torch.arange(q.size(0), device=q.device)
    start = t - positions
    pieces = []
    tile = 256
    for i in range(0, q.size(0), tile):
        rows = slice(i, i + tile)
        local = slice(max(0, i + 1 - _WINDOW_SIZE), i + tile)
        distance = t[rows, None] - t[local]
        visible = (start[rows, None] == start[local]) & (distance >= 0) & (distance < _WINDOW_SIZE)
        keys = kv[local]
        if compressed is not None:
            # Every eligible compressed key fits index_topk, even in a document crossing a tile boundary.
            cols = slice(max(0, i + 1 - _DOCUMENT_SIZE), i + tile)
            eligible = (start[rows, None] == start[cols]) & (t[rows, None] >= t[cols])
            if pairs_only:
                eligible = eligible & (positions[cols] % 2 == 1)
            visible = torch.cat((visible, eligible), dim=1)
            keys = torch.cat((keys, compressed[cols]))
        pieces.append(latent_attention(q[rows], keys, visible, scale, sink))
    return torch.cat(pieces)


class EngramProjection(Module):
    def __init__(self):
        super().__init__()
        self._sharding_config = replicated_state_sharding_config("q_weight", "k_weight")
        self.q_weight = nn.Parameter(torch.empty(4, 5120))
        self.k_weight = nn.Parameter(torch.empty(4, 5120))
        self.wkv = Linear.Config(
            inplace_wgrad_accum=False,
            in_features=6144,
            out_features=25600,
            bias=False,
            sharding_config=replicated_state_sharding_config("weight"),
        ).build()

    def reset_parameters(self):
        nn.init.ones_(self.q_weight)
        nn.init.ones_(self.k_weight)


class V41Block(DeepSeekV4TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV4TransformerBlock.Config):
        index: int

    def __init__(self, config):
        super().__init__(config)
        self.index = config.index
        self.feed_forward.router.gate.weight.requires_grad_(False)
        if not self.index:
            self.engram = EngramProjection()
        else:
            self.attn = nn.Module()
            indexer = self.attn.indexer = nn.Module()
            indexer.wq_b = Linear.Config(
                inplace_wgrad_accum=False,
                in_features=1280,
                out_features=4096,
                bias=False,
                sharding_config=replicated_state_sharding_config("weight"),
            ).build()
            indexer.weights_proj = Linear.Config(
                inplace_wgrad_accum=False,
                in_features=5120,
                out_features=32,
                bias=False,
                sharding_config=replicated_state_sharding_config("weight"),
            ).build()
            if self.index in (1, 2):
                indexer.wk = Linear.Config(
                    inplace_wgrad_accum=False,
                    in_features=512,
                    out_features=128,
                    bias=False,
                    sharding_config=replicated_state_sharding_config("weight"),
                ).build()
                indexer.k_norm = RMSNorm.Config(
                    normalized_shape=128, eps=1e-20, sharding_config=replicated_state_sharding_config("weight")
                ).build()
                compressor = self.attn.compressor = nn.Module()
                compressor.wkv = Linear.Config(
                    inplace_wgrad_accum=False,
                    in_features=5120,
                    out_features=512,
                    bias=False,
                    sharding_config=replicated_state_sharding_config("weight"),
                ).build()
                compressor.norm = RMSNorm.Config(
                    normalized_shape=512, eps=1e-20, sharding_config=replicated_state_sharding_config("weight")
                ).build()
                if self.index == 1:
                    compressor.wgate = Linear.Config(
                        inplace_wgrad_accum=False,
                        in_features=5120,
                        out_features=512,
                        bias=False,
                        sharding_config=replicated_state_sharding_config("weight"),
                    ).build()

    def _lookup(self, x, rows):
        key, value = self.engram.wkv(rows).split((20480, 5120), -1)
        key = key.float().view_as(x)
        weight = self.engram.q_weight.float() * self.engram.k_weight.float()
        norm = torch.rsqrt(x.float().square().mean(-1) + 1e-20) * torch.rsqrt(key.square().mean(-1) + 1e-20)
        dot = (x.float() * weight * key).sum(-1) * norm * 5120**-0.5
        magnitude = dot.abs().clamp_min(1e-6).sqrt()
        # Match the rollout gate at zero, including the sign bit of negative zero.
        gate = torch.where(dot.view(torch.int32) < 0, -magnitude, magnitude).sigmoid()
        return (x.float() + gate.unsqueeze(-1) * value.float().unsqueeze(1)).to(x.dtype)

    def _attention(self, x, pos, carry):
        a = self.attention
        q = _rotate(a.rope, a.wq_b(a.q_norm(a.wq_a(x))).view(-1, 64, 512), pos)
        # The TPU sliding-window cache stores all 512 lanes in BF16.
        kv = _rotate(a.rope, a.kv_norm(a.wkv(x)).unsqueeze(1), pos).squeeze(1)
        sink = a.attn_sink.weight.flatten()
        # Layer 1 compresses complete pairs, layer 2 refreshes each token and layer 3 reuses its records.
        if self.index in (1, 2):
            c = self.attn.compressor
            # Match the TPU compressor, which rounds to BF16 only after normalization.
            raw = F.linear(x.float(), c.wkv.weight.float())
            if self.index == 1:
                gate = F.linear(x.float(), c.wgate.weight.float())
                scores = torch.stack((gate.roll(1, 0), gate), 1).softmax(1)
                raw = (torch.stack((raw.roll(1, 0), raw), 1) * scores).sum(1)
            anchor = (pos - 1).clamp_min(0) if self.index == 1 else pos
            latent = _rotate(a.rope, c.norm(raw).to(x.dtype).unsqueeze(1), anchor).squeeze(1)
            carry = _compressed_kv(latent)
        out = _tiled_attention(q, kv, pos, a.softmax_scale, sink, compressed=carry, pairs_only=self.index == 1)
        out = _rotate(a.rope, out, pos, inverse=True).reshape(-1, 8, 4096)
        return a.wo_b(torch.einsum("tgd,grd->tgr", out, a.wo_a.weight.view(8, 1024, 4096)).flatten(1)), carry

    def forward(self, x, positions, pre, carry, rows):
        if not self.index:
            x = self._lookup(x, rows)
        next_pre, post, comb = mix_branches(self.hc_attn_pre, x)
        out, carry = self._attention(self.attention_norm(_collapse(x, pre)), positions, carry)
        x = self.hc_post(out, x, post, comb)
        pre, post, comb = mix_branches(self.hc_ffn_pre, x)
        out = self.feed_forward(self.ffn_norm(_collapse(x, next_pre)))
        return self.hc_post(out, x, post, comb), pre, carry


class V41Policy(DeepSeekV4Model):
    padding_document_size = _DOCUMENT_SIZE

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV4Model.Config):
        root: str
        text: object

    def __init__(self, config):
        super().__init__(config)
        self.hc_head = nn.Identity()
        self._source = config
        # Engram lookup, pair compression, per-token compression and reuse each guard the same forward.
        self.compiled_block_variants = len(config.layers)

    def init_states(self, **kwargs):
        # DCP scans even the CPU-only Engram scale when reading safetensors metadata.
        from safetensors.torch import _TYPES

        _TYPES.setdefault("F8_E8M0", torch.float8_e8m0fnu)
        super().init_states(**kwargs)
        with torch.device("cpu"):
            self.table = FrozenEngram(self._source.root, self._source.text)

    def preprocess_inputs(self, input_dict, **kwargs):
        tokens, positions = input_dict["input"], input_dict["positions"]
        return tokens, input_dict["labels"], {"positions": positions, "rows": self.table(tokens, positions)}, {}

    def forward(self, tokens, positions, rows):
        x = self.tok_embeddings(tokens).unsqueeze(1).expand(-1, 4, -1)
        pre = (torch.arange(4, device=x.device) == 0).float().expand(x.size(0), -1)
        carry = None
        for block in self.layers.values():
            x, pre, carry = block(x, positions, pre, carry, rows)
        return self.lm_head(self.norm(_collapse(x, pre)))


def _kwargs(config):
    return {
        f.name: getattr(config, f.name) for f in fields(config) if f.init
    }  # config-access-exempt: Read only the declared dataclass constructor fields.


def build_model_config(flavor, *, parallelism, seq_len, hf_config, attn_backend="flex"):
    text = hf_config.get_text_config()
    if flavor != "DeepSeek-V4.1-4layer" or text.compress_ratios != [0, 2, 1, 1] or text.index_topk != _DOCUMENT_SIZE:
        raise ValueError("Expected the V4.1 four-layer checkpoint")
    base = flash_config(parallelism, seq_len)
    base.tok_embeddings.embedding_dim = base.lm_head.in_features = base.norm.normalized_shape = base.dim = 5120
    base.norm.eps = base.norm_eps = 1e-20
    base.n_layers = 4
    base.compress_ratios = (1,) * 4
    layers = flavors._build_v4_layers(
        n_layers=4,
        dim=5120,
        n_heads=64,
        head_dim=512,
        rope_head_dim=64,
        q_lora_rank=1280,
        o_lora_rank=1024,
        n_groups=8,
        compress_ratios=base.compress_ratios,
        window_size=_WINDOW_SIZE,
        norm_eps=1e-20,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=_DOCUMENT_SIZE,
        moe_inter_dim=2304,
        num_experts=384,
        num_shared_experts=1,
        top_k=6,
        vocab_size=129280,
        n_hash_layers=0,
        route_norm=True,
        route_scale=1.5,
        load_balance_coeff=1e-3,
        rope=base.layers[0].attention.rope,
        rope_compress=base.layers[2].attention.rope,
        hc_mult=4,
        sinkhorn_iters=20,
        hc_eps=1e-6,
        dense_layers=set(),
        enable_sp=parallelism.enable_sequence_parallel,
        enable_ep=parallelism.expert_parallel_degree > 1,
    )
    for i, block in enumerate(layers):
        configure_experts(block, text)
        if i:
            block.attention.rope = replace(base.layers[2].attention.rope)
        inner = block.attention.inner_attention
        block.attention.inner_attention = PackedV4Attention.Config(
            window_size=_WINDOW_SIZE, compress_ratio=1, softmax_scale=inner.softmax_scale, index_topk=_DOCUMENT_SIZE
        )
    base.layers = [V41Block.Config(index=i, **_kwargs(block)) for i, block in enumerate(layers)]
    return V41Policy.Config(root=hf_config._name_or_path, text=text, **_kwargs(base))
