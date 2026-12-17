import re
from common import F, cfg, grouped, load, name, nn, os, raw, single, time, torch, train, unpack, weight

from miles.kernels.tpu.gated_delta_rule import gated_delta_rule, short_conv

ds = name.startswith("Deep")
pre = "" if ds else "model.language_model."
count = 4 if ds else 5
n = 384 if ds else 128
if ds:
    import transformers.models.deepseek_v4.modeling_deepseek_v4 as mod

    config = mod.DeepseekV4Config(**cfg)
    Layer = mod.DeepseekV4DecoderLayer
    Expert = mod.DeepseekV4Experts
    Head = mod.DeepseekV4HyperHead
    Norm = mod.DeepseekV4RMSNorm
else:
    import transformers.models.glm5_next.modeling_glm5_next as mod

    config = mod.Glm5NextTextConfig(**cfg)
    assert n % config.index_kpool == 0
    config.index_topk = int(os.environ.get("TPU_INDEX_TOPK", config.index_topk))
    assert config.index_topk > 0 and config.index_topk % config.index_kpool == 0
    Layer = mod.Glm5NextTextDecoderLayer
    Expert = mod.Glm5NextTextExperts
    Head = mod.Glm5NextTextHyperHead
    Norm = mod.Glm5NextTextRMSNorm
config._attn_implementation = "eager"
ids, gold = single(n)
pos = torch.arange(n)[None]
seg = torch.zeros(n, dtype=torch.int32, device="tpu")
if ds:
    rope = mod.DeepseekV4RotaryEmbedding(config)
    embs = {
        k: tuple(t.to("tpu") for t in rope(torch.zeros(1, n, 1, dtype=torch.bfloat16), pos, layer_type=k))
        for k in ["main", "compress"]
    }
    d = pos.t() - pos
    mask = (
        torch.zeros(1, 1, n, n, dtype=torch.bfloat16)
        .masked_fill((d < 0) | (d >= config.sliding_window), -float("inf"))
        .to("tpu")
    )
else:
    mask = torch.ones(1, n, dtype=torch.bool, device="tpu")

    def delta(query, key, value, g, beta, **kw):
        return gated_delta_rule(query[0], key[0], value[0], g[0], beta[0], segment_ids=seg, chunk_size=16)[None], None

    def conv(x, weight, bias, activation, **kwargs):
        return short_conv(x[0].T, weight[:, None].to(x.dtype), segment_ids=seg).T[None]

    # Single unpadded document. Every four-token pool is valid, so no dynamic boolean indexing.
    def pool(self, packed_states):
        r = self.index_kpool
        h = self.head_dim
        k, g, _ = packed_states.split([h, h, 1], dim=-1)
        w = (g.reshape(1, n // r, r, h).float() + self.index_kpool_compress_ape.float()).softmax(2)
        keys = (w.to(k.dtype) * k.reshape(1, n // r, r, h)).sum(2)
        ix = torch.arange(n, device=k.device).view(1, n // r, r)
        return keys, ix, torch.ones(1, n // r, dtype=torch.bool, device=k.device)

    mod.Glm5NextTextIndexer.get_pooled_states = pool
    mod.chunk_kimi_delta_attention = delta
    mod.causal_conv1d_fn = conv
ids, gold, pos = ids.to("tpu"), gold.to("tpu"), pos.to("tpu")


def expert(self, x, indices, probs):
    return grouped(
        x,
        indices,
        probs,
        self.gate_up_proj,
        self.down_proj,
        self.act_fn if ds else F.silu,
        self.limit if ds else self.swiglu_limit,
    )


Expert.forward = expert


def transform(k):
    k = re.sub("^(attn|ffn)_hc[.]", r"hc_\1_", k)
    if not ds:
        return k.replace("forget_gate.", "")
    for a, b in [
        ("self_attn.", "attn."),
        ("input_layernorm", "attn_norm"),
        ("post_attention_layernorm", "ffn_norm"),
        ("mlp.", "ffn."),
        ("attn.sinks", "attn.attn_sink"),
        ("q_a_proj", "wq_a"),
        ("q_a_norm", "q_norm"),
        ("q_b_proj", "wq_b"),
        ("kv_proj", "wkv"),
        ("o_a_proj", "wo_a"),
        ("o_b_proj", "wo_b"),
        ("compressor.indexer.scorer.", "indexer."),
        ("compressor.indexer.wq_b", "indexer.wq_b"),
        ("compressor.indexer.", "indexer.compressor."),
        ("compressor.kv_norm", "compressor.norm"),
        ("position_bias", "ape"),
        ("compressor.gate_proj", "compressor.wgate"),
        ("gate_proj", "w1"),
        ("down_proj", "w2"),
        ("up_proj", "w3"),
        ("e_score_correction_bias", "bias"),
    ]:
        k = k.replace(a, b)
    return k


def read(p, k, target):
    if k == "self_attn.conv1d.weight":
        return torch.cat([weight(p + "self_attn." + q + "_conv1d.weight") for q in "qkv"]).bfloat16()
    if k.startswith("mlp.experts."):
        w = torch.empty_like(target, device="cpu", dtype=torch.bfloat16)
        for i, chunk in enumerate(w):
            names = ["down_proj"] if k.endswith("down_proj") else ["gate_proj", "up_proj"]
            for a, b in zip(chunk.chunk(len(names)), names, strict=True):
                kk = p + transform(f"mlp.experts.{i}.{b}")
                a.copy_(unpack(raw(kk + ".weight"), raw(kk + ".scale")) if ds else weight(kk + ".weight"))
        return w
    a = weight(p + transform(k))
    return a.reshape(target.shape)


def stage(i):
    p = pre + f"layers.{i}."
    with torch.device("meta"):
        layer = Layer(config, i)
    sd = {k: read(p, k, t) for k, t in layer.state_dict().items()}
    layer.load_state_dict(sd, assign=True, strict=True)
    for m in list(layer.modules()):
        if hasattr(m, "rotary_emb"):
            m.rotary_emb = mod.DeepseekV4RotaryEmbedding(config).to("tpu")
    for m in layer.modules():
        for key, b in m.named_buffers(recurse=False):
            setattr(m, key, b.to("tpu"))
    print("CONVERT", i, len(sd), time.time())
    if ds:

        def fn(x):
            return layer(x, position_embeddings=embs, position_ids=pos, attention_mask=mask, input_ids=ids[None])

    else:

        def fn(x):
            return layer(x, position_ids=pos, attention_mask=mask)[0]

    return layer.named_parameters(prefix=f"layers.{i}"), fn


embed = nn.Parameter(weight("embed.weight" if ds else pre + "embed_tokens.weight"))
lm = nn.Parameter(weight("head.weight" if ds else "lm_head.weight"))
norm = load(Norm(config.hidden_size, eps=config.rms_norm_eps), pre + "norm.")
head = Head(config) if ds else Head()
if ds:
    head.load_state_dict(
        {k: weight(k.replace("hc_", "hc_head_")).reshape(t.shape) for k, t in head.state_dict().items()},
        assign=True,
        strict=True,
    )


def start(t):
    return F.embedding(t, embed)[None, :, None, :].expand(-1, -1, config.hc_mult, -1).contiguous()


def finish(x):
    return F.linear(norm(head(x))[0], lm)


train(
    [
        ({"embed": embed}, start),
        *(stage(i) for i in range(count)),
        ({"head": lm, "norm": norm.weight, **dict(head.named_parameters())}, finish),
    ],
    ids,
    gold,
)
