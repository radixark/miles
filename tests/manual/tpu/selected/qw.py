import transformers.models.qwen4_exp.modeling_qwen4_exp as mod
from common import F, cfg, grouped, layer_ids, layout, load, math, nn, raw, single, torch, train, weight

from miles.kernels.tpu.gated_delta_rule import gated_delta_rule, short_conv

n = 2304
config = mod.Qwen4ExpTextConfig(**cfg)
config._attn_implementation = "eager"
pre = "model.language_model."
ids, gold = single(n)
pos = torch.arange(n)[None]
seg = torch.zeros(n, dtype=torch.int32, device="tpu")
rope = mod.Qwen4ExpTextRotaryEmbedding(config)
embs = tuple(t.to("tpu") for t in rope(torch.zeros(1, n, 1, dtype=torch.bfloat16), pos))
mask = torch.zeros(1, 1, n, n, dtype=torch.bfloat16).masked_fill(pos.t() < pos, -float("inf")).to("tpu")


def delta(query, key, value, g, beta, **kw):
    return gated_delta_rule(query[0], key[0], value[0], g[0], beta[0], segment_ids=seg)[None], None


def conv(x, weight, bias, activation, **kwargs):
    return short_conv(x[0].T, weight[:, None], segment_ids=seg).T[None]


def dilated(self, x, pk):
    w = self.conv1d.weight
    return F.silu(sum(F.pad(x, (0, 0, j * config.ngram_size, 0))[:, :n] * w[:, 0, -1 - j] for j in range(w.shape[-1])))


def expert(self, x, indices, probs):
    return grouped(x, indices, probs, self.gate_up_proj, self.down_proj, self.act_fn)


mod.torch_chunk_gated_delta_rule = delta
mod.causal_conv1d_fn = conv
mod.Qwen4ExpTextPLELayer._short_conv = dilated
mod.Qwen4ExpTextExperts.forward = expert


def index(self, x, embs, mask, pk):
    cos, sin = embs
    r = self.compress_ratio
    assert n % r == 0 and n >= self.token_budget
    q, k = self.index_qk_proj(x).split([self.index_n_heads * self.index_head_dim, self.index_head_dim], dim=-1)
    q = self.q_layernorm(q.view(1, n, self.index_n_heads, -1))
    q = mod.apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
    k = self.k_layernorm(k.view(1, n // r, r, -1).float().mean(2).to(x.dtype))
    k = mod.apply_rotary_pos_emb(k.unsqueeze(1), cos=cos[:, ::r], sin=sin[:, ::r]).squeeze(1)
    scores = (q[0].float() @ k[0].float().T).relu().sum(1) / math.sqrt(self.index_head_dim)
    complete = mask[0, 0, :, r - 1 :: r] == 0
    best = scores.masked_fill(~complete, -torch.inf).topk(self.block_topk).indices
    # Causality hides future keys. All visible keys in the unfinished block must survive.
    keep = torch.zeros_like(complete).scatter(1, best, True) | ~complete
    return torch.zeros_like(mask).masked_fill(~keep.repeat_interleave(r, -1), -torch.inf)


mod.Qwen4ExpTextQSAIndexer.forward = index


class Recorder(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.weight = table.weight

    def forward(self, x):
        return x[..., None]


class Lookup(nn.Module):
    def __init__(self, orig, prefix):
        super().__init__()
        orig.layer_multipliers = weight(prefix + "layer_multipliers")
        orig.ngram_heads_vocab_sizes = torch.tensor(orig.head_vocab_sizes)
        orig.ngram_heads_offsets = torch.tensor(orig.head_offsets)
        orig.ngram_embedding = Recorder(orig.ngram_embedding)
        idx = orig(ids[None], None)
        keys, inv = idx.unique(return_inverse=True)
        self.indices = inv.to("tpu")
        parts = [raw(prefix + f"ngram_embedding.shard_{i}.weight") for i in range(config.split_ngram_parts)]
        assert sum(len(p) for p in parts) == orig.ngram_embedding.weight.shape[0]
        off = 0
        v = []
        for p in parts:
            v.append(p[keys[(keys >= off) & (keys < off + len(p))] - off])
            off += len(p)
        self.rows = nn.Parameter(torch.cat(v))
        print("PLE", keys.shape, self.rows.shape)

    def forward(self, x, pk):
        return F.embedding(self.indices, self.rows).flatten(-2)


def stage(i):
    p = pre + f"layers.{i}."
    with torch.device("meta"):
        layer = mod.Qwen4ExpTextDecoderLayer(config, i)
    sd = {k[len(p) :]: weight(k) for k in layout if k.startswith(p) and not k.startswith(p + "ple.ple_embedding.")}
    if layer.ple:
        layer.ple.ple_embedding = Lookup(layer.ple.ple_embedding, p + "ple.ple_embedding.")
        sd["ple.ple_embedding.rows"] = layer.ple.ple_embedding.rows
    layer.load_state_dict(sd, assign=True, strict=True)
    return layer.named_parameters(prefix=f"layers.{i}"), lambda x: layer(
        x, position_embeddings=embs, attention_mask=mask, ple_input_ids=inp[None]
    )


embed = nn.Parameter(weight(pre + "embed_tokens.weight"))
lm = nn.Parameter(weight("lm_head.weight"))
mix = load(mod.Qwen4ExpTextGatedResidual(config, use_combine=False), pre + "hyper_connection_mixer.")


def start(t):
    return F.embedding(t, embed)[None].repeat(1, 1, config.hc_count)


def finish(x):
    return F.linear(mix(x)[0], lm)


inp, gold = ids.to("tpu"), gold.to("tpu")
train(
    [
        ({"embed": embed}, start),
        *(stage(i) for i in layer_ids),
        ({"head": lm, **dict(mix.named_parameters())}, finish),
    ],
    inp,
    gold,
)
