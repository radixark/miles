from common import F, cfg, data, grouped, layer_ids, load, math, nn, torch, train, weight

from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4RMSNorm,
    Gemma4TextConfig,
    Gemma4TextDecoderLayer,
    Gemma4TextExperts,
    Gemma4TextRotaryEmbedding,
)

n = 2112
config = Gemma4TextConfig(**cfg)
config._attn_implementation = "eager"
prefix = "model.language_model."
ids, pos, gold = data(n)
rope = Gemma4TextRotaryEmbedding(config)
seg = torch.arange(n) - pos
dist = pos[:, None] - pos
allow = (seg[:, None] == seg) & (dist >= 0)


def init(t):
    valid = allow & (dist < config.sliding_window) if t == "sliding_attention" else allow
    print("MASK", t, valid.sum().item())
    return tuple(z.to("tpu") for z in rope(torch.zeros(1, n, 1, dtype=torch.bfloat16), pos[None], t)), torch.zeros(
        n, n, dtype=torch.bfloat16
    ).masked_fill(~valid, -float("inf"))[None, None].to("tpu")


masks = {t: init(t) for t in set(config.layer_types)}
ids, gold = ids.to("tpu"), gold.to("tpu")


def expert(self, x, ids, p):
    return grouped(x, ids, p, self.gate_up_proj, self.down_proj, self.act_fn)


Gemma4TextExperts.forward = expert
embed = nn.Parameter(weight(prefix + "embed_tokens.weight"))
norm = load(Gemma4RMSNorm(config.hidden_size, eps=config.rms_norm_eps), prefix + "norm.")
scale = torch.tensor(math.sqrt(config.hidden_size), dtype=embed.dtype, device="tpu")


def start(ids):
    return F.embedding(ids, embed)[None] * scale


def finish(x):
    logits = F.linear(norm(x)[0], embed).float()
    cap = config.final_logit_softcapping
    return torch.tanh(logits / cap) * cap


def stage(i):
    with torch.device("meta"):
        layer = Gemma4TextDecoderLayer(config, i)
    load(layer, prefix + f"layers.{i}.")
    layer.layer_scalar = layer.layer_scalar.to("tpu")
    pair, mask = masks[config.layer_types[i]]
    return layer.named_parameters(prefix=f"layers.{i}"), lambda x: layer(
        x, position_embeddings=pair, attention_mask=mask, shared_kv_states={}
    )


train(
    [({"embed": embed}, start), *(stage(i) for i in layer_ids), ({"embed": embed, "norm": norm.weight}, finish)],
    ids,
    gold,
    pos,
)
