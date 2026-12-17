from common import F, c, cfg, layer_ids, layout, nn, path, raw, time, torch, train, unpack, weight
from tiktoken import Encoding
from tiktoken.load import load_tiktoken_bpe

from miles.kernels.tpu.flash_attention import bind_packed_attention
from miles.kernels.tpu.moe import grouped_experts

n = 128
tok = Encoding(
    name="k3_train",
    pat_str=r" ?[A-Za-z]+|[.]",
    mergeable_ranks=load_tiktoken_bpe(str(path / "tiktoken.model")),
    special_tokens={},
)
text = ("The garden gate is blue. Every day the blue bird sings near the green tree. " * 100).strip()
tokens = tok.encode_ordinary(text)[: n + 1]
assert tok.decode(tokens) == text[: len(tok.decode(tokens))]
ids = torch.tensor(tokens[:-1], dtype=torch.int32, device="tpu")
gold = torch.tensor(tokens[1:], dtype=torch.long, device="tpu")
seg = torch.zeros(n, dtype=torch.int32, device="tpu")
attn = bind_packed_attention()
linear_cfg = cfg["linear_attn_config"]
inner = c.TpuKimiDeltaInnerAttention.Config(lower_bound=linear_cfg["gate_lower_bound"]).build()
pre = "language_model.model."
D, H, K = cfg["hidden_size"], linear_cfg["num_heads"], linear_cfg["head_dim"]
E, L, R = cfg["num_experts"], cfg["routed_expert_hidden_size"], cfg["num_experts_per_token"]
expert_width = cfg["moe_intermediate_size"]
experts_per_shard = 128


def norm(x, w):
    return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + cfg["rms_norm_eps"]) * w.float()).to(
        x.dtype
    )


def mix(x, p, tag):
    values = x.unflatten(-1, (-1, D)).float()
    scores = (norm(values, p[tag + "norm.weight"]) * p[tag + "proj.weight"].float()).sum(-1)
    return (values * scores.softmax(-1).unsqueeze(-1)).sum(1).to(x.dtype)


def act(g, u):
    gate, up = cfg["activation_situ_beta"], cfg["activation_situ_linear_beta"]
    return (gate * torch.tanh(g.float() / gate) * g.float().sigmoid() * up * torch.tanh(u.float() / up)).to(g.dtype)


def feed(x, p, stem):
    def proj(s):
        return p[stem + s + "_proj.weight"]

    return F.linear(act(F.linear(x, proj("gate")), F.linear(x, proj("up"))), proj("down"))


def linear(x, p):
    def proj(z, s):
        return F.linear(z, p["self_attn." + s + "_proj.weight"])

    def get(tag):
        return p["self_attn." + tag + "_conv1d.weight"]

    z = inner(
        proj(x, "q"),
        proj(x, "k"),
        proj(x, "v"),
        proj(proj(x, "f_a"), "f_b").view(n, H, K),
        proj(x, "b"),
        get("q"),
        get("k"),
        get("v"),
        p["self_attn.A_log"],
        p["self_attn.dt_bias"].view(H, K),
        attention_metadata=seg,
    )
    z = norm(z.float(), p["self_attn.o_norm.weight"]) * proj(x, "g").view(n, H, K).float().sigmoid()
    return proj(z.flatten(1).to(x.dtype), "o")


def mla(x, p):
    def proj(z, s):
        return F.linear(z, p["self_attn." + s + "_proj.weight"])

    heads = cfg["num_attention_heads"]
    key_dim, shared_dim, value_dim = cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]
    q = proj(norm(proj(x, "q_a"), p["self_attn.q_a_layernorm.weight"]), "q_b").view(n, heads, key_dim + shared_dim)
    low, shared = F.linear(x, p["self_attn.kv_a_proj_with_mqa.weight"]).split((cfg["kv_lora_rank"], shared_dim), -1)
    kv = proj(norm(low, p["self_attn.kv_a_layernorm.weight"]), "kv_b").view(n, heads, key_dim + value_dim)
    k, v = kv.split((key_dim, value_dim), -1)
    k = torch.cat((k, shared[:, None].expand(n, heads, shared_dim)), -1)
    z = attn(q, k, v, seg).flatten(1)
    return proj(z * proj(x, "g").sigmoid(), "o")


def dense_or_route(i, p, bias, x):
    # Completed blocks stay on the left. The last D channels hold the running sum of the current block.
    boundary = i % cfg["attn_res_block_size"] == 0
    res = x if boundary else x[..., :-D]
    h = x if i == 0 else mix(x, p, "self_attention_res_")
    h = norm(h, p["input_layernorm.weight"])
    z = linear(h, p) if i + 1 in linear_cfg["kda_layers"] else mla(h, p)
    if not boundary:
        z = x[..., -D:] + z
    h = norm(mix(torch.cat((res, z), -1), p, "mlp_res_"), p["post_attention_layernorm.weight"])
    if i == 0:
        return torch.cat((res, z + feed(h, p, "mlp.")), -1)
    scores = F.linear(h.float(), p["block_sparse_moe.gate.weight"].float()).sigmoid()
    route = (scores + bias).topk(R).indices
    s = scores.gather(1, route)
    s = s / s.sum(-1, keepdim=True)
    shared = feed(h, p, "block_sparse_moe.shared_experts.")
    low = F.linear(h, p["block_sparse_moe.routed_expert_down_proj.weight"])
    return torch.cat((res, z, shared, low, torch.zeros_like(low), s, route.float()), -1)


def shard(x, wu, wd, offset):
    base, low, y, s, indices = x.split((x.size(-1) - 2 * (L + R), L, L, R, R), -1)
    # Keep global top-k scores. Give out-of-shard slots zero mass before clamping ids.
    local = indices.int() - offset
    probs = s * ((local >= 0) & (local < wu.shape[0]))
    ix = local.clamp(0, wu.shape[0] - 1)
    y = y + grouped_experts(low.bfloat16(), ix, probs, wu, wd, activation=act, output_dtype=torch.float32)
    return torch.cat((base, low, y, s, indices), -1)


def merge(x, p):
    history = x.size(-1) - 2 * (D + L + R)
    res, z, shared, _, y, _, _ = x.bfloat16().split((history, D, D, L, L, R, R), -1)
    routed = F.linear(norm(y, p["routed_expert_norm.weight"]), p["routed_expert_up_proj.weight"])
    return torch.cat((res, z + (shared + routed)), -1)


def block(i):
    src = pre + f"layers.{i}."
    p = {}
    tail = {}
    bias = None
    for key in layout:
        if not key.startswith(src) or ".experts." in key:
            continue
        a = weight(key)
        if key.endswith("correction_bias"):
            bias = a.to("tpu")
            continue
        if key.endswith("A_log"):
            a = a[:H]
        if "routed_expert_up_" in key or "routed_expert_norm." in key:
            tail[key.split("block_sparse_moe.")[1]] = nn.Parameter(a)
        else:
            p[key[len(src) :]] = nn.Parameter(a)
    yield {src + k: v for k, v in p.items()}, lambda x: dense_or_route(i, p, bias, x)
    if not i:
        return
    for j in range(0, E, experts_per_shard):
        yield make_shard(src, j)
    yield {src + k: v for k, v in tail.items()}, lambda x: merge(x, tail)


def make_shard(src, j):
    count = min(experts_per_shard, E - j)
    wu = torch.empty(count, 2 * expert_width, L, dtype=torch.bfloat16)
    wd = torch.empty(count, L, expert_width, dtype=torch.bfloat16)
    for ix in range(count):
        for t, mat in [(1, wu[ix, :expert_width]), (3, wu[ix, expert_width:]), (2, wd[ix])]:
            key = src + f"block_sparse_moe.experts.{j + ix}.w{t}.weight"
            mat.copy_(unpack(raw(key + "_packed"), raw(key + "_scale")))
    a, b = nn.Parameter(wu), nn.Parameter(wd)
    print("CONVERT", src, j, time.time())
    off = torch.tensor(j, dtype=torch.int32, device="tpu")
    return {src + str(j) + ".gu": a, src + str(j) + ".down": b}, lambda x: shard(x, a, b, off)


embed = nn.Parameter(weight(pre + "embed_tokens.weight"))
lm = nn.Parameter(weight("language_model.lm_head.weight"))
end = {
    k: nn.Parameter(weight(pre + k))
    for k in ["norm.weight", "output_attn_res_norm.weight", "output_attn_res_proj.weight"]
}


def finish(x):
    h = mix(x, end, "output_attn_res_")
    return F.linear(norm(h, end["norm.weight"]), lm)


train(
    [
        ({"embed": embed}, lambda t: F.embedding(t, embed)),
        *(s for i in layer_ids for s in block(i)),
        ({"head": lm, **end}, finish),
    ],
    ids,
    gold,
)
