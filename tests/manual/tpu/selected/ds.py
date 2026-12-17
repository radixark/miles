import gc
from common import c, data, layer_ids, layout, time, titan_key, torch, train, weight

from torchtitan.models import deepseek_v3

n = 1024
spec = deepseek_v3.build_model_config("671B", parallelism=c.ParallelismConfig(), seq_len=n, attn_backend="flex")
spec.layers = [spec.layers[i] for i in layer_ids]
c._disable_load_balancing(spec)
c._replace_inner_attention(spec)
c._prepare_blocks_for_compile(spec)
with torch.device("meta"):
    net = spec.build()
sd = (
    type(spec)
    ._owner.state_dict_adapter_cls(spec, None)
    .from_hf({titan_key(k): weight(k) for k in layout if not k.endswith("_scale_inv")})
)
print("CONVERT", len(sd), time.time())
net.load_state_dict(sd, strict=True, assign=True)
net.lm_head.inplace_wgrad_accum = False
del sd
gc.collect()
tokens, pos, gold = data(n)
tokens, pos, gold = [t.to("tpu") for t in (tokens, pos, gold)]
seg = torch.arange(n, dtype=torch.int32, device="tpu") - pos


def setup(layer):
    if hasattr(layer.feed_forward, "router"):
        router = layer.feed_forward.router
        router.tokens_per_expert_E = torch.zeros(router.gate.weight.shape[0], device="tpu")
        layer.feed_forward.expert_bias_E = layer.feed_forward.expert_bias_E.float().to("tpu")
    rope = layer.attention.rope
    rope._init_self_buffers(buffer_device=torch.device("cpu"))
    cache = torch.view_as_real(rope.cache).flatten(-2).to("tpu")
    rope._reshape_cache = lambda q, positions: cache[positions.long()][:, None, :]
    return lambda x: layer(x, seg, pos)


def finish(x):
    return net.lm_head(net.norm(x))


parts = [(net.tok_embeddings.named_parameters(prefix="tok_embeddings"), net.tok_embeddings)]
for i, layer in enumerate(net.layers.values()):
    parts.append((layer.named_parameters(prefix=f"layers.{i}"), setup(layer)))
parts.append(({"lm_head.weight": net.lm_head.weight, "norm.weight": net.norm.weight}, finish))
train(parts, tokens, gold, pos)
