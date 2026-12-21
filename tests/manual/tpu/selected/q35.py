"""Qwen3.5 GDN and full attention with the original on-policy output projection and loss."""

from common import F, c, conf, data, layout, name, path, raw, source_ids, torch, train
from scripts.tpu.pruned_model import size_model_to_hf_config
from torchtitan.models import qwen3_5

from miles.backends.torchtitan_utils import true_on_policy as top

n = 512
spec = qwen3_5.build_model_config(
    name.split("-", 1)[1], parallelism=c.ParallelismConfig(), seq_len=n, attn_backend="flex"
)
if "miles_source_layer_ids" in conf:
    spec.layers = [spec.layers[i] for i in source_ids]
else:
    size_model_to_hf_config(spec, hf_config=c.load_hf_config(str(path)), parallelism=c.ParallelismConfig())
spec.enable_weight_tying = False
c._disable_load_balancing(spec)
c._replace_inner_attention(spec)
c._prepare_blocks_for_compile(spec)
with torch.device("meta"):
    net = c._without_multimodal_encoders(spec).build()
net.to_empty(device="cpu")
adapter = type(spec)._owner.state_dict_adapter_cls(spec, None)
state = {k: raw(k) for k in layout if not k.startswith("model.visual.")}
net.load_state_dict(adapter.from_hf(state), assign=True, strict=True)
del state
top.install(net)

tokens, positions, targets = data(n, (129, 254, 122))
pad = n - len(tokens)
gold = F.pad(targets, (0, pad), value=-100).to("tpu")
pos = torch.cat((positions, torch.arange(pad, dtype=torch.int32))).to("tpu")
seg = torch.arange(n, device="tpu", dtype=torch.int32) - pos
starts = top.packed_sequences.sequence_starts(seg, top.MAX_SEQUENCES)
mask = (torch.arange(n) >= len(tokens)).to("tpu")


def wrap(layer):
    router = layer.feed_forward.router
    router.tokens_per_expert_E = torch.zeros(router.gate.weight.shape[0], device="tpu")
    return lambda x: layer(x, (seg, starts), pos, padding_mask=mask)


def finish(x):
    logits = net.lm_head(net.norm(x))
    return F.cross_entropy(logits.reshape(n, -1).float(), gold, ignore_index=-100)


parts = [({"tok_embeddings.weight": net.tok_embeddings.weight}, net.tok_embeddings)]
for i, layer in enumerate(net.layers.values()):
    parts.append((layer.named_parameters(prefix=f"layers.{i}"), wrap(layer)))
parts.append(({"norm.weight": net.norm.weight, "lm_head.weight": net.lm_head.weight}, finish))
train(parts, tokens, gold, positions, fused_head=True)
