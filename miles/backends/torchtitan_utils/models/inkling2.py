"""BF16 Inkling2 Small text policy for the model.llm checkpoint served on TPU."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.module import Module
from torchtitan.models.base.state_dict_adapter import StateDictAdapter
from torchtitan.models.common.flops import quadratic_attention_flops_per_token
from transformers import PretrainedConfig

from miles.backends.torchtitan_utils.models.text import TextDecoder, TextRouter
from miles.kernels.tpu.moe import grouped_experts
from miles.kernels.tpu.relative_attention import relative_attention
from miles_plugins.models.inkling2 import ops

_PREFIX = "model.llm."


class Inkling2Weights(StateDictAdapter):
    """Keep HF interleaving on device, including for a single local ICI expert stack."""

    def to_hf(self, state_dict, *, to_quantized_layout=False):
        if to_quantized_layout:
            raise ValueError("Inkling2 requires BF16 expert weights")
        return {
            _PREFIX
            + name.replace("tok_embeddings.", "embed.")
            .replace("lm_head.", "unembed.")
            .replace(".routed_experts.", ".experts."): value
            for name, value in state_dict.items()
        }

    def from_hf(self, hf_state_dict, *, is_quantized_layout=False):
        if is_quantized_layout:
            raise ValueError("Inkling2 requires BF16 expert weights")
        return {
            name.removeprefix(_PREFIX)
            .replace("unembed.", "lm_head.")
            .replace("embed.", "tok_embeddings.")
            .replace(".experts.", ".routed_experts."): value
            for name, value in hf_state_dict.items()
            if name.startswith(_PREFIX)
        }


class Inkling2Router(TextRouter, nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(cfg.n_routed_experts, cfg.hidden_size))
        # The checkpoint bias affects selection only. It is never trained.
        self.register_buffer("bias", torch.zeros(cfg.n_routed_experts, dtype=torch.float32))
        self.top_k = cfg.num_experts_per_tok
        self.route_scale = cfg.route_scale

    def forward(self, x):
        logits = F.linear(x.float(), self.weight.float())
        scores = logits.sigmoid()
        ids = self._select_experts(scores + self.bias.float())
        # Replay replaces only ids. Select unbiased logits without a serial TPU gather.
        selected = ids.unsqueeze(-1) == torch.arange(scores.size(-1), device=x.device)
        chosen = torch.where(selected, logits.unsqueeze(1), 0.0).sum(-1)
        # log(sigmoid(x)) = -softplus(-x). Replayed sigmoid scores may all underflow.
        log_scores = -F.softplus(-chosen)
        return ids, log_scores.softmax(-1) * self.route_scale


class Inkling2MoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate = Inkling2Router(cfg)
        self.gate_cap, self.up_cap = cfg.mlp_gate_softcap, cfg.mlp_up_softcap
        experts, width, dim = cfg.n_routed_experts, cfg.intermediate_size, cfg.hidden_size
        self.routed_experts = nn.Module()
        self.routed_experts.w13_weight = nn.Parameter(torch.empty(experts, 2 * width, dim))
        self.routed_experts.w2_weight = nn.Parameter(torch.empty(experts, dim, width))

    def _activate(self, gate, up):
        return ops.situ(gate.float(), up.float(), self.gate_cap, self.up_cap).to(gate.dtype)

    def forward(self, x):
        ids, weights = self.gate(x)
        return grouped_experts(
            x,
            ids,
            weights,
            self.routed_experts.w13_weight,
            self.routed_experts.w2_weight,
            activation=self._activate,
            interleaved=True,
        )


class ShortConv(nn.Module):
    def __init__(self, cfg, channels, *, dynamic_heads=None):
        super().__init__()
        self.width = cfg.sconv_kernel_size
        self.heads = dynamic_heads
        if dynamic_heads is None:
            self.weight = nn.Parameter(torch.zeros(channels, 1, self.width))
        else:
            self.static_w = nn.Parameter(torch.zeros(self.width, channels))
            self.weight_proj = nn.Parameter(torch.zeros(dynamic_heads * self.width, cfg.hidden_size))

    def forward(self, x, positions, source=None):
        if self.heads is None:
            # Static checkpoint taps are oldest first. Dynamic taps are already in lag order.
            return ops.short_conv(x, positions, self.weight[:, 0].flip(-1).T)
        dynamic = F.linear(source, self.weight_proj).view(-1, self.heads, self.width)
        return ops.short_conv(x, positions, self.static_w, dynamic_weight=dynamic)


class Attention(nn.Module):
    def __init__(self, cfg, local):
        super().__init__()
        self.cfg = cfg
        self.window = cfg.sliding_window_size if local else None
        self.heads = cfg.swa_num_attention_heads if local else cfg.num_attention_heads
        self.kv_heads = cfg.swa_num_key_value_heads if local else cfg.num_key_value_heads
        self.head_dim = cfg.swa_head_dim if local else cfg.head_dim
        if self.heads % self.kv_heads:
            raise ValueError("Inkling2 requires an integral number of queries per KV head")
        hidden = cfg.hidden_size
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        self.wq_du = nn.Linear(hidden, q, bias=False)
        self.wk_dv = nn.Linear(hidden, kv, bias=False)
        self.wv_dv = nn.Linear(hidden, kv, bias=False)
        self.wr_du = nn.Linear(hidden, self.heads * cfg.d_rel, bias=False)
        self.gate_attn = nn.Linear(hidden, q, bias=False)
        self.attn_sink_proj = nn.Linear(hidden, self.heads, bias=False)
        self.wo_ud = nn.Linear(q, hidden, bias=False)
        self.q_l2_clip = nn.Module()
        self.q_l2_clip.scale = nn.Parameter(torch.ones(self.heads, self.head_dim))
        self.rel_l2_clip = nn.Module()
        self.rel_l2_clip.scale = nn.Parameter(torch.ones(self.heads, cfg.d_rel))
        self.rel_logits_proj = nn.Module()
        self.rel_logits_proj.proj = nn.Parameter(torch.zeros(cfg.d_rel, self.window or cfg.rel_extent))
        dynamic_heads = None if local else self.kv_heads
        self.k_sconv = ShortConv(cfg, kv, dynamic_heads=dynamic_heads)
        self.v_sconv = ShortConv(cfg, kv, dynamic_heads=dynamic_heads)

    def forward(self, xq, xk, xv, positions):
        cfg = self.cfg
        tau = None
        if self.window is None:
            tau = ops.log_scaling_tau(positions, cfg.log_scaling_n_floor, cfg.log_scaling_alpha)
        q = ops.l2_clip(
            self.wq_du(xq).view(-1, self.heads, self.head_dim),
            cfg.qk_l2_clip_threshold,
            scale=self.q_l2_clip.scale,
            output_scale=tau,
        )
        r = ops.l2_clip(
            self.wr_du(xq).view(-1, self.heads, cfg.d_rel),
            cfg.rel_l2_clip_threshold,
            scale=self.rel_l2_clip.scale,
            output_scale=tau,
        )
        k = self.k_sconv(self.wk_dv(xk), positions, xk).view(-1, self.kv_heads, self.head_dim)
        k = ops.l2_clip(k, cfg.qk_l2_clip_threshold)
        v = self.v_sconv(self.wv_dv(xv), positions, xv).view_as(k)
        if cfg.use_value_norm_no_gamma:
            v = ops.rms_norm(v, None, cfg.rms_norm_eps, v.dtype)
        out = relative_attention(
            q, k, v, r, self.rel_logits_proj.proj, self.attn_sink_proj(xq), positions, window=self.window
        )
        return self.wo_ud((out.float() * self.gate_attn(xq).float().sigmoid()).to(xq.dtype))


class Norm(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(cfg.hidden_size))
        self.eps = cfg.rms_norm_eps

    def forward(self, x):
        return ops.rms_norm(x, self.weight, self.eps, self.weight.dtype)


class Inkling2Block(Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.local = index in cfg.local_layer_ids
        self.boundary = index % cfg.n_layers_per_attn_res_block == 0
        self.normalize = cfg.attn_res_normalize_values
        if self.local:
            self.attn_norm = Norm(cfg)
        else:
            self.q_input_norm = Norm(cfg)
            self.k_input_norm = Norm(cfg)
            self.v_input_norm = Norm(cfg)
        self.attn = Attention(cfg, self.local)
        self.attn_sconv = ShortConv(cfg, cfg.hidden_size)
        self.mlp_norm = Norm(cfg)
        self.mlp = Inkling2MoE(cfg)
        self.mlp_sconv = ShortConv(cfg, cfg.hidden_size)

    @property
    def feed_forward(self):
        return self.mlp

    def forward(self, partial, blocks, attn_query, mlp_query, positions):
        sources = [*blocks, partial]
        if attn_query is None:
            mixed = [partial] * (1 if self.local else 3)
        else:
            mixed = ops.attn_res_mix(sources, attn_query.view(-1, partial.size(-1)), normalize_values=self.normalize)
        if self.local:
            inputs = (self.attn_norm(mixed[0]),) * 3
        else:
            inputs = self.q_input_norm(mixed[0]), self.k_input_norm(mixed[1]), self.v_input_norm(mixed[2])
        attention = self.attn_sconv(self.attn(*inputs, positions), positions)
        # At the first layer of a new block the preceding partial becomes a completed snapshot.
        if self.boundary:
            blocks = tuple(sources)
            partial = attention.float()
        else:
            partial = partial.float() + attention.float()
        (mixed,) = ops.attn_res_mix([*blocks, partial], mlp_query[None], normalize_values=self.normalize)
        mlp = self.mlp_sconv(self.mlp(self.mlp_norm(mixed)), positions)
        return (partial + mlp.float()).to(mlp.dtype)


class LMHead(nn.Linear):
    def forward(self, x):
        # Match the serving head: preserve FP32 logits through the soft cap.
        return F.linear(x.float(), self.weight.float())


class Inkling2Decoder(TextDecoder):
    state_dict_adapter_cls = Inkling2Weights

    @dataclass(kw_only=True, slots=True)
    class Config(TextDecoder.Config):
        text: PretrainedConfig
        enable_weight_tying: bool = False

        def get_nparams_and_flops(self, model, seq_len):
            total = sum(p.numel() for p in model.parameters())
            active = total - model.tok_embeddings.weight.numel()
            attention = 0
            for layer in model.layers.values():
                attn = layer.attn
                bank = sum(p.numel() for p in layer.mlp.routed_experts.parameters())
                active -= (
                    bank // self.text.n_routed_experts * (self.text.n_routed_experts - self.text.num_experts_per_tok)
                )
                attention += quadratic_attention_flops_per_token(
                    num_heads=attn.heads,
                    qk_head_dim=attn.head_dim,
                    v_head_dim=attn.head_dim,
                    seq_len=seq_len,
                    sliding_window_size=attn.window,
                )
            return total, 6 * active + attention

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.enable_weight_tying = False
        cfg = config.text
        size = cfg.hidden_size
        self.tok_embeddings = nn.Embedding(cfg.padded_vocab_size, size)
        self.embed_norm = Norm(cfg)
        self.layers = nn.ModuleDict({str(i): Inkling2Block(cfg, i) for i in range(len(config.layers))})
        # The residual bank grows at each boundary. Dynamo specializes on its length.
        block_size = cfg.n_layers_per_attn_res_block
        self.compiled_block_variants = len(
            {
                (i % block_size == 0, (i + block_size - 1) // block_size, layer.local)
                for i, layer in enumerate(self.layers.values())
            }
        )
        self.attn_res = nn.Module()
        self.attn_res.attn_queries = nn.ParameterList(
            [
                nn.Parameter(torch.zeros(size if layer.local else (3, size), dtype=torch.float32))
                for layer in list(self.layers.values())[1:]
            ]
        )
        self.attn_res.mlp_queries = nn.ParameterList(
            [nn.Parameter(torch.zeros(size, dtype=torch.float32)) for _ in self.layers]
        )
        self.attn_res.output_query = nn.Parameter(torch.zeros(size, dtype=torch.float32))
        self.norm = Norm(cfg)
        self.lm_head = LMHead(size, cfg.padded_vocab_size, bias=False)

    def init_weights(self, *, buffer_device=None):
        # CPU offload stages parameters through FSDP. The frozen selection bias is
        # a buffer, so materialize it on the compute device before loading the checkpoint.
        for layer in self.layers.values():
            router = layer.mlp.gate
            router.bias = torch.zeros_like(router.bias, device=buffer_device)

    def preprocess_inputs(self, input_dict, **kwargs):
        return input_dict["input"], input_dict["labels"], {"positions": input_dict["positions"]}, {}

    def forward(self, tokens, positions):
        cfg = self.config.text
        partial = self.embed_norm(self.tok_embeddings(tokens))
        blocks = ()
        for i, layer in enumerate(self.layers.values()):
            query = self.attn_res.attn_queries[i - 1] if i else None
            updated = layer(partial, blocks, query, self.attn_res.mlp_queries[i], positions)
            # Retain the input directly. Returning it as a block output would attach an FSDP hook to a view.
            if layer.boundary:
                blocks = (*blocks, partial)
            partial = updated
        (hidden,) = ops.attn_res_mix(
            [*blocks, partial], self.attn_res.output_query[None], normalize_values=cfg.attn_res_normalize_values
        )
        logits = self.lm_head(self.norm(hidden))
        padded = torch.arange(cfg.padded_vocab_size, device=logits.device) >= cfg.vocab_size
        return ops.softcap_masked_logits(logits, cfg.final_logit_softcapping, padded)


def build_model_config(flavor: str, *, parallelism: ParallelismConfig, seq_len: int, attn_backend: str, hf_config):
    text = hf_config.get_text_config()
    if text.model_type != "inkling2_model" or not 0 < seq_len <= text.max_position_embeddings:
        raise ValueError("Expected an Inkling2 Small text config and a valid context length")
    if text.pre_norm_pre_affine or text.final_norm_pre_affine or text.tie_word_embeddings or not text.use_gate_bias:
        raise ValueError("Inkling2 Small needs post-affine norms, untied embeddings and a router selection bias")
    if text.to_dict().get("loop_config") is not None:
        raise ValueError("Inkling2 Small does not support looped layers")
    # In-memory BF16 target configs have no path. Never read the source manifest from the working directory.
    checkpoint = hf_config._name_or_path
    if checkpoint and (precision := Path(checkpoint) / "hf_quant_config.json").is_file():
        # Even the dequantized slice retains its per-group precision manifest.
        groups = json.loads(precision.read_text())["model"]["parameter_groups"]
        for group in groups:
            if group["compute_dtype"] != "bfloat16" and any(".mlp.experts." in key for key in group["tensors"]):
                raise ValueError("Use the dequantized BF16 Inkling2 checkpoint, not NVFP4 or MXFP8")
    return Inkling2Decoder.Config(
        text=text, layers=[Module.Config() for _ in range(text.num_hidden_layers)], max_context_length=seq_len
    )
