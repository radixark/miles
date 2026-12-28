"""FSDP and packed operations for unannotated Transformers text blocks."""

from dataclasses import dataclass

import torch
from torchtitan.config import TORCH_DTYPE_MAP
from torchtitan.distributed.fsdp import apply_fsdp_to_decoder
from torchtitan.models.base.model import BaseModel
from torchtitan.models.base.module import Module
from torchtitan.models.common.flops import delta_rule_flops_per_token, quadratic_attention_flops_per_token

from miles.kernels.tpu.moe import grouped_experts


class TextRouter:
    """Expose the same expert selection hook as TorchTitan while preserving HF gate parameters."""

    top_k: int

    def _select_experts(self, scores, expert_bias_E=None):
        return scores.topk(self.top_k, dim=-1).indices

    def route(self, logits, *, normalize):
        scores = logits.softmax(dim=-1, dtype=torch.float32)
        indices = self._select_experts(scores)
        if normalize:
            # Replayed experts may all have underflowed in the full softmax.
            weights = logits.gather(-1, indices).softmax(dim=-1, dtype=torch.float32)
        else:
            weights = scores.gather(-1, indices)
        return scores, weights, indices


class GroupedExperts:
    def forward(self, hidden_states, top_k_index, top_k_weights):
        return grouped_experts(
            hidden_states,
            top_k_index,
            top_k_weights,
            self.gate_up_proj,
            self.down_proj,
            activation=lambda gate, up: self.act_fn(gate) * up,
        )


def packed_mask(positions, dtype, window):
    # A new document starts wherever the position resets to zero, including padding.
    doc = torch.arange(positions.numel(), device=positions.device) - positions
    return packed_mask_block(doc, doc, positions, positions, dtype, window)


def packed_mask_block(row_ids, col_ids, row_pos, col_pos, dtype, window):
    # Within a document the distance is the same in absolute and document-relative coordinates.
    distance = row_pos[:, None] - col_pos
    allowed = (row_ids[:, None] == col_ids) & (distance >= 0)
    if window is not None:
        allowed = allowed & (distance < window)
    return torch.zeros_like(distance, dtype=dtype).masked_fill(~allowed, -torch.inf)[None, None]


def validate_text_config(text, seq_len, attention_types):
    if text.num_hidden_layers <= 0 or len(text.layer_types) != text.num_hidden_layers:
        raise ValueError("Expected one attention type per decoder layer")
    unsupported = set(text.layer_types) - attention_types
    if unsupported:
        raise ValueError(f"Unsupported attention types: {sorted(unsupported)}")
    if not 0 < seq_len <= text.max_position_embeddings:
        raise ValueError(f"Expected a sequence length in [1, {text.max_position_embeddings}], got {seq_len}")


class TextDecoder(BaseModel):
    supports_pipeline_parallel = False

    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        layers: list[Module.Config]
        max_context_length: int

        def get_nparams_and_flops(self, model, seq_len):
            # Match Titan's 6 * active parameters plus attention operations per token.
            total = sum(p.numel() for p in model.parameters())
            active = total if self.enable_weight_tying else total - model.tok_embeddings.weight.numel()
            cfg = self.text
            for module in model.modules():
                if isinstance(module, GroupedExperts):
                    topk = module.active_experts
                    bank = module.gate_up_proj.numel() + module.down_proj.numel()
                    active -= bank // cfg.num_experts * (cfg.num_experts - topk)
            flops = 6 * active
            for kind, layer in zip(cfg.layer_types, model.layers.values(), strict=True):
                if kind == "linear_attention":
                    flops += delta_rule_flops_per_token(
                        num_heads=cfg.linear_num_value_heads,
                        key_head_dim=cfg.linear_key_head_dim,
                        v_head_dim=cfg.linear_value_head_dim,
                    )
                else:
                    dim = layer.self_attn.head_dim
                    flops += quadratic_attention_flops_per_token(
                        num_heads=cfg.num_attention_heads,
                        qk_head_dim=dim,
                        v_head_dim=dim,
                        seq_len=seq_len,
                        sliding_window_size=cfg.sliding_window if kind == "sliding_attention" else None,
                    )
            return total, flops

    def _parallelize(self, parallelism_context):
        # These are plain HF modules. All their placement is handled by the decoder FSDP pass.
        if parallelism_context.tp_enabled or parallelism_context.ep_enabled or parallelism_context.cp_enabled:
            raise ValueError("The Transformers text decoder supports data parallelism only")

    def _apply_fsdp(self, *, parallelism_context, training, parallelism):
        # A replicated data-parallel group must also reduce gradients across replicas.
        mesh = ["dp_replicate", "dp_shard"] if parallelism_context.dp_replicate_enabled else "dp_shard"
        apply_fsdp_to_decoder(
            self,
            parallelism_context.get_mesh(mesh),
            param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
            reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
            pp_enabled=False,
            cpu_offload=training.enable_cpu_offload,
            reshard_after_forward_policy=parallelism.fsdp_reshard_after_forward,
        )
