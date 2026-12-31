import torch
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.transformer_layer import TransformerLayer

from miles_plugins.models.ergo.ops import (
    ErgoExpertOutputNorm,
    ErgoResidualBlend,
    ErgoRMSNorm,
    ordered_dispatch_gather,
    upcast_combine,
)


def _release_if_copied(consumed: torch.Tensor, result: torch.Tensor) -> None:
    """Free `consumed`'s memory while autograd keeps its node, as Megatron's deallocate_output_tensor does, unless
    `result` still shares it (a one-rank all-to-all or an identity sort returns its input)."""
    if consumed.untyped_storage().data_ptr() != result.untyped_storage().data_ptr():
        consumed.data = torch.empty((1,), device=consumed.device, dtype=consumed.dtype)


class ErgoTransformerLayer(TransformerLayer):
    """Sandwich-normed block on an fp32 residual stream: for the attention and then the FFN branch,
    h = blend(post_norm(branch(pre_norm(h))), h)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        assert self.config.hidden_dropout == 0.0, "Ergo has no hidden dropout"
        self.post_attention_residual = ErgoResidualBlend(self.config)
        self.post_ffn_residual = ErgoResidualBlend(self.config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        rotary_pos_emb: torch.Tensor | None = None,
        rotary_pos_cos: torch.Tensor | None = None,
        rotary_pos_sin: torch.Tensor | None = None,
        rotary_pos_cos_sin: torch.Tensor | None = None,
        attention_bias: torch.Tensor | None = None,
        inference_context: BaseInferenceContext | None = None,
        packed_seq_params: PackedSeqParams | None = None,
        sequence_len_offset: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del context_mask, kwargs
        assert hidden_states.dtype == torch.float32, "Ergo's residual stream is fp32 (--fp32-residual-connection)"
        attention_output, bias = self.self_attention(
            self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            inference_context=inference_context,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            rotary_pos_cos_sin=rotary_pos_cos_sin,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
        )
        assert bias is None
        hidden_states = self.post_attention_residual(self.post_self_attn_layernorm(attention_output), hidden_states)

        mlp_kwargs = {"padding_mask": padding_mask}
        if self.is_moe_layer:
            mlp_kwargs["input_ids"] = input_ids
        mlp_output, bias = self.mlp(self.pre_mlp_layernorm(hidden_states), **mlp_kwargs)
        assert bias is None
        hidden_states = self.post_ffn_residual(self.post_mlp_layernorm(mlp_output), hidden_states)
        return hidden_states, context


class ErgoMoELayer(MoELayer):
    """Megatron's MoE layer plus the two output norms it has no slot for: each routed expert's output is
    RMS-normalized with that expert's weight before its routing weight applies, and the shared expert's
    output with its own weight before it joins the routed sum."""

    def __init__(self, config, *args, **kwargs) -> None:
        super().__init__(config, *args, **kwargs)
        # A routing weight applied inside the experts would be cancelled by the norm after them; only the
        # alltoall dispatcher applies --moe-combine-in-fp32's probs at the combine instead.
        assert config.moe_combine_in_fp32 and config.moe_token_dispatcher_type == "alltoall"
        assert not (
            config.moe_permute_fusion or config.moe_pad_expert_input_to_capacity
        ), "upcast_combine replays the unfused, dropless unpermute"
        assert config.expert_tensor_parallel_size == 1, "the expert norm needs each expert's whole output"
        assert not config.moe_shared_expert_overlap, "the shared expert output is normed in postprocess"
        assert not (
            config.log_moe_overload_factor or config.overlap_dispatch_backward_with_experts_wgrad
        ), "routed_experts_compute below does not carry these"
        self.expert_output_norm = ErgoExpertOutputNorm(config)
        self.shared_expert_output_norm = ErgoRMSNorm(config, config.hidden_size, config.layernorm_epsilon)

    def preprocess(self, hidden_states: torch.Tensor, probs: torch.Tensor, routing_map: torch.Tensor):
        # permute's backward sums each token's expert-row gradients, the backward's combine, in a fixed order too
        with ordered_dispatch_gather():
            return super().preprocess(hidden_states, probs, routing_map)

    def dispatch(self, hidden_states: torch.Tensor, probs: torch.Tensor):
        dispatched = super().dispatch(hidden_states, probs)
        # the all-to-all has sent the permuted tokens; neither its backward nor permute's reads them
        _release_if_copied(hidden_states, dispatched[0])
        return dispatched

    def routed_experts_compute(self, hidden_states: torch.Tensor, probs: torch.Tensor):
        dispatched_input, tokens_per_expert, permuted_probs = self.token_dispatcher.dispatch_postprocess(
            hidden_states, probs
        )
        # the sort into expert order has read the all-to-all's output; nothing reads it again
        _release_if_copied(hidden_states, dispatched_input)
        expert_output, mlp_bias = self.experts(dispatched_input, tokens_per_expert, permuted_probs)
        # Without expert TP, combine_preprocess only sorts the rows into the order they are sent in. The norm writes them
        # in that order itself, so the sort needs no second tensor of every row.
        rows = torch.arange(expert_output.shape[0], device=expert_output.device)
        send_order = self.token_dispatcher.combine_preprocess(rows.unsqueeze(1)).squeeze(1)
        expert_output = self.expert_output_norm(
            expert_output, tokens_per_expert.tolist(), self.local_expert_indices, send_order
        )
        return expert_output, mlp_bias

    def postprocess(self, output: torch.Tensor, shared_expert_output: torch.Tensor) -> torch.Tensor:
        # exact bf16 -> fp32 upcast; the combine only reorders rows before here, so the fp32 sums are unchanged
        routed = upcast_combine(self.token_dispatcher, output)
        dtype = shared_expert_output.dtype
        shared = self.shared_expert_output_norm(shared_expert_output).to(dtype)
        return (routed + shared).to(dtype)
