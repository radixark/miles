"""Native Qwen3.8-Next Multi-Token Prediction (MTP) layer, block spec, and runtime hooks.

Matches the Qwen3.8-Next (``qwen4_exp``) MTP architecture:
  1. Pre-FC zero-centered RMSNorms:
       - ``enorm`` on 1-stream token embeddings ``[s, b, H]`` (``mtp.pre_fc_norm_embedding.weight``)
       - ``hnorm`` as a single ``TENorm(hc_count * H)`` applied across the full pre-contraction
         multi-stream HC hidden state ``[s, b, hc_count * H]`` *before* reshaping to
         ``[s, b, hc_count, H]`` (differing from Megatron's default per-stream norm of width ``H``).
  2. Separate per-stream projections ``e_proj`` (``H -> H``, broadcast across streams) and
     ``h_proj`` (``H -> H``, applied per stream), summed and flattened back to ``[s, b, hc_count * H]``.
  3. One Qwen3.8-Next QSA + MoE + multi-stream HC decoder layer (``mtp.layers.0.*``, no PLE, no
     block layernorms), built with Rollout Routing Replay (R3) disabled so R3 only tracks main
     decoder routers.
  4. ``Qwen38NextHCHeadContraction`` (``mtp.hyper_connection_mixer.*``) contracting
     ``[s, b, hc_count * H] -> [s, b, H]`` with no ``final_layernorm``.
  5. Optional sequence-chunked, activation-checkpointed MTP cross-entropy (default
     ``chunk_size=1024``) to avoid materializing full-sequence ``[S, B, V]`` logits tensors on
     long packed microbatches.
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable

import torch
import torch.nn.functional as F
from megatron.core import tensor_parallel
from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TENorm
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec, get_gpt_mtp_block_spec
from megatron.core.tensor_parallel.mappings import (
    gather_from_tensor_model_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.multi_token_prediction import (
    MultiTokenPredictionLayer,
    MultiTokenPredictionLayerSubmodules,
)
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.utils import make_viewless_tensor
from torch import Tensor
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from miles.utils.replay_base import routing_replay_manager
from miles_plugins.models.qwen3_8_next.hyper_connection import Qwen38NextHCHeadContraction, Qwen38NextHyperConnection
from miles_plugins.models.qwen3_8_next.ops.attention import Qwen38NextAttention
from miles_plugins.models.qwen3_8_next.qwen3_8_next import _strip_block_layernorms

DEFAULT_MTP_CE_CHUNK_SIZE = 1024


def _unwrap_linear_output(output: Tensor | tuple[Tensor, Tensor | None]) -> Tensor:
    return output[0] if isinstance(output, tuple) else output


def fuse_qwen3_8_next_mtp_embeddings(
    hidden_states: Tensor,
    decoder_input: Tensor,
    *,
    enorm: Callable[[Tensor], Tensor],
    hnorm: Callable[[Tensor], Tensor],
    e_proj: Callable[[Tensor], Tensor | tuple[Tensor, Tensor | None]],
    h_proj: Callable[[Tensor], Tensor | tuple[Tensor, Tensor | None]],
    hc_count: int,
    hidden_size: int,
    gather_fn: Callable[[Tensor], Tensor] | None = None,
    scatter_fn: Callable[[Tensor], Tensor] | None = None,
) -> Tensor:
    """Fuse 1-stream token embeddings and ``hc_count``-stream HC hidden states for MTP.

    Applies ``hnorm`` across the full ``hc_count * hidden_size`` hidden vector before
    reshaping to ``[s, b, hc_count, hidden_size]``, matching Qwen3.8-Next's MTP fusion.
    """
    normed_emb = enorm(decoder_input)
    normed_hidden = hnorm(hidden_states)

    seq_len, batch_size, _ = normed_hidden.shape
    hidden_streams = normed_hidden.view(seq_len, batch_size, hc_count, hidden_size)

    embedded = _unwrap_linear_output(e_proj(normed_emb))
    projected_hidden = _unwrap_linear_output(h_proj(hidden_streams))
    if gather_fn is not None:
        embedded = gather_fn(embedded)
        projected_hidden = gather_fn(projected_hidden)

    embedded = embedded.unsqueeze(2).expand(seq_len, batch_size, hc_count, hidden_size)
    fused = (embedded + projected_hidden).reshape(seq_len, batch_size, hc_count * hidden_size)
    if scatter_fn is not None:
        fused = scatter_fn(fused)
    return fused


class Qwen38NextMTPLayer(MultiTokenPredictionLayer):
    """Megatron MTP layer matching Qwen3.8-Next's multi-stream HC fusion and contraction."""

    def __init__(
        self,
        config,
        submodules: MultiTokenPredictionLayerSubmodules,
        layer_number: int = 1,
        **kwargs,
    ):
        super().__init__(config, submodules, layer_number=layer_number, **kwargs)
        hc_count = getattr(
            config, "num_residual_streams", None
        ) or getattr(  # config-access-exempt: Megatron TransformerConfig exposes residual stream count under different names across versions
            config, "mhc_num_residual_streams", 4
        )  # config-access-exempt: fallback for Megatron configs that set mhc_num_residual_streams
        self._hc_count = int(hc_count)

        # Qwen3.8-Next pre_fc_norm_hidden normalizes across the full hc_count * H vector.
        if self._hc_count > 1:
            self.hnorm = submodules.hnorm(
                config=self.config,
                hidden_size=self._hc_count * self.config.hidden_size,
                eps=self.config.layernorm_epsilon,
            )

        # Contract multi-stream MTP output via hyper_connection_mixer (no final_layernorm).
        self.hc_head_contraction = Qwen38NextHCHeadContraction(self.config, hc_count=self._hc_count)
        self.final_layernorm = IdentityOp()

        # Drop unused Megatron mHC head parameters if created by the base class.
        for attr in ("hc_head_fn", "hc_head_base", "hc_head_scale"):
            if hasattr(
                self, attr
            ):  # config-access-exempt: Megatron mHC MTP base class optionally creates head contraction attrs
                delattr(self, attr)

    def _concat_embeddings(self, hidden_states: Tensor, decoder_input: Tensor) -> Tensor:
        if self._hc_count <= 1:
            decoder_input = self.enorm(decoder_input)
            decoder_input = make_viewless_tensor(inp=decoder_input, requires_grad=True, keep_graph=True)
            return super()._concat_embeddings(hidden_states, decoder_input)

        def _enorm_viewless(x: Tensor) -> Tensor:
            return make_viewless_tensor(inp=self.enorm(x), requires_grad=True, keep_graph=True)

        def _hnorm_viewless(x: Tensor) -> Tensor:
            return make_viewless_tensor(inp=self.hnorm(x), requires_grad=True, keep_graph=True)

        def _tp_gather(x: Tensor) -> Tensor:
            return gather_from_tensor_model_parallel_region(x, group=self.tp_group)

        scatter_fn = (
            (lambda x: scatter_to_sequence_parallel_region(x, group=self.tp_group)) if self.sequence_parallel else None
        )

        return fuse_qwen3_8_next_mtp_embeddings(
            hidden_states,
            decoder_input,
            enorm=_enorm_viewless,
            hnorm=_hnorm_viewless,
            e_proj=self.e_proj,
            h_proj=self.h_proj,
            hc_count=self._hc_count,
            hidden_size=self.config.hidden_size,
            gather_fn=_tp_gather,
            scatter_fn=scatter_fn,
        )

    def _postprocess(self, hidden_states: Tensor) -> Tensor:
        """Contract ``[s, b, hc_count * H] -> [s, b, H]`` with no extra final_layernorm."""
        out = self.hc_head_contraction(hidden_states)
        return make_viewless_tensor(inp=out, requires_grad=True, keep_graph=True)


def get_qwen3_8_next_mtp_block_spec(config, transformer_layer_spec=None, *, vp_stage=None):
    """Build a Megatron ``MultiTokenPredictionBlockSubmodules`` spec for Qwen3.8-Next.

    Uses a single QSA + MoE + multi-stream HC layer (no PLE, no block layernorms) and disables
    Rollout Routing Replay (R3) while building the MTP spec so R3 stays scoped to main decoder
    layers.
    """
    _ = transformer_layer_spec

    # Ensure Megatron's MultiTokenPredictionLayer sees mhc_num_residual_streams.
    if (
        getattr(
            config, "mhc_num_residual_streams", None
        )  # config-access-exempt: Megatron configs expose mhc_num_residual_streams only when mHC is configured
        is None
    ):
        config.mhc_num_residual_streams = config.num_residual_streams

    prev_r3 = routing_replay_manager.enabled
    routing_replay_manager.enabled = False
    try:
        tmp_cfg = copy.copy(config)
        tmp_cfg.num_layers = 1
        num_moe_experts = getattr(
            config, "num_moe_experts", None
        )  # config-access-exempt: dense configs may omit num_moe_experts
        tmp_cfg.moe_layer_freq = [1] if num_moe_experts else [0]
        base_block = get_gpt_decoder_block_spec(tmp_cfg, use_transformer_engine=True)
        qsa_layer_spec = copy.deepcopy(base_block.layer_specs[0])

        qsa_layer_spec.submodules.self_attention_hyper_connection = ModuleSpec(module=Qwen38NextHyperConnection)
        qsa_layer_spec.submodules.mlp_hyper_connection = ModuleSpec(module=Qwen38NextHyperConnection)
        qsa_layer_spec.submodules.self_attention = ModuleSpec(
            module=Qwen38NextAttention,
            params=dict(qsa_layer_spec.submodules.self_attention.params or {}),
            submodules=qsa_layer_spec.submodules.self_attention.submodules,
        )
        _strip_block_layernorms(qsa_layer_spec)

        mtp_kwargs = {"use_transformer_engine": True}
        if vp_stage is not None:
            mtp_kwargs["vp_stage"] = vp_stage
        mtp_block_spec = get_gpt_mtp_block_spec(config, qsa_layer_spec, **mtp_kwargs)

        for layer_spec in mtp_block_spec.layer_specs:
            layer_spec.module = Qwen38NextMTPLayer
            layer_spec.submodules.mtp_model_layer = copy.deepcopy(qsa_layer_spec)
            layer_spec.submodules.enorm = TENorm
            layer_spec.submodules.hnorm = TENorm
            layer_spec.submodules.e_proj = TEColumnParallelLinear
            layer_spec.submodules.h_proj = TEColumnParallelLinear
            layer_spec.submodules.eh_proj = None
        return mtp_block_spec
    finally:
        routing_replay_manager.enabled = prev_r3


def _call_roll_tensor(x: Tensor, *, dims: int, cp_group, packed_seq_params=None) -> Tensor:
    """Invoke Megatron ``roll_tensor`` across API versions (list vs single-tensor signature)."""
    from megatron.core.transformer.multi_token_prediction import roll_tensor

    params = list(inspect.signature(roll_tensor).parameters)
    if params and params[0] == "tensors":
        return roll_tensor([x], shifts=-1, dims=dims, cp_group=cp_group, packed_seq_params=packed_seq_params)[0]
    out, _ = roll_tensor(x, shifts=-1, dims=dims, cp_group=cp_group, packed_seq_params=packed_seq_params)
    return out


def _roll_seq_dim0(
    x: Tensor,
    packed_seq_params=None,
    *,
    cp_group=None,
    sequence_parallel: bool = False,
    tp_group=None,
) -> Tensor:
    """Shift sequence tokens left by 1 along dim 0, respecting CP and packed-sequence boundaries."""
    cp_size = cp_group.size() if cp_group is not None else 1
    if cp_size > 1:
        sp_group = tp_group if (sequence_parallel and tp_group is not None and tp_group.size() > 1) else None
        if sp_group is not None:
            from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

            x = gather_from_sequence_parallel_region(x, group=sp_group)
        # Megatron's packed-sequence roll_tensor expects sequence on the last dim (dims=-1):
        # move dim 0 -> -1, roll across CP ranks, then move back.
        x_last = x.movedim(0, -1).contiguous()
        rolled_last = _call_roll_tensor(x_last, dims=-1, cp_group=cp_group, packed_seq_params=packed_seq_params)
        rolled = rolled_last.movedim(-1, 0).contiguous()
        if sp_group is not None:
            rolled = rolled.chunk(sp_group.size(), dim=0)[sp_group.rank()].contiguous()
        return rolled

    rolled = torch.roll(x, shifts=-1, dims=0)
    cu = (
        getattr(packed_seq_params, "cu_seqlens_q", None) if packed_seq_params is not None else None
    )  # config-access-exempt: packed_seq_params implementations may omit cu_seqlens_q
    if cu is not None:
        ends = cu[1:].long() - 1
        valid = ends[(ends >= 0) & (ends < rolled.shape[0])]
        if valid.numel() > 0:
            rolled = rolled.clone()
            rolled[valid] = 0
    else:
        rolled = rolled.clone()
        rolled[-1] = 0
    return rolled


def _roll_last_dim(x: Tensor, cp_group=None, packed_seq_params=None) -> Tensor:
    """Shift labels/masks left by 1 along the last dim, respecting CP and packed boundaries."""
    cp_size = cp_group.size() if cp_group is not None else 1
    if cp_size > 1:
        return _call_roll_tensor(x, dims=-1, cp_group=cp_group, packed_seq_params=packed_seq_params)

    rolled = torch.roll(x, shifts=-1, dims=-1)
    cu = (
        getattr(packed_seq_params, "cu_seqlens_q", None) if packed_seq_params is not None else None
    )  # config-access-exempt: packed_seq_params implementations may omit cu_seqlens_q
    if cu is not None:
        ends = cu[1:].long() - 1
        valid = ends[(ends >= 0) & (ends < rolled.shape[-1])]
        if valid.numel() > 0:
            rolled = rolled.clone()
            rolled[..., valid] = 0
    else:
        rolled = rolled.clone()
        rolled[..., -1] = 0
    return rolled


def _chunk_cross_entropy_sum(h_chunk: Tensor, weight: Tensor, lbl_chunk: Tensor, mask_chunk: Tensor) -> Tensor:
    """Compute masked cross-entropy sum for one sequence chunk ``[c, b, H]``."""
    logits = F.linear(h_chunk, weight)  # [c, b, V]
    logits_flat = logits.transpose(0, 1).reshape(-1, logits.shape[-1])
    lbl_flat = lbl_chunk.reshape(-1).long()
    mask_flat = mask_chunk.reshape(-1)
    per_tok = F.cross_entropy(logits_flat.float(), lbl_flat, reduction="none")
    return (per_tok * mask_flat).sum()


def compute_chunked_mtp_ce_loss(
    head_hidden: Tensor,
    output_weight: Tensor,
    mtp_labels: Tensor,
    layer_mask: Tensor,
    *,
    chunk_size: int = DEFAULT_MTP_CE_CHUNK_SIZE,
    use_checkpoint: bool = True,
) -> tuple[Tensor, Tensor]:
    """Compute masked MTP cross-entropy in sequence chunks without full-sequence logits.

    Args:
        head_hidden: ``[seq_len, batch, hidden_size]`` MTP head hidden states.
        output_weight: ``[vocab_size, hidden_size]`` LM head weight.
        mtp_labels: ``[batch, seq_len]`` target token IDs.
        layer_mask: ``[batch, seq_len]`` float loss mask.
        chunk_size: Number of sequence positions per CE chunk.
        use_checkpoint: Recompute chunk logits during backward via ``torch.utils.checkpoint``.

    Returns:
        ``(mean_loss, total_loss)`` where ``mean_loss = total_loss / layer_mask.sum().clamp_min(1.0)``.
    """
    seq_len = head_hidden.shape[0]
    denom = layer_mask.sum().clamp_min(1.0)
    # Keep autograd graph connected to head_hidden even if a microbatch has an all-zero mask.
    total_loss = head_hidden.sum().float() * 0.0
    grad_enabled = torch.is_grad_enabled()

    for s0 in range(0, seq_len, chunk_size):
        s1 = min(s0 + chunk_size, seq_len)
        m_chunk = layer_mask[:, s0:s1]
        if not bool(torch.any(m_chunk > 0).item()):
            continue
        if grad_enabled and use_checkpoint:
            chunk_loss = torch_checkpoint(
                _chunk_cross_entropy_sum,
                head_hidden[s0:s1],
                output_weight,
                mtp_labels[:, s0:s1],
                m_chunk,
                use_reentrant=False,
            )
        else:
            chunk_loss = _chunk_cross_entropy_sum(head_hidden[s0:s1], output_weight, mtp_labels[:, s0:s1], m_chunk)
        total_loss = total_loss + chunk_loss

    return total_loss / denom, total_loss


def _record_mtp_loss(
    tracker_cls,
    *,
    mean_loss: Tensor,
    loss_sum: Tensor,
    layer_mask: Tensor,
    denom: Tensor,
    depth: int,
    num_layers: int,
    metric_avg_group,
) -> None:
    """Invoke ``MTPLossLoggingHelper`` across Megatron-Core versions with differing signatures."""
    save_fn = getattr(
        tracker_cls, "save_loss_to_tracker", None
    ) or getattr(  # config-access-exempt: Megatron MTPLossLoggingHelper renamed save_loss_to_tracker across versions
        tracker_cls, "save_metrics_to_tracker", None
    )  # config-access-exempt: Megatron MTPLossLoggingHelper fallback method name
    if save_fn is None:
        return
    sig_params = inspect.signature(save_fn).parameters
    kwargs = {}
    if "loss" in sig_params:
        kwargs["loss"] = mean_loss.detach()
    if "loss_sum" in sig_params:
        kwargs["loss_sum"] = loss_sum.detach()
    if "num_tokens" in sig_params:
        kwargs["num_tokens"] = layer_mask.sum().detach()
    if "mtp_loss" in sig_params:
        kwargs["mtp_loss"] = mean_loss.detach()
    if "correct" in sig_params:
        kwargs["correct"] = mean_loss.new_zeros(())
    if "total" in sig_params:
        kwargs["total"] = denom.detach()
    if "layer_number" in sig_params:
        kwargs["layer_number"] = depth
    if "num_layers" in sig_params:
        kwargs["num_layers"] = num_layers
    if "avg_group" in sig_params:
        kwargs["avg_group"] = metric_avg_group
    save_fn(**kwargs)


def _install_chunked_mtp_loss(chunk_size: int = DEFAULT_MTP_CE_CHUNK_SIZE) -> None:
    """Enable sequence-chunked MTP cross-entropy for Qwen3.8-Next models.

    At 65,536 tokens x 248,320 vocab (TP=1), materializing full-sequence MTP logits allocates
    a 32.5 GiB ``[65536, 1, 248320]`` tensor. Chunking along the sequence dimension with
    activation checkpointing keeps extra VRAM near ~2-3 GiB with matching loss and gradients.
    """
    import megatron.core.models.gpt.gpt_model as gpt_model_mod
    import megatron.core.transformer.multi_token_prediction as mtp_mod

    if getattr(
        mtp_mod, "_qwen3_8_next_chunked_mtp_installed", False
    ):  # config-access-exempt: idempotency guard on megatron module
        return

    orig_process = mtp_mod.process_mtp_loss

    def _chunked_process_mtp_loss(
        hidden_states,
        labels,
        loss_mask,
        output_layer,
        output_weight,
        is_training,
        compute_language_model_loss,
        config,
        cp_group,
        tp_group,
        packed_seq_params=None,
        scale_logits_fn=None,
        input_ids=None,
        mtp_input_mask=None,
        metric_avg_group=None,
        **extra_kwargs,
    ):
        is_qwen3_8_next = (
            getattr(
                config, "qwen3_8_next_hc_lowrank", None
            )  # config-access-exempt: scope chunked MTP loss to Qwen3.8-Next configs
            is not None
        )
        if is_qwen3_8_next and not torch.is_grad_enabled():
            return hidden_states

        tp_size = tp_group.size() if tp_group is not None else 1
        if (
            not is_qwen3_8_next
            or tp_size > 1
            or getattr(
                config, "mtp_kl_loss_weight", 0.0
            )  # config-access-exempt: optional Megatron MTP KD config field
            > 0.0
            or scale_logits_fn is not None
            or (labels is None and input_ids is None)
        ):
            return orig_process(
                hidden_states=hidden_states,
                labels=labels,
                loss_mask=loss_mask,
                output_layer=output_layer,
                output_weight=output_weight,
                is_training=is_training,
                compute_language_model_loss=compute_language_model_loss,
                config=config,
                cp_group=cp_group,
                tp_group=tp_group,
                packed_seq_params=packed_seq_params,
                scale_logits_fn=scale_logits_fn,
                input_ids=input_ids,
                mtp_input_mask=mtp_input_mask,
                metric_avg_group=metric_avg_group,
                **extra_kwargs,
            )

        from megatron.core.transformer.multi_token_prediction import MTPLossAutoScaler, MTPLossLoggingHelper

        n_chunks = 1 + config.mtp_num_layers
        hidden_states_list = list(torch.chunk(hidden_states, n_chunks, dim=0))
        main_hidden = hidden_states_list[0]

        derived_labels_from_input_ids = labels is None
        mtp_labels = (
            _roll_last_dim(input_ids, cp_group, packed_seq_params) if derived_labels_from_input_ids else labels
        )
        if mtp_labels.ndim == 1:
            mtp_labels = mtp_labels.unsqueeze(0)

        if loss_mask is None:
            loss_mask = torch.ones_like(mtp_labels, dtype=torch.float32)
        else:
            loss_mask = loss_mask.float()
            if loss_mask.ndim == 1:
                loss_mask = loss_mask.unsqueeze(0)
        if derived_labels_from_input_ids:
            # Mirror Megatron multi_token_prediction.py: input_loss_masks is aligned with input_ids,
            # so roll loss_mask in lockstep when labels are derived from input_ids.
            loss_mask = _roll_last_dim(loss_mask, cp_group, packed_seq_params)

        cp_size = cp_group.size() if cp_group is not None else 1
        calculate_per_token_loss = bool(
            getattr(config, "calculate_per_token_loss", False)  # config-access-exempt: optional Megatron loss flag
        )
        original_num_tokens = loss_mask.sum() if calculate_per_token_loss else None
        if original_num_tokens is not None and cp_size > 1:
            original_num_tokens = original_num_tokens.detach().clone()
            torch.distributed.all_reduce(original_num_tokens, op=torch.distributed.ReduceOp.SUM, group=cp_group)

        weight = output_weight if output_weight is not None else output_layer.weight
        if getattr(config, "mtp_detach_heads", False):  # config-access-exempt: optional Megatron MTP detach flag
            weight = weight.detach()
        ce_weight = float(
            getattr(config, "mtp_ce_loss_weight", 1.0)  # config-access-exempt: optional Megatron MTP CE weight
        )
        scale_factor = (
            float(
                getattr(
                    config, "mtp_loss_scaling_factor", 0.1
                )  # config-access-exempt: optional Megatron MTP scaling factor
            )
            / config.mtp_num_layers
        )

        cur_mtp_input_mask = mtp_input_mask
        for depth in range(config.mtp_num_layers):
            mtp_labels = _roll_last_dim(mtp_labels, cp_group, packed_seq_params)
            loss_mask = _roll_last_dim(loss_mask, cp_group, packed_seq_params)
            layer_mask = loss_mask
            if cur_mtp_input_mask is not None:
                m_in = cur_mtp_input_mask.float()
                if m_in.ndim == 1:
                    m_in = m_in.unsqueeze(0)
                cur_mtp_input_mask = _roll_last_dim(m_in, cp_group, packed_seq_params)
                layer_mask = layer_mask * (cur_mtp_input_mask > 0.5).float()

            head_h = hidden_states_list[depth + 1]
            local_tokens = layer_mask.sum()
            if cp_size > 1:
                global_tokens = local_tokens.detach().clone()
                torch.distributed.all_reduce(global_tokens, op=torch.distributed.ReduceOp.SUM, group=cp_group)
                denom = global_tokens.clamp_min(1.0)
                cp_scale = float(cp_size)
            else:
                denom = local_tokens.clamp_min(1.0)
                cp_scale = 1.0

            _, raw_total_loss = compute_chunked_mtp_ce_loss(
                head_h,
                weight,
                mtp_labels,
                layer_mask,
                chunk_size=chunk_size,
                use_checkpoint=True,
            )
            weighted_total_loss = ce_weight * raw_total_loss
            mean_loss = (weighted_total_loss * cp_scale) / denom
            _record_mtp_loss(
                MTPLossLoggingHelper,
                mean_loss=mean_loss,
                loss_sum=weighted_total_loss,
                layer_mask=layer_mask,
                denom=denom,
                depth=depth,
                num_layers=config.mtp_num_layers,
                metric_avg_group=metric_avg_group,
            )
            if torch.is_grad_enabled():
                if calculate_per_token_loss and original_num_tokens is not None:
                    # Match Megatron's per-token loss convention: finalize_model_grads sums across
                    # DP*CP and divides by total original tokens, so pass the local token-sum loss
                    # rescaled by the CP-global orig/rolled token ratio (no cp_scale factor).
                    scaled_mtp = weighted_total_loss * (original_num_tokens / denom) * scale_factor
                    main_hidden = MTPLossAutoScaler.apply(main_hidden, scaled_mtp)
                else:
                    main_hidden = MTPLossAutoScaler.apply(main_hidden, mean_loss * scale_factor)

        return main_hidden

    mtp_mod.process_mtp_loss = _chunked_process_mtp_loss
    gpt_model_mod.process_mtp_loss = _chunked_process_mtp_loss
    mtp_mod._qwen3_8_next_chunked_mtp_installed = True


def install_qwen3_8_next_mtp_hooks(
    model,
    *,
    chunk_size: int = DEFAULT_MTP_CE_CHUNK_SIZE,
    recompute: bool = False,
) -> None:
    """Wire pre-contraction multi-stream HC states and decoder inputs into ``model.mtp``.

    Captures the 4-stream HC decoder output right before ``decoder.hc_head_contraction`` and
    the merged VLM/text ``decoder_input`` entering ``decoder``, runs the Qwen3.8-Next MTP
    layer(s) with packed-sequence-safe rolling, and installs chunked MTP cross-entropy when
    ``chunk_size > 0``.
    """
    if (
        getattr(model, "mtp", None) is None
    ):  # config-access-exempt: GPTModel creates .mtp only on stages hosting MTP layers
        return

    chunked_installed = chunk_size > 0
    if chunked_installed:
        _install_chunked_mtp_loss(chunk_size=chunk_size)

    state: dict[str, Tensor | None] = {"hc_multistream": None, "decoder_input": None}

    decoder = getattr(model, "decoder", None)  # config-access-exempt: GPTModel exposes decoder on transformer stages
    hc_contract = (
        getattr(decoder, "hc_head_contraction", None) if decoder is not None else None
    )  # config-access-exempt: only HC decoders expose hc_head_contraction
    if hc_contract is not None:

        def _capture_hc(_mod, hook_args):
            if hook_args and isinstance(hook_args[0], Tensor):
                state["hc_multistream"] = hook_args[0]

        hc_contract.register_forward_pre_hook(_capture_hc)

    if decoder is not None:

        def _capture_dec_in(_mod, hook_args, hook_kwargs):
            x = (
                hook_kwargs.get("hidden_states")
                if "hidden_states" in hook_kwargs
                else (hook_args[0] if hook_args else None)
            )
            if isinstance(x, Tensor):
                state["decoder_input"] = x

        decoder.register_forward_pre_hook(_capture_dec_in, with_kwargs=True)

    def _wrapped_mtp_forward(
        input_ids=None,
        position_ids=None,
        hidden_states=None,
        attention_mask=None,
        padding_mask=None,
        context=None,
        context_mask=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        attention_bias=None,
        inference_params=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        extra_block_kwargs=None,
        embedding=None,
        **extra,
    ):
        _ = extra_block_kwargs, extra
        hc_state = state["hc_multistream"]
        dec_in = state["decoder_input"]
        state["hc_multistream"] = None
        state["decoder_input"] = None

        if chunked_installed and not torch.is_grad_enabled():
            return hidden_states

        cfg = model.config
        h_in = hc_state if hc_state is not None else hidden_states
        detach_heads = getattr(
            cfg, "mtp_detach_heads", False
        )  # config-access-exempt: optional Megatron MTP detach flag
        if detach_heads:
            h_in = h_in.detach()
        if dec_in is None:
            dec_in = embedding(input_ids=input_ids, position_ids=position_ids)
        if detach_heads:
            dec_in = dec_in.detach()

        hidden_states_list = [hidden_states]
        cur_h = h_in
        cur_dec = dec_in
        use_recompute = recompute and model.training and torch.is_grad_enabled()
        repeated = getattr(
            model.mtp, "mtp_use_repeated_layer", False
        )  # config-access-exempt: optional Megatron repeated MTP layer flag

        cp_group = getattr(
            model.mtp, "cp_group", None
        )  # config-access-exempt: Megatron MTP block optionally stores cp_group
        sequence_parallel = bool(
            getattr(cfg, "sequence_parallel", False)  # config-access-exempt: optional Megatron SP flag
        )
        tp_group = None
        if cp_group is None or sequence_parallel:
            try:
                from megatron.core import parallel_state as mpu

                if mpu.is_initialized():
                    if cp_group is None:
                        cp_group = mpu.get_context_parallel_group()
                    if sequence_parallel:
                        tp_group = mpu.get_tensor_model_parallel_group()
            except Exception:
                pass

        for iteration in range(cfg.mtp_num_layers):
            layer_idx = 0 if repeated else iteration
            layer = model.mtp.layers[layer_idx]
            cur_dec = _roll_seq_dim0(
                cur_dec,
                packed_seq_params,
                cp_group=cp_group,
                sequence_parallel=sequence_parallel,
                tp_group=tp_group,
            )

            def _run_layer(h_arg, d_arg, _layer=layer):
                return _layer._proj_and_transformer_layer(
                    hidden_states=h_arg,
                    decoder_input=d_arg,
                    attention_mask=attention_mask,
                    padding_mask=padding_mask,
                    context=context,
                    context_mask=context_mask,
                    rotary_pos_emb=rotary_pos_emb,
                    rotary_pos_cos=rotary_pos_cos,
                    rotary_pos_sin=rotary_pos_sin,
                    attention_bias=attention_bias,
                    inference_params=inference_params,
                    packed_seq_params=packed_seq_params,
                    sequence_len_offset=sequence_len_offset,
                )

            if use_recompute:
                # Megatron's reentrant CheckpointFunction is a torch.autograd.Function: when ALL
                # tensor inputs have requires_grad=False (as under mtp_detach_heads), PyTorch
                # omits grad_fn on the output so CheckpointFunction.backward never runs. That
                # silently zeroes gradients on MTP layer weights and leaves recompute caches
                # unpopped. Marking a fresh detached leaf requires_grad=True preserves detachment
                # from the main decoder graph while ensuring CheckpointFunction.backward runs.
                if not cur_h.requires_grad and not cur_dec.requires_grad:
                    cur_h = cur_h.detach().requires_grad_(True)
                cur_h = tensor_parallel.checkpoint(_run_layer, False, cur_h, cur_dec)
            else:
                cur_h = _run_layer(cur_h, cur_dec)

            head_h = layer._postprocess(cur_h) if cur_h.shape[-1] != cfg.hidden_size else cur_h
            hidden_states_list.append(head_h)

        return torch.cat(hidden_states_list, dim=0)

    model.mtp.forward = _wrapped_mtp_forward
