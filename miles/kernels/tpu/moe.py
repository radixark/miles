"""True on-policy MoE on TPU. TorchTitan owns routing, dispatch metadata and the backward."""

import functools

import torch


def _bind_engine_value(module, engine_forward) -> None:
    training_forward = module.forward

    def forward(*args, **kwargs):
        with torch.no_grad():
            value = engine_forward(module, *args, **kwargs)
        if not torch.is_grad_enabled():
            return value
        training = training_forward(*args, **kwargs)
        return value + (training - training.detach()).to(value.dtype)

    module.forward = forward


def _stable_topk(scores, expert_bias_E=None, *, top_k, **kwargs):
    # TorchTitan flattens the ids with view. Keep the engine's slot order, including ties.
    ids = torch.sort(scores, dim=-1, descending=True, stable=True).indices
    return ids[:, :top_k].contiguous()


def bind_moe(moe, *, matmul, moe_experts, shared_forward) -> None:
    """Bind before compilation, only for true on-policy. Keep the native MoE.forward in both modes.

    Use the serving logits for the differentiable softmax. One router decision then feeds both the
    fused forward and the grouped matmuls that carry gradients, even at a BF16 tie on the top-k boundary.
    """
    router = moe.router
    if moe.expert_bias_E is not None or router.gate.bias is not None:
        raise ValueError("true on-policy MoE requires an unbiased router")
    if router.route_norm_epsilon != 1e-20:
        raise ValueError("true on-policy MoE requires the engine's route normalization epsilon of 1e-20")

    def gate_forward(gate, x):
        return matmul(x, gate.weight).float()

    def routed_forward(experts, x, scores, ids, counts, *, padding_mask_T=None):
        # All tokens, including padding, are dispatched. Counts and mask belong to the trainer.
        return moe_experts(
            x,
            experts.w13.weight.flatten(1, 2).transpose(1, 2),  # [E, 2, F, D] -> [E, D, 2F] (gate then up)
            experts.w2.weight.transpose(1, 2),  # [E, D, F] -> [E, F, D]
            scores.to(x.dtype),
            ids.to(torch.int32),
        )

    _bind_engine_value(router.gate, gate_forward)
    router._select_experts = functools.partial(_stable_topk, top_k=router.top_k)
    _bind_engine_value(moe.routed_experts, routed_forward)
    if moe.shared_experts is not None:
        _bind_engine_value(moe.shared_experts, shared_forward)


class _RestoreSlots(torch.autograd.Function):
    """Undo the routing permutation. Its backward is a gather because every slot occurs once."""

    @staticmethod
    def forward(ctx, rows, order):
        ctx.save_for_backward(order)
        return rows[torch.argsort(order)]

    @staticmethod
    def backward(ctx, grad):
        (order,) = ctx.saved_tensors
        return grad[order], None


def grouped_experts(x, ids, scores, gate_up, down, *, activation, output_dtype=None, interleaved=False):
    """Train packed experts with fixed token and top-k counts, including empty experts.

    The router chooses ids and scores [T, K]. Weights have HF layout [E, 2F, D] and [E, D, F].
    The caller supplies the gated activation and adds any shared path. Accumulate the mixture in FP32.
    """
    counts = torch.nn.functional.one_hot(ids.long(), num_classes=gate_up.shape[0]).sum((0, 1), dtype=torch.int32)
    offsets = counts.cumsum(0, dtype=torch.int32)
    order = torch.argsort(ids.flatten(), stable=True)
    rows = x[order // ids.shape[1]]
    # Split the projected rows rather than repacking an entire expert bank at each step.
    projected = torch._grouped_mm(rows, gate_up.mT, offs=offsets)
    gate, up = projected.unflatten(-1, (-1, 2)).unbind(-1) if interleaved else projected.chunk(2, -1)
    out = torch._grouped_mm(activation(gate, up), down.mT, offs=offsets)
    slots = _RestoreSlots.apply(out, order).view(*ids.shape, -1)
    return (slots.float() * scores.float().unsqueeze(-1)).sum(1).to(output_dtype or x.dtype)
