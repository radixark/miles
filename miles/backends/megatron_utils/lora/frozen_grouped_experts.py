"""CUDA-only grouped experts for the Qwen4 chess workload with frozen expert weights."""

from types import MethodType

import torch
import triton
import triton.language as tl
from megatron.core.transformer.moe.experts import TEGroupedMLP


@triton.jit
def _weighted_swiglu_forward(gate_up, probs, output, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    gate = tl.load(gate_up + row * 2 * width + col, col < width, other=0).to(tl.float32)
    up = tl.load(gate_up + row * 2 * width + width + col, col < width, other=0).to(tl.float32)
    prob = tl.load(probs + row).to(tl.float32)
    result = (gate * tl.sigmoid(gate)) * up * prob
    tl.store(output + row * width + col, result, col < width)


@triton.jit
def _weighted_swiglu_backward(gate_up, probs, grad_output, grad_gate_up, grad_probs, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    gate = tl.load(gate_up + row * 2 * width + col, col < width, other=0).to(tl.float32)
    up = tl.load(gate_up + row * 2 * width + width + col, col < width, other=0).to(tl.float32)
    grad = tl.load(grad_output + row * width + col, col < width, other=0).to(tl.float32)
    prob = tl.load(probs + row).to(tl.float32)
    sigmoid = tl.sigmoid(gate)
    silu = gate * sigmoid
    tl.store(grad_gate_up + row * 2 * width + col, grad * up * prob * (sigmoid + silu * (1 - sigmoid)), col < width)
    tl.store(grad_gate_up + row * 2 * width + width + col, grad * silu * prob, col < width)
    tl.store(grad_probs + row, tl.sum(tl.where(col < width, grad * silu * up, 0), 0))


class _WeightedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        width = gate_up.shape[-1] // 2
        output = torch.empty((gate_up.shape[0], width), device=gate_up.device, dtype=gate_up.dtype)
        _weighted_swiglu_forward[(gate_up.shape[0],)](gate_up, probs, output, width, triton.next_power_of_2(width))
        ctx.save_for_backward(gate_up, probs)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        gate_up, probs = ctx.saved_tensors
        width = gate_up.shape[-1] // 2
        grad_gate_up = torch.empty_like(gate_up)
        grad_probs = torch.empty_like(probs)
        _weighted_swiglu_backward[(gate_up.shape[0],)](
            gate_up,
            probs,
            grad_output.contiguous(),
            grad_gate_up,
            grad_probs,
            width,
            triton.next_power_of_2(width),
        )
        return grad_gate_up, grad_probs


class _FrozenGroupedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(weight, offsets)
        return torch._grouped_mm(hidden.contiguous(), weight.transpose(1, 2), offs=offsets)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        weight, offsets = ctx.saved_tensors
        grad_hidden = torch._grouped_mm(grad_output.contiguous(), weight, offs=offsets)
        return grad_hidden, None, None


def _frozen_weight(linear: torch.nn.Module, cache_name: str, owner: TEGroupedMLP) -> torch.Tensor:
    cached = getattr(owner, cache_name, None)
    if cached is None:
        weight = getattr(linear, "weight", None)
        if weight is None:
            weight = torch.stack([getattr(linear, f"weight{i}") for i in range(linear.num_gemms)])
        assert weight.ndim == 3 and not weight.requires_grad
        setattr(owner, cache_name, weight)
        return weight
    return cached


def _grouped_forward(self: TEGroupedMLP, hidden: torch.Tensor, counts: torch.Tensor, probs: torch.Tensor) -> tuple[torch.Tensor, None]:
    offsets = counts.cumsum(0).to(torch.int32)
    fc1 = _frozen_weight(self.linear_fc1, "_chess_fc1_weight", self)
    fc2 = _frozen_weight(self.linear_fc2, "_chess_fc2_weight", self)
    gate_up = _FrozenGroupedMM.apply(hidden, fc1, offsets)
    activated = _WeightedSwiGLU.apply(gate_up, probs.reshape(-1).contiguous())
    output = _FrozenGroupedMM.apply(activated, fc2, offsets)
    return output, None


def install_frozen_grouped_experts(model_chunks: list[torch.nn.Module]) -> None:
    """Install the Searchless grouped-MM path only on frozen, bias-free Qwen4 experts."""
    count = 0
    for chunk in model_chunks:
        for module in chunk.modules():
            if not isinstance(module, TEGroupedMLP):
                continue
            assert not module.linear_fc1.use_bias and not module.linear_fc2.use_bias
            assert module.config.expert_tensor_parallel_size == 1
            assert not module.config.fp8 and not module.config.fp4
            module.forward = MethodType(_grouped_forward, module)
            count += 1
    assert count, "Qwen4 chess grouped experts found no TEGroupedMLP layers"
