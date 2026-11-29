import torch
import torch.nn as nn
import torch.nn.functional as F

from miles.backends.megatron_utils.fp32_param_utils import mark_param_dtype


def _fp32_param(numel: int, config, fill: float) -> nn.Parameter:
    param = nn.Parameter(torch.full((numel,), fill, dtype=torch.float32))
    mark_param_dtype(param, torch.float32)
    # replicated over TP, so its grad is summed over the TP ranks' sequence-parallel token shards
    param.sequence_parallel = config.sequence_parallel
    return param


class ErgoRMSNorm(nn.Module):
    """RMSNorm in fp32 with an fp32 weight; the output stays fp32."""

    def __init__(self, config, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = _fp32_param(hidden_size, config, fill=1.0)
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(hidden_states.float(), self.weight.shape, self.weight, self.eps)


class ErgoCastRMSNorm(ErgoRMSNorm):
    """An ErgoRMSNorm whose consumer is a bf16 matmul or attention, which takes it rounded once."""

    def __init__(self, config, hidden_size: int, eps: float) -> None:
        super().__init__(config, hidden_size, eps)
        self.output_dtype = config.params_dtype

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return super().forward(hidden_states).to(self.output_dtype)


class ErgoResidualBlend(nn.Module):
    """h = sigmoid(s) * branch + sqrt(1 - sigmoid(s)^2) * h, a learned variance-preserving residual update."""

    def __init__(self, config) -> None:
        super().__init__()
        self.scale = _fp32_param(config.hidden_size, config, fill=0.0)

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        scale = self.scale
        # for s >= 1 the checkpoint's sigmoid(s) * sqrt(2e^-s + e^-2s) form avoids the cancellation; each form is
        # evaluated on its own side of 1 so the one torch.where discards keeps a finite gradient
        low, high = scale.clamp(max=1.0), scale.clamp(min=1.0)
        sigmoid_low, sigmoid_high = torch.sigmoid(low), torch.sigmoid(high)
        residual_coefficient = torch.where(
            scale < 1.0,
            torch.sqrt(1.0 - sigmoid_low * sigmoid_low),
            sigmoid_high * torch.sqrt(2.0 * torch.exp(-high) + torch.exp(-2.0 * high)),
        )
        return torch.sigmoid(scale) * branch + residual_coefficient * residual


class ErgoExpertOutputNorm(nn.Module):
    """One RMSNorm weight per routed expert, applied to that expert's output rows before its routing weight."""

    def __init__(self, config) -> None:
        super().__init__()
        self.num_experts = config.num_moe_experts
        self.eps = config.layernorm_epsilon
        # flat, so Megatron's 1-D no-weight-decay rule covers it like every other norm weight
        self.weight = _fp32_param(config.num_moe_experts * config.hidden_size, config, fill=1.0)

    def forward(
        self, expert_output: torch.Tensor, tokens_per_expert: list[int], local_expert_indices: list[int]
    ) -> torch.Tensor:
        weights = self.weight.view(self.num_experts, -1)[local_expert_indices]
        normed = [
            F.rms_norm(rows.float(), weight.shape, weight, self.eps).to(rows.dtype)
            for rows, weight in zip(expert_output.split(tokens_per_expert), weights, strict=True)
        ]
        # rounded per expert as the rollout engine does, then fp32 so the routed sum and the shared add stay fp32
        return torch.cat(normed).float()
