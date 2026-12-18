"""Decode packed expert weights without importing a training backend."""

import torch

_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def dequantize_nvfp4(packed, scales, amax, denominator) -> torch.Tensor:
    """W = e2m1 * block_scale * amax / outer_scale_denominator, for one expert."""
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2).long()
    values = torch.tensor(_E2M1_VALUES, device=packed.device)[codes]
    values = values.view(*scales.shape, 16) * scales.float().unsqueeze(-1)
    return (values.flatten(-2) * (amax.float() / denominator.float())).to(torch.bfloat16)


def dequantize_mxfp8(weight, scales) -> torch.Tensor:
    """W = fp8 * 2 ** (ue8m0 - 127) per block of 32 along the input dimension."""
    exponent = torch.exp2(scales.to(torch.int32).float() - 127)
    return (weight.float().view(*scales.shape, 32) * exponent.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
