import os

import torch

FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
NVFP4_GROUP_SIZE = 16
TE_NVFP4_ROW_ALIGNMENT = 16


def nvfp4_weight_e4m3_max() -> int:
    if os.getenv("NVTE_NVFP4_4OVER6", "").strip().lower() in ("weights", "all") and os.getenv(
        "NVTE_NVFP4_4OVER6_E4M3_USE_256", "all"
    ).strip().lower() in ("weights", "all"):
        return 256
    return int(FP8_E4M3_MAX)


def nvfp4_global_encode_scale_te(
    global_amax: torch.Tensor,
    nvfp4_e4m3_max: int = int(FP8_E4M3_MAX),
) -> torch.Tensor:
    # Python scalar operands are passed to device kernels without allocating
    # and copying scalar tensors. Both supported numerators (1536 and 2688)
    # are exactly representable in FP32.
    global_encode_scale = torch.div(float(nvfp4_e4m3_max) * FP4_E2M1_MAX, global_amax.to(torch.float32)).clamp_max(
        torch.finfo(torch.float32).max
    )
    # A Python conditional on a CUDA scalar synchronizes once per expert
    # quantization during weight publication. Keep the TE zero-scale rule on
    # device for scalar and batched amax alike.
    return torch.where(global_encode_scale == 0.0, 1.0, global_encode_scale)


def nvfp4_global_decode_scale_te(
    global_amax: torch.Tensor,
    nvfp4_e4m3_max: int = int(FP8_E4M3_MAX),
) -> torch.Tensor:
    return torch.div(1.0, nvfp4_global_encode_scale_te(global_amax, nvfp4_e4m3_max))


def _nvfp4_4over6_enabled() -> bool:
    return os.getenv("NVTE_NVFP4_4OVER6", "").strip().lower() in ("weights", "all")


def _clear_negative_zero(qweight: torch.Tensor) -> torch.Tensor:
    # E2M1 has +0 (0x0) and -0 (0x8), and TE gives a value that rounds to zero that value's sign: a weight
    # near zero would flip between them with no change in value.
    low, high = qweight & 0x0F, qweight & 0xF0
    return torch.where(high == 0x80, 0, high) | torch.where(low == 0x08, 0, low)


# The midpoints between neighboring E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6.
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _te_quantizes_nvfp4_on(device: torch.device) -> bool:
    """Transformer Engine's NVFP4 cast kernels need Blackwell."""
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 10


def _quantize_1d_in_torch(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """TE's 1D recipe for devices it has no NVFP4 kernel for: packed E2M1 codes, E4M3 block scales, decode scale.
    The scale arithmetic keeps TE's order of operations, so the bytes are the ones its kernel writes."""
    if _nvfp4_4over6_enabled():
        raise NotImplementedError("NVTE_NVFP4_4OVER6 needs Transformer Engine's NVFP4 kernels, which need Blackwell.")
    fp32_max = torch.finfo(torch.float32).max
    blocks = weight.float().unflatten(1, (-1, NVFP4_GROUP_SIZE))
    block_amax = blocks.abs().amax(dim=-1, keepdim=True)
    global_encode = nvfp4_global_encode_scale_te(block_amax.amax())
    global_decode = torch.div(1.0, global_encode)
    block_scale = block_amax * (global_encode * torch.ones_like(global_encode).div(FP4_E2M1_MAX))
    block_scale = block_scale.clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    encode = torch.div(1.0, block_scale.float() * global_decode).clamp(max=fp32_max)
    scaled = (blocks * encode).clamp(-FP4_E2M1_MAX, FP4_E2M1_MAX).flatten(1)
    midpoints = torch.tensor(_E2M1_MIDPOINTS, device=weight.device)
    code = torch.bucketize(scaled.abs(), midpoints, out_int32=True)
    # bucketize puts a value on a midpoint below it; a tie goes to the even code
    code += torch.isin(scaled.abs(), midpoints) & (code % 2 == 1)
    code = (code + 8 * (scaled < 0)).to(torch.uint8)
    return code[:, 0::2] | (code[:, 1::2] << 4), block_scale.squeeze(-1), global_decode


def _pad_rows_for_te_quantizer(weight: torch.Tensor) -> torch.Tensor:
    pad_rows = (-weight.shape[0]) % TE_NVFP4_ROW_ALIGNMENT
    if pad_rows == 0:
        return weight
    padding = torch.zeros((pad_rows, weight.shape[1]), device=weight.device, dtype=weight.dtype)
    return torch.cat((weight, padding), dim=0)


def nvfp4_quantize_1d(
    weight: torch.Tensor,
    *,
    clear_negative_zero: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not _te_quantizes_nvfp4_on(weight.device):
        qweight, block_scale, global_decode = _quantize_1d_in_torch(weight)
        return _clear_negative_zero(qweight) if clear_negative_zero else qweight, block_scale, global_decode

    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

    weight = weight.contiguous()
    num_rows, num_cols = weight.shape
    nvfp4_e4m3_max = nvfp4_weight_e4m3_max()

    quantizer = NVFP4Quantizer(
        rowwise=True,
        columnwise=False,
        with_amax_reduction=False,
        with_rht=False,
        with_post_rht_amax=False,
        with_2d_quantization=False,
        stochastic_rounding=False,
        row_scaled_nvfp4=False,
        nvfp4_use_4over6=_nvfp4_4over6_enabled(),
        nvfp4_e4m3_max=nvfp4_e4m3_max,
        nvfp4_4over6_err_mode=os.getenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MAE").strip().upper(),
        with_random_sign_mask=False,
    )

    quantized = quantizer.quantize(_pad_rows_for_te_quantizer(weight))
    qweight = quantized._rowwise_data[:num_rows, : num_cols // 2]
    if clear_negative_zero:
        qweight = _clear_negative_zero(qweight)
    qweight = qweight.contiguous()
    block_scale = quantized._rowwise_scale_inv[:num_rows, : num_cols // NVFP4_GROUP_SIZE].contiguous()
    amax = quantized._amax_rowwise.reshape(-1)[0]
    return qweight, block_scale.view(torch.float8_e4m3fn), nvfp4_global_decode_scale_te(amax, nvfp4_e4m3_max)


def nvfp4_quantize_1d_pair(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    clear_negative_zero: bool = True,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    if first.dim() != 2 or second.dim() != 2:
        raise ValueError("nvfp4_quantize_1d_pair expects two 2D tensors.")
    if first.shape[1] != second.shape[1]:
        raise ValueError(
            f"NVFP4 paired quantization requires matching K dimensions, got {first.shape[1]} and {second.shape[1]}."
        )

    first_rows = first.shape[0]
    combined = _contiguous_pair_view(first, second)
    if combined is None:
        combined = torch.cat((first.contiguous(), second.contiguous()), dim=0)
    combined_qweight, combined_block_scale, global_scale = nvfp4_quantize_1d(
        combined, clear_negative_zero=clear_negative_zero
    )
    first_result = (
        combined_qweight[:first_rows].contiguous(),
        combined_block_scale[:first_rows].contiguous(),
        global_scale.clone(),
    )
    second_result = (
        combined_qweight[first_rows:].contiguous(),
        combined_block_scale[first_rows:].contiguous(),
        global_scale.clone(),
    )
    return first_result, second_result


def _contiguous_pair_view(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor | None:
    if not first.is_contiguous() or not second.is_contiguous():
        return None
    if first.device != second.device or first.dtype != second.dtype or first.stride() != second.stride():
        return None
    if first.untyped_storage().data_ptr() != second.untyped_storage().data_ptr():
        return None
    if first.storage_offset() + first.numel() != second.storage_offset():
        return None

    try:
        return first.as_strided(
            (first.shape[0] + second.shape[0], first.shape[1]),
            first.stride(),
            first.storage_offset(),
        )
    except RuntimeError:
        return None
