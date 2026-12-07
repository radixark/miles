import os
from collections import defaultdict
from collections.abc import Sequence

import torch

FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
NVFP4_GROUP_SIZE = 16
TE_NVFP4_ROW_ALIGNMENT = 16
TE_NVFP4_SPLIT_ROW_ALIGNMENT = 64
TE_NVFP4_MAX_SPLITS = 64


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


def _pad_rows_for_te_quantizer(weight: torch.Tensor, alignment: int = TE_NVFP4_ROW_ALIGNMENT) -> torch.Tensor:
    pad_rows = (-weight.shape[0]) % alignment
    if pad_rows == 0:
        return weight
    padding = torch.zeros((pad_rows, weight.shape[1]), device=weight.device, dtype=weight.dtype)
    return torch.cat((weight, padding), dim=0)


def _make_nvfp4_quantizers(count: int, nvfp4_e4m3_max: int) -> list:
    # TransformerEngine is an optional CUDA dependency.
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

    use_4over6 = _nvfp4_4over6_enabled()
    err_mode = os.getenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MAE").strip().upper()
    return [
        NVFP4Quantizer(
            rowwise=True,
            columnwise=False,
            with_amax_reduction=False,
            with_rht=False,
            with_post_rht_amax=False,
            with_2d_quantization=False,
            stochastic_rounding=False,
            row_scaled_nvfp4=False,
            nvfp4_use_4over6=use_4over6,
            nvfp4_e4m3_max=nvfp4_e4m3_max,
            nvfp4_4over6_err_mode=err_mode,
            with_random_sign_mask=False,
        )
        for _ in range(count)
    ]


def _unpack_nvfp4(
    quantized,
    num_rows: int,
    num_cols: int,
    *,
    clear_negative_zero: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    qweight = quantized._rowwise_data[:num_rows, : num_cols // 2]
    if clear_negative_zero:
        qweight = _clear_negative_zero(qweight)
    qweight = qweight.contiguous()
    block_scale = quantized._rowwise_scale_inv[:num_rows, : num_cols // NVFP4_GROUP_SIZE].contiguous()
    return qweight, block_scale.view(torch.float8_e4m3fn)


def _pack_for_split_quantize(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    packed = tensors[0]
    for tensor in tensors[1:]:
        packed = _contiguous_pair_view(packed, tensor)
        if packed is None:
            return torch.cat(tensors, dim=0)
    return packed


def nvfp4_quantize_1d(
    weight: torch.Tensor,
    *,
    clear_negative_zero: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    weight = weight.contiguous()
    num_rows, num_cols = weight.shape
    nvfp4_e4m3_max = nvfp4_weight_e4m3_max()
    quantizer = _make_nvfp4_quantizers(1, nvfp4_e4m3_max)[0]

    quantized = quantizer.quantize(_pad_rows_for_te_quantizer(weight))
    qweight, block_scale = _unpack_nvfp4(quantized, num_rows, num_cols, clear_negative_zero=clear_negative_zero)
    amax = quantized._amax_rowwise.reshape(-1)[0]
    return qweight, block_scale, nvfp4_global_decode_scale_te(amax, nvfp4_e4m3_max)


def nvfp4_quantize_1d_batch(
    weights: Sequence[torch.Tensor],
    *,
    clear_negative_zero: bool = True,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Batch independent NVFP4 AMAX reductions and scale conversion on CUDA.

    TE split_quantize bulk-allocates outputs and computes one AMAX per split.
    Its no-RHT path still launches a quantization kernel for each split. Packing
    disjoint inputs adds a temporary copy bounded by the caller's expert batch.
    """
    outputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None] * len(weights)
    buckets: dict[tuple[torch.device, int], list[int]] = defaultdict(list)
    for index, weight in enumerate(weights):
        if weight.dim() != 2 or weight.shape[1] % NVFP4_GROUP_SIZE != 0:
            raise ValueError("NVFP4 batches require 2D weights with K divisible by 16.")
        # TE's split AMAX requires CUDA BF16, K % 128 == 0, and non-empty splits.
        if weight.is_cuda and weight.dtype == torch.bfloat16 and weight.shape[1] % 128 == 0 and weight.numel() > 0:
            buckets[(weight.device, weight.shape[1])].append(index)
        elif weight.is_cuda:
            with torch.cuda.device(weight.device):
                outputs[index] = nvfp4_quantize_1d(weight, clear_negative_zero=clear_negative_zero)
        else:
            outputs[index] = nvfp4_quantize_1d(weight, clear_negative_zero=clear_negative_zero)

    for (device, _), indices in buckets.items():
        # TE's allocation and kernel launch use the current CUDA device.
        with torch.cuda.device(device):
            for start in range(0, len(indices), TE_NVFP4_MAX_SPLITS):
                chunk = indices[start : start + TE_NVFP4_MAX_SPLITS]
                if len(chunk) == 1:
                    outputs[chunk[0]] = nvfp4_quantize_1d(weights[chunk[0]], clear_negative_zero=clear_negative_zero)
                    continue
                results = _nvfp4_quantize_split(
                    [weights[index] for index in chunk],
                    clear_negative_zero=clear_negative_zero,
                )
                for index, result in zip(chunk, results, strict=True):
                    outputs[index] = result
    return outputs  # type: ignore[return-value]


def _nvfp4_quantize_split(
    weights: Sequence[torch.Tensor],
    *,
    clear_negative_zero: bool = True,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    e4m3_max = nvfp4_weight_e4m3_max()
    # Constructing quantizers initializes TE's extension loader before importing transformer_engine_torch.
    quantizers = _make_nvfp4_quantizers(len(weights), e4m3_max)
    import transformer_engine_torch as tex

    # Grouped AMAX requires each split to have a multiple of 64 rows; scalar
    # quantization retains its existing 16-row padding.
    padded = [_pad_rows_for_te_quantizer(weight.contiguous(), TE_NVFP4_SPLIT_ROW_ALIGNMENT) for weight in weights]
    split_rows = [weight.shape[0] for weight in padded]
    packed = _pack_for_split_quantize(padded)

    quantized = tex.split_quantize(packed, split_rows, quantizers)
    del packed, padded
    amax = torch.stack([tensor._amax_rowwise.reshape(-1)[0] for tensor in quantized])
    scales = nvfp4_global_decode_scale_te(amax, e4m3_max).unbind()
    return [
        (*_unpack_nvfp4(tensor, *weight.shape, clear_negative_zero=clear_negative_zero), scale)
        for weight, tensor, scale in zip(weights, quantized, scales, strict=True)
    ]


def nvfp4_quantize_1d_pair(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    clear_negative_zero: bool = True,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    combined = _combine_nvfp4_pair(first, second)
    return _split_nvfp4_pair(
        nvfp4_quantize_1d(combined, clear_negative_zero=clear_negative_zero),
        first.shape[0],
        clone_scale=True,
    )


def nvfp4_quantize_1d_pair_batch(
    pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    clear_negative_zero: bool = True,
) -> list[
    tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]
]:
    """Keep each gate/up pair under its own AMAX while batching expert work."""
    combined = [_combine_nvfp4_pair(first, second) for first, second in pairs]
    outputs = nvfp4_quantize_1d_batch(combined, clear_negative_zero=clear_negative_zero)
    return [
        _split_nvfp4_pair(output, first.shape[0], clone_scale=False)
        for (first, _), output in zip(pairs, outputs, strict=True)
    ]


def _combine_nvfp4_pair(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    if first.dim() != 2 or second.dim() != 2:
        raise ValueError("nvfp4_quantize_1d_pair expects two 2D tensors.")
    if first.shape[1] != second.shape[1]:
        raise ValueError(
            f"NVFP4 paired quantization requires matching K dimensions, got {first.shape[1]} and {second.shape[1]}."
        )

    combined = _contiguous_pair_view(first, second)
    if combined is None:
        combined = torch.cat((first.contiguous(), second.contiguous()), dim=0)
    return combined


def _split_nvfp4_pair(
    output: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    first_rows: int,
    *,
    clone_scale: bool,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    combined_qweight, combined_block_scale, global_scale = output
    # Batched export treats scales as read-only; gate/up can share the scalar
    # view until ExpertGather copies each named tensor into the wire payload.
    first_result = (
        combined_qweight[:first_rows].contiguous(),
        combined_block_scale[:first_rows].contiguous(),
        global_scale.clone() if clone_scale else global_scale,
    )
    second_result = (
        combined_qweight[first_rows:].contiguous(),
        combined_block_scale[first_rows:].contiguous(),
        global_scale.clone() if clone_scale else global_scale,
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
