"""Fused CuTe DSL NVFP4 quantize-dequantize for fake QAT.

The kernel keeps the E4M3 block scale and packed E2M1 values in registers and
writes only the dequantized BF16/FP16 result. This supplies fake-quantized
weights to high-precision training GEMMs in the W4A16 RL recipe described in
"Faster-than-light NVFP4 decode—with precision" by Ziang Li at humans& ai:
https://humansand.ai/blog/faster-than-light-nvfp4-decode

Its arithmetic order mirrors Transformer Engine's 1D, 1x16, per-tensor NVFP4
implementation. The vectorized load, FP4 conversion, and Four Over Six
structure are adapted from FlashInfer's CuTe DSL NVFP4 quantizer.

Supported contract:

* contiguous rank-2 BF16 or FP16 input on SM10x;
* 1x16 block scaling and a caller-provided FP32 per-tensor amax;
* round-to-nearest quantization with ordinary quant fast math disabled;
* standard NVFP4, plus the full Four Over Six MAE/MSE, E4M3-max 256/448,
  and exact/FP16-error matrix;
* no stochastic rounding, RHT, 2D quantization, transpose, or row scaling.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

try:
    from cutlass.memory import SmemAllocator as _SmemAllocator
except ImportError:  # pragma: no cover - older CUTLASS fallback
    from cutlass.utils import SmemAllocator as _SmemAllocator

_FP32_MAX = 3.4028234663852886e38
_FP4_BLOCK_SIZE = 16
_FP4_BLOCK_BYTES = _FP4_BLOCK_SIZE * 2
# Standard NVFP4 and FP16-error 4over6 fit within 32 registers/thread with zero
# local spills, enabling 100% occupancy (2048 threads/SM = 8x256). Single-tensor
# launches and standard NVFP4 use 1 block/thread for wave balance; batched
# FP16-error 4over6 uses 4 unrolled blocks/thread to amortize per-expert scale setup.
_FAST_THREADS = 256
_FAST_MIN_BLOCKS_PER_SM = 8
_SINGLE_FAST_BLOCKS_PER_THREAD = 1
_BATCHED_4OVER6_BLOCKS_PER_THREAD = 4
# Exact-error 4over6 performs 32 per-block FP32 divisions and needs >32 regs;
# keep 1024 threads/SM (8x128, 64-reg budget) to avoid spills.
_EXACT_4OVER6_THREADS = 128
_EXACT_4OVER6_MIN_BLOCKS_PER_SM = 8
_EXACT_4OVER6_BLOCKS_PER_THREAD = 1
_AMAX_THREADS = 256
_AMAX_MIN_BLOCKS_PER_SM = 8
_AMAX_UNROLL = 4
_INLINE_BATCH_MAX = 8
_CUDA_GRID_Y_MAX = 65_535
_INT32_MAX = 2**31 - 1

_HAS_DIRECT_FP4_TO_BF16_CVT = cutlass.CUDA_VERSION.major > 13 or (
    cutlass.CUDA_VERSION.major == 13 and cutlass.CUDA_VERSION.minor >= 2
)


class NVFP4QDQErrorMode(IntEnum):
    """Four Over Six candidate error metric."""

    MAE = 0
    MSE = 1


@dataclass(frozen=True)
class NVFP4QDQConfig:
    """Compile-time numerical configuration for fused NVFP4 QDQ.

    ``error_use_fast_math`` retains Transformer Engine's public knob name, but
    under the TE 2.17 contract it selects FP16-rounded candidate-error math.
    """

    use_4over6: bool = False
    e4m3_max: int = 448
    error_mode: NVFP4QDQErrorMode = NVFP4QDQErrorMode.MAE
    error_use_fast_math: bool = False

    def __post_init__(self) -> None:
        if self.e4m3_max not in (256, 448):
            raise ValueError(f"NVFP4 E4M3 max must be 256 or 448, got {self.e4m3_max}.")
        if not self.use_4over6 and self.e4m3_max != 448:
            raise ValueError("E4M3 max 256 is only supported by Four Over Six.")
        if not self.use_4over6 and self.error_use_fast_math:
            raise ValueError("The FP16 error contract only applies to Four Over Six.")


def _env_flag(name: str, default: str = "0") -> bool:
    value = os.getenv(name, default).strip()
    if value == "1":
        return True
    if value in ("0", ""):
        return False
    raise ValueError(f"{name} must be 0 or 1, got {value!r}.")


def _env_applies_to_weights(name: str, default: str) -> bool:
    value = os.getenv(name, default).strip().lower()
    if value not in ("none", "weights", "activations", "all"):
        raise ValueError(f"{name} must be one of none, weights, activations, or all; got {value!r}.")
    return value in ("weights", "all")


def current_nvfp4_qdq_config() -> NVFP4QDQConfig:
    """Resolve the weight QDQ contract from Transformer Engine environment variables."""
    if _env_flag("NVTE_USE_FAST_MATH"):
        raise ValueError(
            "Fused NVFP4 QDQ requires NVTE_USE_FAST_MATH=0; ordinary quant fast math "
            "is outside its numerical contract."
        )

    use_4over6 = _env_applies_to_weights("NVTE_NVFP4_4OVER6", "none")
    use_e4m3_256 = _env_applies_to_weights("NVTE_NVFP4_4OVER6_E4M3_USE_256", "all")
    error_mode_name = os.getenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MAE").strip().upper()
    try:
        error_mode = NVFP4QDQErrorMode[error_mode_name]
    except KeyError as exc:
        raise ValueError(f"NVTE_NVFP4_4OVER6_ERR_MODE must be MAE or MSE, got {error_mode_name!r}.") from exc

    error_use_fast_math = _env_flag("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH")
    return NVFP4QDQConfig(
        use_4over6=use_4over6,
        e4m3_max=256 if use_4over6 and use_e4m3_256 else 448,
        error_mode=error_mode,
        # Despite the legacy variable name, this selects TE's FP16 candidate-error contract.
        error_use_fast_math=(use_4over6 and error_use_fast_math),
    )


@dsl_user_op
def _get_base_ptr(tensor: cute.Tensor, *, loc=None, ip=None) -> Int64:
    return Int64(llvm.ptrtoint(T.i64(), tensor.iterator.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def _ld_global_f32(base_ptr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_i64(base_ptr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s64 $0, [$1];",
            "=l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _load_v4_u32_cs(base_ptr: Int64, *, loc=None, ip=None) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _load_v8_u32_evict_first(
    base_ptr: Int64, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32]:
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.L2::evict_first.v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(8))


@dsl_user_op
def _load_v8_u32_nc(
    base_ptr: Int64, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32]:
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(8))


@dsl_user_op
def _store_v4_u32(base_ptr: Int64, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_v8_u32(
    base_ptr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    v4: Uint32,
    v5: Uint32,
    v6: Uint32,
    v7: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
            Uint32(v4).ir_value(loc=loc, ip=ip),
            Uint32(v5).ir_value(loc=loc, ip=ip),
            Uint32(v6).ir_value(loc=loc, ip=ip),
            Uint32(v7).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v8.u32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
        "l,r,r,r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fadd_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fsub_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "sub.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fmul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fdiv_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _frcp_rn(a: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE-754 round-to-nearest reciprocal (bit-exact with ``div.rn.f32(1.0, a)``)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "rcp.rn.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fdiv_by_6_rn(a: Float32, *, loc=None, ip=None) -> Float32:
    """Exact ``div.rn.f32(a, 6.0)`` for all finite BF16/FP16 values via FMA refinement.

    Uses ``q = fl(a * (1/6))``, exact residual ``r = fma(q, -6.0, a)``, and
    ``fma(r, 1/6, q)``. Exhaustively bit-exact across all 65,536 BF16 and FP16
    values without emitting a slow-path ``div.rn.f32`` subroutine call.
    """
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .f32 q, r;
                mul.rn.f32 q, $1, 0f3E2AAAAB;
                fma.rn.f32 r, q, 0fC0C00000, $1;
                fma.rn.f32 $0, r, 0f3E2AAAAB, q;
            }
            """,
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fmin(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "min.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fabs(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "abs.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _block_amax_bf16x16(
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    w4: Uint32,
    w5: Uint32,
    w6: Uint32,
    w7: Uint32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(w).ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3, w4, w5, w6, w7)],
            """
            {
                .reg .b32 a0, a1, a2, a3, a4, a5, a6, a7;
                .reg .b32 m01, m23, m45, m67, m03, m47, m, lo, hi;
                .reg .f32 f0, f1;
                and.b32 a0, $1, 0x7FFF7FFF;
                and.b32 a1, $2, 0x7FFF7FFF;
                and.b32 a2, $3, 0x7FFF7FFF;
                and.b32 a3, $4, 0x7FFF7FFF;
                and.b32 a4, $5, 0x7FFF7FFF;
                and.b32 a5, $6, 0x7FFF7FFF;
                and.b32 a6, $7, 0x7FFF7FFF;
                and.b32 a7, $8, 0x7FFF7FFF;
                max.bf16x2 m01, a0, a1;
                max.bf16x2 m23, a2, a3;
                max.bf16x2 m45, a4, a5;
                max.bf16x2 m67, a6, a7;
                max.bf16x2 m03, m01, m23;
                max.bf16x2 m47, m45, m67;
                max.bf16x2 m, m03, m47;
                shl.b32 lo, m, 16;
                and.b32 hi, m, 0xFFFF0000;
                mov.b32 f0, lo;
                mov.b32 f1, hi;
                max.f32 $0, f0, f1;
            }
            """,
            "=f,r,r,r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _block_amax_fp16x16(
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    w4: Uint32,
    w5: Uint32,
    w6: Uint32,
    w7: Uint32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(w).ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3, w4, w5, w6, w7)],
            """
            {
                .reg .b32 a0, a1, a2, a3, a4, a5, a6, a7;
                .reg .b32 m01, m23, m45, m67, m03, m47, m;
                .reg .b16 h0, h1;
                .reg .f32 f0, f1;
                and.b32 a0, $1, 0x7FFF7FFF;
                and.b32 a1, $2, 0x7FFF7FFF;
                and.b32 a2, $3, 0x7FFF7FFF;
                and.b32 a3, $4, 0x7FFF7FFF;
                and.b32 a4, $5, 0x7FFF7FFF;
                and.b32 a5, $6, 0x7FFF7FFF;
                and.b32 a6, $7, 0x7FFF7FFF;
                and.b32 a7, $8, 0x7FFF7FFF;
                max.f16x2 m01, a0, a1;
                max.f16x2 m23, a2, a3;
                max.f16x2 m45, a4, a5;
                max.f16x2 m67, a6, a7;
                max.f16x2 m03, m01, m23;
                max.f16x2 m47, m45, m67;
                max.f16x2 m, m03, m47;
                mov.b32 {h0, h1}, m;
                cvt.f32.f16 f0, h0;
                cvt.f32.f16 f1, h1;
                max.f32 $0, f0, f1;
            }
            """,
            "=f,r,r,r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _block_amax_nan_pair_u32(
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    w4: Uint32,
    w5: Uint32,
    w6: Uint32,
    w7: Uint32,
    is_bfloat16: bool,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """NaN-propagating packed max-abs of 16 BF16/FP16 elements."""
    op = "max.NaN.bf16x2" if is_bfloat16 else "max.NaN.f16x2"
    asm = f"""
    {{
        .reg .b32 a0, a1, a2, a3, a4, a5, a6, a7;
        .reg .b32 m01, m23, m45, m67, m03, m47;
        and.b32 a0, $1, 0x7FFF7FFF;
        and.b32 a1, $2, 0x7FFF7FFF;
        and.b32 a2, $3, 0x7FFF7FFF;
        and.b32 a3, $4, 0x7FFF7FFF;
        and.b32 a4, $5, 0x7FFF7FFF;
        and.b32 a5, $6, 0x7FFF7FFF;
        and.b32 a6, $7, 0x7FFF7FFF;
        and.b32 a7, $8, 0x7FFF7FFF;
        {op} m01, a0, a1;
        {op} m23, a2, a3;
        {op} m45, a4, a5;
        {op} m67, a6, a7;
        {op} m03, m01, m23;
        {op} m47, m45, m67;
        {op} $0, m03, m47;
    }}
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(w).ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3, w4, w5, w6, w7)],
            asm,
            "=r,r,r,r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _max_nan_pair_u32(a: Uint32, b: Uint32, is_bfloat16: bool, *, loc=None, ip=None) -> Uint32:
    op = "max.NaN.bf16x2" if is_bfloat16 else "max.NaN.f16x2"
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
            f"{op} $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pair_max_nan_to_f32_u32(x: Uint32, is_bfloat16: bool, *, loc=None, ip=None) -> Uint32:
    """Reduce a non-negative BF16x2/FP16x2 pair to a non-negative FP32 bit pattern (u32)."""
    if is_bfloat16:
        asm = """
        {
            .reg .b32 lo, hi;
            .reg .f32 f0, f1, fm;
            shl.b32 lo, $1, 16;
            and.b32 hi, $1, 0xFFFF0000;
            mov.b32 f0, lo;
            mov.b32 f1, hi;
            max.NaN.f32 fm, f0, f1;
            mov.b32 $0, fm;
        }
        """
    else:
        asm = """
        {
            .reg .b16 h0, h1;
            .reg .f32 f0, f1, fm;
            mov.b32 {h0, h1}, $1;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            max.NaN.f32 fm, f0, f1;
            mov.b32 $0, fm;
        }
        """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(x).ir_value(loc=loc, ip=ip)],
            asm,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_reduce_max_u32(val: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .u32 v, s;
                mov.u32 v, $1;
                shfl.sync.bfly.b32 s, v, 16, 0x1f, 0xffffffff; max.u32 v, v, s;
                shfl.sync.bfly.b32 s, v, 8,  0x1f, 0xffffffff; max.u32 v, v, s;
                shfl.sync.bfly.b32 s, v, 4,  0x1f, 0xffffffff; max.u32 v, v, s;
                shfl.sync.bfly.b32 s, v, 2,  0x1f, 0xffffffff; max.u32 v, v, s;
                shfl.sync.bfly.b32 s, v, 1,  0x1f, 0xffffffff; max.u32 $0, v, s;
            }
            """,
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atomic_max_f32_u32(ptr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    """Atomic max of non-negative FP32 bit patterns, canonicalizing NaN payloads to 0x7FC00000."""
    llvm.inline_asm(
        None,
        [Int64(ptr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .pred is_nan;
            .reg .u32 canon, old;
            setp.gt.u32 is_nan, $1, 0x7F800000;
            selp.u32 canon, 0x7FC00000, $1, is_nan;
            atom.global.max.u32 old, [$0], canon;
        }
        """,
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _half2_to_f32x2(x: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(x).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 lo, hi;
            mov.b32 {lo, hi}, $2;
            cvt.f32.f16 $0, lo;
            cvt.f32.f16 $1, hi;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _bfloat2_to_f32x2(x: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(x).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 lo, hi;
            shl.b32 lo, $2, 16;
            and.b32 hi, $2, 0xFFFF0000;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _cvt_f32_to_e4m3_and_f32(a: Float32, *, loc=None, ip=None) -> Float32:
    """Round an FP32 scale to E4M3FN and decode it back to FP32 in one block."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b16 fp8_pair, lo, hi;
                .reg .b32 h2;
                .reg .f32 zero;
                mov.f32 zero, 0f00000000;
                cvt.rn.satfinite.e4m3x2.f32 fp8_pair, zero, $1;
                cvt.rn.f16x2.e4m3x2 h2, fp8_pair;
                mov.b32 {lo, hi}, h2;
                cvt.f32.f16 $0, lo;
            }
            """,
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_decode_e4m3_pair(
    s4_clamped: Float32, s6_clamped: Float32, *, loc=None, ip=None
) -> tuple[Float32, Float32, Uint32]:
    """Encode (scale4, scale6) into one E4M3x2 pair and decode both to FP32 and FP16x2."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.i32()]),
        [Float32(s4_clamped).ir_value(loc=loc, ip=ip), Float32(s6_clamped).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 fp8_pair, s4_h, s6_h;
            .reg .b32 h2;
            cvt.rn.satfinite.e4m3x2.f32 fp8_pair, $4, $3;
            cvt.rn.f16x2.e4m3x2 h2, fp8_pair;
            mov.b32 {s4_h, s6_h}, h2;
            cvt.f32.f16 $0, s4_h;
            cvt.f32.f16 $1, s6_h;
            mov.b32 $2, h2;
        }
        """,
        "=f,=f,=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
    )


@dsl_user_op
def _cvt_e2m1x8(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    v4: Float32,
    v5: Float32,
    v6: Float32,
    v7: Float32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3, v4, v5, v6, v7)],
            """
            {
                .reg .b8 b0, b1, b2, b3;
                cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;
                cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;
                cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5;
                cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7;
                mov.b32 $0, {b0, b1, b2, b3};
            }
            """,
            "=r,f,f,f,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _decode_e2m1x8_to_f32x8(packed: Uint32, *, loc=None, ip=None) -> tuple[Float32, ...]:
    """Decode 8 packed E2M1 nibbles to FP32, preserving signed zero natively."""
    if _HAS_DIRECT_FP4_TO_BF16_CVT:
        asm = """
        {
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 q0, q1, q2, q3;
            .reg .b32 l0, h0, l1, h1, l2, h2, l3, h3;
            mov.b32 {b0, b1, b2, b3}, $8;
            cvt.rn.bf16x2.e2m1x2 q0, b0;
            cvt.rn.bf16x2.e2m1x2 q1, b1;
            cvt.rn.bf16x2.e2m1x2 q2, b2;
            cvt.rn.bf16x2.e2m1x2 q3, b3;
            shl.b32 l0, q0, 16; and.b32 h0, q0, 0xFFFF0000;
            shl.b32 l1, q1, 16; and.b32 h1, q1, 0xFFFF0000;
            shl.b32 l2, q2, 16; and.b32 h2, q2, 0xFFFF0000;
            shl.b32 l3, q3, 16; and.b32 h3, q3, 0xFFFF0000;
            mov.b32 $0, l0; mov.b32 $1, h0;
            mov.b32 $2, l1; mov.b32 $3, h1;
            mov.b32 $4, l2; mov.b32 $5, h2;
            mov.b32 $6, l3; mov.b32 $7, h3;
        }
        """
    else:
        asm = """
        {
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 q0, q1, q2, q3;
            .reg .b16 l0, h0, l1, h1, l2, h2, l3, h3;
            mov.b32 {b0, b1, b2, b3}, $8;
            cvt.rn.f16x2.e2m1x2 q0, b0;
            cvt.rn.f16x2.e2m1x2 q1, b1;
            cvt.rn.f16x2.e2m1x2 q2, b2;
            cvt.rn.f16x2.e2m1x2 q3, b3;
            mov.b32 {l0, h0}, q0;
            mov.b32 {l1, h1}, q1;
            mov.b32 {l2, h2}, q2;
            mov.b32 {l3, h3}, q3;
            cvt.f32.f16 $0, l0; cvt.f32.f16 $1, h0;
            cvt.f32.f16 $2, l1; cvt.f32.f16 $3, h1;
            cvt.f32.f16 $4, l2; cvt.f32.f16 $5, h2;
            cvt.f32.f16 $6, l3; cvt.f32.f16 $7, h3;
        }
        """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        asm,
        "=f,=f,=f,=f,=f,=f,=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip)) for i in range(8))


@dsl_user_op
def _decode_e2m1x8_with_scale_pair_to_f32x8(
    packed: Uint32, scale_pair_h2: Uint32, use_hi_scale: bool, *, loc=None, ip=None
) -> tuple[Float32, ...]:
    """Decode 8 packed E2M1 values multiplied by one half of an FP16x2 scale pair."""
    broadcast = (
        "mov.b32 {_, sh}, $9; mov.b32 sc, {sh, sh};" if use_hi_scale else "mov.b32 {sh, _}, $9; mov.b32 sc, {sh, sh};"
    )
    asm = f"""
    {{
        .reg .b8 b0, b1, b2, b3;
        .reg .b16 sh, l0, h0, l1, h1, l2, h2, l3, h3;
        .reg .b32 sc, q0, q1, q2, q3, p0, p1, p2, p3;
        {broadcast}
        mov.b32 {{b0, b1, b2, b3}}, $8;
        cvt.rn.f16x2.e2m1x2 q0, b0;
        cvt.rn.f16x2.e2m1x2 q1, b1;
        cvt.rn.f16x2.e2m1x2 q2, b2;
        cvt.rn.f16x2.e2m1x2 q3, b3;
        mul.rn.f16x2 p0, q0, sc;
        mul.rn.f16x2 p1, q1, sc;
        mul.rn.f16x2 p2, q2, sc;
        mul.rn.f16x2 p3, q3, sc;
        mov.b32 {{l0, h0}}, p0;
        mov.b32 {{l1, h1}}, p1;
        mov.b32 {{l2, h2}}, p2;
        mov.b32 {{l3, h3}}, p3;
        cvt.f32.f16 $0, l0;
        cvt.f32.f16 $1, h0;
        cvt.f32.f16 $2, l1;
        cvt.f32.f16 $3, h1;
        cvt.f32.f16 $4, l2;
        cvt.f32.f16 $5, h2;
        cvt.f32.f16 $6, l3;
        cvt.f32.f16 $7, h3;
    }}
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [Uint32(packed).ir_value(loc=loc, ip=ip), Uint32(scale_pair_h2).ir_value(loc=loc, ip=ip)],
        asm,
        "=f,=f,=f,=f,=f,=f,=f,=f,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip)) for i in range(8))


@dsl_user_op
def _dequant_e2m1x8_to_packed4(
    packed: Uint32, final_scale: Float32, is_bfloat16: bool, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Dequantize 8 packed E2M1 nibbles, multiply by ``final_scale``, and pack to 4x BF16x2/FP16x2."""
    pack_op = "cvt.rn.bf16x2.f32" if is_bfloat16 else "cvt.rn.f16x2.f32"
    if _HAS_DIRECT_FP4_TO_BF16_CVT:
        asm = f"""
        {{
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 q0, q1, q2, q3;
            .reg .b32 l0, h0, l1, h1, l2, h2, l3, h3;
            .reg .b64 f01, f23, f45, f67, sc2;
            .reg .f32 r0, r1, r2, r3, r4, r5, r6, r7;
            mov.b32 {{b0, b1, b2, b3}}, $4;
            mov.b64 sc2, {{$5, $5}};
            cvt.rn.bf16x2.e2m1x2 q0, b0;
            cvt.rn.bf16x2.e2m1x2 q1, b1;
            cvt.rn.bf16x2.e2m1x2 q2, b2;
            cvt.rn.bf16x2.e2m1x2 q3, b3;
            shl.b32 l0, q0, 16; and.b32 h0, q0, 0xFFFF0000;
            shl.b32 l1, q1, 16; and.b32 h1, q1, 0xFFFF0000;
            shl.b32 l2, q2, 16; and.b32 h2, q2, 0xFFFF0000;
            shl.b32 l3, q3, 16; and.b32 h3, q3, 0xFFFF0000;
            mov.b64 f01, {{l0, h0}}; mul.f32x2 f01, f01, sc2; mov.b64 {{r0, r1}}, f01;
            mov.b64 f23, {{l1, h1}}; mul.f32x2 f23, f23, sc2; mov.b64 {{r2, r3}}, f23;
            mov.b64 f45, {{l2, h2}}; mul.f32x2 f45, f45, sc2; mov.b64 {{r4, r5}}, f45;
            mov.b64 f67, {{l3, h3}}; mul.f32x2 f67, f67, sc2; mov.b64 {{r6, r7}}, f67;
            {pack_op} $0, r1, r0;
            {pack_op} $1, r3, r2;
            {pack_op} $2, r5, r4;
            {pack_op} $3, r7, r6;
        }}
        """
    else:
        asm = f"""
        {{
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 q0, q1, q2, q3;
            .reg .b16 l0, h0, l1, h1, l2, h2, l3, h3;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            .reg .b64 p01, p23, p45, p67, sc2;
            mov.b32 {{b0, b1, b2, b3}}, $4;
            mov.b64 sc2, {{$5, $5}};
            cvt.rn.f16x2.e2m1x2 q0, b0;
            cvt.rn.f16x2.e2m1x2 q1, b1;
            cvt.rn.f16x2.e2m1x2 q2, b2;
            cvt.rn.f16x2.e2m1x2 q3, b3;
            mov.b32 {{l0, h0}}, q0; cvt.f32.f16 f0, l0; cvt.f32.f16 f1, h0;
            mov.b32 {{l1, h1}}, q1; cvt.f32.f16 f2, l1; cvt.f32.f16 f3, h1;
            mov.b32 {{l2, h2}}, q2; cvt.f32.f16 f4, l2; cvt.f32.f16 f5, h2;
            mov.b32 {{l3, h3}}, q3; cvt.f32.f16 f6, l3; cvt.f32.f16 f7, h3;
            mov.b64 p01, {{f0, f1}}; mul.f32x2 p01, p01, sc2; mov.b64 {{f0, f1}}, p01;
            mov.b64 p23, {{f2, f3}}; mul.f32x2 p23, p23, sc2; mov.b64 {{f2, f3}}, p23;
            mov.b64 p45, {{f4, f5}}; mul.f32x2 p45, p45, sc2; mov.b64 {{f4, f5}}, p45;
            mov.b64 p67, {{f6, f7}}; mul.f32x2 p67, p67, sc2; mov.b64 {{f6, f7}}, p67;
            {pack_op} $0, f1, f0;
            {pack_op} $1, f3, f2;
            {pack_op} $2, f5, f4;
            {pack_op} $3, f7, f6;
        }}
        """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Uint32(packed).ir_value(loc=loc, ip=ip), Float32(final_scale).ir_value(loc=loc, ip=ip)],
        asm,
        "=r,=r,=r,=r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _normal_block_scale(block_amax: Float32, global_encode_scale: Float32, *, loc=None, ip=None) -> Float32:
    """TE's intentionally associated ``amax * (S_enc * (1/6))`` expression."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(block_amax).ir_value(loc=loc, ip=ip),
                Float32(global_encode_scale).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .pred zero;
                .reg .f32 scale_mul, result;
                setp.eq.f32 zero, $1, 0f00000000;
                mul.rn.f32 scale_mul, $2, 0f3E2AAAAB;
                mul.rn.f32 result, $1, scale_mul;
                selp.f32 $0, 0f00000000, result, zero;
            }
            """,
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _load_block(ptr: Int64, align32: bool) -> tuple:
    if cutlass.const_expr(align32):
        return _load_v8_u32_evict_first(ptr)
    w0, w1, w2, w3 = _load_v4_u32_cs(ptr)
    w4, w5, w6, w7 = _load_v4_u32_cs(ptr + Int64(16))
    return (w0, w1, w2, w3, w4, w5, w6, w7)


@cute.jit
def _store_block(ptr: Int64, words: tuple, align32: bool) -> None:
    if cutlass.const_expr(align32):
        _store_v8_u32(ptr, words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7])
    else:
        _store_v4_u32(ptr, words[0], words[1], words[2], words[3])
        _store_v4_u32(ptr + Int64(16), words[4], words[5], words[6], words[7])


@cute.jit
def _word_to_f32x2(word: Uint32, is_bfloat16: bool) -> tuple[Float32, Float32]:
    if cutlass.const_expr(is_bfloat16):
        return _bfloat2_to_f32x2(word)
    return _half2_to_f32x2(word)


@cute.jit
def _block_amax(words: tuple, is_bfloat16: bool) -> Float32:
    if cutlass.const_expr(is_bfloat16):
        return _block_amax_bf16x16(words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7])
    return _block_amax_fp16x16(words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7])


@cute.jit
def _scale_pack_input_words(words: tuple, scale: Float32, is_bfloat16: bool) -> tuple[Uint32, Uint32]:
    """Stream directly from 8 packed BF16x2/FP16x2 words to keep register count <= 32."""
    scale2 = (scale, scale)
    scaled_lo = []
    for i in cutlass.range_constexpr(4):
        v0, v1 = _word_to_f32x2(words[i], is_bfloat16)
        p0, p1 = cute.arch.mul_packed_f32x2((v0, v1), scale2, rnd="rn")
        scaled_lo.append(p0)
        scaled_lo.append(p1)
    lo = _cvt_e2m1x8(
        scaled_lo[0],
        scaled_lo[1],
        scaled_lo[2],
        scaled_lo[3],
        scaled_lo[4],
        scaled_lo[5],
        scaled_lo[6],
        scaled_lo[7],
    )

    scaled_hi = []
    for i in cutlass.range_constexpr(4, 8):
        v0, v1 = _word_to_f32x2(words[i], is_bfloat16)
        p0, p1 = cute.arch.mul_packed_f32x2((v0, v1), scale2, rnd="rn")
        scaled_hi.append(p0)
        scaled_hi.append(p1)
    hi = _cvt_e2m1x8(
        scaled_hi[0],
        scaled_hi[1],
        scaled_hi[2],
        scaled_hi[3],
        scaled_hi[4],
        scaled_hi[5],
        scaled_hi[6],
        scaled_hi[7],
    )
    return lo, hi


@cute.jit
def _global_encode_scale(amax: Float32, e4m3_max: int) -> Float32:
    scale = _fdiv_rn(Float32(float(e4m3_max * 6)), amax)
    scale = _fmin(scale, Float32(_FP32_MAX))
    if amax == Float32(0.0):
        scale = Float32(1.0)
    if scale == Float32(0.0):
        scale = Float32(1.0)
    return scale


@cute.jit
def _candidate_inverse_scale(scale_f32: Float32, global_decode_scale: Float32) -> Float32:
    product = _fmul_rn(scale_f32, global_decode_scale)
    return _fmin(_frcp_rn(product), Float32(_FP32_MAX))


@cute.jit
def _standard_quantize(
    words: tuple,
    block_amax: Float32,
    global_encode_scale: Float32,
    global_decode_scale: Float32,
    is_bfloat16: bool,
) -> tuple[Float32, Uint32, Uint32]:
    scale_high_precision = _normal_block_scale(block_amax, global_encode_scale)
    scale_f32 = _cvt_f32_to_e4m3_and_f32(scale_high_precision)
    inverse = _candidate_inverse_scale(scale_f32, global_decode_scale)
    lo, hi = _scale_pack_input_words(words, inverse, is_bfloat16)
    return scale_f32, lo, hi


@cute.jit
def _fp16_candidate_errors(
    words: tuple,
    lo4: Uint32,
    hi4: Uint32,
    lo6: Uint32,
    hi6: Uint32,
    scale_pair_h2: Uint32,
    neg_global_encode_scale: Float32,
    config: NVFP4QDQConfig,
    is_bfloat16: bool,
) -> tuple[Float32, Float32]:
    """Evaluate 4over6 FP16-rounded candidate errors half-by-half in exact IEEE-754 order."""
    neg_gs2 = (neg_global_encode_scale, neg_global_encode_scale)
    err4 = Float32(0.0)
    err6 = Float32(0.0)
    for half in cutlass.range_constexpr(2):
        base = half * 4
        neg_orig = []
        for i in cutlass.range_constexpr(4):
            v0, v1 = _word_to_f32x2(words[base + i], is_bfloat16)
            n0, n1 = cute.arch.mul_packed_f32x2((v0, v1), neg_gs2, rnd="rn")
            neg_orig.append(n0)
            neg_orig.append(n1)

        c4 = _decode_e2m1x8_with_scale_pair_to_f32x8(lo4 if half == 0 else hi4, scale_pair_h2, False)
        for i in cutlass.range_constexpr(0, 8, 2):
            d0, d1 = cute.arch.add_packed_f32x2((c4[i], c4[i + 1]), (neg_orig[i], neg_orig[i + 1]), rnd="rn")
            if cutlass.const_expr(config.error_mode == NVFP4QDQErrorMode.MSE):
                t0, t1 = cute.arch.mul_packed_f32x2((d0, d1), (d0, d1), rnd="rn")
            else:
                t0 = _fabs(d0)
                t1 = _fabs(d1)
            err4 = _fadd_rn(err4, t0)
            err4 = _fadd_rn(err4, t1)

        c6 = _decode_e2m1x8_with_scale_pair_to_f32x8(lo6 if half == 0 else hi6, scale_pair_h2, True)
        for i in cutlass.range_constexpr(0, 8, 2):
            d0, d1 = cute.arch.add_packed_f32x2((c6[i], c6[i + 1]), (neg_orig[i], neg_orig[i + 1]), rnd="rn")
            if cutlass.const_expr(config.error_mode == NVFP4QDQErrorMode.MSE):
                t0, t1 = cute.arch.mul_packed_f32x2((d0, d1), (d0, d1), rnd="rn")
            else:
                t0 = _fabs(d0)
                t1 = _fabs(d1)
            err6 = _fadd_rn(err6, t0)
            err6 = _fadd_rn(err6, t1)

    return err4, err6


@cute.jit
def _exact_candidate_error(
    words: tuple,
    lo: Uint32,
    hi: Uint32,
    scale_f32: Float32,
    global_amax: Float32,
    config: NVFP4QDQConfig,
    is_bfloat16: bool,
) -> Float32:
    denominator = Float32(float(6 * config.e4m3_max))
    scale2 = (scale_f32, scale_f32)
    amax2 = (global_amax, global_amax)
    error = Float32(0.0)
    for half in cutlass.range_constexpr(2):
        c = _decode_e2m1x8_to_f32x8(lo if half == 0 else hi)
        base = half * 4
        for pair_idx in cutlass.range_constexpr(4):
            orig0, orig1 = _word_to_f32x2(words[base + pair_idx], is_bfloat16)
            dq0, dq1 = cute.arch.mul_packed_f32x2((c[2 * pair_idx], c[2 * pair_idx + 1]), scale2, rnd="rn")
            dq0, dq1 = cute.arch.mul_packed_f32x2((dq0, dq1), amax2, rnd="rn")
            dq0 = _fdiv_rn(dq0, denominator)
            dq1 = _fdiv_rn(dq1, denominator)
            diff0 = _fsub_rn(dq0, orig0)
            diff1 = _fsub_rn(dq1, orig1)
            if cutlass.const_expr(config.error_mode == NVFP4QDQErrorMode.MSE):
                term0, term1 = cute.arch.mul_packed_f32x2((diff0, diff1), (diff0, diff1), rnd="rn")
            else:
                term0 = _fabs(diff0)
                term1 = _fabs(diff1)
            error = _fadd_rn(error, term0)
            error = _fadd_rn(error, term1)
    return error


@cute.jit
def _four_over_six_quantize(
    words: tuple,
    block_amax: Float32,
    global_amax: Float32,
    global_encode_scale: Float32,
    neg_global_encode_scale: Float32,
    global_decode_scale: Float32,
    config: NVFP4QDQConfig,
    is_bfloat16: bool,
) -> tuple[Float32, Uint32, Uint32]:
    # TE intentionally associates this differently from standard NVFP4. Keep
    # the zero-amax path in the same expression stream as TE as well: packing
    # the candidates is what preserves negative-zero E2M1 sign bits.
    scale6_hp = _fmul_rn(_fdiv_by_6_rn(block_amax), global_encode_scale)
    scale4_hp = _fmul_rn(scale6_hp, Float32(1.5))
    scale4_f32, scale6_f32, scale_pair_h2 = _pack_decode_e4m3_pair(
        _fmin(scale4_hp, Float32(448.0)),
        _fmin(scale6_hp, Float32(448.0)),
    )
    inv4 = _candidate_inverse_scale(scale4_f32, global_decode_scale)
    inv6 = _candidate_inverse_scale(scale6_f32, global_decode_scale)
    lo4, hi4 = _scale_pack_input_words(words, inv4, is_bfloat16)
    lo6, hi6 = _scale_pack_input_words(words, inv6, is_bfloat16)

    if cutlass.const_expr(config.error_use_fast_math):
        error4, error6 = _fp16_candidate_errors(
            words, lo4, hi4, lo6, hi6, scale_pair_h2, neg_global_encode_scale, config, is_bfloat16
        )
    else:
        error4 = _exact_candidate_error(words, lo4, hi4, scale4_f32, global_amax, config, is_bfloat16)
        error6 = _exact_candidate_error(words, lo6, hi6, scale6_f32, global_amax, config, is_bfloat16)

    # Strict comparison is part of the contract: ties select map-to-6.
    selected_scale_f32 = scale6_f32
    selected_lo = lo6
    selected_hi = hi6
    if error4 < error6:
        selected_scale_f32 = scale4_f32
        selected_lo = lo4
        selected_hi = hi4

    return selected_scale_f32, selected_lo, selected_hi


@cute.jit
def _process_and_store_block(
    in_ptr: Int64,
    out_ptr: Int64,
    amax: Float32,
    global_encode_scale: Float32,
    neg_global_encode_scale: Float32,
    global_decode_scale: Float32,
    config: NVFP4QDQConfig,
    is_bfloat16: bool,
    align32: bool,
) -> None:
    words = _load_block(in_ptr, align32)
    block_amax = _block_amax(words, is_bfloat16)

    if cutlass.const_expr(config.use_4over6):
        scale_f32, lo, hi = _four_over_six_quantize(
            words,
            block_amax,
            amax,
            global_encode_scale,
            neg_global_encode_scale,
            global_decode_scale,
            config,
            is_bfloat16,
        )
    else:
        scale_f32, lo, hi = _standard_quantize(
            words, block_amax, global_encode_scale, global_decode_scale, is_bfloat16
        )

    final_scale = _fmul_rn(_fmul_rn(scale_f32, amax), Float32(1.0 / float(6 * config.e4m3_max)))
    out0, out1, out2, out3 = _dequant_e2m1x8_to_packed4(lo, final_scale, is_bfloat16)
    out4, out5, out6, out7 = _dequant_e2m1x8_to_packed4(hi, final_scale, is_bfloat16)
    _store_block(out_ptr, (out0, out1, out2, out3, out4, out5, out6, out7), align32)


@cute.jit
def _run_qdq_cta(
    in_base: Int64,
    out_base: Int64,
    amax_ptr: Int64,
    total_blocks: Int32,
    block_idx: Int32,
    thread_idx: Int32,
    threads: int,
    blocks_per_thread: int,
    config: NVFP4QDQConfig,
    is_bfloat16: bool,
    align32: bool,
) -> None:
    amax = _ld_global_f32(amax_ptr)
    global_encode_scale = _global_encode_scale(amax, config.e4m3_max)
    global_decode_scale = _frcp_rn(global_encode_scale)
    neg_global_encode_scale = Float32(0.0) - global_encode_scale

    base_block = (block_idx * Int32(blocks_per_thread)) * Int32(threads) + thread_idx
    for unroll_idx in cutlass.range_constexpr(blocks_per_thread):
        block = base_block + Int32(unroll_idx * threads)
        if block < total_blocks:
            byte_offset = Int64(block) * Int64(_FP4_BLOCK_BYTES)
            _process_and_store_block(
                in_base + byte_offset,
                out_base + byte_offset,
                amax,
                global_encode_scale,
                neg_global_encode_scale,
                global_decode_scale,
                config,
                is_bfloat16,
                align32,
            )


@cute.jit
def _select_inline_ptr(
    idx: Int32,
    p0: Int64,
    p1: Int64,
    p2: Int64,
    p3: Int64,
    p4: Int64,
    p5: Int64,
    p6: Int64,
    p7: Int64,
) -> Int64:
    val = p0
    if idx == Int32(1):
        val = p1
    elif idx == Int32(2):
        val = p2
    elif idx == Int32(3):
        val = p3
    elif idx == Int32(4):
        val = p4
    elif idx == Int32(5):
        val = p5
    elif idx == Int32(6):
        val = p6
    elif idx == Int32(7):
        val = p7
    return val


def _qdq_launch_params(config: NVFP4QDQConfig, batched: bool) -> tuple[int, int, int]:
    if config.use_4over6 and not config.error_use_fast_math:
        return _EXACT_4OVER6_THREADS, _EXACT_4OVER6_MIN_BLOCKS_PER_SM, _EXACT_4OVER6_BLOCKS_PER_THREAD
    if batched and config.use_4over6:
        return _FAST_THREADS, _FAST_MIN_BLOCKS_PER_SM, _BATCHED_4OVER6_BLOCKS_PER_THREAD
    return _FAST_THREADS, _FAST_MIN_BLOCKS_PER_SM, _SINGLE_FAST_BLOCKS_PER_THREAD


class _NVFP4QDQKernel:
    """Single-tensor kernel processing contiguous 1x16 quantization blocks."""

    def __init__(self, is_bfloat16: bool, config: NVFP4QDQConfig, align32: bool) -> None:
        self.is_bfloat16 = is_bfloat16
        self.config = config
        self.align32 = align32
        self.threads, self.min_blocks_per_sm, self.blocks_per_thread = _qdq_launch_params(config, batched=False)

    @cute.jit
    def __call__(
        self,
        output_tensor: cute.Tensor,
        input_ptr: Int64,
        amax_ptr: Int64,
        total_blocks: Int32,
        num_ctas: Int32,
        stream,
    ) -> None:
        self.kernel(output_tensor, input_ptr, amax_ptr, total_blocks).launch(
            grid=[num_ctas, 1, 1],
            block=[self.threads, 1, 1],
            max_number_threads=[self.threads, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_sm,
            smem=0,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        output_tensor: cute.Tensor,
        input_ptr: Int64,
        amax_ptr: Int64,
        total_blocks: Int32,
    ) -> None:
        thread_idx, _, _ = cute.arch.thread_idx()
        block_idx, _, _ = cute.arch.block_idx()
        _run_qdq_cta(
            input_ptr,
            _get_base_ptr(output_tensor),
            amax_ptr,
            total_blocks,
            block_idx,
            thread_idx,
            self.threads,
            self.blocks_per_thread,
            self.config,
            self.is_bfloat16,
            self.align32,
        )


class _BatchedInlineNVFP4QDQKernel:
    """Batched 2D-grid QDQ for 2..8 equal-shape weights with zero H2D metadata copies."""

    def __init__(self, is_bfloat16: bool, config: NVFP4QDQConfig, align32: bool) -> None:
        self.is_bfloat16 = is_bfloat16
        self.config = config
        self.align32 = align32
        self.threads, self.min_blocks_per_sm, self.blocks_per_thread = _qdq_launch_params(config, batched=True)

    @cute.jit
    def __call__(
        self,
        output_buf: cute.Tensor,
        num_weights: Int32,
        blocks_per_weight: Int32,
        ctas_per_weight: Int32,
        in0: Int64,
        in1: Int64,
        in2: Int64,
        in3: Int64,
        in4: Int64,
        in5: Int64,
        in6: Int64,
        in7: Int64,
        am0: Int64,
        am1: Int64,
        am2: Int64,
        am3: Int64,
        am4: Int64,
        am5: Int64,
        am6: Int64,
        am7: Int64,
        stream,
    ) -> None:
        self.kernel(
            output_buf,
            blocks_per_weight,
            in0,
            in1,
            in2,
            in3,
            in4,
            in5,
            in6,
            in7,
            am0,
            am1,
            am2,
            am3,
            am4,
            am5,
            am6,
            am7,
        ).launch(
            grid=[ctas_per_weight, num_weights, 1],
            block=[self.threads, 1, 1],
            max_number_threads=[self.threads, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_sm,
            smem=0,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        output_buf: cute.Tensor,
        blocks_per_weight: Int32,
        in0: Int64,
        in1: Int64,
        in2: Int64,
        in3: Int64,
        in4: Int64,
        in5: Int64,
        in6: Int64,
        in7: Int64,
        am0: Int64,
        am1: Int64,
        am2: Int64,
        am3: Int64,
        am4: Int64,
        am5: Int64,
        am6: Int64,
        am7: Int64,
    ) -> None:
        thread_idx, _, _ = cute.arch.thread_idx()
        block_idx, expert_idx, _ = cute.arch.block_idx()
        in_base = _select_inline_ptr(expert_idx, in0, in1, in2, in3, in4, in5, in6, in7)
        amax_ptr = _select_inline_ptr(expert_idx, am0, am1, am2, am3, am4, am5, am6, am7)
        out_base = _get_base_ptr(output_buf) + Int64(expert_idx) * Int64(blocks_per_weight) * Int64(_FP4_BLOCK_BYTES)
        _run_qdq_cta(
            in_base,
            out_base,
            amax_ptr,
            blocks_per_weight,
            block_idx,
            thread_idx,
            self.threads,
            self.blocks_per_thread,
            self.config,
            self.is_bfloat16,
            self.align32,
        )


class _BatchedMetaNVFP4QDQKernel:
    """Batched 2D-grid QDQ for arbitrary expert counts using a device pointer table."""

    def __init__(self, is_bfloat16: bool, config: NVFP4QDQConfig, align32: bool) -> None:
        self.is_bfloat16 = is_bfloat16
        self.config = config
        self.align32 = align32
        self.threads, self.min_blocks_per_sm, self.blocks_per_thread = _qdq_launch_params(config, batched=True)

    @cute.jit
    def __call__(
        self,
        output_buf: cute.Tensor,
        meta_ptr: Int64,
        num_weights: Int32,
        blocks_per_weight: Int32,
        ctas_per_weight: Int32,
        stream,
    ) -> None:
        self.kernel(output_buf, meta_ptr, num_weights, blocks_per_weight).launch(
            grid=[ctas_per_weight, num_weights, 1],
            block=[self.threads, 1, 1],
            max_number_threads=[self.threads, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_sm,
            smem=0,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        output_buf: cute.Tensor,
        meta_ptr: Int64,
        num_weights: Int32,
        blocks_per_weight: Int32,
    ) -> None:
        thread_idx, _, _ = cute.arch.thread_idx()
        block_idx, expert_idx, _ = cute.arch.block_idx()
        in_base = _ld_global_i64(meta_ptr + Int64(expert_idx) * Int64(8))
        amax_ptr = _ld_global_i64(meta_ptr + Int64(num_weights + expert_idx) * Int64(8))
        out_base = _get_base_ptr(output_buf) + Int64(expert_idx) * Int64(blocks_per_weight) * Int64(_FP4_BLOCK_BYTES)
        _run_qdq_cta(
            in_base,
            out_base,
            amax_ptr,
            blocks_per_weight,
            block_idx,
            thread_idx,
            self.threads,
            self.blocks_per_thread,
            self.config,
            self.is_bfloat16,
            self.align32,
        )


@cute.jit
def _run_amax_cta(
    in_base: Int64,
    out_base: Int64,
    expert_idx: Int32,
    blocks_per_weight: Int32,
    block_idx: Int32,
    grid_dim_x: Int32,
    thread_idx: Int32,
    is_bfloat16: bool,
) -> None:
    stride = grid_dim_x * Int32(_AMAX_THREADS)
    block = block_idx * Int32(_AMAX_THREADS) + thread_idx
    step = stride * Int32(_AMAX_UNROLL)
    limit = blocks_per_weight - stride * Int32(_AMAX_UNROLL - 1)
    acc = Uint32(0)
    while block < limit:
        w0 = _load_v8_u32_nc(in_base + Int64(block) * Int64(_FP4_BLOCK_BYTES))
        w1 = _load_v8_u32_nc(in_base + Int64(block + stride) * Int64(_FP4_BLOCK_BYTES))
        w2 = _load_v8_u32_nc(in_base + Int64(block + stride * Int32(2)) * Int64(_FP4_BLOCK_BYTES))
        w3 = _load_v8_u32_nc(in_base + Int64(block + stride * Int32(3)) * Int64(_FP4_BLOCK_BYTES))
        acc = _max_nan_pair_u32(acc, _block_amax_nan_pair_u32(*w0, is_bfloat16), is_bfloat16)
        acc = _max_nan_pair_u32(acc, _block_amax_nan_pair_u32(*w1, is_bfloat16), is_bfloat16)
        acc = _max_nan_pair_u32(acc, _block_amax_nan_pair_u32(*w2, is_bfloat16), is_bfloat16)
        acc = _max_nan_pair_u32(acc, _block_amax_nan_pair_u32(*w3, is_bfloat16), is_bfloat16)
        block = block + step
    while block < blocks_per_weight:
        w = _load_v8_u32_nc(in_base + Int64(block) * Int64(_FP4_BLOCK_BYTES))
        acc = _max_nan_pair_u32(acc, _block_amax_nan_pair_u32(*w, is_bfloat16), is_bfloat16)
        block = block + stride

    u32_val = _pair_max_nan_to_f32_u32(acc, is_bfloat16)
    warp_max = _warp_reduce_max_u32(u32_val)
    smem = _SmemAllocator()
    s_warp = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((8,)), byte_alignment=16)
    warp_id = thread_idx >> Int32(5)
    lane_id = thread_idx & Int32(31)
    if lane_id == Int32(0):
        s_warp[warp_id] = warp_max
    cute.arch.sync_threads()
    if thread_idx == Int32(0):
        cta_max = s_warp[Int32(0)]
        for wi in cutlass.range_constexpr(1, 8):
            val = s_warp[Int32(wi)]
            if val > cta_max:
                cta_max = val
        if cta_max != Uint32(0):
            _atomic_max_f32_u32(out_base + Int64(expert_idx) * Int64(4), cta_max)


class _BatchedInlineNVFP4AmaxKernel:
    """256-bit NaN-propagating amax reduction for 1..8 equal-shape BF16/FP16 weights."""

    def __init__(self, is_bfloat16: bool) -> None:
        self.is_bfloat16 = is_bfloat16

    @cute.jit
    def __call__(
        self,
        amaxes_out: cute.Tensor,
        num_weights: Int32,
        blocks_per_weight: Int32,
        ctas_per_weight: Int32,
        in0: Int64,
        in1: Int64,
        in2: Int64,
        in3: Int64,
        in4: Int64,
        in5: Int64,
        in6: Int64,
        in7: Int64,
        stream,
    ) -> None:
        self.kernel(amaxes_out, blocks_per_weight, in0, in1, in2, in3, in4, in5, in6, in7).launch(
            grid=[ctas_per_weight, num_weights, 1],
            block=[_AMAX_THREADS, 1, 1],
            max_number_threads=[_AMAX_THREADS, 1, 1],
            min_blocks_per_mp=_AMAX_MIN_BLOCKS_PER_SM,
            smem=32,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        amaxes_out: cute.Tensor,
        blocks_per_weight: Int32,
        in0: Int64,
        in1: Int64,
        in2: Int64,
        in3: Int64,
        in4: Int64,
        in5: Int64,
        in6: Int64,
        in7: Int64,
    ) -> None:
        thread_idx, _, _ = cute.arch.thread_idx()
        block_idx, expert_idx, _ = cute.arch.block_idx()
        grid_dim_x, _, _ = cute.arch.grid_dim()
        in_base = _select_inline_ptr(expert_idx, in0, in1, in2, in3, in4, in5, in6, in7)
        _run_amax_cta(
            in_base,
            _get_base_ptr(amaxes_out),
            expert_idx,
            blocks_per_weight,
            block_idx,
            grid_dim_x,
            thread_idx,
            self.is_bfloat16,
        )


@dataclass(frozen=True)
class _NVFP4QDQSpecialization:
    """Compiled callable and its statically selected launch geometry."""

    launch: Any
    blocks_per_cta: int


_KERNEL_CACHE: dict[tuple[Any, ...], _NVFP4QDQSpecialization] = {}
_AMAX_KERNEL_CACHE: dict[tuple[Any, ...], Any] = {}


@functools.cache
def _device_info(device_index: int) -> tuple[tuple[int, int], int]:
    """Cache immutable capability and SM-count metadata outside the QAT hot path."""
    with torch.cuda.device(device_index):
        capability = torch.cuda.get_device_capability(device_index)
        multiprocessors = torch.cuda.get_device_properties(device_index).multi_processor_count
    return capability, multiprocessors


def _validate_input(x: torch.Tensor, amax: torch.Tensor) -> tuple[int, tuple[int, int], int, int, int]:
    if not x.is_cuda:
        raise ValueError("Fused NVFP4 QDQ requires a CUDA tensor.")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"Fused NVFP4 QDQ supports BF16 and FP16, got {x.dtype}.")
    if x.ndim != 2:
        raise ValueError(f"Fused NVFP4 QDQ requires a rank-2 tensor, got shape {tuple(x.shape)}.")
    if not x.is_contiguous():
        raise ValueError("Fused NVFP4 QDQ requires a contiguous tensor.")
    x_ptr = x.data_ptr()
    if x_ptr % 16 != 0:
        raise ValueError("Fused NVFP4 QDQ requires a 16-byte-aligned input tensor.")
    if x.shape[1] % _FP4_BLOCK_SIZE != 0:
        raise ValueError(f"Fused NVFP4 QDQ requires K divisible by {_FP4_BLOCK_SIZE}, got {x.shape[1]}.")
    num_elements = x.numel()
    if num_elements == 0:
        raise ValueError("Fused NVFP4 QDQ does not support empty tensors.")
    if num_elements > _INT32_MAX:
        raise ValueError(f"Fused NVFP4 QDQ supports at most {_INT32_MAX} elements, got {num_elements}.")
    if not amax.is_cuda or amax.device != x.device:
        raise ValueError("The FP32 per-tensor amax must be on the input tensor's CUDA device.")
    if amax.dtype != torch.float32 or amax.numel() != 1:
        raise TypeError("The per-tensor amax must contain exactly one FP32 value.")
    device_index = x.device.index
    if device_index is None:
        raise RuntimeError("CUDA tensor does not have a concrete device index.")
    capability, _ = _device_info(device_index)
    if capability[0] != 10:
        raise ValueError(f"Fused NVFP4 QDQ requires SM10x, got compute capability {capability}.")
    return device_index, capability, num_elements, x_ptr, amax.data_ptr()


def _compile_specialization(
    kind: str, dtype: torch.dtype, config: NVFP4QDQConfig, align32: bool
) -> _NVFP4QDQSpecialization:
    """Compile one single/batched specialization outside the steady-state path."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up fused NVFP4 QDQ before CUDA graph capture.")
    is_bfloat16 = dtype == torch.bfloat16
    element_type = cutlass.BFloat16 if is_bfloat16 else cutlass.Float16
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    align = 32 if align32 else 16

    if kind == "single":
        kernel = _NVFP4QDQKernel(is_bfloat16, config, align32)
        output_fake = cute.runtime.make_fake_compact_tensor(
            element_type, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=align
        )
        compiled = cute.compile(
            kernel, output_fake, Int64(0), Int64(0), Int32(1), Int32(1), stream_fake, options="--enable-tvm-ffi"
        )
    elif kind == "batched_inline":
        kernel = _BatchedInlineNVFP4QDQKernel(is_bfloat16, config, align32)
        output_fake = cute.runtime.make_fake_compact_tensor(
            element_type,
            (cute.sym_int(), cute.sym_int(), cute.sym_int()),
            stride_order=(2, 1, 0),
            assumed_align=align,
        )
        compiled = cute.compile(
            kernel,
            output_fake,
            Int32(1),
            Int32(1),
            Int32(1),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            stream_fake,
            options="--enable-tvm-ffi",
        )
    else:
        kernel = _BatchedMetaNVFP4QDQKernel(is_bfloat16, config, align32)
        output_fake = cute.runtime.make_fake_compact_tensor(
            element_type,
            (cute.sym_int(), cute.sym_int(), cute.sym_int()),
            stride_order=(2, 1, 0),
            assumed_align=align,
        )
        compiled = cute.compile(
            kernel,
            output_fake,
            Int64(0),
            Int32(1),
            Int32(1),
            Int32(1),
            stream_fake,
            options="--enable-tvm-ffi",
        )

    return _NVFP4QDQSpecialization(
        launch=compiled,
        blocks_per_cta=kernel.threads * kernel.blocks_per_thread,
    )


def _get_specialization(
    kind: str, capability: tuple[int, int], dtype: torch.dtype, config: NVFP4QDQConfig, align32: bool
) -> _NVFP4QDQSpecialization:
    key = (kind, capability, dtype, config, align32)
    specialization = _KERNEL_CACHE.get(key)
    if specialization is None:
        specialization = _compile_specialization(kind, dtype, config, align32)
        _KERNEL_CACHE[key] = specialization
    return specialization


def _get_amax_kernel(capability: tuple[int, int], dtype: torch.dtype) -> Any:
    key = (capability, dtype)
    compiled = _AMAX_KERNEL_CACHE.get(key)
    if compiled is not None:
        return compiled
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up fused NVFP4 amax before CUDA graph capture.")
    is_bfloat16 = dtype == torch.bfloat16
    amaxes_fake = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (cute.sym_int(),), assumed_align=4)
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    compiled = cute.compile(
        _BatchedInlineNVFP4AmaxKernel(is_bfloat16),
        amaxes_fake,
        Int32(1),
        Int32(1),
        Int32(1),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        stream_fake,
        options="--enable-tvm-ffi",
    )
    _AMAX_KERNEL_CACHE[key] = compiled
    return compiled


def _launch_fused_nvfp4_qdq(
    x: torch.Tensor,
    x_ptr: int,
    amax_ptr: int,
    config: NVFP4QDQConfig,
    capability: tuple[int, int],
    num_elements: int,
) -> torch.Tensor:
    """Launch on the current CUDA device with cached static dispatch."""
    output = torch.empty_like(x)
    align32 = ((x_ptr | output.data_ptr()) & 31) == 0
    specialization = _get_specialization("single", capability, x.dtype, config, align32)
    total_blocks = num_elements // _FP4_BLOCK_SIZE
    blocks_per_cta = specialization.blocks_per_cta
    num_ctas = (total_blocks + blocks_per_cta - 1) // blocks_per_cta
    specialization.launch(output, x_ptr, amax_ptr, total_blocks, num_ctas)
    return output


def _launch_batched_inline_chunk(
    launch: Any,
    output_buf: torch.Tensor,
    in_ptrs: Sequence[int],
    amax_ptrs: Sequence[int],
    blocks_per_weight: int,
    ctas_per_weight: int,
) -> None:
    count = len(in_ptrs)
    pad = _INLINE_BATCH_MAX - count
    if pad:
        in_args = (*in_ptrs, *(0,) * pad)
        am_args = (*amax_ptrs, *(0,) * pad)
    else:
        in_args = tuple(in_ptrs)
        am_args = tuple(amax_ptrs)
    launch(output_buf, count, blocks_per_weight, ctas_per_weight, *in_args, *am_args)


@dataclass(slots=True)
class _NVFP4QDQBatchPlan:
    """Validated homogeneous batch metadata reused across immutable-weight forwards."""

    num_weights: int
    shape: tuple[int, int]
    out_shape: tuple[int, int, int]
    blocks_per_weight: int
    dtype: torch.dtype
    device: torch.device
    device_index: int
    capability: tuple[int, int]
    in_ptrs: tuple[int, ...]
    amax_ptrs: tuple[int, ...]
    amaxes: tuple[torch.Tensor, ...]
    align32_inputs: bool
    inline_args: tuple[int, ...] | None
    meta_dev: torch.Tensor | None
    meta_ptr: int
    bound_config: NVFP4QDQConfig | None = None
    bound_align32: bool = False
    bound_kind: str = ""
    bound_launch: Any = None
    bound_ctas_per_weight: int = 0


def _try_build_batch_plan(
    xs: Sequence[torch.Tensor],
    amaxes: Sequence[torch.Tensor],
    *,
    build_meta_dev: bool = False,
) -> _NVFP4QDQBatchPlan | None:
    """Validate whether ``xs`` and ``amaxes`` qualify for the single-launch batched kernel."""
    num_weights = len(xs)
    if num_weights < 2 or num_weights > _CUDA_GRID_Y_MAX or len(amaxes) != num_weights:
        return None
    first = xs[0]
    if not first.is_cuda or first.dtype not in (torch.bfloat16, torch.float16) or first.ndim != 2:
        return None
    m, k = first.shape
    if k % _FP4_BLOCK_SIZE != 0:
        return None
    num_elements = m * k
    if num_elements == 0 or num_elements > _INT32_MAX:
        return None
    shape = (m, k)
    size_obj = first.shape
    device = first.device
    device_index = device.index
    if device_index is None:
        return None
    capability, _ = _device_info(device_index)
    if capability[0] != 10:
        return None
    dtype = first.dtype

    in_ptrs: list[int] = []
    amax_ptrs: list[int] = []
    ptr_or = 0
    for x, amax in zip(xs, amaxes, strict=True):
        if (
            not x.is_cuda
            or x.get_device() != device_index
            or x.dtype is not dtype
            or x.shape != size_obj
            or not x.is_contiguous()
        ):
            return None
        x_ptr = x.data_ptr()
        if x_ptr & 15:
            return None
        if (
            not amax.is_cuda
            or amax.get_device() != device_index
            or amax.dtype is not torch.float32
            or amax.numel() != 1
        ):
            return None
        in_ptrs.append(x_ptr)
        amax_ptrs.append(amax.data_ptr())
        ptr_or |= x_ptr

    in_ptrs_tuple = tuple(in_ptrs)
    amax_ptrs_tuple = tuple(amax_ptrs)
    inline_args: tuple[int, ...] | None = None
    if num_weights <= _INLINE_BATCH_MAX:
        pad = _INLINE_BATCH_MAX - num_weights
        if pad:
            inline_args = (*in_ptrs_tuple, *(0,) * pad, *amax_ptrs_tuple, *(0,) * pad)
        else:
            inline_args = (*in_ptrs_tuple, *amax_ptrs_tuple)

    meta_dev: torch.Tensor | None = None
    meta_ptr = 0
    if build_meta_dev and num_weights > _INLINE_BATCH_MAX:
        if torch.cuda.current_device() == device_index:
            if not torch.cuda.is_current_stream_capturing():
                meta_dev = torch.tensor([*in_ptrs_tuple, *amax_ptrs_tuple], dtype=torch.int64, device=device)
                meta_ptr = meta_dev.data_ptr()
        else:
            with torch.cuda.device(device_index):
                if not torch.cuda.is_current_stream_capturing():
                    meta_dev = torch.tensor([*in_ptrs_tuple, *amax_ptrs_tuple], dtype=torch.int64, device=device)
                    meta_ptr = meta_dev.data_ptr()

    return _NVFP4QDQBatchPlan(
        num_weights=num_weights,
        shape=shape,
        out_shape=(num_weights, m, k),
        blocks_per_weight=num_elements // _FP4_BLOCK_SIZE,
        dtype=dtype,
        device=device,
        device_index=device_index,
        capability=capability,
        in_ptrs=in_ptrs_tuple,
        amax_ptrs=amax_ptrs_tuple,
        amaxes=tuple(amaxes),
        align32_inputs=(ptr_or & 31) == 0,
        inline_args=inline_args,
        meta_dev=meta_dev,
        meta_ptr=meta_ptr,
    )


def _launch_plan_current_device(
    plan: _NVFP4QDQBatchPlan,
    config: NVFP4QDQConfig,
    *,
    materialize_meta: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Launch batched QDQ on the already-active CUDA device using cached specialization state."""
    if materialize_meta and plan.meta_ptr == 0 and plan.num_weights > _INLINE_BATCH_MAX:
        if not torch.cuda.is_current_stream_capturing():
            meta_dev = torch.tensor([*plan.in_ptrs, *plan.amax_ptrs], dtype=torch.int64, device=plan.device)
            plan.meta_dev = meta_dev
            plan.meta_ptr = meta_dev.data_ptr()
            plan.bound_config = None

    output_buf = torch.empty(plan.out_shape, dtype=plan.dtype, device=plan.device)
    align32 = plan.align32_inputs and ((output_buf.data_ptr() & 31) == 0)

    if plan.bound_config == config and plan.bound_align32 == align32:
        kind = plan.bound_kind
        launch = plan.bound_launch
        ctas_per_weight = plan.bound_ctas_per_weight
    else:
        if plan.inline_args is not None:
            kind = "batched_inline"
        elif plan.meta_ptr != 0:
            kind = "batched_meta"
        else:
            kind = "batched_chunked"
        spec_kind = "batched_inline" if kind == "batched_chunked" else kind
        specialization = _get_specialization(spec_kind, plan.capability, plan.dtype, config, align32)
        launch = specialization.launch
        blocks_per_cta = specialization.blocks_per_cta
        ctas_per_weight = (plan.blocks_per_weight + blocks_per_cta - 1) // blocks_per_cta
        plan.bound_config = config
        plan.bound_align32 = align32
        plan.bound_kind = kind
        plan.bound_launch = launch
        plan.bound_ctas_per_weight = ctas_per_weight

    if kind == "batched_inline":
        launch(output_buf, plan.num_weights, plan.blocks_per_weight, ctas_per_weight, *plan.inline_args)
    elif kind == "batched_meta":
        launch(output_buf, plan.meta_ptr, plan.num_weights, plan.blocks_per_weight, ctas_per_weight)
    else:
        in_ptrs = plan.in_ptrs
        amax_ptrs = plan.amax_ptrs
        num_weights = plan.num_weights
        blocks_per_weight = plan.blocks_per_weight
        for start in range(0, num_weights, _INLINE_BATCH_MAX):
            end = min(start + _INLINE_BATCH_MAX, num_weights)
            _launch_batched_inline_chunk(
                launch,
                output_buf[start:end],
                in_ptrs[start:end],
                amax_ptrs[start:end],
                blocks_per_weight,
                ctas_per_weight,
            )

    return output_buf.unbind(0)


def _launch_plan_on_device(
    plan: _NVFP4QDQBatchPlan,
    config: NVFP4QDQConfig,
    *,
    materialize_meta: bool = False,
) -> tuple[torch.Tensor, ...]:
    if torch.cuda.current_device() == plan.device_index:
        return _launch_plan_current_device(plan, config, materialize_meta=materialize_meta)
    with torch.cuda.device(plan.device_index):
        return _launch_plan_current_device(plan, config, materialize_meta=materialize_meta)


def _compute_amaxes_cute_dsl(xs: Sequence[torch.Tensor]) -> list[torch.Tensor] | None:
    """Fast 256-bit batched amax for homogeneous 32-byte-aligned SM10x BF16/FP16 tensors."""
    num_weights = len(xs)
    if num_weights == 0 or num_weights > _CUDA_GRID_Y_MAX:
        return None
    first = xs[0]
    if not first.is_cuda or first.dtype not in (torch.bfloat16, torch.float16):
        return None
    num_elements = first.numel()
    if num_elements == 0 or num_elements % _FP4_BLOCK_SIZE != 0 or num_elements > _INT32_MAX:
        return None
    device = first.device
    device_index = device.index
    if device_index is None:
        return None
    capability, multiprocessors = _device_info(device_index)
    if capability[0] != 10:
        return None
    dtype = first.dtype

    in_ptrs: list[int] = []
    for x in xs:
        if (
            not x.is_cuda
            or x.get_device() != device_index
            or x.dtype is not dtype
            or x.numel() != num_elements
            or not x.is_contiguous()
        ):
            return None
        ptr = x.data_ptr()
        if ptr & 31:
            return None
        in_ptrs.append(ptr)

    blocks_per_weight = num_elements // _FP4_BLOCK_SIZE

    def _run() -> list[torch.Tensor]:
        amaxes_out = torch.zeros(num_weights, dtype=torch.float32, device=device)
        kernel_fn = _get_amax_kernel(capability, dtype)
        for start in range(0, num_weights, _INLINE_BATCH_MAX):
            end = min(start + _INLINE_BATCH_MAX, num_weights)
            chunk = in_ptrs[start:end]
            chunk_len = len(chunk)
            ctas_per_weight = max(
                1,
                min(
                    (blocks_per_weight + _AMAX_THREADS - 1) // _AMAX_THREADS,
                    (multiprocessors * _AMAX_MIN_BLOCKS_PER_SM + chunk_len - 1) // chunk_len,
                ),
            )
            pad = _INLINE_BATCH_MAX - chunk_len
            ptr_args = (*chunk, *(0,) * pad) if pad else tuple(chunk)
            target = amaxes_out if chunk_len == num_weights else amaxes_out[start:end]
            kernel_fn(target, chunk_len, blocks_per_weight, ctas_per_weight, *ptr_args)
        return list(amaxes_out.unbind(0))

    if torch.cuda.current_device() == device_index:
        return _run()
    with torch.cuda.device(device_index):
        return _run()


def compute_nvfp4_amax(x: torch.Tensor) -> torch.Tensor:
    """Compute the TE-compatible FP32 per-tensor amax with PyTorch or fast SM10x kernel."""
    if x.numel() == 0:
        raise ValueError("Cannot compute NVFP4 amax for an empty tensor.")
    fast = _compute_amaxes_cute_dsl((x,))
    if fast is not None:
        return fast[0]
    return torch.linalg.vector_norm(x.detach(), ord=float("inf"), dtype=torch.float32)


def compute_nvfp4_amaxes(xs: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Compute TE-compatible FP32 per-tensor amaxes, batching homogeneous CUDA tensors."""
    if not xs:
        return []
    for x in xs:
        if x.numel() == 0:
            raise ValueError("Cannot compute NVFP4 amax for an empty tensor.")
    fast = _compute_amaxes_cute_dsl(xs)
    if fast is not None:
        return fast
    if len(xs) == 1:
        return [torch.linalg.vector_norm(xs[0].detach(), ord=float("inf"), dtype=torch.float32)]
    first = xs[0]
    if first.is_cuda and all(x.is_cuda and x.device == first.device and x.dtype == first.dtype for x in xs[1:]):
        return list(
            torch._foreach_norm(
                [x.detach() for x in xs],
                ord=float("inf"),
                dtype=torch.float32,
            )
        )
    return [torch.linalg.vector_norm(x.detach(), ord=float("inf"), dtype=torch.float32) for x in xs]


def fused_nvfp4_qdq(x: torch.Tensor, amax: torch.Tensor, config: NVFP4QDQConfig | None = None) -> torch.Tensor:
    """Run register-resident NVFP4 QDQ and return a detached high-precision tensor."""
    if config is None:
        config = current_nvfp4_qdq_config()
    device_index, capability, num_elements, x_ptr, amax_ptr = _validate_input(x, amax)

    if torch.cuda.current_device() == device_index:
        return _launch_fused_nvfp4_qdq(x, x_ptr, amax_ptr, config, capability, num_elements)
    with torch.cuda.device(device_index):
        return _launch_fused_nvfp4_qdq(x, x_ptr, amax_ptr, config, capability, num_elements)


def fused_nvfp4_qdq_list(
    xs: Sequence[torch.Tensor],
    amaxes: Sequence[torch.Tensor],
    config: NVFP4QDQConfig | None = None,
) -> list[torch.Tensor]:
    """Run register-resident NVFP4 QDQ across a sequence of rank-2 weights in one batched launch."""
    if len(xs) != len(amaxes):
        raise ValueError(f"Expected equal counts of weights and amaxes, got {len(xs)} and {len(amaxes)}.")
    if not xs:
        return []
    if config is None:
        config = current_nvfp4_qdq_config()
    if len(xs) == 1:
        return [fused_nvfp4_qdq(xs[0], amaxes[0], config)]
    plan = _try_build_batch_plan(xs, amaxes, build_meta_dev=False)
    if plan is not None:
        return list(_launch_plan_on_device(plan, config))
    return [fused_nvfp4_qdq(x, amax, config) for x, amax in zip(xs, amaxes, strict=True)]


class _FusedNVFP4QDQSTE(torch.autograd.Function):
    """Identity backward around the non-differentiable fused QDQ kernel."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, amax: torch.Tensor, config: NVFP4QDQConfig) -> torch.Tensor:
        """Apply fused QDQ in the STE forward pass."""
        del ctx
        return fused_nvfp4_qdq(x, amax, config)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        """Propagate the weight gradient through fake quantization unchanged."""
        del ctx
        return grad_output, None, None


class _FusedNVFP4QDQListSTE(torch.autograd.Function):
    """Single identity-STE autograd node for a batch of discrete weights."""

    @staticmethod
    def forward(
        ctx: Any,
        config: NVFP4QDQConfig,
        plan: _NVFP4QDQBatchPlan,
        all_require_grad: bool,
        materialize_meta: bool,
        *weights: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Apply batched fused QDQ in one kernel launch and one autograd node."""
        outputs = _launch_plan_on_device(plan, config, materialize_meta=materialize_meta)
        if not all_require_grad:
            non_diff = tuple(out for weight, out in zip(weights, outputs, strict=True) if not weight.requires_grad)
            if non_diff:
                ctx.mark_non_differentiable(*non_diff)
        return outputs

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None) -> tuple[Any, ...]:
        """Propagate all expert weight gradients through fake quantization unchanged."""
        del ctx
        return (None, None, None, None, *grad_outputs)


def _attach_main_grads(xs: Sequence[torch.Tensor], outputs: list[torch.Tensor]) -> list[torch.Tensor]:
    for x, output in zip(xs, outputs, strict=True):
        if hasattr(x, "main_grad"):  # config-access-exempt: main_grad is optional backend-attached tensor metadata
            output.main_grad = x.main_grad
    return outputs


def _fake_nvfp4_quantization_ste_from_plan(
    xs: Sequence[torch.Tensor],
    config: NVFP4QDQConfig,
    plan: _NVFP4QDQBatchPlan,
    *,
    is_cache_hit: bool = False,
) -> list[torch.Tensor]:
    """Execute batched STE/no_grad QDQ from a pre-validated ``_NVFP4QDQBatchPlan``."""
    if torch.is_grad_enabled():
        any_grad = False
        all_grad = True
        for x in xs:
            if x.requires_grad:
                any_grad = True
            else:
                all_grad = False
        if any_grad:
            outputs = list(_FusedNVFP4QDQListSTE.apply(config, plan, all_grad, is_cache_hit, *xs))
            return _attach_main_grads(xs, outputs)
    outputs = list(_launch_plan_on_device(plan, config, materialize_meta=is_cache_hit))
    return _attach_main_grads(xs, outputs)


def fake_nvfp4_quantization_ste(
    x: torch.Tensor,
    config: NVFP4QDQConfig | None = None,
    *,
    amax: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply fused NVFP4 QDQ in forward and the straight-through estimator in backward."""
    if config is None:
        config = current_nvfp4_qdq_config()
    if amax is None:
        amax = compute_nvfp4_amax(x)
    if torch.is_grad_enabled() and x.requires_grad:
        output = _FusedNVFP4QDQSTE.apply(x, amax, config)
    else:
        output = fused_nvfp4_qdq(x, amax, config)
    if hasattr(x, "main_grad"):  # config-access-exempt: main_grad is optional backend-attached tensor metadata
        output.main_grad = x.main_grad
    return output


def fake_nvfp4_quantization_ste_list(
    xs: Sequence[torch.Tensor],
    config: NVFP4QDQConfig | None = None,
    *,
    amaxes: Sequence[torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    """Apply batched fused NVFP4 QDQ with a single STE autograd node over a weight list."""
    if not xs:
        return []
    if config is None:
        config = current_nvfp4_qdq_config()
    if amaxes is None:
        amaxes = compute_nvfp4_amaxes(xs)
    elif len(amaxes) != len(xs):
        raise ValueError(f"Expected equal counts of weights and amaxes, got {len(xs)} and {len(amaxes)}.")
    if len(xs) == 1:
        return [fake_nvfp4_quantization_ste(xs[0], config, amax=amaxes[0])]
    plan = _try_build_batch_plan(xs, amaxes, build_meta_dev=False)
    if plan is not None:
        return _fake_nvfp4_quantization_ste_from_plan(xs, config, plan)
    return [fake_nvfp4_quantization_ste(x, config, amax=amax) for x, amax in zip(xs, amaxes, strict=True)]


__all__ = [
    "NVFP4QDQConfig",
    "NVFP4QDQErrorMode",
    "compute_nvfp4_amax",
    "compute_nvfp4_amaxes",
    "current_nvfp4_qdq_config",
    "fake_nvfp4_quantization_ste",
    "fake_nvfp4_quantization_ste_list",
    "fused_nvfp4_qdq",
    "fused_nvfp4_qdq_list",
]
