"""The quantizers of DeepSeek's reference `kernel.py` (`act_quant`, `fp4_act_quant`), as exact
quant-dequant functions.

They define the model's persistent state formats and the reference activation profile:

| Use | Block | Element | Scale | Function |
|---|---|---|---|---|
| SWA KV rows; reference FP8 activations | 32 | E4M3 | UE8M0, 2^ceil(log2(max(amax, 1e-4) / 448)) | `fp8_ue8m0` |
| Main compressed KV rows | 16 | E2M1 | E4M3, e4m3(max(amax, 6*2^-9) / 6) | `fp4_e4m3` |
| Index K and index Q | 32 | E2M1 | UE8M0, 2^ceil(log2(max(amax, 6*2^-126) / 6)) | `fp4_ue8m0` |

Rounding (plan Q1, answered from `kernel.py` at revision 08c8657f). The tilelang kernels compute
in FP32: amax is the FP32 absolute maximum of the block, the floor and the reciprocal constants
(1/448, 1/6) are FP32 values, the product (or the quotient amax / 6) is rounded to FP32, and a
power-of-two scale is 2^(e - 127 + [mantissa != 0]) from the IEEE bits of that FP32 value, which is
ceil(log2) for every normal value. Elements are x / s in FP32, clamped to the element range
(+-448, +-6) before the cast, so element saturation never triggers. The casts round to nearest,
ties to even, and saturate finite values: tilelang's `fp8_e4_t` is CUTLASS's `float_e4m3_t`,
whose float conversion is `cvt.rn.satfinite.e4m3x2.f32`, and its float-to-E2M1 conversion is
`__nv_cvt_float_to_fp4(x, __NV_E2M1, cudaRoundNearest)` (tilelang `src/tl_templates/cuda`, CUTLASS
`include/cutlass/float8.h`, both read at their main branches on 2026-11-29); the E4M3 scale cast
therefore saturates at 448. The power-of-two scales are exact in UE8M0, so their cast is exact.
Dequantization is code * s, exact in FP32 and FP64.

Inputs are taken as FP32 (the reference's inputs are BF16, held in FP32 inside the kernel), so the
scale and code choices are exactly the reference's for FP32 inputs. Outputs are float64.
"""

import numpy as np

E4M3_MAX = 448.0
E2M1_MAX = 6.0
_F32 = np.float32


def round_e4m3(x) -> np.ndarray:
    """Round float values to E4M3FN (bias 7, 3 mantissa bits, no infinities, max 448) by round to
    nearest, ties to even, saturating finite values at +-448."""
    x = np.asarray(x, dtype=np.float64)
    a = np.abs(x)
    with np.errstate(divide="ignore"):
        e = np.floor(np.log2(np.where(a > 0, a, 1.0)))
    quantum = np.exp2(np.maximum(e, -6.0) - 3.0)  # subnormal step 2^-9 below 2^-6
    r = np.round(a / quantum) * quantum  # np.round is round-half-even
    return np.copysign(np.minimum(r, E4M3_MAX), x)


def round_e2m1(x) -> np.ndarray:
    """Round float values in [-6, 6] to E2M1 ({0, 0.5, 1, 1.5, 2, 3, 4, 6}) by round to nearest,
    ties to even (an even code is an even multiple of the binade's quantum)."""
    x = np.asarray(x, dtype=np.float64)
    a = np.abs(x)
    quantum = np.where(a < 2.0, 0.5, np.where(a < 4.0, 1.0, 2.0))
    r = np.round(a / quantum) * quantum
    return np.copysign(np.minimum(r, E2M1_MAX), x)


def _pow2_ceil_scale(amax32: np.ndarray, inv: np.float32) -> np.ndarray:
    """2^ceil(log2(fl32(amax * inv))) by the reference's IEEE bit rule."""
    v = (amax32 * inv).astype(_F32)
    bits = v.view(np.uint32)
    exponent = ((bits >> 23) & 0xFF).astype(np.int64) - 127 + ((bits & 0x7FFFFF) != 0)
    return np.exp2(exponent.astype(np.float64))


def _blocked(x, block):
    x32 = np.asarray(x, dtype=np.float64).astype(_F32)
    if x32.shape[-1] % block:
        raise ValueError(f"last dimension {x32.shape[-1]} is not a multiple of {block}")
    return x32.reshape(*x32.shape[:-1], x32.shape[-1] // block, block)


def fp8_ue8m0(x, block: int = 32) -> np.ndarray:
    """`act_quant(x, block, "ue8m0", inplace=True)`: E4M3 elements with a power-of-two scale per
    `block` along the last dimension; returns the dequantized values."""
    xb = _blocked(x, block)
    amax = np.maximum(np.abs(xb).max(axis=-1, keepdims=True), _F32(1e-4))
    s = _pow2_ceil_scale(amax, _F32(1.0 / E4M3_MAX))
    q = np.clip(xb.astype(np.float64) / s, -E4M3_MAX, E4M3_MAX)  # exact: s is a power of two
    return (round_e4m3(q) * s).reshape(np.shape(x))


def fp4_ue8m0(x, block: int = 32) -> np.ndarray:
    """`fp4_act_quant(x, block, inplace=True)` with UE8M0 scales (MXFP4): the index K and Q codec."""
    xb = _blocked(x, block)
    amax = np.maximum(np.abs(xb).max(axis=-1, keepdims=True), _F32(E2M1_MAX * 2.0**-126))
    s = _pow2_ceil_scale(amax, _F32(1.0 / E2M1_MAX))
    q = np.clip(xb.astype(np.float64) / s, -E2M1_MAX, E2M1_MAX)
    return (round_e2m1(q) * s).reshape(np.shape(x))


def fp4_e4m3(x, block: int = 16) -> np.ndarray:
    """`fp4_act_quant(x, block, inplace=True, scale_dtype=e4m3)`: the main compressed-KV codec,
    E2M1 elements with an E4M3 scale per 16 and no global scale."""
    xb = _blocked(x, block)
    amax = np.maximum(np.abs(xb).max(axis=-1, keepdims=True), _F32(E2M1_MAX * 2.0**-9))
    s = round_e4m3((amax / _F32(E2M1_MAX)).astype(_F32))
    q = (xb / s.astype(_F32)).astype(_F32).astype(np.float64)  # FP32 quotient, as the kernel
    q = np.clip(q, -E2M1_MAX, E2M1_MAX)
    return (round_e2m1(q) * s).reshape(np.shape(x))
