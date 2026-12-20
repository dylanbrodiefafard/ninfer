#pragma once

// The power-of-two FP8 group rule shared by the MXFP8 activation quantizer (Linear A8) and the DSA
// FP8 KV codec: a group of values with largest magnitude amax takes the scale 2^e with
// e = ceil(log2(amax / 448)), stored as the UE8M0 byte e + 127, and every value becomes the E4M3
// code of x / 2^e rounded to nearest even with saturation to +-448.

#include <cuda_fp8.h>

#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr float kE4m3Max = 448.0F;
inline constexpr int kUe8m0Bias = 127;

// The group's power-of-two exponent: ceil(log2(amax / 448)) from the exact frexp of the FP32
// quotient, 0 for an all-zero group, clamped below at -127 so 2^e is a UE8M0 scale. The quotient of
// a BF16 or FP32 amax by 448 is a power of two only when it is exact, so its rounding never moves
// the ceiling. A finite amax gives e <= 120, so the byte never reaches 0xFF (the UE8M0 NaN).
__device__ __forceinline__ int ue8m0_group_exponent(float amax) {
    if (amax == 0.0F) { return 0; }
    int exponent         = 0;
    const float mantissa = frexpf(amax / kE4m3Max, &exponent); // in [0.5, 1)
    if (mantissa == 0.5F) { --exponent; }
    return max(exponent, -kUe8m0Bias);
}

// Four values' E4M3 codes at exponent e, packed in ascending byte order. ldexpf rounds x / 2^e
// correctly, as the model's FP32 division does; the quotient is inexact only when it is
// FP32-subnormal, far below the smallest E4M3 code.
__device__ __forceinline__ std::uint32_t encode_e4m3x4(const float (&x)[4], int exponent) {
    std::uint32_t codes = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_fp8_storage_t code =
            __nv_cvt_float_to_fp8(ldexpf(x[i], -exponent), __NV_SATFINITE, __NV_E4M3);
        codes |= static_cast<std::uint32_t>(code) << (8 * i);
    }
    return codes;
}

// 2^(byte - 127), exact (a normal or subnormal FP32 power of two).
__device__ __forceinline__ float ue8m0_scale(std::uint32_t byte) {
    return ldexpf(1.0F, static_cast<int>(byte & 0xFFU) - kUe8m0Bias);
}

} // namespace ninfer::ops::detail
