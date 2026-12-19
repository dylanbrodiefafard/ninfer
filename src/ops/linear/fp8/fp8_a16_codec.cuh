#pragma once

// Exact E4M3-to-BF16 operand widening shared by the small-T and GEMM A16 routes, and the two
// represented weight scales those routes apply.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <type_traits>

namespace ninfer::ops::detail {

union Fp8A16PairBits {
    __nv_bfloat162 pair;
    unsigned bits;
};

__device__ __forceinline__ unsigned fp8_e4m3x2_to_bf16x2_bits(unsigned packed) {
    __nv_fp8x2_e4m3 fp8;
    fp8.__x                 = static_cast<std::uint16_t>(packed);
    const __half2 half_pair = static_cast<__half2>(fp8);
    Fp8A16PairBits result;
    result.pair = __halves2bfloat162(__nv_bfloat16(__low2half(half_pair)),
                                     __nv_bfloat16(__high2half(half_pair)));
    return result.bits;
}

// FP8_E4M3FN_ROW_BF16S: one BF16 multiplier per output row, applied once to the FP32 dot product.
struct Fp8RowScales {
    const __nv_bfloat16* row_scales;
};

// FP8_E4M3FN_G32_UE8M0: one UE8M0 byte per output row and 32 columns, [N,K/32] row-major, applied
// while each code widens to its BF16 operand. A byte b represents 2^(b-127); for b in [10,246]
// every E4M3FN value times it is a normal BF16 (the smallest subnormal code 2^-9 stays at or above
// 2^-117, and 448 times 2^119 is finite), so the widened operand is the exact weight.
struct Fp8GroupScales {
    const std::uint8_t* scales;
};

template <class Scales>
inline constexpr bool kFp8GroupScaled = std::is_same_v<Scales, Fp8GroupScales>;

// Multiplies both BF16 lanes of `widened` by 2^(byte-127), the BF16 whose exponent field is
// `byte`; the product of a power of two is exact for the byte range above.
__device__ __forceinline__ unsigned fp8_scale_bf16x2_bits(unsigned widened, std::uint8_t byte) {
    const unsigned scale = static_cast<unsigned>(byte) << 7;
    Fp8A16PairBits value;
    value.bits = widened;
    Fp8A16PairBits multiplier;
    multiplier.bits = scale | (scale << 16);
    value.pair      = __hmul2(value.pair, multiplier.pair);
    return value.bits;
}

__device__ __forceinline__ int fp8_a16_shared_col_64(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

} // namespace ninfer::ops::detail
