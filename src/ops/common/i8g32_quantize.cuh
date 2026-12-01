#pragma once

// ninfer::ops::detail - device form of the I8G32 activation codec
// (include/ninfer/ops/i8g32_activation.h), shared by `i8g32_quantize` and every producer that
// fuses the quantizer into its epilogue, so all of them emit identical bytes.

#include <cstdint>

namespace ninfer::ops::detail {

// The quantized form of one 32-row group as a quad holds it: lane q (= lane % 4) of the quad owns
// rows 8 q .. 8 q + 7 of the group.
struct I8G32QuadGroup {
    std::uint32_t codes[2]; // rows 8 q .. 8 q + 3 in codes[0], 8 q + 4 .. 8 q + 7 in codes[1]
    float scale;            // the group's scale, identical in the four lanes
    float scaled_sum;       // the group's scaled_sum, identical in the four lanes
};

// One code of a finite FP32 value at the group's rounded scale.
__device__ __forceinline__ int i8g32_code(float v, float scale) {
    if (scale == 0.0F) { return 0; }
    return min(127, max(-127, __float2int_rn(__fdiv_rn(v, scale))));
}

// Quantizes the eight FP32 values `v` that this lane holds of a group spread over the four lanes
// of an aligned quad (lanes 4 j .. 4 j + 3). Every lane of the warp must call it convergently
// (the reduction uses full-warp shuffles); lanes without data pass zeros and ignore the result.
// Values must be finite.
__device__ __forceinline__ I8G32QuadGroup i8g32_quantize_quad(const float (&v)[8]) {
    constexpr unsigned kFullWarp = 0xffffffffU;
    float amax                   = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(v[i])); }
    amax = fmaxf(amax, __shfl_xor_sync(kFullWarp, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(kFullWarp, amax, 2));

    I8G32QuadGroup out{};
    out.scale    = __fdiv_rn(amax, 127.0F);
    int code_sum = 0;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        std::uint32_t packed = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            // |v| <= amax and scale = RN(amax / 127), so |v / scale| stays below 127.5 except for
            // subnormal scales, where the clamp keeps the code in range.
            const int code = i8g32_code(v[4 * half + i], out.scale);
            code_sum += code;
            packed |= (static_cast<std::uint32_t>(code) & 0xffU) << (8 * i);
        }
        out.codes[half] = packed;
    }
    code_sum += __shfl_xor_sync(kFullWarp, code_sum, 1);
    code_sum += __shfl_xor_sync(kFullWarp, code_sum, 2);
    // |code_sum| <= 32 * 127, exact in FP32, so the product rounds once.
    out.scaled_sum = __fmul_rn(out.scale, static_cast<float>(code_sum));
    return out;
}

} // namespace ninfer::ops::detail
