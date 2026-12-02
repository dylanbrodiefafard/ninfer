#pragma once

// ninfer::ops - FP32 RMSNorm into the I8G32 activation and/or BF16 (rmsnorm_i8g32).
//
// Mapping: one CTA per column (grid-stride over columns), D / 8 threads; thread i owns rows
// 8 i .. 8 i + 7 (two 16-byte loads), so the aligned quad 4 g .. 4 g + 3 holds 32-row group g in
// the layout of i8g32_quantize_quad. The sum of squares reduces per warp by xor shuffles, then
// thread 0 sums the per-warp partials of shared memory (warp_sums[D / 256]) in ascending order and
// publishes the scale through shared memory. Barriers: after the partials are stored, after the
// scale is stored, and before the next column reuses warp_sums. Requires D a multiple of 256 in
// [256, 8192] (whole warps, at most 1024 threads) and 16-byte-aligned x, weight and BF16 output.

#include "ops/common/rms_i8g32.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kRmsnormI8g32MaxWarps = 32;

__global__ void __launch_bounds__(1024)
    rmsnorm_i8g32_kernel(const float* __restrict__ x, const float* __restrict__ weight, float eps,
                         std::int32_t dim, std::int32_t columns, std::uint8_t* __restrict__ codes,
                         float2* __restrict__ params, std::int64_t capacity,
                         __nv_bfloat16* __restrict__ bf16) {
    __shared__ float warp_sums[kRmsnormI8g32MaxWarps];
    __shared__ float scale;
    const int thread = static_cast<int>(threadIdx.x);
    const int warps  = dim / 256;
    const int first  = 8 * thread;
    float gain[8];
    rms_i8g32_load8(weight + first, gain);
    for (std::int32_t t = static_cast<std::int32_t>(blockIdx.x); t < columns;
         t += static_cast<std::int32_t>(gridDim.x)) {
        const auto base = static_cast<std::int64_t>(t) * dim;
        float v[8];
        rms_i8g32_load8(x + base + first, v);
        const float squares = rms_i8g32_warp_squares(v);
        if ((thread & 31) == 0) { warp_sums[thread >> 5] = squares; }
        __syncthreads();
        if (thread == 0) {
            float total = 0.0F;
            for (int w = 0; w < warps; ++w) { total += warp_sums[w]; }
            scale = rsqrtf(total / static_cast<float>(dim) + eps);
        }
        __syncthreads();
        const std::int64_t slot = static_cast<std::int64_t>(thread >> 2) * capacity + t;
        rms_i8g32_store(v, gain, scale, first, codes, params, slot,
                        bf16 != nullptr ? bf16 + base : nullptr);
        __syncthreads();
    }
}

} // namespace ninfer::ops
