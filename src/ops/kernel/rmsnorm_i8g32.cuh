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

#include "ops/common/i8g32_quantize.cuh"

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
    constexpr unsigned kFull = 0xffffffffU;
    const int thread         = static_cast<int>(threadIdx.x);
    const int warps          = dim / 256;
    const int first          = 8 * thread;
    const float4 w0          = reinterpret_cast<const float4*>(weight + first)[0];
    const float4 w1          = reinterpret_cast<const float4*>(weight + first)[1];
    const float gain[8]      = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    for (std::int32_t t = static_cast<std::int32_t>(blockIdx.x); t < columns;
         t += static_cast<std::int32_t>(gridDim.x)) {
        const float* column = x + static_cast<std::int64_t>(t) * dim + first;
        const float4 a      = reinterpret_cast<const float4*>(column)[0];
        const float4 b      = reinterpret_cast<const float4*>(column)[1];
        float v[8]          = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float squares       = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) { squares = fmaf(v[i], v[i], squares); }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            squares += __shfl_xor_sync(kFull, squares, offset);
        }
        if ((thread & 31) == 0) { warp_sums[thread >> 5] = squares; }
        __syncthreads();
        if (thread == 0) {
            float total = 0.0F;
            for (int w = 0; w < warps; ++w) { total += warp_sums[w]; }
            scale = rsqrtf(total / static_cast<float>(dim) + eps);
        }
        __syncthreads();
        const float s = scale;
#pragma unroll
        for (int i = 0; i < 8; ++i) { v[i] = v[i] * s * gain[i]; }
        if (bf16 != nullptr) {
            uint4 packed;
            auto* out = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
            for (int i = 0; i < 4; ++i) { out[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]); }
            *reinterpret_cast<uint4*>(bf16 + static_cast<std::int64_t>(t) * dim + first) = packed;
        }
        if (codes != nullptr) {
            const detail::I8G32QuadGroup group = detail::i8g32_quantize_quad(v);
            const std::int64_t slot = static_cast<std::int64_t>(thread >> 2) * capacity + t;
            reinterpret_cast<uint2*>(codes)[slot * 4 + (thread & 3)] =
                make_uint2(group.codes[0], group.codes[1]);
            if ((thread & 3) == 0) { params[slot] = make_float2(group.scale, group.scaled_sum); }
        }
        __syncthreads();
    }
}

} // namespace ninfer::ops
