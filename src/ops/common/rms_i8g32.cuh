#pragma once

#include "ops/common/i8g32_quantize.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

// A lane owns eight consecutive dimensions, starting at a multiple of eight. Each aligned
// quad owns a 32-row codec group; all lanes participate in the square and codec reductions.
__device__ __forceinline__ void rms_i8g32_load8(const float* p, float (&v)[8]) {
    const auto* words = reinterpret_cast<const float4*>(p);
    const float4 a    = words[0];
    const float4 b    = words[1];
    v[0]              = a.x;
    v[1]              = a.y;
    v[2]              = a.z;
    v[3]              = a.w;
    v[4]              = b.x;
    v[5]              = b.y;
    v[6]              = b.z;
    v[7]              = b.w;
}

__device__ __forceinline__ float rms_i8g32_warp_squares(const float (&v)[8]) {
    float squares = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) { squares = fmaf(v[i], v[i], squares); }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        squares += __shfl_xor_sync(0xffffffffU, squares, offset);
    }
    return squares;
}

__device__ __forceinline__ void rms_i8g32_store(float (&v)[8], const float (&gain)[8], float scale,
                                                int first, std::uint8_t* codes, float2* params,
                                                std::int64_t slot, __nv_bfloat16* bf16) {
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = v[i] * scale * gain[i]; }
    if (bf16 != nullptr) {
        uint4 packed;
        auto* out = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
        for (int i = 0; i < 4; ++i) { out[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]); }
        *reinterpret_cast<uint4*>(bf16 + first) = packed;
    }
    if (codes != nullptr) {
        const detail::I8G32QuadGroup group = detail::i8g32_quantize_quad(v);
        const int lane                     = (first / 8) & 3;
        reinterpret_cast<uint2*>(codes)[slot * 4 + lane] =
            make_uint2(group.codes[0], group.codes[1]);
        if (lane == 0) { params[slot] = make_float2(group.scale, group.scaled_sum); }
    }
}

} // namespace ninfer::ops
