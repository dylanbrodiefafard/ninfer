#pragma once

// ninfer::ops - standalone I8G32 activation quantizer (include/ninfer/ops/i8g32_activation.h).
//
// Mapping: one quad of four consecutive threads per 32-row group; quad lane q loads rows
// 8 q .. 8 q + 7 of its group as one 16-byte BF16 vector, and lane q == 0 stores the group's
// (scale, scaled_sum) pair. A grid-stride loop walks the groups in the storage order of x (group
// g of column t is group t * K / 32 + g) and writes the group-major activation: the codes of
// (g, t) at byte (g * capacity + t) * 32 and its pair at float2 index g * capacity + t, where
// capacity is the activation's column capacity. The loop bound is padded to whole warps so every
// lane takes part in the quad shuffles; lanes past the last group load zeros and store nothing. No
// shared memory. Requires K a multiple of 32, contiguous 16-byte-aligned x and 8-byte-aligned
// outputs.

#include "ops/common/i8g32_quantize.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

__global__ void i8g32_quantize_kernel(const uint4* __restrict__ x, uint2* __restrict__ codes,
                                      float2* __restrict__ group_params, std::int64_t groups,
                                      std::int32_t groups_per_column, std::int64_t capacity) {
    const std::int64_t lanes        = groups * 4;
    const std::int64_t padded_lanes = (lanes + 31) / 32 * 32;
    const std::int64_t stride       = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t lane = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         lane < padded_lanes; lane += stride) {
        const bool active = lane < lanes;
        float v[8]        = {};
        if (active) {
            const uint4 packed = x[lane];
            const auto* values = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 pair = __bfloat1622float2(values[i]);
                v[2 * i]          = pair.x;
                v[2 * i + 1]      = pair.y;
            }
        }
        const detail::I8G32QuadGroup group = detail::i8g32_quantize_quad(v);
        if (!active) { continue; }
        const std::int64_t column    = (lane / 4) / groups_per_column;
        const std::int64_t row_group = (lane / 4) % groups_per_column;
        const std::int64_t slot      = row_group * capacity + column;
        codes[slot * 4 + (lane & 3)] = make_uint2(group.codes[0], group.codes[1]);
        if ((lane & 3) == 0) { group_params[slot] = make_float2(group.scale, group.scaled_sum); }
    }
}

} // namespace ninfer::ops
