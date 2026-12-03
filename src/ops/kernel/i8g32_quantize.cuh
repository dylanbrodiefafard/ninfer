#pragma once

// ninfer::ops - standalone I8G32 activation producers: the quantizer of a BF16 or FP32 activation
// (include/ninfer/ops/i8g32_activation.h) and the clamped SwiGLU of an FP32 gate and up pair
// (include/ninfer/ops/clamped_swiglu.h).
//
// Mapping: one quad of four consecutive threads per 32-row group; quad lane q reads the eight
// values of rows 8 q .. 8 q + 7 of its group (one 16-byte BF16 vector, or two 16-byte FP32
// vectors per input), and lane q == 0 stores the group's (scale, scaled_sum) pair. A grid-stride
// loop walks the groups in the storage order of the input (group g of column t is group
// t * K / 32 + g) and writes the group-major activation: the codes of (g, t) at byte
// (g * capacity + t) * 32 and its pair at float2 index g * capacity + t, where capacity is the
// activation's column capacity. The loop bound is padded to whole warps so every lane takes part
// in the quad shuffles; lanes past the last group load zeros and store nothing. No shared memory.
// Requires K a multiple of 32, contiguous 16-byte-aligned inputs and 8-byte-aligned outputs.

#include "core/pdl.cuh"
#include "ops/common/i8g32_quantize.cuh"
#include "ops/kernel/iq_expert_common.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

// The eight values of quad lane `lane` (input elements 8 lane .. 8 lane + 7).
struct I8G32Bf16Source {
    const uint4* x;

    __device__ __forceinline__ void load(std::int64_t lane, float (&v)[8]) const {
        const uint4 packed = x[lane];
        const auto* values = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 pair = __bfloat1622float2(values[i]);
            v[2 * i]          = pair.x;
            v[2 * i + 1]      = pair.y;
        }
    }
};

struct I8G32Fp32Source {
    const float4* x;

    __device__ __forceinline__ void load(std::int64_t lane, float (&v)[8]) const {
        const float4 a = x[2 * lane];
        const float4 b = x[2 * lane + 1];
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
        v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    }
};

// h = SiLU(min(g, 10)) * clamp(u, -10, 10) in FP32, the routed experts' intermediate formula.
struct I8G32ClampedSwigluSource {
    const float4* gate;
    const float4* up;

    __device__ __forceinline__ void load(std::int64_t lane, float (&v)[8]) const {
        const float4 g[2] = {gate[2 * lane], gate[2 * lane + 1]};
        const float4 u[2] = {up[2 * lane], up[2 * lane + 1]};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            v[4 * h + 0] = iq::clamped_swiglu(g[h].x, u[h].x);
            v[4 * h + 1] = iq::clamped_swiglu(g[h].y, u[h].y);
            v[4 * h + 2] = iq::clamped_swiglu(g[h].z, u[h].z);
            v[4 * h + 3] = iq::clamped_swiglu(g[h].w, u[h].w);
        }
    }
};

enum class I8G32ProducerLaunch : std::uint8_t { Ordered, TriggerDependents };

template <I8G32ProducerLaunch Launch, class Source>
__global__ void i8g32_produce_kernel(Source source, uint2* __restrict__ codes,
                                     float2* __restrict__ group_params, std::int64_t groups,
                                     std::int32_t groups_per_column, std::int64_t capacity) {
    // Dependent kernels may run an independent prologue before either activation plane is ready.
    if constexpr (Launch == I8G32ProducerLaunch::TriggerDependents) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    }
    const std::int64_t lanes        = groups * 4;
    const std::int64_t padded_lanes = (lanes + 31) / 32 * 32;
    const std::int64_t stride       = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t lane = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         lane < padded_lanes; lane += stride) {
        const bool active = lane < lanes;
        float v[8]        = {};
        if (active) { source.load(lane, v); }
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
