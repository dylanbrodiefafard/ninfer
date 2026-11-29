#pragma once

// ninfer::ops - standalone block-scaled state row encoder (kv_row_encode,
// include/ninfer/ops/kv_state_codec.h).
//
// Mapping: one warp per row (grid-stride over rows), 8 warps per CTA; lane l loads elements
// [E l, E l + E) of the row (E = D / 32) and the shared device encoder
// (ops/common/kv_row_codec.cuh) writes the row's bytes. No shared memory. Rows are 16-byte aligned
// with a row stride that is a multiple of 16 bytes (validated by the wrapper).

#include "ops/common/kv_row_codec.cuh"

#include <cstdint>

namespace ninfer::ops {

template <KvRowCodec Codec>
__global__ void kv_row_encode_kernel(const float* __restrict__ x, std::int64_t x_row_stride,
                                     std::uint8_t* __restrict__ codes, std::int64_t codes_stride,
                                     std::uint8_t* __restrict__ scales, std::int64_t scales_stride,
                                     std::int32_t rows) {
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const std::int64_t warp =
        (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const std::int64_t warps = static_cast<std::int64_t>(gridDim.x) * blockDim.x / 32;
    for (std::int64_t row = warp; row < rows; row += warps) {
        const float* in   = x + row * x_row_stride;
        std::uint8_t* out = codes + row * codes_stride;
        if constexpr (Codec == KvRowCodec::E2M1_UE8M0_G32) {
            const float4 packed             = *reinterpret_cast<const float4*>(in + 4 * lane);
            const float v[4]                = {packed.x, packed.y, packed.z, packed.w};
            const detail::Mxfp4Lane encoded = detail::encode_mxfp4_lane(v);
            detail::store_mxfp4_lane(encoded, lane, out, scales + row * scales_stride);
        } else {
            float v[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 packed = *reinterpret_cast<const float4*>(in + 16 * lane + 4 * i);
                v[4 * i]            = packed.x;
                v[4 * i + 1]        = packed.y;
                v[4 * i + 2]        = packed.z;
                v[4 * i + 3]        = packed.w;
            }
            if constexpr (Codec == KvRowCodec::E4M3_UE8M0_G32) {
                detail::encode_e4m3_ue8m0_row(v, lane, out);
            } else {
                detail::encode_e2m1_e4m3_row(v, lane, out);
            }
        }
    }
}

} // namespace ninfer::ops
