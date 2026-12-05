#pragma once

#include "ninfer/ops/gdn_input_proj.h"
#include "ops/common/memory.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Split destination of one registered parent: parent rows [0, channels) land in qkv
// [channels, T] and rows [channels, parent_rows) in z [z_rows, T]. Both ranges are multiples of
// 128 rows; the GEMV and SIMT routes store row by row, and every vector-storing MMA tile spans 16,
// 64 or 128 rows, a divisor of 128, so no store straddles the two destinations.
template <GdnInputGeometry Geometry>
struct Fp8GdnInputOutput {
    static constexpr std::int32_t kQkvRows = Geometry.channels();
    static constexpr std::int32_t kZRows   = Geometry.z_rows;
    static constexpr std::int32_t kRows    = Geometry.parent_rows();
    static_assert((kQkvRows % 128) == 0);
    static_assert((kZRows % 128) == 0);

    __nv_bfloat16* qkv;
    __nv_bfloat16* z;

    __device__ __forceinline__ __nv_bfloat16* destination(std::int32_t parent_row,
                                                          std::int32_t token) const {
        if (parent_row < kQkvRows) {
            return qkv + static_cast<std::int64_t>(token) * kQkvRows + parent_row;
        }
        return z + static_cast<std::int64_t>(token) * kZRows + parent_row - kQkvRows;
    }

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                          float value) const {
        *destination(parent_row, token) = __float2bfloat16_rn(value);
    }

    __device__ __forceinline__ void store_vector(std::int32_t parent_row, std::int32_t token,
                                                 uint4 values) const {
        store_vec(destination(parent_row, token), values);
    }
};

} // namespace ninfer::ops::detail
