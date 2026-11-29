#pragma once

// Implements: include/ninfer/ops/argmax.h
// Match: contiguous BF16 [physical_rows,C], valid_rows <= physical_rows.
// Algorithm assumptions: one CTA reduces each row tile of one column and an atomic
// winner selects the exact value/lower-id maximum per column. Columns whose starts are
// 16-byte aligned (physical_rows % 8 == 0 and an aligned base) take the vector route when
// valid_rows leaves one vector tile quantum of I32 headroom.

#include <cuda_bf16.h>
#include <cstdint>
#include <climits>
#include <math_constants.h>

#include "ninfer/ops/sampling.h"

namespace ninfer::ops {

// The single-tile and scalar tiled routes use 512 threads, one row per thread per tile.
inline constexpr int kArgmaxBlock = 512;
// The vector route: 256 threads, each loading eight BF16 rows (16 bytes) per step, so a tile
// is a multiple of kArgmaxVectorTileQuantum rows.
inline constexpr int kArgmaxVectorBlock       = 256;
inline constexpr int kArgmaxVectorRows        = 8;
inline constexpr int kArgmaxVectorTileQuantum = kArgmaxVectorBlock * kArgmaxVectorRows;

__device__ __forceinline__ bool argmax_better(float value, std::int32_t index, float best_value,
                                              std::int32_t best_index) {
    return value > best_value || (value == best_value && index < best_index);
}

__device__ __forceinline__ bool
argmax_token_suppressed(std::int32_t token, const SamplingConfig* config, std::int32_t column) {
    if (config == nullptr) { return false; }
    if (config->allowed_token_words) {
        const auto* words = config->allowed_token_words +
                            static_cast<std::int64_t>(column) * config->allowed_token_column_stride;
        if (!(words[token >> 5] & (std::uint32_t{1} << (token & 31)))) { return true; }
    }
    const int count = min(config->suppressed_token_count, SamplingConfig::kMaximumSuppressedTokens);
    for (int i = 0; i < count; ++i) {
        if (config->suppressed_tokens[i] == token) { return true; }
    }
    return false;
}

__device__ __forceinline__ void argmax_warp_reduce(float& value, std::int32_t& index) {
    constexpr unsigned int kMask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_value        = __shfl_down_sync(kMask, value, offset);
        const std::int32_t other_index = __shfl_down_sync(kMask, index, offset);
        if (argmax_better(other_value, other_index, value, index)) {
            value = other_value;
            index = other_index;
        }
    }
}

__device__ __forceinline__ void argmax_block_reduce(float& value, std::int32_t& index) {
    __shared__ float warp_values[16];
    __shared__ std::int32_t warp_indices[16];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    argmax_warp_reduce(value, index);
    if (lane == 0) {
        warp_values[warp]  = value;
        warp_indices[warp] = index;
    }
    __syncthreads();

    value = (lane < (blockDim.x >> 5)) ? warp_values[lane] : -CUDART_INF_F;
    index = (lane < (blockDim.x >> 5)) ? warp_indices[lane] : INT32_MAX;
    if (warp == 0) { argmax_warp_reduce(value, index); }
}

// Publishes a CTA's winner into the column's I32 result, which starts at -1. The current
// winner's value is re-read from the column, so concurrent CTAs converge on the exact
// value/lower-index maximum whatever their order.
__device__ __forceinline__ void argmax_publish(const __nv_bfloat16* column, std::int32_t* out,
                                               float best_value, std::int32_t best_index) {
    int current = *out;
    while (true) {
        if (current >= 0) {
            const float current_value = __bfloat162float(column[current]);
            if (!argmax_better(best_value, best_index, current_value, current)) { return; }
        }
        const int observed = atomicCAS(reinterpret_cast<int*>(out), current, best_index);
        if (observed == current) { return; }
        current = observed;
    }
}

__launch_bounds__(kArgmaxBlock) __global__
    void argmax_kernel(const __nv_bfloat16* logits, std::int32_t* out, std::int32_t valid_rows,
                       std::int32_t physical_rows, const SamplingConfig* configs,
                       std::int32_t columns_per_config) {
    const std::int32_t t         = static_cast<std::int32_t>(blockIdx.x);
    const std::int64_t base      = static_cast<std::int64_t>(t) * physical_rows;
    const SamplingConfig* config = configs == nullptr ? nullptr : configs + t / columns_per_config;

    float best_value        = -CUDART_INF_F;
    std::int32_t best_index = INT32_MAX;
    for (std::int32_t v = static_cast<std::int32_t>(threadIdx.x); v < valid_rows; v += blockDim.x) {
        if (argmax_token_suppressed(v, config, config ? t % columns_per_config : 0)) { continue; }
        const float value = __bfloat162float(logits[base + v]);
        if (argmax_better(value, v, best_value, best_index)) {
            best_value = value;
            best_index = v;
        }
    }

    __shared__ float values[kArgmaxBlock];
    __shared__ std::int32_t indices[kArgmaxBlock];
    values[threadIdx.x]  = best_value;
    indices[threadIdx.x] = best_index;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float other_value        = values[threadIdx.x + stride];
            const std::int32_t other_index = indices[threadIdx.x + stride];
            if (argmax_better(other_value, other_index, values[threadIdx.x],
                              indices[threadIdx.x])) {
                values[threadIdx.x]  = other_value;
                indices[threadIdx.x] = other_index;
            }
        }
        __syncthreads();
    }

    // A column with no eligible non-NaN row reports -1, as the atomic routes do.
    if (threadIdx.x == 0) { out[t] = indices[0] == INT32_MAX ? -1 : indices[0]; }
}

// Scalar route for views the vector route cannot load. Grid [tiles of kArgmaxBlock rows, C],
// block kArgmaxBlock: thread i of CTA (x, t) reads row x * kArgmaxBlock + i of column t, and the
// CTA publishes its block-reduced winner with one argmax_publish.
__launch_bounds__(kArgmaxBlock) __global__
    void argmax_tiled_atomic_kernel(const __nv_bfloat16* logits, std::int32_t* out,
                                    std::int32_t valid_rows, std::int32_t physical_rows,
                                    const SamplingConfig* configs, std::int32_t columns_per_config,
                                    std::int32_t column_offset) {
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t base = static_cast<std::int64_t>(t) * physical_rows;
    const SamplingConfig* config =
        configs == nullptr ? nullptr : configs + (column_offset + t) / columns_per_config;
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    float best_value        = -CUDART_INF_F;
    std::int32_t best_index = INT32_MAX;
    if (row < valid_rows) {
        const auto v = static_cast<std::int32_t>(row);
        if (!argmax_token_suppressed(v, config,
                                     config ? (column_offset + t) % columns_per_config : 0)) {
            best_value = __bfloat162float(logits[base + v]);
            best_index = v;
        }
    }

    argmax_block_reduce(best_value, best_index);
    if (threadIdx.x == 0 && best_index != INT32_MAX) {
        argmax_publish(logits + base, out + t, best_value, best_index);
    }
}

// Vector route. Grid [tiles, C], block kArgmaxVectorBlock. CTA (x, t) reduces rows
// [x * tile_rows, min((x + 1) * tile_rows, valid_rows)) of column t; thread i reads the
// eight-row vectors at tile_start + 8 * (i + k * blockDim.x). Requires tile_rows % 8 == 0,
// physical_rows % 8 == 0 and a 16-byte-aligned logits base: every vector that starts below
// valid_rows then lies inside its column and is 16-byte aligned. Eight rows starting at a
// multiple of eight share one 32-row eligibility word. The block reduction's shared arrays are
// its only shared memory; the CTA publishes its winner with one argmax_publish.
__launch_bounds__(kArgmaxVectorBlock) __global__
    void argmax_vector_atomic_kernel(const __nv_bfloat16* logits, std::int32_t* out,
                                     std::int32_t valid_rows, std::int32_t physical_rows,
                                     std::int32_t tile_rows, const SamplingConfig* configs,
                                     std::int32_t columns_per_config, std::int32_t column_offset) {
    const std::int32_t t      = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t base   = static_cast<std::int64_t>(t) * physical_rows;
    const std::int32_t column = column_offset + t;

    const std::uint32_t* words = nullptr;
    const SamplingConfig* config =
        configs == nullptr ? nullptr : configs + column / columns_per_config;
    int suppressed_count = 0;
    if (config != nullptr) {
        if (config->allowed_token_words != nullptr) {
            words = config->allowed_token_words +
                    static_cast<std::int64_t>(column % columns_per_config) *
                        config->allowed_token_column_stride;
        }
        suppressed_count =
            min(config->suppressed_token_count, SamplingConfig::kMaximumSuppressedTokens);
    }

    const std::int32_t tile_start = static_cast<std::int32_t>(blockIdx.x) * tile_rows;
    // Written without tile_start + tile_rows, which can exceed INT32_MAX in the last tile.
    const std::int32_t tile_end =
        tile_rows < valid_rows - tile_start ? tile_start + tile_rows : valid_rows;
    const auto* vectors = reinterpret_cast<const uint4*>(logits + base);

    float best_value        = -CUDART_INF_F;
    std::int32_t best_index = INT32_MAX;
    for (std::int32_t row = tile_start + static_cast<std::int32_t>(threadIdx.x) * kArgmaxVectorRows;
         row < tile_end; row += static_cast<std::int32_t>(blockDim.x) * kArgmaxVectorRows) {
        const uint4 packed          = vectors[row / kArgmaxVectorRows];
        const std::uint32_t allowed = words != nullptr ? words[row >> 5] : 0xffffffffu;
        const auto* pairs           = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
        for (int item = 0; item < kArgmaxVectorRows; ++item) {
            const std::int32_t v = row + item;
            if (v >= tile_end || ((allowed >> (v & 31)) & 1u) == 0u) { continue; }
            bool suppressed = false;
            for (int i = 0; i < suppressed_count; ++i) {
                suppressed = suppressed || config->suppressed_tokens[i] == v;
            }
            if (suppressed) { continue; }
            const float value =
                (item & 1) != 0 ? __high2float(pairs[item / 2]) : __low2float(pairs[item / 2]);
            if (argmax_better(value, v, best_value, best_index)) {
                best_value = value;
                best_index = v;
            }
        }
    }

    argmax_block_reduce(best_value, best_index);
    if (threadIdx.x == 0 && best_index != INT32_MAX) {
        argmax_publish(logits + base, out + t, best_value, best_index);
    }
}

} // namespace ninfer::ops
