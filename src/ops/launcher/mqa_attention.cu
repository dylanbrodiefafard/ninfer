// ninfer::ops - FP8-KV multi-query attention kernels (ninfer/ops/mqa_attention.h).
#include "ops/launcher/mqa_attention.h"

#include "core/device.h"
#include "ninfer/ops/mqa_attention.h"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kHeads     = kMqaHeads;
constexpr int kHeadDim   = kMqaHeadDim;
constexpr int kGroup     = kMqaKvGroup;
constexpr int kGroups    = kMqaKvGroups;
constexpr float kE4m3Max = 448.0F;
constexpr int kUe8m0Bias = 127;

// ---- append -------------------------------------------------------------------------------------

// Each lane quantizes 4 consecutive values of one 128-value group.
constexpr int kValuesPerLane = kGroup / kWarpSize;
static_assert(kValuesPerLane == 4);

// The group's power-of-two exponent: ceil(log2(amax / 448)) from the exact frexp of the FP32
// quotient, 0 for an all-zero group, clamped below at -127 so 2^e is a UE8M0 scale.
__device__ __forceinline__ int group_exponent(float amax) {
    if (amax == 0.0F) { return 0; }
    int exponent         = 0;
    const float mantissa = frexpf(amax / kE4m3Max, &exponent); // in [0.5, 1)
    if (mantissa == 0.5F) { --exponent; }
    return max(exponent, -kUe8m0Bias);
}

// Grid (T), block 128 (4 warps): warp w quantizes group w % 2 of the key row (w < 2) or the value
// row (w >= 2) of the token, lane l owning values 4l..4l+3 of the group. The group maximum is a
// butterfly reduction; no shared memory or barriers.
__global__ void __launch_bounds__(4 * kWarpSize)
    append_kernel(const __nv_bfloat16* __restrict__ kv, MqaFp8Planes cache,
                  std::int32_t first_position) {
    const std::int64_t token    = blockIdx.x;
    const int warp              = static_cast<int>(threadIdx.x) / kWarpSize;
    const int lane              = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const bool value_row        = warp >= kGroups;
    const int group             = warp % kGroups;
    const int column            = group * kGroup + lane * kValuesPerLane;
    const std::int64_t position = first_position + token;

    const uint2 packed = *reinterpret_cast<const uint2*>(kv + token * (2 * kHeadDim) +
                                                         (value_row ? kHeadDim : 0) + column);
    const auto* pairs  = reinterpret_cast<const __nv_bfloat162*>(&packed);
    float x[kValuesPerLane];
    float amax = 0.0F;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float2 values = __bfloat1622float2(pairs[i]);
        x[2 * i]            = values.x;
        x[2 * i + 1]        = values.y;
        amax                = fmaxf(amax, fmaxf(fabsf(values.x), fabsf(values.y)));
    }
    amax               = warp_max(amax);
    const int exponent = group_exponent(amax);

    std::uint32_t codes = 0;
#pragma unroll
    for (int i = 0; i < kValuesPerLane; ++i) {
        // ldexpf rounds x / 2^e correctly, as the model's FP32 division does; the quotient is
        // inexact only when it is FP32-subnormal, far below the smallest E4M3 code.
        const __nv_fp8_storage_t code =
            __nv_cvt_float_to_fp8(ldexpf(x[i], -exponent), __NV_SATFINITE, __NV_E4M3);
        codes |= static_cast<std::uint32_t>(code) << (8 * i);
    }
    std::uint8_t* code_plane  = value_row ? cache.v_codes : cache.k_codes;
    std::uint8_t* scale_plane = value_row ? cache.v_scales : cache.k_scales;
    *reinterpret_cast<std::uint32_t*>(code_plane + position * kHeadDim + column) = codes;
    if (lane == 0) {
        scale_plane[position * kGroups + group] = static_cast<std::uint8_t>(exponent + kUe8m0Bias);
    }
}

// ---- attention ----------------------------------------------------------------------------------

constexpr int kTile    = 32;  // cache positions per online-softmax step
constexpr int kThreads = 256; // one thread per head dimension in the value sum
static_assert(kThreads == kHeadDim && kHeads * kTile == 2 * kThreads);
// Key rows are padded to 129 32-bit words, so the 16 rows a half-warp reads in the score loop sit
// in 16 distinct banks.
constexpr int kKeyStride = kHeadDim + 2;
// FP32 words of one (token, split, head) partial: maximum, sum, then the 256 accumulators.
constexpr int kPartialStride = kMqaPartialWords;
static_assert(kPartialStride == 2 + kHeadDim);

__device__ __forceinline__ float decode_e4m3(std::uint8_t code) {
    const __half_raw raw = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
    return __half2float(__half(raw));
}

// Grid (T, S), block 256 (8 warps): CTA (t, s) covers all 16 heads of query token t, which share
// the one key/value head, over split s of the cache positions, [s P, (s + 1) P) cut at the token's
// causal end, P = span_tiles * 32 (S = 1: the whole causal prefix). Shared memory: the token's
// queries qs[16][256] (BF16, 8 KiB), one decoded tile of 32 cache positions, keys ks[32][258] and
// values vs[32][256] (BF16; an E4M3 code times a power of two is exact in BF16 down to 2^-133),
// scores[16][32] (FP32), and per head the running maximum, running sum and the tile's rescale
// factor. Per tile:
//   1. every thread decodes 8 four-code chunks of each plane; positions past the causal end are
//      zero (barrier);
//   2. thread j computes head j / 16's scores against positions j % 16 and j % 16 + 16, -inf past
//      the causal end (barrier);
//   3. warp w updates heads 2w and 2w + 1: lane l holds position l, the tile maximum and the sum
//      of exp(score - new maximum) are butterfly reductions, and after a warp barrier lane 0
//      stores the head's new maximum, sum and rescale factor (barrier);
//   4. thread j owns dimension j of every head's FP32 accumulator: it rescales them and adds the
//      tile's probability-weighted values (barrier before the next tile reuses shared memory).
// With S = 1 the output is each accumulator divided by its head's running sum, rounded once to
// BF16. With S > 1 the CTA writes its unnormalized partial to partials[t][s][head]: the running
// maximum, the running sum and the 256 accumulators, FP32 (an empty split writes -inf, 0 and
// zeros), and combine_kernel merges the splits.
template <bool Split>
__global__ void __launch_bounds__(kThreads)
    attention_kernel(const __nv_bfloat16* __restrict__ q, MqaFp8Planes cache,
                     std::int32_t first_position, int span_tiles, __nv_bfloat16* __restrict__ out,
                     float* __restrict__ partials) {
    __shared__ __align__(16) __nv_bfloat16 qs[kHeads][kHeadDim];
    __shared__ __align__(16) __nv_bfloat16 ks[kTile][kKeyStride];
    __shared__ __align__(16) __nv_bfloat16 vs[kTile][kHeadDim];
    __shared__ float scores[kHeads][kTile];
    __shared__ float running_max[kHeads];
    __shared__ float running_sum[kHeads];
    __shared__ float rescale[kHeads];

    const std::int64_t token = blockIdx.x;
    const int thread         = static_cast<int>(threadIdx.x);
    const int warp           = thread / kWarpSize;
    const int lane           = thread & (kWarpSize - 1);
    const int causal_end     = first_position + static_cast<int>(token) + 1;
    const int split_begin    = static_cast<int>(blockIdx.y) * span_tiles * kTile;
    const int visible        = min(causal_end, split_begin + span_tiles * kTile);

    constexpr int kQueryWords = kHeads * kHeadDim / 8;
    const auto* q_words       = reinterpret_cast<const uint4*>(q + token * kHeads * kHeadDim);
    for (int word = thread; word < kQueryWords; word += kThreads) {
        reinterpret_cast<uint4*>(&qs[0][0])[word] = q_words[word];
    }
    if (thread < kHeads) {
        running_max[thread] = -INFINITY;
        running_sum[thread] = 0.0F;
    }
    float accumulator[kHeads] = {};

    for (int tile_begin = split_begin; tile_begin < visible; tile_begin += kTile) {
        const int tile_positions = min(kTile, visible - tile_begin);
        constexpr int kChunks    = kTile * kHeadDim / 4;
        for (int chunk = thread; chunk < kChunks; chunk += kThreads) {
            const int row    = chunk / (kHeadDim / 4);
            const int column = (chunk % (kHeadDim / 4)) * 4;
            float key[4]     = {};
            float value[4]   = {};
            if (row < tile_positions) {
                const std::int64_t position = tile_begin + row;
                const int group             = column / kGroup;
                const float key_scale =
                    ldexpf(1.0F, cache.k_scales[position * kGroups + group] - kUe8m0Bias);
                const float value_scale =
                    ldexpf(1.0F, cache.v_scales[position * kGroups + group] - kUe8m0Bias);
                const std::uint32_t key_codes = *reinterpret_cast<const std::uint32_t*>(
                    cache.k_codes + position * kHeadDim + column);
                const std::uint32_t value_codes = *reinterpret_cast<const std::uint32_t*>(
                    cache.v_codes + position * kHeadDim + column);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    key[i] =
                        decode_e4m3(static_cast<std::uint8_t>(key_codes >> (8 * i))) * key_scale;
                    value[i] = decode_e4m3(static_cast<std::uint8_t>(value_codes >> (8 * i))) *
                               value_scale;
                }
            }
            auto* key_pairs   = reinterpret_cast<__nv_bfloat162*>(&ks[row][column]);
            auto* value_pairs = reinterpret_cast<__nv_bfloat162*>(&vs[row][column]);
            key_pairs[0]      = __floats2bfloat162_rn(key[0], key[1]);
            key_pairs[1]      = __floats2bfloat162_rn(key[2], key[3]);
            value_pairs[0]    = __floats2bfloat162_rn(value[0], value[1]);
            value_pairs[1]    = __floats2bfloat162_rn(value[2], value[3]);
        }
        __syncthreads();

        {
            const int head    = thread / (kTile / 2);
            const int first   = thread % (kTile / 2);
            const auto* query = reinterpret_cast<const __nv_bfloat162*>(&qs[head][0]);
            const auto* key0  = reinterpret_cast<const __nv_bfloat162*>(&ks[first][0]);
            const auto* key1  = reinterpret_cast<const __nv_bfloat162*>(&ks[first + kTile / 2][0]);
            float dot0        = 0.0F;
            float dot1        = 0.0F;
#pragma unroll 8
            for (int pair = 0; pair < kHeadDim / 2; ++pair) {
                const float2 qv = __bfloat1622float2(query[pair]);
                const float2 k0 = __bfloat1622float2(key0[pair]);
                const float2 k1 = __bfloat1622float2(key1[pair]);
                dot0            = fmaf(qv.x, k0.x, fmaf(qv.y, k0.y, dot0));
                dot1            = fmaf(qv.x, k1.x, fmaf(qv.y, k1.y, dot1));
            }
            // The 1/16 softmax scale is a power of two: exact.
            scores[head][first] = first < tile_positions ? dot0 * 0.0625F : -INFINITY;
            scores[head][first + kTile / 2] =
                first + kTile / 2 < tile_positions ? dot1 * 0.0625F : -INFINITY;
        }
        __syncthreads();

#pragma unroll
        for (int pair_head = 0; pair_head < 2; ++pair_head) {
            const int head       = 2 * warp + pair_head;
            const float score    = scores[head][lane];
            const float old_max  = running_max[head];
            const float new_max  = fmaxf(old_max, warp_max(score));
            const float p        = expf(score - new_max);
            const float tile_sum = warp_sum(p);
            scores[head][lane]   = p;
            // Every lane has read the head's old maximum before lane 0 replaces it.
            __syncwarp();
            if (lane == 0) {
                const float alpha = expf(old_max - new_max);
                running_sum[head] = fmaf(running_sum[head], alpha, tile_sum);
                running_max[head] = new_max;
                rescale[head]     = alpha;
            }
        }
        __syncthreads();

#pragma unroll
        for (int head = 0; head < kHeads; ++head) { accumulator[head] *= rescale[head]; }
        for (int row = 0; row < tile_positions; ++row) {
            const float value = __bfloat162float(vs[row][thread]);
#pragma unroll
            for (int head = 0; head < kHeads; ++head) {
                accumulator[head] = fmaf(scores[head][row], value, accumulator[head]);
            }
        }
        __syncthreads();
    }

    if constexpr (Split) {
        float* const split = partials + (token * gridDim.y + blockIdx.y) * kHeads * kPartialStride;
#pragma unroll
        for (int head = 0; head < kHeads; ++head) {
            split[head * kPartialStride + 2 + thread] = accumulator[head];
        }
        if (thread < kHeads) {
            split[thread * kPartialStride]     = running_max[thread];
            split[thread * kPartialStride + 1] = running_sum[thread];
        }
    } else {
#pragma unroll
        for (int head = 0; head < kHeads; ++head) {
            out[(token * kHeads + head) * kHeadDim + thread] =
                __float2bfloat16_rn(accumulator[head] / running_sum[head]);
        }
    }
}

// Grid (T, 16), block 256: CTA (t, h) merges head h of token t over its S splits, thread j owning
// dimension j. With M the largest split maximum (split 0 is never empty, so M is finite),
//   out = sum_s acc_s exp(m_s - M) / sum_s l_s exp(m_s - M),
// FP32, rounded once to BF16. No shared memory or barriers.
__global__ void __launch_bounds__(kThreads)
    combine_kernel(const float* __restrict__ partials, int splits,
                   __nv_bfloat16* __restrict__ out) {
    const std::int64_t token = blockIdx.x;
    const int head           = static_cast<int>(blockIdx.y);
    const int thread         = static_cast<int>(threadIdx.x);
    const float* const first = partials + (token * splits * kHeads + head) * kPartialStride;
    constexpr std::int64_t kSplitStride = std::int64_t{kHeads} * kPartialStride;
    float maximum                       = -INFINITY;
    for (int s = 0; s < splits; ++s) { maximum = fmaxf(maximum, first[s * kSplitStride]); }
    float sum   = 0.0F;
    float value = 0.0F;
    for (int s = 0; s < splits; ++s) {
        const float* const split = first + s * kSplitStride;
        const float weight       = expf(split[0] - maximum);
        sum                      = fmaf(split[1], weight, sum);
        value                    = fmaf(split[2 + thread], weight, value);
    }
    out[(token * kHeads + head) * kHeadDim + thread] = __float2bfloat16_rn(value / sum);
}

} // namespace

void mqa_fp8_kv_append_launch(const std::uint16_t* kv, MqaFp8Planes cache,
                              std::int32_t first_position, std::int32_t tokens,
                              cudaStream_t stream) {
    append_kernel<<<tokens, 4 * kWarpSize, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(kv),
                                                        cache, first_position);
    CUDA_CHECK(cudaGetLastError());
}

MqaAttentionSplit mqa_fp8_attention_split(std::int32_t first_position, std::int32_t tokens) {
    const std::int64_t tiles = (std::int64_t{first_position} + tokens + kTile - 1) / kTile;
    const std::int64_t wanted =
        std::min<std::int64_t>(tiles, std::max<std::int64_t>(1, kMqaAttentionSplitCtas / tokens));
    const auto span_tiles = static_cast<int>((tiles + wanted - 1) / wanted);
    return MqaAttentionSplit{
        .splits     = static_cast<int>((tiles + span_tiles - 1) / span_tiles),
        .span_tiles = span_tiles,
    };
}

void mqa_fp8_attention_launch(const std::uint16_t* q, MqaFp8Planes cache,
                              std::int32_t first_position, std::uint16_t* out, std::int32_t tokens,
                              float* partials, cudaStream_t stream) {
    const MqaAttentionSplit split = mqa_fp8_attention_split(first_position, tokens);
    const auto* queries           = reinterpret_cast<const __nv_bfloat16*>(q);
    auto* const output            = reinterpret_cast<__nv_bfloat16*>(out);
    if (split.splits == 1) {
        attention_kernel<false><<<dim3(static_cast<unsigned>(tokens), 1U), kThreads, 0, stream>>>(
            queries, cache, first_position, split.span_tiles, output, nullptr);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(split.splits));
    attention_kernel<true><<<grid, kThreads, 0, stream>>>(queries, cache, first_position,
                                                          split.span_tiles, output, partials);
    CUDA_CHECK(cudaGetLastError());
    combine_kernel<<<dim3(static_cast<unsigned>(tokens), static_cast<unsigned>(kHeads)), kThreads,
                     0, stream>>>(partials, split.splits, output);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
