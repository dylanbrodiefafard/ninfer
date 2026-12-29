#pragma once

// Implements: include/ninfer/ops/rescore_logits.h
// Match: BF16 [physical_rows,C] logits with 16-byte-aligned columns, eight rows per vector load.
//
// Logits are compared by an ordered 16-bit key. A column's rows form groups of kGroupRows, one warp
// reading one group in one vector load per lane. Five kernels, each reading what the ones before it
// in the stream wrote:
//   1. maxima   the largest key of every group;
//   2. coarse   how many tokens have each value of the key's upper nine bits (a bucket). At least
//               M + 1 groups reach the bucket in which the (M + 1)-th largest group maximum lies,
//               so the (M + 1)-th largest logit is not below it: only groups that reach that bucket
//               are read, and only their keys from it on are counted;
//   3. fine     the same for the lower seven bits within the bucket where the count from the top
//               passes M;
//   4. collect  the ids of the tokens whose key is at least the smallest one that at most M tokens
//               reach. Their order in the list is arbitrary, their set is not;
//   5. score    one warp per listed token: the FP32 dot product of its weight row with the column.
// Global atomics add counts and claim list places; nothing depends on their order.

#include "ninfer/ops/rescore_logits.h"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::rescore {

inline constexpr int kLaneRows   = 8;
inline constexpr int kGroupRows  = kLaneRows * kWarpSize;
inline constexpr int kFineBits   = 7;
inline constexpr int kFineBins   = 1 << kFineBits;
inline constexpr int kBuckets    = 1 << (16 - kFineBits);
inline constexpr int kWarps      = 8;
inline constexpr int kBlock      = kWarps * kWarpSize;
inline constexpr int kGroupSteps = 4; // groups per warp in one CTA
inline constexpr int kCtaGroups  = kWarps * kGroupSteps;
// No key of a finite logit: a group without an eligible token.
inline constexpr std::uint32_t kNoKey = 0;

// One column's transient state. Everything but the maxima starts at zero.
struct ColumnState {
    std::uint32_t coarse[kBuckets];
    std::uint32_t fine[kFineBins];
    std::uint32_t count;
    std::int32_t ids[kRescoreMaxTokens];
};

struct Logits {
    __nv_bfloat16* data;
    std::int64_t physical_rows;
    std::int32_t token_domain;
    std::int32_t groups; // per column
};

// The key orders the finite BF16 values as numbers do; both zeros have the same one.
__device__ __forceinline__ std::uint32_t ordered_key(std::uint32_t bits) {
    return (bits & 0x8000U) != 0U ? 0x8000U - (bits & 0x7fffU) : 0x8000U + bits;
}

// The eligibility bitset of a column, null without a restriction. False: the column is not treated.
__device__ __forceinline__ bool column_words(const SamplingConfig* configs, int columns_per_config,
                                             int column, const std::uint32_t*& words) {
    words = nullptr;
    if (configs == nullptr) { return true; }
    const SamplingConfig& config = configs[column / columns_per_config];
    if (config.allowed_token_words == nullptr) { return false; }
    words = config.allowed_token_words + static_cast<std::int64_t>(column % columns_per_config) *
                                             config.allowed_token_column_stride;
    return true;
}

// This lane's eight keys of a group, kNoKey for a token that is ineligible or outside the domain.
struct LaneKeys {
    std::int32_t first; // the token of key[0]
    std::uint32_t key[kLaneRows];
};

__device__ __forceinline__ LaneKeys load_keys(const Logits& logits, int column, int group,
                                              const std::uint32_t* words) {
    LaneKeys keys;
    keys.first = group * kGroupRows + static_cast<int>(threadIdx.x % kWarpSize) * kLaneRows;
    if (keys.first >= logits.token_domain) {
#pragma unroll
        for (int i = 0; i < kLaneRows; ++i) { keys.key[i] = kNoKey; }
        return keys;
    }
    const uint4 packed = *reinterpret_cast<const uint4*>(
        logits.data + static_cast<std::int64_t>(column) * logits.physical_rows + keys.first);
    const std::uint32_t pair[4] = {packed.x, packed.y, packed.z, packed.w};
    // Eight tokens that start at a multiple of eight share one word.
    const std::uint32_t allowed =
        words == nullptr ? 0xffU : words[keys.first >> 5] >> (keys.first & 31);
#pragma unroll
    for (int i = 0; i < kLaneRows; ++i) {
        const std::uint32_t bits = (pair[i / 2] >> (16 * (i & 1))) & 0xffffU;
        keys.key[i]              = ((allowed >> i) & 1U) != 0U ? ordered_key(bits) : kNoKey;
    }
    return keys;
}

// The first bin from the top at which the running count passes kRescoreMaxTokens, and the count
// above it; -1 and the whole count when none does. Runs on one thread.
struct Crossing {
    int bin;
    std::uint32_t above;
};

__device__ __forceinline__ Crossing find_crossing(const std::uint32_t* counts, int bins,
                                                  std::uint32_t above) {
    for (int bin = bins - 1; bin >= 0; --bin) {
        if (above + counts[bin] > static_cast<std::uint32_t>(kRescoreMaxTokens)) {
            return {bin, above};
        }
        above += counts[bin];
    }
    return {-1, above};
}

// Adds a CTA's nonzero shared counts to the column's.
__device__ __forceinline__ void publish_counts(const std::uint32_t* shared, std::uint32_t* column,
                                               int bins) {
    for (int bin = static_cast<int>(threadIdx.x); bin < bins; bin += kBlock) {
        if (shared[bin] != 0U) { atomicAdd(column + bin, shared[bin]); }
    }
}

// 1. Grid [CTAs, C]: CTA x covers groups [x * kCtaGroups, (x + 1) * kCtaGroups).
__launch_bounds__(kBlock) __global__
    void rescore_maxima_kernel(Logits logits, const SamplingConfig* configs, int columns_per_config,
                               std::uint16_t* maxima) {
    const int column = static_cast<int>(blockIdx.y);
    const std::uint32_t* words;
    if (!column_words(configs, columns_per_config, column, words)) { return; }
    const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
    for (int step = 0; step < kGroupSteps; ++step) {
        const int group = static_cast<int>(blockIdx.x) * kCtaGroups + step * kWarps + warp;
        if (group >= logits.groups) { return; }
        const LaneKeys keys = load_keys(logits, column, group, words);
        std::uint32_t best  = keys.key[0];
#pragma unroll
        for (int i = 1; i < kLaneRows; ++i) { best = max(best, keys.key[i]); }
#pragma unroll
        for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
            best = max(best, __shfl_xor_sync(kFullWarpMask, best, offset));
        }
        if (threadIdx.x % kWarpSize == 0) {
            maxima[static_cast<std::int64_t>(column) * logits.groups + group] =
                static_cast<std::uint16_t>(best);
        }
    }
}

// 2. Grid as 1. Shared memory: the group maxima's bucket counts, then the tokens' ones, with a
// __syncthreads between every phase that writes and one that reads or clears.
__launch_bounds__(kBlock) __global__
    void rescore_coarse_kernel(Logits logits, const SamplingConfig* configs, int columns_per_config,
                               const std::uint16_t* maxima, ColumnState* states) {
    __shared__ std::uint32_t counts[kBuckets];
    __shared__ std::uint32_t shared_floor;
    const int column = static_cast<int>(blockIdx.y);
    const std::uint32_t* words;
    if (!column_words(configs, columns_per_config, column, words)) { return; }
    const std::uint16_t* column_maxima = maxima + static_cast<std::int64_t>(column) * logits.groups;
    const int thread                   = static_cast<int>(threadIdx.x);

    for (int bin = thread; bin < kBuckets; bin += kBlock) { counts[bin] = 0; }
    __syncthreads();
    for (int group = thread; group < logits.groups; group += kBlock) {
        const std::uint32_t key = column_maxima[group];
        if (key != kNoKey) { atomicAdd(counts + (key >> kFineBits), 1U); }
    }
    __syncthreads();
    if (thread == 0) {
        // Bucket 0 when at most kRescoreMaxTokens groups have an eligible token. Its keys are never
        // those of a finite logit, so a floor of 1 loses none and leaves kNoKey out.
        const Crossing crossing = find_crossing(counts, kBuckets, 0);
        shared_floor =
            crossing.bin <= 0 ? 1U : static_cast<std::uint32_t>(crossing.bin) << kFineBits;
    }
    __syncthreads();
    const std::uint32_t floor = shared_floor;
    for (int bin = thread; bin < kBuckets; bin += kBlock) { counts[bin] = 0; }
    __syncthreads();

    const int warp = thread / kWarpSize;
    for (int step = 0; step < kGroupSteps; ++step) {
        const int group = static_cast<int>(blockIdx.x) * kCtaGroups + step * kWarps + warp;
        if (group >= logits.groups) { break; }
        if (column_maxima[group] < floor) { continue; }
        const LaneKeys keys = load_keys(logits, column, group, words);
#pragma unroll
        for (int i = 0; i < kLaneRows; ++i) {
            if (keys.key[i] >= floor) { atomicAdd(counts + (keys.key[i] >> kFineBits), 1U); }
        }
    }
    __syncthreads();
    publish_counts(counts, states[column].coarse, kBuckets);
}

// Copies `bins` column counts to shared memory; a __syncthreads must follow.
__device__ __forceinline__ void load_counts(const std::uint32_t* column, std::uint32_t* shared,
                                            int bins) {
    for (int bin = static_cast<int>(threadIdx.x); bin < bins; bin += kBlock) {
        shared[bin] = column[bin];
    }
}

// 3. Grid as 1. Writes nothing when at most kRescoreMaxTokens tokens are eligible.
__launch_bounds__(kBlock) __global__
    void rescore_fine_kernel(Logits logits, const SamplingConfig* configs, int columns_per_config,
                             const std::uint16_t* maxima, ColumnState* states) {
    __shared__ std::uint32_t counts[kBuckets];
    __shared__ int shared_bucket;
    const int column = static_cast<int>(blockIdx.y);
    const std::uint32_t* words;
    if (!column_words(configs, columns_per_config, column, words)) { return; }
    const std::uint16_t* column_maxima = maxima + static_cast<std::int64_t>(column) * logits.groups;
    const int thread                   = static_cast<int>(threadIdx.x);

    load_counts(states[column].coarse, counts, kBuckets);
    __syncthreads();
    if (thread == 0) { shared_bucket = find_crossing(counts, kBuckets, 0).bin; }
    __syncthreads();
    const int bucket = shared_bucket;
    if (bucket < 0) { return; }
    for (int bin = thread; bin < kFineBins; bin += kBlock) { counts[bin] = 0; }
    __syncthreads();

    const int warp = thread / kWarpSize;
    for (int step = 0; step < kGroupSteps; ++step) {
        const int group = static_cast<int>(blockIdx.x) * kCtaGroups + step * kWarps + warp;
        if (group >= logits.groups) { break; }
        if ((column_maxima[group] >> kFineBits) < bucket) { continue; }
        const LaneKeys keys = load_keys(logits, column, group, words);
#pragma unroll
        for (int i = 0; i < kLaneRows; ++i) {
            if (static_cast<int>(keys.key[i] >> kFineBits) == bucket) {
                atomicAdd(counts + (keys.key[i] & (kFineBins - 1)), 1U);
            }
        }
    }
    __syncthreads();
    publish_counts(counts, states[column].fine, kFineBins);
}

// 4. Grid as 1.
__launch_bounds__(kBlock) __global__
    void rescore_collect_kernel(Logits logits, const SamplingConfig* configs,
                                int columns_per_config, const std::uint16_t* maxima,
                                ColumnState* states) {
    __shared__ std::uint32_t coarse[kBuckets];
    __shared__ std::uint32_t fine[kFineBins];
    __shared__ std::uint32_t shared_smallest;
    const int column = static_cast<int>(blockIdx.y);
    const std::uint32_t* words;
    if (!column_words(configs, columns_per_config, column, words)) { return; }
    const std::uint16_t* column_maxima = maxima + static_cast<std::int64_t>(column) * logits.groups;
    ColumnState& state                 = states[column];
    const int thread                   = static_cast<int>(threadIdx.x);

    load_counts(state.coarse, coarse, kBuckets);
    load_counts(state.fine, fine, kFineBins);
    __syncthreads();
    if (thread == 0) {
        const Crossing bucket = find_crossing(coarse, kBuckets, 0);
        if (bucket.bin < 0) {
            shared_smallest = 1U;
        } else {
            // The bucket's own counts pass the limit, so some bin of it is found.
            const Crossing bin = find_crossing(fine, kFineBins, bucket.above);
            shared_smallest    = (static_cast<std::uint32_t>(bucket.bin) << kFineBits) +
                                 static_cast<std::uint32_t>(bin.bin) + 1U;
        }
    }
    __syncthreads();
    const std::uint32_t smallest = shared_smallest;

    const int warp = thread / kWarpSize;
    for (int step = 0; step < kGroupSteps; ++step) {
        const int group = static_cast<int>(blockIdx.x) * kCtaGroups + step * kWarps + warp;
        if (group >= logits.groups) { break; }
        if (column_maxima[group] < smallest) { continue; }
        const LaneKeys keys = load_keys(logits, column, group, words);
#pragma unroll
        for (int i = 0; i < kLaneRows; ++i) {
            if (keys.key[i] >= smallest) {
                const std::uint32_t place = atomicAdd(&state.count, 1U);
                state.ids[place]          = keys.first + i;
            }
        }
    }
}

// 5. Grid [kRescoreMaxTokens / kWarps, C], warp w of CTA x scoring place x * kWarps + w. Each lane
// sums eight products per step. K is a multiple of kGroupRows.
__launch_bounds__(kBlock) __global__
    void rescore_score_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                              std::int32_t inputs, __nv_bfloat16* logits,
                              std::int64_t physical_rows, const ColumnState* states) {
    const int column         = static_cast<int>(blockIdx.y);
    const ColumnState& state = states[column];
    const auto place = static_cast<std::uint32_t>(blockIdx.x * kWarps + threadIdx.x / kWarpSize);
    if (place >= state.count) { return; }
    const std::int32_t token = state.ids[place];
    const auto* row =
        reinterpret_cast<const uint4*>(weight + static_cast<std::int64_t>(token) * inputs);
    const auto* input =
        reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(column) * inputs);
    float sum = 0.0F;
    for (int pack = static_cast<int>(threadIdx.x % kWarpSize); pack < inputs / kLaneRows;
         pack += kWarpSize) {
        const uint4 w  = row[pack];
        const uint4 v  = input[pack];
        const auto* ws = reinterpret_cast<const __nv_bfloat162*>(&w);
        const auto* vs = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int pair = 0; pair < kLaneRows / 2; ++pair) {
            const float2 a = __bfloat1622float2(ws[pair]);
            const float2 b = __bfloat1622float2(vs[pair]);
            sum            = fmaf(a.x, b.x, sum);
            sum            = fmaf(a.y, b.y, sum);
        }
    }
    sum = warp_sum(sum);
    if (threadIdx.x % kWarpSize == 0) {
        logits[static_cast<std::int64_t>(column) * physical_rows + token] = __float2bfloat16(sum);
    }
}

} // namespace ninfer::ops::rescore
