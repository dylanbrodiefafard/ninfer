#pragma once

// ninfer::ops::detail - building blocks of the cluster-cooperative most-significant-digit radix
// select over FP32 scores, shared by qsa_index_select and index_select: the order-preserving key,
// warp and CTA scans, the warp-aggregated histogram add and the per-pass digit decision.

#include "ops/common/cluster.cuh"
#include "ops/common/warp.cuh"

#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr int kRadixBins = 256;
static_assert(kRadixBins == 8 * kWarpSize);

// Unsigned comparison of the keys orders finite FP32 scores like FP32 comparison; every finite
// score maps above zero.
__device__ __forceinline__ std::uint32_t score_key(float score) {
    const std::uint32_t bits = __float_as_uint(score);
    return (bits & 0x80000000U) != 0 ? ~bits : bits | 0x80000000U;
}

// Inclusive warp prefix sum.
__device__ __forceinline__ int warp_inclusive_scan(int value, int lane) {
#pragma unroll
    for (int offset = 1; offset < kWarpSize; offset <<= 1) {
        const int other = __shfl_up_sync(kFullWarpMask, value, offset);
        if (lane >= offset) { value += other; }
    }
    return value;
}

// Exclusive prefix sum of `value` over a CTA of Threads threads (a multiple of 32, at most 1024)
// in thread order; *total receives the CTA sum. warp_totals is shared [Threads / 32]. Every thread
// must call it. Three barriers: the warp totals are published, scanned by warp 0, and kept intact
// until every thread has read them.
template <int Threads>
__device__ __forceinline__ int block_exclusive_scan(int value, int* warp_totals, int* total) {
    static_assert(Threads % kWarpSize == 0 && Threads <= 32 * kWarpSize);
    constexpr int kWarps = Threads / kWarpSize;
    const int lane       = static_cast<int>(threadIdx.x) % kWarpSize;
    const int warp       = static_cast<int>(threadIdx.x) / kWarpSize;
    const int inclusive  = warp_inclusive_scan(value, lane);
    if (lane == kWarpSize - 1) { warp_totals[warp] = inclusive; }
    __syncthreads();
    if (warp == 0) {
        const int own = lane < kWarps ? warp_totals[lane] : 0;
        const int sum = warp_inclusive_scan(own, lane);
        if (lane < kWarps) { warp_totals[lane] = sum; }
    }
    __syncthreads();
    const int before = warp == 0 ? 0 : warp_totals[warp - 1];
    *total           = warp_totals[kWarps - 1];
    __syncthreads();
    return before + inclusive - value;
}

// Adds one to histogram[digit] for every calling lane, one shared atomic per distinct digit of
// the warp (scores of nearby magnitude share their leading digits, so lanes collide heavily).
// `active` is the ballot of the calling lanes.
__device__ __forceinline__ void histogram_add(int* histogram, unsigned digit, unsigned active,
                                              int lane) {
    const unsigned peers = __match_any_sync(active, digit);
    if (lane == __ffs(peers) - 1) { atomicAdd(&histogram[digit], __popc(peers)); }
}

// One digit decision of the select, run by one full warp: totals[256] are the counts of the
// current digit among keys matching the decided prefix. With `remaining` >= 1 keys still to rank
// from the top, finds the digit d whose bin holds the remaining-th largest key, and writes
// prefix | (d << shift) to *next_prefix and the rank left inside that bin to *next_remaining
// (exactly one lane writes; a caller barrier publishes them). Lane l owns digits 255 - 8 l ..
// 248 - 8 l.
__device__ __forceinline__ void radix_digit_decision(const int* totals, std::uint32_t prefix,
                                                     int shift, int remaining, int lane,
                                                     std::uint32_t* next_prefix,
                                                     int* next_remaining) {
    int counts[8];
    int lane_total = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        counts[j] = totals[kRadixBins - 1 - 8 * lane - j];
        lane_total += counts[j];
    }
    const int through = warp_inclusive_scan(lane_total, lane);
    int above         = through - lane_total;
    if (above < remaining && remaining <= through) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (above + counts[j] >= remaining) {
                const auto digit = static_cast<std::uint32_t>(kRadixBins - 1 - 8 * lane - j);
                *next_prefix     = prefix | (digit << shift);
                *next_remaining  = remaining - above;
                break;
            }
            above += counts[j];
        }
    }
}

} // namespace ninfer::ops::detail
