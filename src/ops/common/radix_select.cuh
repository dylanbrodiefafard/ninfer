#pragma once

// ninfer::ops::detail - most-significant-digit radix select over FP32 scores: the order-preserving
// key, warp and CTA scans, the warp-aggregated histogram add and the per-pass digit decision of
// the cluster-cooperative select (qsa_index_select), and the CTA-local select with its ordered
// listing (index_select).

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
// (exactly one lane writes; a caller barrier publishes them). With `full` non-null the same lane
// also writes whether that bin holds exactly the keys still to rank (they are then all taken).
// Lane l owns digits 255 - 8 l .. 248 - 8 l.
__device__ __forceinline__ void radix_digit_decision(const int* totals, std::uint32_t prefix,
                                                     int shift, int remaining, int lane,
                                                     std::uint32_t* next_prefix,
                                                     int* next_remaining, int* full = nullptr) {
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
                if (full != nullptr) { *full = counts[j] == remaining - above ? 1 : 0; }
                break;
            }
            above += counts[j];
        }
    }
}

// CTA-local select. A select over `length` keys (generic pointer: shared or global memory) finds
// the keys to take as a masked threshold: key != 0 is taken when (key & mask) > prefix, or when
// (key & mask) == prefix and fewer than `remaining` such ties precede it in key order. Key 0 is
// invalid and never taken.
struct CtaSelect {
    std::uint32_t prefix = 0;
    std::uint32_t mask   = 0;
    int remaining        = 0;
};

// Shared scratch of the CTA-local select and listing. kCtaSelectSegments bounds the listing's
// segments (one per thread at most).
inline constexpr int kCtaSelectSegments = 1024;

struct CtaSelectScratch {
    int histogram[kRadixBins];
    int above[kCtaSelectSegments]; // per listing segment: taken-above count, then its prefix
    int ties[kCtaSelectSegments];  // per listing segment: tie count, then its prefix
    int warp_totals[32];
    std::uint32_t prefix;
    int remaining;
    int full;
};

// Finds the `need` largest of the `valid` nonzero keys among keys[0, length): at most four 8-bit
// passes from the top digit, each a histogram of the keys that match the decided digits and a
// digit decision by warp 0. The select stops early once the chosen bin holds exactly the keys
// still needed (they are all taken), so the mask covers only the decided digits. When valid <=
// need every valid key is taken (mask 0, remaining = valid) without touching the scratch. Every
// thread must call it with the same arguments; when it ranks, it ends with a barrier, so the keys
// and scratch may be reused afterwards.
template <int Threads>
__device__ CtaSelect cta_select(const std::uint32_t* keys, int length, int valid, int need,
                                CtaSelectScratch& sm) {
    static_assert(Threads % kWarpSize == 0 && Threads >= kRadixBins);
    CtaSelect r;
    if (valid <= need) {
        r.remaining = valid;
        return r;
    }
    r.remaining      = need;
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread % kWarpSize;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (thread < kRadixBins) { sm.histogram[thread] = 0; }
        __syncthreads();
        for (int base = 0; base < length; base += Threads) {
            const int i             = base + thread;
            const std::uint32_t key = i < length ? keys[i] : 0U;
            const bool counted      = key != 0U && (key & r.mask) == r.prefix;
            const unsigned active   = __ballot_sync(kFullWarpMask, counted);
            if (counted) { histogram_add(sm.histogram, (key >> shift) & 0xFFU, active, lane); }
        }
        __syncthreads();
        if (thread < kWarpSize) {
            // The decision exists whenever the matching keys cover `remaining`; the defaults keep
            // a select over inconsistent keys (an unspecified result) well defined.
            if (lane == 0) {
                sm.prefix    = r.prefix;
                sm.remaining = r.remaining;
                sm.full      = 1;
            }
            __syncwarp();
            radix_digit_decision(sm.histogram, r.prefix, shift, r.remaining, lane, &sm.prefix,
                                 &sm.remaining, &sm.full);
        }
        __syncthreads();
        r.prefix    = sm.prefix;
        r.remaining = sm.remaining;
        r.mask |= 0xFFU << shift;
        const bool full = sm.full != 0;
        // Every thread has read the decision before the next pass may overwrite it.
        __syncthreads();
        if (full) { break; }
    }
    return r;
}

// Lists the keys `select` takes in index order: write(position, index) for every taken key i of
// keys[0, length), positions 0, 1, ... in ascending i. The keys are split into at most
// min(Threads, kCtaSelectSegments) segments of a multiple of 32 keys; warps count each segment's
// taken-above keys and ties, a CTA scan turns the counts into segment offsets, and each warp lists
// its segments with ballots. Every thread must call it; it ends with a barrier.
template <int Threads, class Write>
__device__ void cta_list_selected(const std::uint32_t* keys, int length, const CtaSelect& select,
                                  CtaSelectScratch& sm, const Write& write) {
    static_assert(Threads <= kCtaSelectSegments);
    constexpr int kWarps = Threads / kWarpSize;
    const int thread     = static_cast<int>(threadIdx.x);
    const int lane       = thread % kWarpSize;
    const int warp       = thread / kWarpSize;
    const int per_thread = (length + Threads - 1) / Threads;
    const int segment    = kWarpSize * ((per_thread + kWarpSize - 1) / kWarpSize);
    const int segments   = segment > 0 ? (length + segment - 1) / segment : 0;
    const auto classify  = [&](std::uint32_t key, bool& above, bool& tie) {
        const std::uint32_t masked = key & select.mask;
        above                      = key != 0U && masked > select.prefix;
        tie                        = key != 0U && masked == select.prefix;
    };
    for (int s = warp; s < segments; s += kWarps) {
        int above_count = 0;
        int tie_count   = 0;
        for (int base = s * segment; base < min(length, (s + 1) * segment); base += kWarpSize) {
            const int i             = base + lane;
            const std::uint32_t key = i < length ? keys[i] : 0U;
            bool above              = false;
            bool tie                = false;
            classify(key, above, tie);
            above_count += __popc(__ballot_sync(kFullWarpMask, above));
            tie_count += __popc(__ballot_sync(kFullWarpMask, tie));
        }
        if (lane == 0) {
            sm.above[s] = above_count;
            sm.ties[s]  = tie_count;
        }
    }
    __syncthreads();
    int total             = 0;
    const int own_above   = thread < segments ? sm.above[thread] : 0;
    const int own_ties    = thread < segments ? sm.ties[thread] : 0;
    const int above_first = block_exclusive_scan<Threads>(own_above, sm.warp_totals, &total);
    const int ties_first  = block_exclusive_scan<Threads>(own_ties, sm.warp_totals, &total);
    if (thread < segments) {
        sm.above[thread] = above_first;
        sm.ties[thread]  = ties_first;
    }
    __syncthreads();
    const unsigned lower = (1U << lane) - 1U;
    for (int s = warp; s < segments; s += kWarps) {
        int above_before = sm.above[s];
        int ties_before  = sm.ties[s];
        for (int base = s * segment; base < min(length, (s + 1) * segment); base += kWarpSize) {
            const int i             = base + lane;
            const std::uint32_t key = i < length ? keys[i] : 0U;
            bool above              = false;
            bool tie                = false;
            classify(key, above, tie);
            const unsigned above_mask = __ballot_sync(kFullWarpMask, above);
            const unsigned tie_mask   = __ballot_sync(kFullWarpMask, tie);
            const int a               = above_before + __popc(above_mask & lower);
            const int t               = ties_before + __popc(tie_mask & lower);
            if (above) {
                write(a + min(t, select.remaining), i);
            } else if (tie && t < select.remaining) {
                write(a + t, i);
            }
            above_before += __popc(above_mask);
            ties_before += __popc(tie_mask);
        }
    }
    __syncthreads();
}

} // namespace ninfer::ops::detail
