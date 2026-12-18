#pragma once

// ninfer::ops - sqrt_softplus_route (include/ninfer/ops/sqrt_softplus_route.h).
//
// Mapping: one warp per column, eight columns per CTA; lane l holds experts l + 32 i (i < 10).
// A masked warp skips a negative position uniformly before reading its logits. For a live column,
// each of the K selection rounds is a warp argmax over (biased score, lower expert) with xor
// shuffles; the winner's lane retires it. No shared memory.

#include "ninfer/ops/sqrt_softplus_route.h"

#include "ops/common/warp.cuh"
#include "ops/kernel/sqrt_softplus_score.cuh"

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kRouteWarpsPerCta = 8;
inline constexpr int kRouteSlots       = kSqrtSoftplusMaxExperts / kWarpSize;
inline constexpr int kNoRouteCandidate = kSqrtSoftplusMaxExperts;

template <bool MaskPositions>
__global__ void
sqrt_softplus_route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                           std::int32_t experts, std::int32_t stride, std::int32_t top_k,
                           float route_scale, std::int32_t columns,
                           const std::int32_t* __restrict__ positions,
                           std::int32_t* __restrict__ ids, float* __restrict__ weights) {
    const int lane   = static_cast<int>(threadIdx.x) % kWarpSize;
    const int column = static_cast<int>(blockIdx.x) * kRouteWarpsPerCta +
                       static_cast<int>(threadIdx.x) / kWarpSize;
    if (column >= columns) { return; }
    if constexpr (MaskPositions) {
        if (positions[column] < 0) {
            if (lane < top_k) {
                const std::int64_t out = static_cast<std::int64_t>(column) * top_k + lane;
                ids[out]               = kInactiveExpertRoute;
                weights[out]           = 0.0F;
            }
            return;
        }
    }
    float score[kRouteSlots];
    float biased[kRouteSlots];
#pragma unroll
    for (int i = 0; i < kRouteSlots; ++i) {
        const int e = lane + kWarpSize * i;
        if (e < experts) {
            const float x = logits[static_cast<std::int64_t>(column) * stride + e];
            score[i]      = detail::sqrt_softplus_score(x);
            biased[i]     = score[i] + bias[e];
        } else {
            score[i]  = 0.0F;
            biased[i] = -INFINITY;
        }
    }
    float chosen[kSqrtSoftplusMaxTopK];
    int chosen_id[kSqrtSoftplusMaxTopK];
    float total      = 0.0F;
    unsigned retired = 0;
#pragma unroll
    for (int k = 0; k < kSqrtSoftplusMaxTopK; ++k) {
        if (k >= top_k) { break; }
        float best   = -INFINITY;
        int best_id  = kNoRouteCandidate;
        float best_s = 0.0F;
#pragma unroll
        for (int i = 0; i < kRouteSlots; ++i) {
            const int e = lane + kWarpSize * i;
            if (e < experts && (retired & (1U << i)) == 0 &&
                (biased[i] > best || (biased[i] == best && e < best_id))) {
                best    = biased[i];
                best_id = e;
                best_s  = score[i];
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other   = __shfl_xor_sync(kFullWarpMask, best, offset);
            const int other_id  = __shfl_xor_sync(kFullWarpMask, best_id, offset);
            const float other_s = __shfl_xor_sync(kFullWarpMask, best_s, offset);
            if (other > best || (other == best && other_id < best_id)) {
                best    = other;
                best_id = other_id;
                best_s  = other_s;
            }
        }
        if (best_id == kNoRouteCandidate) {
            // Only unordered ranks remain. Pick the lowest live ID, as in the fused route.
#pragma unroll
            for (int i = 0; i < kRouteSlots; ++i) {
                const auto live = __ballot_sync(kFullWarpMask, lane + kWarpSize * i < experts &&
                                                                   (retired & (1U << i)) == 0);
                if (live == 0) { continue; }
                const int source = __ffs(static_cast<int>(live)) - 1;
                best_id          = source + kWarpSize * i;
                best_s           = __shfl_sync(kFullWarpMask, score[i], source);
                break;
            }
        }
        chosen[k]    = best_s;
        chosen_id[k] = best_id;
        total += best_s;
        if (best_id < experts && best_id % kWarpSize == lane) {
            retired |= 1U << (best_id / kWarpSize);
        }
    }
    if (lane < top_k) {
        float mine = 0.0F;
        int id     = 0;
#pragma unroll
        for (int k = 0; k < kSqrtSoftplusMaxTopK; ++k) {
            if (k == lane) {
                mine = chosen[k];
                id   = chosen_id[k];
            }
        }
        const std::int64_t out = static_cast<std::int64_t>(column) * top_k + lane;
        ids[out]               = id;
        weights[out]           = mine / (total + 1e-20F) * route_scale;
    }
}

} // namespace ninfer::ops
