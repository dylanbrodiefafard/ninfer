#pragma once

#include "ninfer/ops/iq_expert_partition.h"
#include "ops/common/warp.cuh"
#include "ops/kernel/sqrt_softplus_score.cuh"

#include <cstdint>

namespace ninfer::ops::detail {

struct IqRankRoutes {
    static constexpr int kGroups     = kIqExpertsPerLayer / kWarpSize;
    static constexpr int kKeep       = kIqExpertRoutesPerToken;
    static constexpr int kCandidates = kGroups * kKeep;
    using Key                        = unsigned long long;
    static constexpr int kIdBits     = 9;
    static constexpr int kIdMask     = (1 << kIdBits) - 1;
    static_assert(kIqExpertsPerLayer % kWarpSize == 0 && kIqExpertsPerLayer <= kIdMask);
    static_assert(kKeep == 6);

    Key keys[kIqPairRouteMaxTokens][kGroups][kKeep];
    float picked[kIqPairRouteMaxTokens][kKeep];
    std::int32_t ids[kIqPairRouteMaxTokens * kKeep];
    float weights[kIqPairRouteMaxTokens * kKeep];
};

// Unsigned key order is (biased FP32 score, reverse expert id). Canonicalize signed zero and
// put NaNs below even -infinity, but above the reserved padding key.
__device__ __forceinline__ IqRankRoutes::Key iq_route_key(float biased, int expert) {
    const unsigned bits    = biased == 0.0F ? 0U : __float_as_uint(biased);
    const unsigned ordered = (bits & 0x7fffffffU) > 0x7f800000U
                                 ? 0U
                                 : bits ^ ((bits >> 31) != 0U ? 0xffffffffU : 0x80000000U);
    return (static_cast<IqRankRoutes::Key>(ordered) << IqRankRoutes::kIdBits) |
           static_cast<unsigned>(IqRankRoutes::kIdMask - expert);
}

// Precondition: list has six decreasing keys. Find the number strictly greater than key.
__device__ __forceinline__ int iq_rank_in_shortlist(const IqRankRoutes::Key* list,
                                                    IqRankRoutes::Key key) {
    if (list[3] > key) { return list[5] > key ? 6 : list[4] > key ? 5 : 4; }
    return list[1] > key ? 2 + static_cast<int>(list[2] > key) : static_cast<int>(list[0] > key);
}

// Every thread of a one-dimensional CTA of full warps calls this routine with 1 <= T <=
// min(CTA warp count, kIqPairRouteMaxTokens). First, warps stride over (token, 32-expert
// group) tiles, one expert per lane. The bitonic network keeps the six best
// in each group (any discarded expert has at least six better ones). One block barrier makes
// the shortlists visible to the merge warps, one per token. Each lane independently
// ranks one or two candidates against the warp shortlists; the unique winners recompute their
// unbiased scores instead of staging a second candidate plane in shared memory. Scores are
// stored by final rank. Warp synchronization gives the leader the scores for the original
// ordered FP32 sum. Only that warp may read the selected routes before the caller synchronizes
// the CTA. The input has at most 8 * 320 elements, so 32-bit indices suffice.
__device__ __forceinline__ void iq_rank_routes(const float* logits, const float* bias, float scale,
                                               int tokens, int stride, int experts,
                                               IqRankRoutes& routes) {
    using R         = IqRankRoutes;
    const int lane  = static_cast<int>(threadIdx.x) % kWarpSize;
    const int warp  = static_cast<int>(threadIdx.x) / kWarpSize;
    const int warps = static_cast<int>(blockDim.x) / kWarpSize;
    for (int tile = warp; tile < tokens * R::kGroups; tile += warps) {
        const int token  = tile / R::kGroups;
        const int group  = tile % R::kGroups;
        const int expert = group * kWarpSize + lane;
        R::Key key       = 0; // Below every real score, including -infinity.
        if (expert < experts) {
            const float score = sqrt_softplus_score(logits[token * stride + expert]);
            key               = iq_route_key(score + bias[expert], expert);
        }
#pragma unroll
        for (int width = 2; width <= kWarpSize; width *= 2) {
#pragma unroll
            for (int stride = width / 2; stride > 0; stride /= 2) {
                const R::Key other   = __shfl_xor_sync(kFullWarpMask, key, stride);
                const bool keep_high = ((lane & width) == 0) == ((lane & stride) == 0);
                key                  = keep_high ? max(key, other) : min(key, other);
            }
        }
        if (lane < R::kKeep) { routes.keys[token][group][lane] = key; }
    }
    __syncthreads();
    if (warp < tokens) {
        const int token = warp;
        for (int i = lane; i < R::kCandidates; i += kWarpSize) {
            const int group  = i / R::kKeep;
            const R::Key key = routes.keys[token][group][i % R::kKeep];
            if (key == 0) { continue; }
            int rank = 0;
#pragma unroll
            for (int g = 0; g < R::kGroups; ++g) {
                rank += iq_rank_in_shortlist(routes.keys[token][g], key);
            }
            if (rank < R::kKeep) {
                const int expert = R::kIdMask - static_cast<int>(key & R::kIdMask);
                routes.ids[token * R::kKeep + rank] = expert;
                routes.picked[token][rank] = sqrt_softplus_score(logits[token * stride + expert]);
            }
        }
        __syncwarp(kFullWarpMask);
        float total = 0.0F;
        if (lane == 0) {
#pragma unroll
            for (int k = 0; k < R::kKeep; ++k) { total += routes.picked[token][k]; }
        }
        total = __shfl_sync(kFullWarpMask, total, 0);
        if (lane < R::kKeep) {
            routes.weights[token * R::kKeep + lane] =
                routes.picked[token][lane] / (total + 1e-20F) * scale;
        }
    }
}

} // namespace ninfer::ops::detail
