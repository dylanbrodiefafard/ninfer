#pragma once

#include "ninfer/ops/expert_route.h"

namespace ninfer::ops::detail {

// Clamp malformed ids for safe indexing, without turning a supported inactive slot into a route.
template <int Experts, bool AllowInactive = false>
__device__ __forceinline__ int moe_clamped_expert(int id) {
    if constexpr (AllowInactive) {
        if (id == kInactiveExpertRoute) { return kInactiveExpertRoute; }
    }
    return min(max(id, 0), Experts - 1);
}

} // namespace ninfer::ops::detail
