#pragma once

#include "ninfer/ops/swa.h"

namespace ninfer::ops::detail {

// Largest split count of any registered geometry; swa_reduce_kernel's per-warp weights hold 128.
inline constexpr std::int32_t kSwaMaxCandidateSplit = 64;

enum class SwaRoute {
    Direct,
    SplitKv,
};

struct SwaPlan {
    SwaGeometry geometry;
    SwaRoute route;
    std::int32_t tokens;
    std::int32_t warps;
    std::int32_t query_tiles;
    std::int32_t split_capacity;
    std::int32_t max_context;
};

// Throws std::invalid_argument for an unregistered geometry/window or T, B outside 1..16, 1..12.
[[nodiscard]] SwaPlan swa_resolve_plan(SwaGeometry geometry, std::int32_t tokens,
                                       std::int32_t batch, SwaContextExecutionEnvelope envelope,
                                       std::uint32_t window);
[[nodiscard]] const char* swa_route_name(SwaRoute route);

void swa_launch(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                const Tensor& positions, const Tensor& valid_columns, const Tensor& lanes,
                float scale, const CyclicKVCacheLayerView& context, const SwaPlan& plan,
                Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l, Tensor& out,
                cudaStream_t stream);

} // namespace ninfer::ops::detail
