#pragma once

#include "ninfer/targets/deepseek_v4_1_flash/checkpoint.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/expert_route_counts.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/expert_route_counts_1214.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/expert_route_counts_1214_incumbent.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace ninfer::targets::deepseek_v4_1_flash {

// The keep tensor is contiguous LE I32 in layer-major packed order. The returned policy is
// process-lifetime storage; neither the artifact nor its continuation carries lookup counts.
[[nodiscard]] inline std::span<const std::uint64_t>
expert_route_prior(Checkpoint checkpoint, std::span<const std::byte> keep,
                   std::string_view profile) noexcept {
    if (checkpoint == Checkpoint::V1017) { return kExpertRouteCounts; }
    static_assert(std::endian::native == std::endian::little);
    if (std::ranges::equal(keep, std::as_bytes(std::span{kExpertKeep1214}))) {
        return profile == "code" ? kExpertRouteCounts1214 : kIncumbentRouteCounts1214;
    }
    // Assistant-generated routes are measured under a specific pruning mask. A different mask
    // (including the dry build) cannot use the packed counts because its slots name other experts.
    static constexpr auto uniform = [] {
        auto counts = kExpertRouteCounts1214;
        counts.fill(1);
        return counts;
    }();
    return uniform;
}

} // namespace ninfer::targets::deepseek_v4_1_flash
