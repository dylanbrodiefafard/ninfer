#pragma once

// Test fixture: the fixed-slot pools a helper-mode Program hands the ExpertResidency, filled with
// the pinned records (ExpertTiers::pinned_pools).

#include "core/arena.h"
#include "ninfer/ops/moe_expert_cache.h"
#include "runtime/expert_offload_names.h"
#include "runtime/expert_offload/expert_residency.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>

namespace ninfer::targets::qwen3_8_flash_next {

// Pools of plan's fixed slots in which entry e with primary_slots[e] >= 0 holds record_of(e) at its
// slot; codecs and primary_slots are indexed by layer-major entry.
inline std::array<DeviceBuffer, ops::kMoeCacheCodecTags>
filled_pinned_pools(const ExpertSlotPlan& plan, std::span<const ops::MoeExpertCodec> codecs,
                    std::span<const std::int32_t> primary_slots,
                    const std::function<std::span<const std::byte>(std::size_t)>& record_of) {
    std::array<DeviceBuffer, ops::kMoeCacheCodecTags> pools;
    for (std::size_t tag = 0; tag < pools.size(); ++tag) {
        if (plan.slots[tag] > 0) {
            pools[tag] = DeviceBuffer(static_cast<std::size_t>(plan.slots[tag]) *
                                      static_cast<std::size_t>(ops::moe_expert_record_bytes(
                                          static_cast<ops::MoeExpertCodec>(tag))));
        }
    }
    for (std::size_t entry = 0; entry < primary_slots.size(); ++entry) {
        if (primary_slots[entry] < 0) { continue; }
        const std::span<const std::byte> record = record_of(entry);
        auto& pool                              = pools[static_cast<std::size_t>(codecs[entry])];
        const auto offset = static_cast<std::size_t>(primary_slots[entry]) * record.size();
        if (offset + record.size() > pool.bytes) {
            throw std::out_of_range("pinned record outside its pool");
        }
        if (cudaMemcpy(static_cast<std::byte*>(pool.p) + offset, record.data(), record.size(),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            throw std::runtime_error("pinned pool fill failed");
        }
    }
    return pools;
}

} // namespace ninfer::targets::qwen3_8_flash_next
