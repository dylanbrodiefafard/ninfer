#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace ninfer::targets::qwen3_8_flash_next {

// Owning lifetime decode/verify routed-set totals, layer-major [48,512]. Codec order is
// NVFP4, F3G32. Prefill is excluded; rejected verification proposals are included.
struct ExpertRouteProfile {
    std::vector<std::uint64_t> decode_lookups;
    std::array<std::uint64_t, 2> lookups{};
    std::array<std::uint64_t, 2> misses{};
    std::uint64_t miss_bytes = 0;
    std::uint64_t rounds     = 0;
};

// Reserve a private timestamped per-start directory beside the stem and return it (empty when
// the stem is empty, i.e. disabled). The directory holds the start's snapshot history.
[[nodiscard]] std::filesystem::path reserve_expert_route_profile(const std::filesystem::path& stem);

// Publish one cumulative snapshot of the start as `routes-<sequence, 6 digits>-<unix seconds>.json`
// in `directory`, never replacing an earlier file: a single Program owns the directory and passes
// a strictly increasing `sequence`, so names sort in write order. Closes a same-directory
// temporary file before the atomic rename. Invalid shape or I/O failure throws and publishes
// nothing; earlier snapshots stay intact. Returns the published path.
std::filesystem::path write_expert_route_profile(const std::filesystem::path& directory,
                                                 std::uint64_t sequence,
                                                 const ExpertRouteProfile& profile,
                                                 double uptime_s);

} // namespace ninfer::targets::qwen3_8_flash_next
