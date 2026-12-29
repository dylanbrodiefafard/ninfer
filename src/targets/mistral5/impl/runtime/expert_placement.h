#pragma once

// Where the routed experts live (plans/mistral5-nano-helper.md, Section 3.1): written once by the
// placement planner at startup and read by the expert cache, the residency and the helper.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::targets::mistral5 {

// The one durable home of a record: a slot of the primary outside the cache, host RAM (the tail),
// or the bank of a helper.
enum class ExpertHome : std::uint8_t { Primary, Host, Helper0, Helper1 };

inline constexpr std::size_t kExpertHomes = 4;

// Both are indexed by record = layer * experts + expert.
struct ExpertPlacement {
    std::vector<ExpertHome> home;
    // Helper records with a second copy in host RAM, the source of a mirror on the primary. Ignored
    // for the other homes.
    std::vector<bool> host_copy;
};

} // namespace ninfer::targets::mistral5
