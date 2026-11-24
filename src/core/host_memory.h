#pragma once

// The host memory budget a startup allocation is checked against.

#include <cstddef>
#include <cstdint>
#include <optional>

namespace ninfer {

// Host memory a startup check leaves available after the regions it admits, so that pinned or
// prefaulted allocations do not drive the host into swap or the OOM killer.
inline constexpr std::uint64_t kHostMemoryHeadroomBytes = std::uint64_t{4} << 30;

struct HostMemoryBudget {
    // MemAvailable from /proc/meminfo (host-wide, also inside a container).
    std::uint64_t mem_available_bytes = 0;
    // memory.max minus memory.current of the process's cgroup v2 group (0 when current exceeds
    // max); nullopt without a cgroup v2 group or with memory.max "max".
    std::optional<std::uint64_t> cgroup_headroom_bytes;

    // The smaller of the two.
    [[nodiscard]] std::uint64_t bytes() const noexcept;
};

/**
 * Reads the budget: /proc/meminfo, then the "0::" line of /proc/self/cgroup and that group's
 * memory.max and memory.current under /sys/fs/cgroup. A group whose files are absent imposes no
 * limit. Ancestors' limits are not consulted. Throws std::runtime_error when /proc/meminfo has no
 * MemAvailable or a present cgroup file is malformed.
 */
[[nodiscard]] HostMemoryBudget host_memory_budget();

} // namespace ninfer
