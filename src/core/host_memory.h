#pragma once

// The host memory budget a startup allocation is checked against.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace ninfer {

// Host memory a startup check leaves available after the regions it admits, so that pinned or
// prefaulted allocations do not drive the host into swap or the OOM killer.
inline constexpr std::uint64_t kHostMemoryHeadroomBytes = std::uint64_t{4} << 30;

struct HostMemoryBudget {
    // MemAvailable from /proc/meminfo (host-wide, also inside a container).
    std::uint64_t mem_available_bytes = 0;
    // The process's cgroup v2 group: memory.max minus the part of memory.current the kernel
    // cannot reclaim without swapping, cgroup_memory_headroom(); nullopt without a cgroup v2 group
    // or with memory.max "max".
    std::optional<std::uint64_t> cgroup_headroom_bytes;

    // The smaller of the two.
    [[nodiscard]] std::uint64_t bytes() const noexcept;
};

/**
 * Reads the budget: /proc/meminfo, then the cgroup v2 group cgroup_v2_group() finds in
 * /proc/self/cgroup and its memory.max, memory.current and memory.stat under /sys/fs/cgroup. A
 * group whose files are absent imposes no limit; cgroup v1 hierarchies and ancestors' limits are
 * not consulted. Throws std::runtime_error when /proc/meminfo has no MemAvailable or a present
 * cgroup file is malformed.
 */
[[nodiscard]] HostMemoryBudget host_memory_budget();

// Throws std::runtime_error, naming `what` and the budget, unless the host memory budget covers
// `pending_bytes` more plus kHostMemoryHeadroomBytes.
void require_host_memory(std::string_view what, std::uint64_t pending_bytes);

// The cgroup v2 group path of a /proc/self/cgroup text (its "0::" line), or nullopt for a cgroup
// v1-only process.
[[nodiscard]] std::optional<std::string> cgroup_v2_group(std::string_view proc_self_cgroup);

/**
 * Headroom of a cgroup v2 group from its memory.max, memory.current and memory.stat texts:
 * max - (current - inactive_file), 0 when that is negative, nullopt for max "max". Inactive file
 * pages are reclaimed before the group hits max, as MemAvailable counts reclaimable cache as
 * available; active file pages are counted as used. Throws std::runtime_error naming `group` on
 * a malformed number or a memory.stat without inactive_file.
 */
[[nodiscard]] std::optional<std::uint64_t> cgroup_memory_headroom(std::string_view max,
                                                                  std::string_view current,
                                                                  std::string_view stat,
                                                                  std::string_view group);

} // namespace ninfer
