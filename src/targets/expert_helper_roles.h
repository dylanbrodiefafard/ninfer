#pragma once

#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace ninfer::targets {
// One device on a helper's PCIe path, as sysfs reports the link that device terminates.
struct PciPathDevice {
    std::string address;             // domain:bus:device.function
    std::int32_t max_speed_dgts = 0; // max_link_speed in tenths of GT/s (32.0 GT/s is 320)
    std::int32_t trained_width  = 0; // current_link_width in lanes
};

// A helper's path from its GPU function up to and including its root port (the device whose
// parent is the host bridge). Every physical link on the path is reported by both of its ends,
// and both ends are on the path, so the minimum over devices of max speed times trained width is
// the slowest link's min(max speed of its ends) times its trained width.
struct PciLinkPath {
    std::vector<PciPathDevice> devices; // GPU function first, root port last; never empty

    // The slowest link's capacity in tenths of GT/s times lanes (a Gen4 x4 link is 640).
    [[nodiscard]] std::int64_t capacity() const;
};

// Reads the path of `address` under a sysfs tree: `sysfs_root`/bus/pci/devices/`address` must be
// a link into `sysfs_root`/devices/pci<domain>:<bus>/.../`address`, as on Linux. Reads
// max_link_speed and current_link_width of every device on the path, never current_link_speed,
// which downtrains at idle. Throws std::runtime_error naming the path and file for a missing
// device or a missing or unparsable link file (including "Unknown" and a width of 0). No device
// runtime is touched.
[[nodiscard]] PciLinkPath read_pci_link_path(const std::filesystem::path& sysfs_root,
                                             const std::string& address);

// The current_link_speed of `address` under a sysfs tree, in tenths of GT/s: a startup log of
// the link a device trained under load, never an input to the role rule. Throws
// std::runtime_error naming the file when it is missing or unparsable.
[[nodiscard]] std::int32_t read_pci_current_link_speed(const std::filesystem::path& sysfs_root,
                                                       const std::string& address);

// Whether two paths share an upstream link: some device below the host bridge is on both.
[[nodiscard]] bool paths_share_uplink(const PciLinkPath& a, const PciLinkPath& b);

// The two helpers' roles. Indices refer to the command-line order of the addresses.
struct ExpertHelperRoleAssignment {
    std::size_t hot = 0;              // 0 or 1
    std::array<PciLinkPath, 2> paths; // by command-line index
    bool shared_uplink = false;

    [[nodiscard]] std::size_t cold() const noexcept { return 1 - hot; }
};

// The role rule for two helpers. Auto: the larger path capacity is hot, and on a tie the first
// address. Ordered: the first address is hot, and its capacity below the second's throws
// std::invalid_argument naming both capacities. Requires exactly two distinct addresses (throws
// std::invalid_argument otherwise); sysfs errors propagate from read_pci_link_path. Reads sysfs
// only, so it runs before any helper allocates device memory.
[[nodiscard]] ExpertHelperRoleAssignment
resolve_expert_helper_roles(const std::filesystem::path& sysfs_root,
                            std::span<const std::string> addresses, ExpertHelperRoles rule);

// One line for startup logs and errors: each helper's index, address, role, path capacity and
// slowest link, and the shared-uplink flag.
[[nodiscard]] std::string describe(const ExpertHelperRoleAssignment& roles,
                                   std::span<const std::string> addresses);
} // namespace ninfer::targets
