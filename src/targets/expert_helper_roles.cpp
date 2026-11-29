#include "targets/expert_helper_roles.h"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace ninfer::targets {
namespace {
// Whether a sysfs directory name is a PCI function address, domain:bus:device.function in hex.
// The host bridge directory (pci<domain>:<bus>) is not, which ends the walk at the root port.
bool is_pci_address(std::string_view name) {
    if (name.size() != 12 || name[4] != ':' || name[7] != ':' || name[10] != '.') { return false; }
    for (std::size_t i = 0; i < name.size(); ++i) {
        if (i == 4 || i == 7 || i == 10) { continue; }
        const char c = name[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) { return false; }
    }
    return true;
}

std::string read_line(const std::filesystem::path& file) {
    std::ifstream in(file);
    std::string line;
    if (!in || !std::getline(in, line)) {
        throw std::runtime_error("expert helper roles: cannot read " + file.string());
    }
    return line;
}

// "32.0 GT/s PCIe" -> 320; "2.5 GT/s PCIe" -> 25. Anything else, "Unknown" included, throws.
std::int32_t parse_speed_dgts(const std::filesystem::path& file) {
    const std::string line = read_line(file);
    const auto fail        = [&]() -> std::int32_t {
        throw std::runtime_error("expert helper roles: unparsable link speed '" + line + "' in " +
                                 file.string());
    };
    std::int32_t whole    = 0;
    const char* const end = line.c_str() + line.size();
    auto [next, error]    = std::from_chars(line.c_str(), end, whole);
    if (error != std::errc{} || whole < 0 || whole > 1000) { return fail(); }
    std::int32_t tenths = 0;
    if (next != end && *next == '.') {
        ++next;
        if (next == end || *next < '0' || *next > '9') { return fail(); }
        tenths = *next - '0';
        ++next;
        while (next != end && *next == '0') { ++next; }
    }
    if (std::string_view(next, static_cast<std::size_t>(end - next)).substr(0, 5) != " GT/s") {
        return fail();
    }
    const std::int32_t speed = whole * 10 + tenths;
    return speed > 0 ? speed : fail();
}

std::int32_t parse_width(const std::filesystem::path& file) {
    const std::string line   = read_line(file);
    std::int32_t width       = 0;
    const auto [next, error] = std::from_chars(line.data(), line.data() + line.size(), width);
    if (error != std::errc{} || next != line.data() + line.size() || width <= 0 || width > 32) {
        throw std::runtime_error("expert helper roles: unparsable link width '" + line + "' in " +
                                 file.string());
    }
    return width;
}
} // namespace

std::int64_t PciLinkPath::capacity() const {
    if (devices.empty()) { throw std::logic_error("expert helper roles: empty PCIe path"); }
    std::int64_t slowest = std::numeric_limits<std::int64_t>::max();
    for (const PciPathDevice& device : devices) {
        slowest = std::min(slowest, std::int64_t{device.max_speed_dgts} * device.trained_width);
    }
    return slowest;
}

PciLinkPath read_pci_link_path(const std::filesystem::path& sysfs_root,
                               const std::string& address) {
    const std::filesystem::path link = sysfs_root / "bus" / "pci" / "devices" / address;
    std::error_code error;
    std::filesystem::path device = std::filesystem::canonical(link, error);
    if (error) {
        throw std::runtime_error("expert helper roles: no PCI device " + link.string() + ": " +
                                 error.message());
    }
    PciLinkPath path;
    while (is_pci_address(device.filename().string())) {
        path.devices.push_back(PciPathDevice{
            .address        = device.filename().string(),
            .max_speed_dgts = parse_speed_dgts(device / "max_link_speed"),
            .trained_width  = parse_width(device / "current_link_width"),
        });
        device = device.parent_path();
    }
    if (path.devices.empty() || path.devices.front().address != address) {
        throw std::runtime_error("expert helper roles: " + link.string() +
                                 " does not resolve to a PCI function directory");
    }
    return path;
}

std::int32_t read_pci_current_link_speed(const std::filesystem::path& sysfs_root,
                                         const std::string& address) {
    return parse_speed_dgts(sysfs_root / "bus" / "pci" / "devices" / address /
                            "current_link_speed");
}

bool paths_share_uplink(const PciLinkPath& a, const PciLinkPath& b) {
    return std::ranges::any_of(a.devices, [&](const PciPathDevice& x) {
        return std::ranges::any_of(b.devices,
                                   [&](const PciPathDevice& y) { return x.address == y.address; });
    });
}

ExpertHelperRoleAssignment resolve_expert_helper_roles(const std::filesystem::path& sysfs_root,
                                                       std::span<const std::string> addresses,
                                                       ExpertHelperRoles rule) {
    if (addresses.size() != 2 || addresses[0] == addresses[1]) {
        throw std::invalid_argument("expert helper roles need two distinct addresses");
    }
    ExpertHelperRoleAssignment roles;
    roles.paths              = {read_pci_link_path(sysfs_root, addresses[0]),
                                read_pci_link_path(sysfs_root, addresses[1])};
    roles.shared_uplink      = paths_share_uplink(roles.paths[0], roles.paths[1]);
    const std::int64_t first = roles.paths[0].capacity(), second = roles.paths[1].capacity();
    if (rule == ExpertHelperRoles::Ordered && first < second) {
        throw std::invalid_argument("--expert-helper-roles ordered makes " + addresses[0] +
                                    " hot, but its PCIe path (" + std::to_string(first) +
                                    " deci-GT/s x lanes) is slower than " + addresses[1] + "'s (" +
                                    std::to_string(second) + ")");
    }
    if (second > first) { roles.hot = 1; }
    return roles;
}

std::string describe(const ExpertHelperRoleAssignment& roles,
                     std::span<const std::string> addresses) {
    if (addresses.size() != roles.paths.size()) {
        throw std::logic_error("expert helper roles: one address per path");
    }
    std::ostringstream out;
    out << "expert-helper roles:";
    for (std::size_t i = 0; i < roles.paths.size(); ++i) {
        const PciLinkPath& path = roles.paths[i];
        const auto slowest = std::ranges::min_element(path.devices, {}, [](const PciPathDevice& d) {
            return std::int64_t{d.max_speed_dgts} * d.trained_width;
        });
        out << " helper" << i << '=' << addresses[i]
            << " role=" << (i == roles.hot ? "hot" : "cold") << " path-capacity=" << path.capacity()
            << " slowest=" << slowest->address << '(' << slowest->max_speed_dgts / 10 << '.'
            << slowest->max_speed_dgts % 10 << "GT/s x" << slowest->trained_width << ')';
    }
    out << " shared-uplink=" << (roles.shared_uplink ? "yes" : "no");
    return out.str();
}
} // namespace ninfer::targets
