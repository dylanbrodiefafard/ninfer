#include "core/host_memory.h"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace ninfer {
namespace {

// The first line of `path`, or nullopt when the file cannot be opened.
std::optional<std::string> first_line(const std::filesystem::path& path) {
    std::ifstream stream(path);
    if (!stream) { return std::nullopt; }
    std::string line;
    std::getline(stream, line);
    return line;
}

std::uint64_t parse_bytes(std::string_view text, const std::filesystem::path& path) {
    std::uint64_t value     = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::runtime_error("malformed " + path.string() + ": '" + std::string(text) + "'");
    }
    return value;
}

std::optional<std::uint64_t> cgroup_headroom() {
    std::ifstream groups("/proc/self/cgroup");
    std::string line;
    std::optional<std::string> group;
    while (std::getline(groups, line)) {
        if (line.starts_with("0::")) { group = line.substr(3); }
    }
    if (!group) { return std::nullopt; }
    const std::filesystem::path directory =
        std::filesystem::path("/sys/fs/cgroup") / std::filesystem::path(*group).relative_path();
    const auto max     = first_line(directory / "memory.max");
    const auto current = first_line(directory / "memory.current");
    if (!max || !current || *max == "max") { return std::nullopt; }
    const std::uint64_t limit = parse_bytes(*max, directory / "memory.max");
    const std::uint64_t used  = parse_bytes(*current, directory / "memory.current");
    return limit > used ? limit - used : 0;
}

} // namespace

std::uint64_t HostMemoryBudget::bytes() const noexcept {
    return std::min(mem_available_bytes,
                    cgroup_headroom_bytes.value_or(std::numeric_limits<std::uint64_t>::max()));
}

HostMemoryBudget host_memory_budget() {
    std::ifstream meminfo("/proc/meminfo");
    if (!meminfo) { throw std::runtime_error("cannot read /proc/meminfo"); }
    std::string key;
    std::uint64_t kib = 0;
    while (meminfo >> key >> kib) {
        if (key == "MemAvailable:") {
            if (kib > std::numeric_limits<std::uint64_t>::max() / 1024) {
                throw std::runtime_error("MemAvailable overflows 64-bit bytes");
            }
            return {.mem_available_bytes = kib * 1024, .cgroup_headroom_bytes = cgroup_headroom()};
        }
        meminfo.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    throw std::runtime_error("available host RAM is missing from /proc/meminfo");
}

} // namespace ninfer
