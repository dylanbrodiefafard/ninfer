#include "core/host_memory.h"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace ninfer {
namespace {

// The contents of `path`, or nullopt when the file cannot be opened.
std::optional<std::string> read_text(const std::filesystem::path& path) {
    std::ifstream stream(path);
    if (!stream) { return std::nullopt; }
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::string_view trim(std::string_view text) {
    while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) { text.remove_suffix(1); }
    return text;
}

std::uint64_t parse_bytes(std::string_view text, std::string_view what, std::string_view group) {
    std::uint64_t value     = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (text.empty() || error != std::errc{} || end != text.data() + text.size()) {
        throw std::runtime_error("malformed " + std::string(what) + " of cgroup '" +
                                 std::string(group) + "': '" + std::string(text) + "'");
    }
    return value;
}

} // namespace

std::uint64_t HostMemoryBudget::bytes() const noexcept {
    return std::min(mem_available_bytes,
                    cgroup_headroom_bytes.value_or(std::numeric_limits<std::uint64_t>::max()));
}

std::optional<std::string> cgroup_v2_group(std::string_view proc_self_cgroup) {
    while (!proc_self_cgroup.empty()) {
        const std::size_t end       = proc_self_cgroup.find('\n');
        const std::string_view line = proc_self_cgroup.substr(0, end);
        if (line.starts_with("0::")) { return std::string(line.substr(3)); }
        if (end == std::string_view::npos) { break; }
        proc_self_cgroup.remove_prefix(end + 1);
    }
    return std::nullopt;
}

std::optional<std::uint64_t> cgroup_memory_headroom(std::string_view max, std::string_view current,
                                                    std::string_view stat, std::string_view group) {
    if (trim(max) == "max") { return std::nullopt; }
    const std::uint64_t limit = parse_bytes(trim(max), "memory.max", group);
    const std::uint64_t used  = parse_bytes(trim(current), "memory.current", group);
    std::optional<std::uint64_t> inactive_file;
    while (!stat.empty()) {
        const std::size_t end       = stat.find('\n');
        const std::string_view line = stat.substr(0, end);
        if (line.starts_with("inactive_file ")) {
            inactive_file = parse_bytes(trim(line.substr(14)), "memory.stat inactive_file", group);
        }
        if (end == std::string_view::npos) { break; }
        stat.remove_prefix(end + 1);
    }
    if (!inactive_file) {
        throw std::runtime_error("memory.stat of cgroup '" + std::string(group) +
                                 "' has no inactive_file");
    }
    const std::uint64_t unreclaimable = used - std::min(used, *inactive_file);
    return limit > unreclaimable ? limit - unreclaimable : 0;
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
            HostMemoryBudget budget{.mem_available_bytes = kib * 1024};
            const auto groups = read_text("/proc/self/cgroup");
            const auto group  = groups ? cgroup_v2_group(*groups) : std::nullopt;
            if (group) {
                const std::filesystem::path directory =
                    std::filesystem::path("/sys/fs/cgroup") /
                    std::filesystem::path(*group).relative_path();
                const auto max     = read_text(directory / "memory.max");
                const auto current = read_text(directory / "memory.current");
                const auto stat    = read_text(directory / "memory.stat");
                if (max && current && stat) {
                    budget.cgroup_headroom_bytes =
                        cgroup_memory_headroom(*max, *current, *stat, *group);
                }
            }
            return budget;
        }
        meminfo.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    throw std::runtime_error("available host RAM is missing from /proc/meminfo");
}

void require_host_memory(std::string_view what, std::uint64_t pending_bytes) {
    const HostMemoryBudget budget = host_memory_budget();
    if (pending_bytes <= budget.bytes() &&
        kHostMemoryHeadroomBytes <= budget.bytes() - pending_bytes) {
        return;
    }
    constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
    throw std::runtime_error(
        std::string(what) + ": " + std::to_string(pending_bytes / kMiB) + " MiB more and " +
        std::to_string(kHostMemoryHeadroomBytes / kMiB) + " MiB of headroom exceed the " +
        std::to_string(budget.bytes() / kMiB) + " MiB of host memory available (MemAvailable " +
        std::to_string(budget.mem_available_bytes / kMiB) + " MiB, cgroup headroom " +
        (budget.cgroup_headroom_bytes
             ? std::to_string(*budget.cgroup_headroom_bytes / kMiB) + " MiB"
             : std::string("unlimited")) +
        ")");
}

} // namespace ninfer
