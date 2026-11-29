// Host memory budget parsing: the cgroup v2 group of /proc/self/cgroup texts (v2, v1-only and
// hybrid), and a group's headroom from memory.max, memory.current and memory.stat, with inactive
// file cache counted as reclaimable.

#include "core/host_memory.h"

#include <cstdint>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

int check(bool condition, const std::string& what) {
    if (condition) { return 0; }
    std::cerr << "host_memory: " << what << '\n';
    return 1;
}

bool throws(std::string_view max, std::string_view current, std::string_view stat) {
    try {
        static_cast<void>(ninfer::cgroup_memory_headroom(max, current, stat, "/g"));
    } catch (const std::runtime_error&) { return true; }
    return false;
}

} // namespace

int main() {
    try {
        int failures = 0;
        failures += check(ninfer::cgroup_v2_group("0::/docker/abc\n") == "/docker/abc",
                          "the cgroup v2 group of a unified hierarchy");
        failures += check(ninfer::cgroup_v2_group("0::/\n") == "/",
                          "the root group of a private cgroup namespace");
        failures += check(!ninfer::cgroup_v2_group("12:memory:/docker/abc\n"
                                                   "11:cpu,cpuacct:/docker/abc\n")
                               .has_value(),
                          "a cgroup v1-only process has no v2 group");
        failures += check(ninfer::cgroup_v2_group("12:memory:/user.slice\n0::/user.slice/x") ==
                              "/user.slice/x",
                          "the v2 group of a hybrid hierarchy");

        const std::string stat = "anon 500\nfile 400\nactive_file 100\ninactive_file 300\n";
        failures += check(!ninfer::cgroup_memory_headroom("max\n", "800\n", stat, "/g"),
                          "memory.max max imposes no limit");
        failures += check(ninfer::cgroup_memory_headroom("1000\n", "800\n", stat, "/g") ==
                              std::optional<std::uint64_t>{500},
                          "inactive file pages count as reclaimable");
        failures += check(ninfer::cgroup_memory_headroom("1000", "200", stat, "/g") ==
                              std::optional<std::uint64_t>{1000},
                          "inactive file above current leaves the whole limit");
        failures += check(ninfer::cgroup_memory_headroom("1000\n", "1500\n", "inactive_file 0\n",
                                                         "/g") == std::optional<std::uint64_t>{0},
                          "usage above the limit leaves no headroom");
        failures += check(throws("10x\n", "1\n", stat), "a malformed memory.max is rejected");
        failures += check(throws("10\n", "\n", stat), "an empty memory.current is rejected");
        failures += check(throws("10\n", "1\n", "anon 5\nactive_file 1\n"),
                          "a memory.stat without inactive_file is rejected");

        const ninfer::HostMemoryBudget budget = ninfer::host_memory_budget();
        failures += check(budget.bytes() <= budget.mem_available_bytes &&
                              budget.bytes() <=
                                  budget.cgroup_headroom_bytes.value_or(budget.mem_available_bytes),
                          "the budget is the smaller of its two limits");
        std::cout << (failures == 0 ? "OK" : "FAIL") << " host_memory\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "host_memory: " << error.what() << '\n';
        return 1;
    }
}
