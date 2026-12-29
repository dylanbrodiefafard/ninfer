#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer {
// Strict domain:bus:device.function, normalized to lowercase. No device/runtime access.
[[nodiscard]] inline std::string normalize_helper_pci(std::string_view pci) {
    if (pci.size() != 12 || pci[4] != ':' || pci[7] != ':' || pci[10] != '.') {
        throw std::invalid_argument("--expert-helper-pci must be domain:bus:device.function");
    }
    std::string result(pci);
    for (std::size_t i = 0; i < result.size(); ++i) {
        if (i == 4 || i == 7 || i == 10) { continue; }
        char& c = result[i];
        if (c >= 'A' && c <= 'F') { c = static_cast<char>(c - 'A' + 'a'); }
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            throw std::invalid_argument("--expert-helper-pci contains a non-hex digit");
        }
    }
    if (result[8] > '1' || result[11] > '7') {
        throw std::invalid_argument("--expert-helper-pci device/function is out of range");
    }
    return result;
}

inline constexpr std::size_t kMaxStartupExpertHelpers = 2;

// Append in startup order, which identifies the helper in placement and reporting.
inline void append_expert_helper_pci(std::vector<std::string>& helpers, std::string_view pci) {
    if (helpers.size() >= kMaxStartupExpertHelpers) {
        throw std::invalid_argument("--expert-helper-pci accepts at most two addresses");
    }
    std::string address = normalize_helper_pci(pci);
    if (std::ranges::find(helpers, address) != helpers.end()) {
        throw std::invalid_argument("--expert-helper-pci repeats address " + address);
    }
    helpers.push_back(std::move(address));
}
} // namespace ninfer
