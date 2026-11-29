#pragma once

#include <iostream>
#include <string_view>

namespace ninfer::test {

// AddressSanitizer instruments the host code that issues the measured copies (pack/unpack and
// RAM restore) but not the pinned-memcpy baseline they are compared with, so a
// fraction-of-memcpy floor measured in a sanitizer tree says nothing about the production path. The
// uninstrumented unit-test tree enforces the floors.
inline constexpr bool kAddressSanitizerBuild =
#if defined(__SANITIZE_ADDRESS__)
    true;
#elif defined(__has_feature)
#    if __has_feature(address_sanitizer)
    true;
#    else
    false;
#    endif
#else
    false;
#endif

// Checks a measured throughput against its floor, both in GB/s. Below the floor this prints a
// diagnostic naming `what`; it returns false only when the floor is enforced, that is outside an
// AddressSanitizer build, so the caller fails the test exactly then.
[[nodiscard]] inline bool throughput_floor_met(std::string_view what, double measured_gbs,
                                               double floor_gbs) {
    if (measured_gbs >= floor_gbs) { return true; }
    std::cerr << what << " is below its floor (" << measured_gbs << " vs " << floor_gbs << " GB/s)";
    if (kAddressSanitizerBuild) {
        std::cerr << "; not enforced under AddressSanitizer\n";
        return true;
    }
    std::cerr << '\n';
    return false;
}

} // namespace ninfer::test
