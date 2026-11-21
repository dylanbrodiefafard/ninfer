#include "runtime/graph_memory.h"

#include <iostream>
#include <limits>

namespace fn = ninfer::targets::qwen3_8_flash_next;

int main() {
    // Same free bytes before capture, different resident graph sets. Auto trades bytes between
    // those sets and the fixed cache, and leaves the same runtime floor in both cases.
    constexpr std::size_t kMiB = std::size_t{1} << 20;
    constexpr fn::GraphMemory small{
        .count = 20, .free_before_bytes = 2048 * kMiB, .free_after_bytes = 1960 * kMiB};
    constexpr fn::GraphMemory large{
        .count = 312, .free_before_bytes = small.free_before_bytes, .free_after_bytes = 680 * kMiB};
    auto budget = fn::helper_fixed_cache_budget;
    if (small.bytes() != 88 * kMiB || large.bytes() != 1368 * kMiB ||
        budget(small.free_after_bytes, std::nullopt) !=
            small.free_after_bytes - fn::kHelperCudaHeadroomBytes ||
        budget(small.free_after_bytes, std::nullopt) -
                budget(large.free_after_bytes, std::nullopt) !=
            large.bytes() - small.bytes() ||
        budget(fn::kHelperCudaHeadroomBytes, 0) != 0 ||
        budget(large.free_after_bytes, 4 * kMiB) != 4 * kMiB) {
        std::cerr << "graph memory and fixed cache do not share the post-upload budget\n";
        return 1;
    }
    const auto rejected = [&](std::size_t free_bytes, std::optional<std::size_t> explicit_bytes) {
        try {
            static_cast<void>(budget(free_bytes, explicit_bytes));
        } catch (const fn::StartupMemoryError&) { return true; }
        return false;
    };
    if (!rejected(fn::kHelperCudaHeadroomBytes - 1, 0) ||
        !rejected(fn::kHelperCudaHeadroomBytes, std::nullopt) ||
        !rejected(large.free_after_bytes, std::numeric_limits<std::size_t>::max())) {
        std::cerr << "startup did not reject an impossible post-upload cache budget\n";
        return 1;
    }
}
