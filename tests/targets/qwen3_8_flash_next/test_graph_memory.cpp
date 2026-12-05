#include "targets/qwen4/impl/runtime/graph_memory.h"

#include <iostream>
#include <limits>

namespace fn = ninfer::targets::qwen3_8_flash_next;

int main() {
    // Same free bytes before capture, different resident graph sets. Auto trades bytes between
    // those sets and the fixed cache, and leaves the same runtime floor in both cases.
    constexpr std::size_t kMiB = std::size_t{1} << 20;
    constexpr std::size_t kGiB = std::size_t{1} << 30;
    constexpr fn::GraphMemory small{
        .count = 20, .free_before_bytes = 2048 * kMiB, .free_after_bytes = 1960 * kMiB};
    constexpr fn::GraphMemory large{
        .count = 312, .free_before_bytes = small.free_before_bytes, .free_after_bytes = 680 * kMiB};
    auto budget = fn::helper_fixed_cache_budget;
    if (small.bytes() != 88 * kMiB || large.bytes() != 1368 * kMiB ||
        budget(small.free_after_bytes, std::nullopt, 0) !=
            small.free_after_bytes - fn::kHelperCudaHeadroomBytes ||
        budget(small.free_after_bytes, std::nullopt, 0) -
                budget(large.free_after_bytes, std::nullopt, 0) !=
            large.bytes() - small.bytes() ||
        budget(fn::kHelperCudaHeadroomBytes, 0, 0) != 0 ||
        budget(large.free_after_bytes, 4 * kMiB, 0) != 4 * kMiB) {
        std::cerr << "graph memory and fixed cache do not share the post-upload budget\n";
        return 1;
    }

    // The mapping bound covers what the qualification measured on the RTX 5090 for one KV RAM
    // tier region (8 GiB: 18 MiB, 32 GiB: 66 MiB) and charges 8 bytes for every 4 KiB page, in
    // whole 2 MiB units: 1 GiB fills one unit, one more byte starts the next.
    const auto mapping = fn::host_registration_device_bytes;
    if (mapping(0) != 0 || mapping(1) != 2 * kMiB + fn::kHostRegistrationMarginBytes ||
        mapping(8 * kGiB) < 18 * kMiB || mapping(32 * kGiB) < 66 * kMiB ||
        mapping(64 * kGiB) != 128 * kMiB + fn::kHostRegistrationMarginBytes ||
        mapping(kGiB) != 2 * kMiB + fn::kHostRegistrationMarginBytes ||
        mapping(kGiB + 1) != 4 * kMiB + fn::kHostRegistrationMarginBytes) {
        std::cerr << "the host mapping bound does not cover one entry per page\n";
        return 1;
    }
    // Planned mappings leave the headroom intact: the automatic budget gives up exactly their
    // bytes, and an explicit budget must fit beside them.
    const std::size_t planned = mapping(64 * kGiB) + mapping(3 * kGiB);
    if (budget(small.free_after_bytes, std::nullopt, planned) !=
            budget(small.free_after_bytes, std::nullopt, 0) - planned ||
        budget(small.free_after_bytes, 4 * kMiB, planned) != 4 * kMiB) {
        std::cerr << "the fixed cache budget does not reserve the planned host mappings\n";
        return 1;
    }

    const auto rejected = [&](std::size_t free_bytes, std::optional<std::size_t> explicit_bytes,
                              std::size_t mapping_bytes) {
        try {
            static_cast<void>(budget(free_bytes, explicit_bytes, mapping_bytes));
        } catch (const fn::StartupMemoryError&) { return true; }
        return false;
    };
    const std::size_t reserve = fn::kHelperCudaHeadroomBytes + planned;
    if (!rejected(fn::kHelperCudaHeadroomBytes - 1, 0, 0) ||
        !rejected(fn::kHelperCudaHeadroomBytes, std::nullopt, 0) ||
        !rejected(large.free_after_bytes, std::numeric_limits<std::size_t>::max(), 0) ||
        !rejected(reserve - 1, 0, planned) || !rejected(reserve, std::nullopt, planned) ||
        !rejected(reserve + 4 * kMiB, 4 * kMiB + 1, planned) ||
        !rejected(small.free_after_bytes, std::nullopt, std::numeric_limits<std::size_t>::max())) {
        std::cerr << "startup did not reject an impossible post-upload cache budget\n";
        return 1;
    }

    // A registration may take up to its planned mapping, never more.
    const auto registration_rejected = [](std::size_t free_before, std::size_t free_after,
                                          std::size_t planned_bytes) {
        try {
            fn::check_host_registration("a test region", 8 * kGiB, free_before, free_after,
                                        planned_bytes);
        } catch (const fn::StartupMemoryError&) { return true; }
        return false;
    };
    if (registration_rejected(1000 * kMiB, 982 * kMiB, mapping(8 * kGiB)) ||
        registration_rejected(1000 * kMiB, 1000 * kMiB - mapping(8 * kGiB), mapping(8 * kGiB)) ||
        registration_rejected(1000 * kMiB, 1010 * kMiB, 0) ||
        !registration_rejected(1000 * kMiB, 1000 * kMiB - mapping(8 * kGiB) - 1,
                               mapping(8 * kGiB))) {
        std::cerr << "a host registration was not checked against its planned mapping\n";
        return 1;
    }
}
