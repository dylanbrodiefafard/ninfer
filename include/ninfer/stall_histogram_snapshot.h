#pragma once

#include <array>
#include <cstdint>

namespace ninfer {

// Non-cumulative bins; the final bin is the overflow bin. Scrapes need not observe
// the sum and each bin at precisely the same instant.
struct StallHistogramSnapshot {
    static constexpr std::array<std::uint64_t, 22> bounds_ns{
        1'000,          5'000,          10'000,        25'000,         50'000,
        100'000,        250'000,        500'000,       1'000'000,      2'500'000,
        5'000'000,      10'000'000,     25'000'000,    50'000'000,     100'000'000,
        1'000'000'000,  2'500'000'000,  5'000'000'000, 10'000'000'000, 30'000'000'000,
        60'000'000'000, 120'000'000'000};
    std::array<std::uint64_t, bounds_ns.size() + 1> bins{};
    std::uint64_t sum_ns = 0;
};

} // namespace ninfer
