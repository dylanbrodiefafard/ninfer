#pragma once

#include "targets/qwen4/impl/leaf_namespace.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// Tail-read cost / helper time saved by a mirror when the primary is critical (C1); at C8
// the measured helper join hides the tail read, so use the floor of 1. Interpolate in active
// request rows, not speculative columns; clamp at the measured endpoints.
[[nodiscard]] constexpr std::int32_t flex_tail_weight(std::int32_t rows) noexcept {
    return 10 - ((std::clamp(rows, 1, 8) - 1) * 9 + 3) / 7;
}

struct WarmFlexRecord {
    std::int32_t code;
    std::size_t flex_slot;
    bool mirror;
};

// Rank disjoint F3 domains by calibrated value, favoring tail on cross-class ties and lower
// codes within a class. Zero-count tail records are fallback occupants; zero-count mirrors are
// not copied. Highest slots retain the most value when KV reclaims low extents. Counts can be
// empty (no warm start); the mirror mask can be empty (no mirrors).
[[nodiscard]] inline std::vector<WarmFlexRecord>
plan_warm_flex(std::span<const std::uint32_t> tail, std::span<const std::uint32_t> mirrors,
               std::span<const std::uint64_t> counts, std::size_t flex_slots, std::int32_t rows) {
    if (counts.empty()) { return {}; }
    if (counts.size() % 32 != 0 || counts.size() > std::size_t{0x7fffffff} ||
        tail.size() != counts.size() / 32 || (!mirrors.empty() && mirrors.size() != tail.size())) {
        throw std::invalid_argument("plan_warm_flex: inconsistent expert masks or counts");
    }
    std::vector<WarmFlexRecord> ranked;
    for (std::size_t code = 0; code < counts.size(); ++code) {
        const auto bit     = std::uint32_t{1} << (code % 32);
        const bool is_tail = (tail[code / 32] & bit) != 0;
        const bool mirror  = !mirrors.empty() && (mirrors[code / 32] & bit) != 0;
        if (is_tail && mirror) {
            throw std::invalid_argument("plan_warm_flex: overlapping domains");
        }
        if (is_tail || (mirror && counts[code] != 0)) {
            ranked.push_back({static_cast<std::int32_t>(code), 0, mirror});
        }
    }
    const auto weight = static_cast<std::uint64_t>(flex_tail_weight(rows));
    std::ranges::stable_sort(ranked, [&](WarmFlexRecord a, WarmFlexRecord b) {
        const auto ca = counts[static_cast<std::size_t>(a.code)];
        const auto cb = counts[static_cast<std::size_t>(b.code)];
        if (a.mirror == b.mirror) { return ca > cb; }
        // Compare against the quotient and remainder instead of multiplying a full U64 count.
        if (a.mirror) { return ca / weight > cb || (ca / weight == cb && ca % weight != 0); }
        return ca > cb / weight || (ca == cb / weight && cb % weight == 0);
    });
    ranked.resize(std::min(flex_slots, ranked.size()));
    for (std::size_t rank = 0; rank < ranked.size(); ++rank) {
        ranked[rank].flex_slot = flex_slots - 1 - rank;
    }
    return ranked;
}

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
