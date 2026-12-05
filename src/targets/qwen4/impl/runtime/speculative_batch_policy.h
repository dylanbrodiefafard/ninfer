#pragma once

// The per-batch speculation policy record of the Qwen4-family Program (speculative_policy.h). Each
// leaf supplies its measured tables of these records (NINFER_QWEN4_LEAF_SPECULATION, leaf.h).

#include "targets/qwen4/impl/config.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// Expert placement of the running Program. Each has its own per-batch table: the R9700 helper
// keeps most expert records in VRAM, so a wider verification round costs much less than on the
// primary alone, where it reads more of the routed tail from host memory.
enum class SpeculativePlacement : std::uint8_t { PrimaryOnly, ExpertHelper };

// Per-batch-size default of the adaptive draft arm, over the arms K1..kDflashMaxK (index K - 1).
// RTX 5090, NVFP4 KV, 4096-token prompts, greedy outputs, fixed-arm fresh-process lanes-bench.
// Each width has its own conditional acceptance calibration: the symmetric drafter changes
// proposals with width. Costs are round latency / K0 round latency, not seconds per published
// token. Only measured arms carry values (root_cost > 0 exactly for them, acceptance for their
// hops); the adaptive path runs only measured arms, so every observation has a reference, and an
// unmeasured arm runs only as a fixed or forced arm.
struct SpeculativeBatchPolicy {
    std::int32_t k;
    std::array<std::array<double, kDflashMaxK>, kDflashMaxK> acceptance;
    std::array<double, kDflashMaxK> root_cost;

    [[nodiscard]] constexpr bool measured(std::int32_t arm) const {
        return arm >= 1 && arm <= kDflashMaxK && root_cost[static_cast<std::size_t>(arm - 1)] > 0.0;
    }

    // The widest measured arm at most `limit`, or 0 (no drafting) when none is.
    [[nodiscard]] constexpr std::int32_t measured_arm_at_most(std::int32_t limit) const {
        for (std::int32_t arm = std::min(limit, kDflashMaxK); arm >= 1; --arm) {
            if (measured(arm)) { return arm; }
        }
        return 0;
    }
};

namespace detail {

[[nodiscard]] consteval bool speculative_rows_valid(std::span<const SpeculativeBatchPolicy> rows) {
    for (const auto& policy : rows) {
        if (policy.k < 0 || (policy.k > 0 && !policy.measured(policy.k))) { return false; }
        for (std::int32_t arm = 1; arm <= kDflashMaxK; ++arm) {
            const auto row = static_cast<std::size_t>(arm - 1);
            if (policy.root_cost[row] < 0.0) { return false; }
            for (std::int32_t hop = 0; hop < kDflashMaxK; ++hop) {
                const double rate = policy.acceptance[row][static_cast<std::size_t>(hop)];
                if ((rate > 0.0) != (policy.measured(arm) && hop < arm) || rate >= 1.0) {
                    return false;
                }
            }
        }
    }
    return true;
}

[[nodiscard]] consteval std::int32_t widest_default(std::span<const SpeculativeBatchPolicy> rows) {
    std::int32_t widest = 0;
    for (const auto& policy : rows) { widest = std::max(widest, policy.k); }
    return widest;
}

} // namespace detail

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
