#pragma once

#include "config.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::targets::qwen3_8_flash_next {

// Per-batch-size default of the adaptive draft arm, over the arms K1..kDflashMaxK (index K - 1).
// RTX 5090, NVFP4 KV, 4096-token prompts and 512 greedy outputs. Each width has its own conditional
// acceptance calibration: the symmetric drafter changes proposals with width. Costs are round
// latency / K0 round latency, not seconds per published token. Only arms K1..calibrated carry
// measured values; the entries of wider arms are zero and k never selects them, so an uncalibrated
// arm runs only as a fixed or forced arm.
struct SpeculativeBatchPolicy {
    std::int32_t k;
    std::int32_t calibrated;
    std::array<std::array<double, kDflashMaxK>, kDflashMaxK> acceptance;
    std::array<double, kDflashMaxK> root_cost;
};

namespace detail {

// C1..C6 and C8 of the fixed-arm grid (docs/maintainer/qwen3.8-flash-next-plan.md, "Per-batch
// speculation table"). Arms K4..K7 await the K1..K7 grid; their rows stay zero.
inline constexpr std::array<SpeculativeBatchPolicy, 7> kSpeculativeBatchPolicies{{
    {3, 3, {{{0.777}, {0.688, 0.755}, {0.663, 0.765, 0.782}}}, {1.42, 1.73, 1.78}},
    {3, 3, {{{0.762}, {0.733, 0.739}, {0.707, 0.755, 0.762}}}, {1.43, 1.81, 2.03}},
    {2, 3, {{{0.793}, {0.782, 0.773}, {0.773, 0.751, 0.746}}}, {1.56, 2.00, 2.61}},
    {2, 3, {{{0.835}, {0.844, 0.809}, {0.807, 0.795, 0.805}}}, {1.65, 2.19, 2.59}},
    {2, 3, {{{0.823}, {0.831, 0.770}, {0.778, 0.782, 0.790}}}, {2.32, 2.23, 3.07}},
    {1, 3, {{{0.848}, {0.820, 0.820}, {0.802, 0.847, 0.856}}}, {1.78, 2.43, 3.07}},
    {1, 3, {{{0.853}, {0.830, 0.820}, {0.778, 0.797, 0.808}}}, {1.71, 2.35, 3.09}},
}};

[[nodiscard]] consteval bool speculative_batch_policies_valid() {
    for (const auto& policy : kSpeculativeBatchPolicies) {
        if (policy.calibrated < 1 || policy.calibrated > kDflashMaxK || policy.k < 0 ||
            policy.k > policy.calibrated) {
            return false;
        }
        for (std::int32_t arm = 0; arm < kDflashMaxK; ++arm) {
            const auto row      = static_cast<std::size_t>(arm);
            const bool measured = arm < policy.calibrated;
            if ((policy.root_cost[row] > 0.0) != measured) { return false; }
            for (std::int32_t hop = 0; hop < kDflashMaxK; ++hop) {
                const double rate = policy.acceptance[row][static_cast<std::size_t>(hop)];
                if ((rate > 0.0) != (measured && hop <= arm) || rate >= 1.0) { return false; }
            }
        }
    }
    return true;
}

static_assert(speculative_batch_policies_valid(),
              "a default arm or step-down reference uses an uncalibrated speculation arm");

} // namespace detail

// batch is the checked compact decode membership in [1,12]. C7 and C9..12 use the measured
// high-concurrency C8 policy; they are not measured optima.
[[nodiscard]] inline const SpeculativeBatchPolicy& speculative_batch_policy(std::size_t batch) {
    const auto& table = detail::kSpeculativeBatchPolicies;
    return table.at(std::min(batch, table.size()) - 1);
}

// Request-owned continuation metadata. Only complete, published accept walks are observations;
// rejected and truncated packets must not train the policy. No other request's timing or
// acceptance participates. The ceiling only decreases, including after a batch-size change.
struct SpeculativeRequestPolicy {
    std::array<std::uint32_t, kDflashMaxK> reached{}, accepted{}, low_windows{};
    std::int32_t width   = 0;
    std::int32_t ceiling = kDflashMaxK;

    // k is the executed proposal width minus one, in [1, calibrated] of the batch's policy (the
    // adaptive table never runs a wider arm); extent is in [1,k] and accepted_tokens is in
    // [0,extent]. The Program admits only fully published walks. Throws std::logic_error for an
    // uncalibrated arm, which has no reference to step down against.
    void observe(std::size_t batch, std::int32_t k, std::int32_t extent,
                 std::int32_t accepted_tokens) {
        const auto& reference = speculative_batch_policy(batch);
        if (k < 1 || k > reference.calibrated) {
            throw std::logic_error("Flash-Next adaptive step-down observed an uncalibrated arm");
        }
        if (k != width) {
            // Do not mix evidence from different symmetric proposal widths.
            reached     = {};
            accepted    = {};
            low_windows = {};
            width       = k;
        }
        for (std::int32_t hop = 0; hop < extent && hop <= accepted_tokens; ++hop) {
            const auto index = static_cast<std::size_t>(hop);
            ++reached[index];
            accepted[index] += accepted_tokens > hop ? 1U : 0U;
            if (reached[index] != 32) { continue; }
            const double rate = static_cast<double>(accepted[index]) / 32;
            const auto arm    = static_cast<std::size_t>(k - 1);
            // Two disjoint low windows avoid reacting to an unlucky accept walk. A modest
            // acceptance change is not a reason to abandon the measured best fixed arm.
            low_windows[index] =
                rate < 0.55 * reference.acceptance[arm][index] ? low_windows[index] + 1 : 0;
            reached[index]  = 0;
            accepted[index] = 0;
            if (low_windows[index] < 2) { continue; }
            auto limit = std::max(1, hop);
            // Even perfect later hops cannot repay this width's measured round cost. The
            // first-hop collapse therefore warrants K0 rather than another drafting arm.
            if (hop == 0 && 1 + k * rate < reference.root_cost[arm]) { limit = 0; }
            ceiling            = std::min(ceiling, limit);
            low_windows[index] = 0;
        }
    }
};

} // namespace ninfer::targets::qwen3_8_flash_next
