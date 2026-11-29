#pragma once

// Target-neutral speculative width policy for chain drafters: the measured per-batch arm table a
// target supplies and the request-local acceptance step-down that runs against it. Pure host
// code, no CUDA. The tables themselves are target data (a placement's fixed-arm measurements);
// this header owns only their shape, their validity rule and the step-down algorithm.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace ninfer::runtime::speculation {

// One batch size's row of a measured arm table over the chain arms K1..MaxArms (index K - 1).
// Each width has its own conditional acceptance calibration: a symmetric drafter changes its
// proposals with the width. Costs are round latency / K0 round latency, not seconds per published
// token. Only measured arms carry values (root_cost > 0 exactly for them, acceptance for their
// hops); an adaptive path runs only measured arms, so every observation has a reference, and an
// unmeasured arm runs only as a fixed or forced arm. k is the row's default arm (0: no drafting).
template <std::int32_t MaxArms>
struct SpeculativeBatchPolicy {
    static_assert(MaxArms >= 1);
    static constexpr std::int32_t kMaxArms = MaxArms;

    std::int32_t k;
    std::array<std::array<double, MaxArms>, MaxArms> acceptance;
    std::array<double, MaxArms> root_cost;

    [[nodiscard]] constexpr bool measured(std::int32_t arm) const {
        return arm >= 1 && arm <= MaxArms && root_cost[static_cast<std::size_t>(arm - 1)] > 0.0;
    }

    // The widest measured arm at most `limit`, or 0 (no drafting) when none is.
    [[nodiscard]] constexpr std::int32_t measured_arm_at_most(std::int32_t limit) const {
        for (std::int32_t arm = std::min(limit, MaxArms); arm >= 1; --arm) {
            if (measured(arm)) { return arm; }
        }
        return 0;
    }
};

// A table is valid when every default arm is measured (or 0), costs are nonnegative, exactly the
// hops of measured arms carry an acceptance, and every acceptance is below 1. Targets check their
// tables with this in a static_assert.
template <std::int32_t MaxArms>
[[nodiscard]] consteval bool
speculative_rows_valid(std::span<const SpeculativeBatchPolicy<MaxArms>> rows) {
    for (const auto& policy : rows) {
        if (policy.k < 0 || (policy.k > 0 && !policy.measured(policy.k))) { return false; }
        for (std::int32_t arm = 1; arm <= MaxArms; ++arm) {
            const auto row = static_cast<std::size_t>(arm - 1);
            if (policy.root_cost[row] < 0.0) { return false; }
            for (std::int32_t hop = 0; hop < MaxArms; ++hop) {
                const double rate = policy.acceptance[row][static_cast<std::size_t>(hop)];
                if ((rate > 0.0) != (policy.measured(arm) && hop < arm) || rate >= 1.0) {
                    return false;
                }
            }
        }
    }
    return true;
}

// The widest default arm of a table: the startup draft ceiling a placement needs.
template <std::int32_t MaxArms>
[[nodiscard]] consteval std::int32_t
widest_default(std::span<const SpeculativeBatchPolicy<MaxArms>> rows) {
    std::int32_t widest = 0;
    for (const auto& policy : rows) { widest = std::max(widest, policy.k); }
    return widest;
}

// Rounds a ceiling lowered by acceptance holds before the request probes its earlier ceiling
// again, and the cap of that hold after consecutive failed probes (each failure doubles it).
// Acceptance moves in long stretches (a high-fill Flash-Next C8 request saw first-hop windows of
// 0.19-0.34 within a 0.59 average), so a permanent step-down forfeits the stretches that recover;
// a probe costs at most the two 32-observation windows that step it down again.
inline constexpr std::uint32_t kSpeculativeProbeRounds    = 256;
inline constexpr std::uint32_t kSpeculativeMaxProbeRounds = 4096;

// Request-owned continuation metadata. Only complete, published accept walks are observations;
// rejected and truncated packets must not train the policy. No other request's timing or
// acceptance participates. The ceiling follows acceptance evidence alone: a step-down lowers it
// until a probe (advance) restores the earlier ceiling. The batch table's cap is applied to the
// executed width each round and never changes the ceiling. The member layout is part of a
// target's persisted continuation (Flash-Next state.cpp), so it is plain data.
template <std::int32_t MaxArms>
struct SpeculativeRequestPolicy {
    std::array<std::uint32_t, MaxArms> reached{}, accepted{}, low_windows{};
    std::int32_t width   = 0;
    std::int32_t ceiling = MaxArms;
    // The highest ceiling an acceptance step-down lowered since the last probe, or 0.
    std::int32_t restore = 0;
    // Published rounds since the latest step-down or probe.
    std::uint32_t held = 0;
    // Rounds the current lowered ceiling holds before its probe, in
    // [kSpeculativeProbeRounds, kSpeculativeMaxProbeRounds].
    std::uint32_t probe_rounds = kSpeculativeProbeRounds;
    // 1 while a probe has run fewer than probe_rounds rounds without stepping down again.
    std::uint32_t probing = 0;

    // Once per published adaptive round of this request, after observe. A ceiling lowered by
    // acceptance returns to `restore` after probe_rounds rounds, with fresh windows; a probe that
    // survives as many rounds as it waited ends and restores the base hold.
    void advance() {
        ++held;
        if (probing == 0 && restore > ceiling && held >= probe_rounds) {
            ceiling     = restore;
            restore     = 0;
            held        = 0;
            probing     = 1;
            reached     = {};
            accepted    = {};
            low_windows = {};
        } else if (probing != 0 && held >= probe_rounds) {
            probing      = 0;
            probe_rounds = kSpeculativeProbeRounds;
        }
    }

    // reference is the running placement's table row for the round's batch size; k is the
    // executed proposal width minus one, a measured arm of that row (the adaptive path runs no
    // other); extent is in [1,k] and accepted_tokens is in [0,extent]. The caller admits only
    // fully published walks. Throws std::logic_error for an unmeasured arm, which has no reference
    // to step down against.
    void observe(const SpeculativeBatchPolicy<MaxArms>& reference, std::int32_t k,
                 std::int32_t extent, std::int32_t accepted_tokens) {
        if (!reference.measured(k)) {
            throw std::logic_error("adaptive speculation step-down observed an unmeasured arm");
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
            // The widest measured arm that omits the failing hop (K1 for a failing first hop).
            auto limit = reference.measured_arm_at_most(std::max(1, hop));
            // Even perfect later hops cannot repay this width's measured round cost. The
            // first-hop collapse therefore warrants K0 rather than another drafting arm.
            if (hop == 0 && 1 + k * rate < reference.root_cost[arm]) { limit = 0; }
            if (limit < ceiling) {
                // A probe that steps down again doubles the next hold; further step-downs in
                // the same hold keep it.
                if (probing != 0) {
                    probe_rounds = std::min(2 * probe_rounds, kSpeculativeMaxProbeRounds);
                }
                restore = std::max(restore, ceiling);
                ceiling = limit;
                held    = 0;
                probing = 0;
            }
            low_windows[index] = 0;
        }
    }
};

} // namespace ninfer::runtime::speculation
