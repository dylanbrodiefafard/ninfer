#pragma once

#include "targets/qwen4/impl/runtime/speculative_batch_policy.h"

#include NINFER_QWEN4_LEAF_SPECULATION

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// The leaf's tables (NINFER_QWEN4_LEAF_SPECULATION) define detail::kPrimaryOnlyRows and
// kPrimaryOnlyRowOfBatch, and, for a leaf with the expert-helper trait, kExpertHelperRows and
// kExpertHelperRowOfBatch.
static_assert(detail::speculative_rows_valid(detail::kPrimaryOnlyRows),
              "a default arm or step-down reference uses an unmeasured speculation arm");
#if NINFER_QWEN4_LEAF_EXPERT_HELPER
static_assert(detail::speculative_rows_valid(detail::kExpertHelperRows),
              "a default arm or step-down reference uses an unmeasured speculation arm");
#endif

// batch is the checked compact decode membership in [1,12].
[[nodiscard]] inline const SpeculativeBatchPolicy&
speculative_batch_policy(SpeculativePlacement placement, std::size_t batch) {
    const auto index = batch - 1;
#if NINFER_QWEN4_LEAF_EXPERT_HELPER
    if (placement == SpeculativePlacement::ExpertHelper) {
        return detail::kExpertHelperRows.at(detail::kExpertHelperRowOfBatch.at(index));
    }
#else
    if (placement == SpeculativePlacement::ExpertHelper) {
        throw std::logic_error("qwen4 leaf has no expert-helper speculation table");
    }
#endif
    return detail::kPrimaryOnlyRows.at(detail::kPrimaryOnlyRowOfBatch.at(index));
}

// Rounds a ceiling lowered by acceptance holds before the request probes its earlier ceiling
// again, and the cap of that hold after consecutive failed probes (each failure doubles it).
// Acceptance moves in long stretches (a high-fill C8 request saw first-hop windows of 0.19-0.34
// within a 0.59 average), so a permanent step-down forfeits the stretches that recover; a probe
// costs at most the two 32-observation windows that step it down again.
inline constexpr std::uint32_t kSpeculativeProbeRounds    = 256;
inline constexpr std::uint32_t kSpeculativeMaxProbeRounds = 4096;

// Request-owned continuation metadata. Only complete, published accept walks are observations;
// rejected and truncated packets must not train the policy. No other request's timing or
// acceptance participates. The ceiling follows acceptance evidence alone: a step-down lowers it
// until a probe (advance) restores the earlier ceiling. The batch table's cap is applied to the
// executed width each round and never changes the ceiling.
struct SpeculativeRequestPolicy {
    std::array<std::uint32_t, kDflashMaxK> reached{}, accepted{}, low_windows{};
    std::int32_t width   = 0;
    std::int32_t ceiling = kDflashMaxK;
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

    // k is the executed proposal width minus one, a measured arm of the placement's row for
    // `batch` (the adaptive path runs no other); extent is in [1,k] and accepted_tokens is in
    // [0,extent]. The Program admits only fully published walks. Throws std::logic_error for an
    // unmeasured arm, which has no reference to step down against.
    void observe(SpeculativePlacement placement, std::size_t batch, std::int32_t k,
                 std::int32_t extent, std::int32_t accepted_tokens) {
        const auto& reference = speculative_batch_policy(placement, batch);
        if (!reference.measured(k)) {
            throw std::logic_error("qwen4 adaptive step-down observed an unmeasured arm");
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

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
