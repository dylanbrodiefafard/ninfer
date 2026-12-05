#pragma once

#include "targets/qwen4/impl/config.h"
#include "targets/startup_options.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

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

// Primary alone, 512 outputs: C1..C6 and C8 of the fixed-arm grid
// (docs/maintainer/qwen3.8-flash-next-plan.md, "Per-batch speculation table"); C7 and C9..C12
// use the high-concurrency C8 row, which is not a measured optimum there. K4..K7 are unmeasured.
inline constexpr std::array<SpeculativeBatchPolicy, 7> kPrimaryOnlyRows{{
    {3, {{{0.777}, {0.688, 0.755}, {0.663, 0.765, 0.782}}}, {1.42, 1.73, 1.78}},
    {3, {{{0.762}, {0.733, 0.739}, {0.707, 0.755, 0.762}}}, {1.43, 1.81, 2.03}},
    {2, {{{0.793}, {0.782, 0.773}, {0.773, 0.751, 0.746}}}, {1.56, 2.00, 2.61}},
    {2, {{{0.835}, {0.844, 0.809}, {0.807, 0.795, 0.805}}}, {1.65, 2.19, 2.59}},
    {2, {{{0.823}, {0.831, 0.770}, {0.778, 0.782, 0.790}}}, {2.32, 2.23, 3.07}},
    {1, {{{0.848}, {0.820, 0.820}, {0.802, 0.847, 0.856}}}, {1.78, 2.43, 3.07}},
    {1, {{{0.853}, {0.830, 0.820}, {0.778, 0.797, 0.808}}}, {1.71, 2.35, 3.09}},
}};
inline constexpr std::array<std::uint8_t, kMaxLanes> kPrimaryOnlyRowOfBatch{0, 1, 2, 3, 4, 5,
                                                                            6, 6, 6, 6, 6, 6};

// With the R9700 expert helper, 1,000,000-token KV pool, context 125000, 4096-token prompts
// (docs/maintainer/qwen3.8-flash-next-plan.md, "Helper-placement table"): C1 and C2 average
// prompt offsets 0, 5 and 11 at 128 outputs, C4 and above use offset 0 at 256 outputs.
// C3 uses C4's acceptance and root-cost references because the calibration grid omits C3.
// Default width selection is independent of those references. Root costs are against the helper's
// own K0 round.
inline constexpr SpeculativeBatchPolicy kExpertHelperC4{
    3,
    {{{0.781}, {0.859, 0.835}, {0.773, 0.805, 0.808}, {}, {0.835, 0.812, 0.791, 0.850, 0.874}}},
    {1.36, 1.66, 2.02, 0, 2.32},
};
// Rows C1, C2, C3, C4, C6, C8, C10 and C12. C5 and C7 use the K3 rows of C6 and C8,
// respectively, C9 uses the C8 row and C11 uses the C12 row.
inline constexpr std::array<SpeculativeBatchPolicy, 8> kExpertHelperRows{{
    {5,
     {{{0.781},
       {},
       {0.788, 0.733, 0.754},
       {},
       {0.785, 0.740, 0.692, 0.728, 0.815},
       {},
       {0.732, 0.689, 0.793, 0.667, 0.756, 0.637, 0.903}}},
     {1.25, 0, 1.45, 0, 1.64, 0, 1.80}},
    {5,
     {{{0.744},
       {},
       {0.761, 0.668, 0.806},
       {},
       {0.759, 0.684, 0.671, 0.810, 0.706},
       {},
       {0.726, 0.667, 0.715, 0.755, 0.693, 0.640, 0.859}}},
     {1.35, 0, 1.71, 0, 1.97, 0, 2.25}},
    {5, kExpertHelperC4.acceptance, kExpertHelperC4.root_cost},
    kExpertHelperC4,
    {3, {{{0.825}, {}, {0.788, 0.814, 0.819}, {}, {}, {}, {}}}, {1.43, 0, 1.98, 0, 0, 0, 0}},
    {3,
     {{{0.812},
       {0.763, 0.751},
       {0.764, 0.754, 0.768},
       {0.827, 0.775, 0.851, 0.868},
       {0.786, 0.754, 0.796, 0.799, 0.784},
       {},
       {}}},
     {1.47, 1.78, 2.17, 2.58, 2.82, 0, 0}},
    {3, {{{0.818}, {}, {0.800, 0.788, 0.831}, {}, {}, {}, {}}}, {1.49, 0, 2.39, 0, 0, 0, 0}},
    {2,
     {{{0.823}, {0.810, 0.804}, {0.782, 0.801, 0.797}, {}, {}, {}, {}}},
     {1.49, 1.97, 2.40, 0, 0, 0, 0}},
}};
inline constexpr std::array<std::uint8_t, kMaxLanes> kExpertHelperRowOfBatch{0, 1, 2, 3, 4, 4,
                                                                             5, 5, 5, 6, 7, 7};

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

static_assert(speculative_rows_valid(kPrimaryOnlyRows) && speculative_rows_valid(kExpertHelperRows),
              "a default arm or step-down reference uses an unmeasured speculation arm");
static_assert(widest_default(kPrimaryOnlyRows) == targets::kFlashNextPrimaryDraftCeiling &&
                  widest_default(kExpertHelperRows) == targets::kFlashNextHelperDraftCeiling,
              "the product startup ceilings must equal the tables' widest default arms");

} // namespace detail

// batch is the checked compact decode membership in [1,12].
[[nodiscard]] inline const SpeculativeBatchPolicy&
speculative_batch_policy(SpeculativePlacement placement, std::size_t batch) {
    const auto index = batch - 1;
    return placement == SpeculativePlacement::PrimaryOnly
               ? detail::kPrimaryOnlyRows.at(detail::kPrimaryOnlyRowOfBatch.at(index))
               : detail::kExpertHelperRows.at(detail::kExpertHelperRowOfBatch.at(index));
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
