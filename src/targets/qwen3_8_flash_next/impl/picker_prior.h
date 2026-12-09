#pragma once

#include "runtime/generation/adaptive_draft.h"

namespace ninfer::targets::qwen3_8_flash_next::picker_prior {

// C1 frozen-prefix replay on FX1 code and prose, using measured per-K branch times.
// Helper 0.85 preserves more code acceptance than 0.95; primary 0.99 is the best
// common cutoff for both genres. C4 rarely shrinks the widest row and loses throughput.
inline constexpr float kHelperConfidenceThreshold  = 0.85F;
inline constexpr float kPrimaryConfidenceThreshold = 0.99F;

// FX1 greedy fixed-arm grid (fdfe442b2). Root costs are ratios to K0 at the same C.
struct SpeculativeBatchPolicy {
    std::int32_t fx1_arm;
    std::array<std::array<double, 7>, 7> acceptance;
    std::array<double, 7> root_cost;
};

inline constexpr std::array<SpeculativeBatchPolicy, 7> kPrimaryOnlyRows{{
    {3, {{{0.777}, {0.688, 0.755}, {0.663, 0.765, 0.782}}}, {1.42, 1.73, 1.78}},
    {3, {{{0.762}, {0.733, 0.739}, {0.707, 0.755, 0.762}}}, {1.43, 1.81, 2.03}},
    {2, {{{0.793}, {0.782, 0.773}, {0.773, 0.751, 0.746}}}, {1.56, 2.00, 2.61}},
    {2, {{{0.835}, {0.844, 0.809}, {0.807, 0.795, 0.805}}}, {1.65, 2.19, 2.59}},
    {2, {{{0.823}, {0.831, 0.770}, {0.778, 0.782, 0.790}}}, {2.32, 2.23, 3.07}},
    {1, {{{0.848}, {0.820, 0.820}, {0.802, 0.847, 0.856}}}, {1.78, 2.43, 3.07}},
    {1, {{{0.853}, {0.830, 0.820}, {0.778, 0.797, 0.808}}}, {1.71, 2.35, 3.09}},
}};
inline constexpr std::array<std::uint8_t, kMaximumConcurrency> kPrimaryOnlyRowOfBatch{
    0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6, 6};

// With the R9700 expert helper, 1,000,000-token KV pool, context 125000, 4096-token prompts
// (docs/maintainer/qwen3.8-flash-next-plan.md, "Helper-placement table"): C1 and C2 average
// prompt offsets 0, 5 and 11 at 128 outputs, C4 and above use offset 0 at 256 outputs.
// C3 borrows the C4 references because the calibration grid omits C3. Root costs are against the
// helper's own K0 round.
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
inline constexpr std::array<std::uint8_t, kMaximumConcurrency> kExpertHelperRowOfBatch{
    0, 1, 2, 3, 4, 4, 5, 5, 5, 6, 7, 7};


// K0 published tokens/s from the same grid (one token per row per replay).
inline constexpr std::array kPrimaryRootRate{125.95, 188.41, 234.18, 242.76,
                                             228.02, 232.37, 214.59};
inline constexpr std::array kHelperRootRate{129.5, 215.3, 330.0, 330.0, 402.9, 454.0, 504.0, 550.0};
// The wide primary rounds in the Fable panel showed about 30 µs per excess cache miss.
inline constexpr float kSecondsPerTailMiss = 30.0e-6F;

[[nodiscard]] constexpr std::uint32_t batch_ceiling(std::uint32_t captured, std::uint32_t rows,
                                                    bool helper) noexcept {
    return helper && rows > 2 ? std::min(captured, 5U) : captured;
}

inline void seed(runtime::AdaptiveRoundTimeModel& time, runtime::AdaptiveHopRates& hops,
                 std::uint32_t max_rows, std::uint32_t ceiling, bool helper) {
    for (std::uint32_t rows = 1; rows <= max_rows; ++rows) {
        auto& table          = time.by_batch.at(rows - 1U);
        table.keep_confirmed = true;
        const auto index     = rows - 1U;
        const auto measured_row =
            helper ? kExpertHelperRowOfBatch.at(index) : kPrimaryOnlyRowOfBatch.at(index);
        const auto& source =
            helper ? kExpertHelperRows.at(measured_row) : kPrimaryOnlyRows.at(measured_row);
        const double root =
            static_cast<double>(rows) /
            (helper ? kHelperRootRate.at(measured_row) : kPrimaryRootRate.at(measured_row));
        runtime::adaptive_seed_time(table, 0, root, 4096);
        for (std::uint32_t arm = 1; arm <= batch_ceiling(ceiling, rows, helper); ++arm) {
            if (const double ratio = source.root_cost.at(arm - 1U); ratio > 0.0) {
                runtime::adaptive_seed_time(table, arm, root * ratio, 4096);
            }
        }
    }
    // Pool measured conditional probabilities with survival weights, so late hops with few
    // trials do not set the prior. Only greedy was measured: transfer it weakly to the other
    // laws, then learn each law independently from its own exploration rounds.
    std::array<double, 7> failures{}, reached{};
    const auto accumulate = [&](const auto& grid) {
        for (const auto& row : grid) {
            for (std::size_t arm = 0; arm < row.acceptance.size(); ++arm) {
                if (row.root_cost.at(arm) == 0.0) { continue; }
                double survival = 1.0;
                for (std::size_t hop = 0; hop <= arm; ++hop) {
                    const double p = row.acceptance.at(arm).at(hop);
                    reached.at(hop) += survival;
                    failures.at(hop) += survival * (1.0 - p);
                    survival *= p;
                }
            }
        }
    };
    if (helper) {
        accumulate(kExpertHelperRows);
    } else {
        accumulate(kPrimaryOnlyRows);
    }
    for (std::uint32_t law = 0; law < runtime::kAdaptiveDraftLaws; ++law) {
        for (std::size_t hop = 0; hop < failures.size(); ++hop) {
            if (reached.at(hop) == 0.0) { continue; }
            const float weight =
                law == static_cast<std::uint32_t>(runtime::AdaptiveDraftLaw::Greedy) ? 64.0F
                                                                                     : 32.0F;
            hops.pooled_trials[law][hop] = weight;
            hops.pooled_failures[law][hop] =
                weight * static_cast<float>(failures.at(hop) / reached.at(hop));
        }
    }
}

} // namespace ninfer::targets::qwen3_8_flash_next::picker_prior
