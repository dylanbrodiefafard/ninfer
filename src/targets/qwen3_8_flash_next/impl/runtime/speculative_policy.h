#pragma once

#include "config.h"
#include "runtime/speculation/batch_policy.h"
#include "targets/startup_options.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::targets::qwen3_8_flash_next {

// Expert placement of the running Program. Each has its own per-batch table: the R9700 helper
// keeps most expert records in VRAM, so a wider verification round costs much less than on the
// primary alone, where it reads more of the routed tail from host memory.
enum class SpeculativePlacement : std::uint8_t { PrimaryOnly, ExpertHelper };

// Per-batch-size default of the adaptive draft arm, over the arms K1..kDflashMaxK
// (runtime/speculation/batch_policy.h). RTX 5090, NVFP4 KV, 4096-token prompts, greedy outputs,
// fixed-arm fresh-process lanes-bench.
using SpeculativeBatchPolicy   = runtime::speculation::SpeculativeBatchPolicy<kDflashMaxK>;
using SpeculativeRequestPolicy = runtime::speculation::SpeculativeRequestPolicy<kDflashMaxK>;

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

static_assert(runtime::speculation::speculative_rows_valid<kDflashMaxK>(kPrimaryOnlyRows) &&
                  runtime::speculation::speculative_rows_valid<kDflashMaxK>(kExpertHelperRows),
              "a default arm or step-down reference uses an unmeasured speculation arm");
static_assert(runtime::speculation::widest_default<kDflashMaxK>(kPrimaryOnlyRows) ==
                      targets::kFlashNextPrimaryDraftCeiling &&
                  runtime::speculation::widest_default<kDflashMaxK>(kExpertHelperRows) ==
                      targets::kFlashNextHelperDraftCeiling,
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

} // namespace ninfer::targets::qwen3_8_flash_next
