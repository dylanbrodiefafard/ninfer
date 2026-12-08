#pragma once

// The DSpark per-batch arm table of the RTX 5090 bring-up placement (plans/deepseek-v4.1-flash.md
// Section 3.3, width policy): for batch sizes 1..12, the default arm (the fastest measured,
// including K0) and, for each fixed arm K1..K5, its per-hop conditional acceptance and its round
// cost relative to a K0 round. Measured by ninfer_deepseek_v4_1_flash_dspark on the RTX 5090
// (static 5090 plus pinned host tail placement, the twelve M0 coding prompts of 1.6k-3.9k tokens,
// p-less 1.5, draft temperature 0.5, 32 rounds per arm interleaved round by round on the same
// lanes). Acceptance of 1 over the sample is recorded as 0.999. C13–C16 have no measured drafting
// arms: adaptive runs K0 at those widths, while explicit fixed arms are independent of the table.

#include "targets/deepseek_v4_1_flash/impl/config.h"
#include "targets/startup_options.h"

#include "runtime/speculation/batch_policy.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace ninfer::targets::deepseek_v4_1_flash {

using DsparkBatchPolicy = runtime::speculation::SpeculativeBatchPolicy<kDsparkBlock>;

inline constexpr std::array<DsparkBatchPolicy, kMaxLanes> kDsparkBatchPolicy = {{
    // C1: tok/s K0..K5 36.8 46.7 51.1 53.8 47.9 56.7
    {5,
     {{{0.844},
       {0.844, 0.926},
       {0.875, 0.929, 0.923},
       {0.750, 0.875, 0.999, 0.857},
       {0.844, 0.926, 0.920, 0.957, 0.999}}},
     {1.45, 1.89, 2.35, 2.78, 3.06}},
    // C2: tok/s K0..K5 43.0 54.3 57.0 62.0 67.5 63.6
    {4,
     {{{0.953},
       {0.922, 0.949},
       {0.922, 0.966, 0.947},
       {0.922, 0.949, 0.982, 0.909},
       {0.859, 0.945, 0.885, 0.957, 0.955}}},
     {1.55, 2.11, 2.54, 2.83, 3.20}},
    // C3: tok/s K0..K5 47.3 57.1 63.5 67.1 70.2 70.5
    {5,
     {{{0.885},
       {0.938, 0.956},
       {0.885, 0.941, 0.975},
       {0.896, 0.942, 0.975, 0.924},
       {0.865, 0.916, 0.961, 0.973, 0.986}}},
     {1.56, 2.11, 2.49, 2.91, 3.28}},
    // C4: tok/s K0..K5 54.3 62.9 66.1 67.3 72.8 72.1
    {4,
     {{{0.859},
       {0.867, 0.901},
       {0.828, 0.915, 0.928},
       {0.852, 0.908, 0.970, 0.875},
       {0.859, 0.909, 0.930, 0.882, 0.951}}},
     {1.60, 2.18, 2.65, 3.01, 3.48}},
    // C5: tok/s K0..K5 50.5 59.8 67.1 69.9 72.2 69.5
    {4,
     {{{0.887},
       {0.881, 0.957},
       {0.887, 0.930, 0.939},
       {0.900, 0.903, 0.946, 0.878},
       {0.844, 0.919, 0.911, 0.920, 0.933}}},
     {1.60, 2.05, 2.52, 2.91, 3.33}},
    // C6: tok/s K0..K5 54.2 62.8 70.4 74.6 76.7 73.1
    {4,
     {{{0.865},
       {0.922, 0.859},
       {0.922, 0.898, 0.925},
       {0.885, 0.935, 0.925, 0.850},
       {0.865, 0.867, 0.882, 0.945, 0.942}}},
     {1.61, 2.09, 2.55, 2.92, 3.33}},
    // C7: tok/s K0..K5 54.5 61.9 63.4 66.9 71.8 72.5
    {5,
     {{{0.830},
       {0.799, 0.866},
       {0.821, 0.897, 0.927},
       {0.862, 0.865, 0.916, 0.882},
       {0.844, 0.894, 0.876, 0.885, 0.931}}},
     {1.61, 2.14, 2.64, 2.95, 3.30}},
    // C8: tok/s K0..K5 55.5 62.9 70.3 73.6 80.6 76.3
    {4,
     {{{0.801},
       {0.875, 0.871},
       {0.836, 0.949, 0.887},
       {0.902, 0.887, 0.912, 0.904},
       {0.844, 0.875, 0.926, 0.846, 0.966}}},
     {1.59, 2.08, 2.51, 2.82, 3.20}},
    // C9: tok/s K0..K5 61.1 70.5 77.4 84.2 85.2 79.6
    {4,
     {{{0.844},
       {0.868, 0.888},
       {0.885, 0.906, 0.931},
       {0.861, 0.907, 0.947, 0.915},
       {0.840, 0.901, 0.954, 0.904, 0.952}}},
     {1.60, 2.08, 2.49, 2.91, 3.53}},
    // C10: tok/s K0..K5 60.2 71.7 78.5 83.3 79.1 80.8
    {3,
     {{{0.866},
       {0.887, 0.905},
       {0.866, 0.910, 0.933},
       {0.881, 0.894, 0.940, 0.899},
       {0.831, 0.910, 0.959, 0.935, 0.954}}},
     {1.57, 2.06, 2.45, 3.10, 3.45}},
    // C11: tok/s K0..K5 60.8 72.2 81.5 86.9 86.3 83.0
    {3,
     {{{0.844},
       {0.869, 0.882},
       {0.864, 0.914, 0.932},
       {0.884, 0.929, 0.927, 0.903},
       {0.804, 0.905, 0.961, 0.931, 0.930}}},
     {1.55, 1.97, 2.37, 2.93, 3.29}},
    // C12: tok/s K0..K5 62.8 74.6 83.5 89.0 89.2 86.2
    {4,
     {{{0.844},
       {0.867, 0.877},
       {0.859, 0.912, 0.927},
       {0.885, 0.926, 0.933, 0.898},
       {0.807, 0.913, 0.961, 0.926, 0.929}}},
     {1.55, 1.97, 2.38, 2.93, 3.29}},
    {}, // C13
    {}, // C14
    {}, // C15
    {}, // C16
}};

/**
 * One row's inputs to a DSpark round's width: its own arm (the adaptive table's default under the
 * request's ceiling, or the fixed width; 0 drafts nothing) and its limit, the drafts its output
 * budget and reservation leave room for (0..kDsparkBlock).
 *
 * A round drafts `hops` hops, the widest extent any row's own arm and limit allow, and every row
 * then drafts min(hops, limit), past its own arm when the round is wider. The round's cost is set
 * by its b x (hops + 1) verify columns, not by the rows' extents: the drafter proposes every hop
 * for every row, and the verify forward routes every column to its experts and runs every
 * projection and the head on it; a padding column (past its row's extent) skips only its
 * attention, index selection and state writes. A narrower arm, such as a request ceiling stepped
 * down to K0, therefore only votes for the round's width. The drafter always runs its full
 * five-position block and samples hops in order, so a hop's proposal does not depend on the
 * round's width; unlike Flash-Next's symmetric DFlash2, the round need not keep an unclipped arm's
 * width, and is never wider than the widest extent a row can use. Only a row whose extent is its
 * own arm observes the table: p-less block verification can accept a prefix of a longer chain
 * where the shorter chain would reject it, so a wider walk truncated to the row's arm is not an
 * observation of that arm, and observing at the round's width would reset the row's windows
 * whenever the batch changes.
 */
struct DsparkRowWidth {
    std::int32_t arm   = 0;
    std::int32_t limit = 0;
};

// The round's hops (0: no row drafts, and the round is a plain decode).
[[nodiscard]] constexpr std::int32_t dspark_round_hops(std::span<const DsparkRowWidth> rows) {
    std::int32_t hops = 0;
    for (const DsparkRowWidth& row : rows) { hops = std::max(hops, std::min(row.arm, row.limit)); }
    return hops;
}

// The row's extent in a round of `hops` hops.
[[nodiscard]] constexpr std::int32_t dspark_row_extent(DsparkRowWidth row, std::int32_t hops) {
    return std::min(hops, row.limit);
}

// The table arm the row's round observes at extent `extent`, or 0 when it observes none.
[[nodiscard]] constexpr std::int32_t dspark_observed_arm(DsparkRowWidth row, std::int32_t extent) {
    return row.arm > 0 && extent == row.arm ? row.arm : 0;
}

static_assert(runtime::speculation::speculative_rows_valid<kDsparkBlock>(kDsparkBatchPolicy));
static_assert(runtime::speculation::widest_default<kDsparkBlock>(kDsparkBatchPolicy) ==
              kDeepseekDsparkDraftCeiling);

} // namespace ninfer::targets::deepseek_v4_1_flash
