#pragma once

#include "targets/deepseek_v4_1_flash/impl/config.h"
#include "targets/startup_options.h"

#include "runtime/speculation/root_cost_policy.h"

#include <algorithm>
#include <array>

namespace ninfer::targets::deepseek_v4_1_flash {

using DsparkRootCostPolicy = runtime::speculation::ChainRootCostPolicy<kDsparkBlock>;
using DsparkRootCosts      = runtime::speculation::SpeculativeRootCosts<kDsparkBlock>;
using DsparkCostTable      = std::array<DsparkRootCosts, ops::kDsparkMaxBatch>;

// Static expert placements on the RTX 5090, alone or paired with the R9700. Rows are batch
// sizes 1..12; columns are interleaved K1..K5 Program round latencies divided by K0 on the
// same placement with the drafter resident (p-less 1.5, draft temperature 0.5). See the S11b
// result in plans/deepseek-v4.1-flash.md for the panels and cost selection.
inline constexpr DsparkCostTable kDsparkPrimaryRootCosts = {{
    {1.46, 1.90, 2.35, 2.79, 3.06},
    {1.55, 2.12, 2.54, 2.83, 3.21},
    {1.57, 2.11, 2.49, 2.92, 3.28},
    {1.61, 2.18, 2.66, 3.01, 3.49},
    {1.60, 2.06, 2.53, 2.91, 3.34},
    {1.61, 2.10, 2.56, 2.93, 3.33},
    {1.62, 2.14, 2.64, 2.96, 3.30},
    {1.60, 2.09, 2.52, 2.83, 3.21},
    {1.60, 2.09, 2.50, 2.92, 3.53},
    {1.57, 2.07, 2.45, 3.11, 3.46},
    {1.56, 1.97, 2.38, 2.93, 3.29},
    {1.56, 1.98, 2.38, 2.93, 3.30},
}};

inline constexpr DsparkCostTable kDsparkHelperRootCosts = {{
    {1.45, 1.92, 2.08, 2.29, 2.39},
    {1.51, 1.72, 1.98, 2.32, 2.56},
    {1.47, 1.86, 2.06, 2.37, 2.69},
    {1.47, 1.82, 2.12, 2.33, 2.68},
    {1.48, 1.81, 2.16, 2.47, 2.79},
    {1.53, 1.92, 2.17, 2.46, 2.66},
    {1.51, 1.90, 2.22, 2.56, 2.83},
    {1.56, 1.95, 2.21, 2.49, 2.87},
    {1.55, 1.92, 2.20, 2.64, 2.83},
    {1.53, 1.88, 2.16, 2.51, 2.86},
    {1.58, 1.88, 2.25, 2.52, 2.81},
    {1.57, 1.89, 2.25, 2.58, 2.82},
}};

static_assert(kDeepseekDsparkDraftCeiling == kDsparkBlock);
static_assert([] {
    for (const auto* table : {&kDsparkPrimaryRootCosts, &kDsparkHelperRootCosts}) {
        for (const auto& costs : *table) {
            if (!(costs.front() > 1.0 && std::ranges::is_sorted(costs))) { return false; }
        }
    }
    return true;
}());

} // namespace ninfer::targets::deepseek_v4_1_flash
