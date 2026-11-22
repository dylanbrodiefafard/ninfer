#pragma once

// Lane-split pipelining of expert-helper decode and verification rounds
// (docs/maintainer/qwen3.8-flash-next-expert-helper.md, section 12). A pipelined round runs its
// lanes as two halves, skewed across layers: the 5090 runs one half's layer while the R9700 runs
// the other half's routed experts, so neither device waits on the other's whole batch.

#include "ninfer/ops/moe_helper_contract.h"

#include <cstdint>

namespace ninfer::targets::qwen3_8_flash_next {

// Whether the Program pipelines the rounds the policy admits (helper_round_pipelined).
enum class HelperPipeline : std::uint8_t { Disabled, Enabled };

// How one round's columns reach the helper: one packet per layer, or the two halves of a
// pipelined round, each its own packet on its own mailbox ring.
enum class HelperRoundSplit : std::uint8_t { Whole, Halves };

// Which split an eager verification uses: the Program's policy, or the unsplit round.
enum class RoundSchedule : std::uint8_t { Policy, Whole };

// Greedy A/B at the helper table's default widths shows 9–14% faster rounds at C7–C12, but
// mixed results at C3–C6 and at width 2 (K1). Above the persistent Op's column limit, the
// whole round takes the grouped route (expert-helper doc section 12).
inline constexpr std::int32_t kHelperPipelineMinRows  = 7;
inline constexpr std::int32_t kHelperPipelineMinWidth = 3;

[[nodiscard]] constexpr bool helper_round_pipelined(HelperPipeline pipeline, std::int32_t rows,
                                                    std::int32_t width) noexcept {
    const std::int32_t columns = rows * width;
    return pipeline == HelperPipeline::Enabled && rows >= kHelperPipelineMinRows &&
           width >= kHelperPipelineMinWidth && columns <= ops::kMoeHelperPersistentMaxTokens;
}

// Rows of a pipelined round's first half (the smaller one, so the R9700 starts sooner); the second
// half takes the remaining rows.
[[nodiscard]] constexpr std::int32_t helper_first_half_rows(std::int32_t rows) noexcept {
    return rows / 2;
}

} // namespace ninfer::targets::qwen3_8_flash_next
