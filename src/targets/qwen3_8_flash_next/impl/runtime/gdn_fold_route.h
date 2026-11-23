#pragma once

// Where a verification commit folds the accepted GDN prefix into the FP32 recurrent state
// (docs/maintainer/qwen3.8-flash-next-plan.md, "GDN fold-on-read"). Folding at commit reads and
// writes every committing lane's 108 MiB of state on the fold stream beside the next drafter,
// which it slows through DRAM contention; the deferred route publishes only the convolution
// history at commit and lets the next verification's record Op fold the prefix while it already
// holds the state in registers, removing that extra state pass.

#include <cstdint>

namespace ninfer::targets::qwen3_8_flash_next {

// Smallest committing batch that defers its GDN fold. The deferred route adds per-round fixed
// work (the record-bank copy, the convolution-only publication and the fold inside the next
// round's record Op, which no longer overlaps the drafter), so a small batch, whose forked fold
// overlaps the drafter and costs little contention, keeps folding at commit.
inline constexpr std::int32_t kDeferredGdnFoldMinRows = 6;

} // namespace ninfer::targets::qwen3_8_flash_next
