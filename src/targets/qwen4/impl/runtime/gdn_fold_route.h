#pragma once

// Where a verification commit folds the accepted GDN prefix into the FP32 recurrent state
// (docs/maintainer/qwen3.8-flash-next-plan.md, "GDN fold-on-read"). Folding at commit reads and
// writes every committing lane's 108 MiB of state on the fold stream beside the next drafter,
// which it slows through DRAM contention; the deferred route publishes only the convolution
// history at commit and lets the next verification's record Op fold the prefix while it already
// holds the state in registers, removing that extra state pass.

#include "targets/qwen4/impl/leaf_namespace.h"

#include <cstdint>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// Smallest committing batch that defers its GDN fold. Deferral adds fixed work per round (the
// record-bank copy, the convolution-only publication, and a fold inside the next round's record
// Op that no longer overlaps the drafter), and saves one state pass per committing lane. A greedy
// fixed-K A/B on the RTX 5090 + R9700 helper (always versus never deferring, identical tokens;
// docs/maintainer/qwen3.8-flash-next-plan.md) measured +0.11 ms per round at C1 K5, -0.06 at C2,
// -0.17 at C3, -0.21 at C4 K5, -0.37 to -0.68 at C5-C8 K3 and -1.23 at C12 K2. C2 is within
// noise, so deferral starts at three rows.
inline constexpr std::int32_t kDeferredGdnFoldMinRows = 3;

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
