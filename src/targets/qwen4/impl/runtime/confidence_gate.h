#pragma once

#include "runtime/generation/adaptive_draft.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>

namespace ninfer::targets::qwen4 {

// Each entry is max(q_i), not q_i(sampled_id). It can depend on earlier drafts but not
// the current draw. Stop at the FIRST weak hop: later confidence cannot veto an earlier
// draft. Thus the retained proposal still has law q_i given its prefix. Exactness assumes
// width-invariant target logits for that prefix; packed BF16 execution need not be bit-identical.
// For block accept, the stopped node is a leaf (h_i = p_i); at an internal node E_q[p_child] = p_i
// - Z_i, the same identity used by the fixed-depth walk. No RNG domains or keys change. Keep the
// first hop: by this point its proposal cost is sunk.
[[nodiscard]] inline std::int32_t confidence_extent(std::span<const float> top1,
                                                    float threshold) noexcept {
    if (top1.empty()) { return 0; }
    const auto weak = std::find_if(top1.begin() + 1, top1.end(), [threshold](float q) {
        return !std::isfinite(q) || q < threshold;
    });
    return static_cast<std::int32_t>(weak - top1.begin());
}

// A zero extent ages evidence without a trial. A matcher or publication clamp on a
// nonempty walk censors it. For a full walk, only verified hops can be trials, but their
// proposal law (and therefore hazard-ratio normalization) belongs to the drafting arm.
inline void record_verified_draft_round(runtime::AdaptiveDraftState& state,
                                        runtime::AdaptiveHopRates& rates, std::uint32_t accepted,
                                        std::uint32_t extent, std::uint32_t draft_k, bool full_walk,
                                        runtime::AdaptiveRoundRole role) {
    if (extent != 0 && !full_walk) { return; }
    runtime::adaptive_record_round(state, std::min(accepted, extent), extent, draft_k, &rates,
                                   role);
}

} // namespace ninfer::targets::qwen4
