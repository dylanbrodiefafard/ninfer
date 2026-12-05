#pragma once

// The Qwen3.6-family Program's adaptive arm set and graph-topology indexing; the arm-selection
// policy itself is shared (runtime/generation/adaptive_draft.h).

#include "runtime/generation/adaptive_draft.h"

#include "ninfer/types.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::targets::qwen3_6 {

// The picker's switch margin (AdaptiveDraftConfig::switch_seconds): 1 ms, small against this
// Program's DFlash2 and MTP round times, keeps a coin-flip lead from changing the arm's graphs.
inline constexpr float kAdaptiveSwitchSeconds = 0.001f;

// DFlash captures {3..min(N, maximum_adaptive_k)}; each target bounds its set by the widths its
// verify routes serve without a slower fallback.
[[nodiscard]] inline std::vector<std::uint32_t>
adaptive_draft_ks(SpeculativeBackend backend, std::uint32_t n, bool adaptive,
                  std::uint32_t dflash_maximum_adaptive_k) {
    if (!adaptive || backend == SpeculativeBackend::None || n == 0) { return {n}; }
    std::vector<std::uint32_t> out;
    if (backend == SpeculativeBackend::Mtp) {
        for (std::uint32_t k = 3; k <= 5 && k <= n; ++k) { out.push_back(k); }
        return out.empty() ? std::vector<std::uint32_t>{n} : out;
    }
    // k=1/2 never beat k=3 at any C=1..6 on the A8 verify routes: C=1 round time is nearly flat
    // in k, and at C>=4 a k=4 round is cheaper than a k=1 round. DFlash2 adds a k=2 chain shape
    // from batch 9 (kDFlashShortArmK in instance.h), where packed verify tiles favor it.
    if (n < 5) { return {n}; }
    for (std::uint32_t k = 3; k <= n && k <= dflash_maximum_adaptive_k; ++k) { out.push_back(k); }
    return out.empty() ? std::vector<std::uint32_t>{n} : out;
}

[[nodiscard]] inline std::uint32_t adaptive_k_stride(std::uint32_t max_concurrency,
                                                     std::uint32_t max_planned_topology) {
    return max_concurrency * (1U + max_planned_topology);
}

[[nodiscard]] inline std::uint32_t adaptive_topology_class(std::uint32_t k_index,
                                                           std::uint32_t k_stride,
                                                           std::uint32_t planned_topology,
                                                           std::uint32_t max_concurrency,
                                                           std::uint32_t batch_size) {
    return k_index * k_stride + planned_topology * max_concurrency + (batch_size - 1U);
}

// Speculative verify graphs are captured with and without the tool-grammar mask
// exchange: a round whose batch has no grammar row skips it, and any grammar row
// selects the variant whose host-stream exchange overlaps target verification.
inline constexpr std::uint32_t kGrammarExchangeVariants = 2;

[[nodiscard]] constexpr std::uint32_t grammar_exchange_topology(std::uint32_t topology,
                                                                bool exchange) noexcept {
    return topology * kGrammarExchangeVariants + (exchange ? 1U : 0U);
}

// Smallest captured k. First round selects from T if any exist; this is the
// fallback when every T is unknown. Not a throughput attractor.
[[nodiscard]] inline std::uint32_t adaptive_seed_k(std::span<const std::uint32_t> captured_ks,
                                                   SpeculativeBackend) {
    if (captured_ks.empty()) { return 0; }
    return captured_ks.front();
}

} // namespace ninfer::targets::qwen3_6
