#pragma once

// Reuse paths of the host KV tiers and the readiness rule every tier lookup applies: whether a
// stored head can continue a prompt under the speculative backend the Engine runs. The tiers
// store the backend continuation state the rule reads (MTP KV, DFlash context, tail hidden) with
// each entry, so the rule belongs with them; a target without such state stores none of it and
// runs without a backend.

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::runtime::kv_tiers {

// The kind of an entry's rewrite checkpoint, a frontier before the execution frontier whose
// complete state the entry also holds: a turn closure (restored through RestoreTurnCheckpoint)
// or a response replay (RestoreResponseCheckpoint). The value is part of the entry layouts.
enum class RewriteCheckpointKind : std::uint8_t {
    TurnClosure,
    ResponseReplay,
};

// The kind of a stored context checkpoint head (a frontier other than the entry's execution
// frontier and rewrite checkpoint). The value is part of the RAM entry and disk meta layouts.
enum class ContextCheckpointKind : std::uint32_t {
    Ladder       = 0,
    TurnRollback = 1,
    OnDemand     = 2, // reserved; never written
};

[[nodiscard]] constexpr PrefixReusePath
reuse_path_for_context_checkpoint_kind(ContextCheckpointKind kind) noexcept {
    return kind == ContextCheckpointKind::TurnRollback ? PrefixReusePath::RestoreTurnRollback
                                                       : PrefixReusePath::RestoreContextCheckpoint;
}

[[nodiscard]] constexpr bool is_rewrite_checkpoint_restore(PrefixReusePath path) noexcept {
    return path == PrefixReusePath::RestoreTurnCheckpoint ||
           path == PrefixReusePath::RestoreResponseCheckpoint;
}

[[nodiscard]] constexpr bool is_staged_checkpoint_restore(PrefixReusePath path) noexcept {
    return path == PrefixReusePath::RestoreContextCheckpoint ||
           path == PrefixReusePath::RestoreTurnRollback;
}

[[nodiscard]] constexpr bool is_complete_checkpoint_restore(PrefixReusePath path) noexcept {
    return is_rewrite_checkpoint_restore(path) || is_staged_checkpoint_restore(path);
}

// RestoreContextCheckpoint with mtp_kv_valid >= F-1 is ready; it is not forced to FullReset.
[[nodiscard]] constexpr bool mtp_complete_checkpoint_ready(PrefixReusePath reuse,
                                                           std::uint32_t reuse_base,
                                                           std::uint32_t mtp_kv_valid) noexcept {
    return is_complete_checkpoint_restore(reuse) && reuse_base != 0 &&
           mtp_kv_valid >= reuse_base - 1;
}

// Planner FullReset fallback when MTP cannot legally continue the selected reuse path.
[[nodiscard]] constexpr bool mtp_prefix_reuse_ready(PrefixReusePath reuse, std::uint32_t reuse_base,
                                                    std::uint32_t mtp_kv_valid,
                                                    bool tail_hidden_valid,
                                                    bool mtp_cache) noexcept {
    if (reuse == PrefixReusePath::FullReset) { return true; }
    if (!mtp_cache) { return false; }
    if (reuse == PrefixReusePath::AppendAtFrontier) {
        return tail_hidden_valid && (reuse_base == 0 || mtp_kv_valid >= reuse_base - 1);
    }
    return mtp_complete_checkpoint_ready(reuse, reuse_base, mtp_kv_valid);
}

struct ReuseBackendPolicy {
    SpeculativeBackend backend = SpeculativeBackend::None;
    bool mtp_cache_present     = false;
    bool dflash_present        = false;
};

// The backend continuation state of one stored entry that the readiness rule reads.
struct ReuseReadiness {
    std::uint32_t mtp_kv_valid            = 0;
    std::uint32_t dflash_context_frontier = 0;
    // The entry holds the last position's output (its next-token logits), so a prompt equal to
    // the execution frontier needs no forward before sampling.
    bool tail_hidden_valid = false;
};

// Filter every candidate before ranking, including candidates in different RAM
// or disk entries. An unusable longer frontier cannot hide an earlier usable head.
[[nodiscard]] constexpr bool reuse_candidate_ready(const ReuseReadiness& state,
                                                   PrefixReusePath path, std::uint32_t frontier,
                                                   std::size_t prompt_tokens,
                                                   const ReuseBackendPolicy& policy) noexcept {
    if (path == PrefixReusePath::AppendAtFrontier) {
        if (prompt_tokens == frontier && !state.tail_hidden_valid) { return false; }
        if (policy.backend == SpeculativeBackend::DFlash &&
            state.dflash_context_frontier != frontier) {
            return false;
        }
    }
    if (policy.backend == SpeculativeBackend::Mtp &&
        !mtp_prefix_reuse_ready(path, frontier, state.mtp_kv_valid, state.tail_hidden_valid,
                                policy.mtp_cache_present)) {
        return false;
    }
    if (is_rewrite_checkpoint_restore(path) && policy.backend == SpeculativeBackend::DFlash) {
        if (!policy.dflash_present || state.dflash_context_frontier < frontier) { return false; }
    }
    return true;
}

} // namespace ninfer::runtime::kv_tiers
