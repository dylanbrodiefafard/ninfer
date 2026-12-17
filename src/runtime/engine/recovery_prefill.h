#pragma once

// The executor's prefill routing for a generation-recovery attempt: how a spliced retry prompt is
// rebuilt on its lane (resident suffix, host RAM or disk restore, cold prefill) or why the
// attempt is exhausted. Independent of the frontend that produced the splice.

#include "ninfer/types.h"

#include <cstdint>
#include <span>
#include <string_view>

namespace ninfer::runtime {

// The exhaustion details route_recovery_prefill() publishes; serving maps them to metric causes.
inline constexpr std::string_view kRecoveryOutputSpent =
    "retained output consumed the request's output allowance";
inline constexpr std::string_view kRecoveryRetryLimitExhausted = "no recovery retry remains";
inline constexpr std::string_view kRecoveryPrologueExhausted =
    "open generation is not the thinking prologue";
inline constexpr std::string_view kRecoveryBudgetExhausted =
    "repaired request cannot preserve its refunded output allowance within the context limit";
inline constexpr std::string_view kRecoveryKvExhausted =
    "insufficient KV pool pages for the repaired request's refunded output allowance";
inline constexpr std::string_view kRecoveryLaneExhausted = "reserved lane cannot be rebuilt safely";

// False when the spliced prompt cannot keep `remaining` output tokens inside `capacity`.
[[nodiscard]] bool recovery_output_budget_preserved(std::uint32_t spliced, std::uint32_t capacity,
                                                    std::uint32_t remaining) noexcept;

enum class RecoveryPrefillRoute : std::uint8_t {
    ResidentSuffix,
    HostRam,
    HostDisk,
    Cold,
    Exhaust,
};

struct RecoveryPrefillDecision {
    RecoveryPrefillRoute route = RecoveryPrefillRoute::Cold;
    std::string_view detail{};
};

struct RecoveryPrefillInput {
    bool splice_accepted                   = false;
    bool allow_prefix_reuse                = false;
    bool force_cold_prefill                = false;
    bool lane_retained                     = false;
    std::uint32_t resident_reusable_tokens = 0;
    bool can_admit_lane                    = false;
    bool output_budget_preserved           = false;
    std::uint32_t ram_reusable_tokens      = 0;
    std::uint32_t disk_reusable_tokens     = 0;
};

// The only recovery prefill branch. A positive resident reuse does not consult
// the host counts. Host counts are used only after the resident plan reused nothing.
[[nodiscard]] RecoveryPrefillDecision
route_recovery_prefill(const RecoveryPrefillInput& input) noexcept;

// The splice prefix. A non-empty resident ledger copy wins. The original prompt
// is the prefix only when that copy is empty.
[[nodiscard]] std::span<const TokenId>
recovery_splice_prefix(std::span<const TokenId> resident_prefix,
                       std::span<const TokenId> original_prompt) noexcept;

} // namespace ninfer::runtime
