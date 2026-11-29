#include "runtime/engine/recovery_prefill.h"

namespace ninfer::runtime {

bool recovery_output_budget_preserved(std::uint32_t spliced, std::uint32_t capacity,
                                      std::uint32_t remaining) noexcept {
    if (spliced > capacity) { return false; }
    return static_cast<std::uint64_t>(remaining) <=
           static_cast<std::uint64_t>(capacity) - spliced + 1ULL;
}

std::span<const TokenId> recovery_splice_prefix(std::span<const TokenId> resident_prefix,
                                                std::span<const TokenId> original_prompt) noexcept {
    if (!resident_prefix.empty()) { return resident_prefix; }
    return original_prompt;
}

RecoveryPrefillDecision route_recovery_prefill(const RecoveryPrefillInput& input) noexcept {
    if (!input.splice_accepted) {
        return {RecoveryPrefillRoute::Exhaust, kRecoveryPrologueExhausted};
    }
    if (!input.output_budget_preserved || !input.pages_fit) {
        return {RecoveryPrefillRoute::Exhaust, kRecoveryBudgetExhausted};
    }
    if (input.force_cold_prefill || !input.allow_prefix_reuse) {
        return {RecoveryPrefillRoute::Cold, {}};
    }
    if (input.lane_retained && input.resident_reusable_tokens > 0) {
        if (!input.can_admit_lane) {
            return {RecoveryPrefillRoute::Exhaust, kRecoveryLaneExhausted};
        }
        return {RecoveryPrefillRoute::ResidentSuffix, {}};
    }
    const std::uint32_t ram  = input.ram_reusable_tokens;
    const std::uint32_t disk = input.disk_reusable_tokens;
    if (ram == 0 && disk == 0) { return {RecoveryPrefillRoute::Cold, {}}; }
    if (disk > ram) { return {RecoveryPrefillRoute::HostDisk, {}}; }
    return {RecoveryPrefillRoute::HostRam, {}};
}

} // namespace ninfer::runtime
