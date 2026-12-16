#pragma once

// The target-neutral evidence and feedback of bounded generation recovery: which repeated tool
// cycle a chat proves, and the chat messages a retry inserts after the closed failed turn. A
// frontend renders the inserted messages in its own chat format (its splice_recovery_prompt); the
// executor (runtime/engine/concurrent_executor.h) decides when a retry runs.

#include "ninfer/types.h"

#include <array>
#include <bitset>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::runtime {

// Closes a failed turn and appends its feedback in conversation form, for native re-rendering.
// Tool feedback already starts with the failed assistant's rejected batch.
void append_recovery_feedback(std::vector<ChatMessage>& messages,
                              std::span<const ChatMessage> insert);

enum class GenerationRecoveryNotice : std::uint8_t {
    ReasoningLimit,
    RepeatedReasoning,
    ReasoningReplay,
    RepeatedContent,
    ToolSchemaRejected,
    ToolLoopNudge,
    CopiedToolPoll,
    ToolLoopEscalation
};

enum class RecoveryOutputMode : std::uint8_t { Native, TextOnly };
enum class ToolCycleAction : std::uint8_t {
    Publish,
    Affirm,
    Retry,
    CopiedPollRetry,
    Nudge,
    Escalate
};
inline constexpr std::size_t kMaximumToolCyclePeriod = 4;
// Bit period - 1 identifies a proof in the immutable recovery context.
using ToolCycleMask = std::bitset<kMaximumToolCyclePeriod>;

struct ToolCycleDecision {
    ToolCycleAction action = ToolCycleAction::Publish;
    std::uint32_t period   = 0;
    std::uint32_t count    = 0;
};

// Captures text-only chat input for bounded internal regeneration. A trailing period of
// one to four complete rounds must repeat the ordered calls and their associated results.
// Three cycles are sufficient alone; two also require substantial repeated reasoning in each
// phase and in the next proposal. No proof crosses an intervening non-tool turn or media.
// It is not a claim to infer arbitrary external tool side effects.
class GenerationRecoveryContext {
public:
    static constexpr std::uint32_t maximum_attempts = 2;
    // A capped request may nudge after both clean retries, then use the terminal attempt.
    static constexpr std::uint32_t maximum_tool_attempts = maximum_attempts + 2;
    // Three unchanged cycles justify a nudge; twice that evidence justifies taking away tools
    // even across separate requests that each affirm the same poll.
    static constexpr std::uint32_t tool_escalation_repeat_count = 6;
    // Null unless the input is a text-only chat with a generation prompt and either thinking
    // is enabled or a reasoning-free tool proof exists. Intake omissions are message indices
    // in the original input; they change the owned prompt, not the proof.
    [[nodiscard]] static std::shared_ptr<const GenerationRecoveryContext>
    analyze(const PromptInput& input, LoopProgressArms arms = {},
            std::span<const std::size_t> intake_stripped = {});

    [[nodiscard]] bool has_repeated_tool_history() const noexcept { return proved_periods().any(); }

    [[nodiscard]] ToolCycleMask proved_periods() const noexcept;
    [[nodiscard]] ToolCycleDecision tool_cycle_action(std::span<const ToolCall> calls,
                                                      std::string_view reasoning,
                                                      std::uint32_t attempts, ToolCycleMask nudged,
                                                      std::uint32_t capped_nudge_period = 0,
                                                      bool copied_poll_retried = false) const;

    [[nodiscard]] bool enabled(LoopProgressArm arm) const {
        return loop_progress_enabled(arms_, arm);
    }

    [[nodiscard]] std::uint32_t attempt_bound() const noexcept {
        return has_repeated_tool_history() ? maximum_tool_attempts + copied_poll_retry_slots()
                                           : maximum_attempts;
    }

    // Without a policy-forced close, tool recovery has only the terminal extra attempt.
    [[nodiscard]] std::uint32_t uncapped_attempt_bound() const noexcept {
        return has_repeated_tool_history() ? maximum_attempts + 1 + copied_poll_retry_slots()
                                           : maximum_attempts;
    }

    // The model-facing history, including any intake omissions. Proofs use the original bodies.
    [[nodiscard]] const PromptInput& input() const noexcept { return input_; }

    [[nodiscard]] bool removes_reasoning(ToolCycleMask edits,
                                         std::span<const std::size_t> copied) const;

    // Clears only reasoning covered by the selected trailing proofs or copied passages.
    [[nodiscard]] PromptInput
    without_cycle_reasoning(ToolCycleMask edits, std::span<const std::size_t> copied = {}) const;

    // A rejected tool batch must render in the native conversation format. Prior feedback
    // includes its closed assistant turns; edits also include any earlier interventions.
    [[nodiscard]] std::optional<PromptInput>
    rewrite_recovery_chat(std::span<const ChatMessage> prior_feedback,
                          std::span<const ChatMessage> insert, ToolCycleMask edits,
                          std::span<const std::size_t> copied = {},
                          bool force_rewrite                  = false) const;

    // All supported feedback variants at this attempt, including the known
    // repeated-call batch when proof context exists. Used to bound suffix growth.
    [[nodiscard]] std::vector<std::vector<ChatMessage>>
    recovery_insert_variants(std::uint32_t attempt) const;

    // Only the new messages. Empty calls are one system notice. Calls are one
    // assistant message plus one tool message per call. History is not copied
    // and reasoning_content is not cleared. std::invalid_argument for an attempt
    // outside [1, attempt_bound()] and for calls other than the proven batch.
    [[nodiscard]] std::vector<ChatMessage>
    recovery_insert(std::span<const ToolCall> calls, std::uint32_t attempt,
                    GenerationRecoveryNotice reason = GenerationRecoveryNotice::RepeatedReasoning,
                    std::uint32_t period            = 0) const;

private:
    enum class ReasoningMatch : std::uint8_t { Passage, Whole, WholeOrLongPassage };

    struct Proof {
        std::vector<std::size_t> assistants;
        std::optional<std::string> omitted_next_reasoning;
        std::uint32_t count  = 0;
        ReasoningMatch match = ReasoningMatch::Passage;
    };

    [[nodiscard]] std::uint32_t copied_poll_retry_slots() const {
        return enabled(LoopProgressArm::RejectCopiedPoll) ? 1U : 0U;
    }

    LoopProgressArms arms_;
    PromptInput input_;
    std::array<Proof, kMaximumToolCyclePeriod> proofs_;
    [[nodiscard]] static bool repeated_reasoning(std::string_view a, std::string_view b,
                                                 ReasoningMatch match);
};

} // namespace ninfer::runtime
