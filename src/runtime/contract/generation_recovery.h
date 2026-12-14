#pragma once

// The target-neutral evidence and feedback of bounded generation recovery: which repeated tool
// cycle a chat proves, and the chat messages a retry inserts after the closed failed turn. A
// frontend renders the inserted messages in its own chat format (its splice_recovery_prompt); the
// executor (runtime/engine/concurrent_executor.h) decides when a retry runs.

#include "ninfer/types.h"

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
    RepeatedContent
};

// Captures text-only thinking input for bounded internal regeneration.
// Tool evidence: two consecutive identical cycles of one to four complete
// rounds, identical ordered call batches and associated results, and substantial
// repeated reasoning in each phase. Multi-round cycles require whole reasoning;
// a single multi-call round may instead share a long, near-total passage. The next proposal
// must repeat the whole
// expected batch and reasoning. An intervening user turn, changed cycle or media
// disables this proof.
// It is not a claim to infer arbitrary external tool side effects.
class GenerationRecoveryContext {
public:
    static constexpr std::uint32_t maximum_attempts = 2;
    // nullptr unless the input is a text-only thinking chat with a generation prompt.
    [[nodiscard]] static std::shared_ptr<const GenerationRecoveryContext>
    analyze(const PromptInput& input);

    [[nodiscard]] bool has_repeated_tool_history() const noexcept {
        return !repeated_calls_.empty();
    }

    [[nodiscard]] bool repeats(std::span<const ToolCall> calls, std::string_view reasoning) const;

    [[nodiscard]] const PromptInput& input() const noexcept { return input_; }

    // Returns the original chat with reasoning removed from the two proved cycles only.
    [[nodiscard]] PromptInput without_cycle_reasoning() const;

    // A duplicate-tool retry (including a subsequent retry of that rewritten chat) must
    // re-render the edited conversation. Prior feedback includes its closed assistant turns.
    [[nodiscard]] std::optional<PromptInput>
    rewrite_recovery_chat(std::span<const ChatMessage> prior_feedback,
                          std::span<const ChatMessage> insert) const;

    // All supported feedback variants at this attempt, including the known
    // repeated-call batch when proof context exists. Used to bound suffix growth.
    [[nodiscard]] std::vector<std::vector<ChatMessage>>
    recovery_insert_variants(std::uint32_t attempt) const;

    // Only the new messages. Empty calls are one system notice. Calls are one
    // assistant message plus one tool message per call. History is not copied
    // and reasoning_content is not cleared. std::invalid_argument for an attempt
    // outside [1, maximum_attempts] and for calls other than the proven batch.
    [[nodiscard]] std::vector<ChatMessage> recovery_insert(
        std::span<const ToolCall> calls, std::uint32_t attempt,
        GenerationRecoveryNotice reason = GenerationRecoveryNotice::RepeatedReasoning) const;

private:
    PromptInput input_;
    std::vector<ToolCall> repeated_calls_;
    std::string repeated_reasoning_;
    std::vector<std::size_t> cycle_assistants_;
    enum class ReasoningMatch : std::uint8_t { Passage, Whole, WholeOrLongPassage };
    [[nodiscard]] static bool repeated_reasoning(std::string_view a, std::string_view b,
                                                 ReasoningMatch match);
    ReasoningMatch reasoning_match_ = ReasoningMatch::Passage;
};

} // namespace ninfer::runtime
