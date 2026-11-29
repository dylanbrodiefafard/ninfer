#pragma once

#include "ninfer/types.h"
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::targets::qwen3_6 {

enum class GenerationRecoveryNotice {
    ReasoningLimit,
    RepeatedReasoning,
    ReasoningReplay,
    RepeatedContent
};

// Captures text-only thinking input for bounded internal regeneration.
// Tool evidence: two consecutive identical cycles of one to four complete
// rounds, identical ordered call batches and associated results, and substantial
// repeated reasoning in each phase (whole normalized reasoning for multi-round
// or multi-call cycles). The next proposal must repeat the whole
// expected batch and reasoning. An intervening user turn, changed cycle or media
// disables this proof.
// It is not a claim to infer arbitrary external tool side effects.
class GenerationRecoveryContext {
public:
    static constexpr std::uint32_t maximum_attempts = 2;
    [[nodiscard]] static std::shared_ptr<const GenerationRecoveryContext>
    analyze(const PromptInput& input);

    [[nodiscard]] bool has_repeated_tool_history() const noexcept {
        return !repeated_calls_.empty();
    }

    [[nodiscard]] bool repeats(std::span<const ToolCall> calls, std::string_view reasoning) const;

    [[nodiscard]] const PromptInput& input() const noexcept { return input_; }

    // Only the new messages. Empty calls are one system notice. Calls are one
    // assistant message plus one tool message per call. History is not copied
    // and reasoning_content is not cleared.
    // All supported native feedback variants at this attempt, including the known
    // repeated-call batch when proof context exists. Used to bound suffix growth.
    [[nodiscard]] std::vector<std::vector<ChatMessage>>
    recovery_insert_variants(std::uint32_t attempt) const;

    [[nodiscard]] std::vector<ChatMessage> recovery_insert(
        std::span<const ToolCall> calls, std::uint32_t attempt,
        GenerationRecoveryNotice reason = GenerationRecoveryNotice::RepeatedReasoning) const;

private:
    PromptInput input_;
    std::vector<ToolCall> repeated_calls_;
    std::string repeated_reasoning_;
    bool exact_reasoning_ = false;
};

// Exact native generation prologues and their corresponding turn closures.
// The thinking close does not repeat its prologue.
inline constexpr std::string_view kRecoveryThinkingPrologue = "<|im_start|>assistant\n<think>\n";
inline constexpr std::string_view kRecoveryNonThinkingPrologue =
    "<|im_start|>assistant\n<think>\n\n</think>\n\n";
inline constexpr std::string_view kRecoveryContentTurnClose = "<|im_end|>\n";
inline constexpr std::string_view kRecoveryTurnClose        = "\n</think>\n\n<|im_end|>\n";

// False when any piece is empty, the prefix does not end with the prologue ids,
// or a piece's decoded text differs from the text that was encoded.
[[nodiscard]] bool
recovery_suffix_tokens_ok(std::span<const TokenId> prefix, std::span<const TokenId> prologue,
                          std::span<const TokenId> turn_close, std::span<const TokenId> insert,
                          std::string_view prologue_text, std::string_view prologue_decoded,
                          std::string_view turn_close_text, std::string_view turn_close_decoded,
                          std::string_view insert_text, std::string_view insert_decoded) noexcept;

} // namespace ninfer::targets::qwen3_6
