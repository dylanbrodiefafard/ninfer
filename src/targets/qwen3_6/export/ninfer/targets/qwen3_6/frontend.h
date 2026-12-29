#pragma once

#include "ninfer/types.h"
#include "runtime/contract/types.h"
#include <ninfer/targets/qwen3_6/generation_recovery.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::qwen3_6 {

inline constexpr std::size_t kTokenDomain = 248077;

struct FrontendResources;
struct MistralFrontendResources;
struct PreparedPromptData;
class Frontend;
class FrontendTestAccess;
class PreparedPromptAccess;
class EncodedHistoryPrepare;
class GenerationRecoveryContext;

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();
    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] PromptSummary summary() const;
    [[nodiscard]] double prepare_seconds() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept;
    std::unique_ptr<PreparedPromptData> data_;

    friend class Frontend;
    friend class FrontendTestAccess;
    friend class PreparedPromptAccess;
    friend class EncodedHistoryPrepare;
};

class PublishedOutput {
public:
    using iterator       = std::array<OutputDelta, 2>::iterator;
    using const_iterator = std::array<OutputDelta, 2>::const_iterator;

    PublishedOutput()                                  = default;
    PublishedOutput(const PublishedOutput&)            = default;
    PublishedOutput& operator=(const PublishedOutput&) = default;
    PublishedOutput(PublishedOutput&& other) noexcept;
    PublishedOutput& operator=(PublishedOutput&& other) noexcept;

    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    [[nodiscard]] iterator begin() noexcept { return values_.begin(); }

    [[nodiscard]] const_iterator begin() const noexcept { return values_.begin(); }

    [[nodiscard]] iterator end() noexcept { return values_.begin() + size_; }

    [[nodiscard]] const_iterator end() const noexcept { return values_.begin() + size_; }

    [[nodiscard]] OutputDelta& back() noexcept { return values_[size_ - 1]; }

    [[nodiscard]] const OutputDelta& back() const noexcept { return values_[size_ - 1]; }

    void clear() noexcept;
    void push_back(OutputDelta value);

private:
    std::array<OutputDelta, 2> values_{};
    std::size_t size_ = 0;
};

struct ReasoningReplayPublication {
    PublishedOutput output;
    std::uint32_t discarded_content_tokens = 0;
    std::uint32_t framing_repairs          = 0;
    bool retry_required                    = false;
};

class OutputSession {
public:
    OutputSession() noexcept;
    ~OutputSession();
    OutputSession(OutputSession&&) noexcept;
    OutputSession& operator=(OutputSession&&) noexcept;

    OutputSession(const OutputSession&)            = delete;
    OutputSession& operator=(const OutputSession&) = delete;

    [[nodiscard]] runtime::OutputDecision preview(std::span<const TokenId> tokens,
                                                  std::uint32_t budget_remaining,
                                                  FinishReason limit_reason);
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    // The channel each token accepted by the pending preview publishes its text to, in token
    // order; nullopt for a token that publishes to neither channel (a reasoning marker, tool-call
    // markup when tool output is enabled, a stop token whose text is not published, a special
    // token decoded without its text, or whitespace stripped after reasoning).
    // The attribution is per token: text a token contributed may still be held back or later
    // trimmed by a stop string. Valid from preview() until commit_preview() or discard_preview().
    [[nodiscard]] std::span<const std::optional<OutputChannel>>
    preview_token_channels() const noexcept;
    [[nodiscard]] PublishedOutput commit_preview() noexcept;
    // Once per committed round, after attaching logprobs. Holds only an exact initial
    // answer replay; caller stops/cancellation flush it. Generated tokens stay committed.
    [[nodiscard]] ReasoningReplayPublication
    filter_reasoning_replay(PublishedOutput output, FinishReason reason, bool caller_terminated);
    void discard_preview() noexcept;
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept;
    [[nodiscard]] bool in_reasoning() const noexcept;
    [[nodiscard]] ReasoningLimitStats reasoning_limit_stats() const noexcept;
    [[nodiscard]] bool reasoning_limit_retry_required() const noexcept;
    // The next committed target token is a policy control, not model confidence.
    [[nodiscard]] std::optional<TokenId> reasoning_limit_forced_close_token() const noexcept;
    // Committed non-whitespace prose, excluding terminal framing and selected tools.
    [[nodiscard]] bool has_answer_content() const noexcept;
    // Valid during preview. False for raw/schema-constrained output or once
    // native tool publication has selected a tool, including literal markup in arguments.
    [[nodiscard]] bool preview_free_text_content() const noexcept;
    // Valid during preview: the round ended inside a Mistral tool call.
    [[nodiscard]] bool preview_in_tool_block() const noexcept;
    [[nodiscard]] bool model_stop_tokens_allowed() const noexcept;
    // Chat sessions without a grammar exclude the dedicated close token after reasoning.
    // Grammar sessions enforce framing in their matcher and retain literal argument values.
    // Raw output and literal bytes encoded with ordinary tokens are unaffected.
    [[nodiscard]] std::optional<TokenId> suppressed_reasoning_end_token() const noexcept;
    [[nodiscard]] bool reasoning_cycle_exclusion_allowed(TokenId token) const;
    [[nodiscard]] bool has_token_grammar() const noexcept;
    [[nodiscard]] bool has_token_masks() const noexcept;
    [[nodiscard]] std::span<const ToolCall> tool_calls() const noexcept;
    [[nodiscard]] std::shared_ptr<const GenerationRecoveryContext>
    generation_recovery_context() const noexcept;
    [[nodiscard]] bool terminal() const noexcept;
    // Masks from the committed grammar, node-major. Node zero is the committed
    // root; other nodes consume their token from an earlier parent. The walk
    // advances and restores the committed matcher, so it must not overlap a
    // preview, commit or another fill of this session.
    void fill_token_masks(std::span<const TokenId> tokens, std::span<const std::int32_t> parents,
                          std::span<std::uint32_t> words) const;

private:
    class Impl;
    explicit OutputSession(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Frontend;
};

class Frontend {
public:
    Frontend(const Frontend&);
    Frontend& operator=(const Frontend&);
    Frontend(Frontend&&) noexcept;
    Frontend& operator=(Frontend&&) noexcept;
    ~Frontend();

    [[nodiscard]] PreparedPrompt prepare(PromptInput input) const;
    // Resident prompt prefix plus its matching turn close, the insert fragment, and
    // the selected native generation prologue. Empty if the suffix cannot round-trip.
    [[nodiscard]] std::optional<PreparedPrompt> splice_recovery_prompt(
        std::vector<TokenId> prefix, const PromptInput& source, std::span<const ChatMessage> insert,
        std::shared_ptr<const GenerationRecoveryContext> recovery, bool enable_thinking) const;
    // Absolute original prompt plus native suffix growth only. Generated IDs
    // consume the existing output allowance and must not be charged twice.
    [[nodiscard]] std::uint32_t recovery_prompt_token_bound(
        const PreparedPrompt& prompt, const GenerationRecoveryContext& context,
        std::uint32_t maximum_attempts = GenerationRecoveryContext::maximum_attempts) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;
    [[nodiscard]] PromptCapabilities prompt_capabilities() const noexcept;
    [[nodiscard]] OutputSession make_output_session(
        const PreparedPrompt& prompt, const StopPolicy& caller_stop,
        const OutputOptions& output = {}, bool generation_recovery = false,
        const OutputSession* recovery_source = nullptr,
        runtime::ReasoningLimitAction action = runtime::ReasoningLimitAction::Close) const;

    // An attempt resumed after a prefix of its generated tokens.
    struct Continuation {
        PreparedPrompt prompt;
        OutputSession session;
        // The kept tokens at the end of `prompt`, an appended reasoning close included.
        std::vector<TokenId> kept;
        // All reasoning text the kept tokens publish.
        std::string reasoning;
    };

    // Whether continue_generation() is available: the Mistral dialect, whose generation has no
    // clean retry (splice_recovery_prompt).
    [[nodiscard]] bool can_continue_generation() const noexcept;
    // Whether the text of a repeating token unit is a table of numbers, a dump or a ruler rather
    // than words: it holds a digit or no letter at all, or all its words are hex-letter groups of
    // even length that are either all uppercase (`CDCD`) or single bytes (`ff`).
    [[nodiscard]] bool is_data_unit(std::span<const TokenId> unit) const;
    /**
     * Resumes `source`'s attempt as if it had generated only `kept`: the prompt is `prompt` (the
     * attempt's own, before its first generated token) followed by those tokens, and the session
     * has their exact parser, stop and grammar state. The checkpoint stays at the end of `prompt`,
     * where the attempt's turn captured it. The reasoning limit keeps `source`'s count, so dropped
     * reasoning stays charged. `close_reasoning` appends the reasoning close; `kept` must then end
     * inside reasoning, and the turn cannot end before some content or a call follows.
     * `caller_stop`, `output`, `generation_recovery` and `action` are the ones `source` was made
     * with. Returns nullopt when the kept tokens end the turn, which only a caller stop on the
     * appended close can cause.
     */
    [[nodiscard]] std::optional<Continuation>
    continue_generation(std::vector<TokenId> prompt, std::vector<TokenId> kept,
                        const OutputSession& source, bool close_reasoning,
                        const StopPolicy& caller_stop, const OutputOptions& output,
                        bool generation_recovery, runtime::ReasoningLimitAction action) const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    // The exact bytes of one vocabulary token, special tokens included; valid while a copy of
    // this Frontend lives. Throws std::out_of_range for an id outside the vocabulary.
    [[nodiscard]] std::string_view token_bytes(TokenId token) const;
    // Whether the vocabulary defines exactly the ids [0, tokens): the check a target makes
    // against its vocabulary head and sampling domain before it serves this Frontend.
    [[nodiscard]] bool has_exact_token_domain(std::size_t tokens) const noexcept;

private:
    class Impl;
    explicit Frontend(std::shared_ptr<const Impl> impl) noexcept;
    std::shared_ptr<const Impl> impl_;

    friend class FrontendTestAccess;
    friend class EncodedHistoryPrepare;
    friend Frontend make_frontend(const FrontendResources& resources, bool vision_enabled);
    friend Frontend make_frontend(const MistralFrontendResources& resources);
};

[[nodiscard]] Frontend make_frontend(const FrontendResources& resources, bool vision_enabled);
// The Mistral v15 dialect: Tekken tokenizer, v15 instruct format, and `[THINK]` reasoning and
// `[TOOL_CALLS]`/`[ARGS]` call framing by token ID. Text only; its output constraints are JSON
// responses. Its generation recovery resumes an attempt before a loop (continue_generation)
// instead of retrying it: a v15 generation follows a user message or a tool result, so no engine
// notice can stand between an abandoned attempt and its retry.
[[nodiscard]] Frontend make_frontend(const MistralFrontendResources& resources);

// Diagnostic only for requests without declared tools. Recognizes complete
// envelopes but never produces executable calls or guesses argument types.
[[nodiscard]] std::vector<std::string> unconstrained_tool_call_names(std::string_view text,
                                                                     std::size_t max_name_length);

} // namespace ninfer::targets::qwen3_6
