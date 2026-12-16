#pragma once

#include "ninfer/types.h"
#include "runtime/contract/generation_recovery.h"
#include "runtime/contract/published_output.h"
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
struct PreparedPromptData;
class Frontend;
class FrontendTestAccess;
class PreparedPromptAccess;
class EncodedHistoryPrepare;

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();
    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] PromptSummary summary() const;
    // The prompt's token ids; empty for an empty prompt. Valid while the prompt is unchanged.
    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept;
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

struct ReasoningReplayPublication {
    runtime::PublishedOutput output;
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
    // Enable attribution of retained output to sampled IDs before the first preview.
    void enable_publication_accounting() noexcept;
    // Immediately before committing a scored preview, reconcile its ordered reasoning
    // records with marker-only records held from earlier rounds.
    void settle_reasoning_logprobs(std::vector<runtime::PositionedLogprob>& records);
    [[nodiscard]] runtime::PublishedOutput commit_preview() noexcept;
    // Once per committed round, after attaching logprobs. Holds only an exact initial
    // answer replay; caller stops/cancellation flush it. Generated tokens stay committed.
    [[nodiscard]] ReasoningReplayPublication
    filter_reasoning_replay(runtime::PublishedOutput output, FinishReason reason,
                            bool caller_terminated);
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
    [[nodiscard]] bool model_stop_tokens_allowed() const noexcept;
    // Chat sessions without a grammar exclude the dedicated close token after reasoning.
    // Grammar sessions enforce framing in their matcher and retain literal argument values.
    // Raw output and literal bytes encoded with ordinary tokens are unaffected.
    [[nodiscard]] std::optional<TokenId> suppressed_reasoning_end_token() const noexcept;
    [[nodiscard]] bool reasoning_cycle_exclusion_allowed(TokenId token) const;
    [[nodiscard]] bool has_token_grammar() const noexcept;
    [[nodiscard]] bool has_token_masks() const noexcept;
    [[nodiscard]] std::span<const ToolCall> tool_calls() const noexcept;
    [[nodiscard]] std::shared_ptr<const runtime::GenerationRecoveryContext>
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
    template <bool ScoreReasoning>
    [[nodiscard]] runtime::OutputDecision preview_round(std::span<const TokenId> tokens,
                                                        std::uint32_t budget_remaining,
                                                        FinishReason limit_reason);
    std::unique_ptr<Impl> impl_;

    friend class Frontend;
};

// The Qwen3.6 frontend. A ConcurrentExecutor takes its prompt, output-session and generation
// recovery vocabulary from its Instance's Frontend: the member types and static functions below.
class Frontend {
public:
    using PreparedPrompt  = qwen3_6::PreparedPrompt;
    using OutputSession   = qwen3_6::OutputSession;
    using RecoveryContext = runtime::GenerationRecoveryContext;
    using RecoveryNotice  = runtime::GenerationRecoveryNotice;

    static constexpr bool supports_generation_recovery = true;

    // A replacement profile for proved reasoning failure; standard/greedy inputs stay unchanged.
    [[nodiscard]] static ResolvedSamplingParameters
    replay_recovery_sampling(ResolvedSamplingParameters original);
    // Diagnostic only for requests without declared tools. Recognizes complete
    // envelopes but never produces executable calls or guesses argument types.
    [[nodiscard]] static std::vector<std::string>
    unconstrained_tool_call_names(std::string_view text, std::size_t max_name_length);

    Frontend(const Frontend&);
    Frontend& operator=(const Frontend&);
    Frontend(Frontend&&) noexcept;
    Frontend& operator=(Frontend&&) noexcept;
    ~Frontend();

    [[nodiscard]] PreparedPrompt prepare(PromptInput input) const;
    // A notice appends to the resident prompt. A tool-loop retry re-renders the edited chat with
    // `prior_feedback` holding closed turns from accepted retries. TextOnly keeps the native
    // history and declarations but uses a non-thinking header and a grammar excluding tool blocks.
    // Returns nullopt if the required framing or insert cannot round-trip.
    [[nodiscard]] std::optional<PreparedPrompt>
    splice_recovery_prompt(std::vector<TokenId> prefix, const PromptInput& source,
                           std::span<const ChatMessage> insert,
                           std::shared_ptr<const runtime::GenerationRecoveryContext> recovery,
                           bool enable_thinking, std::span<const ChatMessage> prior_feedback = {},
                           runtime::RecoveryOutputMode mode = runtime::RecoveryOutputMode::Native,
                           runtime::ToolCycleMask edits     = {}) const;
    // Bounds both the original and cycle-edited prompt plus native feedback growth.
    // Generated IDs consume the existing output allowance and are not charged twice.
    [[nodiscard]] std::uint32_t
    recovery_prompt_token_bound(const PreparedPrompt& prompt,
                                const runtime::GenerationRecoveryContext& context,
                                std::uint32_t maximum_attempts =
                                    runtime::GenerationRecoveryContext::maximum_attempts) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;
    [[nodiscard]] PromptCapabilities prompt_capabilities() const noexcept;
    // A replacement keeps the source's intervention provenance and charges only
    // `retained_reasoning_tokens`; KV suspension instead keeps the original session.
    [[nodiscard]] OutputSession
    make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                        const OutputOptions& output = {}, bool generation_recovery = false,
                        const OutputSession* recovery_source = nullptr,
                        runtime::ReasoningLimitAction action = runtime::ReasoningLimitAction::Close,
                        std::uint32_t retained_reasoning_tokens = 0) const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    // The exact bytes of one vocabulary token, special tokens included; valid while a copy of
    // this Frontend lives. Throws std::out_of_range for an id outside the vocabulary.
    [[nodiscard]] std::string_view token_bytes(TokenId token) const;
    // Borrowed tokenizer table: nonzero for tokens containing only ASCII digits.
    [[nodiscard]] std::span<const std::uint8_t> digit_tokens() const noexcept;

private:
    class Impl;
    explicit Frontend(std::shared_ptr<const Impl> impl) noexcept;
    std::shared_ptr<const Impl> impl_;

    friend class FrontendTestAccess;
    friend class EncodedHistoryPrepare;
    friend Frontend make_frontend(const FrontendResources& resources, bool vision_enabled);
};

[[nodiscard]] Frontend make_frontend(const FrontendResources& resources, bool vision_enabled);

} // namespace ninfer::targets::qwen3_6
