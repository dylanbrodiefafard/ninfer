#pragma once

// The DeepSeek-V4.1-Flash frontend vocabulary of the Engine's ConcurrentExecutor: prepared prompts
// (the native chat encoding, plans/deepseek-v4.1-flash.md Section 2.4), output sessions (reasoning,
// content and DSML tool calls, stops, the reasoning-token budget, constrained output) and the
// Frontend that makes them. Text only; generation recovery is not part of this identity
// (supports_generation_recovery is false, so the executor never asks for a recovery context).

#include "ninfer/types.h"
#include "runtime/contract/published_output.h"
#include "runtime/contract/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

namespace frontend_internal {
class Tokenizer;
class TokenGrammarCompiler;
} // namespace frontend_internal

inline constexpr std::size_t kFrontendTokenDomain = 129280;

struct PreparedPromptData;
class Frontend;

/** A tokenized prompt and what its output session needs: whether the generation header opens
 *  reasoning, the declared tools whose DSML calls the session publishes, and the request's
 *  compiled response or tool grammar. */
class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();
    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    // std::logic_error for an empty prompt.
    [[nodiscard]] PromptSummary summary() const;
    // The prompt's token ids; empty for an empty prompt. Valid while the prompt is unchanged.
    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept;
    // For a chat that opens with a system turn followed by a user turn: the positions of its
    // rendered system prefix (BOS, the system turn with its reasoning effort, tools and response
    // format), which ends before the first user token. Every conversation that renders the same
    // system turn, tools, thinking mode and effort shares these tokens, so the Engine may keep
    // their state for a later conversation (--kv-ram-system-prompts). nullopt otherwise,
    // including token prompts.
    [[nodiscard]] std::optional<std::uint32_t> system_prompt_frontier() const noexcept;
    [[nodiscard]] double prepare_seconds() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept;
    std::unique_ptr<PreparedPromptData> data_;

    friend class Frontend;
};

// filter_reasoning_replay's result. This identity has no reasoning replay, so the output passes
// through unchanged.
struct ReasoningReplayPublication {
    runtime::PublishedOutput output;
    std::uint32_t discarded_content_tokens = 0;
    std::uint32_t framing_repairs          = 0;
    bool retry_required                    = false;
};

/**
 * The output semantics of one request over its committed tokens (frontend_internal::OutputParser
 * for reasoning, content and DSML tool calls), with the caller's and the model's stops and the
 * optional reasoning-token budget. A round is previewed, then committed or discarded; preview()
 * accepts the prefix of the round up to the first finish or the first token after which the next
 * token's eligible domain changes (a reasoning close becomes forced or a model stop becomes
 * eligible). Calls come from one thread.
 *
 * Eligibility the sampler applies: while in reasoning (not raw), model stops are not eligible
 * (model_stop_tokens_allowed false); after reasoning the dedicated close token is suppressed
 * (suppressed_reasoning_end_token); once the budget's reasoning tokens are used, the next token
 * is the close. A request with declared tools or an output constraint has a token grammar
 * (frontend_internal::TokenGrammarCompiler) that masks every sampled token; its committed matcher
 * advances with commit_preview only.
 */
class OutputSession {
public:
    OutputSession() noexcept;
    ~OutputSession();
    OutputSession(OutputSession&&) noexcept;
    OutputSession& operator=(OutputSession&&) noexcept;

    OutputSession(const OutputSession&)            = delete;
    OutputSession& operator=(const OutputSession&) = delete;

    // `tokens` is a non-empty generated round of at most budget_remaining tokens; limit_reason
    // (OutputLimit or ContextCapacity) finishes the round that exhausts the budget.
    // std::invalid_argument for invalid arguments, std::logic_error on a terminal session or a
    // pending preview, std::out_of_range for a token outside the vocabulary.
    [[nodiscard]] runtime::OutputDecision preview(std::span<const TokenId> tokens,
                                                  std::uint32_t budget_remaining,
                                                  FinishReason limit_reason);
    // Finishes the session for `reason` (OutputLimit, ContextCapacity or Cancelled), publishing
    // held-back text.
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    // The channel each token of the pending preview publishes to (nullopt for framing: the
    // reasoning close, DSML block markup and arguments, stop tokens whose text is not published,
    // and an EOS that is not a stop token outside raw output and reasoning, which has no text and
    // does not end the turn).
    [[nodiscard]] std::span<const std::optional<OutputChannel>>
    preview_token_channels() const noexcept;
    [[nodiscard]] runtime::PublishedOutput commit_preview() noexcept;
    [[nodiscard]] ReasoningReplayPublication
    filter_reasoning_replay(runtime::PublishedOutput output, FinishReason reason,
                            bool caller_terminated);
    void discard_preview() noexcept;
    // Committed reasoning-body tokens (the close excluded).
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept;
    [[nodiscard]] bool in_reasoning() const noexcept;
    [[nodiscard]] ReasoningLimitStats reasoning_limit_stats() const noexcept;

    [[nodiscard]] bool reasoning_limit_retry_required() const noexcept { return false; }

    // The reasoning close while the budget forces it as the next committed token.
    [[nodiscard]] std::optional<TokenId> reasoning_limit_forced_close_token() const noexcept;
    // Committed non-whitespace content or a published tool call.
    [[nodiscard]] bool has_answer_content() const noexcept;
    // During a preview: the round ended in free content text (not reasoning, not a DSML block).
    [[nodiscard]] bool preview_free_text_content() const noexcept;
    [[nodiscard]] bool model_stop_tokens_allowed() const noexcept;
    [[nodiscard]] std::optional<TokenId> suppressed_reasoning_end_token() const noexcept;

    [[nodiscard]] bool has_token_grammar() const noexcept;

    // Whether the next sampled token of a non-terminal session is restricted by
    // fill_token_masks: under a token grammar, and at the reasoning budget.
    [[nodiscard]] bool has_token_masks() const noexcept;
    /**
     * Eligibility bitsets (bit v % 32 of word v / 32, ceil(129280 / 32) words per node) of a
     * hypothesis tree over the committed state, node-major into `words`. Node zero is the
     * committed root (its token and parent are ignored); every other node consumes tokens[i]
     * after its parent parents[i] < i, and its row is the eligibility of the token after it. The
     * grammar's mask is intersected with the session's policy along each path: a node at the
     * reasoning budget admits only the close, and a node after reasoning never the close. A node
     * the grammar cannot reach has an unrestricted row (its parent forbids its acceptance). Reads
     * committed state only, so it may run while no other call is made on the session. Throws
     * std::logic_error unless has_token_masks(), std::invalid_argument for a malformed shape, and
     * RequestError(InvalidOutputConstraint) when the budget's close conflicts with the grammar.
     */
    void fill_token_masks(std::span<const TokenId> tokens, std::span<const std::int32_t> parents,
                          std::span<std::uint32_t> words) const;
    [[nodiscard]] std::span<const ToolCall> tool_calls() const noexcept;
    [[nodiscard]] bool terminal() const noexcept;

private:
    class Impl;
    explicit OutputSession(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Frontend;
};

/**
 * The DeepSeek-V4.1-Flash frontend: the identity's tokenizer, chat encoding and grammar compiler.
 * Copies share the immutable tokenizer and the compiler, and are safe to use from several
 * threads.
 */
class Frontend {
public:
    using PreparedPrompt = deepseek_v4_1_flash::PreparedPrompt;
    using OutputSession  = deepseek_v4_1_flash::OutputSession;

    static constexpr bool supports_generation_recovery = false;

    // Names of complete DSML invokes in text a request without declared tools produced
    // (diagnostic: such text publishes as content), each at most max_name_length bytes.
    [[nodiscard]] static std::vector<std::string>
    unconstrained_tool_call_names(std::string_view text, std::size_t max_name_length);

    // The artifact's frontend/bpe_vocabulary.json; std::invalid_argument when it is not this
    // identity's vocabulary.
    explicit Frontend(std::string_view bpe_vocabulary_json);

    /**
     * Renders and tokenizes a chat (render_chat_prompt, client text as literal spans): thinking
     * follows enable_thinking with the budget of reasoning_effort (low and medium 50, high 75,
     * max 100, default 50), preserve_thinking keeps earlier turns' reasoning, tool_jsons are the
     * declared tools, whose DSML calls a tool grammar constrains, and an output constraint's
     * schema is rendered as the response format (a JSON-object constraint as {"type": "object"},
     * an EBNF grammar not at all) and constrains the answer after reasoning. Throws
     * std::invalid_argument for media parts, add_generation_prompt false, xhigh effort,
     * RequestError(InvalidToolSchema) for a malformed or unsupported tool declaration and
     * RequestError(InvalidOutputConstraint) for an unsupported constraint or one combined with
     * tools.
     */
    [[nodiscard]] PreparedPrompt prepare(PromptInput input) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input) const;
    // A token prompt; it opens reasoning when its last token is the think-open token. No tools.
    // std::invalid_argument for an empty prompt or a token outside the vocabulary.
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids) const;
    [[nodiscard]] PromptCapabilities prompt_capabilities() const noexcept;
    // std::invalid_argument for a thinking budget without a thinking prompt and for raw output
    // of a constrained prompt.
    [[nodiscard]] OutputSession make_output_session(const PreparedPrompt& prompt,
                                                    const StopPolicy& caller_stop,
                                                    const OutputOptions& output = {}) const;
    // The model's stops: EOS.
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    // The exact bytes of one token; std::out_of_range outside the vocabulary.
    [[nodiscard]] std::string_view token_bytes(TokenId token) const;

private:
    std::shared_ptr<const frontend_internal::Tokenizer> tokenizer_;
    // Shared by copies; compilation is serialized inside it.
    std::shared_ptr<frontend_internal::TokenGrammarCompiler> grammar_;
    StopPolicy default_stop_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
