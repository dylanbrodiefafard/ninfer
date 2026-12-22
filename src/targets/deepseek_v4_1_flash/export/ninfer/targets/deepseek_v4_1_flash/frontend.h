#pragma once

#include "ninfer/targets/deepseek_v4_1_flash/checkpoint.h"

// The DeepSeek-V4.1-Flash frontend vocabulary of the Engine's ConcurrentExecutor: prepared prompts
// (the native chat encoding, plans/deepseek-v4.1-flash.md Section 2.4), output sessions (reasoning,
// content and DSML tool calls, stops, the reasoning-token budget, constrained output), the
// Frontend that makes them, and generation recovery: a thinking chat's recovery context
// (runtime::GenerationRecoveryContext) and the splice that closes a failed turn and appends the
// retry's feedback in the native format. Text only.

#include "ninfer/types.h"
#include "runtime/contract/content_close.h"
#include "runtime/contract/generation_recovery.h"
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

// The most prompt positions from a chat's turn frontier on (PreparedPrompt::turn_frontier). Below
// one 128-token decoder window, so the Program appends them as a full forward.
inline constexpr std::size_t kMaxTurnTail = 127;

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
    // The positions a later prompt of the same conversation shares with this one even when it
    // drops the reply or never saw one, where the Engine takes the lane's turn checkpoint. For a
    // chat that ends with a generation header this is the end of the last message, before the
    // header, less the trailing punctuation or whitespace that would tokenize differently with
    // another message behind it (both messages render as one user turn, "\n\n" apart). At most
    // kMaxTurnTail positions follow it. Every other prompt gives its last position. 0 for an
    // empty prompt or one of a single token.
    [[nodiscard]] std::uint32_t turn_frontier() const noexcept;
    [[nodiscard]] double prepare_seconds() const noexcept;
    // The generation-recovery context of a text-only thinking chat (prepare) or of a splice of
    // one; nullptr otherwise.
    [[nodiscard]] std::shared_ptr<const runtime::GenerationRecoveryContext>
    generation_recovery_context() const noexcept;
    // Whether the prompt is a generation-recovery splice (Frontend::splice_recovery_prompt).
    [[nodiscard]] bool recovery_splice() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept;
    std::unique_ptr<PreparedPromptData> data_;

    friend class Frontend;
};

// filter_reasoning_replay's result. The dedicated reasoning close leaves no reasoning replay to
// repair, so the output passes through unchanged.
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
 * (model_stop_tokens_allowed false); at the reasoning budget, the next token is the close.
 * In parsed content, the same token is a hidden turn terminator wherever EOS is grammatically
 * eligible. It is suppressed if model defaults are disabled and the caller did not list the
 * close as a stop. A request with declared tools or an output constraint has a token grammar that
 * masks every sampled token; its committed matcher advances with commit_preview only.
 *
 * One content close per request is hidden instead when the request opened with thinking off, a tool
 * can be called and no call was made: the turn goes on, and withholds_content holds until a call
 * completes, which releases the text after the close, or the turn ends in any other way, a second
 * close comes, or 256 text tokens pass without a tool block. Those endings publish exactly what
 * ending at the hidden close would have, and finish as StopToken with StopTokenKind::ContentClose
 * (a cancellation stays Cancelled). The caller withholds the commits between, which this session
 * returns as usual.
 *
 * Under ReasoningLimitAction::Retry the token that uses up the budget ends its round (finish None)
 * with reasoning_limit_retry_required set, once per request: the executor retries without
 * reasoning instead of forcing the close. A retry's session continues its source's budget ledger.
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
    // (OutputLimit or ContextCapacity) finishes the round that exhausts the budget. On
    // invalid_tool_output the caller settles the licensed prefix, discards the preview, and
    // fails the request without publishing it.
    // std::invalid_argument for invalid arguments, std::logic_error on a terminal session or a
    // pending preview, std::out_of_range for a token outside the vocabulary.
    [[nodiscard]] runtime::OutputDecision preview(std::span<const TokenId> tokens,
                                                  std::uint32_t budget_remaining,
                                                  FinishReason limit_reason);
    // Finishes the session for `reason` (OutputLimit, ContextCapacity or Cancelled), publishing
    // held-back text but not an unfinished tool block.
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    // Takes the pending failure or truncation diagnostic before resolving the preview.
    [[nodiscard]] std::unique_ptr<ToolGrammarDiagnostic> take_tool_grammar_diagnostic() noexcept;
    // The channel each token of the pending preview publishes to (nullopt for framing: the
    // reasoning close, DSML block markup and arguments, stop tokens whose text is not published,
    // and an EOS that is not a stop token outside raw output and reasoning, which has no text and
    // does not end the turn).
    [[nodiscard]] std::span<const std::optional<OutputChannel>>
    preview_token_channels() const noexcept;
    // Enable attribution of retained output to sampled IDs before the first preview.
    void enable_publication_accounting() noexcept;
    [[nodiscard]] runtime::PublishedOutput commit_preview() noexcept;
    [[nodiscard]] ReasoningReplayPublication
    filter_reasoning_replay(runtime::PublishedOutput output, FinishReason reason,
                            bool caller_terminated);
    void discard_preview() noexcept;
    // Committed reasoning-body tokens (the close excluded).
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept;
    [[nodiscard]] bool in_reasoning() const noexcept;
    [[nodiscard]] ReasoningLimitStats reasoning_limit_stats() const noexcept;

    // A non-terminal session whose budget-reaching token requested a clean retry (Retry only).
    [[nodiscard]] bool reasoning_limit_retry_required() const noexcept;

    // The reasoning close while the budget forces it as the next committed token (Close only).
    [[nodiscard]] std::optional<TokenId> reasoning_limit_forced_close_token() const noexcept;

    // Arms a native DSML opener from committed free text if the tool grammar admits it.
    // Must run between previews; false leaves the session unchanged.
    [[nodiscard]] bool arm_content_loop_tool_call(std::uint32_t remaining_tokens);
    // Committed non-whitespace content or a published tool call.
    [[nodiscard]] bool has_answer_content() const noexcept;
    // During a preview: the round ended in free content text (not reasoning, not a DSML block).
    [[nodiscard]] bool preview_free_text_content() const noexcept;
    // During a preview: the request opened without reasoning, a tool grammar is active and no call
    // has been produced, even in this round. A replacement attempt keeps the request's mode.
    [[nodiscard]] bool preview_content_loop_tools_enabled() const noexcept;
    // During a preview: the round ended inside an open DSML block.
    [[nodiscard]] bool preview_in_tool_block() const noexcept;
    [[nodiscard]] bool model_stop_tokens_allowed() const noexcept;
    [[nodiscard]] std::optional<TokenId> suppressed_reasoning_end_token() const noexcept;
    // What the last committed round did to a content close, once.
    [[nodiscard]] std::optional<runtime::ContentCloseUpdate> take_content_close_update() noexcept;
    // Whether the committed text after a hidden close still waits for a tool call.
    [[nodiscard]] bool withholds_content() const noexcept;
    // Whether the cycle exit may exclude `token` as the next reasoning token: in reasoning (not
    // raw), any vocabulary token except the dedicated reasoning close and the model's and caller's
    // stop tokens, so the exclusion never blocks leaving reasoning or ending the turn.
    [[nodiscard]] bool reasoning_cycle_exclusion_allowed(TokenId token) const noexcept;

    [[nodiscard]] bool has_token_grammar() const noexcept;

    // Whether the next sampled token of a non-terminal session is restricted by
    // fill_token_masks: under a token grammar, at the reasoning budget, or before visible
    // answer text when the dedicated close can act as a content stop.
    [[nodiscard]] bool has_token_masks() const noexcept;
    /**
     * Eligibility bitsets (bit v % 32 of word v / 32, ceil(129280 / 32) words per node) of a
     * hypothesis tree over the committed state, node-major into `words`. Node zero is the
     * committed root (its token and parent are ignored); every other node consumes tokens[i]
     * after its parent parents[i] < i, and its row is the eligibility of the token after it. The
     * grammar's mask is intersected with the session's policy along each path: a node at the
     * reasoning budget admits only the close. In content, the close requires visible non-whitespace
     * answer text and EOS eligibility. Rows the grammar cannot reach cannot commit. The
     * walk advances and restores the committed grammar matcher, so it must not overlap a preview,
     * commit or another fill of this session. Throws std::logic_error unless has_token_masks() or
     * while a preview is pending, std::invalid_argument for a malformed shape, and
     * RequestError(InvalidOutputConstraint) when the budget's close conflicts with the grammar.
     */
    void fill_token_masks(std::span<const TokenId> tokens, std::span<const std::int32_t> parents,
                          std::span<std::uint32_t> words) const;
    [[nodiscard]] std::span<const ToolCall> tool_calls() const noexcept;
    // The prompt's recovery context (a text-only thinking chat prompted by Frontend::prepare, or a
    // splice of one); nullptr otherwise.
    [[nodiscard]] std::shared_ptr<const runtime::GenerationRecoveryContext>
    generation_recovery_context() const noexcept;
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
    using PreparedPrompt  = deepseek_v4_1_flash::PreparedPrompt;
    using OutputSession   = deepseek_v4_1_flash::OutputSession;
    using RecoveryContext = runtime::GenerationRecoveryContext;
    using RecoveryNotice  = runtime::GenerationRecoveryNotice;

    static constexpr bool supports_generation_recovery = true;

    // The sampling of a retry the executor runs without reasoning outside the reasoning limit,
    // which only a reasoning replay causes. The dedicated close leaves this identity no replay, so
    // the original sampling stands.
    [[nodiscard]] static ResolvedSamplingParameters
    replay_recovery_sampling(ResolvedSamplingParameters original) noexcept {
        return original;
    }

    // Names of complete DSML invokes in text a request without declared tools produced
    // (diagnostic: such text publishes as content), each at most max_name_length bytes.
    [[nodiscard]] static std::vector<std::string>
    unconstrained_tool_call_names(std::string_view text, std::size_t max_name_length);

    // The artifact's frontend/bpe_vocabulary.json; std::invalid_argument when it is not this
    // identity's vocabulary.
    Frontend(std::string_view bpe_vocabulary_json, Checkpoint checkpoint);

    /**
     * Renders and tokenizes a chat (render_chat_prompt, client text as literal spans): thinking
     * follows enable_thinking with the budget of reasoning_effort (low and medium 50, high 75,
     * xhigh 75, max 100, default 50), preserve_thinking keeps earlier turns' reasoning, tool_jsons
     * are the declared tools, whose DSML calls a tool grammar constrains, and an output
     * constraint's schema is rendered as the response format (a JSON-object constraint as {"type":
     * "object"}, an EBNF grammar not at all) and constrains the answer after reasoning. Throws
     * std::invalid_argument for media parts, add_generation_prompt false,
     * RequestError(InvalidToolSchema) for a malformed or unsupported tool declaration and
     * RequestError(InvalidOutputConstraint) for an unsupported constraint or one combined with
     * tools.
     */
    [[nodiscard]] PreparedPrompt prepare(PromptInput input) const;
    /**
     * A generation-recovery retry prompt: `prefix` (the failed attempt's prompt, ending with its
     * open generation header), the failed turn closed with empty reasoning and content, the
     * feedback `insert` (GenerationRecoveryContext::recovery_insert: a system notice, or the
     * rejected call batch as the closed turn's DSML calls with one tool result each) and a
     * generation header that opens reasoning when `enable_thinking`
     * (chat_encoding.h render_recovery_suffix). The result equals prepare() of the conversation
     * with those turns added: without declared tools and preserve_thinking, where the encoder
     * drops the failed turn's reasoning, the prefix's reasoning-opening header token becomes the
     * closed one instead of being followed by the reasoning close. The exception is such a
     * conversation ending with tool results, whose native render would also drop reasoning inside
     * the resident prefix: it keeps the reasoning-kept splice. The prompt carries `recovery` and
     * is a recovery_splice(). Rejected tool batches instead re-render the edited chat with
     * `prior_feedback` holding closed turns from accepted retries. TextOnly keeps those native
     * messages and declarations but replaces the output grammar with free text excluding DSML;
     * it requires a non-thinking generation header. Returns nullopt if the required framing or
     * insert cannot be rendered.
     */
    [[nodiscard]] std::optional<PreparedPrompt>
    splice_recovery_prompt(std::vector<TokenId> prefix, const PromptInput& source,
                           std::span<const ChatMessage> insert,
                           std::shared_ptr<const RecoveryContext> recovery, bool enable_thinking,
                           std::span<const ChatMessage> prior_feedback = {},
                           runtime::RecoveryOutputMode mode = runtime::RecoveryOutputMode::Native,
                           runtime::ToolCycleMask edits     = {}) const;

    // An attempt resumed after its first `kept` generated tokens.
    struct Continuation {
        PreparedPrompt prompt;
        OutputSession session;
        // All reasoning text the kept tokens publish.
        std::string reasoning;
    };

    /**
     * Resumes `source`'s attempt as if it had generated only `kept` so far: the prompt is `prompt`
     * (the attempt's own, ending in its generation header) followed by those tokens, and the
     * session has their exact parser, stop, grammar and reasoning-budget state. The limit's
     * interventions stay, and the dropped reasoning counts as prior work instead of against the
     * budget. `close_reasoning` appends the reasoning close, which `kept` must not contain. The
     * prompt is a recovery_splice(). Returns nullopt when the kept tokens end the turn, which only
     * a caller stop on the appended close can cause.
     */
    [[nodiscard]] std::optional<Continuation> continue_generation(std::vector<TokenId> prompt,
                                                                  std::vector<TokenId> kept,
                                                                  const OutputSession& source,
                                                                  bool close_reasoning) const;
    // An upper bound of the prompt tokens of `prompt` after `maximum_attempts` splices with the
    // context's feedback variants (the generated tokens a splice drops are not counted).
    // std::invalid_argument for more attempts than the context allows or a prompt without an open
    // generation header.
    [[nodiscard]] std::uint32_t recovery_prompt_token_bound(
        const PreparedPrompt& prompt, const RecoveryContext& context,
        std::uint32_t maximum_attempts = RecoveryContext::maximum_attempts) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input) const;
    // A token prompt; it opens reasoning when its last token is the think-open token. No tools.
    // std::invalid_argument for an empty prompt or a token outside the vocabulary.
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids) const;
    [[nodiscard]] PromptCapabilities prompt_capabilities() const noexcept;

    // Qualification only: sessions made later take the content close as the token after the first
    // sentence of their answer text (a token ending in '.', '!' or '?') if the output may end there
    // and no close was hidden, so that a run reaches the rules for it on any prompt.
    void force_content_close() noexcept { force_content_close_ = true; }

    // `recovery_source`: the failed attempt's session. A replacement retains its reasoning-limit
    // intervention provenance and starts with a fresh allowance. A limit retry runs
    // without reasoning. The generation-recovery flag has no session policy in this identity (it
    // has no reasoning replay). std::invalid_argument for a thinking budget without a thinking
    // prompt or a source, and for raw output of a constrained prompt.
    [[nodiscard]] OutputSession make_output_session(
        const PreparedPrompt& prompt, const StopPolicy& caller_stop,
        const OutputOptions& output = {}, bool generation_recovery = false,
        const OutputSession* recovery_source = nullptr,
        runtime::ReasoningLimitAction action = runtime::ReasoningLimitAction::Close) const;
    // The model's stops: EOS.
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    // The exact bytes of one token; std::out_of_range outside the vocabulary.
    [[nodiscard]] std::string_view token_bytes(TokenId token) const;

    // Borrowed tokenizer table: nonzero for tokens containing only ASCII digits.
    [[nodiscard]] std::span<const std::uint8_t> digit_tokens() const noexcept {
        return digit_tokens_;
    }

private:
    Checkpoint checkpoint_;
    std::shared_ptr<const frontend_internal::Tokenizer> tokenizer_;
    // Shared by copies; compilation is serialized inside it.
    std::shared_ptr<frontend_internal::TokenGrammarCompiler> grammar_;
    std::vector<std::uint8_t> digit_tokens_;
    StopPolicy default_stop_;
    bool force_content_close_ = false;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
