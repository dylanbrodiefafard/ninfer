#include <ninfer/targets/deepseek_v4_1_flash/frontend.h>

#include "runtime/contract/reasoning_recovery.h"
#include "targets/deepseek_v4_1_flash/impl/frontend/chat_encoding.h"
#include "targets/deepseek_v4_1_flash/impl/frontend/output_parser.h"
#include "targets/deepseek_v4_1_flash/impl/frontend/token_grammar.h"
#include "targets/deepseek_v4_1_flash/impl/frontend/tokenizer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::deepseek_v4_1_flash {

namespace fi = frontend_internal;

struct PreparedPromptData {
    std::vector<TokenId> token_ids;
    double prepare_seconds = 0.0;
    // The generation header opens reasoning (it ends with the think-open token).
    bool starts_in_reasoning = false;
    // The declared tools, whose DSML calls the output session publishes.
    std::vector<std::string> tools;
    // The request's response or tool grammar; nullptr when output is unconstrained.
    std::shared_ptr<const fi::TokenGrammarData> grammar;
    // A thinking chat's generation-recovery context; nullptr for token prompts.
    std::shared_ptr<const runtime::GenerationRecoveryContext> recovery;
    // The prompt is a generation-recovery splice (splice_recovery_prompt).
    bool recovery_splice = false;
    // PreparedPrompt::system_prompt_frontier.
    std::optional<std::uint32_t> system_prompt_frontier;
    // PreparedPrompt::turn_frontier of a chat that ends with a generation header.
    std::optional<std::uint32_t> message_frontier;
};

namespace {

constexpr std::size_t kMaskWords = (kFrontendTokenDomain + 31) / 32;

// The assistant token and the token that opens or closes its reasoning.
constexpr std::size_t kGenerationHeaderTokens = 2;

std::size_t channel_index(OutputChannel channel) noexcept {
    return channel == OutputChannel::Reasoning ? 0 : 1;
}

fi::MessageRole encoder_role(ChatRole role) {
    switch (role) {
    case ChatRole::System:
    case ChatRole::Developer:
        return fi::MessageRole::System;
    case ChatRole::User:
        return fi::MessageRole::User;
    case ChatRole::Assistant:
        return fi::MessageRole::Assistant;
    case ChatRole::Tool:
        return fi::MessageRole::Tool;
    }
    throw std::invalid_argument("DeepSeek frontend: unknown chat role");
}

std::vector<fi::EncoderMessage> encoder_messages(std::vector<ChatMessage> messages,
                                                 Checkpoint checkpoint) {
    std::vector<fi::EncoderMessage> out;
    out.reserve(messages.size());
    constexpr std::string_view image_placeholder = "<｜deepseek_image｜>";
    const auto reject_image_placeholder          = [image_placeholder](std::string_view text) {
        if (text.find(image_placeholder) != std::string_view::npos) {
            throw std::invalid_argument("DeepSeek chat text cannot contain an image placeholder");
        }
    };
    for (ChatMessage& message : messages) {
        if (checkpoint == Checkpoint::V1214) {
            reject_image_placeholder(message.reasoning_content);
        }
        fi::EncoderMessage encoded;
        encoded.role = encoder_role(message.role);
        for (std::size_t i = 0; i < message.parts.size(); ++i) {
            if (message.parts[i].kind != MessagePartKind::Text) {
                throw std::invalid_argument(
                    "deepseek-v4.1-flash/gsq-rco-coder accepts text input only");
            }
            if (checkpoint == Checkpoint::V1214) {
                reject_image_placeholder(message.parts[i].text);
            }
            if (i != 0) { encoded.content += "\n\n"; }
            encoded.content += message.parts[i].text;
        }
        auto& fallback = message.empty_user_blocks_fallback;
        if (checkpoint == Checkpoint::V1214 && message.role == ChatRole::User &&
            message.parts.empty() && fallback.has_value()) {
            reject_image_placeholder(*fallback);
            encoded.content           = std::move(*fallback);
            encoded.empty_user_blocks = true;
        }
        encoded.reasoning_content = std::move(message.reasoning_content);
        encoded.tool_calls        = std::move(message.tool_calls);
        encoded.tool_call_id      = std::move(message.tool_call_id);
        out.push_back(std::move(encoded));
    }
    return out;
}

std::uint32_t effort_budget(const std::optional<ReasoningEffort>& effort) {
    if (!effort) { return fi::kDefaultReasoningBudget; }
    switch (*effort) {
    case ReasoningEffort::Low:
        return fi::reasoning_budget(fi::ReasoningEffortLevel::Low);
    case ReasoningEffort::Medium:
        return fi::reasoning_budget(fi::ReasoningEffortLevel::Medium);
    // The client alias selects high; the model's maximum requires an explicit max.
    case ReasoningEffort::XHigh:
    case ReasoningEffort::High:
        return fi::reasoning_budget(fi::ReasoningEffortLevel::High);
    case ReasoningEffort::Max:
        return fi::reasoning_budget(fi::ReasoningEffortLevel::Max);
    }
    throw std::invalid_argument("DeepSeek frontend: unknown reasoning effort");
}

std::uint32_t checked_token_count(std::size_t count) {
    if (count == 0) { throw std::invalid_argument("DeepSeek frontend: empty prompt"); }
    if (count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("DeepSeek frontend: prompt exceeds the token count range");
    }
    return static_cast<std::uint32_t>(count);
}

// The schema `encoding.py` renders as the system message's response format: a JSON-schema
// constraint's schema and a JSON-object constraint's {"type": "object"}. An EBNF grammar is not a
// schema the model reads, so it constrains decoding without a prompt rendering.
std::optional<std::string> response_format(const std::optional<OutputConstraint>& constraint) {
    if (!constraint) { return std::nullopt; }
    switch (constraint->kind) {
    case OutputConstraintKind::JsonSchema:
        return constraint->source;
    case OutputConstraintKind::JsonObject:
        return std::string(R"({"type": "object"})");
    case OutputConstraintKind::Grammar:
        return std::nullopt;
    }
    throw std::invalid_argument("DeepSeek frontend: unknown output constraint kind");
}

// A system prefix exists only when the initial system turn (possibly inserted for tools or
// a response format) is followed immediately by a user turn. The renderer merges adjacent user
// and tool messages into one user turn; neither kind can hide an intervening non-user turn.
bool has_system_prefix(const PromptInput& input) noexcept {
    if (input.messages.empty()) { return false; }
    const ChatRole first       = input.messages.front().role;
    const bool explicit_system = first == ChatRole::System || first == ChatRole::Developer;
    const bool system_extras =
        !input.options.tool_jsons.empty() ||
        (input.options.output_constraint &&
         input.options.output_constraint->kind != OutputConstraintKind::Grammar);
    const std::size_t user_index = explicit_system ? 1 : 0;
    if ((!explicit_system && !system_extras) || input.messages.size() <= user_index) {
        return false;
    }
    const ChatRole user = input.messages[user_index].role;
    return user == ChatRole::User || user == ChatRole::Tool;
}

std::optional<std::uint32_t> system_prefix_frontier(std::span<const TokenId> tokens,
                                                    bool has_prefix) {
    if (!has_prefix) { return std::nullopt; }
    // Client text never encodes as an added token, so the first user token is the framing.
    const auto user = std::ranges::find(tokens, fi::kUserToken);
    if (user == tokens.end()) {
        throw std::logic_error("DeepSeek frontend: a system prefix without its user turn");
    }
    return static_cast<std::uint32_t>(user - tokens.begin());
}

// Whether `prompt` ends with a generation header, and whether that header opened reasoning.
std::optional<bool> open_generation_header(std::span<const TokenId> prompt) noexcept {
    if (prompt.size() < kGenerationHeaderTokens ||
        prompt[prompt.size() - kGenerationHeaderTokens] != fi::kAssistantToken) {
        return std::nullopt;
    }
    if (prompt.back() == fi::kThinkOpenToken) { return true; }
    if (prompt.back() == fi::kThinkCloseToken) { return false; }
    return std::nullopt;
}

// PreparedPrompt::turn_frontier of a rendered chat, or nullopt without a generation header.
std::optional<std::uint32_t> message_frontier(const fi::Tokenizer& tokenizer,
                                              std::span<const TokenId> prompt) {
    if (!open_generation_header(prompt)) { return std::nullopt; }
    const auto message = prompt.first(prompt.size() - kGenerationHeaderTokens);
    const auto tail =
        message.last(std::min<std::size_t>(message.size(), kMaxTurnTail - kGenerationHeaderTokens));
    // A longer last word leaves the message's own end, which still serves the same prompt again.
    const std::size_t kept = tokenizer.tokens_before_line_break(tail).value_or(tail.size());
    return static_cast<std::uint32_t>(message.size() - tail.size() + kept);
}

// Renders and tokenizes a chat input; returns the ids and the data an output session needs.
PreparedPromptData encode_chat(const fi::Tokenizer& tokenizer, PromptInput input,
                               Checkpoint checkpoint) {
    if (!input.options.add_generation_prompt) {
        if (input.options.output_constraint) {
            throw RequestError(RequestErrorKind::InvalidOutputConstraint,
                               "output constraints require a generation prompt");
        }
        throw std::invalid_argument(
            "deepseek-v4.1-flash/gsq-rco-coder requires add_generation_prompt");
    }
    if (input.options.output_constraint && !input.options.tool_jsons.empty()) {
        throw RequestError(RequestErrorKind::InvalidOutputConstraint,
                           "output constraints cannot be combined with tools");
    }
    if (input.options.reasoning_effort && !input.options.enable_thinking) {
        throw std::invalid_argument("reasoning_effort requires thinking");
    }
    fi::ChatEncodingOptions options;
    options.checkpoint = checkpoint;
    options.thinking_mode =
        input.options.enable_thinking ? fi::ThinkingMode::Thinking : fi::ThinkingMode::Chat;
    options.reasoning_budget = effort_budget(input.options.reasoning_effort);
    options.drop_thinking    = !input.options.preserve_thinking;
    options.tools            = input.options.tool_jsons;
    options.response_format  = response_format(input.options.output_constraint);
    const bool system_prefix = has_system_prefix(input);
    const std::vector<fi::EncoderMessage> messages =
        encoder_messages(std::move(input.messages), checkpoint);
    fi::RenderedPrompt rendered = [&] {
        try {
            return fi::render_chat_prompt(messages, options);
        } catch (const std::invalid_argument& error) {
            if (options.response_format) {
                throw RequestError(RequestErrorKind::InvalidOutputConstraint, error.what());
            }
            if (options.tools.empty()) { throw; }
            throw RequestError(RequestErrorKind::InvalidToolSchema, error.what());
        }
    }();
    PreparedPromptData data;
    data.token_ids = tokenizer.encode(rendered.text, rendered.literal_spans);
    data.starts_in_reasoning =
        !data.token_ids.empty() && data.token_ids.back() == fi::kThinkOpenToken;
    data.tools                  = std::move(options.tools);
    data.system_prompt_frontier = system_prefix_frontier(data.token_ids, system_prefix);
    data.message_frontier       = message_frontier(tokenizer, data.token_ids);
    return data;
}

// The longest suffix of `text` that is a proper prefix of `stop`.
std::size_t held_suffix(std::string_view text, std::string_view stop) {
    for (std::size_t size = std::min(text.size(), stop.size() - 1); size != 0; --size) {
        if (stop.starts_with(text.substr(text.size() - size))) { return size; }
    }
    return 0;
}

// The tokens of a recovery suffix (fi::render_recovery_suffix) for the feedback `insert`: a
// leading assistant message holds the rejected call batch the closed turn carries, the rest are
// the following turns. std::invalid_argument for an insert of another shape.
std::vector<TokenId> recovery_suffix_tokens(const fi::Tokenizer& tokenizer, bool reasoning_open,
                                            std::span<const ChatMessage> insert, bool thinking,
                                            Checkpoint checkpoint) {
    std::span<const ToolCall> closing_calls;
    if (!insert.empty() && insert.front().role == ChatRole::Assistant) {
        const ChatMessage& closed = insert.front();
        if (closed.tool_calls.empty() || !closed.parts.empty() ||
            !closed.reasoning_content.empty()) {
            throw std::invalid_argument("a recovery insert's assistant turn holds only calls");
        }
        closing_calls = closed.tool_calls;
        insert        = insert.subspan(1);
    }
    const std::vector<fi::EncoderMessage> following =
        encoder_messages(std::vector<ChatMessage>(insert.begin(), insert.end()), checkpoint);
    const fi::RenderedPrompt suffix = fi::render_recovery_suffix(
        reasoning_open, closing_calls, following,
        thinking ? fi::ThinkingMode::Thinking : fi::ThinkingMode::Chat, checkpoint);
    return tokenizer.encode(suffix.text, suffix.literal_spans);
}

} // namespace

PreparedPrompt::PreparedPrompt() noexcept                            = default;
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept
    : data_(std::move(data)) {}

PromptSummary PreparedPrompt::summary() const {
    if (data_ == nullptr) { throw std::logic_error("prepared prompt is empty"); }
    return PromptSummary{.prompt_tokens = static_cast<std::uint32_t>(data_->token_ids.size()),
                         .has_media     = false};
}

std::span<const TokenId> PreparedPrompt::token_ids() const noexcept {
    if (data_ == nullptr) { return {}; }
    return data_->token_ids;
}

std::optional<std::uint32_t> PreparedPrompt::system_prompt_frontier() const noexcept {
    return data_ == nullptr ? std::nullopt : data_->system_prompt_frontier;
}

std::uint32_t PreparedPrompt::turn_frontier() const noexcept {
    if (data_ == nullptr || data_->token_ids.empty()) { return 0; }
    return data_->message_frontier.value_or(
        static_cast<std::uint32_t>(data_->token_ids.size() - 1));
}

double PreparedPrompt::prepare_seconds() const noexcept {
    return data_ == nullptr ? 0.0 : data_->prepare_seconds;
}

std::shared_ptr<const runtime::GenerationRecoveryContext>
PreparedPrompt::generation_recovery_context() const noexcept {
    return data_ == nullptr ? nullptr : data_->recovery;
}

bool PreparedPrompt::recovery_splice() const noexcept {
    return data_ != nullptr && data_->recovery_splice;
}

PreparedPrompt::operator bool() const noexcept { return data_ != nullptr; }

class OutputSession::Impl {
public:
    // Everything a preview advances; the committed copy is replaced at commit.
    struct State {
        fi::OutputParser parser;
        // Text of each channel (reasoning, content) held back because it may begin a stop string.
        std::array<runtime::AttributedText, 2> held;
        // Raw output: the bytes of a UTF-8 sequence the last tokens left incomplete.
        std::string raw_pending;
        std::vector<ToolCall> calls;
        ReasoningLimitStats limit;
        std::size_t forced_opener_cursor = 0;
        std::uint32_t reasoning_tokens   = 0;
        std::uint32_t token_position     = 0;
        bool in_reasoning                = false;
        bool has_content                 = false;
        bool terminal                    = false;
        // Retry: the token that used up the budget requested a clean retry.
        bool limit_retry_pending = false;

        // A content close hidden from the client. The executor withholds everything published
        // after it until a call completes or the turn ends.
        struct HiddenClose {
            // Text tokens since the close, before a tool block opened.
            std::uint32_t text_tokens = 0;
            // What ending the turn at the close would still have published: text that was held
            // because it could begin a stop string or a tool block.
            runtime::PublishedOutput ending;
        };

        std::optional<HiddenClose> hidden_close;
        // The request hides one close; a retry inherits this.
        bool close_spent = false;
        // force_content_close: the next token is the close where the output may end.
        bool close_forced = false;
    };

    Impl(std::shared_ptr<const fi::Tokenizer> tokenizer_, StopPolicy policy_, bool raw_,
         State initial, std::shared_ptr<const fi::TokenGrammarData> grammar_,
         std::shared_ptr<const runtime::GenerationRecoveryContext> recovery_,
         runtime::ReasoningLimitAction limit_action_)
        : tokenizer(std::move(tokenizer_)), policy(std::move(policy_)), raw(raw_), start(initial),
          state(initial), preview_state(std::move(initial)), grammar(std::move(grammar_)),
          recovery(std::move(recovery_)), limit_action(limit_action_) {
        if (grammar) {
            // A model stop the caller disabled continues generation; the grammar must not treat
            // it as the end of the document.
            std::vector<TokenId> ignored;
            if (!stop_token(fi::kEosToken)) { ignored.push_back(fi::kEosToken); }
            grammar_state.emplace(grammar->mask, std::move(ignored));
        }
    }

    // Feeds parser publications through the stop strings of their channels into `out`. Returns
    // true when a stop string matched (the text after it is dropped).
    bool feed(State& s, fi::OutputPublication publication, runtime::PublishedOutput& out) const {
        for (ToolCall& call : publication.tool_calls) { s.calls.push_back(std::move(call)); }
        for (auto& delta : publication.deltas) {
            if (feed_text(s, delta.channel, delta.take_text(), out)) { return true; }
        }
        return false;
    }

    static void publish_text(State& s, runtime::PublishedOutput& out, OutputChannel channel,
                             runtime::AttributedText text) {
        if (channel == OutputChannel::Content && !s.has_content) {
            s.has_content = fi::has_non_whitespace(text.bytes);
        }
        out.append_text(channel, std::move(text));
    }

    bool feed_text(State& s, OutputChannel channel, runtime::AttributedText text,
                   runtime::PublishedOutput& out) const {
        if (text.bytes.empty()) { return false; }
        // A channel change ends the previous channel's held text: no stop spans channels.
        const std::size_t other = 1 - channel_index(channel);
        if (!s.held[other].bytes.empty()) {
            publish_text(s, out,
                         channel == OutputChannel::Content ? OutputChannel::Reasoning
                                                           : OutputChannel::Content,
                         std::exchange(s.held[other], {}));
        }
        auto& held = s.held[channel_index(channel)];
        if (held.bytes.empty()) {
            held = std::move(text);
        } else {
            held.append(text);
        }
        std::size_t best        = std::string::npos;
        const StopString* match = nullptr;
        std::size_t hold        = 0;
        for (const StopString& stop : policy.strings) {
            if (stop.channel != channel || stop.text.empty()) { continue; }
            if (const std::size_t at = held.bytes.find(stop.text); at < best) {
                best  = at;
                match = &stop;
            }
            hold = std::max(hold, held_suffix(held.bytes, stop.text));
        }
        if (match != nullptr) {
            publish_text(
                s, out, channel,
                held.substr(0, best + (match->include_in_output ? match->text.size() : 0)));
            held = {};
            return true;
        }
        if (hold == 0) {
            publish_text(s, out, channel, std::exchange(held, {}));
        } else {
            const auto ready = held.bytes.size() - hold;
            publish_text(s, out, channel, held.substr(0, ready));
            held.erase_prefix(ready);
        }
        return false;
    }

    // Raw output: the complete UTF-8 prefix of the pending bytes, invalid sequences replaced
    // (every byte when `final`).
    static runtime::AttributedText take_raw_text(State& s, bool final) {
        const std::size_t size =
            final ? s.raw_pending.size() : fi::complete_utf8_prefix(s.raw_pending);
        std::string text;
        fi::append_valid_utf8(text, std::string_view(s.raw_pending).substr(0, size));
        s.raw_pending.erase(0, size);
        return {.bytes = std::move(text), .origins = {}};
    }

    // Ends the turn. Flush::Yes (a stop token or a limit) publishes the parser's and every
    // channel's held text, up to a stop string that text completes; Flush::No (after a stop
    // string) drops it, because it follows the stop. Returns whether the flushed text completed a
    // stop string.
    enum class Flush : std::uint8_t { Yes, No };

    bool close(State& s, runtime::PublishedOutput& out, Flush flush,
               std::string_view stopped_bytes = {}) {
        bool matched = false;
        if (flush == Flush::Yes) {
            if (raw) {
                matched = feed_text(s, OutputChannel::Content, take_raw_text(s, true), out);
            } else {
                fi::OutputPublication tail;
                using Opener = fi::OutputParser::UnfinishedOpener;
                const bool partial_forced_opener =
                    s.forced_opener_cursor != 0 && s.forced_opener_cursor < forced_opener.size();
                s.parser.finish(tail, stopped_bytes,
                                partial_forced_opener ? Opener::Forced : Opener::Native);
                preview_tool_issue = std::move(tail.tool_issue);
                matched            = feed(s, std::move(tail), out);
            }
            if (!matched) {
                for (const OutputChannel channel :
                     {OutputChannel::Reasoning, OutputChannel::Content}) {
                    publish_text(s, out, channel,
                                 std::exchange(s.held[channel_index(channel)], {}));
                }
            }
        }
        s.held = {};
        s.raw_pending.clear();
        s.in_reasoning = false;
        s.terminal     = true;
        return matched;
    }

    [[nodiscard]] bool stop_token(TokenId token) const {
        return std::find(policy.token_ids.begin(), policy.token_ids.end(), token) !=
               policy.token_ids.end();
    }

    // Longest text after a hidden close that waits for a tool block. In 13 of 13 observed cases a
    // call followed, after at most 307 bytes (about 100 tokens) of text; twice that leaves room for
    // a longer transition, and the text is at most a few seconds late when the turn was over.
    static constexpr std::uint32_t kMaximumWithheldTextTokens = 256;

    // Whether a close sampled in `s`, where it would end the turn, is hidden instead: the request
    // opened with thinking off, a tool can be called, no call was made, and no close was hidden.
    [[nodiscard]] bool hides_content_close(const State& s) const {
        return !raw && !thinking_request && policy.include_model_defaults &&
               !stop_token(fi::kThinkCloseToken) && grammar_state &&
               grammar->mask->kind == runtime::grammar::TokenGrammarKind::Tools &&
               s.calls.empty() && !s.close_spent;
    }

    // Starts withholding at a sampled close. The parser, stop strings and grammar continue as if
    // it had not been sampled. False if ending the turn here completes a stop string or cuts a tool
    // block; the turn then ends.
    [[nodiscard]] bool hide_content_close(State& s) {
        State ended = s;
        State::HiddenClose hidden;
        if (close(ended, hidden.ending, Flush::Yes) || preview_tool_issue) {
            preview_tool_issue.reset();
            return false;
        }
        s.hidden_close       = std::move(hidden);
        s.close_spent        = true;
        preview_close_update = {.action = runtime::ContentCloseAction::Hidden, .cause = {}};
        return true;
    }

    // Ends the turn as if at the hidden close: the preview publishes only that ending.
    void drop_withheld(State& s, std::string_view cause) {
        preview_output = std::move(s.hidden_close.value().ending);
        std::ranges::fill(preview_channels, std::nullopt);
        s.hidden_close.reset();
        s.held               = {};
        s.terminal           = true;
        preview_close_update = {.action = runtime::ContentCloseAction::Dropped, .cause = cause};
    }

    [[nodiscard]] bool content_close_is_stop() const {
        return policy.include_model_defaults || stop_token(fi::kThinkCloseToken);
    }

    // force_content_close: `token` ended the first sentence of the answer text.
    [[nodiscard]] bool at_forced_close(const State& s, TokenId token) const {
        const auto bytes = tokenizer->token_bytes(token);
        return !raw && !s.in_reasoning && !s.close_spent && s.has_content && s.calls.empty() &&
               s.parser.channel() == OutputChannel::Content && !bytes.empty() &&
               std::string_view(".!?").find(bytes.back()) != std::string_view::npos;
    }

    [[nodiscard]] static bool at_limit(const State& s) noexcept {
        return s.in_reasoning && s.limit.budget_tokens != 0 &&
               s.limit.used_tokens >= s.limit.budget_tokens;
    }

    std::shared_ptr<const fi::Tokenizer> tokenizer;
    StopPolicy policy;
    bool raw = false;
    // The attempt's state before its first token, from which a continuation replays.
    State start;
    State state;
    State preview_state;
    runtime::PublishedOutput preview_output;
    std::vector<std::optional<OutputChannel>> preview_channels;
    bool preview_ready     = false;
    bool track_publication = false;
    // Set by a round that hid a close, released its text or dropped it.
    std::optional<runtime::ContentCloseUpdate> preview_close_update;
    std::optional<runtime::ContentCloseUpdate> close_update;
    std::unique_ptr<ToolGrammarDiagnostic> preview_tool_issue;
    std::shared_ptr<const fi::TokenGrammarData> grammar;
    // The grammar's matcher over committed tokens, with its own pending preview.
    std::optional<runtime::grammar::TokenGrammarState> grammar_state;
    std::shared_ptr<const runtime::GenerationRecoveryContext> recovery;
    runtime::ReasoningLimitAction limit_action = runtime::ReasoningLimitAction::Close;
    std::vector<TokenId> forced_opener;
    // The original prompt of the request opened in reasoning; its replacements inherit this.
    bool thinking_request = false;
    // Frontend::force_content_close.
    bool force_close = false;
    // PreparedPrompt::system_prompt_frontier of the attempt's prompt.
    std::optional<std::uint32_t> system_prompt_frontier;
};

OutputSession::OutputSession() noexcept                           = default;
OutputSession::~OutputSession()                                   = default;
OutputSession::OutputSession(OutputSession&&) noexcept            = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

OutputSession::OutputSession(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

runtime::OutputDecision OutputSession::preview(std::span<const TokenId> tokens,
                                               std::uint32_t budget_remaining,
                                               FinishReason limit_reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (tokens.empty() || tokens.size() > budget_remaining ||
        (limit_reason != FinishReason::OutputLimit &&
         limit_reason != FinishReason::ContextCapacity)) {
        throw std::invalid_argument("output preview: empty round, round beyond the budget, or "
                                    "an invalid limit reason");
    }
    Impl& m         = *impl_;
    m.preview_state = m.state;
    m.preview_output.clear();
    m.preview_channels.clear();
    m.preview_close_update.reset();
    Impl::State& s = m.preview_state;

    // How the grammar reads the last token: as sampled, as EOS, or not at all (a hidden close).
    enum class LastToken : std::uint8_t { AsSampled, AsEos, Hidden };
    const auto complete = [&](std::uint32_t count, FinishReason reason,
                              LastToken last_token          = LastToken::AsSampled,
                              StopTokenKind stop_token_kind = StopTokenKind::Other,
                              std::string_view drop_cause   = {}) {
        m.preview_channels.resize(count);
        if (s.hidden_close && reason != FinishReason::None) {
            // Without a completed call, every ending is the one at the hidden close.
            m.drop_withheld(
                s, !drop_cause.empty() ? drop_cause
                   : stop_token_kind == StopTokenKind::ContentClose
                       ? std::string_view{"content_close"}
                   : reason == FinishReason::OutputLimit     ? std::string_view{"output_limit"}
                   : reason == FinishReason::ContextCapacity ? std::string_view{"context_capacity"}
                                                             : std::string_view{"stop"});
            reason          = FinishReason::StopToken;
            stop_token_kind = StopTokenKind::ContentClose;
        }
        // Every accepted token was sampled under the grammar's mask; a violation is a broken
        // invariant (std::logic_error).
        if (m.grammar_state) {
            auto prefix = tokens.first(count);
            std::vector<TokenId> canonical;
            if (last_token == LastToken::AsEos) {
                canonical.assign(prefix.begin(), prefix.end());
                canonical.back() = fi::kEosToken;
                prefix           = canonical;
            } else if (last_token == LastToken::Hidden) {
                prefix = prefix.first(count - 1);
            }
            if (reason != FinishReason::None && m.preview_tool_issue) {
                m.preview_tool_issue->mask_admitted = m.grammar_state->admits_prefix(prefix);
                m.grammar_state->preview(
                    *m.preview_tool_issue->mask_admitted ? prefix : std::span<const TokenId>{});
            } else {
                m.grammar_state->preview(prefix);
            }
        }
        m.preview_ready = true;
        return runtime::OutputDecision{.accepted_tokens        = count,
                                       .finish_reason          = reason,
                                       .reject_generated_round = count == 0,
                                       .stop_token_kind        = stop_token_kind};
    };

    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const auto count    = static_cast<std::uint32_t>(index + 1);
        const TokenId token = tokens[index];
        if (token < 0 || static_cast<std::size_t>(token) >= kFrontendTokenDomain) {
            throw std::out_of_range("generated token is outside the vocabulary: " +
                                    std::to_string(token));
        }
        const auto position      = m.track_publication ? ++s.token_position : 0;
        const bool content_close = !m.raw && !s.in_reasoning && token == fi::kThinkCloseToken;
        const bool stop =
            content_close ? s.has_content && m.content_close_is_stop() : m.stop_token(token);
        if (token == fi::kEosToken && s.in_reasoning && !m.raw) {
            // The sampler excludes model stops in reasoning; a round sampled before that exclusion
            // (speculation) is rejected.
            m.preview_state = m.state;
            m.preview_output.clear();
            return complete(0, FinishReason::None);
        }
        if (Impl::at_limit(s) && token != fi::kThinkCloseToken && !stop) {
            throw std::logic_error("sampler crossed the reasoning-token budget without a close");
        }
        s.close_forced = false;
        if (stop && content_close && count < budget_remaining && m.hides_content_close(s) &&
            m.hide_content_close(s)) {
            // The round settles here, so everything after the close arrives in rounds that are
            // withheld whole, and drafts beyond it are discarded.
            m.preview_channels.push_back(std::nullopt);
            return complete(count, FinishReason::None, LastToken::Hidden);
        }
        if (stop) {
            // The parsed content close uses EOS framing but is never published, even when
            // caller stops are publishable. Only the matcher sees EOS in place of the sampled ID.
            const auto last_token    = content_close ? LastToken::AsEos : LastToken::AsSampled;
            const auto stopped_bytes = token == fi::kEosToken || content_close
                                           ? std::string_view{}
                                           : m.tokenizer->token_bytes(token);
            const bool matched_stop = m.close(s, m.preview_output, Impl::Flush::Yes, stopped_bytes);
            const bool published =
                !content_close && (m.policy.publish_stop_token || m.raw) && !m.preview_tool_issue;
            m.preview_channels.push_back(published ? std::optional(OutputChannel::Content)
                                                   : std::nullopt);
            if (matched_stop) { return complete(count, FinishReason::StopString, last_token); }
            if (published) {
                runtime::AttributedText text;
                text.append(m.tokenizer->token_bytes(token), position);
                m.preview_output.append_text(OutputChannel::Content,
                                             fi::valid_utf8_prefix(text, text.bytes.size()));
            }
            const auto kind = content_close            ? StopTokenKind::ContentClose
                              : token == fi::kEosToken ? StopTokenKind::Eos
                                                       : StopTokenKind::Other;
            return complete(count, FinishReason::StopToken, last_token, kind);
        }
        const bool forced_framing = s.forced_opener_cursor < m.forced_opener.size();
        if (forced_framing) {
            if (token != m.forced_opener[s.forced_opener_cursor]) {
                throw std::logic_error("sampler bypassed the forced DSML opener");
            }
            ++s.forced_opener_cursor;
        }
        bool matched = false;
        if (m.raw) {
            m.preview_channels.push_back(OutputChannel::Content);
            s.raw_pending.append(m.tokenizer->token_bytes(token));
            matched = m.feed_text(s, OutputChannel::Content, Impl::take_raw_text(s, false),
                                  m.preview_output);
        } else if (token == fi::kEosToken) {
            // Disabled EOS has no text and does not end the turn. In reasoning it was rejected.
            m.preview_channels.push_back(std::nullopt);
        } else if (content_close) {
            throw std::logic_error("sampler selected a disabled DeepSeek turn terminator");
        } else {
            const bool closes = s.in_reasoning && token == fi::kThinkCloseToken;
            // The known opener is tool framing even while the parser is still buffering its
            // prefix in text mode. It has no published text or channel logprob.
            m.preview_channels.push_back(closes || forced_framing ? std::nullopt
                                                                  : s.parser.channel());
            if (s.in_reasoning) {
                if (closes) {
                    if (Impl::at_limit(s)) { ++s.limit.forced_closes; }
                    s.in_reasoning = false;
                } else {
                    ++s.reasoning_tokens;
                    ++s.limit.used_tokens;
                    if (Impl::at_limit(s)) { s.limit.limit_reached = true; }
                }
            }
            fi::OutputPublication publication;
            s.parser.push(std::span(&token, 1), publication, position);
            if (publication.tool_issue) {
                m.preview_tool_issue = std::move(publication.tool_issue);
                if (m.grammar_state) {
                    m.preview_tool_issue->mask_admitted =
                        m.grammar_state->admits_prefix(tokens.first(count));
                    if (!*m.preview_tool_issue->mask_admitted) {
                        m.preview_tool_issue->cause = ToolGrammarIssue::FramingMismatch;
                    }
                }
                if (m.feed(s, std::move(publication), m.preview_output)) {
                    m.preview_tool_issue.reset();
                    m.close(s, m.preview_output, Impl::Flush::No);
                    return complete(count, FinishReason::StopString);
                }
                if (s.hidden_close) {
                    // The turn was over at the close; an invalid call does not fail it.
                    return complete(count, FinishReason::StopToken, LastToken::AsSampled,
                                    StopTokenKind::ContentClose, "invalid_tool_call");
                }
                s.terminal      = true;
                m.preview_ready = true;
                // No grammar state from this rejected prefix will survive settlement.
                return {.accepted_tokens = count,
                        .finish_reason =
                            count == budget_remaining ? limit_reason : FinishReason::None,
                        .invalid_tool_output = true};
            }
            matched = m.feed(s, std::move(publication), m.preview_output);
            if (s.hidden_close && !s.calls.empty()) {
                s.hidden_close.reset();
                m.preview_close_update = {.action = runtime::ContentCloseAction::Released,
                                          .cause  = {}};
            }
        }
        if (matched) {
            m.close(s, m.preview_output, Impl::Flush::No);
            return complete(count, FinishReason::StopString);
        }
        if (count == budget_remaining) {
            if (m.close(s, m.preview_output, Impl::Flush::Yes)) {
                return complete(count, FinishReason::StopString);
            }
            return complete(count, limit_reason);
        }
        if (s.hidden_close && s.parser.channel() == OutputChannel::Content &&
            ++s.hidden_close->text_tokens >= Impl::kMaximumWithheldTextTokens &&
            !s.parser.opening_block()) {
            return complete(count, FinishReason::StopToken, LastToken::AsSampled,
                            StopTokenKind::ContentClose, "close_token_bound");
        }
        if (m.force_close && m.at_forced_close(s, token)) {
            s.close_forced = true;
            return complete(count, FinishReason::None);
        }
        // Retry: the first time the budget is used up, the round ends here and the executor
        // retries without reasoning instead of sampling the forced close.
        if (Impl::at_limit(s) && m.limit_action == runtime::ReasoningLimitAction::Retry &&
            s.limit.retries == 0) {
            s.limit_retry_pending = true;
            return complete(count, FinishReason::None);
        }
        // The next token's eligible domain changes: the budget forces the close, or the close
        // ended reasoning and model stops become eligible.
        const bool left_reasoning = m.state.in_reasoning && !s.in_reasoning;
        if ((Impl::at_limit(s) || left_reasoning) && index + 1 < tokens.size()) {
            return complete(count, FinishReason::None);
        }
    }
    return complete(static_cast<std::uint32_t>(tokens.size()), FinishReason::None);
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (reason != FinishReason::OutputLimit && reason != FinishReason::ContextCapacity &&
        reason != FinishReason::Cancelled) {
        throw std::invalid_argument("terminal preview needs a limit or cancellation reason");
    }
    impl_->preview_state = impl_->state;
    impl_->preview_output.clear();
    impl_->preview_channels.clear();
    impl_->preview_close_update.reset();
    auto stop_token_kind = StopTokenKind::Other;
    if (impl_->preview_state.hidden_close) {
        const bool cancelled = reason == FinishReason::Cancelled;
        impl_->drop_withheld(impl_->preview_state, cancelled ? "cancelled"
                                                   : reason == FinishReason::OutputLimit
                                                       ? "output_limit"
                                                       : "context_capacity");
        if (!cancelled) {
            reason          = FinishReason::StopToken;
            stop_token_kind = StopTokenKind::ContentClose;
        }
    } else {
        // The caller's reason stands even when the flushed text completes a stop string.
        static_cast<void>(
            impl_->close(impl_->preview_state, impl_->preview_output, Impl::Flush::Yes));
    }
    if (impl_->grammar_state) {
        if (impl_->preview_tool_issue) { impl_->preview_tool_issue->mask_admitted = true; }
        impl_->grammar_state->preview({});
    }
    impl_->preview_ready = true;
    return runtime::OutputDecision{
        .accepted_tokens = 0, .finish_reason = reason, .stop_token_kind = stop_token_kind};
}

std::span<const std::optional<OutputChannel>>
OutputSession::preview_token_channels() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return impl_->preview_channels;
}

void OutputSession::enable_publication_accounting() noexcept { impl_->track_publication = true; }

std::unique_ptr<ToolGrammarDiagnostic> OutputSession::take_tool_grammar_diagnostic() noexcept {
    return impl_ ? std::move(impl_->preview_tool_issue) : nullptr;
}

runtime::PublishedOutput OutputSession::commit_preview() noexcept {
    if (impl_ == nullptr || !impl_->preview_ready) { return {}; }
    impl_->state        = std::move(impl_->preview_state);
    impl_->close_update = std::exchange(impl_->preview_close_update, std::nullopt);
    if (impl_->grammar_state) { impl_->grammar_state->commit_preview(); }
    impl_->preview_ready = false;
    impl_->preview_channels.clear();
    return std::exchange(impl_->preview_output, {});
}

ReasoningReplayPublication OutputSession::filter_reasoning_replay(runtime::PublishedOutput output,
                                                                  FinishReason /*reason*/,
                                                                  bool /*caller_terminated*/) {
    return ReasoningReplayPublication{.output = std::move(output)};
}

void OutputSession::discard_preview() noexcept {
    if (impl_ == nullptr) { return; }
    if (impl_->grammar_state) { impl_->grammar_state->discard_preview(); }
    impl_->preview_tool_issue.reset();
    impl_->preview_close_update.reset();
    impl_->preview_ready = false;
    impl_->preview_output.clear();
    impl_->preview_channels.clear();
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept {
    return impl_ == nullptr ? 0 : impl_->state.reasoning_tokens;
}

bool OutputSession::in_reasoning() const noexcept {
    return impl_ != nullptr && impl_->state.in_reasoning;
}

ReasoningLimitStats OutputSession::reasoning_limit_stats() const noexcept {
    return impl_ == nullptr ? ReasoningLimitStats{} : impl_->state.limit;
}

bool OutputSession::reasoning_limit_retry_required() const noexcept {
    return impl_ != nullptr && !impl_->state.terminal && impl_->state.limit_retry_pending;
}

std::optional<TokenId> OutputSession::reasoning_limit_forced_close_token() const noexcept {
    if (impl_ == nullptr || impl_->limit_action != runtime::ReasoningLimitAction::Close ||
        !Impl::at_limit(impl_->state)) {
        return std::nullopt;
    }
    return fi::kThinkCloseToken;
}

bool OutputSession::arm_content_loop_tool_call(std::uint32_t remaining_tokens) {
    if (!impl_) { return false; }
    Impl& m = *impl_;
    if (m.preview_ready) { throw std::logic_error("cannot arm a DSML opener during preview"); }
    auto* grammar = m.grammar_state ? &*m.grammar_state : nullptr;
    if (m.raw || m.state.terminal || m.state.in_reasoning || !m.state.calls.empty() ||
        m.state.parser.channel() != OutputChannel::Content || grammar == nullptr ||
        m.grammar->mask->kind != runtime::grammar::TokenGrammarKind::Tools ||
        !m.forced_opener.empty()) {
        return false;
    }
    auto opener = m.tokenizer->encode_trusted(std::string(fi::kBlockOpen) + ">\n");
    if (remaining_tokens <= opener.size() ||
        std::ranges::any_of(opener, [&](TokenId token) { return m.stop_token(token); }) ||
        !grammar->admits_prefix(opener)) {
        return false;
    }
    // Both consumers must enter the block from the current frontier, including any partial
    // markup held by the parser. Do not replace or rewind committed text to make the opener fit.
    auto parser = m.state.parser;
    fi::OutputPublication publication;
    parser.push(opener, publication);
    if (publication.tool_issue || parser.channel()) { return false; }
    m.forced_opener = std::move(opener);
    return true;
}

std::optional<runtime::ContentCloseUpdate> OutputSession::take_content_close_update() noexcept {
    return impl_ ? std::exchange(impl_->close_update, std::nullopt) : std::nullopt;
}

bool OutputSession::withholds_content() const noexcept {
    return impl_ != nullptr && impl_->state.hidden_close.has_value();
}

bool OutputSession::has_answer_content() const noexcept {
    return impl_ != nullptr && (impl_->state.has_content || !impl_->state.calls.empty());
}

bool OutputSession::preview_free_text_content() const noexcept {
    const bool response_grammar =
        impl_ != nullptr && impl_->grammar != nullptr &&
        impl_->grammar->mask->kind == runtime::grammar::TokenGrammarKind::Response;
    return impl_ != nullptr && impl_->preview_ready && !impl_->raw && !response_grammar &&
           impl_->preview_state.parser.channel() == OutputChannel::Content;
}

bool OutputSession::preview_content_loop_tools_enabled() const noexcept {
    return impl_ != nullptr && impl_->preview_ready && !impl_->raw && !impl_->thinking_request &&
           impl_->grammar_state &&
           impl_->grammar->mask->kind == runtime::grammar::TokenGrammarKind::Tools &&
           impl_->preview_state.calls.empty();
}

bool OutputSession::preview_in_tool_block() const noexcept {
    return impl_ != nullptr && impl_->preview_ready && !impl_->raw &&
           !impl_->preview_state.terminal && !impl_->preview_state.in_reasoning &&
           !impl_->preview_state.parser.channel();
}

bool OutputSession::model_stop_tokens_allowed() const noexcept {
    return impl_ == nullptr || impl_->raw || !impl_->state.in_reasoning;
}

std::optional<TokenId> OutputSession::suppressed_reasoning_end_token() const noexcept {
    if (impl_ == nullptr || impl_->raw || impl_->state.in_reasoning ||
        impl_->content_close_is_stop()) {
        return std::nullopt;
    }
    return fi::kThinkCloseToken;
}

bool OutputSession::reasoning_cycle_exclusion_allowed(TokenId token) const noexcept {
    return impl_ != nullptr && impl_->state.in_reasoning && !impl_->raw && token >= 0 &&
           static_cast<std::size_t>(token) < kFrontendTokenDomain &&
           token != fi::kThinkCloseToken && token != fi::kEosToken && !impl_->stop_token(token);
}

bool OutputSession::has_token_grammar() const noexcept {
    return impl_ != nullptr && impl_->grammar_state.has_value();
}

bool OutputSession::has_token_masks() const noexcept {
    return impl_ != nullptr && !impl_->state.terminal &&
           (impl_->grammar_state || Impl::at_limit(impl_->state) || impl_->state.close_forced ||
            (!impl_->raw && !impl_->state.in_reasoning && !impl_->state.has_content &&
             impl_->content_close_is_stop()));
}

void OutputSession::fill_token_masks(std::span<const TokenId> tokens,
                                     std::span<const std::int32_t> parents,
                                     std::span<std::uint32_t> words) const {
    if (!has_token_masks()) { throw std::logic_error("output session has no token mask policy"); }
    if (tokens.empty() || parents.size() != tokens.size() ||
        words.size() != tokens.size() * kMaskWords) {
        throw std::invalid_argument("invalid token mask hypothesis shape");
    }
    // The grammar walk advances and restores the committed matcher (no observable change).
    Impl& m = *impl_;
    if (m.grammar_state) {
        m.grammar_state->fill_masks(tokens, parents, words);
    } else {
        std::fill(words.begin(), words.end(), ~std::uint32_t{0});
    }

    // Track policy-forced framing along each hypothesis; grammar masks still own the DSML body.
    // A hypothesis that diverged from a forced opener cannot be reached by verification.
    // Replay only the free-text prefix whose visibility is not yet known. Raw token bytes may
    // be held by UTF-8, DSML framing or a stop string. The tool grammar permits no further
    // free text once the parser enters the tool block.
    struct Node {
        std::size_t opener_cursor = 0;
        bool reachable            = true;
        bool in_reasoning         = false;
        bool has_content          = false;
        std::uint32_t used        = 0;
        std::optional<Impl::State> unpublished;
    };

    const bool stop_on_close = m.content_close_is_stop();
    std::vector<Node> nodes(tokens.size());
    nodes[0] = Node{.opener_cursor = m.state.forced_opener_cursor,
                    .in_reasoning  = m.state.in_reasoning,
                    .has_content   = m.state.has_content,
                    .used          = m.state.limit.used_tokens,
                    .unpublished   = {}};
    if (stop_on_close && !m.state.has_content && tokens.size() > 1 &&
        m.state.parser.channel() == OutputChannel::Content && m.state.calls.empty()) {
        nodes[0].unpublished = m.state;
    }
    constexpr auto close = static_cast<std::size_t>(fi::kThinkCloseToken);
    constexpr auto eos   = static_cast<std::size_t>(fi::kEosToken);
    constexpr auto c     = std::uint32_t{1} << (close % 32);
    for (std::size_t node = 0; node < tokens.size(); ++node) {
        if (node != 0) {
            const std::int32_t parent = parents[node];
            if (parent < 0 || static_cast<std::size_t>(parent) >= node) {
                throw std::invalid_argument("token mask parent must precede its child");
            }
            const auto previous = static_cast<std::size_t>(parent);
            const TokenId token = tokens[node];
            Node& n             = nodes[node];
            n                   = nodes[previous];
            if (n.opener_cursor < m.forced_opener.size()) {
                n.reachable &= token == m.forced_opener[n.opener_cursor];
                ++n.opener_cursor;
            }
            if (n.in_reasoning) {
                if (token == fi::kThinkCloseToken) {
                    n.in_reasoning = false;
                    if (stop_on_close) {
                        // The reasoning close resets the parser's pending text. Hypothesized
                        // reasoning before it cannot contribute content or span a content stop.
                        n.unpublished = m.state;
                        fi::OutputPublication ignored;
                        n.unpublished->parser.push(std::span(&token, 1), ignored);
                    }
                } else {
                    ++n.used;
                }
            } else if (n.unpublished) {
                const auto id         = static_cast<std::size_t>(token);
                const auto parent_row = words.subspan(previous * kMaskWords, kMaskWords);
                if (id >= kFrontendTokenDomain ||
                    (parent_row[id / 32] & (std::uint32_t{1} << (id % 32))) == 0 ||
                    m.stop_token(token) || token == fi::kThinkCloseToken) {
                    n.unpublished.reset();
                } else if (token != fi::kEosToken) {
                    fi::OutputPublication publication;
                    n.unpublished->parser.push(std::span(&token, 1), publication);
                    runtime::PublishedOutput ignored;
                    if (publication.tool_issue ||
                        m.feed(*n.unpublished, std::move(publication), ignored)) {
                        n.unpublished.reset();
                    } else {
                        n.has_content = n.unpublished->has_content;
                        if (n.has_content ||
                            n.unpublished->parser.channel() != OutputChannel::Content ||
                            !n.unpublished->calls.empty()) {
                            n.unpublished.reset();
                        }
                    }
                }
            }
        }
        const std::span<std::uint32_t> row = words.subspan(node * kMaskWords, kMaskWords);
        const Node& n                      = nodes[node];
        if (!n.reachable) {
            std::ranges::fill(row, 0U);
            continue;
        }
        if (n.opener_cursor < m.forced_opener.size()) {
            const auto token   = static_cast<std::size_t>(m.forced_opener[n.opener_cursor]);
            const auto allowed = row[token / 32] & (std::uint32_t{1} << (token % 32));
            std::ranges::fill(row, 0U);
            row[token / 32] = allowed;
            continue;
        }
        if (!n.in_reasoning) {
            // The content close aliases EOS only after visible text. Descendants of either
            // terminator cannot commit.
            if (stop_on_close && n.has_content &&
                (row[eos / 32] & (std::uint32_t{1} << (eos % 32))) != 0) {
                if (node == 0 && m.state.close_forced) { std::ranges::fill(row, 0U); }
                row[close / 32] |= c;
            } else {
                row[close / 32] &= ~c;
            }
            continue;
        }
        if (m.state.limit.budget_tokens == 0 || n.used < m.state.limit.budget_tokens) { continue; }
        if ((row[close / 32] & c) == 0) {
            throw RequestError(RequestErrorKind::InvalidOutputConstraint,
                               "reasoning-limit close conflicts with the output grammar");
        }
        std::fill(row.begin(), row.end(), 0U);
        row[close / 32] = c;
    }
}

std::span<const ToolCall> OutputSession::tool_calls() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return impl_->state.calls;
}

std::shared_ptr<const runtime::GenerationRecoveryContext>
OutputSession::generation_recovery_context() const noexcept {
    return impl_ == nullptr ? nullptr : impl_->recovery;
}

bool OutputSession::terminal() const noexcept { return impl_ != nullptr && impl_->state.terminal; }

std::vector<std::string> Frontend::unconstrained_tool_call_names(std::string_view text,
                                                                 std::size_t max_name_length) {
    constexpr std::string_view kInvoke = "<｜DSML｜ invoke name=\"";
    constexpr std::string_view kClose  = "</｜DSML｜ invoke>";
    std::vector<std::string> names;
    for (std::size_t at = text.find(kInvoke); at != std::string_view::npos;
         at             = text.find(kInvoke, at + 1)) {
        const std::size_t begin = at + kInvoke.size();
        const std::size_t end   = text.find('"', begin);
        if (end == std::string_view::npos || end - begin > max_name_length || end == begin ||
            text.find(kClose, end) == std::string_view::npos) {
            continue;
        }
        names.emplace_back(text.substr(begin, end - begin));
    }
    return names;
}

Frontend::Frontend(std::string_view bpe_vocabulary_json, Checkpoint checkpoint)
    : checkpoint_(checkpoint),
      tokenizer_(std::make_shared<const fi::Tokenizer>(
          fi::TokenizerResources{.bpe_vocabulary_json = bpe_vocabulary_json})),
      grammar_(std::make_shared<fi::TokenGrammarCompiler>(tokenizer_)),
      digit_tokens_(runtime::make_digit_token_table(
          kFrontendTokenDomain, [&](TokenId token) { return tokenizer_->token_bytes(token); })) {
    default_stop_.token_ids = {fi::kEosToken};
}

PreparedPrompt Frontend::prepare(PromptInput input) const {
    const auto start                                 = std::chrono::steady_clock::now();
    const std::optional<OutputConstraint> constraint = input.options.output_constraint;
    std::shared_ptr<const runtime::GenerationRecoveryContext> recovery =
        runtime::GenerationRecoveryContext::analyze(input);
    auto data = std::make_unique<PreparedPromptData>(
        encode_chat(*tokenizer_, std::move(input), checkpoint_));
    data->recovery = std::move(recovery);
    // The grammar's reasoning prologue follows the rendered generation header.
    data->grammar = grammar_->compile(data->tools, data->starts_in_reasoning, constraint);
    static_cast<void>(checked_token_count(data->token_ids.size()));
    data->prepare_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return PreparedPrompt(std::move(data));
}

std::optional<PreparedPrompt> Frontend::splice_recovery_prompt(
    std::vector<TokenId> prefix, const PromptInput& source, std::span<const ChatMessage> insert,
    std::shared_ptr<const RecoveryContext> recovery, bool enable_thinking,
    std::span<const ChatMessage> prior_feedback, runtime::RecoveryOutputMode mode,
    runtime::ToolCycleMask edits) const {
    const bool text_only = mode == runtime::RecoveryOutputMode::TextOnly;
    if (text_only && enable_thinking) {
        throw std::invalid_argument("text-only retry cannot think");
    }
    if (recovery) {
        if (auto rewritten = recovery->rewrite_recovery_chat(prior_feedback, insert, edits)) {
            const auto start = std::chrono::steady_clock::now();
            auto data        = std::make_unique<PreparedPromptData>(
                encode_chat(*tokenizer_, std::move(*rewritten), checkpoint_));
            if (!open_generation_header(data->token_ids)) { return std::nullopt; }
            if (data->starts_in_reasoning && !enable_thinking) {
                data->token_ids.back() = fi::kThinkCloseToken;
            }
            if (!data->starts_in_reasoning && enable_thinking) { return std::nullopt; }
            data->starts_in_reasoning = enable_thinking;
            data->grammar         = text_only ? grammar_->compile_tool_free()
                                              : grammar_->compile(data->tools, enable_thinking,
                                                                  source.options.output_constraint);
            data->recovery        = std::move(recovery);
            data->recovery_splice = true;
            static_cast<void>(checked_token_count(data->token_ids.size()));
            data->prepare_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            return PreparedPrompt(std::move(data));
        }
    }
    std::optional<bool> reasoning_open = open_generation_header(prefix);
    if (!reasoning_open || insert.empty() || text_only) { return std::nullopt; }
    // Without declared tools and preserved reasoning, the encoder drops the reasoning of every
    // assistant turn before the latest user or system turn, which the inserted notice becomes:
    // when the source ends with that latest turn, only the failed turn changes, rendering with
    // the closed generation header and no reasoning, so its header token is replaced in place (a
    // retry resumes at the turn checkpoint before it either way). A source ending with tool
    // results would also drop earlier turns' reasoning in the prefix; it keeps the reasoning-kept
    // splice.
    const bool source_ends_turn =
        !source.messages.empty() &&
        (source.messages.back().role == ChatRole::User ||
         (source.messages.size() > 1 && (source.messages.back().role == ChatRole::System ||
                                         source.messages.back().role == ChatRole::Developer)));
    if (*reasoning_open && !source.options.preserve_thinking && source.options.tool_jsons.empty() &&
        source_ends_turn) {
        prefix.back()  = fi::kThinkCloseToken;
        reasoning_open = false;
    }
    try {
        const auto start                  = std::chrono::steady_clock::now();
        const std::vector<TokenId> suffix = recovery_suffix_tokens(
            *tokenizer_, *reasoning_open, insert, enable_thinking, checkpoint_);
        auto data = std::make_unique<PreparedPromptData>();
        // The splice edits only the generation header and appends feedback. A cold retry
        // must still complete the system append at the same boundary as the original prompt.
        data->system_prompt_frontier = system_prefix_frontier(prefix, has_system_prefix(source));
        data->token_ids              = std::move(prefix);
        data->token_ids.insert(data->token_ids.end(), suffix.begin(), suffix.end());
        static_cast<void>(checked_token_count(data->token_ids.size()));
        data->message_frontier    = message_frontier(*tokenizer_, data->token_ids);
        data->starts_in_reasoning = enable_thinking;
        data->tools               = source.options.tool_jsons;
        data->grammar =
            grammar_->compile(data->tools, enable_thinking, source.options.output_constraint);
        data->recovery        = std::move(recovery);
        data->recovery_splice = true;
        data->prepare_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return PreparedPrompt(std::move(data));
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    } catch (const std::out_of_range&) { return std::nullopt; }
}

std::optional<Frontend::Continuation> Frontend::continue_generation(std::vector<TokenId> prompt,
                                                                    std::vector<TokenId> kept,
                                                                    const OutputSession& source,
                                                                    bool close_reasoning) const {
    if (source.impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    const OutputSession::Impl& from = *source.impl_;
    if (from.preview_ready) { throw std::logic_error("cannot continue during a preview"); }
    if (close_reasoning) { kept.push_back(fi::kThinkCloseToken); }

    auto impl =
        std::make_unique<OutputSession::Impl>(from.tokenizer, from.policy, from.raw, from.start,
                                              from.grammar, from.recovery, from.limit_action);
    impl->start                  = from.start;
    impl->track_publication      = from.track_publication;
    impl->thinking_request       = from.thinking_request;
    impl->force_close            = from.force_close;
    impl->system_prompt_frontier = from.system_prompt_frontier;
    if (!from.forced_opener.empty()) {
        // The opener was forced once and lies in the kept tokens; it is not forced again.
        impl->forced_opener              = from.forced_opener;
        impl->state.forced_opener_cursor = impl->forced_opener.size();
    }
    Continuation result{.prompt = {}, .session = OutputSession(std::move(impl)), .reasoning = {}};
    // The session may split a round where the next token's eligible domain changes.
    for (std::span<const TokenId> rest(kept); !rest.empty();) {
        const auto decision = result.session.preview(rest, checked_token_count(rest.size() + 1),
                                                     FinishReason::OutputLimit);
        if (decision.finished() || decision.invalid_tool_output) { return std::nullopt; }
        if (decision.accepted_tokens == 0) {
            throw std::logic_error("a continuation kept a token that its attempt rejected");
        }
        for (const auto& delta : result.session.commit_preview()) {
            if (delta.channel == OutputChannel::Reasoning) { result.reasoning += delta.text; }
        }
        rest = rest.subspan(decision.accepted_tokens);
    }
    // `source` already reported what the replayed rounds did to a content close.
    static_cast<void>(result.session.take_content_close_update());
    // The replay rebuilt this attempt's allowance; interventions of the whole request stand.
    auto& limit                = result.session.impl_->state.limit;
    const auto& prior          = from.state.limit;
    limit.prior_attempt_tokens = prior.total_used_tokens() - limit.used_tokens;
    limit.forced_closes        = prior.forced_closes;
    limit.retries              = prior.retries;
    limit.limit_reached |= prior.forced_closes != 0 || prior.retries != 0;

    auto data                 = std::make_unique<PreparedPromptData>();
    data->starts_in_reasoning = from.start.in_reasoning;
    data->token_ids           = std::move(prompt);
    data->token_ids.insert(data->token_ids.end(), kept.begin(), kept.end());
    static_cast<void>(checked_token_count(data->token_ids.size()));
    data->grammar                = from.grammar;
    data->recovery               = from.recovery;
    data->recovery_splice        = true;
    data->system_prompt_frontier = from.system_prompt_frontier;
    result.prompt                = PreparedPrompt(std::move(data));
    return result;
}

std::uint32_t Frontend::recovery_prompt_token_bound(const PreparedPrompt& prompt,
                                                    const RecoveryContext& context,
                                                    std::uint32_t maximum_attempts) const {
    if (!prompt || maximum_attempts > context.attempt_bound() ||
        !open_generation_header(prompt.token_ids())) {
        throw std::invalid_argument("invalid bounded recovery envelope");
    }
    // Each attempt appends one suffix; closing an open reasoning header takes the most tokens,
    // and either generation header takes two.
    std::uint64_t bound = prompt.token_ids().size();
    if (maximum_attempts != 0) {
        const auto periods = context.proved_periods();
        for (std::size_t i = 0; i < periods.size(); ++i) {
            if (!periods[i]) { continue; }
            bound = std::max(bound,
                             static_cast<std::uint64_t>(count_tokens(
                                 context.without_cycle_reasoning(runtime::ToolCycleMask{1} << i))));
        }
    }
    for (std::uint32_t attempt = 1; attempt <= maximum_attempts; ++attempt) {
        std::size_t longest = 0;
        for (const std::vector<ChatMessage>& insert : context.recovery_insert_variants(attempt)) {
            longest = std::max(
                longest,
                recovery_suffix_tokens(*tokenizer_, true, insert, true, checkpoint_).size());
        }
        if (!prompt.data_->tools.empty()) {
            const auto insert = context.recovery_insert(
                {}, attempt, runtime::GenerationRecoveryNotice::ToolSchemaRejected);
            longest = std::max(
                longest,
                recovery_suffix_tokens(*tokenizer_, true, insert, true, checkpoint_).size());
        }
        bound += longest;
    }
    if (bound > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("recovery envelope exceeds the token count range");
    }
    return static_cast<std::uint32_t>(bound);
}

std::uint32_t Frontend::count_tokens(PromptInput input) const {
    return checked_token_count(
        encode_chat(*tokenizer_, std::move(input), checkpoint_).token_ids.size());
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids) const {
    static_cast<void>(checked_token_count(token_ids.size()));
    for (const TokenId token : token_ids) {
        if (token < 0 || static_cast<std::size_t>(token) >= kFrontendTokenDomain) {
            throw std::invalid_argument("prompt token is outside the vocabulary: " +
                                        std::to_string(token));
        }
    }
    auto data                 = std::make_unique<PreparedPromptData>();
    data->starts_in_reasoning = token_ids.back() == fi::kThinkOpenToken;
    data->token_ids           = std::move(token_ids);
    return PreparedPrompt(std::move(data));
}

PromptCapabilities Frontend::prompt_capabilities() const noexcept {
    PromptCapabilities capabilities;
    capabilities.enable_thinking                 = true;
    capabilities.reasoning_effort.low            = true;
    capabilities.reasoning_effort.medium         = true;
    capabilities.reasoning_effort.high           = true;
    capabilities.reasoning_effort.xhigh          = true;
    capabilities.reasoning_effort.max            = true;
    capabilities.reasoning_effort.default_effort = ReasoningEffort::Medium;
    return capabilities;
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt,
                                            const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            bool /*generation_recovery*/,
                                            const OutputSession* recovery_source,
                                            runtime::ReasoningLimitAction action) const {
    if (!prompt) { throw std::invalid_argument("output session of an empty prompt"); }
    const PreparedPromptData& data = *prompt.data_;
    StopPolicy policy;
    policy.publish_stop_token     = caller_stop.publish_stop_token;
    policy.include_model_defaults = caller_stop.include_model_defaults;
    policy.strings                = caller_stop.strings;
    const auto add                = [&](TokenId token) {
        if (std::find(policy.token_ids.begin(), policy.token_ids.end(), token) ==
            policy.token_ids.end()) {
            policy.token_ids.push_back(token);
        }
    };
    if (caller_stop.include_model_defaults) {
        for (const TokenId token : default_stop_.token_ids) { add(token); }
    }
    for (const TokenId token : caller_stop.token_ids) { add(token); }
    if (data.grammar && output.raw) {
        throw std::invalid_argument("constrained output cannot be published raw");
    }
    const bool reasoning = data.starts_in_reasoning && !output.raw;
    const bool continued = recovery_source != nullptr && recovery_source->impl_ != nullptr;
    if (output.thinking_token_budget &&
        (*output.thinking_token_budget == 0 || output.raw || (!reasoning && !continued))) {
        throw std::invalid_argument("thinking_token_budget must be positive and needs a thinking "
                                    "prompt without raw output");
    }
    OutputSession::Impl::State initial{
        .parser = fi::OutputParser(tokenizer_,
                                   reasoning ? fi::ThinkingMode::Thinking : fi::ThinkingMode::Chat,
                                   data.tools, data.grammar),
        .held   = {},
        .raw_pending = {},
        .calls       = {},
        .limit = ReasoningLimitStats{.budget_tokens = output.thinking_token_budget.value_or(0)},
        .reasoning_tokens = 0,
        .in_reasoning     = reasoning,
        .has_content      = false,
        .terminal         = false,
    };
    if (continued) {
        const OutputSession::Impl::State& source = recovery_source->impl_->state;
        initial.limit                            = source.limit;
        runtime::replace_reasoning_attempt(initial.limit, source.limit_retry_pending);
        initial.close_spent = source.close_spent;
    }
    auto impl = std::make_unique<OutputSession::Impl>(tokenizer_, std::move(policy), output.raw,
                                                      std::move(initial), data.grammar,
                                                      data.recovery, action);
    impl->thinking_request       = continued ? recovery_source->impl_->thinking_request : reasoning;
    impl->force_close            = force_content_close_;
    impl->system_prompt_frontier = data.system_prompt_frontier;
    return OutputSession(std::move(impl));
}

const StopPolicy& Frontend::default_stop_policy() const noexcept { return default_stop_; }

std::string_view Frontend::token_bytes(TokenId token) const {
    return tokenizer_->token_bytes(token);
}

} // namespace ninfer::targets::deepseek_v4_1_flash
