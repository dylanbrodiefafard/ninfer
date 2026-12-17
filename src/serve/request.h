#pragma once

#include "product/media_acquire/source.h"

#include <ninfer/types.h>

// Internal, wire-format-independent representation of a generation request.
//
// OpenAI and Anthropic schemas both map into this wire-independent value.
// translate.cpp then produces the public PromptInput and RequestOptions consumed
// by Engine; media sources remain unresolved until the product service acquires
// owning bytes.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer::serve {

// A structured API error mapped onto an error object + HTTP status. Wire-format
// independent: each protocol layer renders it into its own error body shape.
struct ApiError {
    int status       = 400;
    std::string type = "invalid_request_error";
    std::string message;
    std::string param; // optional
    std::string code;  // optional
    // Engine recovery totals when this error ended a generation. Empty otherwise.
    ninfer::GenerationRecoveryStats recovery;
    ninfer::ReasoningLimitStats reasoning_limit;
};

class ApiException : public std::runtime_error {
public:
    explicit ApiException(ApiError error)
        : std::runtime_error(error.message), error_(std::move(error)) {}

    [[nodiscard]] const ApiError& error() const noexcept { return error_; }

private:
    ApiError error_;
};

// Server-side context needed while parsing/validating a request.
struct RequestLimits {
    int default_max_tokens = 8192;
};

struct CompletionUsage {
    int prompt_tokens     = 0;
    int completion_tokens = 0;
    ninfer::ReasoningLimitStats reasoning_limit{};
    ninfer::GenerationRecoveryStats recovery{};
};

// Prefill emits the first generated token (counted in prefill.ms / TTFT). Decode
// rates use the remaining completion tokens so tok_s = tokens / (ms/1000).
[[nodiscard]] inline int decode_eval_tokens(int completion_tokens,
                                            int recovery_prefill_samples = 0) {
    return std::max(0, completion_tokens - 1 - recovery_prefill_samples);
}

// Prompt tokens actually computed this request (excludes the reused prefix).
[[nodiscard]] inline int prefill_eval_tokens(int prompt_tokens, int reused) {
    const int reused_n = std::max(0, std::min(reused, std::max(prompt_tokens, 0)));
    return std::max(0, prompt_tokens - reused_n);
}

// llama.cpp-compatible timing block for Open WebUI / LiteLLM info bubbles.
struct CompletionTimings {
    ninfer::GenerationRecoveryStats recovery;
    int prompt_n = 0;
    // Prefix tokens served from prefix reuse (no recompute). Prefill rates below are
    // computed over the non-reused suffix only, so cached prefixes do not inflate them.
    int prompt_reused_n        = 0;
    double prompt_ms           = 0.0;
    double prompt_per_token_ms = 0.0;
    double prompt_per_second   = 0.0;
    // Prefill throughput over the trailing window (<= 1s) of prefill: the steady-state rate.
    double prefill_tail_tok_s    = 0.0;
    double prefill_tail_window_s = 0.0;
    // HTTP prepare + engine time to first token (queue wait, vision, prefill).
    // Same definition as [req] done ttft; not equal to prefill.ms.
    double ttft_ms = 0.0;
    // Decode eval token count (completion_tokens - 1). Prefill samples the first
    // generated token; rates use this so tok_s = predicted_n / (predicted_ms/1000).
    int predicted_n               = 0;
    double predicted_ms           = 0.0;
    double predicted_per_token_ms = 0.0;
    double predicted_per_second   = 0.0;
    int draft_n                   = 0;
    int draft_n_accepted          = 0;
    // Reasoning (thinking) portion of the completion; 0 when thinking is off.
    int reasoning_tokens                             = 0;
    ninfer::PrefixReusePath prefix_reuse_path        = ninfer::PrefixReusePath::FullReset;
    ninfer::PrefixReuseSource prefix_reuse_source    = ninfer::PrefixReuseSource::None;
    std::uint32_t captured_context_checkpoint_tokens = 0;
    std::uint32_t restored_context_checkpoint_tokens = 0;
    // This request's KV copy time. Process occupancy and lifetime counters are scrape gauges.
    double kv_ram_save_ms  = 0.0;
    double kv_ram_load_ms  = 0.0;
    double kv_disk_save_ms = 0.0;
    double kv_disk_load_ms = 0.0;
    double kv_disk_h2d_ms  = 0.0;
};

enum class ContentKind {
    Text,
    Image,
    Video,
    InputAudio,
    Unsupported,
};

struct ContentPart {
    ContentKind kind = ContentKind::Text;
    std::string text;     // populated for Text
    std::string type_raw; // original OpenAI "type" string (diagnostics / future use)
    ninfer::product::media_acquire::Source source;
};

struct ToolDefinition {
    std::string name;
    std::string description;
    std::string parameters_json;
    std::string definition_json; // normalized OpenAI function-tool object for Qwen prompt rendering
    bool strict = false;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

enum class ToolChoiceMode {
    Auto,
    None,
    Required,
    Named,
};

struct ToolChoice {
    ToolChoiceMode mode = ToolChoiceMode::Auto;
    std::string name;
};

struct ChatTurn {
    ChatRole role = ChatRole::User;
    std::vector<ContentPart>
        content; // one or more parts; assistant content may be empty with tool_calls
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;      // populated for role=tool
    std::string reasoning_content; // assistant thinking carried across turns (round-tripped to the
                                   // template)
};

// One reported token alternative. `bytes` is the token's exact byte string, which may hold a
// partial UTF-8 sequence.
struct TokenLogprobAlternative {
    std::string bytes;
    double logprob = 0.0;
};

// One content token's logprob record with its ranked alternatives, most likely first.
struct TokenLogprobEntry {
    std::string bytes;
    double logprob = 0.0;
    std::vector<TokenLogprobAlternative> top;
};

// OpenAI sampling fields carried by the protocol adapter. `logit_bias` remains
// parsed for wire compatibility; the current public engine sampler has no bias
// input, so it does not affect generation.
struct SamplingParams {
    std::optional<double> temperature;
    std::optional<double> top_p;
    std::optional<int> top_k;
    std::optional<double> presence_penalty;
    std::optional<double> frequency_penalty;
    std::optional<std::uint64_t> seed;
    std::unordered_map<int, double> logit_bias;
    int n = 1;
};

// Protocol-level effort vocabulary. Each wire adapter accepts the values from
// its external contract; translation then resolves them against the capabilities
// advertised by the chat template embedded in the loaded artifact.
enum class RequestedReasoningEffort : std::uint8_t {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
};

[[nodiscard]] constexpr std::optional<RequestedReasoningEffort>
parse_requested_reasoning_effort(std::string_view value) noexcept {
    if (value == "none") { return RequestedReasoningEffort::None; }
    if (value == "minimal") { return RequestedReasoningEffort::Minimal; }
    if (value == "low") { return RequestedReasoningEffort::Low; }
    if (value == "medium") { return RequestedReasoningEffort::Medium; }
    if (value == "high") { return RequestedReasoningEffort::High; }
    if (value == "xhigh") { return RequestedReasoningEffort::XHigh; }
    if (value == "max") { return RequestedReasoningEffort::Max; }
    return std::nullopt;
}

[[nodiscard]] constexpr std::string_view
requested_reasoning_effort_name(RequestedReasoningEffort effort) noexcept {
    switch (effort) {
    case RequestedReasoningEffort::None:
        return "none";
    case RequestedReasoningEffort::Minimal:
        return "minimal";
    case RequestedReasoningEffort::Low:
        return "low";
    case RequestedReasoningEffort::Medium:
        return "medium";
    case RequestedReasoningEffort::High:
        return "high";
    case RequestedReasoningEffort::XHigh:
        return "xhigh";
    case RequestedReasoningEffort::Max:
        return "max";
    }
    return {};
}

struct ReasoningReplayFieldLength {
    std::string_view field; // Static Chat Completions field name, never message text.
    std::size_t bytes;
};

struct ReasoningReplayLongerSources {
    std::size_t message_index;
    ReasoningReplayFieldLength winner;
    std::vector<ReasoningReplayFieldLength> longer_sources;
};

struct GenerationRequest {
    std::string model;
    std::vector<ChatTurn> messages;
    // Chat Completions history metadata for logging without reasoning text.
    std::set<std::string> history_reasoning_fields;
    std::size_t history_reasoning_conflict_count     = 0; // Assistant messages, not fields.
    std::size_t history_reasoning_longer_loser_count = 0; // Sources, including unlisted ones.
    std::vector<ReasoningReplayLongerSources> history_reasoning_longer_sources; // First 8 messages.
    std::vector<ToolDefinition> tools;
    std::size_t tool_name_max_length = 64;
    ToolChoice tool_choice;
    std::vector<std::string> stop_strings;
    int max_tokens      = 0; // 0 => use server default
    bool max_tokens_set = false;
    bool stream         = false;
    bool include_usage  = false;
    // Presence belongs to the exact budget leaf: explicit null disables the server default.
    bool thinking_token_budget_specified = false;
    std::optional<std::uint32_t> thinking_token_budget;
    std::string thinking_token_budget_param = "thinking_token_budget";
    std::optional<bool> enable_thinking; // non-standard extension; falls back to server default
    std::optional<RequestedReasoningEffort> reasoning_effort;
    std::string reasoning_effort_param = "reasoning_effort";
    std::optional<bool> preserve_thinking;
    bool preserve_thinking_semantic_change = false;
    SamplingParams sampling;
    // Set to report logprobs for the selected channels with this many ranked alternatives.
    std::optional<int> top_logprobs;
    ninfer::LogprobChannels logprob_channels = ninfer::LogprobChannels::Content;
    std::optional<ninfer::OutputConstraint> output_constraint;
    std::string output_constraint_param = "response_format";
    bool cache_write                    = true;
    bool capture_context_checkpoint     = false;

    [[nodiscard]] bool uses_tools() const noexcept {
        return !tools.empty() && tool_choice.mode != ToolChoiceMode::None;
    }

    [[nodiscard]] std::size_t media_item_count() const noexcept {
        std::size_t count = 0;
        for (const ChatTurn& message : messages) {
            for (const ContentPart& part : message.content) {
                if (part.kind == ContentKind::Image || part.kind == ContentKind::Video) { ++count; }
            }
        }
        return count;
    }

    [[nodiscard]] bool has_tool_history() const noexcept {
        for (const ChatTurn& message : messages) {
            if (!message.tool_calls.empty() || message.role == ChatRole::Tool) { return true; }
        }
        return false;
    }
};

} // namespace ninfer::serve
