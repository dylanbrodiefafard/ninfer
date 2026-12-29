#include "serve/translate.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::serve {
namespace {

// The tokens that open and close a reasoning block; the reasoning cap does not count them.
constexpr std::uint32_t kReasoningFrameTokens = 2;

std::uint64_t random_seed() {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    return rng();
}

[[noreturn]] void invalid_sampling(std::string message, std::string param) {
    ApiError error;
    error.message = std::move(message);
    error.param   = std::move(param);
    throw ApiException(std::move(error));
}

[[noreturn]] void invalid_prompt_option(std::string message, std::string param, std::string code) {
    ApiError error;
    error.message = std::move(message);
    error.param   = std::move(param);
    error.code    = std::move(code);
    throw ApiException(std::move(error));
}

ninfer::SamplingOverrides resolve_sampling_overrides(const SamplingParams& request,
                                                     const ServeOptions& server) {
    ninfer::SamplingOverrides sampling = server.sampling_overrides;
    if (request.temperature) { sampling.temperature = static_cast<float>(*request.temperature); }
    if (request.top_p) { sampling.top_p = static_cast<float>(*request.top_p); }
    if (request.top_k) { sampling.top_k = static_cast<std::int32_t>(*request.top_k); }
    if (request.presence_penalty) {
        sampling.presence_penalty = static_cast<float>(*request.presence_penalty);
    }
    if (request.frequency_penalty) {
        sampling.frequency_penalty = static_cast<float>(*request.frequency_penalty);
    }
    if (request.seed) {
        sampling.seed = request.seed;
    } else if (server.sampling_overrides.seed) {
        sampling.seed = server.sampling_overrides.seed;
    } else {
        sampling.seed = random_seed();
    }

    const auto finite = [](const std::optional<float>& value) {
        return !value || std::isfinite(*value);
    };
    if (!finite(sampling.temperature) || !finite(sampling.top_p) || !finite(sampling.min_p) ||
        !finite(sampling.presence_penalty) || !finite(sampling.frequency_penalty)) {
        invalid_sampling("sampling parameters must be finite", "sampling");
    }
    if (sampling.temperature && (*sampling.temperature < 0.0F || *sampling.temperature > 2.0F)) {
        invalid_sampling("temperature must be in [0,2]", "temperature");
    }
    if (sampling.top_p && (*sampling.top_p < 0.0F || *sampling.top_p > 1.0F)) {
        invalid_sampling("top_p must be in [0,1]", "top_p");
    }
    if (sampling.top_k && *sampling.top_k < 0) {
        invalid_sampling("top_k must be nonnegative", "top_k");
    }
    if (sampling.min_p && (*sampling.min_p < 0.0F || *sampling.min_p > 1.0F)) {
        invalid_sampling("min_p must be in [0,1]", "min_p");
    }
    if (sampling.presence_penalty &&
        (*sampling.presence_penalty < -2.0F || *sampling.presence_penalty > 2.0F)) {
        invalid_sampling("presence_penalty must be in [-2,2]", "presence_penalty");
    }
    if (sampling.frequency_penalty &&
        (*sampling.frequency_penalty < -2.0F || *sampling.frequency_penalty > 2.0F)) {
        invalid_sampling("frequency_penalty must be in [-2,2]", "frequency_penalty");
    }
    if (server.greedy) { sampling.temperature = 0.0F; }
    return sampling;
}

// Every declared tool reaches the prompt; a named choice narrows only the output grammar, so
// the prompt and its reusable KV prefix do not depend on the choice.
std::vector<std::string> prompt_tool_jsons(const GenerationRequest& request) {
    std::vector<std::string> tools;
    if (!request.uses_tools()) { return tools; }
    tools.reserve(request.tools.size());
    for (const ToolDefinition& tool : request.tools) { tools.push_back(tool.definition_json); }
    return tools;
}

ninfer::ToolChoice prompt_tool_choice(const ToolChoice& choice) {
    switch (choice.mode) {
    case ToolChoiceMode::Auto:
    case ToolChoiceMode::None:
        return {};
    case ToolChoiceMode::Required:
        return {.kind = ninfer::ToolChoiceKind::Required, .function_name = {}};
    case ToolChoiceMode::Named:
        return {.kind = ninfer::ToolChoiceKind::Named, .function_name = choice.name};
    }
    throw std::logic_error("unknown tool choice mode");
}

void apply_leading_system_prepend(std::vector<ninfer::ChatMessage>& messages,
                                  std::string_view chunk) {
    if (chunk.empty()) { return; }
    if (!messages.empty() && (messages[0].role == ninfer::ChatRole::System ||
                              messages[0].role == ninfer::ChatRole::Developer)) {
        std::string joined;
        for (const ninfer::MessagePart& part : messages[0].parts) {
            if (part.kind == ninfer::MessagePartKind::Text) { joined += part.text; }
        }
        ninfer::MessagePart leading;
        leading.text = joined.empty() ? std::string(chunk) : std::string(chunk) + "\n\n";
        messages[0].parts.insert(messages[0].parts.begin(), std::move(leading));
        return;
    }
    ninfer::ChatMessage system;
    system.role = ninfer::ChatRole::System;
    ninfer::MessagePart text;
    text.text = std::string(chunk);
    system.parts.push_back(std::move(text));
    messages.insert(messages.begin(), std::move(system));
}

} // namespace

ResolvedRequestSemantics resolve_request_semantics(const GenerationRequest& request,
                                                   const ServeOptions& server,
                                                   const ninfer::PromptCapabilities& capabilities) {
    ResolvedRequestSemantics result{
        .enable_thinking   = request.enable_thinking.value_or(server.enable_thinking),
        .reasoning_effort  = std::nullopt,
        .preserve_thinking = request.preserve_thinking.value_or(server.preserve_thinking),
        .schema_strict_defaulted =
            server.default_json_schema_strict && request.schema_strict_omitted,
    };
    const auto resolve_budget = [&] {
        if (request.thinking_token_budget && !result.enable_thinking) {
            invalid_prompt_option("thinking token budget requires enabled thinking",
                                  request.thinking_token_budget_param,
                                  "conflicting_template_option");
        }
        if (!result.enable_thinking && !capabilities.enable_thinking &&
            server.thinking_off_budget) {
            const std::uint32_t budget    = *server.thinking_off_budget;
            result.enable_thinking        = true;
            result.reasoning_effort       = ninfer::ReasoningEffort::Low;
            result.thinking_token_budget  = budget;
            result.hide_reasoning         = true;
            result.output_token_allowance = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(std::uint64_t{budget} + kReasoningFrameTokens,
                                        std::numeric_limits<std::uint32_t>::max()));
            return result;
        }
        if (result.enable_thinking) {
            result.thinking_token_budget = request.thinking_token_budget_specified
                                               ? request.thinking_token_budget
                                               : server.default_thinking_token_budget;
        }
        return result;
    };
    if (!request.reasoning_effort) { return resolve_budget(); }

    const RequestedReasoningEffort requested = *request.reasoning_effort;
    const bool enables_thinking              = requested != RequestedReasoningEffort::None;
    if (request.enable_thinking && *request.enable_thinking != enables_thinking) {
        invalid_prompt_option("reasoning effort conflicts with enable_thinking",
                              request.reasoning_effort_param, "conflicting_template_option");
    }
    result.enable_thinking = enables_thinking;

    if (requested == RequestedReasoningEffort::None) {
        if (!capabilities.enable_thinking && !server.thinking_off_budget) {
            invalid_prompt_option("the loaded chat template cannot disable thinking",
                                  request.reasoning_effort_param, "reasoning_effort_not_supported");
        }
        return resolve_budget();
    }

    switch (requested) {
    case RequestedReasoningEffort::Low:
        result.reasoning_effort = ninfer::ReasoningEffort::Low;
        break;
    case RequestedReasoningEffort::Medium:
        result.reasoning_effort = ninfer::ReasoningEffort::Medium;
        break;
    case RequestedReasoningEffort::High:
        result.reasoning_effort = ninfer::ReasoningEffort::High;
        break;
    case RequestedReasoningEffort::XHigh:
        result.reasoning_effort = ninfer::ReasoningEffort::XHigh;
        break;
    case RequestedReasoningEffort::Max:
        result.reasoning_effort = ninfer::ReasoningEffort::Max;
        break;
    case RequestedReasoningEffort::Minimal:
        invalid_prompt_option("reasoning effort '" +
                                  std::string(requested_reasoning_effort_name(requested)) +
                                  "' is not supported by the loaded chat template",
                              request.reasoning_effort_param, "reasoning_effort_not_supported");
    case RequestedReasoningEffort::None:
        break;
    }

    if (!capabilities.reasoning_effort.supports(result.reasoning_effort.value())) {
        invalid_prompt_option("reasoning effort '" +
                                  std::string(requested_reasoning_effort_name(requested)) +
                                  "' is not supported by the loaded chat template",
                              request.reasoning_effort_param, "reasoning_effort_not_supported");
    }
    return resolve_budget();
}

ninfer::PromptInput to_prompt_input(const GenerationRequest& request,
                                    const ResolvedRequestSemantics& semantics,
                                    const MediaAcquirer& acquire_media,
                                    std::string_view system_prepend) {
    ninfer::PromptInput input;
    input.messages.reserve(request.messages.size());
    for (const ChatTurn& turn : request.messages) {
        ninfer::ChatMessage message;
        message.role              = turn.role;
        message.reasoning_content = turn.reasoning_content;
        message.tool_call_id      = turn.tool_call_id;
        message.tool_calls.reserve(turn.tool_calls.size());
        for (const ToolCall& call : turn.tool_calls) {
            message.tool_calls.push_back(ninfer::ToolCall{call.id, call.name, call.arguments_json});
        }

        for (const ContentPart& part : turn.content) {
            if (part.kind == ContentKind::Text) {
                if (!message.parts.empty() && !part.text.empty() &&
                    message.parts.back().kind == ninfer::MessagePartKind::Text) {
                    ninfer::MessagePart newline;
                    newline.text = "\n";
                    message.parts.push_back(std::move(newline));
                }
                ninfer::MessagePart text;
                text.text = part.text;
                message.parts.push_back(std::move(text));
                continue;
            }
            if (part.kind == ContentKind::Image || part.kind == ContentKind::Video) {
                if (!acquire_media) {
                    throw std::logic_error("media acquisition callback is not configured");
                }
                ninfer::MessagePart media;
                media.kind  = ninfer::MessagePartKind::Media;
                media.media = acquire_media(part);
                message.parts.push_back(std::move(media));
                continue;
            }

            ApiError error;
            error.message = "content type '" + part.type_raw + "' is not supported";
            error.param   = "messages";
            error.code    = "modality_not_supported";
            throw ApiException(std::move(error));
        }
        input.messages.push_back(std::move(message));
    }

    input.options.add_generation_prompt = true;
    input.options.enable_thinking       = semantics.enable_thinking;
    input.options.reasoning_effort      = semantics.reasoning_effort;
    input.options.preserve_thinking     = semantics.preserve_thinking;
    input.options.add_vision_id         = false;
    input.options.tool_jsons            = prompt_tool_jsons(request);
    input.options.tool_choice           = prompt_tool_choice(request.tool_choice);
    input.options.output_constraint     = request.output_constraint;
    if (semantics.schema_strict_defaulted) {
        input.options.output_constraint.value().strict = true;
    }
    apply_leading_system_prepend(input.messages, system_prepend);
    return input;
}

ninfer::RequestOptions to_request_options(const GenerationRequest& request,
                                          const ServeOptions& server,
                                          const ResolvedRequestSemantics& semantics) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        static_cast<std::uint64_t>(request.max_tokens) + semantics.output_token_allowance,
        std::numeric_limits<std::uint32_t>::max()));
    options.execution.allow_prefix_reuse      = server.allow_prefix_reuse;
    options.execution.cache_write             = request.cache_write;
    options.execution.capture_context_checkpoint = request.capture_context_checkpoint;
    options.execution.sampling             = resolve_sampling_overrides(request.sampling, server);
    options.output.thinking_token_budget   = semantics.thinking_token_budget;
    options.output.raw                     = false;
    options.output.preserve_special_tokens = request.uses_tools() || request.has_tool_history();
    if (request.top_logprobs) {
        options.output.top_logprobs = static_cast<std::uint32_t>(*request.top_logprobs);
    }
    options.stop.strings.reserve(request.stop_strings.size());
    for (const std::string& stop : request.stop_strings) {
        if (!stop.empty()) {
            options.stop.strings.push_back(
                ninfer::StopString{.text              = stop,
                                   .channel           = ninfer::OutputChannel::Content,
                                   .include_in_output = false});
        }
    }
    return options;
}

const char* finish_reason_wire(ninfer::FinishReason reason) {
    switch (reason) {
    case ninfer::FinishReason::OutputLimit:
    case ninfer::FinishReason::ContextCapacity:
        return "length";
    case ninfer::FinishReason::None:
    case ninfer::FinishReason::StopToken:
    case ninfer::FinishReason::StopString:
    case ninfer::FinishReason::Cancelled:
        return "stop";
    }
    return "stop";
}

} // namespace ninfer::serve
