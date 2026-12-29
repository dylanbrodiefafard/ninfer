#pragma once

// Adapter between the wire-independent protocol request and the public engine API.

#include "ninfer/types.h"
#include "serve/request.h"
#include "serve/serve_options.h"

#include <functional>
#include <string_view>

namespace ninfer::serve {

// Media acquisition is a product-layer concern. Translation preserves part order
// and asks the caller to turn each wire source into owning bytes before the
// target frontend sees it.
using MediaAcquirer = std::function<ninfer::OwnedMedia(const ContentPart&)>;

struct ResolvedRequestSemantics {
    bool enable_thinking = true;
    std::optional<ninfer::ReasoningEffort> reasoning_effort;
    bool preserve_thinking = false;
    std::optional<std::uint32_t> thinking_token_budget;
    // Set when the request disabled thinking and ServeOptions::thinking_off_budget replaced that
    // with capped low-effort thinking: the reply omits the reasoning, and the Engine's output limit
    // exceeds the request's by output_token_allowance.
    bool hide_reasoning                  = false;
    std::uint32_t output_token_allowance = 0;
    // The request's JSON schema is enforced because ServeOptions::default_json_schema_strict fills
    // in its omitted `strict`.
    bool schema_strict_defaulted = false;
};

ResolvedRequestSemantics resolve_request_semantics(const GenerationRequest& request,
                                                   const ServeOptions& server,
                                                   const ninfer::PromptCapabilities& capabilities);

ninfer::PromptInput to_prompt_input(const GenerationRequest& request,
                                    const ResolvedRequestSemantics& semantics,
                                    const MediaAcquirer& acquire_media,
                                    std::string_view system_prepend = {});

// Build public request options (output budget, thinking, stop policy, sampler). The
// sampler is resolved from the request's SamplingParams over the server defaults;
// --greedy on the server forces exact argmax regardless of the request.
ninfer::RequestOptions to_request_options(const GenerationRequest& request,
                                          const ServeOptions& server,
                                          const ResolvedRequestSemantics& semantics);

// Map an internal finish reason onto the OpenAI wire value. Cancelled maps to
// "stop" (a disconnected client is not an error state on the wire).
const char* finish_reason_wire(ninfer::FinishReason reason);

} // namespace ninfer::serve
