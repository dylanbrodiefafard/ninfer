#pragma once

// Product-side adapter between HTTP protocol requests and the public NInfer
// engine. It owns one Engine and keeps protocol concerns (aliases, usage,
// streaming callbacks, and typed tool-call protocol translation) outside the target package.

#include "ninfer/engine.h"
#include "serve/request.h"
#include "serve/serve_options.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::serve {

struct RequestLifetime;
struct RequestCapacity;
struct MediaInputCapacity;

struct GenerationMetrics {
    ninfer::ReasoningLimitStats reasoning_limit;
    ninfer::GenerationRecoveryStats recovery;
    double prepare_seconds       = 0.0;
    double ttft_seconds          = 0.0;
    double vision_seconds        = 0.0;
    double prefill_seconds       = 0.0;
    double prefill_tail_tok_s    = 0.0;
    double prefill_tail_window_s = 0.0;
    double decode_seconds        = 0.0;
    double total_seconds         = 0.0;

    SpeculativeBackend speculative_backend    = SpeculativeBackend::None;
    std::uint32_t speculative_draft_window    = 0;
    std::uint64_t speculative_rounds          = 0;
    std::uint64_t speculative_draft_tokens    = 0;
    std::uint64_t speculative_accepted_tokens = 0;
    std::uint64_t speculative_fallback_steps  = 0;
    std::vector<std::uint64_t> speculative_accepted_per_position;
    std::uint32_t speculative_live_draft_tokens = 0;
    float speculative_p_less_draft_temperature  = 0.0F;
    std::vector<std::uint64_t> speculative_rounds_per_draft;
    std::uint32_t prefix_cache_hit_tokens            = 0;
    std::uint32_t system_prompt_cache_hit_tokens     = 0;
    ninfer::PrefixReusePath prefix_reuse_path        = ninfer::PrefixReusePath::FullReset;
    ninfer::PrefixReuseSource prefix_reuse_source    = ninfer::PrefixReuseSource::None;
    std::uint32_t captured_context_checkpoint_tokens = 0;
    std::uint32_t restored_context_checkpoint_tokens = 0;
    double kv_ram_save_seconds                       = 0;
    double kv_ram_load_seconds                       = 0;
    double kv_disk_save_seconds                      = 0;
    double kv_disk_load_seconds                      = 0;
    double kv_disk_h2d_seconds                       = 0;
    double prepare_cpu_seconds                       = 0;
    double media_wait_seconds                        = 0;
    double media_fetch_seconds                       = 0;
    double queued_seconds                            = 0;
    double copy_hold_seconds                         = 0;
    ninfer::QueueWaitSeconds queue_wait;
    std::uint32_t prefill_steps          = 0;
    double admission_setup_seconds       = 0.0;
    double resident_prefix_setup_seconds = 0.0;
    double first_token_setup_seconds     = 0.0;
    // HTTP handler clock minus engine e2e. Set by the HTTP layer, not the Engine.
    double http_tail_seconds = 0;
};

struct GenerationOutcome {
    std::string text;
    std::string reasoning;
    std::vector<ToolCall> tool_calls;
    // Set when the model emitted parseable Qwen <tool_call> markup but the request
    // was not tool-capable. The markup stays in `text`; serve logs a warning.
    std::vector<std::string> ignored_qwen_tool_call_names;
    // One entry per content token, in order, when the request asked for logprobs. Entries are
    // token-aligned: a token trimmed from `text` by a stop string still has its entry.
    std::vector<TokenLogprobEntry> content_logprobs;
    int prompt_tokens                  = 0;
    int completion_tokens              = 0;
    int reasoning_tokens               = 0;
    std::size_t streamed_content_bytes = 0;
    ninfer::FinishReason finish_reason = ninfer::FinishReason::OutputLimit;
    GenerationMetrics metrics;
};

struct StreamSink {
    // `logprobs` holds the content tokens committed with this delta when the request asked for
    // them; such a delta may carry tokens and no text while text is held back.
    std::function<void(const std::string& delta_text, std::span<const TokenLogprobEntry> logprobs)>
        on_content;
    std::function<void(const std::string& delta_text)> on_reasoning;
    std::function<bool()> is_cancelled;
};

// Translate Engine request failures into the shared protocol-neutral HTTP error contract.
ApiError request_error_to_api_error(const ninfer::RequestError& exception);

// HTTP 400 owner for capture_context_checkpoint on a server that cannot pin.
// Throws before Engine submit. No-op when capture is not requested, or when
// the Engine reports target, prefix-reuse and DFlash support.
void reject_unavailable_context_checkpoint_capture(bool capture_requested, bool available);

// Preparation ends by synchronously submitting the owning prompt to the Engine FIFO. The returned
// request keeps its ingress/response lifetime reservation until the HTTP response is released and
// is consumed exactly once by run().
struct PreparedRequest {
    ninfer::GenerationHandle generation;
    ninfer::ResolvedSamplingParameters sampling;
    double prepare_seconds           = 0.0;
    double prepare_cpu_seconds       = 0.0;
    double media_wait_seconds        = 0.0;
    double media_fetch_seconds       = 0.0;
    int prompt_tokens                = 0;
    bool include_usage               = false;
    bool tool_capable                = false;
    std::size_t tool_name_max_length = 64;
    std::optional<std::uint32_t> thinking_token_budget;
    bool enable_thinking                   = true;
    bool preserve_thinking                 = false;
    bool preserve_thinking_semantic_change = false;
    // ResolvedRequestSemantics' fields of the same names.
    bool hide_reasoning                  = false;
    std::uint32_t output_token_allowance = 0;
    bool schema_strict_defaulted         = false;
    std::shared_ptr<RequestLifetime> lifetime;
};

class GenerationService {
public:
    explicit GenerationService(ServeOptions options, LoadProgress load_progress = {});

    [[nodiscard]] const ServeOptions& options() const noexcept { return options_; }

    [[nodiscard]] ninfer::LoadSummary load_summary() const { return engine_->load_summary(); }

    [[nodiscard]] ninfer::MemorySummary memory_summary() const { return engine_->memory_summary(); }

    [[nodiscard]] bool available() const { return engine_->available(); }

    [[nodiscard]] ninfer::RuntimeStats runtime_stats() const { return engine_->runtime_stats(); }

    [[nodiscard]] ninfer::PrefillChunkUpdate set_prefill_chunk(std::uint32_t tokens) {
        return engine_->set_prefill_chunk(tokens);
    }

    [[nodiscard]] std::uint32_t effective_prefill_chunk() const {
        return engine_->effective_prefill_chunk();
    }

    [[nodiscard]] std::vector<ninfer::PrefillStepObservation> take_prefill_steps() {
        return engine_->take_prefill_steps();
    }

    [[nodiscard]] ninfer::ServingLatency take_serving_latency() {
        return engine_->take_serving_latency();
    }

    [[nodiscard]] std::size_t in_flight_requests() const;

    [[nodiscard]] ninfer::ModelSamplingDefaults sampling_defaults() const {
        return engine_->sampling_defaults();
    }

    [[nodiscard]] PreparedRequest prepare(const GenerationRequest& request,
                                          std::function<bool()> is_cancelled = {},
                                          std::uint64_t observation_id       = 0) const;
    [[nodiscard]] int count_prompt_tokens(const GenerationRequest& request,
                                          std::function<bool()> is_cancelled = {}) const;

    // Consumes prepared.generation. A PreparedRequest is single-use.
    GenerationOutcome run(PreparedRequest& prepared, std::uint64_t request_id,
                          const StreamSink* sink, std::function<bool()> is_cancelled = {},
                          std::function<void(const ninfer::RecoveryEvent&)> on_recovery = {});

    void warmup();

private:
    [[nodiscard]] std::shared_ptr<RequestLifetime> acquire_request_lifetime() const;
    [[nodiscard]] HostInputLease
    acquire_media_input(std::chrono::steady_clock::time_point deadline,
                        const std::function<bool()>& is_cancelled) const;

    ServeOptions options_;
    std::unique_ptr<ninfer::Engine> engine_;
    ninfer::PromptCapabilities prompt_capabilities_;
    std::shared_ptr<RequestCapacity> request_capacity_;
    std::shared_ptr<MediaInputCapacity> media_input_capacity_;
};

} // namespace ninfer::serve
