#include "serve/generation_service.h"

#include "product/media_acquire/acquire.h"
#include "serve/console_log.h"
#include "serve/request_log.h"
#include "serve/translate.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::serve {

struct RequestCapacity {
    explicit RequestCapacity(std::size_t limit) : maximum(limit) {}

    std::mutex mutex;
    std::size_t active = 0;
    const std::size_t maximum;
};

struct RequestLifetime {
    RequestLifetime(std::shared_ptr<RequestCapacity> owner,
                    std::chrono::steady_clock::time_point begin,
                    std::chrono::steady_clock::time_point limit)
        : capacity(std::move(owner)), started(begin), deadline(limit) {}

    ~RequestLifetime() {
        std::lock_guard lock(capacity->mutex);
        --capacity->active;
    }

    std::shared_ptr<RequestCapacity> capacity;
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point deadline;
};

struct MediaInputCapacity {
    std::mutex mutex;
    std::condition_variable cv;
    bool occupied = false;
};

struct MediaInputPermit {
    explicit MediaInputPermit(std::shared_ptr<MediaInputCapacity> owner)
        : capacity(std::move(owner)) {}

    ~MediaInputPermit() {
        {
            std::lock_guard lock(capacity->mutex);
            capacity->occupied = false;
        }
        capacity->cv.notify_one();
    }

    std::shared_ptr<MediaInputCapacity> capacity;
};

void reject_unavailable_context_checkpoint_capture(bool capture_requested, bool available) {
    if (!capture_requested || available) { return; }
    ApiError error;
    error.status = 400;
    error.type   = "invalid_request_error";
    error.code   = "context_checkpoint_unavailable";
    error.param  = "ninfer.capture_context_checkpoint";
    error.message =
        "capture_context_checkpoint requires a supported target, prefix reuse and --spec dflash";
    throw ApiException(std::move(error));
}

ApiError request_error_to_api_error(const ninfer::RequestError& exception) {
    ApiError error;
    error.param           = "messages";
    error.message         = exception.what();
    error.recovery        = exception.recovery();
    error.reasoning_limit = exception.reasoning_limit();
    switch (exception.kind()) {
    case ninfer::RequestErrorKind::CacheWriteConflict:
        error.status = 400;
        error.code   = "cache_write_conflict";
        error.param  = "ninfer.capture_context_checkpoint";
        break;
    case ninfer::RequestErrorKind::InvalidOutputConstraint:
        error.status = 400;
        error.code   = "invalid_output_constraint";
        error.param  = "response_format";
        break;
    case ninfer::RequestErrorKind::InvalidToolSchema:
        error.status = 400;
        error.code   = "invalid_tool_schema";
        error.param  = "tools";
        break;
    case ninfer::RequestErrorKind::ContextLengthExceeded:
        error.status = 400;
        error.code   = "context_length_exceeded";
        break;
    case ninfer::RequestErrorKind::MediaBudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case ninfer::RequestErrorKind::Overloaded:
        error.param.clear();
        error.status = 429;
        error.type   = "rate_limit_error";
        error.code   = "server_overloaded";
        break;
    case ninfer::RequestErrorKind::QueueTimeout:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case ninfer::RequestErrorKind::Unavailable:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "service_unavailable";
        break;
    case ninfer::RequestErrorKind::RecoveryExhausted:
        error.param.clear();
        error.status = 500;
        error.type   = "server_error";
        error.code   = "generation_recovery_exhausted";
        break;
    }
    return error;
}

namespace {

using Clock                              = std::chrono::steady_clock;
constexpr std::size_t kMaximumMediaItems = 16;

[[noreturn]] void throw_preparation_cancelled();

[[noreturn]] void throw_media_error(const ninfer::product::media_acquire::Error& exception) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    switch (exception.kind()) {
    case ninfer::product::media_acquire::ErrorKind::BudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case ninfer::product::media_acquire::ErrorKind::RemoteUnavailable:
        error.status = 502;
        error.type   = "server_error";
        error.code   = "media_fetch_failed";
        break;
    case ninfer::product::media_acquire::ErrorKind::RemoteTimeout:
        error.status = 504;
        error.type   = "server_error";
        error.code   = "media_fetch_timeout";
        break;
    case ninfer::product::media_acquire::ErrorKind::DeadlineExceeded:
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case ninfer::product::media_acquire::ErrorKind::Cancelled:
        throw_preparation_cancelled();
    }
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_invalid_input(const std::exception& exception,
                                      const char* code = "invalid_media") {
    ApiError error;
    error.status  = 400;
    error.param   = "messages";
    error.code    = code;
    error.message = exception.what();
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_preparation_cancelled() {
    ApiError error;
    error.status  = 499;
    error.type    = "request_cancelled";
    error.code    = "client_disconnected";
    error.message = "client disconnected during media preparation";
    throw ApiException(std::move(error));
}

ninfer::OwnedMedia acquire_media(const ContentPart& part, Clock::time_point deadline,
                                 const std::function<bool()>& is_cancelled,
                                 std::size_t& remaining_bytes) {
    if (remaining_bytes == 0) {
        throw_media_error(ninfer::product::media_acquire::Error(
            ninfer::product::media_acquire::ErrorKind::BudgetExceeded,
            "request media exceeds aggregate byte limit"));
    }
    ninfer::product::media_acquire::Policy policy;
    policy.max_bytes    = std::min(policy.max_bytes, remaining_bytes);
    policy.deadline     = deadline;
    policy.is_cancelled = is_cancelled;
    std::vector<std::uint8_t> source_bytes;
    try {
        source_bytes = ninfer::product::media_acquire::acquire_bytes(part.source, policy);
    } catch (const ninfer::product::media_acquire::Error& exception) {
        throw_media_error(exception);
    } catch (const std::invalid_argument& exception) { throw_invalid_input(exception); }

    remaining_bytes -= source_bytes.size();
    ninfer::OwnedMedia media;
    media.kind =
        part.kind == ContentKind::Image ? ninfer::MediaKind::Image : ninfer::MediaKind::Video;
    media.media_type = part.source.media_type;
    switch (part.source.kind) {
    case ninfer::product::media_acquire::SourceKind::Path:
    case ninfer::product::media_acquire::SourceKind::Url:
        media.source_name = part.source.value;
        break;
    case ninfer::product::media_acquire::SourceKind::Data:
        media.source_name = "inline-data";
        break;
    case ninfer::product::media_acquire::SourceKind::Bytes:
        media.source_name = "inline-bytes";
        break;
    }
    media.bytes = std::move(source_bytes);
    return media;
}

[[noreturn]] void throw_request_error(const ninfer::RequestError& exception,
                                      std::string_view constraint_param = "response_format") {
    auto error = request_error_to_api_error(exception);
    if (exception.kind() == ninfer::RequestErrorKind::InvalidOutputConstraint) {
        error.param = constraint_param;
    }
    throw ApiException(std::move(error));
}

void check_preparation_control(Clock::time_point deadline,
                               const std::function<bool()>& is_cancelled) {
    if (is_cancelled && is_cancelled()) { throw_preparation_cancelled(); }
    if (Clock::now() >= deadline) {
        throw_request_error(ninfer::RequestError(RequestErrorKind::QueueTimeout,
                                                 "inference request expired during preparation"));
    }
}

// Resolves Engine token ids to the byte strings the wire formats report.
std::vector<TokenLogprobEntry> to_logprob_entries(const ninfer::Engine& engine,
                                                  std::span<const ninfer::TokenLogprob> records) {
    std::vector<TokenLogprobEntry> entries;
    entries.reserve(records.size());
    for (const ninfer::TokenLogprob& record : records) {
        TokenLogprobEntry entry{.bytes   = engine.token_bytes(record.token),
                                .logprob = static_cast<double>(record.logprob),
                                .top     = {}};
        entry.top.reserve(record.top_count);
        for (const ninfer::TokenAlternative& alternative : record.alternatives()) {
            entry.top.push_back(
                TokenLogprobAlternative{.bytes   = engine.token_bytes(alternative.token),
                                        .logprob = static_cast<double>(alternative.logprob)});
        }
        entries.push_back(std::move(entry));
    }
    return entries;
}

class ServiceOutputSink final : public ninfer::OutputSink {
public:
    ServiceOutputSink(const ninfer::Engine& engine, const StreamSink* sink,
                      std::uint64_t request_id, bool hide_reasoning,
                      std::function<void(const ninfer::RecoveryEvent&)> on_recovery)
        : engine_(engine), sink_(sink), request_id_(request_id), hide_reasoning_(hide_reasoning),
          on_recovery_(std::move(on_recovery)) {}

    void recovery_event(const ninfer::RecoveryEvent& event) override {
        write_console_log(event.kind == ninfer::RecoveryEventKind::Exhausted
                              ? ConsoleLogLevel::Warning
                              : ConsoleLogLevel::Info,
                          format_recovery_event(request_id_, event));
        if (on_recovery_) { on_recovery_(event); }
    }

    // The wire formats report logprobs for content only, so reasoning records stop here.
    void publish(ninfer::OutputDelta delta) override {
        if (sink_ == nullptr) { return; }
        if (delta.channel == ninfer::OutputChannel::Reasoning) {
            if (!hide_reasoning_ && !delta.text.empty() && sink_->on_reasoning) {
                sink_->on_reasoning(delta.text);
            }
        } else if (!delta.text.empty() || !delta.logprobs.empty()) {
            publish_content(delta.text, to_logprob_entries(engine_, delta.logprobs));
        }
    }

    std::size_t content_bytes() const noexcept { return content_bytes_; }

private:
    void publish_content(const std::string& text, std::span<const TokenLogprobEntry> logprobs) {
        if (!sink_->on_content) { return; }
        sink_->on_content(text, logprobs);
        content_bytes_ += text.size();
    }

    const ninfer::Engine& engine_;
    const StreamSink* sink_    = nullptr;
    std::uint64_t request_id_  = 0;
    bool hide_reasoning_       = false;
    std::size_t content_bytes_ = 0;
    std::function<void(const ninfer::RecoveryEvent&)> on_recovery_;
};

} // namespace

GenerationService::GenerationService(ServeOptions options, LoadProgress load_progress)
    : options_(std::move(options)) {
    ninfer::EngineOptions engine_options;
    engine_options.artifact_path              = options_.artifact_path;
    engine_options.device                     = options_.device;
    engine_options.max_context                = options_.max_context;
    engine_options.kv_capacity                = options_.kv_capacity;
    engine_options.kv_idle_timeout            = options_.kv_idle_timeout;
    engine_options.kv_idle_headroom           = options_.kv_idle_headroom;
    engine_options.kv_expert_floor            = options_.kv_expert_floor;
    engine_options.kv_idle_floor_timeout      = options_.kv_idle_floor_timeout;
    engine_options.kv_idle_tool_timeout       = options_.kv_idle_tool_timeout;
    engine_options.kv_idle_log_path           = options_.kv_idle_log_path.value_or("");
    engine_options.kv_idle_log_required       = options_.kv_idle_log_required;
    engine_options.kv_ram_capacity_bytes      = options_.kv_ram_capacity_bytes;
    engine_options.kv_ram_system_prompts      = options_.kv_ram_system_prompts;
    engine_options.kv_disk_capacity_bytes     = options_.kv_disk_capacity_bytes;
    engine_options.kv_disk_location           = options_.kv_disk_location;
    engine_options.kv_disk_compress           = options_.kv_disk_compress;
    engine_options.context_checkpoint_marks   = options_.context_checkpoint_marks;
    engine_options.max_concurrency            = options_.max_concurrency;
    engine_options.generation_recovery        = options_.generation_recovery;
    engine_options.max_pending_requests       = options_.max_pending_requests;
    engine_options.pending_timeout_ms         = options_.pending_timeout_ms;
    engine_options.prefill_chunk              = options_.prefill_chunk;
    engine_options.observe_serving            = true;
    engine_options.observe_prefill_steps      = !options_.request_log_jsonl.empty();
    engine_options.mixed_forward              = options_.mixed_forward;
    engine_options.prefill_overlap            = options_.prefill_overlap;
    engine_options.prefill_overlap_sms        = options_.prefill_overlap_sms;
    engine_options.prefill_overlap_min_tokens = options_.prefill_overlap_min_tokens;
    engine_options.prefill_helper_yields      = options_.prefill_helper_yields;
    engine_options.mixed_forward_rounds       = options_.mixed_forward_rounds;
    engine_options.mixed_forward_min_tokens   = options_.mixed_forward_min_tokens;
    engine_options.kv_cache                   = options_.kv_cache;
    engine_options.sage_attn                  = options_.sage_attn;
    engine_options.keep_frac                  = options_.keep_frac;
    engine_options.xattn_tau                  = options_.xattn_tau;
    engine_options.enable_vision              = options_.enable_vision;
    engine_options.use_cuda_graph             = options_.use_cuda_graph;
    engine_options.speculative                = options_.speculative;
    engine_options.ngram_table_path           = options_.ngram_table_path;
    engine_options.ngram_ram_capacity_bytes   = options_.ngram_ram_capacity_bytes;
    engine_options.expert_ram_capacity_bytes  = options_.expert_ram_capacity_bytes;
    engine_options.expert_route_profile_path  = options_.expert_route_profile_path;
    engine_options.speculation_log_path       = options_.speculation_log_path;
    engine_options.expert_helper_pci          = options_.expert_helper_pci;
    engine_options.expert_helper_dispatch     = options_.expert_helper_dispatch;
    engine_options.expert_helper_return       = options_.expert_helper_return;
    engine_options.routed_prepare             = options_.routed_prepare;
    engine_options.expert_counts_path         = options_.expert_counts_path;
    engine_options.expert_mirror_any          = options_.expert_mirror_any;
    engine_options.output_head                = options_.output_head;
    engine_options.expert_counts_history_path = options_.expert_counts_history_path;
    engine_options.expert_residency           = options_.expert_residency;
    engine_options.qsa_select_budget          = options_.qsa_select_budget;
    engine_options.expert_prefill_activation  = options_.expert_prefill_activation;
    engine_options.load_progress              = std::move(load_progress);
    engine_              = std::make_unique<ninfer::Engine>(std::move(engine_options));
    prompt_capabilities_ = engine_->prompt_capabilities();
    if (options_.thinking_off_budget && prompt_capabilities_.enable_thinking) {
        throw std::invalid_argument(
            "--thinking-off-budget requires a model whose chat template cannot disable thinking");
    }
    if (options_.default_json_schema_strict && !prompt_capabilities_.schema_enforcement_optional) {
        throw std::invalid_argument("--default-json-schema-strict requires a model that enforces a "
                                    "JSON schema only when it is strict");
    }
    request_capacity_ = std::make_shared<RequestCapacity>(
        static_cast<std::size_t>(options_.max_concurrency) + options_.max_pending_requests);
    media_input_capacity_ = std::make_shared<MediaInputCapacity>();
}

std::shared_ptr<RequestLifetime> GenerationService::acquire_request_lifetime() const {
    const auto started = Clock::now();
    {
        std::lock_guard lock(request_capacity_->mutex);
        if (request_capacity_->active >= request_capacity_->maximum) {
            throw_request_error(ninfer::RequestError(RequestErrorKind::Overloaded,
                                                     "inference request queue is full"));
        }
        ++request_capacity_->active;
    }
    try {
        return std::make_shared<RequestLifetime>(
            request_capacity_, started,
            started + std::chrono::milliseconds(options_.pending_timeout_ms));
    } catch (...) {
        std::lock_guard lock(request_capacity_->mutex);
        --request_capacity_->active;
        throw;
    }
}

HostInputLease
GenerationService::acquire_media_input(Clock::time_point deadline,
                                       const std::function<bool()>& is_cancelled) const {
    std::unique_lock lock(media_input_capacity_->mutex);
    while (media_input_capacity_->occupied) {
        if (is_cancelled && is_cancelled()) { throw_preparation_cancelled(); }
        const Clock::time_point now = Clock::now();
        if (now >= deadline) {
            throw_request_error(ninfer::RequestError(
                RequestErrorKind::QueueTimeout,
                "inference request expired while waiting for media preparation"));
        }
        media_input_capacity_->cv.wait_until(
            lock, std::min(deadline, now + std::chrono::milliseconds(10)));
    }
    if (is_cancelled && is_cancelled()) { throw_preparation_cancelled(); }
    if (Clock::now() >= deadline) {
        throw_request_error(
            ninfer::RequestError(RequestErrorKind::QueueTimeout,
                                 "inference request expired while waiting for media preparation"));
    }

    media_input_capacity_->occupied = true;
    lock.unlock();
    try {
        auto permit = std::make_shared<MediaInputPermit>(media_input_capacity_);
        return HostInputLease(std::static_pointer_cast<void>(std::move(permit)));
    } catch (...) {
        {
            std::lock_guard capacity_lock(media_input_capacity_->mutex);
            media_input_capacity_->occupied = false;
        }
        media_input_capacity_->cv.notify_one();
        throw;
    }
}

std::size_t GenerationService::in_flight_requests() const {
    std::lock_guard lock(request_capacity_->mutex);
    return request_capacity_->active;
}

PreparedRequest GenerationService::prepare(const GenerationRequest& request,
                                           std::function<bool()> is_cancelled,
                                           std::uint64_t observation_id) const {
    if (!request.cache_write && request.capture_context_checkpoint) {
        throw_request_error(
            ninfer::RequestError(ninfer::RequestErrorKind::CacheWriteConflict,
                                 "capture_context_checkpoint=true requires cache_write=true "
                                 "because it creates a retained context checkpoint."));
    }
    reject_unavailable_context_checkpoint_capture(
        request.capture_context_checkpoint,
        engine_->context_checkpoint_capture_available(options_.allow_prefix_reuse));
    const ResolvedRequestSemantics semantics =
        resolve_request_semantics(request, options_, prompt_capabilities_);
    PreparedRequest prepared;
    ninfer::RequestOptions request_options     = to_request_options(request, options_, semantics);
    request_options.observation_id             = observation_id;
    prepared.include_usage                     = request.include_usage;
    prepared.tool_capable                      = request.uses_tools();
    prepared.tool_name_max_length              = request.tool_name_max_length;
    prepared.thinking_token_budget             = semantics.thinking_token_budget;
    prepared.enable_thinking                   = semantics.enable_thinking;
    prepared.preserve_thinking                 = semantics.preserve_thinking;
    prepared.hide_reasoning                    = semantics.hide_reasoning;
    prepared.output_token_allowance            = semantics.output_token_allowance;
    prepared.schema_strict_defaulted           = semantics.schema_strict_defaulted;
    prepared.preserve_thinking_semantic_change = request.preserve_thinking_semantic_change;
    const std::size_t media_items              = request.media_item_count();
    const bool request_has_media               = media_items != 0;
    if (request_has_media && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    if (media_items > kMaximumMediaItems) {
        throw_request_error(ninfer::RequestError(RequestErrorKind::MediaBudgetExceeded,
                                                 "request exceeds the 16-item media limit"));
    }
    prepared.lifetime = acquire_request_lifetime();
    HostInputLease host_input;
    if (request_has_media) {
        const Clock::time_point wait_started = Clock::now();
        host_input = acquire_media_input(prepared.lifetime->deadline, is_cancelled);
        prepared.media_wait_seconds =
            std::chrono::duration<double>(Clock::now() - wait_started).count();
    }

    try {
        std::size_t remaining_media_bytes = options_.max_request_bytes;
        ninfer::PromptInput input         = to_prompt_input(
            request, semantics,
            [&](const ContentPart& part) {
                const Clock::time_point fetch_started = Clock::now();
                auto media = acquire_media(part, prepared.lifetime->deadline, is_cancelled,
                                           remaining_media_bytes);
                prepared.media_fetch_seconds +=
                    std::chrono::duration<double>(Clock::now() - fetch_started).count();
                return media;
            },
            options_.system_prepend);
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        ninfer::PreparedPrompt prompt = engine_->prepare(std::move(input));
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        prepared.prompt_tokens = static_cast<int>(prompt.summary().prompt_tokens);
        prepared.prepare_seconds =
            std::chrono::duration<double>(Clock::now() - prepared.lifetime->started).count();
        prepared.prepare_cpu_seconds =
            std::max(0.0, prepared.prepare_seconds - prepared.media_wait_seconds -
                              prepared.media_fetch_seconds);
        const ninfer::OutputDelivery delivery = request.stream
                                                    ? ninfer::OutputDelivery::Streaming
                                                    : ninfer::OutputDelivery::TerminalOnly;
        prepared.generation =
            engine_->submit(std::move(prompt), std::move(request_options), delivery,
                            prepared.lifetime->deadline, std::move(host_input));
        prepared.sampling = prepared.generation.resolved_sampling();
    } catch (const ApiException&) { throw; } catch (const ninfer::RequestError& exception) {
        throw_request_error(exception, request.output_constraint_param);
    } catch (const std::invalid_argument& exception) { throw_invalid_input(exception); }
    return prepared;
}

int GenerationService::count_prompt_tokens(const GenerationRequest& request,
                                           std::function<bool()> is_cancelled) const {
    const std::size_t media_items = request.media_item_count();
    const bool request_has_media  = media_items != 0;
    if (request_has_media && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    if (media_items > kMaximumMediaItems) {
        throw_request_error(ninfer::RequestError(RequestErrorKind::MediaBudgetExceeded,
                                                 "request exceeds the 16-item media limit"));
    }
    const Clock::time_point deadline =
        Clock::now() + std::chrono::milliseconds(options_.pending_timeout_ms);
    const ResolvedRequestSemantics semantics =
        resolve_request_semantics(request, options_, prompt_capabilities_);
    HostInputLease host_input;
    if (request_has_media) { host_input = acquire_media_input(deadline, is_cancelled); }
    try {
        std::size_t remaining_media_bytes = options_.max_request_bytes;
        ninfer::PromptInput input         = to_prompt_input(
            request, semantics,
            [&](const ContentPart& part) {
                return acquire_media(part, deadline, is_cancelled, remaining_media_bytes);
            },
            options_.system_prepend);
        check_preparation_control(deadline, is_cancelled);
        const int prompt_tokens = static_cast<int>(engine_->count_tokens(std::move(input)));
        check_preparation_control(deadline, is_cancelled);
        return prompt_tokens;
    } catch (const ApiException&) { throw; } catch (const ninfer::RequestError& exception) {
        throw_request_error(exception, request.output_constraint_param);
    } catch (const std::invalid_argument& exception) { throw_invalid_input(exception); }
}

GenerationOutcome
GenerationService::run(PreparedRequest& prepared, std::uint64_t request_id, const StreamSink* sink,
                       std::function<bool()> is_cancelled,
                       std::function<void(const ninfer::RecoveryEvent&)> on_recovery) {
    ServiceOutputSink output_sink(*engine_, sink, request_id, prepared.hide_reasoning,
                                  std::move(on_recovery));
    ninfer::OutputSink* public_sink = &output_sink;
    ninfer::CancellationView cancellation;
    if (is_cancelled || (sink != nullptr && sink->is_cancelled)) {
        cancellation = ninfer::CancellationView([external = std::move(is_cancelled), sink]() {
            return (external && external()) ||
                   (sink != nullptr && sink->is_cancelled && sink->is_cancelled());
        });
    }

    ninfer::GenerationResult result;
    try {
        result = prepared.generation.wait(public_sink, cancellation);
    } catch (const ninfer::RequestError& exception) { throw_request_error(exception); }
    GenerationOutcome outcome;
    outcome.text = std::move(result.content);
    if (!prepared.hide_reasoning) { outcome.reasoning = std::move(result.reasoning); }
    outcome.content_logprobs        = to_logprob_entries(*engine_, result.content_logprobs);
    outcome.prompt_tokens           = static_cast<int>(result.prompt.prompt_tokens);
    outcome.completion_tokens       = static_cast<int>(result.generated_token_ids.size());
    outcome.reasoning_tokens        = static_cast<int>(result.reasoning_tokens);
    outcome.finish_reason           = result.finish_reason;
    outcome.metrics.recovery        = result.recovery;
    outcome.metrics.reasoning_limit = result.reasoning_limit;

    outcome.metrics.prepare_seconds               = prepared.prepare_seconds;
    outcome.metrics.prepare_cpu_seconds           = prepared.prepare_cpu_seconds;
    outcome.metrics.media_wait_seconds            = prepared.media_wait_seconds;
    outcome.metrics.media_fetch_seconds           = prepared.media_fetch_seconds;
    outcome.metrics.queued_seconds                = result.timings.queued_seconds;
    outcome.metrics.queue_wait                    = result.timings.queue_wait;
    outcome.metrics.prefill_steps                 = result.timings.prefill_steps;
    outcome.metrics.admission_setup_seconds       = result.timings.admission_setup_seconds;
    outcome.metrics.resident_prefix_setup_seconds = result.timings.resident_prefix_setup_seconds;
    outcome.metrics.first_token_setup_seconds     = result.timings.first_token_setup_seconds;
    outcome.metrics.copy_hold_seconds             = result.timings.copy_hold_seconds;
    outcome.metrics.ttft_seconds =
        prepared.prepare_seconds +
        std::max(0.0, result.timings.first_token_seconds - result.timings.prepare_seconds);
    outcome.metrics.vision_seconds        = result.timings.vision_seconds;
    outcome.metrics.prefill_seconds       = result.timings.prefill_seconds;
    outcome.metrics.prefill_tail_tok_s    = result.timings.prefill_tail_tok_s;
    outcome.metrics.prefill_tail_window_s = result.timings.prefill_tail_window_s;
    outcome.metrics.decode_seconds        = result.timings.decode_seconds;
    outcome.metrics.total_seconds =
        prepared.prepare_seconds +
        std::max(0.0, result.timings.total_seconds - result.timings.prepare_seconds);
    outcome.metrics.prefix_cache_hit_tokens            = result.reused_prompt_tokens;
    outcome.metrics.system_prompt_cache_hit_tokens     = result.system_prompt_cache_hit_tokens;
    outcome.metrics.prefix_reuse_path                  = result.prefix_reuse_path;
    outcome.metrics.prefix_reuse_source                = result.prefix_reuse_source;
    outcome.metrics.captured_context_checkpoint_tokens = result.captured_context_checkpoint_tokens;
    outcome.metrics.restored_context_checkpoint_tokens = result.restored_context_checkpoint_tokens;
    outcome.metrics.kv_ram_save_seconds                = result.kv_ram_save_seconds;
    outcome.metrics.kv_ram_load_seconds                = result.kv_ram_load_seconds;
    outcome.metrics.kv_disk_save_seconds               = result.kv_disk_save_seconds;
    outcome.metrics.kv_disk_load_seconds               = result.kv_disk_load_seconds;
    outcome.metrics.kv_disk_h2d_seconds                = result.kv_disk_h2d_seconds;
    outcome.metrics.speculative_backend                = result.speculative.backend;
    outcome.metrics.speculative_draft_window           = result.speculative.draft_window;
    outcome.metrics.speculative_rounds                 = result.speculative.rounds;
    outcome.metrics.speculative_draft_tokens           = result.speculative.drafted_tokens;
    outcome.metrics.speculative_accepted_tokens        = result.speculative.accepted_tokens;
    outcome.metrics.speculative_fallback_steps         = result.speculative.fallback_steps;
    outcome.metrics.speculative_accepted_per_position =
        std::move(result.speculative.accepted_per_position);
    outcome.metrics.speculative_live_draft_tokens = result.speculative.live_draft_tokens;
    outcome.metrics.speculative_p_less_draft_temperature =
        result.speculative.p_less_draft_temperature;
    outcome.metrics.speculative_rounds_per_draft = std::move(result.speculative.rounds_per_draft);

    for (auto& call : result.tool_calls) {
        outcome.tool_calls.push_back(ToolCall{.id             = std::move(call.id),
                                              .name           = std::move(call.name),
                                              .arguments_json = std::move(call.arguments_json)});
    }
    if (!prepared.tool_capable) {
        if (std::all_of(
                result.undeclared_tool_call_names.begin(), result.undeclared_tool_call_names.end(),
                [&](const auto& name) { return name.size() <= prepared.tool_name_max_length; })) {
            outcome.ignored_qwen_tool_call_names = std::move(result.undeclared_tool_call_names);
        }
    }
    outcome.streamed_content_bytes = output_sink.content_bytes();
    return outcome;
}

void GenerationService::warmup() {
    try {
        GenerationRequest request;
        ChatTurn turn;
        turn.role = ChatRole::User;
        ContentPart content;
        content.kind     = ContentKind::Text;
        content.text     = "hi";
        content.type_raw = "text";
        turn.content.push_back(std::move(content));
        request.messages.push_back(std::move(turn));
        request.max_tokens       = 4;
        request.max_tokens_set   = true;
        PreparedRequest prepared = prepare(request);
        run(prepared, 0, nullptr);
    } catch (const std::exception& exception) {
        write_console_log(ConsoleLogLevel::Warning,
                          std::string("warmup failed (continuing): ") + exception.what());
    }
}

} // namespace ninfer::serve
