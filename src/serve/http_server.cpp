#include "serve/http_server.h"
#include "serve/json_input.h"
#include "serve/metrics.h"

#include "serve/anthropic_schema.h"
#include "serve/console_log.h"
#include "serve/openai_schema.h"
#include "serve/request_log.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::serve {
void configure_worker_pool(httplib::Server& server, const ServeOptions& options) {
    const std::size_t worker_count = static_cast<std::size_t>(options.max_concurrency) +
                                     options.max_pending_requests + kHttpConnectionReserve;
    server.new_task_queue          = [worker_count] {
        return new httplib::ThreadPool(worker_count, worker_count);
    };
}

void handle_health(bool available, httplib::Response& response) {
    response.status = available ? 200 : 503;
    response.set_content(
        nlohmann::ordered_json{{"status", available ? "ok" : "unavailable"}}.dump(),
        "application/json");
}

namespace {

constexpr char kPrefillChunkPath[] = "/internal/prefill-chunk";

struct StreamingRequest {
    explicit StreamingRequest(PreparedRequest request) : prepared(std::move(request)) {}

    PreparedRequest prepared;
    std::atomic<bool> cancelled{false};
    bool started = false;
};

class ClientDisconnected final : public std::exception {
public:
    [[nodiscard]] const char* what() const noexcept override { return "client disconnected"; }
};

void write_stream_item(httplib::DataSink& sink, StreamingRequest& request,
                       const std::string& item) {
    if (request.cancelled.load(std::memory_order_acquire) ||
        (sink.is_writable && !sink.is_writable()) || !sink.write(item.data(), item.size())) {
        request.cancelled.store(true, std::memory_order_release);
        throw ClientDisconnected();
    }
}

void set_owned_content(httplib::Response& response, std::string body,
                       std::shared_ptr<RequestLifetime> lifetime) {
    response.set_content(std::move(body), "application/json");
    response.hold_resource(std::move(lifetime));
}

CompletionTimings completion_timings_from_outcome(const GenerationOutcome& outcome) {
    CompletionTimings timings = make_completion_timings(
        outcome.prompt_tokens, outcome.completion_tokens, outcome.metrics.prefill_seconds,
        outcome.metrics.decode_seconds, static_cast<int>(outcome.metrics.speculative_draft_tokens),
        static_cast<int>(outcome.metrics.speculative_accepted_tokens),
        outcome.metrics.prefill_tail_tok_s, outcome.metrics.prefill_tail_window_s,
        outcome.metrics.prefix_cache_hit_tokens, outcome.metrics.recovery);
    timings.prefix_reuse_path                  = outcome.metrics.prefix_reuse_path;
    timings.prefix_reuse_source                = outcome.metrics.prefix_reuse_source;
    timings.captured_context_checkpoint_tokens = outcome.metrics.captured_context_checkpoint_tokens;
    timings.restored_context_checkpoint_tokens = outcome.metrics.restored_context_checkpoint_tokens;
    timings.ttft_ms                            = outcome.metrics.ttft_seconds * 1000.0;
    timings.reasoning_tokens                   = outcome.reasoning_tokens;
    timings.kv_ram_save_ms                     = outcome.metrics.kv_ram_save_seconds * 1000.0;
    timings.kv_ram_load_ms                     = outcome.metrics.kv_ram_load_seconds * 1000.0;
    timings.kv_disk_save_ms                    = outcome.metrics.kv_disk_save_seconds * 1000.0;
    timings.kv_disk_load_ms                    = outcome.metrics.kv_disk_load_seconds * 1000.0;
    timings.kv_disk_h2d_ms                     = outcome.metrics.kv_disk_h2d_seconds * 1000.0;
    return timings;
}

void write_error(httplib::Response& res, const ApiError& error) {
    res.status = error.status;
    res.set_content(make_error_body(error), "application/json");
}

// Anthropic-shaped error body ({"type":"error","error":{...}}), used by the
// /v1/messages endpoints so Claude clients see the error format they expect.
void write_messages_error(httplib::Response& res, const ApiError& error) {
    res.status = error.status;
    res.set_content(make_messages_error_body(error), "application/json");
}

std::string sse_error_event(const ApiError& error) {
    return "data: " + make_error_body(error) + "\n\n";
}

// The interval's counter deltas with the current slot counts.
std::optional<ninfer::RoutedExpertStats>
routed_expert_interval(const std::optional<ninfer::RoutedExpertStats>& previous,
                       const std::optional<ninfer::RoutedExpertStats>& current) {
    if (!current) { return std::nullopt; }
    ninfer::RoutedExpertStats interval = *current;
    if (!previous) { return interval; }
    const auto subtract = [](ninfer::RoutedExpertLookups& out,
                             const ninfer::RoutedExpertLookups& before) {
        out.vram_hits -= before.vram_hits;
        out.copy_hits -= before.copy_hits;
        out.promotions -= before.promotions;
        out.mapped_reads -= before.mapped_reads;
    };
    subtract(interval.decode, previous->decode);
    subtract(interval.prefill, previous->prefill);
    interval.decode_evictions -= previous->decode_evictions;
    interval.file_reads -= previous->file_reads;
    interval.file_read_seconds -= previous->file_read_seconds;
    for (std::size_t h = 0; h < interval.helper_queue_evictions.size(); ++h) {
        auto& counts       = interval.helper_queue_evictions[h];
        const auto& before = previous->helper_queue_evictions[h];
        if (counts && before) {
            counts->userptr -= before->userptr;
            counts->other -= before->other;
        }
    }
    return interval;
}

ThroughputReport make_throughput_report(const ninfer::RuntimeStats& previous,
                                        const ninfer::RuntimeStats& current,
                                        double interval_seconds) {
    return ThroughputReport{
        .interval_seconds = interval_seconds,
        .computed_prefill_tokens =
            current.computed_prefill_tokens - previous.computed_prefill_tokens,
        .committed_decode_tokens =
            current.committed_decode_tokens - previous.committed_decode_tokens,
        .decode_rounds        = current.decode_rounds - previous.decode_rounds,
        .decode_row_rounds    = current.decode_row_rounds - previous.decode_row_rounds,
        .scheduler            = current,
        .kv_ram_save_seconds  = current.kv_ram_save_seconds - previous.kv_ram_save_seconds,
        .kv_ram_load_seconds  = current.kv_ram_load_seconds - previous.kv_ram_load_seconds,
        .kv_disk_save_seconds = current.kv_disk_save_seconds - previous.kv_disk_save_seconds,
        .kv_disk_load_seconds = current.kv_disk_load_seconds - previous.kv_disk_load_seconds,
        .kv_disk_h2d_seconds  = current.kv_disk_h2d_seconds - previous.kv_disk_h2d_seconds,
        .routed_experts = routed_expert_interval(previous.routed_experts, current.routed_experts),
    };
}

bool report_has_activity(const ThroughputReport& report, const ninfer::RuntimeStats& previous) {
    return report.computed_prefill_tokens != 0 || report.committed_decode_tokens != 0 ||
           report.decode_rounds != 0 || report.scheduler.running_requests != 0 ||
           report.scheduler.waiting_requests != 0 ||
           report.scheduler.prefill_step_records_dropped != previous.prefill_step_records_dropped ||
           report.scheduler.kv_ram_captures != previous.kv_ram_captures ||
           report.scheduler.kv_ram_restores != previous.kv_ram_restores ||
           report.scheduler.kv_ram_evictions != previous.kv_ram_evictions ||
           report.scheduler.kv_ram_drops != previous.kv_ram_drops ||
           report.kv_ram_save_seconds != 0.0 || report.kv_ram_load_seconds != 0.0 ||
           report.kv_ram_used_bytes != previous.kv_ram_used_bytes ||
           report.kv_ram_entry_count != previous.kv_ram_entry_count ||
           report.scheduler.kv_disk_spill_active || previous.kv_disk_spill_active ||
           report.scheduler.kv_disk_defrag_active || previous.kv_disk_defrag_active ||
           report.scheduler.kv_disk_storage_bytes != previous.kv_disk_storage_bytes ||
           report.scheduler.kv_disk_restore_active || previous.kv_disk_restore_active ||
           report.scheduler.kv_disk_pending_jobs != 0 || previous.kv_disk_pending_jobs != 0 ||
           report.scheduler.kv_disk_captures != previous.kv_disk_captures ||
           report.scheduler.kv_disk_restores != previous.kv_disk_restores ||
           report.scheduler.kv_disk_evictions != previous.kv_disk_evictions ||
           report.scheduler.kv_disk_drops != previous.kv_disk_drops ||
           report.kv_disk_save_seconds != 0.0 || report.kv_disk_load_seconds != 0.0 ||
           report.kv_disk_h2d_seconds != 0.0 ||
           report.kv_disk_used_bytes != previous.kv_disk_used_bytes ||
           report.kv_disk_entry_count != previous.kv_disk_entry_count ||
           report.scheduler.kv_cache_fallbacks != previous.kv_cache_fallbacks ||
           report.scheduler.gpu_kv_main_entitled_pages != previous.gpu_kv_main_entitled_pages ||
           report.scheduler.gpu_kv_spec_entitled_pages != previous.gpu_kv_spec_entitled_pages ||
           // A stop of the helpers' queues on an idle server is still worth its line.
           (report.routed_experts &&
            std::ranges::any_of(report.routed_experts->helper_queue_evictions,
                                [](const auto& counts) {
                                    return counts && (counts->userptr != 0 || counts->other != 0);
                                }));
}

std::string_view unstreamed_content(const GenerationOutcome& outcome) {
    if (outcome.streamed_content_bytes > outcome.text.size()) {
        throw std::logic_error("streamed content exceeds terminal content");
    }
    return std::string_view(outcome.text).substr(outcome.streamed_content_bytes);
}

struct HttpRequestClock {
    constexpr HttpRequestClock() noexcept = default;

    std::chrono::steady_clock::time_point started{};
    bool active = false;
};

constinit thread_local HttpRequestClock http_request_clock;

} // namespace

httplib::Server::HandlerResponse handle_unrendered_http_error(const ServeOptions& options,
                                                              const httplib::Request& request,
                                                              httplib::Response& response) {
    if (response.status != 413 || !response.body.empty()) {
        return httplib::Server::HandlerResponse::Unhandled;
    }

    ApiError error;
    error.status  = 413;
    error.type    = "invalid_request_error";
    error.code    = "request_too_large";
    error.message = "request body exceeds the configured payload limit of " +
                    std::to_string(options.max_request_bytes) + " bytes";
    if (request.path.rfind("/v1/messages", 0) == 0) {
        write_messages_error(response, error);
    } else {
        write_error(response, error);
    }
    return httplib::Server::HandlerResponse::Handled;
}

HttpServer::HttpServer(ServeOptions options)
    : options_(std::move(options)),
      response_store_(options_.response_store_max_records, options_.response_store_max_bytes),
      request_jsonl_(options_.request_log_jsonl, options_.artifact_path) {
    const char* admin_key = std::getenv("NINFER_ADMIN_API_KEY");
    if (admin_key != nullptr) { admin_api_key_ = admin_key; }
    if (!admin_api_key_.empty() && admin_api_key_ == options_.api_key) {
        throw std::invalid_argument("admin and generation API keys must differ");
    }
    configure_worker_pool(server_, options_);
    server_.set_payload_max_length(options_.max_request_bytes);
    register_routes();
}

void HttpServer::log_line(const std::string& line) {
    write_console_log(ConsoleLogLevel::Info, line);
}

void HttpServer::log_request_prepare(std::uint64_t id, std::string protocol,
                                     const GenerationRequest& request, std::size_t body_bytes,
                                     double parse_seconds) {
    const RequestPreparationLogContext context{.id            = id,
                                               .protocol      = std::move(protocol),
                                               .body_bytes    = body_bytes,
                                               .message_count = request.messages.size(),
                                               .tool_count    = request.tools.size(),
                                               .parse_seconds = parse_seconds};
    log_line(format_request_prepare(context));
    request_jsonl_.write_request_prepare(context);
}

void HttpServer::log_request_start(const RequestLogContext& context) {
    log_line(format_request_start(context));
    request_jsonl_.write_request_start(context);
}

void HttpServer::log_request_rejected(const RequestRejectionLogContext& context) {
    log_line(format_request_rejected(context));
    request_jsonl_.write_request_rejected(context);
}

void HttpServer::log_request_done(const RequestLogContext& context,
                                  const GenerationOutcome& outcome) {
    write_request_done_logs(request_jsonl_, context, outcome);
}

void HttpServer::log_request_error(const RequestLogContext& context, const std::string& message,
                                   const ninfer::ReasoningLimitStats* reasoning_limit) {
    log_line(format_request_error(context, message));
    request_jsonl_.write_request_error(context, message, reasoning_limit);
}

void HttpServer::emit_openai_error(httplib::Response& response, const ApiError& error) {
    metrics_.observe_api_error(error.code);
    write_error(response, error);
}

void HttpServer::emit_messages_error(httplib::Response& response, const ApiError& error) {
    metrics_.observe_api_error(error.code);
    write_messages_error(response, error);
}

void HttpServer::record_generation(const RequestLogContext& context, GenerationOutcome outcome,
                                   bool tools, bool capture, bool media,
                                   std::chrono::steady_clock::time_point started) {
    const double handler_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    outcome.metrics.http_tail_seconds =
        std::max(0.0, handler_seconds - outcome.metrics.total_seconds);
    log_request_done(context, outcome);
    GenerationObservation observation;
    observation.protocol          = metrics_protocol(context.protocol);
    observation.stream            = context.stream;
    observation.result            = outcome.finish_reason == ninfer::FinishReason::Cancelled
                                        ? GenerationResult::Cancelled
                                        : GenerationResult::Success;
    observation.thinking          = context.enable_thinking;
    observation.tools             = tools;
    observation.capture_requested = capture;
    observation.has_media         = media;
    observation.outcome           = &outcome;
    metrics_.observe_generation(observation);
}

void HttpServer::record_rejection(const RequestRejectionLogContext& context,
                                  const GenerationRequest& request) {
    log_request_rejected(context);
    GenerationObservation observation;
    observation.protocol          = metrics_protocol(context.protocol);
    observation.stream            = context.stream;
    observation.result            = GenerationResult::Rejected;
    observation.thinking          = request.enable_thinking.value_or(options_.enable_thinking);
    observation.tools             = request.uses_tools();
    observation.capture_requested = request.capture_context_checkpoint;
    observation.has_media         = request.media_item_count() != 0;
    metrics_.observe_generation(observation);
}

void HttpServer::record_failure(const RequestLogContext& context, bool tools, bool capture,
                                bool media, const std::string& message, const ApiError* error,
                                bool count_api_error) {
    log_request_error(context, message, error ? &error->reasoning_limit : nullptr);
    if (count_api_error && error != nullptr) { metrics_.observe_api_error(error->code); }
    GenerationObservation observation;
    observation.protocol          = metrics_protocol(context.protocol);
    observation.stream            = context.stream;
    observation.result            = error != nullptr && error->code == "client_disconnected"
                                        ? GenerationResult::Cancelled
                                        : GenerationResult::Error;
    observation.thinking          = context.enable_thinking;
    observation.tools             = tools;
    observation.capture_requested = capture;
    observation.has_media         = media;
    if (error != nullptr) {
        observation.recovery        = &error->recovery;
        observation.reasoning_limit = &error->reasoning_limit;
    }
    metrics_.observe_generation(observation);
}

std::function<void(const ninfer::RecoveryEvent&)>
HttpServer::recovery_callback(std::uint64_t request_id) {
    return [this, request_id](const ninfer::RecoveryEvent& event) {
        metrics_.observe_recovery_event(event);
        request_jsonl_.write_recovery(request_id, event);
    };
}

void HttpServer::handle_prefill_chunk(const httplib::Request& request,
                                      httplib::Response& response) {
    using Json = nlohmann::ordered_json;
    if (admin_api_key_.empty()) {
        response.status = 404;
        return;
    }
    if (request.get_header_value("Authorization") != ("Bearer " + admin_api_key_)) {
        response.status = 401;
        return;
    }
    if (service_ == nullptr || !service_->available()) {
        response.status = 503;
        return;
    }
    const auto bad_size = [&] {
        response.status = 400;
        response.set_content(Json{{"error", "tokens must be a positive multiple of 128 no greater "
                                            "than the startup prefill chunk"}}
                                 .dump(),
                             "application/json");
    };
    const auto body = Json::parse(request.body, nullptr, false);
    if (!body.is_object() || body.size() != 1 || !body.contains("tokens") ||
        !body.at("tokens").is_number_unsigned()) {
        bad_size();
        return;
    }
    const auto tokens = body.at("tokens").get<std::uint64_t>();
    if (tokens > std::numeric_limits<std::uint32_t>::max()) {
        bad_size();
        return;
    }
    switch (service_->set_prefill_chunk(static_cast<std::uint32_t>(tokens))) {
    case ninfer::PrefillChunkUpdate::Applied:
        response.set_content(Json{{"prefill_chunk_tokens", tokens}}.dump(), "application/json");
        return;
    case ninfer::PrefillChunkUpdate::InvalidSize:
        bad_size();
        return;
    case ninfer::PrefillChunkUpdate::Unsupported:
        response.status = 404;
        return;
    }
}

void HttpServer::handle_metrics_scrape(httplib::Response& response, bool json) {
    if (service_ == nullptr) {
        response.status = 503;
        response.set_content("{\"error\":\"service unavailable\"}", "application/json");
        return;
    }
    ScrapeInputs inputs;
    inputs.stats                = service_->runtime_stats();
    inputs.prefill_chunk_tokens = service_->effective_prefill_chunk();
    {
        std::lock_guard lock(stats_mutex_);
        inputs.latency = latest_latency_;
    }
    inputs.http_in_flight          = service_->in_flight_requests();
    inputs.response_records        = response_store_.size();
    inputs.response_bytes          = response_store_.bytes();
    const MetricsSnapshot snapshot = metrics_.snapshot(inputs);
    if (json) {
        handle_metrics_json(snapshot, response);
    } else {
        handle_metrics(snapshot, response);
    }
}

void HttpServer::log_throughput(const ThroughputReport& report) {
    log_line(format_throughput(report));
    request_jsonl_.write_throughput(report);
}

void HttpServer::run_stats_reporter() {
    using Clock = std::chrono::steady_clock;
    static_cast<void>(service_->take_serving_latency()); // Do not report warm-up samples.
    ninfer::RuntimeStats previous   = service_->runtime_stats();
    Clock::time_point previous_time = Clock::now();
    const bool emit_throughput      = options_.log_stats_interval_ms != 0;
    const auto interval =
        std::chrono::milliseconds(emit_throughput ? options_.log_stats_interval_ms : 1000);
    constexpr auto drain_interval = std::chrono::seconds(1);
    const bool drain_steps        = request_jsonl_.enabled();
    auto next_drain   = drain_steps ? previous_time + drain_interval : Clock::time_point::max();
    const auto sample = [&](bool stopping) {
        const ninfer::RuntimeStats current = service_->runtime_stats();
        const Clock::time_point now        = Clock::now();
        ThroughputReport report            = make_throughput_report(
            previous, current, std::chrono::duration<double>(now - previous_time).count());
        report.prefill_chunk_tokens = service_->effective_prefill_chunk();
        report.latency              = service_->take_serving_latency();
        {
            std::lock_guard lock(stats_mutex_);
            latest_latency_ = report.latency;
        }
        report.kv_ram_capacity_bytes  = current.kv_ram_capacity_bytes;
        report.kv_ram_used_bytes      = current.kv_ram_used_bytes;
        report.kv_ram_entry_count     = current.kv_ram_entry_count;
        report.kv_disk_capacity_bytes = current.kv_disk_capacity_bytes;
        report.kv_disk_used_bytes     = current.kv_disk_used_bytes;
        report.kv_disk_entry_count    = current.kv_disk_entry_count;
        const bool active =
            stopping
                ? report.computed_prefill_tokens != 0 || report.committed_decode_tokens != 0 ||
                      report.decode_rounds != 0 ||
                      current.prefill_step_records_dropped != previous.prefill_step_records_dropped
                : report_has_activity(report, previous);
        if (emit_throughput && active) { log_throughput(report); }
        previous      = current;
        previous_time = now;
    };
    for (;;) {
        const auto next_sample = previous_time + interval;
        bool stopping;
        {
            std::unique_lock lock(stats_mutex_);
            stopping = stats_cv_.wait_until(lock, std::min(next_sample, next_drain),
                                            [this] { return stats_stopping_; });
        }
        if (const auto now = Clock::now(); drain_steps && (stopping || now >= next_drain)) {
            next_drain = now + drain_interval;
            request_jsonl_.write_prefill_steps(service_->take_prefill_steps());
        }
        if (stopping || Clock::now() >= next_sample) { sample(stopping); }
        if (stopping) { return; }
    }
}

void HttpServer::stop_stats_reporter() {
    if (!stats_thread_.joinable()) { return; }
    {
        std::lock_guard lock(stats_mutex_);
        stats_stopping_ = true;
    }
    stats_cv_.notify_one();
    stats_thread_.join();
}

void HttpServer::register_routes() {
    server_.set_error_handler([this](const httplib::Request& request, httplib::Response& response) {
        const auto result = handle_unrendered_http_error(options_, request, response);
        if (result == httplib::Server::HandlerResponse::Handled && response.status == 413) {
            metrics_.observe_api_error("request_too_large");
        }
        return result;
    });
    server_.set_logger([this](const httplib::Request& request, const httplib::Response& response) {
        if (!http_request_clock.active) { return; }
        const double seconds      = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                                  http_request_clock.started)
                                        .count();
        http_request_clock.active = false;
        metrics_.observe_http(request.path, request.method, response.status, seconds);
    });
    if (options_.enable_cors) {
        server_.set_default_headers(
            {{"Access-Control-Allow-Origin", "*"},
             {"Access-Control-Allow-Headers", "Authorization, Content-Type"},
             {"Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"}});
        // CORS preflight: browsers send OPTIONS with no credentials before the real
        // request; answer it without auth so the actual GET/POST can carry the key.
        server_.Options(R"(.*)",
                        [](const httplib::Request&, httplib::Response& res) { res.status = 204; });
    }

    server_.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        http_request_clock.started = std::chrono::steady_clock::now();
        http_request_clock.active  = true;
        // The internal control has its own credential and never accepts the generation key.
        if (options_.api_key.empty() || is_unauthenticated_path(req.path) ||
            req.method == "OPTIONS" || (req.method == "POST" && req.path == kPrefillChunkPath)) {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        // Accept both the OpenAI-style bearer token and the Anthropic-style
        // x-api-key header so OpenAI clients and Claude Code (ANTHROPIC_API_KEY
        // -> x-api-key, ANTHROPIC_AUTH_TOKEN -> Authorization: Bearer) both work.
        const bool bearer_ok =
            req.get_header_value("Authorization") == ("Bearer " + options_.api_key);
        const bool x_api_key_ok = req.get_header_value("x-api-key") == options_.api_key;
        if (!bearer_ok && !x_api_key_ok) {
            ApiError error;
            error.status  = 401;
            error.type    = "invalid_request_error";
            error.code    = "invalid_api_key";
            error.message = "missing or invalid API key";
            // Render the 401 in the shape the target endpoint speaks.
            if (req.path.rfind("/v1/messages", 0) == 0) {
                emit_messages_error(res, error);
            } else {
                emit_openai_error(res, error);
            }
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    server_.set_exception_handler(
        [this](const httplib::Request&, httplib::Response& res, const std::exception_ptr& ep) {
            try {
                std::rethrow_exception(ep);
            } catch (const ApiException& e) {
                emit_openai_error(res, e.error());
            } catch (const std::exception& e) {
                ApiError error;
                error.status  = 500;
                error.type    = "internal_error";
                error.message = e.what();
                emit_openai_error(res, error);
            } catch (...) {
                ApiError error;
                error.status  = 500;
                error.type    = "internal_error";
                error.message = "unknown error";
                emit_openai_error(res, error);
            }
        });

    server_.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        handle_health(service_ != nullptr && service_->available(), res);
    });
    server_.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
        handle_metrics_scrape(res, false);
    });
    server_.Get("/metrics.json", [this](const httplib::Request&, httplib::Response& res) {
        handle_metrics_scrape(res, true);
    });
    server_.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models(req, res);
    });
    server_.Get(R"(/v1/models/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
        handle_model(req, res);
    });
    server_.Post(kPrefillChunkPath, [this](const httplib::Request& req, httplib::Response& res) {
        handle_prefill_chunk(req, res);
    });
    server_.Post("/v1/chat/completions",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_chat_completions(req, res);
                 });
    server_.Post("/v1/responses", [this](const httplib::Request& req, httplib::Response& res) {
        handle_responses(req, res);
    });
    server_.Post("/v1/responses/input_tokens",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_input_tokens(req, res);
                 });
    server_.Post("/v1/responses/compact",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_compact(req, res);
                 });
    server_.Post(R"(/v1/responses/([^/]+)/cancel)",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_cancel(req, res);
                 });
    server_.Get(R"(/v1/responses/([^/]+)/input_items)",
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_input_items(req, res);
                });
    server_.Get(R"(/v1/responses/([^/]+))",
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_get(req, res);
                });
    server_.Delete(R"(/v1/responses/([^/]+))",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       handle_response_delete(req, res);
                   });
    server_.Post("/v1/messages/count_tokens",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_count_tokens(req, res);
                 });
    server_.Post("/v1/messages", [this](const httplib::Request& req, httplib::Response& res) {
        handle_messages(req, res);
    });
}

void HttpServer::handle_models(const httplib::Request&, httplib::Response& res) const {
    res.set_content(make_models_list(public_model_id_, unix_time_now()), "application/json");
}

void HttpServer::handle_model(const httplib::Request& req, httplib::Response& res) const {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : public_model_id_;
    // Single-resident-model server: any requested identifier resolves to the one resident
    // model (llama.cpp-compatible); the echoed id is the requested one.
    res.set_content(make_model_object(id, unix_time_now()), "application/json");
}

void HttpServer::handle_chat_completions(const httplib::Request& req, httplib::Response& res) {
    const auto generation_started = std::chrono::steady_clock::now();
    nlohmann::ordered_json body;
    try {
        body = parse_request_body(req.body, JsonRequestProtocol::ChatCompletions);
    } catch (const ApiException& error) {
        emit_openai_error(res, error.error());
        return;
    } catch (const std::exception&) {
        ApiError error;
        error.status  = 400;
        error.message = "request body is not valid JSON";
        emit_openai_error(res, error);
        return;
    }

    GenerationRequest request;
    try {
        RequestLimits limits;
        limits.default_max_tokens = options_.default_max_tokens;
        request                   = parse_chat_completion_request(body, limits);
        // Single-resident-model server: the OpenAI `model` field is informational only. Any
        // identifier is accepted, served by the one resident model, and echoed back on the
        // wire (llama.cpp-compatible); it never selects a model. This lets front-ends (LiteLLM,
        // Open WebUI) route aliases such as `remote-research` at the `coding` engine unchanged.
    } catch (const ApiException& e) {
        emit_openai_error(res, e.error());
        return;
    }

    const std::uint64_t req_id = ++request_seq_;
    log_request_prepare(
        req_id, "openai_chat_completions", request, req.body.size(),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - generation_started)
            .count());
    const auto preparation_started = std::chrono::steady_clock::now();
    PreparedRequest prepared;
    try {
        prepared = service_->prepare(
            request, [&req] { return req.is_connection_alive && !req.is_connection_alive(); },
            req_id);
    } catch (const ApiException& e) {
        record_rejection(make_request_rejection_log_context(req_id, "openai_chat_completions",
                                                            request, e.error()),
                         request);
        emit_openai_error(res, e.error());
        return;
    } catch (const std::exception& e) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = e.what();
        record_rejection(
            make_request_rejection_log_context(req_id, "openai_chat_completions", request, error),
            request);
        emit_openai_error(res, error);
        return;
    }
    const double synchronous_prepare_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - preparation_started)
            .count();
    const bool generation_tools   = request.uses_tools();
    const bool generation_capture = request.capture_context_checkpoint;
    const bool generation_media   = request.media_item_count() != 0;

    const std::string id       = new_chat_completion_id();
    const std::int64_t created = unix_time_now();
    const std::string model    = request.model;

    const RequestLogContext log_context = make_request_log_context(
        req_id, "openai_chat_completions", request, prepared, synchronous_prepare_seconds);
    log_request_start(log_context);

    if (!request.stream) {
        try {
            GenerationOutcome outcome = service_->run(
                prepared, log_context.id, nullptr,
                [&req] { return req.is_connection_alive && !req.is_connection_alive(); },
                recovery_callback(log_context.id));
            const CompletionUsage usage{outcome.prompt_tokens, outcome.completion_tokens,
                                        outcome.metrics.reasoning_limit};
            const CompletionTimings timings = completion_timings_from_outcome(outcome);
            std::string response_body;
            const std::vector<TokenLogprobEntry>* logprobs =
                request.top_logprobs ? &outcome.content_logprobs : nullptr;
            if (!outcome.tool_calls.empty()) {
                response_body = make_chat_completion_tool_response(
                    id, model, created, outcome.text, outcome.reasoning, outcome.tool_calls, usage,
                    &timings, logprobs);
            } else {
                response_body = make_chat_completion_response(
                    id, model, created, outcome.text, outcome.reasoning,
                    finish_reason_wire(outcome.finish_reason), usage, &timings, logprobs);
            }
            record_generation(log_context, std::move(outcome), generation_tools, generation_capture,
                              generation_media, generation_started);
            set_owned_content(res, std::move(response_body), prepared.lifetime);
        } catch (const ApiException& e) {
            record_failure(log_context, generation_tools, generation_capture, generation_media,
                           e.error().message, &e.error(), false);
            throw;
        } catch (const std::exception& e) {
            record_failure(log_context, generation_tools, generation_capture, generation_media,
                           e.what(), nullptr);
            throw;
        }
        return;
    }

    auto stream              = std::make_shared<StreamingRequest>(std::move(prepared));
    const bool include_usage = stream->prepared.include_usage;
    const bool tool_capable  = stream->prepared.tool_capable;
    const bool logprobs      = request.top_logprobs.has_value();

    // SSE hints: disable client/proxy caching and reverse-proxy response buffering
    // so tokens flush immediately. Content-Type is set by the chunked provider.
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");

    res.set_chunked_content_provider(
        "text/event-stream",
        [this, stream, id, created, model, include_usage, tool_capable, logprobs, log_context,
         generation_started, generation_tools, generation_capture,
         generation_media](std::size_t, httplib::DataSink& sink) -> bool {
            if (stream->started) {
                sink.done();
                return true;
            }
            stream->started = true;
            try {
                write_stream_item(sink, *stream,
                                  make_chat_chunk_role(id, model, created, include_usage));
                // Every content chunk of a logprobs request carries its token list, which is
                // empty for text released without a newly committed content token.
                const auto content_chunk = [&](const std::string& text,
                                               std::span<const TokenLogprobEntry> tokens) {
                    return logprobs
                               ? make_chat_chunk_content_logprobs(id, model, created, text, tokens,
                                                                  include_usage)
                               : make_chat_chunk_content(id, model, created, text, include_usage);
                };
                StreamSink output;
                output.on_content = [&](const std::string& text,
                                        std::span<const TokenLogprobEntry> tokens) {
                    write_stream_item(sink, *stream, content_chunk(text, tokens));
                };
                output.on_reasoning = [&](const std::string& text) {
                    write_stream_item(
                        sink, *stream,
                        make_chat_chunk_reasoning(id, model, created, text, include_usage));
                };
                output.is_cancelled = [&] {
                    return stream->cancelled.load(std::memory_order_acquire) ||
                           (sink.is_writable && !sink.is_writable());
                };

                GenerationOutcome outcome = service_->run(stream->prepared, log_context.id, &output,
                                                          {}, recovery_callback(log_context.id));
                const CompletionTimings timings  = completion_timings_from_outcome(outcome);
                const std::string_view remaining = unstreamed_content(outcome);
                if (!outcome.tool_calls.empty()) {
                    if (!remaining.empty()) {
                        write_stream_item(sink, *stream, content_chunk(std::string(remaining), {}));
                    }
                    write_stream_item(sink, *stream,
                                      make_chat_chunk_tool_calls(
                                          id, model, created, outcome.tool_calls, include_usage));
                    const CompletionUsage usage{outcome.prompt_tokens, outcome.completion_tokens,
                                                outcome.metrics.reasoning_limit};
                    write_stream_item(sink, *stream,
                                      make_chat_chunk_final(id, model, created, "tool_calls",
                                                            include_usage, &timings, &usage));
                } else {
                    if (tool_capable && !remaining.empty()) {
                        write_stream_item(sink, *stream, content_chunk(std::string(remaining), {}));
                    }
                    const CompletionUsage usage{outcome.prompt_tokens, outcome.completion_tokens,
                                                outcome.metrics.reasoning_limit};
                    write_stream_item(
                        sink, *stream,
                        make_chat_chunk_final(id, model, created,
                                              finish_reason_wire(outcome.finish_reason),
                                              include_usage, &timings, &usage));
                }
                // Always emit usage+timings trailer (llama.cpp timings_per_token style) so
                // Open WebUI/LiteLLM can populate the info bubble without include_usage.
                {
                    const CompletionUsage usage{outcome.prompt_tokens, outcome.completion_tokens,
                                                outcome.metrics.reasoning_limit};
                    write_stream_item(sink, *stream,
                                      make_chat_chunk_usage(id, model, created, usage, &timings));
                }
                write_stream_item(sink, *stream, sse_done());
                record_generation(log_context, std::move(outcome), generation_tools,
                                  generation_capture, generation_media, generation_started);
                sink.done();
                return true;
            } catch (const ClientDisconnected& e) {
                ApiError error;
                error.code    = "client_disconnected";
                error.message = e.what();
                record_failure(log_context, generation_tools, generation_capture, generation_media,
                               e.what(), &error);
                return false;
            } catch (const ApiException& e) {
                record_failure(log_context, generation_tools, generation_capture, generation_media,
                               e.error().message, &e.error());
                try {
                    write_stream_item(sink, *stream, sse_error_event(e.error()));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            } catch (const std::exception& e) {
                ApiError error;
                error.status  = 500;
                error.type    = "internal_error";
                error.message = e.what();
                record_failure(log_context, generation_tools, generation_capture, generation_media,
                               e.what(), &error);
                try {
                    write_stream_item(sink, *stream, sse_error_event(error));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            }
        },
        [stream](bool) { stream->cancelled.store(true, std::memory_order_release); });
}

void HttpServer::handle_count_tokens(const httplib::Request& req, httplib::Response& res) {
    metrics_.observe_token_count(MetricsProtocol::AnthropicMessages);
    nlohmann::ordered_json body;
    try {
        body = parse_request_body(req.body, JsonRequestProtocol::AnthropicMessages);
    } catch (const ApiException& error) {
        emit_messages_error(res, error.error());
        return;
    } catch (const std::exception&) {
        ApiError error;
        error.status  = 400;
        error.message = "request body is not valid JSON";
        emit_messages_error(res, error);
        return;
    }
    try {
        RequestLimits limits;
        limits.default_max_tokens       = options_.default_max_tokens;
        const GenerationRequest request = parse_messages_request(body, limits);
        const int input_tokens          = service_->count_prompt_tokens(
            request, [&req] { return req.is_connection_alive && !req.is_connection_alive(); });
        res.set_content(make_count_tokens_response(input_tokens), "application/json");
    } catch (const ApiException& e) {
        emit_messages_error(res, e.error());
    } catch (const std::exception& e) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = e.what();
        emit_messages_error(res, error);
    }
}

void HttpServer::handle_messages(const httplib::Request& req, httplib::Response& res) {
    const auto generation_started = std::chrono::steady_clock::now();
    nlohmann::ordered_json body;
    try {
        body = parse_request_body(req.body, JsonRequestProtocol::AnthropicMessages);
    } catch (const ApiException& error) {
        emit_messages_error(res, error.error());
        return;
    } catch (const std::exception&) {
        ApiError error;
        error.status  = 400;
        error.message = "request body is not valid JSON";
        emit_messages_error(res, error);
        return;
    }

    GenerationRequest request;
    try {
        RequestLimits limits;
        limits.default_max_tokens = options_.default_max_tokens;
        // The Anthropic endpoint accepts any `model` string (Claude Code sends real
        // Claude model names) and echoes it back; it never 404s on model id.
        request = parse_messages_request(body, limits);
    } catch (const ApiException& e) {
        emit_messages_error(res, e.error());
        return;
    } catch (const std::exception& e) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = e.what();
        emit_messages_error(res, error);
        return;
    }

    const std::uint64_t req_id = ++request_seq_;
    log_request_prepare(
        req_id, "anthropic_messages", request, req.body.size(),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - generation_started)
            .count());
    const auto preparation_started = std::chrono::steady_clock::now();
    PreparedRequest prepared;
    try {
        prepared = service_->prepare(
            request, [&req] { return req.is_connection_alive && !req.is_connection_alive(); },
            req_id);
    } catch (const ApiException& e) {
        record_rejection(
            make_request_rejection_log_context(req_id, "anthropic_messages", request, e.error()),
            request);
        emit_messages_error(res, e.error());
        return;
    } catch (const std::exception& e) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = e.what();
        record_rejection(
            make_request_rejection_log_context(req_id, "anthropic_messages", request, error),
            request);
        emit_messages_error(res, error);
        return;
    }
    const double synchronous_prepare_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - preparation_started)
            .count();
    const bool generation_tools   = request.uses_tools();
    const bool generation_capture = request.capture_context_checkpoint;
    const bool generation_media   = request.media_item_count() != 0;

    const std::string id    = new_message_id();
    const std::string model = request.model; // echo the requested model
    const int input_tokens  = prepared.prompt_tokens;

    const RequestLogContext log_context = make_request_log_context(
        req_id, "anthropic_messages", request, prepared, synchronous_prepare_seconds);
    log_request_start(log_context);

    if (!request.stream) {
        try {
            GenerationOutcome outcome = service_->run(
                prepared, log_context.id, nullptr,
                [&req] { return req.is_connection_alive && !req.is_connection_alive(); },
                recovery_callback(log_context.id));
            const CompletionUsage usage{outcome.prompt_tokens, outcome.completion_tokens,
                                        outcome.metrics.reasoning_limit};
            const char* stop_reason =
                messages_stop_reason(outcome.finish_reason, !outcome.tool_calls.empty());
            const std::string response_body = make_messages_response(
                id, model, outcome.text, outcome.reasoning, outcome.tool_calls, stop_reason, usage);
            record_generation(log_context, std::move(outcome), generation_tools, generation_capture,
                              generation_media, generation_started);
            set_owned_content(res, response_body, prepared.lifetime);
        } catch (const ApiException& e) {
            record_failure(log_context, generation_tools, generation_capture, generation_media,
                           e.error().message, &e.error(), false);
            emit_messages_error(res, e.error());
        } catch (const std::exception& e) {
            record_failure(log_context, generation_tools, generation_capture, generation_media,
                           e.what(), nullptr);
            ApiError error;
            error.status  = 500;
            error.type    = "internal_error";
            error.message = e.what();
            emit_messages_error(res, error);
        }
        return;
    }

    auto stream             = std::make_shared<StreamingRequest>(std::move(prepared));
    const bool tool_capable = stream->prepared.tool_capable;

    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");

    res.set_chunked_content_provider(
        "text/event-stream",
        [this, stream, id, model, input_tokens, tool_capable, log_context, generation_started,
         generation_tools, generation_capture,
         generation_media](std::size_t, httplib::DataSink& sink) -> bool {
            if (stream->started) {
                sink.done();
                return true;
            }
            stream->started = true;

            int next_index     = 0;
            bool thinking_open = false;
            int thinking_index = -1;
            bool text_open     = false;
            int text_index     = -1;
            try {
                write_stream_item(sink, *stream, make_message_start(id, model, input_tokens));

                StreamSink output;
                output.on_reasoning = [&](const std::string& text) {
                    if (!thinking_open) {
                        thinking_index = next_index++;
                        thinking_open  = true;
                        write_stream_item(sink, *stream,
                                          make_content_block_start_thinking(thinking_index));
                    }
                    write_stream_item(sink, *stream,
                                      make_content_block_delta_thinking(thinking_index, text));
                };
                output.on_content = [&](const std::string& text,
                                        std::span<const TokenLogprobEntry>) {
                    if (thinking_open) {
                        write_stream_item(sink, *stream,
                                          make_content_block_delta_signature(thinking_index, id));
                        write_stream_item(sink, *stream, make_content_block_stop(thinking_index));
                        thinking_open = false;
                    }
                    if (!text_open) {
                        text_index = next_index++;
                        text_open  = true;
                        write_stream_item(sink, *stream, make_content_block_start_text(text_index));
                    }
                    write_stream_item(sink, *stream,
                                      make_content_block_delta_text(text_index, text));
                };
                output.is_cancelled = [&] {
                    return stream->cancelled.load(std::memory_order_acquire) ||
                           (sink.is_writable && !sink.is_writable());
                };

                GenerationOutcome outcome = service_->run(stream->prepared, log_context.id, &output,
                                                          {}, recovery_callback(log_context.id));
                const std::string_view remaining = unstreamed_content(outcome);

                if (thinking_open) {
                    write_stream_item(sink, *stream,
                                      make_content_block_delta_signature(thinking_index, id));
                    write_stream_item(sink, *stream, make_content_block_stop(thinking_index));
                    thinking_open = false;
                }
                if (text_open) {
                    write_stream_item(sink, *stream, make_content_block_stop(text_index));
                    text_open = false;
                }

                if (tool_capable) {
                    if (!remaining.empty()) {
                        const int idx = next_index++;
                        write_stream_item(sink, *stream, make_content_block_start_text(idx));
                        write_stream_item(
                            sink, *stream,
                            make_content_block_delta_text(idx, std::string(remaining)));
                        write_stream_item(sink, *stream, make_content_block_stop(idx));
                    }
                    for (const ToolCall& call : outcome.tool_calls) {
                        const int idx = next_index++;
                        write_stream_item(sink, *stream,
                                          make_content_block_start_tool_use(idx, call));
                        write_stream_item(
                            sink, *stream,
                            make_content_block_delta_tool_json(idx, call.arguments_json));
                        write_stream_item(sink, *stream, make_content_block_stop(idx));
                    }
                }

                if (next_index == 0) {
                    const int idx = next_index++;
                    write_stream_item(sink, *stream, make_content_block_start_text(idx));
                    write_stream_item(sink, *stream, make_content_block_stop(idx));
                }

                const char* stop_reason =
                    messages_stop_reason(outcome.finish_reason, !outcome.tool_calls.empty());
                write_stream_item(sink, *stream,
                                  make_message_delta(stop_reason, outcome.completion_tokens,
                                                     outcome.metrics.reasoning_limit));
                write_stream_item(sink, *stream, make_message_stop());
                record_generation(log_context, std::move(outcome), generation_tools,
                                  generation_capture, generation_media, generation_started);
                sink.done();
                return true;
            } catch (const ClientDisconnected& e) {
                ApiError error;
                error.code    = "client_disconnected";
                error.message = e.what();
                record_failure(log_context, generation_tools, generation_capture, generation_media,
                               e.what(), &error);
                return false;
            } catch (const ApiException& e) {
                record_failure(log_context, generation_tools, generation_capture, generation_media,
                               e.error().message, &e.error());
                try {
                    write_stream_item(sink, *stream, messages_sse_error_event(e.error()));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            } catch (const std::exception& e) {
                ApiError error;
                error.status  = 500;
                error.type    = "internal_error";
                error.message = e.what();
                record_failure(log_context, generation_tools, generation_capture, generation_media,
                               e.what(), &error);
                try {
                    write_stream_item(sink, *stream, messages_sse_error_event(error));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            }
        },
        [stream](bool) { stream->cancelled.store(true, std::memory_order_release); });
}

bool HttpServer::bind() { return server_.bind_to_port(options_.host, options_.port); }

void HttpServer::attach(GenerationService& service) {
    if (service_ != nullptr) {
        throw std::logic_error("HTTP generation service is already attached");
    }
    const ninfer::LoadSummary load         = service.load_summary();
    const ninfer::MemorySummary memory     = service.memory_summary();
    public_model_id_                       = resolve_public_model_id(options_, load.model_id);
    service_                               = &service;
    const ServerLogEnvironment environment = query_server_log_environment(options_.device);
    metrics_.attach(options_, load, memory, public_model_id_, environment.cuda_compile_version,
                    environment.cuda_runtime_version);
    request_jsonl_.write_server_start(options_, service.sampling_defaults(), public_model_id_, load,
                                      memory);
}

bool HttpServer::listen() {
    if (service_ == nullptr) { throw std::logic_error("HTTP generation service is not attached"); }
    if (public_model_id_.empty()) {
        throw std::logic_error("HTTP public model id is not resolved");
    }
    stats_stopping_ = false;
    stats_thread_   = std::thread([this] { run_stats_reporter(); });
    try {
        const bool result = server_.listen_after_bind();
        stop_stats_reporter();
        return result;
    } catch (...) {
        stop_stats_reporter();
        throw;
    }
}

void HttpServer::stop() { server_.stop(); }

} // namespace ninfer::serve
