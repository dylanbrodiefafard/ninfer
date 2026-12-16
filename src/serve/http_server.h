#pragma once

#include "serve/generation_service.h"
#include "serve/metrics.h"
#include "serve/response_store.h"
#include "serve/request_log.h"
#include "serve/serve_options.h"

#include <httplib.h>

#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

namespace ninfer::serve {

// cpp-httplib invokes the error handler for every application response with status >= 400. Only
// an empty 413 is its own pre-routing payload-limit rejection; application-authored errors must be
// left untouched.
httplib::Server::HandlerResponse handle_unrendered_http_error(const ServeOptions& options,
                                                              const httplib::Request& request,
                                                              httplib::Response& response);

// Health reflects inference availability; a full request queue remains healthy.
void handle_health(bool available, httplib::Response& response);

// Workers held beyond the generation capacity. Each generation request holds a worker for its
// whole lifetime (at most max_concurrency + max_pending_requests of them), and so does every
// idle keep-alive connection, so control routes and 429 rejections need workers of their own.
inline constexpr std::size_t kHttpConnectionReserve = 32;

// Installs the server's worker pool: the generation capacity plus kHttpConnectionReserve
// workers, with at most that many accepted connections waiting for one.
void configure_worker_pool(httplib::Server& server, const ServeOptions& options);

class HttpServer {
public:
    explicit HttpServer(ServeOptions options);

    // Reserves the configured address before model loading. The service is attached only after its
    // Engine is ready, then listen() enters the blocking accept loop on the already-bound socket.
    // Returns the bound port (system-assigned for port 0), or -1 on failure.
    [[nodiscard]] int bind();
    void attach(GenerationService& service);
    bool listen();
    void wait_until_ready() const;
    void stop();

    [[nodiscard]] const std::string& public_model_id() const noexcept { return public_model_id_; }

private:
    void register_routes();
    void handle_chat_completions(const httplib::Request& req, httplib::Response& res);
    void handle_messages(const httplib::Request& req, httplib::Response& res);
    void handle_count_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_responses(const httplib::Request& req, httplib::Response& res);
    void handle_response_input_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_response_get(const httplib::Request& req, httplib::Response& res);
    void handle_response_delete(const httplib::Request& req, httplib::Response& res);
    void handle_response_input_items(const httplib::Request& req, httplib::Response& res);
    void handle_response_cancel(const httplib::Request& req, httplib::Response& res);
    void handle_response_compact(const httplib::Request& req, httplib::Response& res);
    void handle_models(const httplib::Request& req, httplib::Response& res) const;
    void handle_model(const httplib::Request& req, httplib::Response& res) const;

    // The process-wide console logger serializes lines from request and reporter threads.
    void log_line(const std::string& line);
    void log_request_prepare(std::uint64_t id, std::string protocol,
                             const GenerationRequest& request, std::size_t body_bytes,
                             double parse_seconds);
    void log_request_start(const RequestLogContext& context, const httplib::Request& http,
                           const GenerationRequest& request);
    void log_request_rejected(const RequestRejectionLogContext& context);
    void log_request_done(const RequestLogContext& context, const GenerationOutcome& outcome);
    void log_request_error(const RequestLogContext& context, const std::string& message,
                           const ninfer::ReasoningLimitStats* reasoning_limit = nullptr);
    void log_throughput(const ThroughputReport& report);
    void run_stats_reporter();
    void stop_stats_reporter();
    void emit_openai_error(httplib::Response& response, const ApiError& error);
    void emit_messages_error(httplib::Response& response, const ApiError& error);
    void record_generation(const RequestLogContext& context, GenerationOutcome outcome, bool tools,
                           bool capture, bool media, std::chrono::steady_clock::time_point started);
    void record_rejection(const RequestRejectionLogContext& context,
                          const GenerationRequest& request);
    void record_failure(const RequestLogContext& context, bool tools, bool capture, bool media,
                        const std::string& message, const ApiError* error,
                        bool count_api_error = true);
    [[nodiscard]] std::function<void(const ninfer::RecoveryEvent&)>
    recovery_callback(std::uint64_t request_id);
    void handle_metrics_scrape(httplib::Response& response, bool json);

    GenerationService* service_ = nullptr;
    ServeMetrics metrics_;
    ServeOptions options_;
    std::string public_model_id_;
    ResponseStore response_store_;
    JsonlRequestLog request_jsonl_;
    httplib::Server server_;
    std::atomic<std::uint64_t> request_seq_{0};
    std::mutex stats_mutex_;
    std::condition_variable stats_cv_;
    std::thread stats_thread_;
    bool stats_stopping_ = false;
};

} // namespace ninfer::serve
