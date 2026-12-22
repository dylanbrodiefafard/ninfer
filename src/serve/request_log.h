#pragma once

// Human-readable request summaries and the optional full-precision JSONL event log used for
// measurement. The HTTP layer owns request ids; this module owns one stable JSON schema and
// serializes concurrent writes from non-streaming handlers and streaming workers.

#include "serve/generation_service.h"
#include "serve/request.h"
#include "serve/serve_options.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

namespace httplib {
struct Request;
}

namespace ninfer::serve {

inline constexpr int kRequestLogSchemaVersion        = 26;
inline constexpr const char* kRequestLogArtifactType = "ninfer_serve_request_log";

[[nodiscard]] inline const char* finish_reason_name(ninfer::FinishReason reason) {
    switch (reason) {
    case ninfer::FinishReason::None:
        return "none";
    case ninfer::FinishReason::OutputLimit:
        return "output_limit";
    case ninfer::FinishReason::ContextCapacity:
        return "context_capacity";
    case ninfer::FinishReason::StopToken:
        return "stop_token";
    case ninfer::FinishReason::StopString:
        return "stop_string";
    case ninfer::FinishReason::Cancelled:
        return "cancelled";
    }
    return "unknown";
}

[[nodiscard]] inline const char* kv_cache_name(ninfer::KvCacheStorage storage) {
    switch (storage) {
    case ninfer::KvCacheStorage::BFloat16:
        return "bf16";
    case ninfer::KvCacheStorage::Int8Group64:
        return "int8-group64";
    case ninfer::KvCacheStorage::Nvfp4:
        return "nvfp4";
    }
    return "unknown";
}

[[nodiscard]] inline const char* kv_capacity_mode_name(ninfer::KvCapacityMode mode) {
    return mode == ninfer::KvCapacityMode::Automatic ? "auto" : "explicit";
}

[[nodiscard]] inline const char* proposal_head_name(ninfer::ProposalHead proposal) {
    return proposal == ninfer::ProposalHead::Optimized ? "optimized" : "full";
}

[[nodiscard]] inline const char* prefix_reuse_source_name(ninfer::PrefixReuseSource source) {
    switch (source) {
    case ninfer::PrefixReuseSource::None:
        return "none";
    case ninfer::PrefixReuseSource::VramResident:
        return "vram_resident";
    case ninfer::PrefixReuseSource::HostRam:
        return "host_ram";
    case ninfer::PrefixReuseSource::HostDisk:
        return "host_disk";
    }
    return "unknown";
}

[[nodiscard]] inline const char* prefix_reuse_path_name(ninfer::PrefixReusePath path) {
    switch (path) {
    case ninfer::PrefixReusePath::FullReset:
        return "full_reset";
    case ninfer::PrefixReusePath::AppendAtFrontier:
        return "append_frontier";
    case ninfer::PrefixReusePath::RestoreTurnCheckpoint:
        return "restore_turn_checkpoint";
    case ninfer::PrefixReusePath::RestoreResponseCheckpoint:
        return "restore_response_checkpoint";
    case ninfer::PrefixReusePath::RestoreContextCheckpoint:
        return "restore_context_checkpoint";
    case ninfer::PrefixReusePath::RestoreTurnRollback:
        return "restore_turn_rollback";
    }
    return "unknown";
}

// Emitted after parsing and before synchronous request preparation. Sampling is unresolved.
struct RequestPreparationLogContext {
    std::uint64_t id = 0;
    std::string_view protocol;
    std::size_t body_bytes    = 0;
    std::size_t message_count = 0;
    std::size_t tool_count    = 0;
    double parse_seconds      = 0;
};

// Owns the bounded ASCII JSON object shared by both submission sinks. An allocation failure
// while building the metadata is represented by empty metadata with the truncation marker.
class RequestClientLog {
public:
    [[nodiscard]] static RequestClientLog build(const httplib::Request& http,
                                                const GenerationRequest& request);
    [[nodiscard]] std::string_view json() const noexcept;

private:
    std::string json_;
};

struct RequestLogContext {
    std::uint64_t id = 0;
    std::string response_id;
    std::string protocol;
    std::string model;
    bool stream                             = false;
    bool cache_write                        = true;
    std::size_t message_count               = 0;
    int requested_output_tokens             = 0;
    bool requested_output_tokens_client_set = false;
    std::size_t tool_count                  = 0;
    ToolChoice tool_choice;
    bool has_tool_history                 = false;
    std::size_t assistant_message_count   = 0;
    std::size_t assistant_reasoning_count = 0;
    std::string history_reasoning_fields;
    std::size_t history_reasoning_conflict_count     = 0;
    std::size_t history_reasoning_longer_loser_count = 0;
    std::optional<std::uint32_t> thinking_token_budget;
    std::string thinking_token_budget_param;
    bool enable_thinking = true;
    // The effort the client requested; empty when the target's default applies.
    std::optional<ninfer::ReasoningEffort> reasoning_effort;
    bool preserve_thinking                 = false;
    bool preserve_thinking_semantic_change = false;
    ninfer::ResolvedSamplingParameters sampling;
    double synchronous_prepare_seconds = 0;
};

// A parsed generation request that failed during synchronous preparation. It intentionally has a
// separate shape from RequestLogContext: sampler and prompt semantics are not guaranteed to have
// resolved when preparation rejects the request.
struct RequestRejectionLogContext {
    std::uint64_t id = 0;
    std::string protocol;
    std::string model;
    bool stream                             = false;
    bool cache_write                        = true;
    std::size_t message_count               = 0;
    std::size_t media_item_count            = 0;
    int requested_output_tokens             = 0;
    bool requested_output_tokens_client_set = false;
    std::size_t tool_count                  = 0;
    ToolChoice tool_choice;
    bool has_tool_history = false;
    ApiError error;
};

struct ServerLogEnvironment {
    int device = 0;
    std::string gpu_name;
    std::string gpu_uuid;
    std::uint64_t total_device_memory_bytes = 0;
    int compute_capability_major            = 0;
    int compute_capability_minor            = 0;
    std::string cuda_compile_version;
    std::string cuda_runtime_version;
    std::string cuda_driver_version;
};

struct ThroughputReport {
    double interval_seconds               = 0.0;
    std::uint64_t computed_prefill_tokens = 0;
    std::uint64_t committed_decode_tokens = 0;
    std::uint64_t decode_rounds           = 0;
    std::uint64_t decode_row_rounds       = 0;
    ninfer::RuntimeStats scheduler;
    std::size_t kv_ram_capacity_bytes  = 0;
    std::size_t kv_ram_used_bytes      = 0;
    std::size_t kv_ram_entry_count     = 0;
    double kv_ram_save_seconds         = 0;
    double kv_ram_load_seconds         = 0;
    std::size_t kv_disk_capacity_bytes = 0;
    std::size_t kv_disk_used_bytes     = 0;
    std::size_t kv_disk_entry_count    = 0;
    double kv_disk_save_seconds        = 0;
    double kv_disk_load_seconds        = 0;
    double kv_disk_h2d_seconds         = 0;
};

RequestLogContext make_request_log_context(std::uint64_t id, std::string response_id,
                                           std::string protocol, const GenerationRequest& request,
                                           const PreparedRequest& prepared,
                                           double synchronous_prepare_seconds);
RequestRejectionLogContext make_request_rejection_log_context(std::uint64_t id,
                                                              std::string protocol,
                                                              const GenerationRequest& request,
                                                              ApiError error);

// Compact console records retained for operator visibility.
std::string format_request_prepare(const RequestPreparationLogContext& context);
std::string format_request_start(const RequestLogContext& context, const RequestClientLog& client);
// Emits one metadata-only console warning if the parsed request has substantially longer losers.
void log_longer_reasoning_sources(std::uint64_t request_id, const GenerationRequest& request);
std::string format_recovery_event(std::uint64_t request_id, const ninfer::RecoveryEvent& event);
std::string format_request_rejected(const RequestRejectionLogContext& context);
std::string format_request_done(const RequestLogContext& context, const GenerationOutcome& outcome);
std::string format_ignored_qwen_tool_call_markup(const RequestLogContext& context,
                                                 const GenerationOutcome& outcome);
std::string format_request_error(const RequestLogContext& context, std::string_view message);
std::string format_throughput(const ThroughputReport& report);

// Human RAM occupancy is MiB by default. Exact bytes stay on JSONL and the Engine API; pass
// exact_bytes=true, or set NINFER_KV_RAM_LOG_BYTES=1 at the occupancy helper, for debug lines.
std::string format_kv_ram_size(std::uint64_t bytes, bool exact_bytes);
std::string format_kv_ram_occupancy(const ninfer::MemorySummary& memory);
std::string format_kv_disk_occupancy(const ninfer::MemorySummary& memory);

// Pure JSON formatters are public to repository tests. Each return value is one complete JSON
// object without a trailing newline.
std::string format_server_start_json(const std::string& server_instance_id,
                                     std::uint64_t timestamp_unix_ms, const ServeOptions& options,
                                     const ninfer::ModelSamplingDefaults& sampling_defaults,
                                     const std::string& public_model_id,
                                     const ninfer::LoadSummary& load,
                                     const ninfer::MemorySummary& memory,
                                     const ServerLogEnvironment& environment,
                                     std::optional<std::uint64_t> artifact_size_bytes);
std::string format_request_prepare_json(const std::string& server_instance_id,
                                        std::uint64_t timestamp_unix_ms,
                                        const RequestPreparationLogContext& context);
std::string format_request_start_json(const std::string& server_instance_id,
                                      std::uint64_t timestamp_unix_ms,
                                      const RequestLogContext& context,
                                      const RequestClientLog& client);
std::string format_request_rejected_json(const std::string& server_instance_id,
                                         std::uint64_t timestamp_unix_ms,
                                         const RequestRejectionLogContext& context);
std::string format_request_done_json(const std::string& server_instance_id,
                                     std::uint64_t timestamp_unix_ms,
                                     const RequestLogContext& context,
                                     const GenerationOutcome& outcome);
enum class RequestFailure { Error, ClientDisconnect };

std::string format_request_error_json(const std::string& server_instance_id,
                                      std::uint64_t timestamp, const RequestLogContext& context,
                                      std::string_view message, RequestFailure failure,
                                      std::string_view published_response_id,
                                      const ninfer::ReasoningLimitStats* reasoning_limit = nullptr);
std::string format_recovery_event_json(const std::string& server_instance_id,
                                       std::uint64_t timestamp_unix_ms, std::uint64_t request_id,
                                       const ninfer::RecoveryEvent& event);
std::string format_throughput_json(const std::string& server_instance_id,
                                   std::uint64_t timestamp_unix_ms, const ThroughputReport& report);

ServerLogEnvironment query_server_log_environment(int device);

// Opens in append mode so one campaign file can contain multiple independently started MTP/model
// blocks. Every line carries server_instance_id because request ids restart at one per process.
class JsonlRequestLog {
public:
    explicit JsonlRequestLog(const std::string& path,
                             const std::string& protected_artifact_path = {});

    ~JsonlRequestLog();

    JsonlRequestLog(const JsonlRequestLog&)            = delete;
    JsonlRequestLog& operator=(const JsonlRequestLog&) = delete;

    [[nodiscard]] bool enabled() const noexcept { return !path_.empty(); }

    [[nodiscard]] const std::string& server_instance_id() const noexcept {
        return server_instance_id_;
    }

    void write_server_start(const ServeOptions& options,
                            const ninfer::ModelSamplingDefaults& sampling_defaults,
                            const std::string& public_model_id, const ninfer::LoadSummary& load,
                            const ninfer::MemorySummary& memory);
    // Request threads format and enqueue diagnostics without waiting for either sink.
    // An overloaded queue or a formatting failure drops diagnostics, never the response.
    void write_request_prepare(const RequestPreparationLogContext& context) noexcept;
    void write_request_start(const RequestLogContext& context, const httplib::Request& http,
                             const GenerationRequest& request) noexcept;
    void write_request_rejected(const RequestRejectionLogContext& context) noexcept;
    void write_request_done(const RequestLogContext& context,
                            const GenerationOutcome& outcome) noexcept;
    void write_request_error(const RequestLogContext& context, std::string_view message,
                             RequestFailure failure, std::string_view published_response_id,
                             const ninfer::ReasoningLimitStats* reasoning_limit = nullptr) noexcept;
    void write_recovery(std::uint64_t request_id, const ninfer::RecoveryEvent& event) noexcept;
    void write_throughput(const ThroughputReport& report) noexcept;

private:
    struct Record {
        std::string json;
        std::string info;
        std::string warning;
    };

    template <typename Format>
    void emit(Format format) noexcept;
    void drain() noexcept;

    std::string path_;
    std::string server_instance_id_;
    std::ofstream output_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<Record> pending_;
    std::atomic<std::size_t> dropped_{0};
    bool closing_ = false;
    std::jthread writer_;
};

} // namespace ninfer::serve
