#include "serve/request_log.h"
#include "product/context_checkpoint_format.h"
#include "product/speculative_options.h"
#include "serve/console_log.h"
#include "serve/openai_schema.h"

#include <cuda_runtime.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <iomanip>
#include <new>
#include <optional>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <unistd.h>

namespace ninfer::serve {
namespace {

using Json = nlohmann::ordered_json;

std::uint64_t unix_time_ms() {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

std::string new_server_instance_id() {
    const auto now    = std::chrono::system_clock::now().time_since_epoch();
    const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(now).count();
    return "serve-" + std::to_string(static_cast<long long>(::getpid())) + '-' +
           std::to_string(micros);
}

std::filesystem::path normalized_absolute_path(const std::string& value) {
    std::error_code error;
    std::filesystem::path path = std::filesystem::weakly_canonical(value, error);
    if (!error) { return path; }
    error.clear();
    path = std::filesystem::absolute(value, error);
    return error ? std::filesystem::path(value).lexically_normal() : path.lexically_normal();
}

std::string cuda_version_string(int version) {
    if (version <= 0) { return {}; }
    return std::to_string(version / 1000) + '.' + std::to_string((version % 1000) / 10);
}

std::string cuda_uuid_string(const cudaUUID_t& uuid) {
    std::ostringstream out;
    out << "GPU-" << std::hex << std::setfill('0');
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) { out << '-'; }
        out << std::setw(2) << static_cast<unsigned int>(static_cast<unsigned char>(uuid.bytes[i]));
    }
    return out.str();
}

std::string tool_choice_name(const ToolChoice& choice) {
    switch (choice.mode) {
    case ToolChoiceMode::Auto:
        return "auto";
    case ToolChoiceMode::None:
        return "none";
    case ToolChoiceMode::Required:
        return "required";
    case ToolChoiceMode::Named:
        return choice.name.empty() ? "named" : choice.name;
    }
    return "unknown";
}

const char* reasoning_effort_name(ReasoningEffort effort) {
    switch (effort) {
    case ReasoningEffort::Low:
        return "low";
    case ReasoningEffort::Medium:
        return "medium";
    case ReasoningEffort::High:
        return "high";
    case ReasoningEffort::XHigh:
        return "xhigh";
    case ReasoningEffort::Max:
        return "max";
    }
    return "unknown";
}

Json context_checkpoint_json(std::uint32_t restored, std::uint32_t captured) {
    return Json{{"restored_tokens", restored}, {"captured_tokens", captured}};
}

std::string format_context_checkpoint(std::uint32_t restored, std::uint32_t captured) {
    const std::string body =
        ninfer::product::format_context_checkpoint_frontiers(restored, captured, ',');
    if (body.empty()) { return {}; }
    return " context_ckpt=" + body;
}

Json event_base(const std::string& server_instance_id, std::uint64_t timestamp, const char* event) {
    return Json{{"artifact_type", kRequestLogArtifactType},
                {"schema_version", kRequestLogSchemaVersion},
                {"event", event},
                {"timestamp_unix_ms", timestamp},
                {"server_instance_id", server_instance_id}};
}

constexpr std::size_t kMaxClientJsonBytes    = 2048;
constexpr std::size_t kMaxHeaderValueBytes   = 256;
constexpr std::size_t kMaxHeaderValues       = 32;
constexpr std::string_view kTruncationMember = R"(,"truncated":true)";

bool ascii_digit(char c) { return c >= '0' && c <= '9'; }

bool valid_referer_host_port(std::string_view authority) {
    if (authority.starts_with('[')) {
        const auto close = authority.find(']');
        if (close == std::string_view::npos || close > INET6_ADDRSTRLEN) { return false; }
        std::array<char, INET6_ADDRSTRLEN> address{};
        authority.copy(address.data(), close - 1, 1);
        in6_addr parsed{};
        if (::inet_pton(AF_INET6, address.data(), &parsed) != 1) { return false; }
        authority.remove_prefix(close + 1);
    } else {
        const auto host = authority.substr(0, authority.find(':'));
        if (host.empty() || !std::ranges::all_of(host, [](char c) {
                return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || ascii_digit(c) ||
                       c == '.' || c == '-';
            })) {
            return false;
        }
        authority.remove_prefix(host.size());
    }
    return authority.empty() || (authority.starts_with(':') && authority.size() > 1 &&
                                 std::ranges::all_of(authority.substr(1), ascii_digit));
}

struct HeaderValue {
    std::string text;
    bool truncated;
};

HeaderValue bounded_header_value(std::string_view value) {
    auto bytes = std::min(kMaxHeaderValueBytes, value.size());
    // Avoid replacing a valid UTF-8 character just because the byte cap bisects it.
    if (bytes < value.size()) {
        while (bytes > 0 && (static_cast<unsigned char>(value[bytes]) & 0xc0U) == 0x80U) {
            --bytes;
        }
    }
    return {std::string(value.substr(0, bytes)), bytes < value.size()};
}

std::string_view referer_identity(std::string_view url) {
    constexpr std::string_view unparsed = "unparsed";
    const auto scheme_end               = url.find("://");
    if (scheme_end == std::string_view::npos) { return unparsed; }
    const auto scheme      = url.substr(0, scheme_end);
    const auto ascii_lower = [](char c) {
        return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    };
    if (!std::ranges::equal(scheme, std::string_view("http"), {}, ascii_lower) &&
        !std::ranges::equal(scheme, std::string_view("https"), {}, ascii_lower)) {
        return unparsed;
    }
    // httplib decodes header values before logging, so a delimiter in decoded userinfo
    // can look like the end of the authority. Reject '@' even beyond that boundary.
    const auto authority_start = scheme_end + 3;
    if (std::ranges::any_of(url.substr(authority_start), [](unsigned char c) {
            return c == '@' || c <= ' ' || c == 0x7fU || c == '\\' || c == ',';
        })) {
        return unparsed;
    }
    const auto origin    = url.substr(0, url.find_first_of("/?#", authority_start));
    const auto authority = origin.substr(authority_start);
    return valid_referer_host_port(authority) ? origin : unparsed;
}

Json leading_instruction_json(const GenerationRequest& request) {
    if (request.messages.empty()) { return nullptr; }
    const ChatTurn& first = request.messages.front();
    if (first.role != ChatRole::System && first.role != ChatRole::Developer) { return nullptr; }

    constexpr std::size_t kPrefixCodePoints = 80;
    constexpr std::uint64_t kFnvOffset64    = 14695981039346656037ULL;
    constexpr std::uint64_t kFnvPrime64     = 1099511628211ULL;
    bool has_text                           = false;
    std::string prefix;
    std::uint64_t hash    = kFnvOffset64;
    std::size_t remaining = kPrefixCodePoints;
    for (const ContentPart& part : first.content) {
        if (part.kind != ContentKind::Text) { continue; }
        has_text = true;
        // Request JSON supplies valid UTF-8. Count only leading bytes and retain continuation
        // bytes of the final code point. No separator is inserted between text parts.
        std::size_t end = 0;
        if (remaining != 0) {
            for (; end < part.text.size(); ++end) {
                const auto byte = static_cast<unsigned char>(part.text[end]);
                if ((byte & 0xc0U) == 0x80U) { continue; }
                if (remaining == 0) { break; }
                --remaining;
            }
            prefix.append(part.text, 0, end);
        }
        for (const char byte : part.text) {
            hash = (hash ^ static_cast<unsigned char>(byte)) * kFnvPrime64;
        }
    }
    if (!has_text) { return nullptr; }
    return Json{{"prefix", std::move(prefix)}, {"hash64", std::format("{:016x}", hash)}};
}

std::string dump_submission_log(const Json& record) {
    // HTTP headers may contain non-UTF-8 bytes. Keep logging non-throwing for those values,
    // and escape terminal controls and line separators on both sinks.
    return record.dump(-1, ' ', true, Json::error_handler_t::replace);
}

Json sampler_json(const ninfer::ResolvedSamplingParameters& sampling) {
    Json out{{"temperature", sampling.temperature},
             {"top_p", sampling.top_p},
             {"top_k", sampling.top_k},
             {"min_p", sampling.min_p},
             {"presence_penalty", sampling.presence_penalty},
             {"frequency_penalty", sampling.frequency_penalty},
             {"seed", sampling.seed},
             {"p_less", sampling.p_less}};
    return out;
}

Json preset_json(const ninfer::SamplingPreset& preset) {
    return Json{{"temperature", preset.temperature},
                {"top_p", preset.top_p},
                {"top_k", preset.top_k},
                {"min_p", preset.min_p},
                {"presence_penalty", preset.presence_penalty},
                {"frequency_penalty", preset.frequency_penalty}};
}

Json overrides_json(const ninfer::SamplingOverrides& overrides) {
    Json result{{"temperature", nullptr},
                {"top_p", nullptr},
                {"top_k", nullptr},
                {"min_p", nullptr},
                {"presence_penalty", nullptr},
                {"frequency_penalty", nullptr},
                {"seed", nullptr},
                {"p_less", overrides.p_less}};
    if (overrides.temperature) { result["temperature"] = *overrides.temperature; }
    if (overrides.top_p) { result["top_p"] = *overrides.top_p; }
    if (overrides.top_k) { result["top_k"] = *overrides.top_k; }
    if (overrides.min_p) { result["min_p"] = *overrides.min_p; }
    if (overrides.presence_penalty) { result["presence_penalty"] = *overrides.presence_penalty; }
    if (overrides.frequency_penalty) { result["frequency_penalty"] = *overrides.frequency_penalty; }
    if (overrides.seed) { result["seed"] = *overrides.seed; }
    return result;
}

const char* stop_cause_name(const GenerationOutcome& outcome) {
    switch (outcome.finish_reason) {
    case FinishReason::StopToken:
        if (outcome.stop_token_kind == StopTokenKind::Eos) { return "eos"; }
        if (outcome.stop_token_kind == StopTokenKind::ContentClose) { return "content_close"; }
        return "other";
    case FinishReason::StopString:
        return "stop_string";
    case FinishReason::OutputLimit:
    case FinishReason::ContextCapacity:
        return "length";
    case FinishReason::Cancelled:
        return "cancelled";
    case FinishReason::None:
        return "other";
    }
    return "other";
}

Json request_json(const RequestLogContext& context) {
    return Json{{"request_id", context.id},
                {"response_id", context.response_id},
                {"protocol", context.protocol},
                {"model", context.model},
                {"stream", context.stream},
                {"cache_write", context.cache_write},
                {"message_count", context.message_count},
                {"requested_output_tokens", context.requested_output_tokens},
                {"requested_output_tokens_source",
                 context.requested_output_tokens_client_set ? "client" : "server_default"},
                {"tool_count", context.tool_count},
                {"tool_choice", tool_choice_name(context.tool_choice)},
                {"has_tool_history", context.has_tool_history},
                {"thinking_token_budget", context.thinking_token_budget
                                              ? Json(*context.thinking_token_budget)
                                              : Json(nullptr)},
                {"thinking_token_budget_param", context.thinking_token_budget_param},
                {"enable_thinking", context.enable_thinking},
                {"reasoning_effort", context.reasoning_effort
                                         ? Json(reasoning_effort_name(*context.reasoning_effort))
                                         : Json(nullptr)},
                {"preserve_thinking", context.preserve_thinking},
                {"preserve_thinking_semantic_change", context.preserve_thinking_semantic_change},
                {"sampling", sampler_json(context.sampling)}};
}

Json rejected_request_json(const RequestRejectionLogContext& context) {
    return Json{{"request_id", context.id},
                {"protocol", context.protocol},
                {"model", context.model},
                {"stream", context.stream},
                {"cache_write", context.cache_write},
                {"message_count", context.message_count},
                {"media_item_count", context.media_item_count},
                {"requested_output_tokens", context.requested_output_tokens},
                {"requested_output_tokens_source",
                 context.requested_output_tokens_client_set ? "client" : "server_default"},
                {"tool_count", context.tool_count},
                {"tool_choice", tool_choice_name(context.tool_choice)},
                {"has_tool_history", context.has_tool_history}};
}

Json error_json(const ApiError& error) {
    Json code  = error.code.empty() ? Json(nullptr) : Json(error.code);
    Json param = error.param.empty() ? Json(nullptr) : Json(error.param);
    return Json{{"status", error.status},
                {"type", error.type},
                {"code", std::move(code)},
                {"param", std::move(param)},
                {"message", error.message}};
}

Json arena_json(const ninfer::ArenaMemorySummary& arena) {
    return Json{{"capacity_bytes", arena.capacity_bytes},
                {"used_bytes", arena.used_bytes},
                {"peak_used_bytes", arena.peak_used_bytes}};
}

Json speculative_json(const GenerationMetrics& metrics) {
    return Json{{"backend", product::speculative_backend_name(metrics.speculative_backend)},
                {"draft_window", metrics.speculative_draft_window},
                {"rounds", metrics.speculative_rounds},
                {"drafted_tokens", metrics.speculative_draft_tokens},
                {"accepted_tokens", metrics.speculative_accepted_tokens},
                {"fallback_steps", metrics.speculative_fallback_steps},
                {"accepted_per_position", metrics.speculative_accepted_per_position},
                {"live_draft_tokens", metrics.speculative_live_draft_tokens},
                {"p_less_draft_temperature", metrics.speculative_p_less_draft_temperature},
                {"rounds_per_draft", metrics.speculative_rounds_per_draft}};
}

// Tokens/second with fixed precision, or "n/a" when the interval is degenerate.
std::string rate(double tokens, double seconds) {
    std::ostringstream out;
    if (seconds > 0.0 && tokens > 0.0) {
        out << std::fixed << std::setprecision(1) << (tokens / seconds) << "tok/s";
    } else {
        out << "n/a";
    }
    return out.str();
}

std::string seconds_str(double seconds) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << seconds << 's';
    return out.str();
}

// Compact resolved-sampler summary. temperature <= 0 is the exact-argmax path.
std::string sampler_str(const ninfer::ResolvedSamplingParameters& sampling) {
    if (sampling.temperature <= 0.0f) { return "greedy"; }
    std::ostringstream out;
    out << std::fixed << std::setprecision(2);
    if (sampling.p_less) {
        out << "p-less temp=" << sampling.temperature << " seed=" << sampling.seed;
        return out.str();
    }
    out << "temp=" << sampling.temperature << " top_p=" << sampling.top_p
        << " top_k=" << sampling.top_k;
    if (sampling.min_p > 0.0f) { out << " min_p=" << sampling.min_p; }
    if (sampling.presence_penalty != 0.0f) { out << " pres=" << sampling.presence_penalty; }
    if (sampling.frequency_penalty != 0.0f) { out << " freq=" << sampling.frequency_penalty; }
    out << " seed=" << sampling.seed;
    return out.str();
}

std::string speculative_str(const GenerationMetrics& metrics) {
    if (metrics.speculative_backend == SpeculativeBackend::None) { return "off"; }
    std::ostringstream out;
    out << product::speculative_backend_name(metrics.speculative_backend) << ' ' << std::fixed
        << std::setprecision(2);
    if (metrics.speculative_rounds > 0) {
        const double per_round = 1.0 + static_cast<double>(metrics.speculative_accepted_tokens) /
                                           static_cast<double>(metrics.speculative_rounds);
        out << per_round << "tok/round";
    } else {
        out << "n/a";
    }
    if (metrics.speculative_draft_tokens > 0) {
        const double accept_pct = 100.0 * static_cast<double>(metrics.speculative_accepted_tokens) /
                                  static_cast<double>(metrics.speculative_draft_tokens);
        out << " (" << std::setprecision(1) << accept_pct << "%)";
    }
    return out.str();
}

bool kv_ram_log_exact_bytes() {
    const char* text = std::getenv("NINFER_KV_RAM_LOG_BYTES");
    return text != nullptr && text[0] != '\0' && text[0] != '0';
}

std::string format_kv_ram_live(const ninfer::MemorySummary& memory, std::uint64_t restores,
                               std::uint64_t evictions, std::uint64_t drops, double save_seconds,
                               double load_seconds) {
    std::ostringstream out;
    out << " kv-ram=" << format_kv_ram_size(memory.kv_ram_used_bytes, kv_ram_log_exact_bytes())
        << " n=" << memory.kv_ram_entry_count << " restores=" << restores << " evicts=" << evictions
        << " drops=" << drops << std::fixed << std::setprecision(0)
        << " save=" << (save_seconds * 1000.0) << "ms load=" << (load_seconds * 1000.0) << "ms";
    return out.str();
}

// Non-zero drop counters as `reason:count,...`.
std::string format_kv_disk_drop_reasons(
    const std::array<std::uint64_t, ninfer::kKvDiskDropReasonCount>& reasons) {
    std::string out;
    for (std::size_t i = 0; i < reasons.size(); ++i) {
        if (reasons[i] == 0) { continue; }
        if (!out.empty()) { out += ','; }
        out += ninfer::kv_disk_drop_reason_name(static_cast<ninfer::KvDiskDropReason>(i));
        out += ':';
        out += std::to_string(reasons[i]);
    }
    return out;
}

std::string
format_kv_disk_live(const ninfer::MemorySummary& memory, std::uint64_t restores,
                    std::uint64_t evictions, std::uint64_t drops,
                    const std::array<std::uint64_t, ninfer::kKvDiskDropReasonCount>& drop_reasons,
                    double save_seconds, double load_seconds,
                    std::optional<double> h2d_seconds = std::nullopt) {
    std::ostringstream out;
    out << " kv-disk=" << format_kv_ram_size(memory.kv_disk_used_bytes, kv_ram_log_exact_bytes())
        << " n=" << memory.kv_disk_entry_count << " restores=" << restores
        << " evicts=" << evictions << " drops=" << drops;
    if (drops != 0) { out << " (" << format_kv_disk_drop_reasons(drop_reasons) << ")"; }
    out << std::fixed << std::setprecision(0) << " spill_completed=" << (save_seconds * 1000.0)
        << "ms load=" << (load_seconds * 1000.0) << "ms";
    if (h2d_seconds) { out << " h2d=" << (*h2d_seconds * 1000.0) << "ms"; }
    return out.str();
}

Json logged_tool_names(const GenerationRequest& request) {
    constexpr std::size_t kMaxToolNames     = 12;
    constexpr std::size_t kMaxToolNameBytes = 48;
    constexpr std::string_view kEllipsis    = "...";
    const auto names = request.tools | std::views::transform([](const ToolDefinition& tool) {
                           return std::string_view(tool.name);
                       });
    std::array<std::string_view, kMaxToolNames> sorted;
    const auto result = std::ranges::partial_sort_copy(names, sorted);
    Json tools        = Json::array();
    for (const std::string_view name : std::ranges::subrange(sorted.begin(), result.out)) {
        // Wire tool names are ASCII. Sort on full names before shortening them for display.
        if (name.size() > kMaxToolNameBytes) {
            tools.push_back(std::string(name.substr(0, kMaxToolNameBytes - kEllipsis.size()))
                                .append(kEllipsis));
        } else {
            tools.push_back(name);
        }
    }
    return tools;
}

std::string build_client_json(const httplib::Headers& headers, const GenerationRequest& request) {
    // Keep this list exact: LiteLLM can forward arbitrary X-* request headers.
    static const std::array<std::string, 7> kClientHeaders{"user-agent",
                                                           "x-title",
                                                           "http-referer",
                                                           "x-litellm-call-id",
                                                           "x-litellm-model-group",
                                                           "anthropic-version",
                                                           "anthropic-beta"};
    // The tool and instruction limits leave room for headers even at maximum JSON escape expansion.
    const auto tail =
        dump_submission_log(Json{{"tool_names", logged_tool_names(request)},
                                 {"system_instruction", leading_instruction_json(request)}});
    std::string result     = R"({"headers":{)";
    const auto fixed_bytes = result.size() + 1 + tail.size() + kTruncationMember.size();
    std::size_t remaining  = kMaxClientJsonBytes - fixed_bytes;
    std::size_t inspected  = 0;
    bool truncated         = false;
    bool budget_exhausted  = false;
    bool first_header      = true;
    for (const auto& name : kClientHeaders) {
        // Walk only this key's bucket. equal_range would traverse all duplicates up front,
        // even when the log budget only permits the first few.
        const auto bucket = headers.bucket(name);
        const auto end    = headers.end(bucket);
        std::vector<std::pair<std::string, std::string>> values;
        for (auto it = headers.begin(bucket); it != end; ++it) {
            if (!headers.key_eq()(it->first, name)) { continue; }
            if (inspected == kMaxHeaderValues) {
                budget_exhausted = true;
                break;
            }
            ++inspected;
            const std::string_view raw = it->second;
            auto value = bounded_header_value(name == "http-referer" ? referer_identity(raw) : raw);
            auto encoded = dump_submission_log(Json(value.text));
            // Count each value independently, including array commas and a first value's key
            // and brackets. The allowlisted keys need no escaping.
            const std::size_t framing = values.empty() ? name.size() + 5 + !first_header : 1;
            if (framing + encoded.size() > remaining) {
                budget_exhausted = true;
                break;
            }
            remaining -= framing + encoded.size();
            truncated |= value.truncated;
            values.emplace_back(std::move(value.text), std::move(encoded));
        }
        if (!values.empty()) {
            std::ranges::sort(values);
            if (!first_header) { result += ','; }
            first_header = false;
            result.append("\"").append(name).append("\":[");
            for (const auto& value : values) { result.append(value.second).append(","); }
            result.back() = ']';
        }
        if (budget_exhausted) { break; }
    }
    result.append("},").append(tail, 1);
    if (truncated || budget_exhausted) {
        result.pop_back();
        result.append(kTruncationMember).append("}");
    }
    return result;
}

} // namespace

RequestClientLog RequestClientLog::build(const httplib::Request& http,
                                         const GenerationRequest& request) {
    RequestClientLog client;
    try {
        client.json_ = build_client_json(http.headers, request);
    } catch (const std::bad_alloc&) {
        // A diagnostic allocation must not fail an already submitted request.
        return {};
    }
    return client;
}

std::string_view RequestClientLog::json() const noexcept {
    if (!json_.empty()) { return json_; }
    return R"({"headers":{},"tool_names":[],"system_instruction":null,"truncated":true})";
}

RequestLogContext make_request_log_context(std::uint64_t id, std::string response_id,
                                           std::string protocol, const GenerationRequest& request,
                                           const PreparedRequest& prepared,
                                           double synchronous_prepare_seconds) {
    RequestLogContext context;
    context.id                                 = id;
    context.response_id                        = std::move(response_id);
    context.protocol                           = std::move(protocol);
    context.model                              = request.model;
    context.stream                             = request.stream;
    context.cache_write                        = request.cache_write;
    context.message_count                      = request.messages.size();
    context.requested_output_tokens            = request.max_tokens;
    context.requested_output_tokens_client_set = request.max_tokens_set;
    context.tool_count                         = request.tools.size();
    context.tool_choice                        = request.tool_choice;
    context.has_tool_history                   = request.has_tool_history();
    for (const ChatTurn& turn : request.messages) {
        if (turn.role != ChatRole::Assistant) { continue; }
        ++context.assistant_message_count;
        if (!turn.reasoning_content.empty()) { ++context.assistant_reasoning_count; }
    }
    for (const std::string& field : request.history_reasoning_fields) {
        if (!context.history_reasoning_fields.empty()) { context.history_reasoning_fields += ','; }
        context.history_reasoning_fields += field;
    }
    context.history_reasoning_conflict_count     = request.history_reasoning_conflict_count;
    context.history_reasoning_longer_loser_count = request.history_reasoning_longer_loser_count;
    context.thinking_token_budget                = prepared.thinking_token_budget;
    context.thinking_token_budget_param          = request.thinking_token_budget_param;
    context.enable_thinking                      = prepared.enable_thinking;
    context.reasoning_effort                     = prepared.reasoning_effort;
    context.preserve_thinking                    = prepared.preserve_thinking;
    context.preserve_thinking_semantic_change    = prepared.preserve_thinking_semantic_change;
    context.sampling                             = prepared.sampling;
    context.synchronous_prepare_seconds          = synchronous_prepare_seconds;
    return context;
}

RequestRejectionLogContext make_request_rejection_log_context(std::uint64_t id,
                                                              std::string protocol,
                                                              const GenerationRequest& request,
                                                              ApiError error) {
    RequestRejectionLogContext context;
    context.id                                 = id;
    context.protocol                           = std::move(protocol);
    context.model                              = request.model;
    context.stream                             = request.stream;
    context.cache_write                        = request.cache_write;
    context.message_count                      = request.messages.size();
    context.media_item_count                   = request.media_item_count();
    context.requested_output_tokens            = request.max_tokens;
    context.requested_output_tokens_client_set = request.max_tokens_set;
    context.tool_count                         = request.tools.size();
    context.tool_choice                        = request.tool_choice;
    context.has_tool_history                   = request.has_tool_history();
    context.error                              = std::move(error);
    return context;
}

std::string format_request_prepare(const RequestPreparationLogContext& context) {
    std::ostringstream out;
    out << "[req " << context.id << "] " << context.protocol << " preparing"
        << " msgs=" << context.message_count << " tools=" << context.tool_count
        << " body_bytes=" << context.body_bytes << " parse=" << std::fixed << std::setprecision(0)
        << context.parse_seconds * 1000.0 << "ms";
    return out.str();
}

std::string format_request_start(const RequestLogContext& context, const RequestClientLog& client) {
    std::ostringstream out;
    out << "[req " << context.id << "] " << context.protocol << ' '
        << (context.stream ? "stream" : "non-stream") << " msgs=" << context.message_count
        << " max_tokens=" << context.requested_output_tokens << ' '
        << (context.requested_output_tokens_client_set ? "(client)" : "(server default)")
        << " tools=" << context.tool_count
        << " tool_choice=" << tool_choice_name(context.tool_choice)
        << " tool_history=" << (context.has_tool_history ? "yes" : "no")
        << " history_reasoning=" << context.assistant_reasoning_count << '/'
        << context.assistant_message_count;
    if (!context.history_reasoning_fields.empty()) {
        out << '(' << context.history_reasoning_fields;
        if (context.history_reasoning_conflict_count != 0) {
            out << ";conflicts=" << context.history_reasoning_conflict_count;
        }
        if (context.history_reasoning_longer_loser_count != 0) {
            out << ";longer_loser=" << context.history_reasoning_longer_loser_count;
        }
        out << ')';
    }
    out << " thinking=" << (context.enable_thinking ? "on" : "off")
        << " preserve_thinking=" << (context.preserve_thinking ? "on" : "off")
        << " preserve_change=" << (context.preserve_thinking_semantic_change ? "yes" : "no")
        << " prepare_sync=" << std::fixed << std::setprecision(0)
        << context.synchronous_prepare_seconds * 1000.0 << "ms"
        << " sampler=[" << sampler_str(context.sampling) << "]"
        << " client=" << client.json() << " \xE2\x86\x92 submitted";
    return out.str();
}

void log_longer_reasoning_sources(std::uint64_t request_id, const GenerationRequest& request) {
    if (request.history_reasoning_longer_loser_count == 0) { return; }
    std::ostringstream out;
    out << "[req " << request_id << "] assistant reasoning replay: longer_loser="
        << request.history_reasoning_longer_loser_count;
    for (const auto& message : request.history_reasoning_longer_sources) {
        out << "; messages[" << message.message_index << "] winner=" << message.winner.field << '('
            << message.winner.bytes << " bytes)";
        for (const auto& source : message.longer_sources) {
            out << " longer=" << source.field << '(' << source.bytes << " bytes)";
        }
    }
    write_console_log(ConsoleLogLevel::Warning, out.str());
}

namespace {

const char* recovery_stage_name(ninfer::RecoveryEventKind kind) noexcept {
    switch (kind) {
    case ninfer::RecoveryEventKind::CycleExclusion:
        return "cycle_exclusion";
    case ninfer::RecoveryEventKind::RetryTriggered:
        return "retry_triggered";
    case ninfer::RecoveryEventKind::RetryStarted:
        return "retry_started";
    case ninfer::RecoveryEventKind::RetryPrefillComplete:
        return "retry_prefill_complete";
    case ninfer::RecoveryEventKind::ReplayDiscarded:
        return "replay_discarded";
    case ninfer::RecoveryEventKind::Finished:
        return "finished";
    case ninfer::RecoveryEventKind::Exhausted:
        return "exhausted";
    case ninfer::RecoveryEventKind::ForcedToolCall:
        return "forced_tool_call";
    case ninfer::RecoveryEventKind::ToolGrammar:
        return "tool_grammar";
    case ninfer::RecoveryEventKind::LoopCut:
        return "loop_cut";
    case ninfer::RecoveryEventKind::LoopKept:
        return "loop_kept";
    case ninfer::RecoveryEventKind::CloseHidden:
        return "close_hidden";
    case ninfer::RecoveryEventKind::CloseReleased:
        return "close_released";
    case ninfer::RecoveryEventKind::CloseDropped:
        return "close_dropped";
    }
    return "unknown";
}

std::string_view tool_grammar_cause(ninfer::ToolGrammarIssue cause) noexcept {
    switch (cause) {
    case ninfer::ToolGrammarIssue::FramingMismatch:
        return "framing_mismatch";
    case ninfer::ToolGrammarIssue::SchemaInvalid:
        return "schema_invalid";
    case ninfer::ToolGrammarIssue::Truncated:
        return "truncated";
    case ninfer::ToolGrammarIssue::None:
        return "unknown";
    }
    return "unknown";
}

std::string_view tool_token_source(ninfer::ToolTokenSource source) noexcept {
    switch (source) {
    case ninfer::ToolTokenSource::Decode:
        return "plain_decode";
    case ninfer::ToolTokenSource::Draft:
        return "dspark_draft";
    case ninfer::ToolTokenSource::Correction:
        return "dspark_correction";
    case ninfer::ToolTokenSource::Bonus:
        return "dspark_bonus";
    }
    return "unknown";
}

std::string_view tool_retry_disposition(ninfer::ToolRetryDisposition disposition) noexcept {
    switch (disposition) {
    case ninfer::ToolRetryDisposition::Cancelled:
        return "cancelled";
    case ninfer::ToolRetryDisposition::Truncated:
        return "truncated";
    case ninfer::ToolRetryDisposition::Replaced:
        return "replaced";
    case ninfer::ToolRetryDisposition::Exhausted:
        return "exhausted";
    }
    return "unknown";
}

Json tool_grammar_json(const ninfer::ToolGrammarDiagnostic& diagnostic) {
    return Json{
        {"cause", tool_grammar_cause(diagnostic.cause)},
        {"tool", diagnostic.tool},
        {"parameter", diagnostic.parameter},
        {"error", diagnostic.detail},
        {"byte_offset", diagnostic.byte_offset},
        {"excerpt_offset", diagnostic.excerpt_offset},
        {"excerpt", diagnostic.excerpt},
        {"token_ids", diagnostic.token_ids},
        {"token_text", diagnostic.token_text},
        {"source", diagnostic.source ? Json(tool_token_source(*diagnostic.source)) : Json(nullptr)},
        {"mask_admitted",
         diagnostic.mask_admitted ? Json(*diagnostic.mask_admitted) : Json(nullptr)},
        {"attempt", diagnostic.attempt},
        {"outcome", diagnostic.outcome},
        {"retry_disposition", diagnostic.retry_disposition
                                  ? Json(tool_retry_disposition(*diagnostic.retry_disposition))
                                  : Json(nullptr)}};
}

} // namespace

std::string format_recovery_event(std::uint64_t request_id, const ninfer::RecoveryEvent& event) {
    if (event.tool_grammar) {
        return "[req " + std::to_string(request_id) + "] tool_grammar " +
               tool_grammar_json(*event.tool_grammar)
                   .dump(-1, ' ', false, Json::error_handler_t::replace);
    }
    const char* const stage = recovery_stage_name(event.kind);
    std::ostringstream out;
    out << "[req " << request_id << "] recovery event=" << stage << " cause=" << event.cause
        << " attempts=" << event.attempts << " cycle_exclusions=" << event.cycle_exclusions
        << " attempt_cycle_exclusions=" << event.attempt_cycle_exclusions
        << " exclusion_1=" << event.exclusion_positions[0]
        << " exclusion_10=" << event.exclusion_positions[1]
        << " exclusion_20=" << event.exclusion_positions[2]
        << " discarded_tool_calls=" << event.discarded_tool_calls
        << " discarded_reasoning_tokens=" << event.discarded_reasoning_tokens
        << " framing_repairs=" << event.framing_repairs
        << " discarded_output_tokens=" << event.discarded_output_tokens
        << " discarded_content_tokens=" << event.discarded_content_tokens
        << " gen=" << event.generated_tokens << " remaining=" << event.remaining_tokens;
    if (event.loop) {
        out << " loop_position=" << event.loop->position << " loop_period=" << event.loop->period
            << " loop_repeated=" << event.loop->repeated << " kept=" << event.loop->kept_tokens;
    }
    if (event.hidden_close) {
        out << " close_position=" << event.hidden_close->position
            << " following=" << event.hidden_close->following_tokens;
    }
    if (event.sampling) {
        const auto& sampling = *event.sampling;
        out << " p_less=" << sampling.p_less << " temperature=" << sampling.temperature
            << " top_k=" << sampling.top_k << " top_p=" << sampling.top_p
            << " min_p=" << sampling.min_p << " presence_penalty=" << sampling.presence_penalty
            << " frequency_penalty=" << sampling.frequency_penalty << " seed=" << sampling.seed;
    }
    if (event.enable_thinking.has_value()) {
        out << " thinking=" << (*event.enable_thinking ? "on" : "off");
    }
    if (event.kind == ninfer::RecoveryEventKind::CycleExclusion) {
        out << " action=exclude_one_root_token";
    }
    return out.str();
}

std::string format_request_rejected(const RequestRejectionLogContext& context) {
    std::ostringstream out;
    out << "[req " << context.id << "] rejected phase=prepare protocol=" << context.protocol << ' '
        << (context.stream ? "stream" : "non-stream") << " msgs=" << context.message_count
        << " media=" << context.media_item_count << " tools=" << context.tool_count
        << " status=" << context.error.status;
    if (!context.error.code.empty()) { out << " code=" << context.error.code; }
    out << " message=" << context.error.message;
    return out.str();
}

std::string format_request_done(const RequestLogContext& context,
                                const GenerationOutcome& outcome) {
    const GenerationMetrics& metrics = outcome.metrics;
    const double ttft_ms             = metrics.ttft_seconds * 1000.0;
    // Same token bases as usage.prompt_tokens_details.ninfer.{prefill,decode}.
    const double decode_tokens = static_cast<double>(
        decode_eval_tokens(outcome.completion_tokens, metrics.recovery.prefill_samples));
    const double computed_prefill_tokens = static_cast<double>(prefill_eval_tokens(
        outcome.prompt_tokens, static_cast<int>(metrics.prefix_cache_hit_tokens)));

    std::ostringstream out;
    out << "[req " << context.id << "] done finish=" << finish_reason_name(outcome.finish_reason)
        << " stop_cause=" << stop_cause_name(outcome);
    if (!outcome.tool_calls.empty()) { out << " tool_calls=" << outcome.tool_calls.size(); }
    out << " prompt=" << outcome.prompt_tokens << " gen=" << outcome.completion_tokens
        << " cache=" << metrics.prefix_cache_hit_tokens
        << " system_cached=" << metrics.system_prompt_cache_hit_tokens << "tok"
        << " reuse=" << prefix_reuse_path_name(metrics.prefix_reuse_path)
        << " reuse_source=" << prefix_reuse_source_name(metrics.prefix_reuse_source)
        << format_context_checkpoint(metrics.restored_context_checkpoint_tokens,
                                     metrics.captured_context_checkpoint_tokens);
    auto append_copy_ms = [&](const char* name, double seconds) {
        if (!(seconds > 0.0)) { return; }
        out << ' ' << name << '=' << std::fixed << std::setprecision(0) << (seconds * 1000.0)
            << "ms";
    };
    append_copy_ms("kv_ram_save", metrics.kv_ram_save_seconds);
    append_copy_ms("kv_ram_load", metrics.kv_ram_load_seconds);
    append_copy_ms("kv_disk_save", metrics.kv_disk_save_seconds);
    append_copy_ms("kv_disk_load", metrics.kv_disk_load_seconds);
    append_copy_ms("kv_disk_h2d", metrics.kv_disk_h2d_seconds);
    if (!outcome.ignored_qwen_tool_call_names.empty()) {
        out << " ignored_tool_calls=";
        for (std::size_t i = 0; i < outcome.ignored_qwen_tool_call_names.size(); ++i) {
            if (i != 0) { out << ','; }
            out << outcome.ignored_qwen_tool_call_names[i];
        }
    }
    out << " ttft=" << std::fixed << std::setprecision(0) << ttft_ms << "ms"
        << " prefill=" << rate(computed_prefill_tokens, metrics.prefill_seconds)
        << " decode=" << rate(decode_tokens, metrics.decode_seconds)
        << " wall=" << seconds_str(metrics.total_seconds)
        << " speculative=" << speculative_str(metrics);
    return out.str();
}

std::string format_ignored_qwen_tool_call_markup(const RequestLogContext& context,
                                                 const GenerationOutcome& outcome) {
    std::ostringstream out;
    out << "[req " << context.id
        << "] ignored Qwen tool-call markup because the request is not tool-capable "
           "(no tools, or tool_choice=none); returning markup as content names=";
    for (std::size_t i = 0; i < outcome.ignored_qwen_tool_call_names.size(); ++i) {
        if (i != 0) { out << ','; }
        out << outcome.ignored_qwen_tool_call_names[i];
    }
    out << " tools=" << context.tool_count
        << " tool_choice=" << tool_choice_name(context.tool_choice)
        << " tool_history=" << (context.has_tool_history ? "yes" : "no");
    return out.str();
}

std::string format_request_error(const RequestLogContext& context, std::string_view message) {
    std::ostringstream out;
    out << "[req " << context.id << "] error " << message;
    return out.str();
}

std::string format_kv_ram_size(std::uint64_t bytes, bool exact_bytes) {
    if (exact_bytes) { return std::to_string(bytes) + " B"; }
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    std::ostringstream out;
    if (bytes % kMiB == 0) {
        out << (bytes / kMiB) << " MiB";
    } else {
        out << std::fixed << std::setprecision(1)
            << static_cast<double>(bytes) / static_cast<double>(kMiB) << " MiB";
    }
    return out.str();
}

std::string format_kv_ram_occupancy(const ninfer::MemorySummary& memory) {
    if (memory.kv_ram_capacity_bytes == 0) { return "off"; }
    const bool exact = kv_ram_log_exact_bytes();
    std::ostringstream out;
    out << format_kv_ram_size(memory.kv_ram_capacity_bytes, exact)
        << " used=" << format_kv_ram_size(memory.kv_ram_used_bytes, exact)
        << " entries=" << memory.kv_ram_entry_count;
    return out.str();
}

std::string format_kv_disk_occupancy(const ninfer::MemorySummary& memory) {
    if (memory.kv_disk_capacity_bytes == 0) { return "off"; }
    const bool exact = kv_ram_log_exact_bytes();
    std::ostringstream out;
    out << format_kv_ram_size(memory.kv_disk_capacity_bytes, exact)
        << " used=" << format_kv_ram_size(memory.kv_disk_used_bytes, exact)
        << " entries=" << memory.kv_disk_entry_count;
    return out.str();
}

std::string format_throughput(const ThroughputReport& report) {
    const double prefill_rate =
        report.interval_seconds > 0.0
            ? static_cast<double>(report.computed_prefill_tokens) / report.interval_seconds
            : 0.0;
    const double decode_rate =
        report.interval_seconds > 0.0
            ? static_cast<double>(report.committed_decode_tokens) / report.interval_seconds
            : 0.0;
    std::ostringstream out;
    out << "throughput interval=" << std::fixed << std::setprecision(3) << report.interval_seconds
        << "s prefill=" << std::setprecision(1) << prefill_rate << "tok/s decode=" << decode_rate
        << "tok/s running=" << report.scheduler.running_requests
        << " prefilling=" << report.scheduler.prefilling_requests
        << " decode_ready=" << report.scheduler.decode_ready_requests
        << " kv_blocked=" << report.scheduler.kv_growth_blocked_requests
        << " kv_suspended=" << report.scheduler.kv_suspended_requests
        << " waiting=" << report.scheduler.waiting_requests << " avg_decode_batch=";
    if (report.decode_rounds == 0) {
        out << "n/a";
    } else {
        out << std::setprecision(2)
            << static_cast<double>(report.decode_row_rounds) /
                   static_cast<double>(report.decode_rounds);
    }
    if (report.kv_ram_capacity_bytes != 0) {
        ninfer::MemorySummary occupancy;
        occupancy.kv_ram_capacity_bytes = report.kv_ram_capacity_bytes;
        occupancy.kv_ram_used_bytes     = report.kv_ram_used_bytes;
        occupancy.kv_ram_entry_count    = report.kv_ram_entry_count;
        out << format_kv_ram_live(occupancy, report.scheduler.kv_ram_restores,
                                  report.scheduler.kv_ram_evictions, report.scheduler.kv_ram_drops,
                                  report.kv_ram_save_seconds, report.kv_ram_load_seconds);
    }
    if (report.kv_disk_capacity_bytes != 0) {
        ninfer::MemorySummary occupancy;
        occupancy.kv_disk_capacity_bytes = report.kv_disk_capacity_bytes;
        occupancy.kv_disk_used_bytes     = report.kv_disk_used_bytes;
        occupancy.kv_disk_entry_count    = report.kv_disk_entry_count;
        out << format_kv_disk_live(
            occupancy, report.scheduler.kv_disk_restores, report.scheduler.kv_disk_evictions,
            report.scheduler.kv_disk_drops, report.scheduler.kv_disk_drop_reasons,
            report.kv_disk_save_seconds, report.kv_disk_load_seconds);
        out << " storage=" << std::fixed << std::setprecision(1)
            << static_cast<double>(report.scheduler.kv_disk_storage_bytes) / (1024.0 * 1024.0)
            << "MiB work=";
        bool active            = false;
        const auto append_work = [&](const char* name, bool enabled) {
            if (!enabled) { return; }
            if (active) { out << ','; }
            out << name;
            active = true;
        };
        append_work("spill", report.scheduler.kv_disk_spill_active);
        append_work("defrag", report.scheduler.kv_disk_defrag_active);
        append_work("restore", report.scheduler.kv_disk_restore_active);
        if (!active) { out << "idle"; }
        out << " pending=" << report.scheduler.kv_disk_pending_jobs;
        if (report.scheduler.kv_disk_spill_active) {
            out << " spill_age=" << std::fixed << std::setprecision(1)
                << report.scheduler.kv_disk_spill_elapsed_seconds << 's';
        }
    }
    if (report.scheduler.gpu_kv_main_capacity_pages != 0 ||
        report.scheduler.gpu_kv_spec_capacity_pages != 0) {
        out << " gpu-kv=" << report.scheduler.gpu_kv_main_entitled_pages << "/"
            << report.scheduler.gpu_kv_main_capacity_pages;
        if (report.scheduler.gpu_kv_spec_capacity_pages != 0) {
            out << " spec=" << report.scheduler.gpu_kv_spec_entitled_pages << "/"
                << report.scheduler.gpu_kv_spec_capacity_pages;
        }
    }
    if (report.kv_disk_h2d_seconds > 0.0) {
        out << " h2d=" << std::fixed << std::setprecision(0)
            << (report.kv_disk_h2d_seconds * 1000.0) << "ms";
    }
    if (report.scheduler.kv_cache_fallbacks != 0) {
        out << " cache_fallbacks=" << report.scheduler.kv_cache_fallbacks;
    }
    return out.str();
}

std::string format_server_start_json(const std::string& server_instance_id,
                                     std::uint64_t timestamp_unix_ms, const ServeOptions& options,
                                     const ninfer::ModelSamplingDefaults& sampling_defaults,
                                     const std::string& public_model_id,
                                     const ninfer::LoadSummary& load,
                                     const ninfer::MemorySummary& memory,
                                     const ServerLogEnvironment& environment,
                                     std::optional<std::uint64_t> artifact_size_bytes) {
    Json record = event_base(server_instance_id, timestamp_unix_ms, "server_start");

    Json artifact_size = nullptr;
    if (artifact_size_bytes.has_value()) { artifact_size = *artifact_size_bytes; }

    record["server"] =
        Json{{"host", options.host},
             {"port", options.port},
             {"public_model_id", public_model_id},
             {"api_key_configured", !options.api_key.empty()},
             {"cors_enabled", options.enable_cors},
             {"max_request_bytes", options.max_request_bytes},
             {"request_log_jsonl", options.request_log_jsonl},
             {"default_output_tokens", options.default_max_tokens},
             {"default_thinking", options.enable_thinking},
             {"default_thinking_token_budget", options.default_thinking_token_budget
                                                   ? Json(*options.default_thinking_token_budget)
                                                   : Json(nullptr)},
             {"default_preserve_thinking", options.preserve_thinking}};
    record["artifact"] = Json{{"path", options.artifact_path},
                              {"size_bytes", std::move(artifact_size)},
                              {"target", load.target},
                              {"weights_id", load.weights_id},
                              {"bytes_read", load.artifact_bytes_read},
                              {"host_to_device_bytes", load.host_to_device_bytes},
                              {"mapped_host_bytes", load.mapped_host_bytes},
                              {"peak_staging_bytes", load.peak_staging_bytes},
                              {"tensor_count", load.tensor_count},
                              {"resource_count", load.resource_count},
                              {"load_seconds", load.load_seconds},
                              {"upload_seconds", load.upload_seconds}};
    record["engine"]   = Json{
        {"device", options.device},
        {"max_context", options.max_context},
        {"kv_capacity_mode", kv_capacity_mode_name(memory.kv_capacity_mode)},
        {"kv_capacity", memory.kv_capacity},
        {"kv_capacity_page_groups", memory.kv_capacity_page_groups},
        {"kv_capacity_max_page_groups", memory.kv_capacity_max_page_groups},
        {"max_concurrency", options.max_concurrency},
        {"max_pending_requests", options.max_pending_requests},
        {"pending_timeout_ms", options.pending_timeout_ms},
        {"prefill_chunk", options.prefill_chunk},
        {"log_stats_interval_ms", options.log_stats_interval_ms},
        {"kv_cache", kv_cache_name(options.kv_cache)},
        {"vision", options.enable_vision},
        {"cuda_graph", options.use_cuda_graph},
        {"prefix_reuse", options.allow_prefix_reuse},
        {"kv_ram_capacity_bytes", memory.kv_ram_capacity_bytes},
        {"kv_ram_used_bytes", memory.kv_ram_used_bytes},
        {"kv_ram_entry_count", memory.kv_ram_entry_count},
        {"kv_disk_capacity_bytes", memory.kv_disk_capacity_bytes},
        {"kv_disk_used_bytes", memory.kv_disk_used_bytes},
        {"kv_disk_entry_count", memory.kv_disk_entry_count},
        {"speculative_backend", product::speculative_backend_name(options.speculative.backend)},
        {"speculative_draft_window", options.speculative.draft_tokens},
        {"proposal_head", proposal_head_name(options.speculative.proposal_head)}};
    record["sampling_defaults"] =
        Json{{"thinking", preset_json(sampling_defaults.thinking)},
             {"non_thinking", preset_json(sampling_defaults.non_thinking)},
             {"server_overrides", overrides_json(options.sampling_overrides)},
             {"omitted_seed", "random"},
             {"greedy", options.greedy}};
    record["memory"] =
        Json{{"weights", arena_json(memory.weights)},
             {"sequence", arena_json(memory.sequence)},
             {"workspace", arena_json(memory.workspace)},
             {"request_transient", arena_json(memory.request_transient)},
             {"minimum_runtime_reservation_bytes", memory.minimum_runtime_reservation_bytes},
             {"kv_capacity_increment_bytes", memory.kv_capacity_increment_bytes},
             {"runtime_reservation_bytes", memory.runtime_reservation_bytes},
             {"available_after_weights_bytes", memory.available_after_weights_bytes},
             {"available_after_startup_bytes", memory.available_after_startup_bytes},
             {"kv_capacity_headroom_bytes", memory.kv_capacity_headroom_bytes},
             {"planned_slack_bytes", memory.planned_slack_bytes},
             {"cuda_graph_allowance_bytes", memory.cuda_graph_allowance_bytes},
             {"cuda_graph_observed_bytes", memory.cuda_graph_observed_bytes},
             {"kv_payload_bytes", memory.kv_payload_bytes},
             {"kv_ram_capacity_bytes", memory.kv_ram_capacity_bytes},
             {"kv_ram_used_bytes", memory.kv_ram_used_bytes},
             {"kv_ram_entry_count", memory.kv_ram_entry_count},
             {"kv_disk_capacity_bytes", memory.kv_disk_capacity_bytes},
             {"kv_disk_used_bytes", memory.kv_disk_used_bytes},
             {"kv_disk_entry_count", memory.kv_disk_entry_count}};
    record["environment"] =
        Json{{"device", environment.device},
             {"gpu_name", environment.gpu_name},
             {"gpu_uuid", environment.gpu_uuid},
             {"total_device_memory_bytes", environment.total_device_memory_bytes},
             {"compute_capability_major", environment.compute_capability_major},
             {"compute_capability_minor", environment.compute_capability_minor},
             {"cuda_compile_version", environment.cuda_compile_version},
             {"cuda_runtime_version", environment.cuda_runtime_version},
             {"cuda_driver_version", environment.cuda_driver_version}};
    record["argv"] = options.startup_argv;
    return record.dump();
}

std::string format_request_prepare_json(const std::string& server_instance_id,
                                        std::uint64_t timestamp_unix_ms,
                                        const RequestPreparationLogContext& context) {
    Json record       = event_base(server_instance_id, timestamp_unix_ms, "request_prepare");
    record["request"] = Json{{"request_id", context.id},
                             {"protocol", context.protocol},
                             {"body_bytes", context.body_bytes},
                             {"message_count", context.message_count},
                             {"tool_count", context.tool_count}};
    record["timings_seconds"] = Json{{"parse", context.parse_seconds}};
    return record.dump();
}

std::string format_request_start_json(const std::string& server_instance_id,
                                      std::uint64_t timestamp_unix_ms,
                                      const RequestLogContext& context,
                                      const RequestClientLog& client) {
    Json record               = event_base(server_instance_id, timestamp_unix_ms, "request_start");
    record["timings_seconds"] = Json{{"synchronous_prepare", context.synchronous_prepare_seconds}};
    record["request"]         = request_json(context);
    auto line                 = dump_submission_log(record);
    // Ordered JSON ends with the request object's closing brace and the event's closing brace.
    // Splice in the same serialized client object already used for stderr.
    line.resize(line.size() - 2);
    line.append(R"(,"client":)").append(client.json()).append("}}");
    return line;
}

std::string format_request_rejected_json(const std::string& server_instance_id,
                                         std::uint64_t timestamp_unix_ms,
                                         const RequestRejectionLogContext& context) {
    Json record       = event_base(server_instance_id, timestamp_unix_ms, "request_rejected");
    record["phase"]   = "prepare";
    record["request"] = rejected_request_json(context);
    record["error"]   = error_json(context.error);
    return record.dump();
}

std::string format_request_done_json(const std::string& server_instance_id,
                                     std::uint64_t timestamp_unix_ms,
                                     const RequestLogContext& context,
                                     const GenerationOutcome& outcome) {
    Json record       = event_base(server_instance_id, timestamp_unix_ms, "request_done");
    record["request"] = request_json(context);
    record["result"] =
        Json{{"finish_reason", finish_reason_name(outcome.finish_reason)},
             {"stop_cause", stop_cause_name(outcome)},
             {"prompt_tokens", outcome.prompt_tokens},
             {"completion_tokens", outcome.completion_tokens},
             {"computed_prefill_tokens",
              prefill_eval_tokens(outcome.prompt_tokens,
                                  static_cast<int>(outcome.metrics.prefix_cache_hit_tokens))},
             {"prefix_cache_hit_tokens", outcome.metrics.prefix_cache_hit_tokens},
             {"system_prompt_cache_hit_tokens", outcome.metrics.system_prompt_cache_hit_tokens},
             {"longest_kept_prefix_tokens", outcome.metrics.longest_kept_prefix_tokens
                                                ? Json(*outcome.metrics.longest_kept_prefix_tokens)
                                                : Json(nullptr)},
             {"prefix_reuse_path", prefix_reuse_path_name(outcome.metrics.prefix_reuse_path)},
             {"reuse_source", prefix_reuse_source_name(outcome.metrics.prefix_reuse_source)},
             {"context_checkpoint",
              context_checkpoint_json(outcome.metrics.restored_context_checkpoint_tokens,
                                      outcome.metrics.captured_context_checkpoint_tokens)},
             {"tool_call_count", outcome.tool_calls.size()},
             {"ignored_qwen_tool_call_names", outcome.ignored_qwen_tool_call_names}};
    const GenerationRecoveryStats& recovery = outcome.metrics.recovery;
    record["reasoning_limit"]               = reasoning_limit_json(outcome.metrics.reasoning_limit);
    record["recovery"] = Json{{"attempts", recovery.attempts},
                              {"discarded_tool_calls", recovery.discarded_tool_calls},
                              {"discarded_reasoning_tokens", recovery.discarded_reasoning_tokens},
                              {"discarded_output_tokens", recovery.discarded_output_tokens},
                              {"framing_repairs", recovery.framing_repairs},
                              {"discarded_content_tokens", recovery.discarded_content_tokens},
                              {"tool_free_retry", recovery.tool_free_retry},
                              {"reasoning_loop_cuts", recovery.reasoning_loop_cuts},
                              {"reasoning_loop_closes", recovery.reasoning_loop_closes},
                              {"tool_loop_redraws", recovery.tool_loop_redraws},
                              {"content_closes_hidden", recovery.content_closes_hidden},
                              {"content_closes_released", recovery.content_closes_released},
                              {"prefill_samples", recovery.prefill_samples},
                              {"prefill_tokens", recovery.prefill_tokens},
                              {"prepare_seconds", recovery.prepare_seconds},
                              {"prefill_seconds", recovery.prefill_seconds},
                              {"cycle_exclusions", recovery.cycle_exclusions}};
    record["timings_seconds"] = Json{{"prepare", outcome.metrics.prepare_seconds},
                                     {"prepare_cpu", outcome.metrics.prepare_cpu_seconds},
                                     {"media_wait", outcome.metrics.media_wait_seconds},
                                     {"media_fetch", outcome.metrics.media_fetch_seconds},
                                     {"queued", outcome.metrics.queued_seconds},
                                     {"copy_hold", outcome.metrics.copy_hold_seconds},
                                     {"ttft", outcome.metrics.ttft_seconds},
                                     {"vision", outcome.metrics.vision_seconds},
                                     {"prefill", outcome.metrics.prefill_seconds},
                                     {"decode", outcome.metrics.decode_seconds},
                                     {"total", outcome.metrics.total_seconds},
                                     {"recovery_prepare", recovery.prepare_seconds},
                                     {"recovery_prefill", recovery.prefill_seconds},
                                     {"kv_ram_save", outcome.metrics.kv_ram_save_seconds},
                                     {"kv_ram_load", outcome.metrics.kv_ram_load_seconds},
                                     {"kv_disk_save", outcome.metrics.kv_disk_save_seconds},
                                     {"kv_disk_load", outcome.metrics.kv_disk_load_seconds},
                                     {"kv_disk_h2d", outcome.metrics.kv_disk_h2d_seconds},
                                     {"http_tail", outcome.metrics.http_tail_seconds}};
    const auto& phases        = outcome.metrics.prefill_phases;
    if (phases.full_forward_seconds > 0.0 || phases.encoder_seconds > 0.0) {
        record["prefill_phases_seconds"] = Json{{"host_engram", phases.host_engram_seconds},
                                                {"full_forward", phases.full_forward_seconds},
                                                {"encoder", phases.encoder_seconds},
                                                {"tail", phases.tail_seconds},
                                                {"helper_wait", phases.helper_wait_seconds},
                                                {"helper_settle", phases.helper_settle_seconds}};
    }
    record["speculative"] = speculative_json(outcome.metrics);
    return record.dump();
}

std::string format_recovery_event_json(const std::string& server_instance_id,
                                       std::uint64_t timestamp_unix_ms, std::uint64_t request_id,
                                       const ninfer::RecoveryEvent& event) {
    if (event.tool_grammar) {
        auto record       = event_base(server_instance_id, timestamp_unix_ms, "tool_grammar");
        record["request"] = Json{{"id", request_id}};
        record.update(tool_grammar_json(*event.tool_grammar));
        return record.dump(-1, ' ', false, Json::error_handler_t::replace);
    }
    Json record                = event_base(server_instance_id, timestamp_unix_ms, "recovery");
    record["request"]          = Json{{"id", request_id}};
    record["kind"]             = recovery_stage_name(event.kind);
    record["cause"]            = event.cause;
    record["attempts"]         = event.attempts;
    record["cycle_exclusions"] = event.cycle_exclusions;
    record["attempt_cycle_exclusions"]   = event.attempt_cycle_exclusions;
    record["exclusion_positions"]        = event.exclusion_positions;
    record["discarded_tool_calls"]       = event.discarded_tool_calls;
    record["discarded_reasoning_tokens"] = event.discarded_reasoning_tokens;
    record["framing_repairs"]            = event.framing_repairs;
    record["discarded_content_tokens"]   = event.discarded_content_tokens;
    record["discarded_output_tokens"]    = event.discarded_output_tokens;
    record["generated_tokens"]           = event.generated_tokens;
    record["remaining_tokens"]           = event.remaining_tokens;
    if (event.loop) {
        record["loop"] = Json{{"position", event.loop->position},
                              {"period", event.loop->period},
                              {"repeated", event.loop->repeated},
                              {"kept_tokens", event.loop->kept_tokens}};
    }
    if (event.hidden_close) {
        record["hidden_close"] = Json{{"position", event.hidden_close->position},
                                      {"following_tokens", event.hidden_close->following_tokens}};
    }
    if (event.sampling) { record["sampling"] = sampler_json(*event.sampling); }
    if (event.enable_thinking.has_value()) { record["enable_thinking"] = *event.enable_thinking; }
    return record.dump();
}

std::string format_request_error_json(const std::string& server_instance_id,
                                      std::uint64_t timestamp, const RequestLogContext& context,
                                      std::string_view message, RequestFailure failure,
                                      std::string_view published_response_id,
                                      const ninfer::ReasoningLimitStats* reasoning_limit) {
    Json record  = event_base(server_instance_id, timestamp, "request_error");
    auto request = request_json(context);
    if (published_response_id.empty()) {
        request.erase("response_id");
    } else {
        request["response_id"] = published_response_id;
    }
    record["request"] = std::move(request);
    record["error"] =
        Json{{"message", message},
             {"stop_cause",
              failure == RequestFailure::ClientDisconnect ? "client_disconnect" : "error"}};
    if (reasoning_limit && reasoning_limit->budget_tokens != 0) {
        record["reasoning_limit"] = reasoning_limit_json(*reasoning_limit);
    }
    return record.dump();
}

std::string format_throughput_json(const std::string& server_instance_id,
                                   std::uint64_t timestamp_unix_ms,
                                   const ThroughputReport& report) {
    Json record = event_base(server_instance_id, timestamp_unix_ms, "throughput");
    const double prefill_rate =
        report.interval_seconds > 0.0
            ? static_cast<double>(report.computed_prefill_tokens) / report.interval_seconds
            : 0.0;
    const double decode_rate =
        report.interval_seconds > 0.0
            ? static_cast<double>(report.committed_decode_tokens) / report.interval_seconds
            : 0.0;
    Json average_batch = nullptr;
    if (report.decode_rounds != 0) {
        average_batch = static_cast<double>(report.decode_row_rounds) /
                        static_cast<double>(report.decode_rounds);
    }
    record["interval_seconds"] = report.interval_seconds;
    record["tokens"]           = Json{{"computed_prefill", report.computed_prefill_tokens},
                                      {"committed_decode", report.committed_decode_tokens}};
    record["throughput_tokens_per_second"] =
        Json{{"prefill", prefill_rate}, {"decode", decode_rate}};
    record["scheduler"] =
        Json{{"running", report.scheduler.running_requests},
             {"prefilling", report.scheduler.prefilling_requests},
             {"decode_ready", report.scheduler.decode_ready_requests},
             {"waiting", report.scheduler.waiting_requests},
             {"kv_ram_captures", report.scheduler.kv_ram_captures},
             {"kv_ram_restores", report.scheduler.kv_ram_restores},
             {"kv_ram_evictions", report.scheduler.kv_ram_evictions},
             {"kv_ram_drops", report.scheduler.kv_ram_drops},
             {"kv_ram_capacity_bytes", report.kv_ram_capacity_bytes},
             {"kv_ram_used_bytes", report.kv_ram_used_bytes},
             {"kv_ram_entry_count", report.kv_ram_entry_count},
             {"kv_disk_captures", report.scheduler.kv_disk_captures},
             {"kv_disk_restores", report.scheduler.kv_disk_restores},
             {"kv_disk_evictions", report.scheduler.kv_disk_evictions},
             {"kv_disk_drops", report.scheduler.kv_disk_drops},
             {"kv_disk_capacity_bytes", report.kv_disk_capacity_bytes},
             {"kv_disk_used_bytes", report.kv_disk_used_bytes},
             {"kv_disk_entry_count", report.kv_disk_entry_count},
             {"kv_disk_spill_active", report.scheduler.kv_disk_spill_active},
             {"kv_disk_defrag_active", report.scheduler.kv_disk_defrag_active},
             {"kv_disk_storage_bytes", report.scheduler.kv_disk_storage_bytes},
             {"kv_disk_restore_active", report.scheduler.kv_disk_restore_active},
             {"kv_disk_pending_jobs", report.scheduler.kv_disk_pending_jobs},
             {"kv_disk_spill_elapsed_seconds", report.scheduler.kv_disk_spill_elapsed_seconds},
             {"gpu_kv_main_capacity_pages", report.scheduler.gpu_kv_main_capacity_pages},
             {"gpu_kv_main_entitled_pages", report.scheduler.gpu_kv_main_entitled_pages},
             {"gpu_kv_main_mapped_pages", report.scheduler.gpu_kv_main_mapped_pages},
             {"gpu_kv_main_free_pages", report.scheduler.gpu_kv_main_free_pages},
             {"gpu_kv_spec_capacity_pages", report.scheduler.gpu_kv_spec_capacity_pages},
             {"gpu_kv_spec_entitled_pages", report.scheduler.gpu_kv_spec_entitled_pages},
             {"gpu_kv_spec_mapped_pages", report.scheduler.gpu_kv_spec_mapped_pages},
             {"gpu_kv_spec_free_pages", report.scheduler.gpu_kv_spec_free_pages},
             {"kv_cache_fallbacks", report.scheduler.kv_cache_fallbacks}};
    if (report.scheduler.kv_disk_drops != 0) {
        Json reasons = Json::object();
        for (std::size_t i = 0; i < ninfer::kKvDiskDropReasonCount; ++i) {
            if (report.scheduler.kv_disk_drop_reasons[i] == 0) { continue; }
            reasons[std::string(
                ninfer::kv_disk_drop_reason_name(static_cast<ninfer::KvDiskDropReason>(i)))] =
                report.scheduler.kv_disk_drop_reasons[i];
        }
        record["scheduler"]["kv_disk_drop_reasons"] = std::move(reasons);
    }
    record["timings_seconds"] = Json{{"kv_ram_save", report.kv_ram_save_seconds},
                                     {"kv_ram_load", report.kv_ram_load_seconds},
                                     {"kv_disk_save", report.kv_disk_save_seconds},
                                     {"kv_disk_load", report.kv_disk_load_seconds},
                                     {"kv_disk_h2d", report.kv_disk_h2d_seconds}};
    record["decode_batch"]    = Json{{"rounds", report.decode_rounds},
                                     {"row_rounds", report.decode_row_rounds},
                                     {"average_size", std::move(average_batch)}};
    return record.dump();
}

ServerLogEnvironment query_server_log_environment(int device) {
    ServerLogEnvironment environment;
    environment.device               = device;
    environment.cuda_compile_version = cuda_version_string(CUDART_VERSION);

    int runtime_version = 0;
    if (cudaRuntimeGetVersion(&runtime_version) == cudaSuccess) {
        environment.cuda_runtime_version = cuda_version_string(runtime_version);
    }
    int driver_version = 0;
    if (cudaDriverGetVersion(&driver_version) == cudaSuccess) {
        environment.cuda_driver_version = cuda_version_string(driver_version);
    }
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device) == cudaSuccess) {
        environment.gpu_name                  = properties.name;
        environment.gpu_uuid                  = cuda_uuid_string(properties.uuid);
        environment.total_device_memory_bytes = properties.totalGlobalMem;
        environment.compute_capability_major  = properties.major;
        environment.compute_capability_minor  = properties.minor;
    }
    return environment;
}

JsonlRequestLog::JsonlRequestLog(const std::string& path,
                                 const std::string& protected_artifact_path)
    : path_(path) {
    if (enabled()) {
        if (!protected_artifact_path.empty() &&
            normalized_absolute_path(path_) == normalized_absolute_path(protected_artifact_path)) {
            throw std::invalid_argument("request JSONL log must not overwrite the model artifact");
        }
        server_instance_id_ = new_server_instance_id();
        output_.open(path_, std::ios::out | std::ios::app);
        if (!output_) {
            throw std::runtime_error("failed to open request JSONL log for append: " + path_);
        }
    }
    writer_ = std::jthread([this] { drain(); });
}

JsonlRequestLog::~JsonlRequestLog() {
    {
        std::lock_guard lock(mutex_);
        closing_ = true;
    }
    ready_.notify_one();
    // The writer joins before the queue and sinks are destroyed.
}

template <typename Format>
void JsonlRequestLog::emit(Format format) noexcept {
    constexpr std::size_t kMaxPendingRecords = 4096;
    try {
        Record record;
        format(record);
        {
            std::lock_guard lock(mutex_);
            if (pending_.size() >= kMaxPendingRecords) {
                dropped_.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            pending_.push_back(std::move(record));
        }
        ready_.notify_one();
    } catch (...) { dropped_.fetch_add(1, std::memory_order_relaxed); }
}

void JsonlRequestLog::write_server_start(const ServeOptions& options,
                                         const ninfer::ModelSamplingDefaults& sampling_defaults,
                                         const std::string& public_model_id,
                                         const ninfer::LoadSummary& load,
                                         const ninfer::MemorySummary& memory) {
    if (!enabled()) { return; }
    std::error_code error;
    const std::uintmax_t size = std::filesystem::file_size(options.artifact_path, error);
    const std::optional<std::uint64_t> artifact_size =
        error ? std::nullopt : std::optional<std::uint64_t>(size);
    emit([&](Record& record) {
        record.json = format_server_start_json(
            server_instance_id_, unix_time_ms(), options, sampling_defaults, public_model_id, load,
            memory, query_server_log_environment(options.device), artifact_size);
    });
}

void JsonlRequestLog::write_request_prepare(const RequestPreparationLogContext& context) noexcept {
    emit([&](Record& record) {
        record.info = format_request_prepare(context);
        if (enabled()) {
            record.json = format_request_prepare_json(server_instance_id_, unix_time_ms(), context);
        }
    });
}

void JsonlRequestLog::write_request_start(const RequestLogContext& context,
                                          const httplib::Request& http,
                                          const GenerationRequest& request) noexcept {
    emit([&](Record& record) {
        const auto client = RequestClientLog::build(http, request);
        record.info       = format_request_start(context, client);
        if (enabled()) {
            record.json =
                format_request_start_json(server_instance_id_, unix_time_ms(), context, client);
        }
    });
}

void JsonlRequestLog::write_request_rejected(const RequestRejectionLogContext& context) noexcept {
    emit([&](Record& record) {
        record.info = format_request_rejected(context);
        if (enabled()) {
            record.json =
                format_request_rejected_json(server_instance_id_, unix_time_ms(), context);
        }
    });
}

void JsonlRequestLog::write_request_done(const RequestLogContext& context,
                                         const GenerationOutcome& outcome) noexcept {
    emit([&](Record& record) {
        record.info = format_request_done(context, outcome);
        if (!outcome.ignored_qwen_tool_call_names.empty()) {
            record.warning = format_ignored_qwen_tool_call_markup(context, outcome);
        }
        if (enabled()) {
            record.json =
                format_request_done_json(server_instance_id_, unix_time_ms(), context, outcome);
        }
    });
}

void JsonlRequestLog::write_recovery(std::uint64_t request_id,
                                     const ninfer::RecoveryEvent& event) noexcept {
    emit([&](Record& record) {
        auto& console = event.kind == ninfer::RecoveryEventKind::Exhausted ||
                                event.kind == ninfer::RecoveryEventKind::ToolGrammar
                            ? record.warning
                            : record.info;
        console       = format_recovery_event(request_id, event);
        if (enabled()) {
            record.json =
                format_recovery_event_json(server_instance_id_, unix_time_ms(), request_id, event);
        }
    });
}

void JsonlRequestLog::write_request_error(
    const RequestLogContext& context, std::string_view message, RequestFailure failure,
    std::string_view published_response_id,
    const ninfer::ReasoningLimitStats* reasoning_limit) noexcept {
    emit([&](Record& record) {
        record.info = format_request_error(context, message);
        if (enabled()) {
            record.json =
                format_request_error_json(server_instance_id_, unix_time_ms(), context, message,
                                          failure, published_response_id, reasoning_limit);
        }
    });
}

void JsonlRequestLog::write_throughput(const ThroughputReport& report) noexcept {
    emit([&](Record& record) {
        record.info = format_throughput(report);
        if (enabled()) {
            record.json = format_throughput_json(server_instance_id_, unix_time_ms(), report);
        }
    });
}

void JsonlRequestLog::drain() noexcept {
    for (bool json_failed = false;;) {
        Record record;
        {
            std::unique_lock lock(mutex_);
            ready_.wait(lock, [this] { return closing_ || !pending_.empty(); });
            if (pending_.empty()) { break; }
            record = std::move(pending_.front());
            pending_.pop_front();
        }
        // No producer holds or waits for the sink locks, even if a flush stalls.
        try {
            if (!record.json.empty() && !json_failed) {
                output_ << record.json << '\n';
                output_.flush();
                if (!output_) {
                    json_failed = true;
                    write_console_log(ConsoleLogLevel::Error,
                                      "request JSONL logging failed for " + path_);
                }
            }
            if (!record.info.empty()) { write_console_log(ConsoleLogLevel::Info, record.info); }
            if (!record.warning.empty()) {
                write_console_log(ConsoleLogLevel::Warning, record.warning);
            }
        } catch (...) { dropped_.fetch_add(1, std::memory_order_relaxed); }
    }
    const auto dropped = dropped_.load(std::memory_order_relaxed);
    if (dropped != 0) {
        try {
            write_console_log(ConsoleLogLevel::Error,
                              "dropped request log records: " + std::to_string(dropped));
        } catch (...) {
            // A failed diagnostic sink cannot report its own failure.
            return;
        }
    }
}

} // namespace ninfer::serve
