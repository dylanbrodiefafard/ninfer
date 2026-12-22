#include "serve/http_server.h"
#include "serve/json_input.h"

#include "serve/openai_schema.h"
#include "serve/responses_schema.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace ninfer::serve {
namespace {

using Json = nlohmann::ordered_json;

class ClientDisconnected final : public std::exception {
public:
    [[nodiscard]] const char* what() const noexcept override { return "client disconnected"; }
};

struct StreamingResponse {
    PreparedRequest prepared;
    ResponsesRequest request;
    ResponseContext previous_context;
    RequestLogContext log_context;
    std::unique_ptr<ResponsesEventStream> encoder;
    std::atomic<bool> cancelled{false};
    bool started = false;
};

ApiError responses_error(ApiError error) {
    if (error.param == "messages") { error.param = "input"; }
    if (error.param == "response_format") { error.param = "text.format"; }
    return error;
}

ApiError internal_error(const std::exception& exception) {
    ApiError error;
    error.status  = 500;
    error.type    = "server_error";
    error.message = exception.what();
    return error;
}

ApiError response_not_found(const std::string& id) {
    ApiError error;
    error.status  = 404;
    error.type    = "invalid_request_error";
    error.param   = "response_id";
    error.code    = "response_not_found";
    error.message = "response '" + id + "' not found";
    return error;
}

Json parse_json_body(const httplib::Request& request) {
    try {
        return parse_request_body(request.body, JsonRequestProtocol::Responses);
    } catch (const ApiException&) { throw; } catch (const std::exception&) {
        ApiError error;
        error.status  = 400;
        error.type    = "invalid_request_error";
        error.message = "request body is not valid JSON";
        throw ApiException(std::move(error));
    }
}

bool disconnected(const httplib::Request& request) {
    return request.is_connection_alive && !request.is_connection_alive();
}

void write_stream_item(httplib::DataSink& sink, StreamingResponse& request,
                       const std::string& item) {
    if (request.cancelled.load(std::memory_order_acquire) ||
        (sink.is_writable && !sink.is_writable()) || !sink.write(item.data(), item.size())) {
        request.cancelled.store(true, std::memory_order_release);
        throw ClientDisconnected();
    }
}

void write_stream_items(httplib::DataSink& sink, StreamingResponse& request,
                        const std::vector<std::string>& items) {
    for (const std::string& item : items) { write_stream_item(sink, request, item); }
}

void set_owned_content(httplib::Response& response, std::string body,
                       std::shared_ptr<RequestLifetime> lifetime) {
    response.set_content(std::move(body), "application/json");
    response.hold_resource(std::move(lifetime));
}

ResponseContext terminal_context(const ResponseContext& previous, const ResponsesRequest& request,
                                 const BuiltResponse& response) {
    ResponseContext input = append_response_context(previous, request.input_turns);
    return append_response_context(std::move(input), response.output_history);
}

ResponsesRuntimeValues runtime_values(const PreparedRequest& prepared,
                                      const GenerationOutcome* outcome = nullptr) {
    ResponsesRuntimeValues runtime;
    runtime.temperature = prepared.sampling.temperature;
    runtime.top_p       = prepared.sampling.top_p;
    if (outcome != nullptr) {
        runtime.cached_input_tokens = static_cast<int>(outcome->metrics.prefix_cache_hit_tokens);
    }
    return runtime;
}

std::string path_response_id(const httplib::Request& request) {
    return request.matches.size() > 1 ? request.matches[1].str() : std::string();
}

int parse_limit(const httplib::Request& request) {
    if (!request.has_param("limit")) { return 20; }
    const std::string value = request.get_param_value("limit");
    int parsed              = 0;
    const auto result       = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || parsed < 1 ||
        parsed > 100) {
        ApiError error;
        error.status  = 400;
        error.param   = "limit";
        error.code    = "invalid_pagination";
        error.message = "limit must be an integer in [1,100]";
        throw ApiException(std::move(error));
    }
    return parsed;
}

Json paginated_input_items(const httplib::Request& request, const std::vector<Json>& stored_items) {
    if (request.has_param("include") && !request.get_param_value("include").empty()) {
        ApiError error;
        error.status  = 400;
        error.param   = "include";
        error.code    = "include_not_supported";
        error.message = "additional input Item fields are not supported";
        throw ApiException(std::move(error));
    }
    const int limit   = parse_limit(request);
    std::string order = request.has_param("order") ? request.get_param_value("order") : "desc";
    if (order != "asc" && order != "desc") {
        ApiError error;
        error.status  = 400;
        error.param   = "order";
        error.code    = "invalid_pagination";
        error.message = "order must be 'asc' or 'desc'";
        throw ApiException(std::move(error));
    }

    std::vector<Json> ordered = stored_items;
    if (order == "desc") { std::reverse(ordered.begin(), ordered.end()); }
    std::size_t begin = 0;
    if (request.has_param("after")) {
        const std::string after = request.get_param_value("after");
        const auto found = std::find_if(ordered.begin(), ordered.end(), [&](const Json& item) {
            return item.contains("id") && item.at("id").is_string() &&
                   item.at("id").get<std::string>() == after;
        });
        if (found == ordered.end()) {
            ApiError error;
            error.status  = 400;
            error.param   = "after";
            error.code    = "invalid_pagination";
            error.message = "after does not identify an input Item in this response";
            throw ApiException(std::move(error));
        }
        begin = static_cast<std::size_t>(std::distance(ordered.begin(), found)) + 1;
    }
    const std::size_t end = std::min(ordered.size(), begin + static_cast<std::size_t>(limit));
    Json data             = Json::array();
    for (std::size_t index = begin; index < end; ++index) { data.push_back(ordered[index]); }
    return Json{{"object", "list"},
                {"data", data},
                {"first_id", data.empty() ? Json(nullptr) : data.front().at("id")},
                {"last_id", data.empty() ? Json(nullptr) : data.back().at("id")},
                {"has_more", end < ordered.size()}};
}

} // namespace

void HttpServer::handle_responses(const httplib::Request& req, httplib::Response& res) {
    const auto generation_started = std::chrono::steady_clock::now();
    ResponsesRequest request;
    ResponseContext previous_context;
    try {
        RequestLimits limits;
        limits.default_max_tokens = options_.default_max_tokens;
        request                   = parse_responses_request(parse_json_body(req), limits);
        // Single-resident-model server: the `model` field is informational; no 404 check.
        if (request.previous_response_id) {
            const std::shared_ptr<const StoredResponse> previous =
                response_store_.get(*request.previous_response_id);
            if (!previous) {
                throw ApiException(response_not_found(*request.previous_response_id));
            }
            inherit_responses_preserve_thinking(request, previous->preserve_thinking);
            previous_context = previous->context;
        }
        compose_responses_generation_messages(request, flatten_response_context(previous_context));
    } catch (const ApiException& exception) {
        emit_openai_error(res, responses_error(exception.error()));
        return;
    } catch (const std::exception& exception) {
        emit_openai_error(res, internal_error(exception));
        return;
    }

    const std::uint64_t req_id = ++request_seq_;
    log_request_prepare(
        req_id, "openai_responses", request.generation, req.body.size(),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - generation_started)
            .count());
    const auto preparation_started = std::chrono::steady_clock::now();
    PreparedRequest prepared;
    try {
        prepared = service_->prepare(request.generation, [&req] { return disconnected(req); });
    } catch (const ApiException& exception) {
        const ApiError error = responses_error(exception.error());
        record_rejection(make_request_rejection_log_context(req_id, "openai_responses",
                                                            request.generation, error),
                         request.generation);
        emit_openai_error(res, error);
        return;
    } catch (const std::exception& exception) {
        const ApiError error = internal_error(exception);
        record_rejection(make_request_rejection_log_context(req_id, "openai_responses",
                                                            request.generation, error),
                         request.generation);
        emit_openai_error(res, error);
        return;
    }
    const double synchronous_prepare_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - preparation_started)
            .count();
    const bool generation_tools   = request.generation.uses_tools();
    const bool generation_capture = request.generation.capture_context_checkpoint;
    const bool generation_media   = request.generation.media_item_count() != 0;

    const std::string id          = new_response_id();
    const std::int64_t created    = unix_time_now();
    RequestLogContext log_context = make_request_log_context(
        req_id, id, "openai_responses", request.generation, prepared, synchronous_prepare_seconds);
    request_jsonl_.write_request_start(log_context, req, request.generation);

    if (!request.stream) {
        try {
            GenerationOutcome outcome = service_->run(
                prepared, nullptr, [&req] { return disconnected(req); },
                recovery_callback(log_context.id));
            const ResponsesRuntimeValues runtime = runtime_values(prepared, &outcome);
            BuiltResponse response = make_response_object(id, created, request, runtime, outcome);
            if (request.store) {
                StoredResponse stored;
                stored.id                = id;
                stored.response          = response.body;
                stored.input_items       = request.input_items;
                stored.context           = terminal_context(previous_context, request, response);
                stored.preserve_thinking = prepared.preserve_thinking;
                response_store_.put(std::move(stored));
            }
            const std::string body = response.body.dump();
            record_generation(log_context, std::move(outcome), generation_tools, generation_capture,
                              generation_media, generation_started);
            set_owned_content(res, body, prepared.lifetime);
        } catch (const ApiException& exception) {
            const ApiError error = responses_error(exception.error());
            record_failure(log_context, generation_tools, generation_capture, generation_media,
                           error.message, &error, false);
            emit_openai_error(res, error);
        } catch (const std::exception& exception) {
            record_failure(log_context, generation_tools, generation_capture, generation_media,
                           exception.what(), nullptr, false);
            emit_openai_error(res, internal_error(exception));
        }
        return;
    }

    auto stream              = std::make_shared<StreamingResponse>();
    stream->prepared         = std::move(prepared);
    stream->request          = std::move(request);
    stream->previous_context = std::move(previous_context);
    stream->log_context      = std::move(log_context);
    stream->encoder = std::make_unique<ResponsesEventStream>(id, created, stream->request,
                                                             runtime_values(stream->prepared));

    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, stream, generation_started, generation_tools, generation_capture,
         generation_media](std::size_t, httplib::DataSink& sink) -> bool {
            if (stream->started) {
                sink.done();
                return true;
            }
            stream->started = true;
            std::string_view published_id;
            try {
                for (const auto& item : stream->encoder->start()) {
                    write_stream_item(sink, *stream, item);
                    published_id = stream->log_context.response_id;
                }
                StreamSink output;
                output.on_reasoning = [&](const std::string& text,
                                          std::span<const TokenLogprobEntry>) {
                    write_stream_items(sink, *stream, stream->encoder->reasoning_delta(text));
                };
                output.on_content = [&](const std::string& text,
                                        std::span<const TokenLogprobEntry> logprobs) {
                    write_stream_items(sink, *stream,
                                       stream->encoder->content_delta(text, logprobs));
                };
                output.on_keepalive = [&] { write_stream_item(sink, *stream, sse_keepalive()); };
                output.is_cancelled = [&] {
                    return stream->cancelled.load(std::memory_order_acquire) ||
                           (sink.is_writable && !sink.is_writable());
                };

                GenerationOutcome outcome = service_->run(
                    stream->prepared, &output, {}, recovery_callback(stream->log_context.id));
                ResponsesStreamFinish finished = stream->encoder->finish(outcome);
                if (stream->request.store) {
                    StoredResponse stored;
                    stored.id          = finished.response.body.at("id").get<std::string>();
                    stored.response    = finished.response.body;
                    stored.input_items = stream->request.input_items;
                    stored.context     = terminal_context(stream->previous_context, stream->request,
                                                          finished.response);
                    stored.preserve_thinking = stream->prepared.preserve_thinking;
                    response_store_.put(std::move(stored));
                }
                write_stream_items(sink, *stream, finished.events_before_terminal);
                write_stream_item(sink, *stream, stream->encoder->terminal(finished.response));
                record_generation(stream->log_context, std::move(outcome), generation_tools,
                                  generation_capture, generation_media, generation_started);
                sink.done();
                return true;
            } catch (const ClientDisconnected& exception) {
                ApiError error;
                error.code    = "client_disconnected";
                error.message = exception.what();
                record_failure(stream->log_context, generation_tools, generation_capture,
                               generation_media, exception.what(), &error, true, published_id);
                return false;
            } catch (const ApiException& exception) {
                const ApiError error = responses_error(exception.error());
                record_failure(stream->log_context, generation_tools, generation_capture,
                               generation_media, error.message, &error, true, published_id);
                try {
                    write_stream_item(sink, *stream, stream->encoder->failed(error));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            } catch (const std::exception& exception) {
                const ApiError error = internal_error(exception);
                record_failure(stream->log_context, generation_tools, generation_capture,
                               generation_media, error.message, &error, true, published_id);
                try {
                    write_stream_item(sink, *stream, stream->encoder->failed(error));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            }
        },
        [this, stream](bool sent) {
            stream->cancelled.store(true, std::memory_order_release);
            if (!sent && !stream->started) {
                request_jsonl_.write_request_error(stream->log_context, "stream was not started",
                                                   RequestFailure::ClientDisconnect, {});
            }
        });
}

void HttpServer::handle_response_input_tokens(const httplib::Request& req, httplib::Response& res) {
    metrics_.observe_token_count(MetricsProtocol::OpenAiResponses);
    try {
        RequestLimits limits;
        limits.default_max_tokens = options_.default_max_tokens;
        ResponsesRequest request =
            parse_response_input_tokens_request(parse_json_body(req), limits);
        const int tokens =
            service_->count_prompt_tokens(request.generation, [&req] { return disconnected(req); });
        res.set_content(make_response_input_tokens_body(tokens), "application/json");
    } catch (const ApiException& exception) {
        emit_openai_error(res, responses_error(exception.error()));
    } catch (const std::exception& exception) { emit_openai_error(res, internal_error(exception)); }
}

void HttpServer::handle_response_get(const httplib::Request& req, httplib::Response& res) {
    const std::string id                               = path_response_id(req);
    const std::shared_ptr<const StoredResponse> stored = response_store_.get(id);
    if (!stored) {
        emit_openai_error(res, response_not_found(id));
        return;
    }
    res.set_content(stored->response.dump(), "application/json");
}

void HttpServer::handle_response_delete(const httplib::Request& req, httplib::Response& res) {
    const std::string id = path_response_id(req);
    if (!response_store_.erase(id)) {
        emit_openai_error(res, response_not_found(id));
        return;
    }
    res.set_content(Json{{"id", id}, {"object", "response.deleted"}, {"deleted", true}}.dump(),
                    "application/json");
}

void HttpServer::handle_response_input_items(const httplib::Request& req, httplib::Response& res) {
    const std::string id                               = path_response_id(req);
    const std::shared_ptr<const StoredResponse> stored = response_store_.get(id);
    if (!stored) {
        emit_openai_error(res, response_not_found(id));
        return;
    }
    try {
        res.set_content(paginated_input_items(req, stored->input_items).dump(), "application/json");
    } catch (const ApiException& exception) { emit_openai_error(res, exception.error()); }
}

void HttpServer::handle_response_cancel(const httplib::Request& req, httplib::Response& res) {
    const std::string id = path_response_id(req);
    if (!response_store_.get(id)) {
        emit_openai_error(res, response_not_found(id));
        return;
    }
    ApiError error;
    error.status  = 400;
    error.type    = "invalid_request_error";
    error.code    = "background_not_supported";
    error.message = "only background responses can be cancelled; NInfer does not support "
                    "background execution";
    emit_openai_error(res, error);
}

void HttpServer::handle_response_compact(const httplib::Request&, httplib::Response& res) {
    ApiError error;
    error.status  = 400;
    error.type    = "invalid_request_error";
    error.param   = "context_management";
    error.code    = "compaction_not_supported";
    error.message = "Responses compaction is not supported";
    emit_openai_error(res, error);
}

} // namespace ninfer::serve
