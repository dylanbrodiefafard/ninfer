#include "ninfer/engine.h"
#include "serve/http_server.h"

#include <cuda_runtime_api.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <semaphore>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

namespace {

constexpr ninfer::TokenLogprob kThought{.token = 1, .logprob = -0.5F};
constexpr ninfer::TokenLogprob kHeldByte{.token = 2, .logprob = -1.5F};
constexpr ninfer::TokenLogprob kAnswer{.token = 3, .logprob = -0.25F};
constexpr char kPollReasoning[]  = "Check whether the result changed.";
constexpr char kPollProse[]      = "I'll check again. ";
constexpr char kToolFreeAnswer[] = "The result is still pending.";
constexpr char kShownText[]      = "The file is short.";
constexpr char kReleasedText[]   = " Reading it now.";
std::atomic<int> held_byte_resolutions{0};
std::binary_semaphore client_closed{0};

} // namespace

// This binary supplies the public Engine methods used by serve instead of loading a model.
// The production HTTP handlers, GenerationService, and wire writers all run unchanged.
namespace ninfer {

class PreparedPrompt::Impl {
public:
    PromptSummary summary{.prompt_tokens = 1};
    bool tool_capable = false;
    std::string stop_script;
};

PreparedPrompt::~PreparedPrompt()                         = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept { return impl_->summary; }

class GenerationHandle::Impl {
public:
    OutputDelivery delivery;
    bool scored;
    bool tool_capable;
    std::string stop_script;
    ResolvedSamplingParameters sampling;
};

GenerationHandle::GenerationHandle() noexcept                              = default;
GenerationHandle::~GenerationHandle()                                      = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    return impl_->sampling;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView&) {
    const auto script = std::move(impl_);
    if (!script) { throw std::logic_error("scripted generation already consumed"); }
    GenerationResult result;
    result.prompt.prompt_tokens = 1;
    result.finish_reason        = FinishReason::StopToken;
    result.stop_token_kind      = StopTokenKind::Eos;
    if (!script->stop_script.empty()) {
        const std::string& stop = script->stop_script;
        if (stop == "error") { throw std::runtime_error("scripted generation error"); }
        if (stop == "disconnect") {
            if (!client_closed.try_acquire_for(std::chrono::seconds(5))) {
                throw std::runtime_error("disconnect test did not close its stream");
            }
            // Leave more data than the socket can buffer, so terminal delivery notices the close.
            result.content = std::string(4 * 1024 * 1024, 'x');
        } else if (stop == "withheld") {
            // The executor tests decide what is withheld. This is what they hand over when a call
            // releases it: text, a long silence, the withheld text, and the call with the result.
            result.content = std::string(kShownText) + kReleasedText;
            result.tool_calls.push_back({"call-1", "read_file", "{}"});
            if (sink != nullptr && script->delivery == OutputDelivery::Streaming) {
                sink->publish({OutputChannel::Content, kShownText, {}});
                sink->output_withheld();
                std::this_thread::sleep_for(std::chrono::milliseconds(1050));
                sink->output_withheld();
                sink->output_withheld();
                sink->publish({OutputChannel::Content, kReleasedText, {}});
            }
            return result;
        } else {
            result.content = "scripted answer";
        }
        if (stop == "content_close") { result.stop_token_kind = StopTokenKind::ContentClose; }
        if (stop == "other") { result.stop_token_kind = StopTokenKind::Other; }
        if (stop == "stop_string") { result.finish_reason = FinishReason::StopString; }
        if (stop == "output_limit") { result.finish_reason = FinishReason::OutputLimit; }
        if (stop == "context_capacity") { result.finish_reason = FinishReason::ContextCapacity; }
        if (stop == "cancelled") { result.finish_reason = FinishReason::Cancelled; }
        if (stop == "tools_then_eos") {
            result.tool_calls.push_back({"call-1", "read_file", "{}"});
        }
        return result;
    }
    if (script->tool_capable) {
        // The executor tests exercise the rejected call itself. Replay its public output here
        // through the real HTTP handlers: reasoning, prose before the call, and the text answer.
        result.generated_token_ids = {kThought.token, kHeldByte.token, kAnswer.token};
        result.reasoning           = kPollReasoning;
        result.content             = std::string(kPollProse) + kToolFreeAnswer;
        result.recovery            = {.outcome         = RecoveryOutcome::ToolFreeAnswer,
                                      .cause           = "tool_loop_escalation",
                                      .period          = 1,
                                      .count           = 3,
                                      .attempts        = 1,
                                      .tool_free_retry = true};
        if (sink != nullptr && script->delivery == OutputDelivery::Streaming) {
            sink->publish({OutputChannel::Reasoning, kPollReasoning, {}});
            sink->publish({OutputChannel::Content, kPollProse, {}});
            sink->publish({OutputChannel::Content, kToolFreeAnswer, {}});
        }
        return result;
    }
    result.generated_token_ids = {kThought.token, kHeldByte.token, kThought.token, kAnswer.token};
    result.reasoning           = "think\n\nthink";
    result.content             = "answer";
    if (script->scored) {
        result.reasoning_logprobs = {kThought, kHeldByte, kThought};
        result.content_logprobs   = {kAnswer};
    }
    if (sink != nullptr && script->delivery == OutputDelivery::Streaming) {
        const auto publish = [&](OutputChannel channel, std::string text, TokenLogprob score) {
            sink->publish({channel, std::move(text),
                           script->scored ? std::vector{score} : std::vector<TokenLogprob>{}});
        };
        publish(OutputChannel::Reasoning, "think", kThought);
        publish(OutputChannel::Reasoning, "", kHeldByte);
        sink->publish({OutputChannel::Reasoning, "\n\n", {}});
        publish(OutputChannel::Reasoning, "think", kThought);
        publish(OutputChannel::Content, "answer", kAnswer);
    }
    return result;
}

// NOLINTNEXTLINE(performance-unnecessary-value-param): The public Engine takes ownership.
Engine::Engine(EngineOptions) {}

Engine::~Engine() = default;

bool Engine::available() const { return true; }

LoadSummary Engine::load_summary() const {
    LoadSummary summary;
    summary.model_id = "scripted";
    return summary;
}

MemorySummary Engine::memory_summary() const { return {}; }

RuntimeStats Engine::runtime_stats() const { return {}; }

ModelSamplingDefaults Engine::sampling_defaults() const { return {}; }

PromptCapabilities Engine::prompt_capabilities() const { return {}; }

bool Engine::context_checkpoint_capture_available(bool) const { return false; }

// NOLINTNEXTLINE(performance-unnecessary-value-param): The public Engine takes ownership.
PreparedPrompt Engine::prepare(PromptInput input) const {
    auto prompt          = std::make_unique<PreparedPrompt::Impl>();
    prompt->tool_capable = !input.options.tool_jsons.empty();
    if (!input.messages.empty() && !input.messages.back().parts.empty()) {
        const auto& text = input.messages.back().parts.front().text;
        if (text.starts_with("log:")) { prompt->stop_script = text.substr(4); }
    }
    return PreparedPrompt(std::move(prompt));
}

std::uint32_t Engine::count_tokens(PromptInput input) const {
    return prepare(std::move(input)).summary().prompt_tokens;
}

// NOLINTNEXTLINE(performance-unnecessary-value-param): The public Engine takes ownership.
GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputDelivery delivery, std::chrono::steady_clock::time_point,
                                HostInputLease) {
    return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
        delivery, options.output.top_logprobs.has_value(), prompt.impl_->tool_capable,
        std::move(prompt.impl_->stop_script), ResolvedSamplingParameters{}));
}

std::string Engine::token_bytes(TokenId token) const {
    if (token == kThought.token) { return "think"; }
    if (token == kHeldByte.token) {
        ++held_byte_resolutions;
        return "\xe4";
    }
    if (token == kAnswer.token) { return "answer"; }
    throw std::out_of_range("unexpected scripted token");
}

} // namespace ninfer

// Attaching the HTTP adapter reports CUDA environment metadata, even with a scripted Engine.
cudaError_t cudaRuntimeGetVersion(int*) { return cudaErrorNoDevice; }

cudaError_t cudaDriverGetVersion(int*) { return cudaErrorNoDevice; }

cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int) { return cudaErrorNoDevice; }

namespace {

using Json = nlohmann::json;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

Json score(std::string token, Json bytes, double logprob) {
    return {{"token", std::move(token)},
            {"bytes", std::move(bytes)},
            {"logprob", logprob},
            {"top_logprobs", Json::array()}};
}

void check_chat_logprobs(int port) {
    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(std::chrono::seconds(2));
    client.set_read_timeout(std::chrono::seconds(5));
    const auto post = [&](bool stream) {
        const Json body = {{"model", "scripted"},
                           {"messages", {{{"role", "user"}, {"content", "hi"}}}},
                           {"logprobs", true},
                           {"stream", stream}};
        auto response   = client.Post("/v1/chat/completions", body.dump(), "application/json");
        require(response && response->status == 200, "scripted Chat request failed");
        return std::move(response->body);
    };

    const auto final         = Json::parse(post(false)).at("choices").at(0);
    const auto thought       = score("think", Json::array({116, 104, 105, 110, 107}), -0.5);
    const auto held          = score("\ufffd", Json::array({228}), -1.5);
    const auto answer        = score("answer", Json::array({97, 110, 115, 119, 101, 114}), -0.25);
    const auto& final_scores = final.at("logprobs");
    require(final_scores.at("reasoning_content") == Json::array({thought, held, thought}) &&
                final_scores.at("content") == Json::array({answer}),
            "non-streamed Chat did not deliver the Engine's ordered scores");
    require(held_byte_resolutions.load() == 1,
            "non-streamed Chat did not resolve its held byte once");

    std::istringstream events(post(true));
    auto reasoning_scores = Json::array();
    auto content_scores   = Json::array();
    std::string reasoning;
    bool scored_empty        = false;
    bool scoreless_separator = false;
    for (std::string line; std::getline(events, line);) {
        if (!line.starts_with("data: ") || line == "data: [DONE]") { continue; }
        const auto chunk = Json::parse(line.substr(6));
        for (const auto& choice : chunk.at("choices")) {
            const auto& delta = choice.at("delta");
            const auto logs   = choice.value("logprobs", Json{});
            if (delta.contains("reasoning_content")) {
                const auto text = delta.at("reasoning_content").get<std::string>();
                reasoning += text;
                require(logs.at("content").is_null(), "reasoning SSE included content scores");
                const auto& scores = logs.at("reasoning_content");
                scored_empty |= text.empty() && scores == Json::array({held});
                scoreless_separator |= text == "\n\n" && scores.empty();
                for (const auto& entry : scores) { reasoning_scores.push_back(entry); }
            } else if (!logs.is_null() && logs.at("content").is_array()) {
                for (const auto& entry : logs.at("content")) { content_scores.push_back(entry); }
            }
        }
    }
    require(scored_empty && scoreless_separator &&
                reasoning == final.at("message").at("reasoning_content").get<std::string>() &&
                reasoning_scores == final_scores.at("reasoning_content") &&
                content_scores == final_scores.at("content"),
            "streamed Chat did not deliver the same scores and retry boundaries");
    require(held_byte_resolutions.load() == 2,
            "streamed Chat resolved a final reasoning score again");
}

std::vector<Json> post_stream(int port, const char* path, const Json& body) {
    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(std::chrono::seconds(2));
    client.set_read_timeout(std::chrono::seconds(5));
    const auto response = client.Post(path, body.dump(), "application/json");
    require(response && response->status == 200, "scripted recovery stream request failed");
    std::istringstream events(response->body);
    std::vector<Json> payloads;
    for (std::string line; std::getline(events, line);) {
        if (line.starts_with("data: ")) { payloads.push_back(Json::parse(line.substr(6))); }
    }
    require(!payloads.empty(), "empty scripted recovery stream");
    return payloads;
}

std::string check_responses_tool_free_stream(int port) {
    const auto events = post_stream(
        port, "/v1/responses",
        {{"model", "scripted"},
         {"input", "Is the result ready?"},
         {"stream", true},
         {"store", false},
         {"tools",
          {{{"type", "function"}, {"name", "read_file"}, {"parameters", {{"type", "object"}}}}}}});
    std::string reasoning;
    std::string reasoning_id;
    std::string text;
    bool reasoning_done = false;
    for (const auto& event : events) {
        const auto& type = event.at("type");
        if (type == "response.output_item.added" && event.at("item").at("type") == "reasoning") {
            require(reasoning_id.empty(), "Responses reopened the reasoning item");
            reasoning_id = event.at("item").at("id").get<std::string>();
        } else if (type == "response.reasoning_text.delta") {
            require(!reasoning_done && event.at("item_id") == reasoning_id,
                    "Responses appended reasoning after completion");
            reasoning += event.at("delta").get<std::string>();
        } else if (type == "response.reasoning_text.done") {
            require(!reasoning_done && reasoning == kPollReasoning && event.at("text") == reasoning,
                    "Responses did not complete reasoning with the streamed text");
        } else if (type == "response.output_item.done" &&
                   event.at("item").at("type") == "reasoning") {
            require(event.at("item").at("id") == reasoning_id, "Responses closed the wrong item");
            reasoning_done = true;
        } else if (type == "response.output_text.delta") {
            require(reasoning_done, "Responses opened text before closing reasoning");
            text += event.at("delta").get<std::string>();
        }
    }
    const auto& terminal = events.back();
    require(terminal.at("type") == "response.completed", "Responses stream did not complete");
    const auto& response = terminal.at("response");
    const auto& output   = response.at("output");
    require(output.size() == 2 && output.at(0).at("id") == reasoning_id &&
                output.at(0).at("content").at(0).at("text") == reasoning &&
                text == std::string(kPollProse) + kToolFreeAnswer &&
                output.at(1).at("content").at(0).at("text") == text &&
                response.at("usage").at("ninfer").at("recovery").at("outcome") ==
                    "tool_free_answer",
            "Responses terminal output disagrees with the streamed tool-free answer");
    return response.at("id").get<std::string>();
}

std::string check_anthropic_tool_free_stream(int port) {
    const auto events =
        post_stream(port, "/v1/messages",
                    {{"model", "scripted"},
                     {"messages", {{{"role", "user"}, {"content", "Is it ready?"}}}},
                     {"max_tokens", 128},
                     {"stream", true},
                     {"tools", {{{"name", "read_file"}, {"input_schema", {{"type", "object"}}}}}}});
    std::vector<std::string> blocks;
    std::vector<int> stopped;
    std::string reasoning;
    std::string text;
    for (const auto& event : events) {
        const auto& type = event.at("type");
        if (type == "content_block_start") {
            require(event.at("index") == blocks.size(), "Anthropic reused a block index");
            if (!blocks.empty()) {
                require(stopped.size() == blocks.size(), "Anthropic opened overlapping blocks");
            }
            blocks.push_back(event.at("content_block").at("type").get<std::string>());
        } else if (type == "content_block_delta") {
            const auto& delta = event.at("delta");
            require(event.at("index") == stopped.size() && blocks.size() == stopped.size() + 1,
                    "Anthropic wrote to a closed block");
            if (delta.at("type") == "thinking_delta") {
                reasoning += delta.at("thinking").get<std::string>();
            } else if (delta.at("type") == "text_delta") {
                text += delta.at("text").get<std::string>();
            }
        } else if (type == "content_block_stop") {
            stopped.push_back(event.at("index").get<int>());
        }
    }
    require(blocks == std::vector<std::string>{"thinking", "text"} &&
                stopped == std::vector{0, 1} && reasoning == kPollReasoning &&
                text == std::string(kPollProse) + kToolFreeAnswer &&
                events.back().at("type") == "message_stop",
            "Anthropic must stream only one thinking block followed by the tool-free text");
    return events.front().at("message").at("id").get<std::string>();
}

// Withheld text reaches each protocol once, after one keepalive and before the call.
void check_withheld_stream(int port, const char* path, std::string_view keepalive,
                           std::string_view call, std::string_view finish) {
    Json body                       = {{"model", "scripted"}, {"stream", true}};
    const Json schema               = {{"type", "object"}};
    const std::string_view protocol = path;
    if (protocol == "/v1/responses") {
        body["input"] = "log:withheld";
        body["store"] = false;
        body["tools"] = {{{"type", "function"}, {"name", "read_file"}, {"parameters", schema}}};
    } else {
        body["messages"] = {{{"role", "user"}, {"content", "log:withheld"}}};
        if (protocol == "/v1/messages") {
            body["max_tokens"] = 128;
            body["tools"]      = {{{"name", "read_file"}, {"input_schema", schema}}};
        } else {
            body["tools"] = {{{"type", "function"},
                              {"function", {{"name", "read_file"}, {"parameters", schema}}}}};
        }
    }
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(std::chrono::seconds(5));
    const auto response = client.Post(path, body.dump(), "application/json");
    require(response && response->status == 200, "withheld stream request failed");
    const std::string& wire = response->body;
    // Text deltas only: Responses repeats the whole text in its done events.
    std::string text;
    std::istringstream events(wire);
    for (std::string line; std::getline(events, line);) {
        if (!line.starts_with("data: ") || line == "data: [DONE]") { continue; }
        const auto event = Json::parse(line.substr(6));
        if (event.contains("choices")) {
            for (const auto& choice : event.at("choices")) {
                const auto& delta = choice.at("delta");
                if (delta.contains("content") && delta.at("content").is_string()) {
                    text += delta.at("content").get<std::string>();
                }
            }
        } else if (event.at("type") == "response.output_text.delta") {
            text += event.at("delta").get<std::string>();
        } else if (event.at("type") == "content_block_delta" &&
                   event.at("delta").at("type") == "text_delta") {
            text += event.at("delta").at("text").get<std::string>();
        }
    }
    require(text == std::string(kShownText) + kReleasedText,
            "withheld text was lost or sent twice");
    const auto shown    = wire.find(kShownText);
    const auto alive    = wire.find(keepalive);
    const auto released = wire.find(kReleasedText);
    const auto called   = wire.find(call);
    const auto finished = wire.rfind(finish);
    require(shown < alive && alive < released && released < called && called < finished &&
                finished != std::string::npos,
            "withheld text, keepalive and call left their order");
    require(wire.find(keepalive, alive + 1) == std::string::npos,
            "keepalives ignored their interval");
}

Json chat_body(std::string_view stop, bool stream) {
    Json body = {
        {"model", "scripted"},
        {"messages", {{{"role", "user"}, {"content", std::string("log:") + std::string(stop)}}}},
        {"stream", stream}};
    if (stop == "tools_then_eos" || stop == "disconnect") {
        body["tools"] = {
            {{"type", "function"},
             {"function", {{"name", "read_file"}, {"parameters", {{"type", "object"}}}}}}};
    }
    return body;
}

struct ExpectedStop {
    std::string id;
    std::string_view protocol;
    std::string_view engine_finish;
    std::string_view cause;
};

std::string check_chat_stop(int port, std::string_view stop, bool stream, std::string_view finish) {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(std::chrono::seconds(5));
    const auto response =
        client.Post("/v1/chat/completions", chat_body(stop, stream).dump(), "application/json");
    require(static_cast<bool>(response), "scripted Chat stop request did not return");
    if (!stream) {
        const auto body = Json::parse(response->body);
        if (stop == "error") {
            require(response->status == 500 && body.contains("error") && !body.contains("id"),
                    "Chat failure unexpectedly published a response ID");
            return {};
        }
        require(response->status == 200 && body.at("choices").at(0).at("finish_reason") == finish,
                "non-streamed Chat finish changed");
        return body.at("id").get<std::string>();
    }
    require(response->status == 200, "scripted Chat SSE request failed");
    std::string id;
    Json terminal_finish;
    bool done  = false;
    bool error = false;
    std::istringstream events(response->body);
    for (std::string line; std::getline(events, line);) {
        if (!line.starts_with("data: ")) { continue; }
        require(!done, "Chat wrote data after [DONE]");
        if (line == "data: [DONE]") {
            done = true;
            continue;
        }
        const auto event = Json::parse(line.substr(6));
        if (event.contains("error")) {
            error = true;
            continue;
        }
        if (id.empty()) { id = event.at("id").get<std::string>(); }
        require(event.at("id") == id, "Chat stream changed response ID");
        for (const auto& choice : event.at("choices")) {
            if (!choice.at("finish_reason").is_null()) {
                terminal_finish = choice.at("finish_reason");
            }
        }
    }
    require(!id.empty(), "Chat stream omitted its response ID");
    if (stop == "error") {
        require(error && !done && terminal_finish.is_null(), "Chat stream error framing changed");
    } else {
        require(!error && done && terminal_finish == finish, "Chat SSE finish changed");
    }
    return id;
}

std::string disconnect_chat(int port) {
    httplib::Request request;
    request.method = "POST";
    request.path   = "/v1/chat/completions";
    request.set_header("Content-Type", "application/json");
    request.body = chat_body("disconnect", true).dump();
    std::string wire;
    request.content_receiver = [&](const char* bytes, std::size_t size, std::uint64_t,
                                   std::uint64_t) {
        wire.append(bytes, size);
        return wire.find("\n\n") == std::string::npos;
    };
    {
        httplib::Client client("127.0.0.1", port);
        client.set_read_timeout(std::chrono::seconds(5));
        const auto response = client.send(request);
        require(!response && response.error() == httplib::Error::Canceled,
                "disconnect test did not close the HTTP response");
    }
    client_closed.release();
    require(wire.starts_with("data: "), "disconnect occurred before the response ID");
    return Json::parse(wire.substr(6, wire.find('\n') - 6)).at("id").get<std::string>();
}

void check_log(const char* path, const std::vector<ExpectedStop>& expected) {
    std::ifstream input(path);
    require(input.is_open(), "HTTP fixture could not open request log");
    std::vector<bool> found(expected.size());
    for (std::string line; std::getline(input, line);) {
        const auto row    = Json::parse(line);
        const bool failed = row.at("event") == "request_error";
        if (!failed && row.at("event") != "request_done") { continue; }
        const auto& request  = row.at("request");
        const std::string id = request.value("response_id", std::string{});
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const auto& stop = expected[i];
            if (stop.id != id) { continue; }
            require(!found[i] && request.at("protocol") == stop.protocol,
                    "wrong or duplicate HTTP terminal log record");
            require(failed == stop.engine_finish.empty(), "wrong HTTP terminal log event");
            if (failed) {
                require(row.at("error").at("stop_cause") == stop.cause &&
                            (!id.empty() || !request.contains("response_id")),
                        "failure log attributed the wrong cause or unpublished ID");
            } else {
                require(row.at("result").at("finish_reason") == stop.engine_finish &&
                            row.at("result").at("stop_cause") == stop.cause,
                        "completion log did not preserve the Engine stop decision");
            }
            found[i] = true;
        }
    }
    for (bool logged : found) { require(logged, "wire response has no matching terminal log"); }
}

template <typename Run>
void with_http_server(const char* log_path, Run run) {
    ninfer::serve::ServeOptions options;
    options.port                  = 0;
    options.log_stats_interval_ms = 0;
    options.request_log_jsonl     = log_path;
    ninfer::serve::GenerationService service(options);
    ninfer::serve::HttpServer server(options);
    const int port = server.bind();
    require(port > 0, "could not bind the streaming fixture to a loopback port");
    server.attach(service);
    std::jthread listener([&](const std::stop_token& stop) {
        const std::stop_callback shutdown(stop, [&] { server.stop(); });
        if (!server.listen()) { std::cerr << "scripted HTTP listener failed\n"; }
    });
    server.wait_until_ready();
    run(port);
}

} // namespace

int main() try {
    char path[]  = "/tmp/ninfer-stop-log-XXXXXX";
    const int fd = mkstemp(path);
    require(fd >= 0 && close(fd) == 0, "could not create temporary request log");
    const auto remove_file = [](const char* file) { return unlink(file); };
    const std::unique_ptr<const char, decltype(remove_file)> remove_log(path, remove_file);
    constexpr std::string_view kChat = "openai_chat_completions";
    std::vector<ExpectedStop> expected;
    with_http_server(path, [&](int port) {
        check_chat_logprobs(port);
        expected.push_back(
            {check_responses_tool_free_stream(port), "openai_responses", "stop_token", "eos"});
        expected.push_back(
            {check_anthropic_tool_free_stream(port), "anthropic_messages", "stop_token", "eos"});
        check_withheld_stream(port, "/v1/chat/completions", ": keepalive\n\n", "\"tool_calls\":[",
                              "\"finish_reason\":\"tool_calls\"");
        check_withheld_stream(port, "/v1/responses", ": keepalive\n\n",
                              "\"type\":\"function_call\"", "event: response.completed");
        check_withheld_stream(port, "/v1/messages", "event: ping\n", "\"type\":\"tool_use\"",
                              "\"stop_reason\":\"tool_use\"");
        struct StopCase {
            std::string_view script;
            std::string_view wire_finish;
            std::string_view engine_finish;
            std::string_view cause;
        };
        for (const auto& test :
             {StopCase{"eos", "stop", "stop_token", "eos"},
              StopCase{"content_close", "stop", "stop_token", "content_close"},
              StopCase{"other", "stop", "stop_token", "other"},
              StopCase{"stop_string", "stop", "stop_string", "stop_string"},
              StopCase{"output_limit", "length", "output_limit", "length"},
              StopCase{"context_capacity", "length", "context_capacity", "length"},
              StopCase{"tools_then_eos", "tool_calls", "stop_token", "eos"},
              StopCase{"cancelled", "stop", "cancelled", "cancelled"},
              StopCase{"error", {}, {}, "error"}}) {
            for (bool stream : {false, true}) {
                expected.push_back({check_chat_stop(port, test.script, stream, test.wire_finish),
                                    kChat, test.engine_finish, test.cause});
            }
        }
        expected.push_back({disconnect_chat(port), kChat, {}, "client_disconnect"});
    });
    check_log(path, expected);
    with_http_server("/dev/full", [](int port) {
        for (bool stream : {false, true}) {
            require(!check_chat_stop(port, "eos", stream, "stop").empty(),
                    "a failed log sink poisoned an HTTP success");
        }
    });
    return 0;
} catch (const std::exception& error) {

    std::cerr << error.what() << '\n';
    return 1;
}
