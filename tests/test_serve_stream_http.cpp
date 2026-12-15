#include "ninfer/engine.h"
#include "serve/http_server.h"

#include <cuda_runtime_api.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr ninfer::TokenLogprob kThought{.token = 1, .logprob = -0.5F};
constexpr ninfer::TokenLogprob kHeldByte{.token = 2, .logprob = -1.5F};
constexpr ninfer::TokenLogprob kAnswer{.token = 3, .logprob = -0.25F};
constexpr char kPollReasoning[]  = "Check whether the result changed.";
constexpr char kPollProse[]      = "I'll check again. ";
constexpr char kToolFreeAnswer[] = "The result is still pending.";
std::atomic<int> held_byte_resolutions{0};

} // namespace

// This binary supplies the public Engine methods used by serve instead of loading a model.
// The production HTTP handlers, GenerationService, and wire writers all run unchanged.
namespace ninfer {

class PreparedPrompt::Impl {
public:
    PromptSummary summary{.prompt_tokens = 1};
    bool tool_capable = false;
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
        ResolvedSamplingParameters{}));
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

void check_responses_tool_free_stream(int port) {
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
}

void check_anthropic_tool_free_stream(int port) {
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
}

} // namespace

int main() try {
    ninfer::serve::ServeOptions options;
    options.port                  = 0;
    options.log_stats_interval_ms = 0;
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
    check_chat_logprobs(port);
    check_responses_tool_free_stream(port);
    check_anthropic_tool_free_stream(port);
    return 0;
} catch (const std::exception& error) {

    std::cerr << error.what() << '\n';
    return 1;
}
