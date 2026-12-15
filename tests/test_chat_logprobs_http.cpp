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
std::atomic<int> held_byte_resolutions{0};

} // namespace

// This binary supplies the public Engine methods used by serve instead of loading a model.
// The production HTTP handlers, GenerationService, and wire writers all run unchanged.
namespace ninfer {

class PreparedPrompt::Impl {
public:
    PromptSummary summary{.prompt_tokens = 1};
};

PreparedPrompt::~PreparedPrompt()                         = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept { return impl_->summary; }

class GenerationHandle::Impl {
public:
    OutputDelivery delivery;
    bool scored;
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
    result.generated_token_ids  = {kThought.token, kHeldByte.token, kThought.token, kAnswer.token};
    result.reasoning            = "think\n\nthink";
    result.content              = "answer";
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
PreparedPrompt Engine::prepare(PromptInput) const {
    return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>());
}

std::uint32_t Engine::count_tokens(PromptInput input) const {
    return prepare(std::move(input)).summary().prompt_tokens;
}

// NOLINTNEXTLINE(performance-unnecessary-value-param): The public Engine takes ownership.
GenerationHandle Engine::submit(PreparedPrompt, RequestOptions options, OutputDelivery delivery,
                                std::chrono::steady_clock::time_point, HostInputLease) {
    return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
        delivery, options.output.top_logprobs.has_value(), ResolvedSamplingParameters{}));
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

} // namespace

int main() try {
    ninfer::serve::ServeOptions options;
    options.port                  = 0;
    options.log_stats_interval_ms = 0;
    ninfer::serve::GenerationService service(options);
    ninfer::serve::HttpServer server(options);
    const int port = server.bind();
    require(port > 0, "could not bind the Chat fixture to a loopback port");
    server.attach(service);
    std::jthread listener([&](const std::stop_token& stop) {
        const std::stop_callback shutdown(stop, [&] { server.stop(); });
        if (!server.listen()) { std::cerr << "scripted Chat listener failed\n"; }
    });
    server.wait_until_ready();
    check_chat_logprobs(port);
    return 0;
} catch (const std::exception& error) {

    std::cerr << error.what() << '\n';
    return 1;
}
