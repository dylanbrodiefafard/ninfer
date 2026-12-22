// Contract test for the OpenAI serving layer: request parsing (string + parts
// content, unsupported-feature rejection), response/chunk/models/error
// serialization shapes, and finish_reason mapping. This is the schema boundary
// consumed by external OpenAI clients.

#include "serve/openai_schema.h"
#include "serve/anthropic_schema.h"
#include "serve/generation_service.h"
#include "serve/responses_schema.h"
#include "serve/request.h"
#include "serve/translate.h"
#include "targets/deepseek_v4_1_flash/impl/frontend/chat_encoding.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Json = nlohmann::json;
using namespace ninfer::serve;

int fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

int check(bool condition, const std::string& message) { return condition ? 0 : fail(message); }

bool throws_api(const std::function<void()>& f) {
    try {
        f();
    } catch (const ApiException&) { return true; } catch (...) {
        return false;
    }
    return false;
}

std::string api_code(const std::function<void()>& f) {
    try {
        f();
    } catch (const ApiException& error) { return error.error().code; } catch (...) {
        return "wrong_exception";
    }
    return {};
}

RequestLimits default_limits() {
    RequestLimits limits;
    limits.default_max_tokens = 512;
    return limits;
}

ServeOptions default_server() { return ServeOptions{}; }

ninfer::PromptCapabilities effort_capabilities() {
    ninfer::PromptCapabilities capabilities;
    capabilities.enable_thinking                 = true;
    capabilities.reasoning_effort.low            = true;
    capabilities.reasoning_effort.medium         = true;
    capabilities.reasoning_effort.xhigh          = true;
    capabilities.reasoning_effort.default_effort = ninfer::ReasoningEffort::XHigh;
    return capabilities;
}

ninfer::RequestOptions test_request_options(const GenerationRequest& request,
                                            const ServeOptions& server) {
    return to_request_options(request, server,
                              resolve_request_semantics(request, server, effort_capabilities()));
}

ninfer::OwnedMedia fake_media(const ContentPart& part) {
    ninfer::OwnedMedia media;
    media.kind =
        part.kind == ContentKind::Image ? ninfer::MediaKind::Image : ninfer::MediaKind::Video;
    media.bytes.push_back(0);
    media.media_type = part.source.media_type;
    return media;
}

ninfer::PromptInput translate(const GenerationRequest& req, std::string_view system_prepend = {}) {
    const ServeOptions server = default_server();
    return to_prompt_input(req, resolve_request_semantics(req, server, effort_capabilities()),
                           fake_media, system_prepend);
}

std::string joined_text(const ninfer::ChatMessage& message) {
    std::string text;
    for (const ninfer::MessagePart& part : message.parts) {
        if (part.kind == ninfer::MessagePartKind::Text) { text += part.text; }
    }
    return text;
}

// Strip "data: " prefix and trailing blank line from an SSE event, returning the
// parsed JSON payload.
Json parse_sse(const std::string& event) {
    const std::string prefix = "data: ";
    const std::string suffix = "\n\n";
    if (event.rfind(prefix, 0) != 0 || event.size() < prefix.size() + suffix.size()) {
        throw std::runtime_error("bad SSE framing: " + event);
    }
    const std::string json =
        event.substr(prefix.size(), event.size() - prefix.size() - suffix.size());
    return Json::parse(json);
}

int test_parse_string_content() {
    int failures    = 0;
    const Json body = {{"model", "qwen3.8-27b"},
                       {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})}};
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.model == "qwen3.8-27b", "model parsed");
    failures += check(req.messages.size() == 1, "one message parsed");
    failures += check(req.messages[0].role == ninfer::ChatRole::User, "role parsed");
    failures += check(req.messages[0].content.size() == 1, "one content part");
    failures += check(req.messages[0].content[0].kind == ContentKind::Text, "text part kind");
    failures += check(req.messages[0].content[0].text == "hello", "text part content");
    failures += check(!req.stream, "stream defaults false");
    failures += check(req.max_tokens == 512, "max_tokens default applied");
    failures += check(!req.max_tokens_set, "max_tokens_set false when defaulted");
    return failures;
}

int test_replay_assistant_reasoning() {
    namespace ds              = ninfer::targets::deepseek_v4_1_flash::frontend_internal;
    Json body                 = Json::parse(R"({
        "model": "deepseek-v4.1-flash",
        "enable_thinking": true,
        "messages": [
            {"role":"user", "content":"Check the status."},
            {"role":"assistant", "content":null, "tool_calls":[
                {"id":"call_1", "type":"function", "function":{"name":"check", "arguments":"{}"}}
            ]},
            {"role":"tool", "tool_call_id":"call_1", "content":"ready"},
            {"role":"user", "content":"What does that mean?"}
        ],
        "tools": [{"type":"function", "function":{"name":"check"}}]
    })");
    const Json assistant      = body.at("messages").at(1);
    Json& message             = body.at("messages").at(1);
    const std::string thought = " Inspect status.\nUse the result. ";
    const Json details        = Json::parse(R"([
        {"type":"reasoning.text", "text":"Use the result. ", "index":4},
        {"type":"reasoning.summary", "summary":"ignored summary", "index":0},
        {"type":"reasoning.text", "text":" status.\n", "index":3},
        {"type":"reasoning.encrypted", "data":"opaque", "index":0},
        {"type":"reasoning.text", "text":" Inspect", "index":2},
        {"type":"reasoning.text", "text":"", "index":3}
    ])");
    int failures              = 0;
    for (const char* field :
         {"reasoning_content", "reasoning", "reasoning_text", "reasoning_details"}) {
        message        = assistant;
        message[field] = std::string_view(field) == "reasoning_details" ? details : Json(thought);
        const auto req = parse_chat_completion_request(body, default_limits());
        failures += check(req.messages.at(1).reasoning_content == thought,
                          std::string(field) + " preserves the exact reasoning text");
    }

    // The details-only tool turn is older than the latest user message. DeepSeek keeps its
    // reasoning because tools remain declared.
    const auto prompt = translate(parse_chat_completion_request(body, default_limits()));
    const std::array history{
        ds::EncoderMessage{.role    = ds::MessageRole::User,
                           .content = joined_text(prompt.messages.at(0))},
        ds::EncoderMessage{.role              = ds::MessageRole::Assistant,
                           .reasoning_content = prompt.messages.at(1).reasoning_content,
                           .tool_calls        = prompt.messages.at(1).tool_calls},
        ds::EncoderMessage{.role         = ds::MessageRole::Tool,
                           .content      = joined_text(prompt.messages.at(2)),
                           .tool_call_id = prompt.messages.at(2).tool_call_id},
        ds::EncoderMessage{.role    = ds::MessageRole::User,
                           .content = joined_text(prompt.messages.at(3))}};
    const auto rendered = ds::render_chat_prompt(history, {.tools = prompt.options.tool_jsons});
    failures += check(rendered.text.find("<think>" + thought + "</think>") != std::string::npos &&
                          rendered.text.find("ignored summary") == std::string::npos,
                      "DeepSeek renders the replayed reasoning before the historical tool call");

    for (const char* field : {"reasoning_content", "reasoning", "reasoning_text"}) {
        message[field] = thought;
    }
    const auto agreeing = parse_chat_completion_request(body, default_limits());
    failures += check(agreeing.messages.at(1).reasoning_content == thought &&
                          agreeing.history_reasoning_conflict_count == 0,
                      "agreeing reasoning spellings are not concatenated or counted as conflicts");

    message["reasoning_content"] = "native text";
    message["reasoning"]         = "vendor text";
    message["reasoning_text"]    = thought + ' ';
    for (const char* field : {"reasoning_content", "reasoning", "reasoning_text"}) {
        const auto req = parse_chat_completion_request(body, default_limits());
        failures += check(req.messages.at(1).reasoning_content ==
                                  message.at(field).get_ref<const std::string&>() &&
                              req.history_reasoning_conflict_count == 1,
                          std::string(field) + " wins and disagreement is counted once");
        message[field] = std::string_view(field) == "reasoning" ? Json("") : Json();
    }
    const auto fallback = parse_chat_completion_request(body, default_limits());
    failures += check(fallback.messages.at(1).reasoning_content == thought &&
                          fallback.history_reasoning_conflict_count == 0,
                      "null and empty fields neither override details nor count as conflicts");

    message["reasoning_details"] = Json::parse(R"([
        {"type":"reasoning.text", "text":"first", "index":1},
        {"type":"reasoning.text", "text":" second"},
        {"type":"reasoning.text", "text":" third", "index":1}
    ])");
    failures += check(
        parse_chat_completion_request(body, default_limits()).messages.at(1).reasoning_content ==
            "first second third",
        "missing index uses array position; tied indices keep array order");

    const std::array invalid = {
        R"({"reasoning_content": 1})",
        R"({"reasoning": []})",
        R"({"reasoning_text": false})",
        R"({"reasoning_details": "text"})",
        R"({"reasoning_details": [null]})",
        R"({"reasoning_details": [{"type": 5}]})",
        R"({"reasoning_details": [{"type": "reasoning.text"}]})",
        R"({"reasoning_details": [{"type": "reasoning.text", "text": 4}]})",
        R"({"reasoning_details": [{"type": "reasoning.text", "text": "a", "index": -1}]})",
        R"({"reasoning_details": [{"type": "reasoning.text", "text": "a", "index": "0"}]})"};
    for (const char* input : invalid) {
        message                      = assistant;
        message["reasoning_content"] = thought;
        message.update(Json::parse(input));
        try {
            (void)parse_chat_completion_request(body, default_limits());
            failures += fail(std::string("invalid reasoning accepted: ") + input);
        } catch (const ApiException& error) {
            failures += check(error.error().status == 400 && error.error().param == "messages",
                              std::string("invalid reasoning did not produce HTTP 400: ") + input);
        }
    }
    return failures;
}

int test_longer_reasoning_sources() {
    Json body     = Json::parse(R"({"model":"m", "messages":[
        {"role":"assistant", "content":"answer", "reasoning_content":""}
    ]})");
    Json& message = body.at("messages").at(0);

    struct LengthCase {
        std::size_t winner_bytes;
        std::size_t loser_bytes;
        std::size_t expected_count;
    };

    int failures = 0;
    for (const auto& [winner_bytes, loser_bytes, expected_count] :
         {LengthCase{0, 2048, 0}, LengthCase{4, 259, 0}, LengthCase{4, 260, 1},
          LengthCase{1024, 1280, 1}, LengthCase{1025, 1281, 0}, LengthCase{1025, 1282, 1}}) {
        const std::string winner(winner_bytes, 'w');
        const std::string loser(loser_bytes, 'l');
        message["reasoning"]      = winner;
        message["reasoning_text"] = loser;
        const auto req            = parse_chat_completion_request(body, default_limits());
        failures +=
            check(req.history_reasoning_longer_loser_count == expected_count &&
                      req.messages.at(0).reasoning_content == (winner.empty() ? loser : winner),
                  "longer source requires both length thresholds and does not change precedence: " +
                      std::to_string(winner_bytes) + '/' + std::to_string(loser_bytes));
    }
    return failures;
}

int test_ninfer_capture_object() {
    const Json base = {{"model", "m"},
                       {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})}};
    int failures    = 0;
    failures +=
        check(!parse_chat_completion_request(base, default_limits()).capture_context_checkpoint,
              "omitted ninfer does not pin");
    for (const Json& vendor : {Json::object(), Json{{"capture_context_checkpoint", false}},
                               Json{{"cache_write", true}}}) {
        Json unpinned      = base;
        unpinned["ninfer"] = vendor;
        const auto parsed  = parse_chat_completion_request(unpinned, default_limits());
        failures += check(
            !test_request_options(parsed, default_server()).execution.capture_context_checkpoint &&
                parsed.cache_write,
            "empty or explicit false vendor options preserve ordinary execution");
    }
    failures += check(parse_chat_completion_request(base, default_limits()).cache_write,
                      "omitted cache_write preserves ordinary caching");
    for (bool stream : {false, true}) {
        Json disposable      = base;
        disposable["stream"] = stream;
        disposable["ninfer"] = Json{{"cache_write", false}};
        const auto parsed    = parse_chat_completion_request(disposable, default_limits());
        failures += check(!parsed.cache_write &&
                              !test_request_options(parsed, default_server()).execution.cache_write,
                          "disposable option reaches Engine for both response modes");
        disposable["ninfer"]["capture_context_checkpoint"] = true;
        try {
            (void)parse_chat_completion_request(disposable, default_limits());
            failures += fail("disposable capture conflict accepted");
        } catch (const ApiException& error) {
            failures += check(
                error.error().status == 400 && error.error().code == "cache_write_conflict" &&
                    error.error().param == "ninfer.capture_context_checkpoint" &&
                    error.error().message.find("requires cache_write=true") != std::string::npos,
                "disposable capture conflict diagnostic");
        }
        disposable["ninfer"] = Json{{"cache_write", 0}};
        failures += check(
            throws_api([&] { (void)parse_chat_completion_request(disposable, default_limits()); }),
            "non-boolean cache_write rejected");
    }
    Json pin                       = base;
    pin["ninfer"]                  = Json{{"capture_context_checkpoint", true}};
    const GenerationRequest pinned = parse_chat_completion_request(pin, default_limits());
    failures += check(pinned.capture_context_checkpoint, "ninfer capture flag parsed");
    failures +=
        check(test_request_options(pinned, default_server()).execution.capture_context_checkpoint,
              "ninfer capture flag reached ExecutionOptions");
    Json unknown      = base;
    unknown["ninfer"] = Json{{"capture_context_checkpoint", true}, {"foo", 1}};
    failures += check(api_code([&] {
                          (void)parse_chat_completion_request(unknown, default_limits());
                      }) == "ninfer_option_not_supported",
                      "unknown ninfer key rejected");
    Json not_bool      = base;
    not_bool["ninfer"] = Json{{"capture_context_checkpoint", 1}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(not_bool, default_limits()); }),
              "non-bool capture flag rejected");
    Json not_object      = base;
    not_object["ninfer"] = true;
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(not_object, default_limits()); }),
        "non-object ninfer rejected");
    Json ninfer_null      = base;
    ninfer_null["ninfer"] = nullptr;
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(ninfer_null, default_limits()); }),
        "Chat ninfer null is rejected");
    return failures;
}

int test_preserve_thinking_options() {
    const Json base = {
        {"model", "m"},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})},
    };
    int failures = 0;

    Json kwargs                    = base;
    kwargs["chat_template_kwargs"] = Json{{"preserve_thinking", true}};
    const GenerationRequest kwargs_request =
        parse_chat_completion_request(kwargs, default_limits());
    failures += check(kwargs_request.preserve_thinking == true,
                      "chat_template_kwargs preserve_thinking parsed");
    failures += check(translate(kwargs_request).options.preserve_thinking,
                      "resolved preserve_thinking reached PromptInput");

    Json alias                 = base;
    alias["preserve_thinking"] = false;
    failures +=
        check(parse_chat_completion_request(alias, default_limits()).preserve_thinking == false,
              "top-level preserve_thinking alias parsed");

    Json same                 = kwargs;
    same["preserve_thinking"] = true;
    failures +=
        check(parse_chat_completion_request(same, default_limits()).preserve_thinking == true,
              "matching preserve_thinking values rejected");

    Json nulls                    = base;
    nulls["preserve_thinking"]    = nullptr;
    nulls["chat_template_kwargs"] = Json{{"preserve_thinking", nullptr}, {"future", nullptr}};
    failures +=
        check(!parse_chat_completion_request(nulls, default_limits()).preserve_thinking.has_value(),
              "null preserve_thinking did not remain omitted");

    Json conflict                 = kwargs;
    conflict["preserve_thinking"] = false;
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(conflict, default_limits()); }),
              "conflicting preserve_thinking values accepted");

    Json bad_kwargs                    = base;
    bad_kwargs["chat_template_kwargs"] = true;
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(bad_kwargs, default_limits()); }),
        "non-object chat_template_kwargs accepted");
    Json bad_value                    = base;
    bad_value["chat_template_kwargs"] = Json{{"preserve_thinking", "yes"}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(bad_value, default_limits()); }),
              "non-boolean preserve_thinking accepted");
    Json unknown                    = base;
    unknown["chat_template_kwargs"] = Json{{"preserve_thinking", true}, {"foo", 1}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(unknown, default_limits()); }),
              "unknown non-null chat template option accepted");
    return failures;
}

int test_default_thinking_budget() {
    int failures = 0;
    enum class Protocol { Chat, Responses, Anthropic };
    for (const auto protocol : {Protocol::Chat, Protocol::Responses, Protocol::Anthropic}) {
        const Json base =
            protocol == Protocol::Responses
                ? Json{{"model", "m"}, {"input", "hello"}}
                : Json{{"model", "m"},
                       {"max_tokens", 512},
                       {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})}};
        const auto parse = [&](const Json& body) {
            if (protocol == Protocol::Chat)
                return parse_chat_completion_request(body, default_limits());
            if (protocol == Protocol::Responses)
                return parse_responses_request(body, default_limits()).generation;
            return parse_messages_request(body, default_limits());
        };
        const auto set_budget = [&](Json& body, const Json& value) {
            if (protocol == Protocol::Chat)
                body["thinking_token_budget"] = value;
            else if (protocol == Protocol::Responses)
                body["ninfer"]["thinking_token_budget"] = value;
            else
                body["thinking"] = Json{{"type", "adaptive"}, {"budget_tokens", value}};
        };
        const auto disable = [&](Json& body) {
            if (protocol == Protocol::Chat)
                body["enable_thinking"] = false;
            else if (protocol == Protocol::Responses)
                body["reasoning"] = Json{{"effort", "none"}};
            else {
                if (!body.contains("thinking")) body["thinking"] = Json::object();
                body["thinking"]["type"] = "disabled";
            }
        };
        const auto set_low = [&](Json& body) {
            if (protocol == Protocol::Chat)
                body["reasoning_effort"] = "low";
            else if (protocol == Protocol::Responses)
                body["reasoning"] = Json{{"effort", "low"}};
            else
                body["output_config"] = Json{{"effort", "low"}};
        };
        for (const std::optional<std::uint32_t> default_budget :
             {std::optional<std::uint32_t>{}, std::optional<std::uint32_t>{16384}}) {
            ServeOptions server;
            server.default_thinking_token_budget = default_budget;
            const auto resolve                   = [&](const Json& body) {
                const auto request = parse(body);
                const auto semantics =
                    resolve_request_semantics(request, server, effort_capabilities());
                const auto options = to_request_options(request, server, semantics);
                failures +=
                    check(options.output.thinking_token_budget == semantics.thinking_token_budget,
                          "resolved reasoning cap changed entering Engine options");
                return semantics;
            };
            failures += check(!parse(base).thinking_token_budget_specified &&
                                  resolve(base).thinking_token_budget == default_budget,
                              "omitted reasoning cap did not inherit the server default");
            Json null_wrapper = base;
            if (protocol == Protocol::Responses)
                null_wrapper["ninfer"] = nullptr;
            else if (protocol == Protocol::Anthropic)
                null_wrapper["thinking"] = nullptr;
            failures += check(!parse(null_wrapper).thinking_token_budget_specified &&
                                  resolve(null_wrapper).thinking_token_budget == default_budget,
                              "null wrapper was mistaken for an explicit budget opt-out");
            if (protocol == Protocol::Anthropic) {
                Json adaptive        = base;
                adaptive["thinking"] = Json{{"type", "adaptive"}};
                failures += check(resolve(adaptive).thinking_token_budget == default_budget,
                                  "adaptive thinking without budget did not inherit default");
            }
            Json explicit_null = base;
            set_budget(explicit_null, nullptr);
            failures += check(parse(explicit_null).thinking_token_budget_specified &&
                                  !resolve(explicit_null).thinking_token_budget,
                              "explicit null did not disable the server reasoning cap");
            for (const std::uint32_t budget : {4096U, 4294967295U}) {
                Json positive = base;
                set_budget(positive, budget);
                failures += check(parse(positive).thinking_token_budget_specified &&
                                      resolve(positive).thinking_token_budget == budget,
                                  "explicit positive reasoning cap did not override the default");
                disable(positive);
                failures += check(throws_api([&] { (void)resolve(positive); }),
                                  "positive reasoning cap with disabled thinking was accepted");
            }
            Json disabled = base;
            disable(disabled);
            failures += check(!resolve(disabled).enable_thinking &&
                                  !resolve(disabled).thinking_token_budget,
                              "inherited reasoning cap remained active with thinking disabled");
            disable(explicit_null);
            failures += check(!resolve(explicit_null).thinking_token_budget,
                              "disabled thinking rejected explicit unlimited reasoning");
            server.enable_thinking = false;
            Json low               = base;
            set_low(low);
            failures += check(resolve(low).enable_thinking &&
                                  resolve(low).thinking_token_budget == default_budget,
                              "effort-enabled thinking did not inherit the server cap");
        }
        for (const Json& value : {Json(0), Json(-1), Json(1.5), Json(4294967296ULL), Json(true)}) {
            Json invalid = base;
            set_budget(invalid, value);
            failures += check(throws_api([&] { (void)parse(invalid); }),
                              "protocol accepted an invalid reasoning cap");
        }
    }
    return failures;
}

int test_reasoning_effort() {
    const Json base = {
        {"model", "m"},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})},
    };
    int failures = 0;

    Json capped                     = base;
    capped["thinking_token_budget"] = 4096;
    const auto capped_request       = parse_chat_completion_request(capped, default_limits());
    failures += check(
        capped_request.thinking_token_budget == 4096 &&
            test_request_options(capped_request, default_server()).output.thinking_token_budget ==
                4096,
        "Chat reasoning cap did not reach Engine options");
    for (const Json& value : {Json(0), Json(-1), Json(1.5), Json(4294967296ULL), Json(true)}) {
        capped["thinking_token_budget"] = value;
        failures += check(
            throws_api([&] { (void)parse_chat_completion_request(capped, default_limits()); }),
            "Chat accepted invalid reasoning cap");
    }
    capped["thinking_token_budget"] = nullptr;
    failures +=
        check(!parse_chat_completion_request(capped, default_limits()).thinking_token_budget,
              "null cap was not unlimited");
    capped["thinking_token_budget"] = 4096;
    capped["enable_thinking"]       = false;
    failures += check(throws_api([&] {
                          (void)resolve_request_semantics(
                              parse_chat_completion_request(capped, default_limits()),
                              default_server(), effort_capabilities());
                      }),
                      "disabled thinking accepted a cap");
    CompletionUsage capped_usage{1,
                                 4,
                                 {.budget_tokens        = 4096,
                                  .used_tokens          = 4096,
                                  .prior_attempt_tokens = 200,
                                  .forced_closes        = 1,
                                  .limit_reached        = true}};
    capped_usage.reasoning_limit.forced_tokens.push_back(
        {.generated_token_index = 3, .token = 42, .target_logprob = -2.5F});
    const Json capped_wire = Json::parse(
        make_chat_completion_response("id", "m", 0, "answer", "trace", "stop", capped_usage));
    const auto& limit = capped_wire.at("usage").at("ninfer").at("reasoning_limit");
    failures += check(limit.at("forced_closes") == 1 && limit.at("used_tokens") == 4096 &&
                          limit.at("total_used_tokens") == 4296,
                      "Chat usage conflated the current reasoning allowance with cumulative work");

    const auto& forced =
        capped_wire.at("usage").at("ninfer").at("reasoning_limit").at("forced_tokens")[0];
    failures +=
        check(forced.at("policy_forced") == true && forced.at("generated_token_index") == 3 &&
                  forced.at("target_logprob") == -2.5F,
              "forced framing provenance missing");
    ApiError failed;
    failed.code            = "recovery_exhausted";
    failed.reasoning_limit = capped_usage.reasoning_limit;
    failed.recovery        = {.outcome  = ninfer::RecoveryOutcome::Exhausted,
                              .cause    = "tool_loop_escalation",
                              .period   = 2,
                              .count    = 6,
                              .attempts = 1};
    const Json failed_wire = Json::parse(make_error_body(failed));
    failures +=
        check(failed_wire.at("error").at("ninfer").at("reasoning_limit").at("used_tokens") == 4096,
              "failed request lost reasoning policy ledger");
    failures += check(failed_wire.at("error").at("ninfer").at("recovery") ==
                          Json{{"outcome", "exhausted"},
                               {"cause", "tool_loop_escalation"},
                               {"period", 2},
                               {"count", 6},
                               {"attempts", 1},
                               {"discarded_output_tokens", 0}},
                      "Chat error lost terminal recovery metadata");
    ninfer::RequestError request_error(ninfer::RequestErrorKind::RecoveryExhausted, "capped");
    request_error.set_reasoning_limit(capped_usage.reasoning_limit);
    failures += check(request_error.reasoning_limit().forced_tokens.size() == 1,
                      "RequestError lost forced framing provenance");
    const auto mismatch = request_error_to_api_error(
        ninfer::RequestError(ninfer::RequestErrorKind::ToolGrammarMismatch,
                             "NInfer tool grammar/parser framing mismatch"));
    const auto rejection = request_error_to_api_error(ninfer::RequestError(
        ninfer::RequestErrorKind::RecoveryExhausted, "invalid tool arguments", failed.recovery));
    failures +=
        check(mismatch.status == 500 && mismatch.code == "tool_grammar_mismatch" &&
                  mismatch.type == "server_error" && mismatch.param.empty() &&
                  rejection.code == "generation_recovery_exhausted" &&
                  rejection.recovery.outcome == ninfer::RecoveryOutcome::Exhausted,
              "a tool framing mismatch and a deferred recovery exhaustion remain distinguishable");
    const auto helper_fault = request_error_to_api_error(ninfer::RequestError(
        ninfer::RequestErrorKind::ExpertHelperFault, "expert helper data fault"));
    failures += check(helper_fault.status == 500 && helper_fault.code == "expert_helper_fault" &&
                          helper_fault.type == "server_error" && helper_fault.param.empty(),
                      "damaged helper data must fail a request with its own error code");

    Json low                            = base;
    low["reasoning_effort"]             = "low";
    const GenerationRequest low_request = parse_chat_completion_request(low, default_limits());
    failures += check(low_request.reasoning_effort == RequestedReasoningEffort::Low,
                      "Chat Completions reasoning_effort was not parsed");
    const ninfer::PromptInput low_prompt = translate(low_request);
    failures += check(low_prompt.options.enable_thinking &&
                          low_prompt.options.reasoning_effort == ninfer::ReasoningEffort::Low,
                      "Chat Completions low effort did not reach PromptInput");

    Json none                = base;
    none["reasoning_effort"] = "none";
    const ninfer::PromptInput none_prompt =
        translate(parse_chat_completion_request(none, default_limits()));
    failures += check(!none_prompt.options.enable_thinking && !none_prompt.options.reasoning_effort,
                      "Chat Completions none effort did not disable thinking");

    for (const auto& [wire, expected] :
         std::array<std::pair<const char*, RequestedReasoningEffort>, 6>{
             {{"minimal", RequestedReasoningEffort::Minimal},
              {"medium", RequestedReasoningEffort::Medium},
              {"high", RequestedReasoningEffort::High},
              {"xhigh", RequestedReasoningEffort::XHigh},
              {"max", RequestedReasoningEffort::Max},
              {"none", RequestedReasoningEffort::None}}}) {
        Json body                = base;
        body["reasoning_effort"] = wire;
        failures += check(parse_chat_completion_request(body, default_limits()).reasoning_effort ==
                              expected,
                          std::string("Chat Completions did not accept protocol effort ") + wire);
    }

    Json high                            = base;
    high["reasoning_effort"]             = "high";
    const GenerationRequest high_request = parse_chat_completion_request(high, default_limits());
    failures += check(api_code([&] {
                          (void)resolve_request_semantics(high_request, default_server(),
                                                          effort_capabilities());
                      }) == "reasoning_effort_not_supported",
                      "protocol-valid high effort was not rejected by template capability");

    ninfer::PromptCapabilities toggle_capabilities;
    toggle_capabilities.enable_thinking = true;
    failures += check(api_code([&] {
                          (void)resolve_request_semantics(low_request, default_server(),
                                                          toggle_capabilities);
                      }) == "reasoning_effort_not_supported",
                      "reasoning effort was accepted without template support");

    Json conflict               = low;
    conflict["enable_thinking"] = false;
    const GenerationRequest conflicting_request =
        parse_chat_completion_request(conflict, default_limits());
    failures += check(api_code([&] {
                          (void)resolve_request_semantics(conflicting_request, default_server(),
                                                          effort_capabilities());
                      }) == "conflicting_template_option",
                      "conflicting enable_thinking and reasoning_effort were accepted");

    Json invalid                = base;
    invalid["reasoning_effort"] = "ultra";
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(invalid, default_limits()); }),
              "unknown Chat Completions reasoning effort was accepted");
    invalid["reasoning_effort"] = 1;
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(invalid, default_limits()); }),
              "non-string Chat Completions reasoning effort was accepted");
    return failures;
}

int test_deepseek_thinking() {
    const Json base     = {{"model", "m"},
                           {"messages", Json::array({{{"role", "user"}, {"content", "hello"}}})}};
    ServeOptions server = default_server();
    const auto resolve  = [&](const Json& body) {
        return resolve_request_semantics(parse_chat_completion_request(body, default_limits()),
                                         server, effort_capabilities());
    };
    int failures           = 0;
    Json body              = base;
    body["thinking"]       = {{"type", "disabled"}};
    server.enable_thinking = true;
    const auto disabled    = resolve(body);
    failures += check(!disabled.enable_thinking && !disabled.reasoning_effort,
                      "DeepSeek disabled did not override the Chat thinking default");

    body["reasoning_effort"] = "low";
    const auto low           = resolve(body);
    failures += check(low.enable_thinking && low.reasoning_effort == ninfer::ReasoningEffort::Low,
                      "Chat explicit low effort did not override DeepSeek disabled");

    body["thinking"]["type"] = "enabled";
    body["reasoning_effort"] = "none";
    const auto none          = resolve(body);
    failures += check(!none.enable_thinking && !none.reasoning_effort,
                      "Chat explicit none effort did not override DeepSeek enabled");

    body["reasoning_effort"] = nullptr;
    server.enable_thinking   = false;
    const auto enabled       = resolve(body);
    failures += check(enabled.enable_thinking && !enabled.reasoning_effort,
                      "DeepSeek enabled did not turn on Chat thinking at the default effort");

    body["enable_thinking"] = false;
    failures += check(api_code([&] { (void)resolve(body); }) == "conflicting_template_option",
                      "Chat accepted contradictory thinking.type and enable_thinking");
    body.erase("enable_thinking");
    body["reasoning_effort"] = "low";
    const auto reject = [&](const Json& thinking, std::string_view code, std::string_view param) {
        body["thinking"] = thinking;
        try {
            (void)resolve(body);
        } catch (const ApiException& error) {
            return error.error().status == 400 && error.error().code == code &&
                   error.error().param == param;
        }
        return false;
    };
    failures += check(reject("disabled", "invalid_thinking", "thinking") &&
                          reject(nullptr, "invalid_thinking", "thinking"),
                      "Chat did not reject non-object thinking with HTTP 400");
    failures += check(reject(Json::object(), "invalid_thinking", "thinking.type") &&
                          reject({{"type", 1}}, "invalid_thinking", "thinking.type") &&
                          reject({{"type", "adaptive"}}, "invalid_thinking", "thinking.type"),
                      "Chat did not reject invalid thinking.type despite explicit effort");
    body["thinking"] = {{"type", "enabled"}, {"budget_tokens", 1024}, {"display", "omitted"}};
    server.default_thinking_token_budget = 4096;
    const auto passthrough               = resolve(body);
    failures += check(passthrough.enable_thinking &&
                          passthrough.reasoning_effort == ninfer::ReasoningEffort::Low &&
                          passthrough.thinking_token_budget == 4096,
                      "Chat extra thinking keys changed effort or the inherited cap");
    return failures;
}

int test_parse_parts_and_flatten() {
    int failures    = 0;
    const Json body = {
        {"model", "m"},
        {"messages",
         Json::array({Json{{"role", "user"},
                           {"content", Json::array({Json{{"type", "text"}, {"text", "a"}},
                                                    Json{{"type", "text"}, {"text", "b"}}})}}})}};
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.messages[0].content.size() == 2, "two content parts");
    const ninfer::PromptInput prompt = translate(req);
    failures += check(prompt.messages.size() == 1, "flattened to one message");
    failures += check(joined_text(prompt.messages[0]) == "a\nb", "text parts joined");
    return failures;
}

int test_parse_media_in_translate() {
    const Json body = {
        {"model", "m"},
        {"messages",
         Json::array({Json{
             {"role", "user"},
             {"content",
              Json::array(
                  {Json{{"type", "image_url"},
                        {"image_url", Json{{"url", "data:image/png;base64,AA=="}}}},
                   Json{{"type", "video_url"},
                        {"video_url", Json{{"url", "https://example.test/clip.mp4"}}}}})}}})}};
    const GenerationRequest req      = parse_chat_completion_request(body, default_limits());
    const ninfer::PromptInput prompt = translate(req);
    int failures                     = 0;
    failures += check(req.messages[0].content[0].kind == ContentKind::Image,
                      "image content kind preserved");
    failures += check(req.messages[0].content[0].source.kind ==
                          ninfer::product::media_acquire::SourceKind::Data,
                      "image data URI source preserved");
    failures += check(prompt.messages[0].parts[0].kind == ninfer::MessagePartKind::Media &&
                          prompt.messages[0].parts[0].media.kind == ninfer::MediaKind::Image,
                      "image translated to structured chat part");
    failures += check(req.messages[0].content[1].kind == ContentKind::Video,
                      "video content kind preserved");
    failures += check(req.messages[0].content[1].source.kind ==
                          ninfer::product::media_acquire::SourceKind::Url,
                      "video URL source preserved");
    failures += check(prompt.messages[0].parts[1].kind == ninfer::MessagePartKind::Media &&
                          prompt.messages[0].parts[1].media.kind == ninfer::MediaKind::Video,
                      "video translated to structured chat part");
    return failures;
}

int test_instruction_roles_preserved() {
    const Json body = {
        {"model", "m"},
        {"messages", Json::array({Json{{"role", "developer"}, {"content", "be terse"}},
                                  Json{{"role", "user"}, {"content", "hi"}},
                                  Json{{"role", "system"}, {"content", "new context"}}})}};
    const GenerationRequest req      = parse_chat_completion_request(body, default_limits());
    const ninfer::PromptInput prompt = translate(req);
    int failures                     = 0;
    failures +=
        check(req.messages.size() == 3 && req.messages[0].role == ninfer::ChatRole::Developer &&
                  req.messages[1].role == ninfer::ChatRole::User &&
                  req.messages[2].role == ninfer::ChatRole::System,
              "schema did not preserve ordered developer/system roles");
    failures += check(prompt.messages.size() == 3 &&
                          prompt.messages[0].role == ninfer::ChatRole::Developer &&
                          prompt.messages[1].role == ninfer::ChatRole::User &&
                          prompt.messages[2].role == ninfer::ChatRole::System,
                      "translation changed roles before target-specific lowering");
    return failures;
}

int test_reject_unsupported() {
    int failures    = 0;
    const Json base = {{"model", "m"},
                       {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})}};

    Json n2 = base;
    n2["n"] = 2;
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(n2, default_limits()); }),
              "n>1 rejected");

    Json custom_tool = base;
    custom_tool["tools"] =
        Json::array({Json{{"type", "custom"}, {"custom", Json{{"name", "search"}}}}});
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(custom_tool, default_limits()); }),
        "custom tools rejected");

    Json functions         = base;
    functions["functions"] = Json::array({Json::object()});
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(functions, default_limits()); }),
              "deprecated functions rejected");

    Json function_call             = base;
    function_call["function_call"] = "auto";
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(function_call, default_limits()); }),
        "deprecated function_call rejected");

    Json rf                   = base;
    rf["response_format"]     = Json{{"type", "json_object"}};
    const auto object_request = parse_chat_completion_request(rf, default_limits());
    failures +=
        check(object_request.output_constraint && object_request.output_constraint->kind ==
                                                      ninfer::OutputConstraintKind::JsonObject,
              "json response_format was not translated");

    Json schema_format               = base;
    schema_format["response_format"] = Json{
        {"type", "json_schema"},
        {"json_schema", {{"name", "result"}, {"schema", {{"type", "object"}}}, {"strict", true}}}};
    const auto schema_request = parse_chat_completion_request(schema_format, default_limits());
    failures += check(schema_request.output_constraint &&
                          schema_request.output_constraint->kind ==
                              ninfer::OutputConstraintKind::JsonSchema &&
                          Json::parse(schema_request.output_constraint->source)["type"] == "object",
                      "JSON schema format was not translated");
    schema_format["response_format"]["json_schema"]["strict"] = "true";
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(schema_format, default_limits()); }),
        "invalid strict type accepted");
    Json grammar_request                  = base;
    grammar_request["structured_outputs"] = {{"grammar", "root ::= \"yes\""}};
    const auto parsed_grammar = parse_chat_completion_request(grammar_request, default_limits());
    failures += check(parsed_grammar.output_constraint && parsed_grammar.output_constraint->kind ==
                                                              ninfer::OutputConstraintKind::Grammar,
                      "EBNF grammar was not translated");
    grammar_request["response_format"] = {{"type", "json_object"}};
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(grammar_request, default_limits()); }),
        "conflicting output constraints accepted");
    for (const Json& invalid :
         {Json("json_object"), Json{{"type", "unknown"}}, Json{{"type", "json_schema"}},
          Json{{"type", "json_object"}, {"schema", true}}}) {
        Json request               = base;
        request["response_format"] = invalid;
        failures += check(
            throws_api([&] { (void)parse_chat_completion_request(request, default_limits()); }),
            "malformed output format accepted");
    }

    Json rf_text               = base;
    rf_text["response_format"] = Json{{"type", "text"}};
    bool text_ok               = true;
    try {
        (void)parse_chat_completion_request(rf_text, default_limits());
    } catch (...) { text_ok = false; }
    failures += check(text_ok, "text response_format accepted");

    Json no_model = {{"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(no_model, default_limits()); }),
              "missing model rejected");

    Json function_role = {
        {"model", "m"}, {"messages", Json::array({Json{{"role", "function"}, {"content", "x"}}})}};
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(function_role, default_limits()); }),
        "function role rejected");
    return failures;
}

int test_parse_function_tools_and_choices() {
    int failures = 0;
    const Json tool =
        Json{{"type", "function"},
             {"function",
              Json{{"name", "get_weather"},
                   {"description", "Fetch weather"},
                   {"parameters", Json{{"type", "object"},
                                       {"properties", Json{{"city", Json{{"type", "string"}}}}},
                                       {"required", Json::array({"city"})}}},
                   {"strict", true}}}};
    const Json base = {{"model", "m"},
                       {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
                       {"tools", Json::array({tool})}};

    GenerationRequest req = parse_chat_completion_request(base, default_limits());
    failures += check(req.tools.size() == 1, "one tool parsed");
    failures += check(req.tools[0].name == "get_weather", "tool name parsed");
    failures += check(req.tools[0].description == "Fetch weather", "tool description parsed");
    failures += check(req.tools[0].strict, "tool strict metadata parsed");
    failures += check(Json::parse(req.tools[0].parameters_json).at("required").at(0) == "city",
                      "tool parameters carried");
    failures += check(Json::parse(req.tools[0].definition_json).at("type") == "function",
                      "tool definition json carried");
    failures += check(req.tool_choice.mode == ToolChoiceMode::Auto, "default tool choice is auto");
    failures += check(req.uses_tools(), "tools enabled by default");
    const auto declared_function = [&](const Json& strict) {
        Json body      = base;
        auto& function = body["tools"][0]["function"];
        function.erase("strict");
        if (!strict.is_discarded()) { function["strict"] = strict; }
        const auto parsed = parse_chat_completion_request(body, default_limits());
        return Json::parse(parsed.tools.at(0).definition_json).at("function");
    };
    failures += check(!declared_function(Json(Json::value_t::discarded)).contains("strict") &&
                          !declared_function(nullptr).contains("strict"),
                      "an omitted or null strict stays out of the prompt declaration");
    failures += check(declared_function(false).at("strict") == false &&
                          declared_function(true).at("strict") == true,
                      "an explicit strict stays in the prompt declaration");
    failures += check(test_request_options(req, default_server()).output.preserve_special_tokens,
                      "active tools preserve special tokens in Engine output");

    Json none           = base;
    none["tool_choice"] = "none";
    req                 = parse_chat_completion_request(none, default_limits());
    failures += check(req.tool_choice.mode == ToolChoiceMode::None, "tool_choice none parsed");
    failures += check(!req.uses_tools(), "tool_choice none disables tools");
    failures += check(!test_request_options(req, default_server()).output.preserve_special_tokens,
                      "disabled tools do not preserve special tokens");

    Json required           = base;
    required["tool_choice"] = "required";
    req                     = parse_chat_completion_request(required, default_limits());
    failures +=
        check(req.tool_choice.mode == ToolChoiceMode::Required, "tool_choice required parsed");

    Json named           = base;
    named["tool_choice"] = Json{{"type", "function"}, {"function", Json{{"name", "get_weather"}}}};
    req                  = parse_chat_completion_request(named, default_limits());
    failures += check(req.tool_choice.mode == ToolChoiceMode::Named, "named tool_choice parsed");
    failures += check(req.tool_choice.name == "get_weather", "named tool_choice name parsed");

    Json unknown           = base;
    unknown["tool_choice"] = Json{{"type", "function"}, {"function", Json{{"name", "missing"}}}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(unknown, default_limits()); }),
              "unknown named tool_choice rejected");
    return failures;
}

int test_parse_tool_history_messages() {
    int failures    = 0;
    const Json body = {
        {"model", "m"},
        {"messages",
         Json::array(
             {Json{{"role", "user"}, {"content", "weather?"}},
              Json{{"role", "assistant"},
                   {"content", nullptr},
                   {"tool_calls",
                    Json::array({Json{{"id", "call_1"},
                                      {"type", "function"},
                                      {"function", Json{{"name", "get_weather"},
                                                        {"arguments", R"({"city":"Paris"})"}}}}})}},
              Json{{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", R"({"temp":20})"}}})}};
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.messages.size() == 3, "tool history message count");
    failures += check(req.messages[1].tool_calls.size() == 1, "assistant tool call parsed");
    failures += check(req.messages[1].tool_calls[0].id == "call_1", "tool call id parsed");
    failures += check(req.messages[1].tool_calls[0].name == "get_weather", "tool call name parsed");
    failures += check(req.messages[1].tool_calls[0].arguments_json == R"({"city":"Paris"})",
                      "tool call arguments parsed");
    failures += check(req.messages[2].role == ninfer::ChatRole::Tool, "tool role parsed");
    failures += check(req.messages[2].tool_call_id == "call_1", "tool_call_id parsed");
    failures +=
        check(req.messages[2].content.at(0).text == R"({"temp":20})", "tool content parsed");
    failures += check(test_request_options(req, default_server()).output.preserve_special_tokens,
                      "tool history preserves special tokens in Engine output");

    Json text_parts                      = body;
    text_parts["messages"][2]["content"] = Json::array(
        {Json{{"type", "text"}, {"text", "part one "}}, Json{{"type", "text"}, {"text", "two"}}});
    const GenerationRequest parts_req = parse_chat_completion_request(text_parts, default_limits());
    failures += check(parts_req.messages[2].content.size() == 2 &&
                          parts_req.messages[2].content[0].text == "part one " &&
                          parts_req.messages[2].content[1].text == "two",
                      "tool text-part content parsed in order");
    Json image_part                      = body;
    image_part["messages"][2]["content"] = Json::array(
        {Json{{"type", "image_url"}, {"image_url", Json{{"url", "data:image/png;base64,AA=="}}}}});
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(image_part, default_limits()); }),
        "non-text tool content part rejected");
    Json null_content                      = body;
    null_content["messages"][2]["content"] = nullptr;
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(null_content, default_limits()); }),
        "null tool content rejected");

    Json bad_args                                                     = body;
    bad_args["messages"][1]["tool_calls"][0]["function"]["arguments"] = R"(["Paris"])";
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(bad_args, default_limits()); }),
              "non-object tool call arguments rejected");
    return failures;
}

int test_parse_stop_and_max_tokens() {
    int failures          = 0;
    Json body             = {{"model", "m"},
                             {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
                             {"stop", Json::array({"</s>", "STOP"})},
                             {"max_completion_tokens", 42}};
    GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.stop_strings.size() == 2, "two stop strings");
    failures += check(req.stop_strings[0] == "</s>", "stop string 0");
    failures += check(req.max_tokens == 42 && req.max_tokens_set, "max_completion_tokens alias");
    const ninfer::RequestOptions options = test_request_options(req, default_server());
    failures += check(options.execution.requested_output_tokens == 42,
                      "max_completion_tokens reaches Engine options");
    failures += check(options.stop.strings.size() == 2 && options.stop.strings[0].text == "</s>" &&
                          options.stop.strings[1].text == "STOP",
                      "stop strings reach Engine options");

    Json single = {{"model", "m"},
                   {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
                   {"stop", "END"}};
    req         = parse_chat_completion_request(single, default_limits());
    failures +=
        check(req.stop_strings.size() == 1 && req.stop_strings[0] == "END", "single stop string");
    return failures;
}

int test_parse_sampling_carried() {
    int failures    = 0;
    const Json body = {{"model", "m"},
                       {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
                       {"temperature", 0.7},
                       {"top_p", 0.9},
                       {"seed", 123},
                       {"logit_bias", Json{{"5", -1.5}}}};
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.sampling.temperature.has_value() && *req.sampling.temperature == 0.7,
                      "temperature carried");
    failures +=
        check(req.sampling.top_p.has_value() && *req.sampling.top_p == 0.9, "top_p carried");
    failures += check(req.sampling.seed.has_value() && *req.sampling.seed == 123u, "seed carried");
    failures +=
        check(req.sampling.logit_bias.count(5) == 1 && req.sampling.logit_bias.at(5) == -1.5,
              "logit_bias carried");
    const ninfer::RequestOptions options = test_request_options(req, default_server());
    failures += check(options.execution.sampling.temperature == 0.7F,
                      "temperature reaches Engine overrides");
    failures += check(options.execution.sampling.top_p == 0.9F, "top_p reaches Engine overrides");
    failures += check(options.execution.sampling.seed == 123u, "seed reaches Engine overrides");
    failures +=
        check(!options.execution.sampling.top_k && !options.execution.sampling.presence_penalty,
              "omitted request fields unexpectedly replaced model defaults");
    return failures;
}

int test_response_serialization() {
    int failures = 0;
    const CompletionUsage usage{10, 3};
    const Json j = Json::parse(
        make_chat_completion_response("id-1", "m", 111, "hello world", "", "stop", usage));
    failures += check(j.at("object") == "chat.completion", "response object");
    failures += check(j.at("id") == "id-1", "response id");
    failures +=
        check(j.at("choices").at(0).at("message").at("role") == "assistant", "assistant role");
    failures += check(j.at("choices").at(0).at("message").at("content") == "hello world",
                      "response content");
    // Empty reasoning must not emit the reasoning_content key at all.
    failures += check(!j.at("choices").at(0).at("message").contains("reasoning_content"),
                      "no reasoning_content when reasoning empty");
    failures +=
        check(j.at("choices").at(0).at("finish_reason") == "stop", "response finish_reason");
    failures += check(j.at("usage").at("prompt_tokens") == 10, "usage prompt_tokens");
    failures += check(j.at("usage").at("completion_tokens") == 3, "usage completion_tokens");
    failures += check(j.at("usage").at("total_tokens") == 13, "usage total_tokens");
    failures += check(!j.at("usage").contains("prompt_tokens_details"),
                      "usage without timings has no prompt_tokens_details");
    failures += check(!j.contains("timings"), "top-level timings field present");

    CompletionTimings timings   = make_completion_timings(10, 3, 0.25, 1.0);
    timings.kv_ram_save_ms      = 8.0;
    timings.kv_ram_load_ms      = 14.0;
    timings.prefix_reuse_source = ninfer::PrefixReuseSource::HostRam;
    timings.prompt_per_second   = 12.34567;
    timings.ttft_ms             = 358.024679;
    const Json jt = Json::parse(make_chat_completion_response("id-1", "m", 111, "hello world", "",
                                                              "stop", usage, &timings));
    const Json& usage_t    = jt.at("usage");
    const Json& ptd        = usage_t.at("prompt_tokens_details");
    const Json& ninfer_ptd = ptd.at("ninfer");
    failures += check(usage_t.contains("prompt_tokens_details"),
                      "usage does not nest prompt_tokens_details");
    failures += check(!usage_t.contains("prompt_ms"), "usage duplicates stats at top level");
    failures += check(!usage_t.contains("prompt_eval_count"), "usage still emits Ollama aliases");
    failures +=
        check(!usage_t.contains("reuse_source"), "usage duplicates reuse_source at top level");
    failures += check(!jt.contains("timings"), "top-level timings still present");
    failures += check(ptd.at("cached_tokens") == 0, "ptd cached_tokens zero on cache miss");
    failures += check(ninfer_ptd.at("ttft_ms") == 358.025, "ttft_ms rounded to three decimals");
    failures += check(ninfer_ptd.at("reuse_source") == "host_ram", "reuse_source host_ram");
    timings.prefix_reuse_source = ninfer::PrefixReuseSource::HostDisk;
    const Json disk_source      = Json::parse(make_chat_completion_response(
        "id-1d", "m", 111, "hello world", "", "stop", usage, &timings));
    failures +=
        check(disk_source.at("usage").at("prompt_tokens_details").at("ninfer").at("reuse_source") ==
                  "host_disk",
              "reuse_source host_disk");
    timings.prefix_reuse_source = ninfer::PrefixReuseSource::HostRam;
    failures += check(ninfer_ptd.at("prefix_reuse_path") == "full_reset",
                      "prefix_reuse_path defaults to full_reset");
    failures += check(ninfer_ptd.at("prefill").at("ms") == 250.0, "prefill ms");
    failures +=
        check(ninfer_ptd.at("prefill").at("tokens") == 10, "prefill tokens is the computed suffix");
    failures += check(ninfer_ptd.at("prefill").at("tok_s") == 12.346,
                      "prefill rates are not rounded to three decimals");
    failures += check(ninfer_ptd.at("decode").at("ms") == 1000.0, "decode ms");
    failures += check(ninfer_ptd.at("decode").at("tokens") == 2,
                      "decode tokens exclude the prefill-sampled first token");
    // First completion token is attributed to prefill, so 3 completions = 2 decode tokens
    // over 1.0s.
    failures += check(ninfer_ptd.at("decode").at("tok_s") == 2.0, "decode tok_s");
    const Json& kv_ram = ninfer_ptd.at("kv_ram");
    failures += check(!kv_ram.contains("used_bytes") && !kv_ram.contains("entry_count") &&
                          !kv_ram.contains("lifetime"),
                      "kv_ram still publishes process occupancy");
    failures += check(kv_ram.at("save_ms") == 8.0, "kv_ram per-request save_ms");
    failures += check(kv_ram.at("load_ms") == 14.0, "kv_ram per-request load_ms");
    timings.kv_disk_save_ms = 5.0;
    timings.kv_disk_load_ms = 9.0;
    timings.kv_disk_h2d_ms  = 12.0;
    const Json disk_usage   = Json::parse(make_chat_completion_response(
        "id-1k", "m", 111, "hello world", "", "stop", usage, &timings));
    const Json& kv_disk =
        disk_usage.at("usage").at("prompt_tokens_details").at("ninfer").at("kv_disk");
    failures += check(!kv_disk.contains("used_bytes") && !kv_disk.contains("lifetime"),
                      "kv_disk still publishes process occupancy");
    failures += check(kv_disk.at("load_ms") == 9.0, "kv_disk per-request load_ms");
    failures += check(kv_disk.at("h2d_ms") == 12.0, "kv_disk per-request h2d_ms");
    timings.kv_disk_h2d_ms = 0.0;
    const Json disk_zero   = Json::parse(make_chat_completion_response(
        "id-1kz", "m", 111, "hello world", "", "stop", usage, &timings));
    failures += check(
        disk_zero.at("usage").at("prompt_tokens_details").at("ninfer").at("kv_disk").at("h2d_ms") ==
            0.0,
        "kv_disk emits zero h2d_ms by default");
    failures +=
        check(!kv_disk.contains("lifetime"), "kv_disk lifetime restores remain on the request");

    // completion_tokens_details carries only OpenAI-standard keys.
    const Json& ctd = usage_t.at("completion_tokens_details");
    failures += check(ctd.at("reasoning_tokens") == 0, "ctd reasoning_tokens zero");
    failures += check(!ctd.contains("accepted_prediction_tokens"),
                      "ctd emits prediction tokens without speculation");

    CompletionTimings zero_timings = make_completion_timings(10, 3, 0.25, 1.0);
    const Json jz = Json::parse(make_chat_completion_response("id-1", "m", 111, "hello world", "",
                                                              "stop", usage, &zero_timings));
    failures += check(!jz.at("usage").at("prompt_tokens_details").at("ninfer").contains("kv_ram"),
                      "usage emits the KV RAM block when the tier is off");
    failures +=
        check(jz.at("usage").at("prompt_tokens_details").at("ninfer").at("reuse_source") == "none",
              "reuse_source omitted on cache miss");
    failures += check(!jz.at("usage").contains("reuse_source"),
                      "usage duplicates reuse_source at top level");

    zero_timings.prefix_reuse_source = ninfer::PrefixReuseSource::VramResident;
    zero_timings.prefix_reuse_path   = ninfer::PrefixReusePath::RestoreTurnCheckpoint;
    zero_timings.prompt_reused_n     = 4;
    const Json jturn = Json::parse(make_chat_completion_response("id-1", "m", 111, "hello world",
                                                                 "", "stop", usage, &zero_timings));
    failures += check(jturn.at("usage").at("prompt_tokens_details").at("cached_tokens") == 4,
                      "turn restore still reports cached_tokens");
    failures += check(jturn.at("usage")
                              .at("prompt_tokens_details")
                              .at("ninfer")
                              .at("context_checkpoint")
                              .at("restored_tokens") == 0,
                      "turn restore must not copy cached_tokens into restored_tokens");

    zero_timings.prefix_reuse_path = ninfer::PrefixReusePath::RestoreContextCheckpoint;
    zero_timings.prompt_reused_n   = 0;
    const Json jv = Json::parse(make_chat_completion_response("id-1", "m", 111, "hello world", "",
                                                              "stop", usage, &zero_timings));
    failures += check(jv.at("usage").at("prompt_tokens_details").at("ninfer").at("reuse_source") ==
                          "vram_resident",
                      "reuse_source vram_resident");
    failures +=
        check(jv.at("usage").at("prompt_tokens_details").at("ninfer").at("prefix_reuse_path") ==
                  "restore_context_checkpoint",
              "prefix_reuse_path restore_context_checkpoint");
    zero_timings.prefix_reuse_path = ninfer::PrefixReusePath::RestoreTurnRollback;
    const Json jrollback           = Json::parse(make_chat_completion_response(
        "id-1", "m", 111, "hello world", "", "stop", usage, &zero_timings));
    failures += check(
        jrollback.at("usage").at("prompt_tokens_details").at("ninfer").at("prefix_reuse_path") ==
            "restore_turn_rollback",
        "prefix_reuse_path restore_turn_rollback");
    zero_timings.prefix_reuse_path = ninfer::PrefixReusePath::RestoreContextCheckpoint;
    failures += check(jv.at("usage")
                              .at("prompt_tokens_details")
                              .at("ninfer")
                              .at("context_checkpoint")
                              .at("restored_tokens") == 0,
                      "context_checkpoint restored_tokens without cached_tokens");
    zero_timings.prompt_reused_n                    = 36864;
    zero_timings.restored_context_checkpoint_tokens = 36864;
    zero_timings.captured_context_checkpoint_tokens = 0;
    const Json jspan = Json::parse(make_chat_completion_response("id-1", "m", 111, "hello world",
                                                                 "", "stop", usage, &zero_timings));
    failures += check(jspan.at("usage").at("prompt_tokens_details").at("cached_tokens") == 36864,
                      "cached_tokens remains the full reused prefix");
    failures += check(jspan.at("usage")
                              .at("prompt_tokens_details")
                              .at("ninfer")
                              .at("context_checkpoint")
                              .at("restored_tokens") == 36864,
                      "restored_tokens is the restored head frontier");
    failures += check(jspan.at("usage")
                              .at("prompt_tokens_details")
                              .at("ninfer")
                              .at("context_checkpoint")
                              .at("captured_tokens") == 0,
                      "restore-only request reports captured_tokens 0");
    failures +=
        check(jspan.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>() ==
                  jspan.at("usage")
                      .at("prompt_tokens_details")
                      .at("ninfer")
                      .at("context_checkpoint")
                      .at("restored_tokens")
                      .get<int>(),
              "restored_tokens matches cached_tokens on a staged restore");
    zero_timings.prompt_reused_n                    = 0;
    zero_timings.restored_context_checkpoint_tokens = 0;
    zero_timings.captured_context_checkpoint_tokens = 24576;
    const Json jmade = Json::parse(make_chat_completion_response("id-1", "m", 111, "hello world",
                                                                 "", "stop", usage, &zero_timings));
    failures += check(jmade.at("usage").at("prompt_tokens_details").at("cached_tokens") == 0,
                      "freeze-only cached_tokens stays 0");
    failures += check(jmade.at("usage")
                              .at("prompt_tokens_details")
                              .at("ninfer")
                              .at("context_checkpoint")
                              .at("captured_tokens") == 24576,
                      "captured_tokens is this request's freeze frontier");
    failures += check(jmade.at("usage")
                              .at("prompt_tokens_details")
                              .at("ninfer")
                              .at("context_checkpoint")
                              .at("restored_tokens") == 0,
                      "freeze-only restored_tokens stays 0");
    zero_timings.prompt_reused_n                    = 36864;
    zero_timings.restored_context_checkpoint_tokens = 36864;
    zero_timings.captured_context_checkpoint_tokens = 102400;
    const Json jboth = Json::parse(make_chat_completion_response("id-1", "m", 111, "hello world",
                                                                 "", "stop", usage, &zero_timings));
    failures += check(jboth.at("usage").at("prompt_tokens_details").at("cached_tokens") == 36864,
                      "combined cached_tokens stays the full reused prefix");
    failures += check(jboth.at("usage")
                              .at("prompt_tokens_details")
                              .at("ninfer")
                              .at("context_checkpoint")
                              .at("restored_tokens") == 36864,
                      "combined restored_tokens is the restore frontier");
    failures += check(jboth.at("usage")
                              .at("prompt_tokens_details")
                              .at("ninfer")
                              .at("context_checkpoint")
                              .at("captured_tokens") == 102400,
                      "combined captured_tokens is the freeze frontier");

    // Prefill rates cover the non-reused suffix only: a 6-token cached prefix must not
    // inflate prefill tok_s (4 computed tokens over 0.25s = 16, not 40).
    CompletionTimings reused_timings = make_completion_timings(10, 3, 0.25, 1.0, 0, 0, 0.0, 0.0, 6);
    failures += check(reused_timings.prompt_reused_n == 6, "prompt_reused_n recorded");
    failures +=
        check(reused_timings.prompt_per_second == 16.0, "prompt_per_second uses computed tokens");
    failures += check(reused_timings.prompt_per_token_ms == 62.5, "prompt_per_token_ms");
    failures += check(reused_timings.predicted_n == 2, "predicted_n is decode eval tokens");
    const Json jre = Json::parse(make_chat_completion_response("id-1", "m", 111, "hello world", "",
                                                               "stop", usage, &reused_timings));
    failures += check(jre.at("usage").at("prompt_tokens_details").at("cached_tokens") == 6,
                      "cached_tokens serialized");
    failures += check(
        jre.at("usage").at("prompt_tokens_details").at("ninfer").at("prefill").at("tokens") == 4,
        "serialized prefill tokens reflects computed suffix");
    failures += check(
        jre.at("usage").at("prompt_tokens_details").at("ninfer").at("prefill").at("tok_s") == 16.0,
        "serialized prefill tok_s reflects computed suffix");

    failures += check(decode_eval_tokens(0) == 0 && decode_eval_tokens(1) == 0 &&
                          decode_eval_tokens(2) == 1,
                      "decode_eval_tokens is max(0, n-1)");
    ninfer::GenerationRecoveryStats recovery{.outcome  = ninfer::RecoveryOutcome::ToolFreeAnswer,
                                             .cause    = "tool_loop_escalation",
                                             .period   = 2,
                                             .count    = 6,
                                             .attempts = 1,
                                             .discarded_tool_calls = 1,
                                             .prefill_samples      = 1,
                                             .prefill_tokens       = 7,
                                             .prepare_seconds      = 0.1,
                                             .prefill_seconds      = 0.2};
    recovery.tool_free_retry = true;
    auto recovered           = make_completion_timings(10, 8, 0.25, 1.0, 0, 0, 0, 0, 0, recovery);
    const auto recovered_response = Json::parse(make_chat_completion_response(
        "recovered", "m", 111, "done", "", "stop", CompletionUsage{10, 8}, &recovered));
    const auto& recovery_details =
        recovered_response.at("usage").at("prompt_tokens_details").at("ninfer");
    failures += check(recovered.predicted_n == 6 && recovery_details.at("decode").at("tokens") == 6,
                      "recovery prefill samples were counted as decode tokens");
    const auto usage_chunk =
        parse_sse(make_chat_chunk_usage("id", "m", 1, CompletionUsage{10, 8}, &recovered));
    const auto& terminal = recovery_details.at("recovery");
    failures +=
        check(terminal.at("outcome") == "tool_free_answer" &&
                  terminal.at("cause") == "tool_loop_escalation" && terminal.at("period") == 2 &&
                  terminal.at("count") == 6 && terminal.at("attempts") == 1 &&
                  usage_chunk.at("usage").at("prompt_tokens_details").at("ninfer").at("recovery") ==
                      terminal,
              "Chat terminal stream and response disagree on tool-free recovery");
    failures += check(recovered_response.at("usage").at("completion_tokens") == 8 &&
                          recovery_details.at("recovery").at("prefill_tokens") == 7 &&
                          recovery_details.at("recovery").at("prefill_ms") == 200.0 &&
                          recovery_details.at("recovery").at("tool_free_retry") == true &&
                          recovered_response.at("choices").at(0).at("finish_reason") == "stop",
                      "recovery work was hidden or changed the completion ledger");
    const ninfer::GenerationRecoveryStats forced{.outcome = ninfer::RecoveryOutcome::ForcedToolCall,
                                                 .cause   = "repeated_content",
                                                 .forced_tool_call = true};
    const auto forced_timings = make_completion_timings(10, 300, 0.25, 1.0, 0, 0, 0, 0, 0, forced);
    const auto forced_usage =
        parse_sse(make_chat_chunk_usage("id", "m", 1, CompletionUsage{10, 300}, &forced_timings))
            .at("usage");
    const auto& forced_recovery =
        forced_usage.at("prompt_tokens_details").at("ninfer").at("recovery");
    failures += check(forced_recovery.at("outcome") == "forced_tool_call" &&
                          forced_recovery.at("forced_tool_call") == true &&
                          forced_recovery.at("cause") == "repeated_content" &&
                          forced_recovery.at("attempts") == 0 &&
                          forced_usage.at("completion_tokens") == 300,
                      "forcing tool framing is visible in final usage without charging a retry");
    const ninfer::GenerationRecoveryStats cut{
        .discarded_output_tokens = 130, .reasoning_loop_cuts = 2, .tool_loop_redraws = 1};
    const auto cut_recovery = recovery_outcome_json(cut);
    failures +=
        check(cut_recovery.size() == 2 && cut_recovery.at("discarded_output_tokens") == 130 &&
                  cut_recovery.at("loops").at("reasoning_cuts") == 2 &&
                  cut_recovery.at("loops").at("reasoning_closes") == 0 &&
                  cut_recovery.at("loops").at("tool_redraws") == 1,
              "cut loops are visible in usage without claiming a retry");
    recovery.outcome                    = ninfer::RecoveryOutcome::Retried;
    recovery.cause                      = "repeated_reasoning";
    recovery.period                     = 0;
    recovery.count                      = 0;
    recovery.tool_free_retry            = false;
    recovery.discarded_tool_calls       = 0;
    recovery.discarded_reasoning_tokens = 5;
    recovery.discarded_output_tokens    = 5;
    recovered = make_completion_timings(10, 8, 0.25, 1.0, 0, 0, 0, 0, 0, recovery);
    const auto reasoning_recovered = Json::parse(make_chat_completion_response(
        "reasoning-recovered", "m", 111, "done", "visible earlier reasoning", "stop",
        CompletionUsage{10, 8}, &recovered));
    failures += check(recovery_outcome_json(recovery).at("discarded_output_tokens") == 5 &&
                          reasoning_recovered.at("usage").at("prompt_tokens") == 10 &&
                          reasoning_recovered.at("usage").at("completion_tokens") == 8 &&
                          reasoning_recovered.at("usage")
                                  .at("prompt_tokens_details")
                                  .at("ninfer")
                                  .at("recovery")
                                  .at("discarded_reasoning_tokens") == 5,
                      "reasoning-only recovery lost accounting without a discarded tool");
    recovery.discarded_reasoning_tokens = 0;
    recovery.framing_repairs            = 1;
    recovery.discarded_content_tokens   = 570;
    recovered = make_completion_timings(10, 800, 0.25, 1.0, 0, 0, 0, 0, 0, recovery);
    const auto replay_recovered =
        Json::parse(make_chat_completion_response("replay-recovered", "m", 111, "answer", "thought",
                                                  "stop", CompletionUsage{10, 800}, &recovered));
    const auto& replay_usage = replay_recovered.at("usage");
    const auto& replay_stats = replay_usage.at("prompt_tokens_details").at("ninfer").at("recovery");
    failures += check(replay_usage.at("completion_tokens") == 800 &&
                          replay_stats.at("discarded_content_tokens") == 570 &&
                          replay_stats.at("framing_repairs") == 1,
                      "withheld replay lost accounting or changed completion usage");
    failures += check(prefill_eval_tokens(10, 6) == 4 && prefill_eval_tokens(4, 6) == 0,
                      "prefill_eval_tokens clamps reused to the prompt");
    CompletionTimings one_token = make_completion_timings(10, 1, 0.25, 1.0);
    failures += check(one_token.predicted_n == 0 && one_token.predicted_per_second == 0.0,
                      "one completion token is entirely prefill; decode tok_s is 0");
    CompletionTimings two_tokens = make_completion_timings(10, 2, 0.25, 0.5);
    failures += check(two_tokens.predicted_n == 1 && two_tokens.predicted_per_second == 2.0,
                      "two completions: one decode token over 0.5s");

    // Speculation + reasoning populate the OpenAI-standard completion details.
    CompletionTimings spec_timings = make_completion_timings(10, 3, 0.25, 1.0, 8, 5);
    spec_timings.reasoning_tokens  = 2;
    const Json jsp = Json::parse(make_chat_completion_response("id-1", "m", 111, "hello world", "",
                                                               "stop", usage, &spec_timings));
    const Json& ctd_sp = jsp.at("usage").at("completion_tokens_details");
    failures += check(ctd_sp.at("reasoning_tokens") == 2, "ctd reasoning_tokens carried");
    failures += check(ctd_sp.at("accepted_prediction_tokens") == 5, "ctd accepted prediction");
    failures += check(ctd_sp.at("rejected_prediction_tokens") == 3, "ctd rejected prediction");

    // Non-empty reasoning is attached as message.reasoning_content, content stays answer-only.
    const Json jr = Json::parse(make_chat_completion_response("id-2", "m", 111, "the answer",
                                                              "let me think", "stop", usage));
    failures += check(jr.at("choices").at(0).at("message").at("content") == "the answer",
                      "reasoning response content is answer only");
    failures +=
        check(jr.at("choices").at(0).at("message").at("reasoning_content") == "let me think",
              "reasoning_content carried");
    return failures;
}

int test_tool_response_serialization() {
    int failures = 0;
    const CompletionUsage usage{12, 6};
    const std::vector<ToolCall> calls = {
        ToolCall{"call_abc", "get_weather", R"({"city":"Paris"})"}};
    const Json j = Json::parse(
        make_chat_completion_tool_response("id-tool", "m", 222, "", "need weather", calls, usage));

    failures += check(j.at("object") == "chat.completion", "tool response object");
    const Json& choice = j.at("choices").at(0);
    failures += check(choice.at("finish_reason") == "tool_calls", "tool finish reason");
    const Json& message = choice.at("message");
    failures += check(message.at("role") == "assistant", "tool message role");
    failures += check(message.at("content").is_null(), "empty tool content is null");
    failures += check(message.at("reasoning_content") == "need weather", "tool reasoning carried");
    const Json& call = message.at("tool_calls").at(0);
    failures += check(call.at("id") == "call_abc", "tool call id");
    failures += check(call.at("type") == "function", "tool call type");
    failures += check(call.at("function").at("name") == "get_weather", "tool function name");
    failures += check(call.at("function").at("arguments") == R"({"city":"Paris"})",
                      "tool function arguments");
    failures += check(j.at("usage").at("total_tokens") == 18, "tool usage total");

    const Json with_content = Json::parse(make_chat_completion_tool_response(
        "id-tool-2", "m", 223, "Calling weather.", "", calls, usage));
    failures +=
        check(with_content.at("choices").at(0).at("message").at("content") == "Calling weather.",
              "tool content prefix carried");
    return failures;
}

// Two scored tokens: "Hi" with two alternatives, and the first two bytes of a four-byte UTF-8
// sequence, which is not valid text on its own.
std::vector<TokenLogprobEntry> sample_logprobs() {
    return {
        TokenLogprobEntry{.bytes   = "Hi",
                          .logprob = -0.25,
                          .top     = {TokenLogprobAlternative{.bytes = "Hi", .logprob = -0.25},
                                      TokenLogprobAlternative{.bytes = "Hey", .logprob = -1.5}}},
        TokenLogprobEntry{.bytes = "\xF0\x9F", .logprob = -2.0, .top = {}},
    };
}

int check_logprob_entries(const Json& content, const std::string& what) {
    int failures = 0;
    failures += check(content.is_array() && content.size() == 2, what + ": one entry per token");
    if (failures != 0) { return failures; }
    const Json& first = content.at(0);
    failures += check(first.at("token") == "Hi" && first.at("logprob") == -0.25 &&
                          first.at("bytes") == Json::array({72, 105}),
                      what + ": token, logprob, and bytes");
    failures += check(first.at("top_logprobs").size() == 2 &&
                          first.at("top_logprobs").at(1).at("token") == "Hey" &&
                          first.at("top_logprobs").at(1).at("logprob") == -1.5 &&
                          first.at("top_logprobs").at(1).at("bytes") == Json::array({72, 101, 121}),
                      what + ": ranked alternatives");
    const Json& partial = content.at(1);
    failures += check(partial.at("token") == "\xEF\xBF\xBD" &&
                          partial.at("bytes") == Json::array({240, 159}) &&
                          partial.at("top_logprobs").empty(),
                      what + ": partial UTF-8 token keeps exact bytes and a valid token string");
    return failures;
}

int test_logprobs() {
    int failures          = 0;
    const Json messages   = Json::array({Json{{"role", "user"}, {"content", "hi"}}});
    const auto parse_with = [&](const Json& extra) {
        Json body = {{"model", "m"}, {"messages", messages}};
        body.update(extra);
        return parse_chat_completion_request(body, default_limits());
    };
    failures +=
        check(!parse_with(Json::object()).top_logprobs.has_value(), "logprobs are off by default");
    failures += check(!parse_with(Json{{"logprobs", false}}).top_logprobs.has_value(),
                      "logprobs=false reports nothing");
    failures += check(parse_with(Json{{"logprobs", true}}).top_logprobs == 0,
                      "logprobs=true without top_logprobs reports no alternatives");
    const GenerationRequest five = parse_with(Json{{"logprobs", true}, {"top_logprobs", 5}});
    failures += check(five.top_logprobs == 5, "top_logprobs carried");
    const auto output = test_request_options(five, default_server()).output;
    failures += check(output.top_logprobs == 5U &&
                          output.logprob_channels == ninfer::LogprobChannels::ContentAndReasoning,
                      "top_logprobs reaches Engine output options");
    failures += check(
        !test_request_options(parse_with(Json::object()), default_server()).output.top_logprobs,
        "no logprobs requested from the Engine by default");
    failures += check(parse_with(Json{{"logprobs", true}, {"top_logprobs", 20}}).top_logprobs == 20,
                      "top_logprobs maximum accepted");
    failures += check(throws_api([&] { (void)parse_with(Json{{"top_logprobs", 3}}); }),
                      "top_logprobs requires logprobs");
    failures +=
        check(throws_api([&] { (void)parse_with(Json{{"logprobs", true}, {"top_logprobs", 21}}); }),
              "top_logprobs above 20 rejected");
    failures +=
        check(throws_api([&] { (void)parse_with(Json{{"logprobs", true}, {"top_logprobs", -1}}); }),
              "negative top_logprobs rejected");
    failures += check(throws_api([&] { (void)parse_with(Json{{"logprobs", "yes"}}); }),
                      "non-boolean logprobs rejected");

    const std::vector<TokenLogprobEntry> entries = sample_logprobs();
    const CompletionUsage usage{3, 2};
    const Json plain =
        Json::parse(make_chat_completion_response("id", "m", 1, "Yes", "Hi", "stop", usage));
    failures += check(!plain.at("choices").at(0).contains("logprobs"),
                      "no logprobs object unless requested, even with reasoning text");
    const std::array answer{TokenLogprobEntry{.bytes = "Yes", .logprob = -0.125, .top = {}}};
    const Json reported = Json::parse(make_chat_completion_response(
        "id", "m", 1, "Yes", "Hi", "stop", usage, nullptr, ChatLogprobs{answer, entries}));
    const Json& scored  = reported.at("choices").at(0).at("logprobs");
    failures += check(scored.at("refusal").is_null(), "logprobs.refusal is null");
    failures +=
        check(scored.at("content").size() == 1 && scored.at("content").at(0).at("token") == "Yes",
              "chat response keeps answer tokens separate from reasoning");
    failures += check_logprob_entries(scored.at("reasoning_content"), "chat response reasoning");

    const Json tool         = Json::parse(make_chat_completion_tool_response(
        "id", "m", 1, "", "Hi", {ToolCall{"call_1", "weather", "{}"}}, usage, nullptr,
        ChatLogprobs{{}, entries}));
    const Json& tool_scored = tool.at("choices").at(0).at("logprobs");
    failures += check(tool_scored.at("content") == Json::array(),
                      "tool-call response without content tokens reports an empty list");
    failures +=
        check_logprob_entries(tool_scored.at("reasoning_content"), "tool response reasoning");

    const Json chunk =
        parse_sse(make_chat_chunk_content("id", "m", 1, "Hi", true, std::span(entries)));
    failures += check(chunk.at("choices").at(0).at("delta").at("content") == "Hi" &&
                          chunk.at("choices").at(0).at("finish_reason").is_null() &&
                          chunk.at("usage").is_null(),
                      "logprobs chunk keeps the content chunk shape");
    failures +=
        check_logprob_entries(chunk.at("choices").at(0).at("logprobs").at("content"), "chat chunk");
    const Json held =
        parse_sse(make_chat_chunk_content("id", "m", 1, "", false, std::span(entries).first(1)));
    failures +=
        check(held.at("choices").at(0).at("delta").at("content").get<std::string>().empty() &&
                  held.at("choices").at(0).at("logprobs").at("content").size() == 1,
              "a chunk may carry committed tokens before their text is released");

    const Json reasoning_chunk =
        parse_sse(make_chat_chunk_reasoning("id", "m", 1, "Hi", true, std::span(entries)));
    const Json& reasoning_choice = reasoning_chunk.at("choices").at(0);
    failures += check(reasoning_choice.at("delta") == Json{{"reasoning_content", "Hi"}} &&
                          reasoning_choice.at("finish_reason").is_null() &&
                          reasoning_chunk.at("usage").is_null() &&
                          reasoning_choice.at("logprobs").at("content").is_null(),
                      "scored reasoning chunk has no answer delta or answer tokens");
    failures += check_logprob_entries(reasoning_choice.at("logprobs").at("reasoning_content"),
                                      "chat reasoning chunk");
    const Json reasoning_held =
        parse_sse(make_chat_chunk_reasoning("id", "m", 1, "", false, std::span(entries).last(1)));
    const Json& held_choice = reasoning_held.at("choices").at(0);
    const Json& held_scores = held_choice.at("logprobs").at("reasoning_content");
    failures += check(held_choice.at("delta").at("reasoning_content").get<std::string>().empty() &&
                          held_scores.size() == 1 && held_scores.at(0).at("logprob") == -2.0,
                      "reasoning chunk reports committed tokens even without released text");
    const Json released = parse_sse(
        make_chat_chunk_reasoning("id", "m", 1, "Hi", false, std::span<const TokenLogprobEntry>{}));
    failures +=
        check(released.at("choices").at(0).at("logprobs").at("reasoning_content") == Json::array(),
              "reasoning text released later carries an empty token list");
    return failures;
}

int test_chunk_serialization() {
    int failures    = 0;
    const Json role = parse_sse(make_chat_chunk_role("id", "m", 1, false));
    failures += check(role.at("object") == "chat.completion.chunk", "chunk object");
    failures += check(role.at("choices").at(0).at("delta").at("role") == "assistant", "role delta");
    failures += check(!role.contains("usage"), "no usage key when include_usage=false");

    const Json content = parse_sse(make_chat_chunk_content("id", "m", 1, "tok", false));
    failures +=
        check(content.at("choices").at(0).at("delta").at("content") == "tok", "content delta");

    // Reasoning deltas carry reasoning_content (not content) so clients render them
    // as a separate thinking channel.
    const Json reasoning = parse_sse(make_chat_chunk_reasoning("id", "m", 1, "why", false));
    failures += check(reasoning.at("choices").at(0).at("delta").at("reasoning_content") == "why",
                      "reasoning delta");
    failures += check(!reasoning.at("choices").at(0).at("delta").contains("content"),
                      "reasoning delta has no content key");
    failures += check(!reasoning.at("choices").at(0).contains("logprobs"),
                      "reasoning chunk omits logprobs unless requested");

    // When usage reporting is on, content-bearing chunks carry usage: null.
    const Json role_usage = parse_sse(make_chat_chunk_role("id", "m", 1, true));
    failures += check(role_usage.contains("usage") && role_usage.at("usage").is_null(),
                      "role usage null when include_usage=true");
    const Json content_usage = parse_sse(make_chat_chunk_content("id", "m", 1, "x", true));
    failures += check(content_usage.contains("usage") && content_usage.at("usage").is_null(),
                      "content usage null when include_usage=true");

    // Final chunk carries finish_reason with an empty delta and no usage stats.
    const Json final_chunk = parse_sse(make_chat_chunk_final("id", "m", 1, "length", true));
    failures += check(final_chunk.at("choices").at(0).at("finish_reason") == "length",
                      "final finish_reason");
    failures += check(final_chunk.at("choices").at(0).at("delta").empty(), "final delta empty");
    failures += check(final_chunk.contains("usage") && final_chunk.at("usage").is_null(),
                      "final usage null (stats live on dedicated chunk)");

    const Json final_no_usage = parse_sse(make_chat_chunk_final("id", "m", 1, "stop", false));
    failures += check(!final_no_usage.contains("usage"), "no usage key when include_usage=false");

    // Dedicated usage chunk: empty choices, populated usage.
    const CompletionUsage usage{2, 5};
    const Json usage_chunk = parse_sse(make_chat_chunk_usage("id", "m", 1, usage));
    failures += check(usage_chunk.at("choices").is_array() && usage_chunk.at("choices").empty(),
                      "usage chunk has empty choices");
    failures +=
        check(usage_chunk.at("usage").at("prompt_tokens") == 2, "usage chunk prompt_tokens");
    failures += check(usage_chunk.at("usage").at("total_tokens") == 7, "usage chunk total");

    CompletionTimings ram_timings   = make_completion_timings(2, 5, 0.25, 1.0);
    ram_timings.kv_ram_save_ms      = 8.0;
    ram_timings.kv_ram_load_ms      = 14.0;
    ram_timings.prefix_reuse_source = ninfer::PrefixReuseSource::VramResident;
    const Json ram_chunk   = parse_sse(make_chat_chunk_usage("id", "m", 1, usage, &ram_timings));
    const Json& ram_ninfer = ram_chunk.at("usage").at("prompt_tokens_details").at("ninfer");
    failures += check(ram_chunk.at("usage").contains("prompt_tokens_details"),
                      "usage chunk does not nest prompt_tokens_details");
    failures += check(!ram_chunk.at("usage").contains("kv_ram_used_bytes"),
                      "usage chunk duplicates kv stats at top level");
    failures +=
        check(!ram_ninfer.at("kv_ram").contains("used_bytes"), "usage chunk kv_ram used_bytes");
    failures += check(ram_ninfer.at("kv_ram").at("load_ms") == 14.0, "usage chunk kv_ram load_ms");
    failures += check(ram_ninfer.at("reuse_source") == "vram_resident", "usage chunk reuse_source");

    CompletionTimings ckpt_timings   = make_completion_timings(2, 5, 0.25, 1.0);
    ckpt_timings.prefix_reuse_source = ninfer::PrefixReuseSource::HostRam;
    ckpt_timings.prefix_reuse_path   = ninfer::PrefixReusePath::RestoreContextCheckpoint;
    ckpt_timings.prompt_reused_n     = 36864;
    ckpt_timings.restored_context_checkpoint_tokens = 36864;
    ckpt_timings.captured_context_checkpoint_tokens = 102400;
    const Json ckpt_chunk   = parse_sse(make_chat_chunk_usage("id", "m", 1, usage, &ckpt_timings));
    const Json& ckpt_ninfer = ckpt_chunk.at("usage").at("prompt_tokens_details").at("ninfer");
    failures +=
        check(ckpt_chunk.at("usage").at("prompt_tokens_details").at("cached_tokens") == 36864,
              "stream usage chunk cached_tokens is the full reused prefix");
    failures += check(ckpt_ninfer.at("prefix_reuse_path") == "restore_context_checkpoint",
                      "stream usage chunk prefix_reuse_path");
    failures += check(ckpt_ninfer.at("context_checkpoint").at("restored_tokens") == 36864,
                      "stream usage chunk restored_tokens is the restored head frontier");
    failures += check(ckpt_ninfer.at("context_checkpoint").at("captured_tokens") == 102400,
                      "stream usage chunk captured_tokens is the freeze frontier");
    failures +=
        check(ckpt_chunk.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>() ==
                  ckpt_ninfer.at("context_checkpoint").at("restored_tokens").get<int>(),
              "stream usage chunk restored_tokens matches cached_tokens");
    const Json finish_ckpt =
        parse_sse(make_chat_chunk_final("id", "m", 1, "stop", true, &ckpt_timings, &usage));
    failures += check(finish_ckpt.at("usage")
                              .at("prompt_tokens_details")
                              .at("ninfer")
                              .at("context_checkpoint")
                              .at("restored_tokens") == 36864,
                      "finish-with-usage chunk restored_tokens");
    failures += check(finish_ckpt.at("usage")
                              .at("prompt_tokens_details")
                              .at("ninfer")
                              .at("context_checkpoint")
                              .at("captured_tokens") == 102400,
                      "finish-with-usage chunk captured_tokens");

    failures += check(sse_done() == "data: [DONE]\n\n", "done sentinel");
    return failures;
}

int test_tool_chunk_serialization() {
    int failures                      = 0;
    const std::vector<ToolCall> calls = {
        ToolCall{"call_abc", "get_weather", R"({"city":"Paris"})"}};
    const Json chunk = parse_sse(make_chat_chunk_tool_calls("id", "m", 1, calls, true));
    failures += check(chunk.at("object") == "chat.completion.chunk", "tool chunk object");
    const Json& delta = chunk.at("choices").at(0).at("delta");
    const Json& call  = delta.at("tool_calls").at(0);
    failures += check(call.at("index") == 0, "tool chunk index");
    failures += check(call.at("id") == "call_abc", "tool chunk id");
    failures += check(call.at("type") == "function", "tool chunk type");
    failures += check(call.at("function").at("name") == "get_weather", "tool chunk name");
    failures +=
        check(call.at("function").at("arguments") == R"({"city":"Paris"})", "tool chunk arguments");
    failures +=
        check(chunk.contains("usage") && chunk.at("usage").is_null(), "tool chunk usage null");

    const Json final_chunk = parse_sse(make_chat_chunk_final("id", "m", 1, "tool_calls", true));
    failures += check(final_chunk.at("choices").at(0).at("finish_reason") == "tool_calls",
                      "tool final finish reason");
    return failures;
}

int test_models_and_error() {
    int failures    = 0;
    const Json list = Json::parse(make_models_list("qwen3.8-27b", 1));
    failures += check(list.at("object") == "list", "models list object");
    failures += check(list.at("data").at(0).at("id") == "qwen3.8-27b", "models list id");
    failures += check(list.at("data").at(0).at("object") == "model", "models list entry object");
    failures += check(list.at("data").at(0).at("owned_by") == "ninfer", "models list owner");

    const Json one = Json::parse(make_model_object("qwen3.8-27b", 1));
    failures += check(one.at("id") == "qwen3.8-27b" && one.at("object") == "model", "model object");
    failures += check(one.at("owned_by") == "ninfer", "model owner");

    ApiError error;
    error.status   = 400;
    error.type     = "invalid_request_error";
    error.message  = "bad";
    error.param    = "messages";
    const Json err = Json::parse(make_error_body(error));
    failures += check(err.at("error").at("message") == "bad", "error message");
    failures += check(err.at("error").at("type") == "invalid_request_error", "error type");
    failures += check(err.at("error").at("param") == "messages", "error param");
    failures += check(err.at("error").at("code").is_null(), "error code null when empty");
    return failures;
}

int test_finish_reason_wire() {
    int failures = 0;
    failures += check(std::string(finish_reason_wire(ninfer::FinishReason::StopToken)) == "stop",
                      "stop token wire");
    failures +=
        check(std::string(finish_reason_wire(ninfer::FinishReason::OutputLimit)) == "length",
              "output limit wire");
    failures += check(std::string(finish_reason_wire(ninfer::FinishReason::Cancelled)) == "stop",
                      "cancelled maps to stop");
    return failures;
}

int test_system_prepend_merge() {
    int failures = 0;

    const GenerationRequest user_only = parse_chat_completion_request(
        Json{{"model", "m"},
             {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})}},
        default_limits());
    const ninfer::PromptInput inserted = translate(user_only, "P");
    failures += check(inserted.messages.size() == 2, "user-only prepend message count");
    failures += check(inserted.messages[0].role == ninfer::ChatRole::System &&
                          joined_text(inserted.messages[0]) == "P",
                      "user-only prepend did not insert a leading System");
    failures += check(inserted.messages[1].role == ninfer::ChatRole::User &&
                          joined_text(inserted.messages[1]) == "hello",
                      "user-only prepend did not keep the original user turn");

    const GenerationRequest leading_system = parse_chat_completion_request(
        Json{{"model", "m"},
             {"messages", Json::array({Json{{"role", "system"}, {"content", "Be brief."}},
                                       Json{{"role", "user"}, {"content", "hello"}}})}},
        default_limits());
    const ninfer::PromptInput merged = translate(leading_system, "P");
    failures += check(merged.messages.size() == 2, "leading system prepend message count");
    failures += check(merged.messages[0].role == ninfer::ChatRole::System &&
                          joined_text(merged.messages[0]) == "P\n\nBe brief.",
                      "leading system text was not prepended");

    const GenerationRequest empty_system = parse_chat_completion_request(
        Json{{"model", "m"},
             {"messages", Json::array({Json{{"role", "system"}, {"content", ""}},
                                       Json{{"role", "user"}, {"content", "hello"}}})}},
        default_limits());
    const ninfer::PromptInput empty_merged = translate(empty_system, "P");
    failures += check(empty_merged.messages[0].role == ninfer::ChatRole::System &&
                          joined_text(empty_merged.messages[0]) == "P",
                      "empty system prepend added a blank separator");

    const GenerationRequest late_system = parse_chat_completion_request(
        Json{{"model", "m"},
             {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}},
                                       Json{{"role", "system"}, {"content", "later"}}})}},
        default_limits());
    const ninfer::PromptInput late = translate(late_system, "P");
    failures += check(late.messages.size() == 3, "late system prepend message count");
    failures += check(late.messages[0].role == ninfer::ChatRole::System &&
                          joined_text(late.messages[0]) == "P",
                      "late system prepend did not insert a leading System");
    failures += check(late.messages[1].role == ninfer::ChatRole::User &&
                          joined_text(late.messages[1]) == "hello",
                      "late system prepend moved the user turn");
    failures += check(late.messages[2].role == ninfer::ChatRole::System &&
                          joined_text(late.messages[2]) == "later",
                      "late system turn was not left in place");

    const GenerationRequest follow_up = parse_chat_completion_request(
        Json{{"model", "m"},
             {"messages", Json::array({Json{{"role", "system"}, {"content", "Be brief."}},
                                       Json{{"role", "user"}, {"content", "q1"}},
                                       Json{{"role", "assistant"}, {"content", "old"}},
                                       Json{{"role", "user"}, {"content", "q2"}}})}},
        default_limits());
    const ninfer::PromptInput follow = translate(follow_up, "P");
    failures += check(follow.messages[0].role == ninfer::ChatRole::System &&
                          joined_text(follow.messages[0]).starts_with("P\n\nBe brief."),
                      "follow-up prepend did not target the leading system");

    const Json tool =
        Json{{"type", "function"},
             {"function",
              Json{{"name", "get_weather"},
                   {"description", "Fetch weather"},
                   {"parameters", Json{{"type", "object"},
                                       {"properties", Json{{"city", Json{{"type", "string"}}}}},
                                       {"required", Json::array({"city"})}}},
                   {"strict", true}}}};
    const GenerationRequest with_tools = parse_chat_completion_request(
        Json{{"model", "m"},
             {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})},
             {"tools", Json::array({tool})}},
        default_limits());
    const ninfer::PromptInput tooled = translate(with_tools, "P");
    failures += check(!tooled.options.tool_jsons.empty(), "tools were dropped when prepending");
    failures += check(tooled.messages[0].role == ninfer::ChatRole::System &&
                          joined_text(tooled.messages[0]) == "P",
                      "tools request prepend did not insert a leading System");

    const GenerationRequest tool_history = parse_chat_completion_request(
        Json{{"model", "m"},
             {"messages",
              Json::array({Json{{"role", "user"}, {"content", "weather?"}},
                           Json{{"role", "assistant"},
                                {"content", nullptr},
                                {"tool_calls",
                                 Json::array({Json{
                                     {"id", "call_1"},
                                     {"type", "function"},
                                     {"function", Json{{"name", "get_weather"},
                                                       {"arguments", R"({"city":"Paris"})"}}}}})}},
                           Json{{"role", "tool"},
                                {"tool_call_id", "call_1"},
                                {"content", R"({"temp":20})"}}})},
             {"tools", Json::array({tool})}},
        default_limits());
    const ninfer::PromptInput looped = translate(tool_history, "P");
    failures +=
        check(!looped.options.tool_jsons.empty(), "tool-loop tools were dropped when prepending");
    failures += check(looped.messages[0].role == ninfer::ChatRole::System &&
                          joined_text(looped.messages[0]) == "P",
                      "tool-loop prepend did not insert a leading System");
    failures += check(looped.messages[2].tool_calls.size() == 1 &&
                          looped.messages[2].tool_calls[0].name == "get_weather",
                      "tool-loop assistant tool call was lost");
    failures += check(looped.messages[3].role == ninfer::ChatRole::Tool &&
                          joined_text(looped.messages[3]) == R"({"temp":20})",
                      "tool-loop tool result was lost");
    return failures;
}

} // namespace

int run_sse_bench() {
    using ninfer::serve::make_chat_chunk_content;
    const std::string id    = "chatcmpl-bench";
    const std::string model = "qwen3.8-27b";
    const std::string delta = " the";
    auto nlohmann_chunk     = [&] {
        nlohmann::json payload = {
            {"id", id},
            {"object", "chat.completion.chunk"},
            {"created", 1},
            {"model", model},
            {"choices",
             nlohmann::json::array({nlohmann::json{{"index", 0},
                                                   {"delta", nlohmann::json{{"content", delta}}},
                                                   {"finish_reason", nullptr}}})}};
        return std::string("data: ") + payload.dump() + "\n\n";
    };
    auto time_ns = [](auto fn, int repeats) {
        (void)fn();
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) { (void)fn(); }
        return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start)
                   .count() /
               repeats;
    };
    constexpr int repeats = 50000;
    const double old_ns   = time_ns(nlohmann_chunk, repeats);
    const double new_ns =
        time_ns([&] { return make_chat_chunk_content(id, model, 1, delta, false); }, repeats);
    std::cerr << "sse_bench delta=\"" << delta << "\" nlohmann_ns=" << old_ns
              << " handwritten_ns=" << new_ns << " speedup=" << (old_ns / new_ns) << '\n';
    const std::string long_delta(256, 'x');
    const double old_long = time_ns(
        [&] {
            nlohmann::json payload = {
                {"id", id},
                {"object", "chat.completion.chunk"},
                {"created", 1},
                {"model", model},
                {"choices", nlohmann::json::array(
                                {nlohmann::json{{"index", 0},
                                                {"delta", nlohmann::json{{"content", long_delta}}},
                                                {"finish_reason", nullptr}}})}};
            return std::string("data: ") + payload.dump() + "\n\n";
        },
        repeats);
    const double new_long =
        time_ns([&] { return make_chat_chunk_content(id, model, 1, long_delta, false); }, repeats);
    std::cerr << "sse_bench delta_bytes=256 nlohmann_ns=" << old_long
              << " handwritten_ns=" << new_long << " speedup=" << (old_long / new_long) << '\n';
    return 0;
}

// Open WebUI chat fb0d11ba (2026-08-30): reasoning closed, then this answer text was
// stored as output_text with no function_call item. Same model had executed
// fetch_url as a native tool_call minutes earlier. The protocol adapter receives
// typed calls from Engine only when current declarations enabled tool generation.
int test_owui_youtube_fetch_url_logged_turn() {
    const std::string content =
        "I'll look up what that video is about so I can summarize it for you.\n\n"
        "<tool_call>\n<function=fetch_url>\n<parameter=url>\n"
        "https://www.youtube.com/watch?v=7cEdPWh9hqU</parameter>\n"
        "</function>\n</tool_call>";
    const std::string reasoning =
        "The user shared a YouTube link without any instructions. Per my instructions: "
        "\"When given a YouTube link and no instructions provide a detailed summary of the "
        "video.\"\n\n"
        "I need to fetch the YouTube URL to get details about the video. Let me use fetch_url on "
        "it.\n";
    const Json user_message =
        Json{{"role", "user"}, {"content", "https://youtu.be/7cEdPWh9hqU?si=48PBda0VDwvAzclN"}};
    const Json fetch_tool =
        Json{{"type", "function"},
             {"function",
              Json{{"name", "fetch_url"},
                   {"description", "Fetch and extract the main text content from a web page URL."},
                   {"parameters",
                    Json{{"type", "object"},
                         {"properties",
                          Json{{"url", Json{{"type", "string"},
                                            {"description", "The URL to fetch content from"}}}}},
                         {"required", Json::array({"url"})}}}}}};
    const CompletionUsage usage{1284, 115};

    int failures = 0;

    const GenerationRequest no_tools =
        parse_chat_completion_request(Json{{"model", "angel-gpt27b-5090"},
                                           {"messages", Json::array({user_message})},
                                           {"stream", true}},
                                      default_limits());
    failures += check(!no_tools.uses_tools() && !no_tools.has_tool_history(),
                      "logged request without tools is not tool-capable");

    const Json leaked          = Json::parse(make_chat_completion_response(
        "chatcmpl-owui", "angel-gpt27b-5090", 1788077000, content, reasoning, "stop", usage));
    const Json& leaked_message = leaked.at("choices").at(0).at("message");
    failures += check(leaked.at("choices").at(0).at("finish_reason") == "stop",
                      "tools-off finish_reason is stop");
    failures +=
        check(leaked_message.at("content") == content, "tools-off content keeps the logged xml");
    failures += check(leaked_message.at("reasoning_content") == reasoning,
                      "tools-off reasoning matches the logged think block");
    failures +=
        check(!leaked_message.contains("tool_calls"), "tools-off response has no tool_calls");

    const GenerationRequest with_tools =
        parse_chat_completion_request(Json{{"model", "angel-gpt27b-5090"},
                                           {"messages", Json::array({user_message})},
                                           {"stream", true},
                                           {"tools", Json::array({fetch_tool})}},
                                      default_limits());
    failures += check(with_tools.uses_tools(), "logged request with fetch_url is tool-capable");

    const std::string spoken =
        "I'll look up what that video is about so I can summarize it for you.";
    const std::vector<ToolCall> calls{
        {.id             = "call_fixture_0",
         .name           = "fetch_url",
         .arguments_json = R"({"url":"https://www.youtube.com/watch?v=7cEdPWh9hqU"})"}};

    const Json native          = Json::parse(make_chat_completion_tool_response(
        "chatcmpl-owui", "angel-gpt27b-5090", 1788077000, spoken, reasoning, calls, usage));
    const Json& native_message = native.at("choices").at(0).at("message");
    failures += check(native.at("choices").at(0).at("finish_reason") == "tool_calls",
                      "tools-on finish_reason is tool_calls");
    failures +=
        check(native_message.at("content") == spoken, "tools-on serialized content has no xml");
    failures += check(native_message.at("content").get<std::string>().find("<tool_call>") ==
                          std::string::npos,
                      "tools-on content does not contain tool markup");
    failures += check(native_message.at("reasoning_content") == reasoning,
                      "tools-on reasoning is unchanged");
    failures +=
        check(native_message.at("tool_calls").at(0).at("function").at("name") == "fetch_url",
              "tools-on wire tool name");

    return failures;
}

int main() {
    if (std::getenv("NINFER_BENCH_SSE") != nullptr) { return run_sse_bench(); }
    int failures = 0;
    failures += test_parse_string_content();
    failures += test_replay_assistant_reasoning();
    failures += test_longer_reasoning_sources();
    failures += test_ninfer_capture_object();
    failures += test_preserve_thinking_options();
    failures += test_reasoning_effort();
    failures += test_deepseek_thinking();
    failures += test_default_thinking_budget();
    failures += test_parse_parts_and_flatten();
    failures += test_instruction_roles_preserved();
    failures += test_parse_media_in_translate();
    failures += test_reject_unsupported();
    failures += test_parse_function_tools_and_choices();
    failures += test_parse_tool_history_messages();
    failures += test_parse_stop_and_max_tokens();
    failures += test_parse_sampling_carried();
    failures += test_logprobs();
    failures += test_response_serialization();
    failures += test_tool_response_serialization();
    failures += test_owui_youtube_fetch_url_logged_turn();
    failures += test_chunk_serialization();
    failures += test_tool_chunk_serialization();
    failures += test_models_and_error();
    failures += test_finish_reason_wire();
    failures += test_system_prepend_merge();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
