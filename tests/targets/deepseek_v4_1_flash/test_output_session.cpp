// The DeepSeek-V4.1-Flash output session the Engine drives: reasoning and content publication,
// stop tokens and stop strings, model-stop and close eligibility, the reasoning-token budget
// that forces the close, and constrained output (response formats rendered into the prompt,
// grammar masks, schema-checked DSML calls), and the system prefix a prepared chat names. Binds
// the vocabulary of the artifact named by NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS and skips without it.

#include "product/prompt_input/prompt_input.h"
#include "runtime/contract/generation_recovery.h"
#include "serve/anthropic_schema.h"
#include "serve/generation_service.h"
#include "serve/openai_schema.h"
#include "serve/responses_schema.h"
#include "serve/translate.h"
#include "targets/deepseek_v4_1_flash/impl/frontend/chat_encoding.h"
#include "vocabulary.h"

#include <ninfer/targets/deepseek_v4_1_flash/frontend.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

namespace ds = ninfer::targets::deepseek_v4_1_flash;
namespace fi = ds::frontend_internal;
using Tokens = std::vector<ninfer::TokenId>;
using Json   = nlohmann::ordered_json;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

struct Published {
    std::string reasoning;
    std::string content;
    ninfer::FinishReason finish = ninfer::FinishReason::None;
    std::uint32_t tokens        = 0;
    bool invalid_tool_output    = false;
    std::unique_ptr<ninfer::ToolGrammarDiagnostic> tool_issue;
};

// Previews and commits one token per round until a finish or the end of `tokens`.
Published run(ds::OutputSession& session, const Tokens& tokens) {
    Published out;
    for (const ninfer::TokenId token : tokens) {
        const ninfer::runtime::OutputDecision decision =
            session.preview(std::span(&token, 1), 1000, ninfer::FinishReason::OutputLimit);
        if (decision.finished()) { out.tool_issue = session.take_tool_grammar_diagnostic(); }
        if (decision.invalid_tool_output) {
            out.invalid_tool_output = true;
            session.discard_preview();
            break;
        }
        for (const ninfer::OutputDelta& delta : session.commit_preview()) {
            (delta.channel == ninfer::OutputChannel::Reasoning ? out.reasoning : out.content) +=
                delta.text;
        }
        out.tokens += decision.accepted_tokens;
        if (decision.finished()) {
            out.finish = decision.finish_reason;
            break;
        }
    }
    return out;
}

Tokens concat(std::initializer_list<Tokens> parts) {
    Tokens out;
    for (const Tokens& part : parts) { out.insert(out.end(), part.begin(), part.end()); }
    return out;
}

bool admits(std::span<const std::uint32_t> words, ninfer::TokenId token) {
    const auto at = static_cast<std::size_t>(token);
    return (words[at / 32] >> (at % 32) & 1U) != 0;
}

// The root eligibility of the session's next token.
std::vector<std::uint32_t> root_mask(const ds::OutputSession& session) {
    std::vector<std::uint32_t> words((ds::kFrontendTokenDomain + 31) / 32);
    const std::array<ninfer::TokenId, 1> root{0};
    const std::array<std::int32_t, 1> parent{-1};
    session.fill_token_masks(root, parent, words);
    return words;
}

// Previews one token per round after checking that the session's mask admits it.
Published run_masked(ds::OutputSession& session, const Tokens& tokens) {
    Published out;
    for (const ninfer::TokenId token : tokens) {
        check(admits(root_mask(session), token),
              "the grammar mask admits generated token " + std::to_string(token));
        Published step = run(session, Tokens{token});
        out.reasoning += step.reasoning;
        out.content += step.content;
        out.tokens += step.tokens;
        if (step.invalid_tool_output || step.finish != ninfer::FinishReason::None) {
            out.invalid_tool_output = step.invalid_tool_output;
            out.tool_issue          = std::move(step.tool_issue);
            out.finish              = step.finish;
            break;
        }
    }
    return out;
}

Json checkpoint_chat_fixture(std::string_view file) {
    const auto path =
        std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/deepseek_v4_1_flash/" + std::string(file);
    std::ifstream fixture(path);
    if (!fixture) { throw std::runtime_error("cannot open chat fixture " + path); }
    return Json::parse(fixture);
}

void check_prompt_ids(std::span<const ninfer::TokenId> actual, const Json& expected,
                      std::string_view name) {
    const auto golden      = expected.at(name).get<Tokens>();
    const auto [got, want] = std::ranges::mismatch(actual, golden);
    if (got != actual.end() || want != golden.end()) {
        const auto describe = [](const auto& it, const auto& end) {
            return it == end ? std::string("end") : std::to_string(*it);
        };
        check(false, std::string(name) + " at token " + std::to_string(got - actual.begin()) +
                         ": got " + describe(got, actual.end()) + ", expected " +
                         describe(want, golden.end()));
    }
}

void check_chat_profiles(std::string_view vocabulary, const fi::Tokenizer& tokenizer) {
    using ninfer::product::MessageJsonProfile;
    const auto parse = [](const Json& messages, bool thinking, MessageJsonProfile profile) {
        auto input =
            ninfer::product::prompt_from_messages_json(messages.dump(), thinking, false, profile);
        if (thinking) { input.options.reasoning_effort = ninfer::ReasoningEffort::High; }
        return input;
    };
    const auto verify = [&](const ds::Frontend& frontend, const Json& expected,
                            const ninfer::PromptInput& input, std::string_view name) {
        check_prompt_ids(frontend.prepare(input).token_ids(), expected, name);
    };
    const auto reject = [&](const Json& messages, MessageJsonProfile profile,
                            std::string_view expected) {
        try {
            (void)parse(messages, false, profile);
            check(false, "message parser accepted input that should fail");
        } catch (const std::invalid_argument& error) {
            check(std::string_view(error.what()).find(expected) != std::string_view::npos,
                  error.what());
        }
    };

    // The baseline IDs were emitted by f576a42cd with the published 1017 vocabulary.
    const ds::Frontend legacy(vocabulary, ds::Checkpoint::V1017);
    const auto old          = checkpoint_chat_fixture("chat_1017_messages.json");
    constexpr auto standard = MessageJsonProfile::Standard;
    const auto history      = parse(old.at("messages"), true, standard);
    verify(legacy, old.at("prompt_ids"), history, "history");
    constexpr auto image = R"([{"role":"user","content":"<｜deepseek_image｜>"}])";
    verify(legacy, old.at("prompt_ids"), parse(Json::parse(image), false, standard), "image");
    const std::array following{
        fi::EncoderMessage{.role = fi::MessageRole::User, .content = "Retry."}};
    const auto suffix =
        fi::render_recovery_suffix(true, history.messages.at(2).tool_calls, following,
                                   fi::ThinkingMode::Thinking, ds::Checkpoint::V1017);
    check_prompt_ids(tokenizer.encode(suffix.text, suffix.literal_spans), old.at("prompt_ids"),
                     "suffix");
    for (const auto* parts : {R"([{"type":"text","text":null}])", R"([{"type":"text"}])"}) {
        reject(Json::array({{{"role", "user"}, {"content", Json::parse(parts)}}}), standard,
               "must contain string text");
    }

    // The 1214 IDs use official encoding.py's marked spans and its tokenizer.
    const ds::Frontend native(vocabulary, ds::Checkpoint::V1214);
    constexpr auto native_json = MessageJsonProfile::DeepSeek1214;
    const auto fixture         = checkpoint_chat_fixture("chat_1214_messages.json");
    const auto& messages       = fixture.at("messages");
    const auto& expected       = fixture.at("prompt_ids");
    reject(messages, standard, "unsupported field");
    verify(native, expected, parse(messages, true, native_json),
           "tool-lists-and-grounded-reasoning");

    // Put both fields on the wire so this exercises normalization, not just rendering.
    auto chat                    = messages;
    chat.at(3)["content_blocks"] = chat.at(3).at("content");
    chat.at(3)["content"]        = "Second part.";
    chat.at(4)["content"]        = "String wins.";
    verify(native, expected, parse(chat, false, native_json), "chat-and-string-priority");
    auto next = messages;
    next.push_back({{"role", "system"}, {"content", "New task."}});
    verify(native, expected, parse(next, true, native_json), "reasoning-dropped");
    const auto empty_blocks =
        Json::parse(R"({"role":"user","content":"fallback","content_blocks":[]})");
    verify(native, expected, parse(Json::array({empty_blocks}), false, native_json),
           "empty-blocks-fallback");
    verify(native, expected,
           parse(Json::array({empty_blocks, {{"role", "user"}, {"content", "second"}}}), false,
                 native_json),
           "empty-blocks-before-text");
    auto empty_after_tool = messages;
    empty_after_tool.push_back(empty_blocks);
    // The official encoder leaves the last turn tool-result-only, retaining the same reasoning.
    verify(native, expected, parse(empty_after_tool, true, native_json),
           "tool-lists-and-grounded-reasoning");
    verify(native, expected,
           parse(Json::parse(R"([{"role":"user","content_blocks":[{"type":"text"}]}])"), false,
                 native_json),
           "missing-block-text");
    reject(Json::parse(R"([{"role":"user","content_blocks":[{"type":"text","text":null}]}])"),
           native_json, "must contain string text");
    reject(
        Json::parse(
            R"([{"role":"assistant","content":"answer","content_blocks":[{"type":"text","text":"<｜deepseek_image｜>"}]},{"role":"user","content":"next"}])"),
        native_json, "image placeholder");
    reject(
        Json::parse(
            R"([{"role":"user","content":"<｜deepseek_image｜>","content_blocks":[{"type":"text","text":"ignored"}]}])"),
        native_json, "image placeholder");

    // Source selection happens before native rendering: a losing source must neither add
    // tokens nor trigger 1214's image-placeholder rejection.
    Json replay               = Json::parse(R"({"model":"deepseek","messages":[
        {"role":"user","content":"Locate it."},
        {"role":"assistant","content":"Found it.","reasoning_content":"Use <｜point｜>."},
        {"role":"user","content":"Explain."}
    ]})");
    const auto prepare_replay = [&](bool preserve) {
        const auto request = ninfer::serve::parse_chat_completion_request(replay, {});
        return native.prepare(ninfer::serve::to_prompt_input(
            request, {.enable_thinking = true, .preserve_thinking = preserve}, {}));
    };
    const auto selected = prepare_replay(true);
    auto& assistant     = replay.at("messages").at(1);
    assistant["reasoning_details"] =
        Json::array({{{"type", "reasoning.text"}, {"text", "Ignored <｜deepseek_image｜>."}}});
    check(std::ranges::equal(prepare_replay(true).token_ids(), selected.token_ids()),
          "1214 replay ignores conflicting lower-priority reasoning before rendering");
    const auto dropped = prepare_replay(false);
    assistant.erase("reasoning_content");
    assistant["reasoning_details"][0]["text"] = "Use <｜point｜>.";
    check(std::ranges::equal(prepare_replay(true).token_ids(), selected.token_ids()),
          "1214 fallback reasoning renders the same native tokens");
    assistant.erase("reasoning_details");
    check(std::ranges::equal(prepare_replay(false).token_ids(), dropped.token_ids()) &&
              !std::ranges::equal(prepare_replay(true).token_ids(), selected.token_ids()),
          "1214 replay preserves reasoning only when the prompt retains it");

    auto bad                               = parse(messages, true, native_json);
    bad.messages.back().parts.front().text = "<｜deepseek_image｜>";
    try {
        (void)native.prepare(bad);
        check(false, "tool result accepted a literal image placeholder");
    } catch (const std::invalid_argument& error) {
        check(std::string_view(error.what()).find("image placeholder") != std::string_view::npos,
              "tool result rejects a literal image placeholder");
    }
}

void check_grouped_anchor_admission(const ds::Frontend& frontend) {
    using namespace ninfer::serve;
    const Json parameters = Json::parse(
        R"json({"type":"object","properties":{"action":{"type":"string","pattern":"(?:^ready$)+"}},"required":["action"],"additionalProperties":false})json");
    const Json messages      = Json::array({Json{{"role", "user"}, {"content", "Check status."}}});
    const auto check_request = [&](const GenerationRequest& request, std::string_view surface) {
        try {
            const auto prompt = frontend.prepare(to_prompt_input(request, {}, {}));
            (void)frontend.make_output_session(prompt, {}, {});
            check(false, std::string(surface) + " accepted a quantified anchored group");
        } catch (const ninfer::RequestError& failure) {
            const auto error = request_error_to_api_error(failure);
            check(error.status == 400 && error.code == "invalid_tool_schema" &&
                      error.param == "tools" &&
                      error.message.find("tool 'check' parameter 'action'") != std::string::npos &&
                      error.message.find("unsupported pattern anchor") != std::string::npos,
                  std::string(surface) + " rejects the tool and parameter at grammar admission");
        }
    };
    const Json function{{"name", "check"}, {"parameters", parameters}};
    const Json chat_tool{{"type", "function"}, {"function", function}};
    check_request(parse_chat_completion_request(Json{{"model", "deepseek"},
                                                     {"messages", messages},
                                                     {"tools", Json::array({chat_tool})}},
                                                {}),
                  "Chat Completions");
    check_request(
        parse_messages_request(
            Json{{"model", "deepseek"},
                 {"max_tokens", 32},
                 {"messages", messages},
                 {"tools", Json::array({Json{{"name", "check"}, {"input_schema", parameters}}})}},
            {}),
        "Messages");
    auto responses_tool    = function;
    responses_tool["type"] = "function";
    check_request(parse_responses_request(Json{{"model", "deepseek"},
                                               {"input", "Check status."},
                                               {"tools", Json::array({responses_tool})}},
                                          {})
                      .generation,
                  "Responses");
}

// The fixture prompt is encoding.py's rendering of a declaration without `strict`. Every serving
// protocol must reach the same tokens from its own form of that request.
void check_reference_tool_prompt(const ds::Frontend& frontend) {
    using namespace ninfer::serve;
    std::ifstream stream(NINFER_SOURCE_DIR
                         "/tests/fixtures/deepseek_v4_1_flash/chat_encoding.json");
    const Json fixtures   = Json::parse(stream);
    const auto& cases     = fixtures.at("cases");
    const auto item       = std::ranges::find_if(cases, [](const Json& entry) {
        return entry.at("name").get<std::string>() == "tool_declaration";
    });
    const Json& reference = item->at("request");
    const Json& tool      = reference.at("tools").at(0);
    const Json& function  = tool.at("function");
    const std::string system(reference.at("messages").at(0).at("content").get<std::string>());
    const Json user = reference.at("messages").at(1);
    const auto same = [&](const GenerationRequest& request) {
        auto input = to_prompt_input(request, {}, {});
        // encoding.py renders its own default effort.
        input.options.enable_thinking  = true;
        input.options.reasoning_effort = ninfer::ReasoningEffort::High;
        const auto prompt              = frontend.prepare(std::move(input));
        return std::ranges::equal(prompt.token_ids(), item->at("token_ids").get<Tokens>());
    };
    Json chat{{"model", "deepseek"},
              {"messages", reference.at("messages")},
              {"tools", Json::array({tool})}};
    check(same(parse_chat_completion_request(chat, {})),
          "a Chat tool declaration renders the reference tokens");
    chat["tools"][0]["function"]["strict"] = nullptr;
    check(same(parse_chat_completion_request(chat, {})),
          "a null strict renders the reference tokens");
    chat["tools"][0]["function"]["strict"] = false;
    check(!same(parse_chat_completion_request(chat, {})), "an explicit strict stays in the prompt");
    check(same(parse_messages_request(
              Json{{"model", "deepseek"},
                   {"max_tokens", 32},
                   {"system", system},
                   {"messages", Json::array({user})},
                   {"tools", Json::array({Json{{"name", function.at("name")},
                                               {"description", function.at("description")},
                                               {"input_schema", function.at("parameters")}}})}},
              {})),
          "a Messages tool declaration renders the reference tokens");
    Json flat                    = function;
    flat["type"]                 = "function";
    const auto responses         = parse_responses_request(Json{{"model", "deepseek"},
                                                                {"input", reference.at("messages")},
                                                                {"tools", Json::array({flat})}},
                                                           {});
    GenerationRequest generation = responses.generation;
    generation.messages          = responses.input_turns;
    check(same(generation), "a Responses tool declaration renders the reference tokens");
}

void check_numeric_echo(const ds::Frontend& frontend, const ninfer::ToolCall& generated,
                        const Json& expected) {
    using namespace ninfer::serve;
    const ToolCall call{
        .id = "call_numeric", .name = generated.name, .arguments_json = generated.arguments_json};
    const auto openai = Json::parse(
        make_chat_completion_tool_response("response", "deepseek", 0, "", "", {call}, {}));
    const auto anthropic =
        Json::parse(make_messages_response("response", "deepseek", "", "", {call}, "tool_use", {}));
    const Json user{{"role", "user"}, {"content", "Check status."}};
    const Json openai_result{{"role", "tool"}, {"tool_call_id", call.id}, {"content", "ok"}};
    const Json anthropic_result{
        {"role", "user"},
        {"content", Json::array({Json{
                        {"type", "tool_result"}, {"tool_use_id", call.id}, {"content", "ok"}}})}};
    const auto schema = Json::parse(
        R"({"type":"object","properties":{"action":{"type":"array","items":{"type":"number"}}},"required":["action"],"additionalProperties":false})");
    const auto chat_request = parse_chat_completion_request(
        Json{{"model", "deepseek"},
             {"tools",
              Json::array({Json{{"type", "function"},
                                {"function", {{"name", call.name}, {"parameters", schema}}}}})},
             {"messages",
              Json::array({user, openai.at("choices").at(0).at("message"), openai_result})}},
        {});
    const auto messages_request = parse_messages_request(
        Json{{"model", "deepseek"},
             {"max_tokens", 32},
             {"tools", Json::array({Json{{"name", call.name}, {"input_schema", schema}}})},
             {"messages",
              Json::array({user, Json{{"role", "assistant"}, {"content", anthropic.at("content")}},
                           anthropic_result})}},
        {});
    const auto chat     = to_prompt_input(chat_request, {}, {});
    const auto messages = to_prompt_input(messages_request, {}, {});
    check(Json::parse(chat.messages.at(1).tool_calls.at(0).arguments_json) == expected &&
              Json::parse(messages.messages.at(1).tool_calls.at(0).arguments_json) == expected,
          "both serving serializers preserve the generated numeric values into request history");
    const auto chat_prompt     = frontend.prepare(chat);
    const auto messages_prompt = frontend.prepare(messages);
    check(std::ranges::equal(chat_prompt.token_ids(), messages_prompt.token_ids()),
          "both echoed histories render the same DeepSeek continuation");

    // Three identical tool results prove a poll. A new proposal can spell the same values
    // differently, but an integer must not equal its rounded double or signed wraparound.
    auto repeated                    = messages;
    repeated.options.enable_thinking = false;
    for (int round = 1; round < 3; ++round) {
        auto assistant = messages.messages.at(1);
        auto tool      = messages.messages.at(2);
        tool.tool_call_id += std::to_string(round);
        assistant.tool_calls.at(0).id = tool.tool_call_id;
        repeated.messages.push_back(std::move(assistant));
        repeated.messages.push_back(std::move(tool));
    }
    const auto context = ninfer::runtime::GenerationRecoveryContext::analyze(repeated);
    auto proposal      = generated;
    proposal.arguments_json =
        R"({"action":[1,18446744073709551615,-9223372036854775808,1.7976931348623157e308,1e308]})";
    using Action      = ninfer::runtime::ToolCycleAction;
    const auto action = [&] {
        return context ? context->tool_cycle_action(std::span(&proposal, 1), {}, 0, {}).action
                       : Action::Publish;
    };
    check(action() == Action::Nudge, "equal numeric values match despite different JSON spellings");
    proposal.arguments_json =
        R"({"action":[1,-1,-9223372036854775808,1.7976931348623157e308,1e308]})";
    check(action() == Action::Publish, "an unsigned integer does not match signed wraparound");
    proposal.arguments_json =
        R"({"action":[1,18446744073709551615.0,-9223372036854775808,1.7976931348623157e308,1e308]})";
    check(action() == Action::Publish, "a rounded float does not match a different exact integer");
}

ninfer::PromptInput user_prompt(std::string text, bool thinking) {
    ninfer::PromptInput input;
    input.messages.push_back(
        ninfer::ChatMessage{.role  = ninfer::ChatRole::User,
                            .parts = {ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text,
                                                          .text = std::move(text)}},
                            .reasoning_content = {},
                            .tool_calls        = {},
                            .tool_call_id      = {}});
    input.options.enable_thinking = thinking;
    return input;
}

std::string decode(const fi::Tokenizer& tokenizer, std::span<const ninfer::TokenId> ids) {
    std::string text;
    for (const ninfer::TokenId id : ids) { text += tokenizer.token_bytes(id); }
    return text;
}

ninfer::ChatMessage text_message(ninfer::ChatRole role, std::string text) {
    return ninfer::ChatMessage{.role  = role,
                               .parts = {ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text,
                                                             .text = std::move(text)}},
                               .reasoning_content = {},
                               .tool_calls        = {},
                               .tool_call_id      = {}};
}

Tokens prepared_tokens(const ds::Frontend& frontend, ninfer::PromptInput input) {
    const ds::PreparedPrompt prompt = frontend.prepare(std::move(input));
    return Tokens(prompt.token_ids().begin(), prompt.token_ids().end());
}

// Generation recovery in the native format: the repeated-tool-cycle proof over DSML-decoded calls;
// splices that close the failed turn and append the feedback, exactly the tokens Frontend::prepare
// gives the conversation with those turns added (reasoning preserved, as the resident prompt keeps
// it); the cycle-exit eligibility; and the reasoning-limit retry.
void generation_recovery(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer,
                         const std::string& read_file) {
    std::string thought;
    for (int word = 0; word < 70; ++word) { thought += "step" + std::to_string(word) + " "; }
    thought += "so read the file again.";
    const std::string arguments = R"({"limit": 40, "path": "src/main.cpp"})";
    ninfer::PromptInput input;
    input.messages.push_back(text_message(ninfer::ChatRole::User, "Fix the build."));
    auto earlier = text_message(ninfer::ChatRole::Assistant, "I checked the compiler.");
    earlier.reasoning_content = "The original investigation stays.";
    input.messages.push_back(std::move(earlier));
    for (const char* id : {"c1", "c2"}) {
        ninfer::ChatMessage turn;
        turn.role              = ninfer::ChatRole::Assistant;
        turn.reasoning_content = thought;
        turn.tool_calls.push_back(
            ninfer::ToolCall{.id = id, .name = "read_file", .arguments_json = arguments});
        input.messages.push_back(std::move(turn));
        ninfer::ChatMessage result = text_message(ninfer::ChatRole::Tool, "int main() {}");
        result.tool_call_id        = id;
        input.messages.push_back(std::move(result));
    }
    input.options.tool_jsons        = {read_file};
    input.options.preserve_thinking = true;

    const ds::PreparedPrompt prompt = frontend.prepare(input);
    const Tokens prompt_ids(prompt.token_ids().begin(), prompt.token_ids().end());
    auto session       = frontend.make_output_session(prompt, {}, {}, true);
    const auto context = session.generation_recovery_context();
    check(context != nullptr && context->has_repeated_tool_history(),
          "two identical DSML rounds prove a repeated tool cycle");

    // The model repeats the call: the decoded DSML call and its reasoning repeat the proof.
    const std::string call =
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n"
        "<｜DSML｜ parameter name=\"limit\" string=\"false\">40</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"path\" string=\"true\">src/main.cpp</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    const Published repeated =
        run_masked(session, concat({tokenizer.encode_trusted(thought), Tokens{fi::kThinkCloseToken},
                                    tokenizer.encode_trusted(call), Tokens{fi::kEosToken}}));
    check(repeated.finish == ninfer::FinishReason::StopToken && context != nullptr &&
              context->tool_cycle_action(session.tool_calls(), repeated.reasoning, 0, {}).action ==
                  ninfer::runtime::ToolCycleAction::Retry,
          "a DSML-decoded repeat of the call and reasoning matches the proof");

    // A rejected-call splice equals the conversation that adds the closed turn with the batch and
    // its feedback results.
    const std::vector<ninfer::ChatMessage> rejected = context->recovery_insert(
        session.tool_calls(), 1, ninfer::runtime::GenerationRecoveryNotice::RepeatedReasoning, 1);
    using ninfer::runtime::RecoveryOutputMode;
    const std::optional<ds::PreparedPrompt> spliced = frontend.splice_recovery_prompt(
        prompt_ids, input, rejected, context, true, {}, RecoveryOutputMode::Native, {1});
    ninfer::PromptInput with_rejected = input;
    with_rejected.messages[2].reasoning_content.clear();
    with_rejected.messages[4].reasoning_content.clear();
    with_rejected.messages.insert(with_rejected.messages.end(), rejected.begin(), rejected.end());
    check(spliced && Tokens(spliced->token_ids().begin(), spliced->token_ids().end()) ==
                         prepared_tokens(frontend, with_rejected),
          "a rejected-call splice is the native conversation with the batch and its feedback");
    check(spliced && !std::ranges::equal(prompt_ids, spliced->token_ids()),
          "cycle surgery changes the resident history");

    auto poll = input;
    for (unsigned round = 2; round <= 6; ++round) {
        if (round > 2) {
            auto assistant              = poll.messages[4];
            auto tool                   = poll.messages[5];
            assistant.tool_calls[0].id  = "poll" + std::to_string(round);
            assistant.reasoning_content = "Still waiting.";
            tool.tool_call_id           = assistant.tool_calls[0].id;
            poll.messages.push_back(std::move(assistant));
            poll.messages.push_back(std::move(tool));
        }
        if (round != 3 && round != 6) { continue; }
        const bool escalate = round == 6;
        using enum ninfer::runtime::GenerationRecoveryNotice;
        const auto proof    = ninfer::runtime::GenerationRecoveryContext::analyze(poll);
        const auto feedback = proof->recovery_insert(
            session.tool_calls(), 1, escalate ? ToolLoopEscalation : ToolLoopNudge, 1);
        const auto attempt = frontend.splice_recovery_prompt(
            {}, poll, feedback, proof, !escalate, {},
            escalate ? RecoveryOutputMode::TextOnly : RecoveryOutputMode::Native,
            ninfer::runtime::ToolCycleMask{escalate ? 1ULL : 0ULL});
        auto native = poll;
        if (escalate) {
            for (std::size_t index = 2; index < native.messages.size(); index += 2) {
                native.messages[index].reasoning_content.clear();
            }
        }
        native.messages.insert(native.messages.end(), feedback.begin(), feedback.end());
        auto expected = prepared_tokens(frontend, native);
        // Close only the native generation header; chat mode would also erase earlier reasoning.
        if (escalate) { expected.back() = fi::kThinkCloseToken; }
        check(attempt && std::ranges::equal(attempt->token_ids(), expected),
              "tool-loop retry must match the native splice");
        if (!attempt || !escalate) { continue; }
        for (const auto opener :
             {"\n\n<｜DSML｜ calls>", "<｜DSML｜ invoke", "<｜DSML｜ parameter"}) {
            auto text            = frontend.make_output_session(*attempt, {});
            bool rejected_opener = false;
            for (const auto token : tokenizer.encode_trusted(opener)) {
                if (!admits(root_mask(text), token)) {
                    rejected_opener = true;
                    break;
                }
                static_cast<void>(run(text, Tokens{token}));
            }
            check(rejected_opener, "tool-free DSML grammar admitted a tool opener");
        }
        auto text         = frontend.make_output_session(*attempt, {});
        const auto answer = run_masked(
            text, concat({tokenizer.encode_trusted("Result pending."), Tokens{fi::kEosToken}}));
        check(answer.content == "Result pending." &&
                  answer.finish == ninfer::FinishReason::StopToken && text.tool_calls().empty(),
              "tool-free DSML response must publish as text");
    }

    // A notice splice closes an empty turn; a second attempt splices onto the first.
    const std::vector<ninfer::ChatMessage> notice = context->recovery_insert(
        {}, 1, ninfer::runtime::GenerationRecoveryNotice::RepeatedReasoning);
    const std::optional<ds::PreparedPrompt> first =
        frontend.splice_recovery_prompt(prompt_ids, input, notice, context, true);
    ninfer::PromptInput with_notice = input;
    with_notice.messages.push_back(ninfer::ChatMessage{.role = ninfer::ChatRole::Assistant});
    with_notice.messages.insert(with_notice.messages.end(), notice.begin(), notice.end());
    check(first && Tokens(first->token_ids().begin(), first->token_ids().end()) ==
                       prepared_tokens(frontend, with_notice),
          "a notice splice is the native conversation with an empty turn and the notice");
    const std::vector<ninfer::ChatMessage> second_notice = context->recovery_insert(
        {}, 2, ninfer::runtime::GenerationRecoveryNotice::RepeatedReasoning);
    const std::optional<ds::PreparedPrompt> second =
        first ? frontend.splice_recovery_prompt(
                    Tokens(first->token_ids().begin(), first->token_ids().end()), input,
                    second_notice, context, true)
              : std::nullopt;
    ninfer::PromptInput with_two = with_notice;
    with_two.messages.push_back(ninfer::ChatMessage{.role = ninfer::ChatRole::Assistant});
    with_two.messages.insert(with_two.messages.end(), second_notice.begin(), second_notice.end());
    check(second && Tokens(second->token_ids().begin(), second->token_ids().end()) ==
                        prepared_tokens(frontend, with_two),
          "a second splice appends after the first");
    const std::uint32_t bound = frontend.recovery_prompt_token_bound(prompt, *context);
    const auto after_cycle =
        spliced ? frontend.splice_recovery_prompt(
                      Tokens(spliced->token_ids().begin(), spliced->token_ids().end()), input,
                      second_notice, context, true, rejected, RecoveryOutputMode::Native, {1})
                : std::nullopt;
    with_rejected.messages.push_back(ninfer::ChatMessage{.role = ninfer::ChatRole::Assistant});
    with_rejected.messages.insert(with_rejected.messages.end(), second_notice.begin(),
                                  second_notice.end());
    check(after_cycle &&
              std::ranges::equal(after_cycle->token_ids(),
                                 prepared_tokens(frontend, with_rejected)) &&
              bound >= after_cycle->token_ids().size(),
          "a notice after cycle surgery keeps the edited history and fits the envelope");
    check(second && bound >= second->token_ids().size() && bound > prompt_ids.size(),
          "the recovery envelope bounds two splices");

    // A non-thinking splice ends with the closed generation header; its session reasons no more.
    const std::optional<ds::PreparedPrompt> plain =
        frontend.splice_recovery_prompt(prompt_ids, input, notice, context, false);
    check(plain && first && plain->token_ids().back() == fi::kThinkCloseToken &&
              std::equal(first->token_ids().begin(), first->token_ids().end() - 1,
                         plain->token_ids().begin(), plain->token_ids().end() - 1),
          "a non-thinking splice differs only in its header");
    // Without tools or preserved reasoning the encoder drops the failed turn's reasoning: both
    // attempts' splices equal the dropped renders, and differ from the prefix only in its header.
    {
        ninfer::PromptInput chat;
        chat.messages.push_back(text_message(ninfer::ChatRole::User, "Explain the build."));
        const Tokens chat_ids = prepared_tokens(frontend, chat);
        const std::optional<ds::PreparedPrompt> dropped =
            frontend.splice_recovery_prompt(chat_ids, chat, notice, context, true);
        ninfer::PromptInput chat_notice = chat;
        chat_notice.messages.push_back(ninfer::ChatMessage{.role = ninfer::ChatRole::Assistant});
        chat_notice.messages.insert(chat_notice.messages.end(), notice.begin(), notice.end());
        check(dropped && dropped->recovery_splice() &&
                  Tokens(dropped->token_ids().begin(), dropped->token_ids().end()) ==
                      prepared_tokens(frontend, chat_notice),
              "a dropped-reasoning notice splice is the native conversation");
        check(dropped &&
                  std::equal(chat_ids.begin(), chat_ids.end() - 1, dropped->token_ids().begin()) &&
                  dropped->token_ids()[chat_ids.size() - 1] == fi::kThinkCloseToken,
              "a dropped-reasoning splice rewrites only the prefix's header token");
        const std::optional<ds::PreparedPrompt> dropped_two =
            dropped ? frontend.splice_recovery_prompt(
                          Tokens(dropped->token_ids().begin(), dropped->token_ids().end()), chat,
                          second_notice, context, true)
                    : std::nullopt;
        ninfer::PromptInput chat_two = chat_notice;
        chat_two.messages.push_back(ninfer::ChatMessage{.role = ninfer::ChatRole::Assistant});
        chat_two.messages.insert(chat_two.messages.end(), second_notice.begin(),
                                 second_notice.end());
        check(dropped_two &&
                  Tokens(dropped_two->token_ids().begin(), dropped_two->token_ids().end()) ==
                      prepared_tokens(frontend, chat_two),
              "a second dropped-reasoning splice is the native conversation");
        check(!prompt.recovery_splice(), "a prepared prompt is not a splice");

        // Ending with tool results, the native render would also drop reasoning in the resident
        // prefix: the splice keeps the prefix whole and closes the open reasoning after it.
        ninfer::PromptInput tool_tail = input;
        tool_tail.options.tool_jsons.clear();
        tool_tail.options.preserve_thinking = false;
        const Tokens tail_ids               = prepared_tokens(frontend, tool_tail);
        const std::optional<ds::PreparedPrompt> kept =
            frontend.splice_recovery_prompt(tail_ids, tool_tail, notice, context, true);
        check(kept && std::equal(tail_ids.begin(), tail_ids.end(), kept->token_ids().begin()) &&
                  kept->token_ids()[tail_ids.size()] == fi::kThinkCloseToken,
              "a splice after tool results keeps its prefix and closes the reasoning");
    }
    check(!frontend.splice_recovery_prompt(Tokens(prompt_ids.begin(), prompt_ids.end() - 1), input,
                                           notice, context, true) &&
              !frontend.splice_recovery_prompt(prompt_ids, input, {}, context, true),
          "a splice needs an open generation header and feedback");

    // The cycle exit never excludes the close or a stop token.
    {
        auto reasoning                 = frontend.make_output_session(prompt, {}, {}, true);
        const ninfer::TokenId ordinary = tokenizer.encode_trusted("step")[0];
        check(reasoning.reasoning_cycle_exclusion_allowed(ordinary) &&
                  !reasoning.reasoning_cycle_exclusion_allowed(fi::kThinkCloseToken) &&
                  !reasoning.reasoning_cycle_exclusion_allowed(fi::kEosToken),
              "the cycle exit may exclude a reasoning token but not the close or EOS");
        static_cast<void>(run(reasoning, Tokens{fi::kThinkCloseToken}));
        check(!reasoning.reasoning_cycle_exclusion_allowed(ordinary),
              "the cycle exit applies to reasoning only");
    }

    // Retry: the token that uses up the budget ends its round and requests one clean retry, whose
    // session continues the ledger without reasoning.
    {
        ninfer::OutputOptions budget;
        budget.thinking_token_budget = 3;
        auto capped = frontend.make_output_session(prompt, {}, budget, true, nullptr,
                                                   ninfer::runtime::ReasoningLimitAction::Retry);
        const Tokens words = tokenizer.encode_trusted("step0 step1 step2 step3");
        check(words.size() > 3, "the reasoning text spans more than the budget");
        const ninfer::runtime::OutputDecision decision =
            capped.preview(words, 1000, ninfer::FinishReason::OutputLimit);
        static_cast<void>(capped.commit_preview());
        check(decision.accepted_tokens == 3 && !decision.finished() &&
                  capped.reasoning_limit_retry_required() &&
                  !capped.reasoning_limit_forced_close_token(),
              "a Retry budget ends the round at its last token and requests a retry");
        const std::optional<ds::PreparedPrompt> retry = frontend.splice_recovery_prompt(
            prompt_ids, input,
            context->recovery_insert({}, 1,
                                     ninfer::runtime::GenerationRecoveryNotice::ReasoningLimit),
            context, false);
        bool continued = false;
        if (retry) {
            auto replacement = frontend.make_output_session(
                *retry, {}, budget, true, &capped, ninfer::runtime::ReasoningLimitAction::Retry);
            const ninfer::ReasoningLimitStats stats = replacement.reasoning_limit_stats();
            continued = !replacement.in_reasoning() && stats.retries == 1 &&
                        stats.used_tokens == 0 && stats.limit_reached &&
                        !replacement.reasoning_limit_retry_required();
        }
        check(continued, "the retry's session continues the ledger without reasoning");
        auto closing = frontend.make_output_session(prompt, {}, budget, true);
        static_cast<void>(run(closing, Tokens(words.begin(), words.begin() + 3)));
        check(closing.reasoning_limit_forced_close_token() == fi::kThinkCloseToken &&
                  !closing.reasoning_limit_retry_required(),
              "a Close budget forces the close instead");
    }
}

// The xhigh client alias renders high (75); max (100) remains explicit.
void xhigh_effort(const ds::Frontend& frontend) {
    check(frontend.prompt_capabilities().reasoning_effort.xhigh, "xhigh is advertised");
    const auto with_effort = [](ninfer::ReasoningEffort effort) {
        auto input                     = user_prompt("Reverse a linked list.", true);
        input.options.reasoning_effort = effort;
        return input;
    };
    const Tokens xhigh = prepared_tokens(frontend, with_effort(ninfer::ReasoningEffort::XHigh));
    check(xhigh == prepared_tokens(frontend, with_effort(ninfer::ReasoningEffort::High)),
          "xhigh renders the high prompt");
    check(xhigh != prepared_tokens(frontend, with_effort(ninfer::ReasoningEffort::Max)),
          "xhigh differs from max");
}

// The system prefix of a chat that opens with a system turn and a user turn: it ends before the
// first user token and is shared by conversations that differ only after it.
void system_prefix(const ds::Frontend& frontend) {
    const std::string tool =
        R"({"type":"function","function":{"name":"read_file","description":"Read a file.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}})";
    const auto agent = [&](std::vector<std::string> turns) {
        ninfer::PromptInput input;
        input.messages.push_back(
            text_message(ninfer::ChatRole::System, "You are a careful coding agent."));
        for (std::size_t turn = 0; turn < turns.size(); ++turn) {
            input.messages.push_back(
                text_message(turn % 2 == 0 ? ninfer::ChatRole::User : ninfer::ChatRole::Assistant,
                             std::move(turns[turn])));
        }
        input.options.enable_thinking = true;
        input.options.tool_jsons      = {tool};
        return input;
    };
    const auto first_input         = agent({"List the files."});
    const ds::PreparedPrompt first = frontend.prepare(first_input);
    const ds::PreparedPrompt second =
        frontend.prepare(agent({"Fix the build.", "Done.", "Now the tests."}));
    const std::optional<std::uint32_t> frontier = first.system_prompt_frontier();
    check(frontier.has_value() && *frontier > 2 && first.token_ids()[*frontier] == fi::kUserToken &&
              second.system_prompt_frontier() == frontier &&
              std::equal(first.token_ids().begin(), first.token_ids().begin() + *frontier,
                         second.token_ids().begin()),
          "two conversations of one system turn and tools share the prefix before the user");
    ninfer::PromptInput tools_only        = user_prompt("List the files.", true);
    tools_only.options.tool_jsons         = {tool};
    const ds::PreparedPrompt inserted     = frontend.prepare(tools_only);
    const std::optional<std::uint32_t> at = inserted.system_prompt_frontier();
    check(at.has_value() && inserted.token_ids()[*at] == fi::kUserToken,
          "the system turn inserted to carry tools is a system prefix");
    const auto user_only               = user_prompt("Hi", true);
    const ds::PreparedPrompt no_system = frontend.prepare(user_only);
    check(!no_system.system_prompt_frontier() &&
              !frontend.prepare_tokens({fi::kBosToken, fi::kUserToken, 100, fi::kAssistantToken})
                   .system_prompt_frontier(),
          "a chat without a system turn and a token prompt have no system prefix");
    const auto check_notice_frontier = [&](const ninfer::PromptInput& input,
                                           const ds::PreparedPrompt& original) {
        const auto recovery = original.generation_recovery_context();
        const auto notice   = recovery->recovery_insert(
            {}, 1, ninfer::runtime::GenerationRecoveryNotice::RepeatedReasoning);
        const auto ids      = original.token_ids();
        const auto retry    = frontend.splice_recovery_prompt(Tokens(ids.begin(), ids.end()), input,
                                                              notice, recovery, true);
        const auto boundary = original.system_prompt_frontier();
        check(retry && retry->system_prompt_frontier() == boundary &&
                  (!boundary ||
                   std::equal(ids.begin(), ids.begin() + *boundary, retry->token_ids().begin())),
              "a notice-only retry keeps the system-prefix boundary and its exact tokens");
    };
    check_notice_frontier(first_input, first);
    check_notice_frontier(tools_only, inserted);
    check_notice_frontier(user_only, no_system);
    ninfer::PromptInput assistant_first;
    assistant_first.messages = {text_message(ninfer::ChatRole::System, "Be brief."),
                                text_message(ninfer::ChatRole::Assistant, "Hello."),
                                text_message(ninfer::ChatRole::User, "Hi")};
    check(!frontend.prepare(std::move(assistant_first)).system_prompt_frontier(),
          "a system turn not followed by a user turn has no system prefix");
}

// The turn frontier: every prompt that continues the conversation at the end of its last message,
// or changes only the generation header, shares the tokens before it, and it gives up no more
// than the last word of the message.
void turn_frontier(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    const auto prepared = [&](std::vector<ninfer::ChatMessage> messages, bool thinking) {
        ninfer::PromptInput input;
        input.messages                = std::move(messages);
        input.options.enable_thinking = thinking;
        // An agent's chat: declared tools keep the reasoning of every turn.
        input.options.tool_jsons = {
            R"({"type":"function","function":{"name":"ls","parameters":{"type":"object"}}})"};
        return frontend.prepare(std::move(input));
    };
    const auto shared = [](std::span<const ninfer::TokenId> a, std::span<const ninfer::TokenId> b) {
        return static_cast<std::size_t>(std::ranges::mismatch(a, b).in1 - a.begin());
    };
    ninfer::ChatMessage call = text_message(ninfer::ChatRole::Assistant, "");
    call.tool_calls.push_back(ninfer::ToolCall{.id = "c1", .name = "ls", .arguments_json = "{}"});
    const std::vector<std::string> endings{"word",
                                           "sentence.",
                                           "What?!",
                                           "a list:\n",
                                           "code();\n}\n",
                                           "trailing  ",
                                           "a\n  ",
                                           "}\n \n ",
                                           "a\n\t",
                                           ".\n  ",
                                           "`quoted`",
                                           "1234567",
                                           "x = 12",
                                           "\xe4\xbd\xa0\xe5\xa5\xbd",
                                           "\xe5\xa5\xbd\xe3\x80\x82",
                                           "\xe2\x80\xa6",
                                           "\xf0\x9f\x99\x82",
                                           "{\"a\": [1, 2]}",
                                           " ",
                                           "",
                                           "a\r\n",
                                           "<\xef\xbd\x9cUser\xef\xbd\x9c>",
                                           "f(x) ->",
                                           "\xe3\x83\xbb",
                                           std::string(200, '=') + "."};
    const std::vector<std::string> followers{"Next.",  "\nindented", "\n\n\n",      " ",
                                             "- item", "7",          "\xe5\xa5\xbd"};
    for (const std::string& ending : endings) {
        for (const int results : {0, 1, 3}) {
            const bool tool     = results != 0;
            const bool thinking = results != 1;
            std::vector<ninfer::ChatMessage> turn{
                text_message(ninfer::ChatRole::System, "Be brief."),
                text_message(ninfer::ChatRole::User, "Look at this: " + ending)};
            if (tool) {
                ninfer::ChatMessage calls = text_message(ninfer::ChatRole::Assistant, "");
                calls.reasoning_content   = thinking ? "I list the files." : "";
                std::vector<ninfer::ChatMessage> answers;
                for (int n = 0; n < results; ++n) {
                    const std::string id = "c" + std::to_string(n);
                    calls.tool_calls.push_back(
                        ninfer::ToolCall{.id = id, .name = "ls", .arguments_json = "{}"});
                    answers.push_back(text_message(ninfer::ChatRole::Tool, ending));
                    answers.back().tool_call_id = id;
                }
                turn.push_back(std::move(calls));
                turn.insert(turn.end(), answers.begin(), answers.end());
            }
            const ds::PreparedPrompt prompt = prepared(turn, thinking);
            const auto ids                  = prompt.token_ids();
            const std::size_t frontier      = prompt.turn_frontier();
            const std::size_t message_end   = ids.size() - 2;
            const std::string label         = "turn ending in '" + ending + "'" + " after " +
                                              std::to_string(results) + " tool results: ";
            check(ids[message_end] == fi::kAssistantToken && frontier > 0 &&
                      frontier <= message_end && ids.size() - frontier <= ds::kMaxTurnTail,
                  label + "the frontier lies in the last message");
            for (const std::string& follower : followers) {
                auto next = turn;
                next.push_back(text_message(ninfer::ChatRole::User, follower));
                const ds::PreparedPrompt continued = prepared(std::move(next), thinking);
                check(shared(ids, continued.token_ids()) >= frontier,
                      label + "another message behind it shares the tokens before the frontier");
            }
            // It gives up only the end of the message.
            std::string dropped;
            for (const ninfer::TokenId id : ids.subspan(frontier, message_end - frontier)) {
                dropped += tokenizer.token_bytes(id);
            }
            check((tool ? std::string("</tool_result>") : "Look at this: " + ending)
                      .ends_with(dropped),
                  label + "the frontier gives up only the end of the message");
        }
    }
    const auto dropped_tokens = [&](const std::string& text) {
        const ds::PreparedPrompt prompt =
            prepared({text_message(ninfer::ChatRole::User, text)}, true);
        return prompt.token_ids().size() - prompt.turn_frontier() - 2;
    };
    check(dropped_tokens("Reverse a list") == 0, "a message that ends in a letter is kept whole");
    check(dropped_tokens("Reverse a list.") == 1, "a final full stop is given up");
    ninfer::ChatMessage result = text_message(ninfer::ChatRole::Tool, "a.txt");
    result.tool_call_id        = "c1";
    const ds::PreparedPrompt listed =
        prepared({text_message(ninfer::ChatRole::User, "List."), call, std::move(result)}, true);
    check(listed.token_ids().size() - listed.turn_frontier() == 3,
          "a tool result gives up the end of its closing tag");
    // Punctuation too long for the tail leaves the message's own end.
    std::string long_word;
    for (int i = 0; i < 300; ++i) { long_word += i % 2 == 0 ? "\xe2\x99\x9e" : "\xe2\x82\xb4"; }
    check(dropped_tokens(long_word) == 0, "a last word beyond the tail leaves the message's end");

    const ds::PreparedPrompt thinking =
        prepared({text_message(ninfer::ChatRole::User, "Hi.")}, true);
    check(thinking.turn_frontier() < thinking.token_ids().size() - 2 &&
              frontend.prepare_tokens({fi::kBosToken, 100, 101}).turn_frontier() == 2 &&
              frontend.prepare_tokens({fi::kBosToken}).turn_frontier() == 0,
          "a token prompt's turn frontier is its last position");

    // A recovery notice joins the last message or replaces the header; both keep the frontier.
    const auto input    = user_prompt("Fix the build.", true);
    const auto original = frontend.prepare(input);
    const auto recovery = original.generation_recovery_context();
    const auto notice   = recovery->recovery_insert(
        {}, 1, ninfer::runtime::GenerationRecoveryNotice::RepeatedReasoning);
    const auto ids   = original.token_ids();
    const auto retry = frontend.splice_recovery_prompt(Tokens(ids.begin(), ids.end()), input,
                                                       notice, recovery, true);
    check(retry && shared(ids, retry->token_ids()) >= original.turn_frontier() &&
              retry->turn_frontier() > original.turn_frontier() &&
              retry->token_ids().size() - retry->turn_frontier() <= ds::kMaxTurnTail,
          "a retry extends the original turn frontier and has its own");
}

// Constrained output through Frontend::prepare: response formats, the grammar's reasoning and
// document, DSML calls decoded against their schemas, and the requests the frontend rejects.
void constrained_output(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    const std::string schema =
        R"({"type":"object","properties":{"zeta":{"type":"string","maxLength":8},"alpha":{"type":["integer","null"]}},"required":["zeta","alpha"],"additionalProperties":false})";
    {
        ninfer::PromptInput input = user_prompt("Fill it.", true);
        input.options.output_constraint =
            ninfer::OutputConstraint{ninfer::OutputConstraintKind::JsonSchema, schema};
        const ds::PreparedPrompt prompt = frontend.prepare(std::move(input));
        const std::string text          = decode(tokenizer, prompt.token_ids());
        // encoding.py renders json.dumps of the schema; the client's member order is kept.
        check(text.find("## Response Format:\n\nYou MUST strictly adhere to the following schema "
                        "to reply:\n{\"type\": \"object\", \"properties\": {\"zeta\": "
                        "{\"type\": \"string\", \"maxLength\": 8}, \"alpha\"") != std::string::npos,
              "the schema renders as the response format in its member order");
        auto session = frontend.make_output_session(prompt, {}, {});
        check(session.has_token_grammar() && session.has_token_masks() && session.in_reasoning(),
              "a constrained thinking turn starts in grammar-masked reasoning");
        // Text that spells the close with ordinary tokens stays reasoning.
        const std::string thought = "Check </think> spelled out.";
        const std::array<fi::ByteSpan, 1> spans{fi::ByteSpan{0, thought.size()}};
        const Tokens reasoning_ids               = tokenizer.encode(thought, spans);
        const Published thinking                 = run_masked(session, reasoning_ids);
        const std::vector<std::uint32_t> in_text = root_mask(session);
        check(session.in_reasoning() && thinking.reasoning == thought &&
                  admits(in_text, fi::kThinkCloseToken) &&
                  admits(in_text, tokenizer.encode_trusted("{")[0]) &&
                  !admits(in_text, fi::kEosToken),
              "ordinary-token </think> stays reasoning in the parser and the grammar");
        const Published answer = run_masked(
            session, concat({Tokens{fi::kThinkCloseToken},
                             tokenizer.encode_trusted("{\"zeta\": \"ok\", \"alpha\": null}"),
                             Tokens{fi::kEosToken}}));
        check(answer.finish == ninfer::FinishReason::StopToken &&
                  answer.content == "{\"zeta\": \"ok\", \"alpha\": null}",
              "the document publishes as content directly after the close: '" + answer.content +
                  "'");
    }
    {
        // The JSON object constraint renders {"type": "object"}; a grammar renders nothing.
        ninfer::PromptInput object = user_prompt("Fill it.", false);
        object.options.output_constraint =
            ninfer::OutputConstraint{ninfer::OutputConstraintKind::JsonObject, {}};
        const std::string object_text =
            decode(tokenizer, frontend.prepare(std::move(object)).token_ids());
        check(object_text.find("to reply:\n{\"type\": \"object\"}") != std::string::npos,
              "a JSON-object constraint renders its schema");
        ninfer::PromptInput ebnf       = user_prompt("Fill it.", false);
        ebnf.options.output_constraint = ninfer::OutputConstraint{
            ninfer::OutputConstraintKind::Grammar, R"(root ::= "yes" | "no")"};
        const ds::PreparedPrompt prompt = frontend.prepare(std::move(ebnf));
        check(decode(tokenizer, prompt.token_ids()).find("Response Format") == std::string::npos,
              "an EBNF grammar renders no response format");
        auto session                           = frontend.make_output_session(prompt, {}, {});
        const std::vector<std::uint32_t> first = root_mask(session);
        check(!admits(first, fi::kThinkCloseToken) && !admits(first, fi::kEosToken) &&
                  admits(first, tokenizer.encode_trusted("yes")[0]),
              "a chat-mode grammar constrains the first token");
        const Published out =
            run_masked(session, concat({tokenizer.encode_trusted("no"), Tokens{fi::kEosToken}}));
        check(out.content == "no" && out.finish == ninfer::FinishReason::StopToken,
              "the grammar's sentence publishes and ends at EOS");
        bool raw_rejected = false;
        try {
            static_cast<void>(frontend.make_output_session(prompt, {}, {.raw = true}));
        } catch (const std::invalid_argument&) { raw_rejected = true; }
        check(raw_rejected, "constrained output cannot be published raw");
    }
    {
        ninfer::OutputOptions output;
        output.thinking_token_budget = 2;
        ninfer::PromptInput input    = user_prompt("Fill it.", true);
        input.options.output_constraint =
            ninfer::OutputConstraint{ninfer::OutputConstraintKind::JsonSchema, schema};
        auto session = frontend.make_output_session(frontend.prepare(std::move(input)), {}, output);
        static_cast<void>(run_masked(session, tokenizer.encode_trusted("Two words")));
        const std::vector<std::uint32_t> forced = root_mask(session);
        std::uint32_t set                       = 0;
        for (const std::uint32_t word : forced) { set += std::popcount(word); }
        check(set == 1 && admits(forced, fi::kThinkCloseToken),
              "at the budget the grammar session admits only the close");
        const Tokens close{fi::kThinkCloseToken};
        const std::string document = "{\"zeta\": \"abcdefgh\", \"alpha\": 7}";
        const Tokens document_ids  = tokenizer.encode_trusted(document);
        const Tokens draft         = concat({Tokens{0}, close, document_ids});
        std::vector<std::int32_t> parents(draft.size());
        std::iota(parents.begin(), parents.end(), -1);
        std::vector<std::uint32_t> draft_masks(draft.size() * forced.size());
        session.fill_token_masks(draft, parents, draft_masks);
        const std::span<const std::uint32_t> masks(draft_masks);
        check(!admits(masks.subspan(forced.size(), forced.size()), fi::kThinkCloseToken) &&
                  admits(masks.last(forced.size()), fi::kThinkCloseToken),
              "draft masks distinguish the reasoning close from a completed document's stop");
        const Published framing = run_masked(session, close);
        check(framing.finish == ninfer::FinishReason::None &&
                  session.reasoning_limit_stats().forced_closes == 1 && !session.in_reasoning(),
              "the forced close enters content without ending the turn");
        const auto incomplete = root_mask(session);
        check(!admits(incomplete, fi::kThinkCloseToken) && !admits(incomplete, fi::kEosToken),
              "the response grammar forbids both terminators before a complete document");
        const Published answer = run_masked(session, document_ids);
        const Published end    = run_masked(session, close);
        check(answer.content == document && end.finish == ninfer::FinishReason::StopToken &&
                  end.content.empty() && session.reasoning_limit_stats().forced_closes == 1,
              "a content close stops only after the constrained document is complete");
    }
    const std::string read_file =
        R"({"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer","minimum":1}},"required":["path"]}}})";
    {
        ninfer::PromptInput input = user_prompt("Read main.cpp.", false);
        input.options.tool_jsons  = {read_file};
        auto session = frontend.make_output_session(frontend.prepare(std::move(input)), {}, {});
        check(session.has_token_grammar(), "declared tools constrain the output");
        const std::string call =
            "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n"
            "<｜DSML｜ parameter name=\"limit\" string=\"false\">40</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"path\" string=\"true\">src/main.cpp</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        const auto opener = root_mask(session);
        check(!admits(opener, fi::kThinkCloseToken) && admits(opener, fi::kEosToken),
              "before answer text, a tool grammar admits EOS but not the content close");
        const Tokens block = tokenizer.encode_trusted("Reading." + call);
        const auto marker  = std::ranges::find(block, fi::kDsmlToken);
        if (marker == block.end()) { throw std::logic_error("test DSML opener lacks its marker"); }
        const auto split = marker + 1;
        Published out    = run_masked(session, Tokens(block.begin(), split));
        check(!admits(root_mask(session), fi::kThinkCloseToken),
              "the reserved DSML trigger excludes the content close");
        const auto middle       = split + (block.end() - split) / 2;
        const Published partial = run_masked(session, Tokens(split, middle));
        const auto inside       = root_mask(session);
        check(partial.finish == ninfer::FinishReason::None && session.tool_calls().empty() &&
                  !admits(inside, fi::kThinkCloseToken) && !admits(inside, fi::kEosToken),
              "neither terminator is eligible inside an unfinished tool block");
        const Published remainder = run_masked(session, Tokens(middle, block.end()));
        out.content += partial.content + remainder.content;
        const std::vector<std::uint32_t> after = root_mask(session);
        int set                                = 0;
        for (const std::uint32_t word : after) { set += std::popcount(word); }
        check(admits(after, fi::kEosToken) && admits(after, fi::kThinkCloseToken) && set == 2,
              "only turn terminators follow the block");
        const Published end = run_masked(session, Tokens{fi::kThinkCloseToken});
        out.content += end.content;
        const auto calls = session.tool_calls();
        check(out.content == "Reading." && end.finish == ninfer::FinishReason::StopToken &&
                  calls.size() == 1 && calls[0].name == "read_file" &&
                  calls[0].arguments_json == R"({"limit": 40, "path": "src/main.cpp"})",
              "a DSML call decodes against its schema: '" +
                  (calls.empty() ? std::string("none") : calls[0].arguments_json) + "'");
        check(!session.has_token_masks(), "a finished session has no mask");
    }
    {
        // A $defs schema used both as a parameter and inside JSON, in both generation orders,
        // and a recursive one: the parameter form carries the flag, the nested form does not.
        const std::string tools[] = {
            R"({"type":"function","function":{"name":"plot","parameters":{"type":"object","properties":{"route":{"type":"array","items":{"$ref":"#/$defs/P"}},"start":{"$ref":"#/$defs/P"}},"required":["route","start"],"additionalProperties":false,"$defs":{"P":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}}}}})",
            R"({"type":"function","function":{"name":"plot","parameters":{"type":"object","properties":{"start":{"$ref":"#/$defs/P"},"route":{"type":"array","items":{"$ref":"#/$defs/P"}}},"required":["route","start"],"additionalProperties":false,"$defs":{"P":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}}}}})"};
        for (const std::string& declaration : tools) {
            ninfer::PromptInput input = user_prompt("Plot it.", false);
            input.options.tool_jsons  = {declaration};
            auto session = frontend.make_output_session(frontend.prepare(std::move(input)), {}, {});
            const Published out = run_masked(
                session, concat({tokenizer.encode_trusted(
                                     "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"plot\">\n"
                                     "<｜DSML｜ parameter name=\"start\" string=\"false\">{\"x\": "
                                     "1}</｜DSML｜ parameter>\n"
                                     "<｜DSML｜ parameter name=\"route\" string=\"false\">[{\"x\": "
                                     "2}]</｜DSML｜ parameter>\n"
                                     "</｜DSML｜ invoke>\n</｜DSML｜ calls>"),
                                 Tokens{fi::kEosToken}}));
            const auto calls = session.tool_calls();
            check(out.finish == ninfer::FinishReason::StopToken && calls.size() == 1 &&
                      calls[0].arguments_json == R"({"start": {"x": 1}, "route": [{"x": 2}]})",
                  "a shared $defs schema decodes as a parameter and inside JSON");
        }
        ninfer::PromptInput input = user_prompt("Tree.", false);
        input.options.tool_jsons  = {
            R"({"type":"function","function":{"name":"tree","parameters":{"type":"object","properties":{"root":{"$ref":"#/$defs/N"}},"required":["root"],"additionalProperties":false,"$defs":{"N":{"type":"object","properties":{"kids":{"type":"array","items":{"$ref":"#/$defs/N"}}},"required":["kids"],"additionalProperties":false}}}}})"};
        auto session = frontend.make_output_session(frontend.prepare(std::move(input)), {}, {});
        static_cast<void>(run_masked(
            session, concat({tokenizer.encode_trusted(
                                 "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"tree\">\n"
                                 "<｜DSML｜ parameter name=\"root\" string=\"false\">{\"kids\": "
                                 "[{\"kids\": []}]}</｜DSML｜ parameter>\n"
                                 "</｜DSML｜ invoke>\n</｜DSML｜ calls>"),
                             Tokens{fi::kEosToken}})));
        check(session.tool_calls().size() == 1, "a recursive $defs schema decodes as a call");
    }
    {
        const auto make_session = [&](std::string_view argument_schema, bool open = false,
                                      const ninfer::StopPolicy& stop = {}) {
            ninfer::PromptInput input = user_prompt("Check status.", false);
            input.options.tool_jsons  = {
                R"({"type":"function","function":{"name":"check","parameters":{"type":"object","properties":{"action":)" +
                std::string(argument_schema) +
                R"(},"required":["action"],"additionalProperties":)" + (open ? "true" : "false") +
                "}}}"};
            return frontend.make_output_session(frontend.prepare(std::move(input)), stop, {});
        };
        const std::string head = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"check\">\n"
                                 "<｜DSML｜ parameter name=\"action\" string=\"";
        const std::string tail = "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        auto raw               = make_session(R"({"type":"string","minLength":1})");
        const auto valid =
            run_masked(raw, concat({tokenizer.encode_trusted(head + "true\">/，status" + tail),
                                    Tokens{fi::kEosToken}}));
        check(valid.finish == ninfer::FinishReason::StopToken && valid.content.empty() &&
                  raw.tool_calls().size() == 1 &&
                  raw.tool_calls().front().arguments_json == R"({"action": "/，status"})",
              "a raw minLength string yields one parsed call and no prose");

        auto json = make_session(
            R"({"type":"array","items":{"type":"object","properties":{"｜DSML｜":{"const":"/｜DSML｜ parameter"}},"required":["｜DSML｜"],"additionalProperties":false}})");
        const std::string value = R"([{"\uff5cDSML\uff5c":"/\uff5cDSML\uff5c parameter"}])";
        const auto escaped =
            run_masked(json, concat({tokenizer.encode_trusted(head + "false\">" + value + tail),
                                     Tokens{fi::kEosToken}}));
        check(escaped.finish == ninfer::FinishReason::StopToken && escaped.content.empty() &&
                  json.tool_calls().size() == 1 &&
                  Json::parse(json.tool_calls().front().arguments_json) ==
                      Json::parse("{\"action\": " + value + "}"),
              "nested JSON keys and literals survive decoded publication");

        auto uuid            = make_session(R"({"type":"string","format":"uuid"})");
        const auto formatted = run_masked(
            uuid, concat({tokenizer.encode_trusted(
                              head + "true\">123e4567-e89b-12d3-a456-426614174000" + tail),
                          Tokens{fi::kEosToken}}));
        check(formatted.finish == ninfer::FinishReason::StopToken && uuid.tool_calls().size() == 1,
              "a valid asserted format remains a raw string and publishes a call");

        const auto invalid_arguments = tokenizer.encode_trusted(
            std::string(head).append("true\">status status status status").append(tail));
        for (const std::string_view argument_schema :
             {R"({"type":"string","pattern":"^ready$"})", R"({"type":"string","format":"uuid"})",
              R"({"type":"string","minLength":40})", R"({"type":"string","maxLength":20})"}) {
            auto invalid   = make_session(argument_schema);
            const auto bad = run_masked(invalid, invalid_arguments);
            check(bad.invalid_tool_output && bad.finish == ninfer::FinishReason::None &&
                      bad.content.empty() && invalid.tool_calls().empty(),
                  "deferred string assertions reject a whole call without publishing its markup");
        }

        auto tab = make_session(R"({"type":"string","pattern":"^..$"})");
        const auto tab_result =
            run_masked(tab, tokenizer.encode_trusted(head + "true\">\t" + tail));
        check(tab_result.tool_issue &&
                  tab_result.tool_issue->cause == ninfer::ToolGrammarIssue::SchemaInvalid &&
                  tab_result.tool_issue->mask_admitted == true && tab.tool_calls().empty(),
              "raw tab is one decoded scalar, not two characters of JSON escape spelling");

        constexpr std::string_view nested_schema =
            R"({"type":"array","items":{"anyOf":[{"type":"object","properties":{"kind":{"const":1},"value":{"$ref":"#/properties/action/$defs/letters"}},"required":["kind","value"],"additionalProperties":false},{"type":"object","properties":{"kind":{"const":2},"value":{"type":"string"}},"required":["kind","value"],"additionalProperties":false}]},"$defs":{"letters":{"type":"string","pattern":"^[a-z]{2}$"}}})";
        auto nested            = make_session(nested_schema);
        const auto nested_wire = [&](std::string_view wire) {
            return tokenizer.encode_trusted(head + "false\">" + std::string(wire) + tail);
        };
        for (const auto& [number_schema, wire] :
             {std::pair{R"({"type":"number"})", "0.1e309"},
              std::pair{R"({"type":"number"})", "1.797693134862315807e308"},
              std::pair{R"({"type":"number","minimum":1e20})", "100000000000000000000.0"},
              std::pair{R"({"type":"array","items":{"type":"number"}})",
                        "[100e-2,18446744073709551615,-9223372036854775808,"
                        "1.797693134862315807e308,0.1e309]"}}) {
            auto numbers = make_session(number_schema);
            const auto result =
                run_masked(numbers, concat({nested_wire(wire), Tokens{fi::kEosToken}}));
            const auto expected = Json{{"action", Json::parse(wire)}};
            check(result.finish == ninfer::FinishReason::StopToken &&
                      numbers.tool_calls().size() == 1 &&
                      Json::parse(numbers.tool_calls().front().arguments_json) == expected,
                  "mask-admitted raw and nested numbers publish native JSON values");
            if (numbers.tool_calls().size() == 1 && expected.at("action").is_array()) {
                check_numeric_echo(frontend, numbers.tool_calls().front(), expected);
            }
        }

        for (const auto& [integer_schema, wire] :
             {std::pair{R"({"type":"integer"})", "18446744073709551616"},
              std::pair{R"({"type":"array","items":{}})", "[-9223372036854775809]"}}) {
            auto integers     = make_session(integer_schema);
            const auto result = run_masked(integers, nested_wire(wire));
            check(result.tool_issue &&
                      result.tool_issue->cause == ninfer::ToolGrammarIssue::SchemaInvalid &&
                      result.tool_issue->detail == "JSON integer outside native range" &&
                      result.tool_issue->mask_admitted == true && integers.tool_calls().empty(),
                  "plain integer overflow is a deferred rejection and never publishes");
        }

        auto search = make_session(R"({"type":"string","pattern":"ready"})");
        const auto searched =
            run_masked(search, concat({tokenizer.encode_trusted(head + "true\">already" + tail),
                                       Tokens{fi::kEosToken}}));
        auto escaped_search =
            make_session(R"({"type":"array","items":{"type":"string","pattern":"ready"}})");
        const auto searched_escape = run_masked(
            escaped_search, concat({nested_wire(R"(["al\u0072eady"])"), Tokens{fi::kEosToken}}));
        check(searched.finish == ninfer::FinishReason::StopToken &&
                  search.tool_calls().size() == 1 &&
                  searched_escape.finish == ninfer::FinishReason::StopToken &&
                  escaped_search.tool_calls().size() == 1,
              "pattern searches both raw and decoded embedded JSON strings");
        for (const auto& [pattern_schema, text] :
             {std::pair{R"({"type":"string","pattern":"^\\u{1F600}$"})", "😀"},
              std::pair{R"json({"type":"string","pattern":"(?<part>ready)"})json", "already!"},
              std::pair{R"({"type":"string","pattern":"^\\s$"})", "\u00a0"},
              std::pair{R"json({"type":"string","pattern":"(?:\\^ready\\$)"})json",
                        "say ^ready$ now"},
              std::pair{R"json({"type":"string","pattern":"(?:[a^][$])"})json", "say ^$ now"},
              std::pair{R"({"type":"string","pattern":"^ready|set$"})", "almost set"}}) {
            auto dialect        = make_session(pattern_schema);
            const auto wire     = std::string(head).append("true\">").append(text).append(tail);
            const auto accepted = run_masked(
                dialect, concat({tokenizer.encode_trusted(wire), Tokens{fi::kEosToken}}));
            check(accepted.finish == ninfer::FinishReason::StopToken &&
                      dialect.tool_calls().size() == 1,
                  std::string("pattern search preserves XGrammar's dialect: ") + pattern_schema);
        }
        auto anchored = make_session(R"({"type":"string","pattern":"^ready|set$"})");
        const auto anchored_result =
            run_masked(anchored, tokenizer.encode_trusted(head + "true\">already setup" + tail));
        check(anchored_result.tool_issue &&
                  anchored_result.tool_issue->cause == ninfer::ToolGrammarIssue::SchemaInvalid,
              "search does not strip the anchors of individual regex alternatives");
        check_grouped_anchor_admission(frontend);
        check_reference_tool_prompt(frontend);
        const auto reject_schema = [&](const Json& argument_schema) {
            try {
                (void)make_session(argument_schema.dump());
                check(false, "admitted unsupported anchor in " + argument_schema.dump());
            } catch (const ninfer::RequestError& failure) {
                check(failure.kind() == ninfer::RequestErrorKind::InvalidToolSchema &&
                          std::string_view(failure.what())
                                  .find("tool 'check' parameter 'action': unsupported pattern "
                                        "anchor") != std::string_view::npos,
                      "unsupported nested pattern reports the owning parameter");
            }
        };
        for (const std::string_view pattern :
             {R"((?=^ready$))", R"((^ready$)|set)", R"((?:(^ready$)))", R"((^ready\$))",
              R"((ready$))", R"(re^ady)", R"(re$ady)"}) {
            reject_schema(
                Json{{"type", "array"}, {"items", {{"type", "string"}, {"pattern", pattern}}}});
        }
        auto defined = Json::parse(
            R"json({"type":"array","items":{"$ref":"#/properties/action/$defs/word"},"$defs":{"word":{"type":"string","pattern":"(?:^ready$)+"}}})json");
        reject_schema(defined);
        defined.erase("items");
        reject_schema(defined);
        constexpr std::string_view grouped = R"json({"type":"string","pattern":"(?:^ready$)"})json";
        const auto grouped_array = std::string(R"({"type":"array","items":)").append(grouped) + '}';
        for (const auto& [pattern_schema, rejected, accepted] :
             {std::tuple{
                  grouped,
                  tokenizer.encode_trusted(std::string(head).append("true\">already").append(tail)),
                  tokenizer.encode_trusted(std::string(head).append("true\">ready").append(tail))},
              std::tuple{std::string_view(grouped_array), nested_wire(R"(["al\u0072eady"])"),
                         nested_wire(R"(["\u0072eady"])")}}) {
            auto invalid   = make_session(pattern_schema);
            const auto bad = run_masked(invalid, rejected);
            check(bad.tool_issue &&
                      bad.tool_issue->cause == ninfer::ToolGrammarIssue::SchemaInvalid &&
                      bad.tool_issue->mask_admitted == true && invalid.tool_calls().empty(),
                  "grouped anchors do not add search padding to raw or decoded strings");
            auto exact      = make_session(pattern_schema);
            const auto good = run_masked(exact, concat({accepted, Tokens{fi::kEosToken}}));
            check(good.finish == ninfer::FinishReason::StopToken && exact.tool_calls().size() == 1,
                  "grouped anchors still admit a whole-value match");
        }
        const auto check_pattern_value = [&](std::string_view pattern, std::string_view candidate,
                                             bool matches) {
            const Json string_schema   = {{"type", "string"}, {"pattern", pattern}};
            const auto raw_schema      = string_schema.dump();
            const auto embedded_schema = Json{{"type", "array"}, {"items", string_schema}}.dump();
            const auto raw_tokens      = tokenizer.encode_trusted(
                std::string(head).append("true\">").append(candidate).append(tail));
            const auto embedded_value = Json::array({candidate});
            const auto embedded_tokens =
                nested_wire(candidate == "^" ? R"(["\u005e"])" : embedded_value.dump());
            for (const auto& [argument_schema, tokens, expected] :
                 {std::tuple{raw_schema, raw_tokens, Json(candidate)},
                  std::tuple{embedded_schema, embedded_tokens, embedded_value}}) {
                auto session       = make_session(argument_schema);
                const auto result  = run_masked(session, concat({tokens, Tokens{fi::kEosToken}}));
                const auto context = argument_schema + " with value " + Json(candidate).dump();
                if (matches) {
                    check(result.finish == ninfer::FinishReason::StopToken &&
                              session.tool_calls().size() == 1 &&
                              Json::parse(session.tool_calls().front().arguments_json) ==
                                  Json{{"action", expected}},
                          "pattern admits " + context);
                } else {
                    check(result.tool_issue &&
                              result.tool_issue->cause == ninfer::ToolGrammarIssue::SchemaInvalid &&
                              result.tool_issue->mask_admitted == true &&
                              session.tool_calls().empty(),
                          "pattern rejects " + context);
                }
            }
        };
        for (const std::string_view pattern : {R"((?:^[\^a]$))", R"([\x5e\x61])", R"([\u005ea])"}) {
            check_pattern_value(pattern, "^", true);
            check_pattern_value(pattern, "a", true);
            check_pattern_value(pattern, "b", false);
        }
        check_pattern_value("[^a]", "^", true);
        check_pattern_value("[^a]", "b", true);
        check_pattern_value("[^a]", "a", false);
        check_pattern_value(R"([\u0080a])", "\u0080", true);
        check_pattern_value(R"([\u0080a])", "a", true);
        check_pattern_value(R"([\u0080a])", "\u080a", false);
        check_pattern_value(R"([\cAa])", "\x01", true);
        check_pattern_value(R"([\cAa])", "a", true);
        check_pattern_value(R"([\cAa])", "\x1a", false);
        check_pattern_value(R"([\x80a])", "\u080a", true);
        check_pattern_value(R"([\x80a])", "\u0080", false);
        check_pattern_value(R"([\x80a])", "a", false);
        check_pattern_value(R"(^\x414$)", "\u0414", true);
        check_pattern_value(R"(^\x414$)", "A4", false);
        auto long_search      = make_session(R"({"type":"string","pattern":"^x+ready$"})");
        const auto long_value = std::string(65536, 'x') + "ready";
        const auto long_tokens =
            concat({tokenizer.encode_trusted(head + "true\">" + long_value + tail),
                    Tokens{fi::kEosToken}});
        const auto long_match =
            long_search.preview(long_tokens, static_cast<std::uint32_t>(long_tokens.size() + 1),
                                ninfer::FinishReason::OutputLimit);
        (void)long_search.commit_preview();
        check(long_match.finish_reason == ninfer::FinishReason::StopToken &&
                  long_search.tool_calls().size() == 1,
              "a long repeated value completes without recursive regex backtracking");

        auto open_names = make_session(
            R"({"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":true})",
            true);
        const std::string nested_keys =
            R"({"\u006e":1,"é":2,"\u00e8":3,"\uD83D\uDE00":4,"a\"b":5})";
        const auto names = run_masked(
            open_names,
            concat(
                {tokenizer.encode_trusted(
                     head + "false\">" + nested_keys +
                     "</｜DSML｜ parameter>\n"
                     "<｜DSML｜ parameter name=\"café\" string=\"true\">one</｜DSML｜ parameter>\n"
                     "<｜DSML｜ parameter name=\"file-path\" string=\"true\">two" +
                     tail),
                 Tokens{fi::kEosToken}}));
        check(names.finish == ninfer::FinishReason::StopToken &&
                  open_names.tool_calls().size() == 1 &&
                  Json::parse(open_names.tool_calls().front().arguments_json) ==
                      Json::parse("{\"action\": " + nested_keys +
                                  ", \"café\": \"one\", \"file-path\": \"two\"}"),
              "the mask and parser agree on raw names, escaped declared keys and Unicode extras: " +
                  (names.tool_issue ? names.tool_issue->detail
                   : open_names.tool_calls().empty()
                       ? "no call"
                       : open_names.tool_calls().front().arguments_json));

        for (const std::string_view wire : {R"([{"x":1,"x":2}])", R"([{"x":1,"\u0078":2}])"}) {
            auto nested_duplicate = make_session(
                R"({"type":"array","items":{"type":"object","minProperties":2,"additionalProperties":true}})");
            const auto rejection = run_masked(
                nested_duplicate, tokenizer.encode_trusted(head + "false\">" + std::string(wire) +
                                                           "</｜DSML｜ parameter>\n"));
            check(rejection.tool_issue &&
                      rejection.tool_issue->cause == ninfer::ToolGrammarIssue::SchemaInvalid &&
                      rejection.tool_issue->detail == "duplicate nested JSON member" &&
                      rejection.tool_issue->mask_admitted == true &&
                      nested_duplicate.tool_calls().empty(),
                  "duplicate decoded nested members cannot satisfy minProperties or publish");
        }
        auto late_duplicate = make_session(R"({"type":"object","additionalProperties":true})");
        const std::string late_wire =
            std::string(R"({"x":"escaped \" quote )") + std::string(6000, 'x') + R"(","\u0078":2})";
        const auto rejected_alias = run_masked(late_duplicate, nested_wire(late_wire));
        const auto* late_issue    = rejected_alias.tool_issue.get();
        const auto second_key =
            head.size() + std::string_view("false\">").size() + late_wire.find(R"("\u0078")");
        check(late_issue && late_issue->cause == ninfer::ToolGrammarIssue::SchemaInvalid &&
                  late_issue->byte_offset == second_key && late_issue->excerpt_offset > 0 &&
                  late_issue->excerpt.find(R"("\u0078")") ==
                      second_key - late_issue->excerpt_offset,
              "a late duplicate alias points at the opening quote of the second key");

        const auto good_escape = run_masked(
            nested,
            concat({nested_wire(R"([{"kind":1,"value":"\u0061b"},{"kind":2,"value":"\t"}])"),
                    Tokens{fi::kEosToken}}));
        check(good_escape.finish == ninfer::FinishReason::StopToken &&
                  nested.tool_calls().size() == 1,
              "decoded strings, including escaped JSON, select the matching nested alternative and "
              "ref");
        auto invalid_branch = make_session(nested_schema);
        const auto bad_escape =
            run_masked(invalid_branch, nested_wire(R"([{"kind":1,"value":"\t"}])"));
        check(bad_escape.tool_issue &&
                  bad_escape.tool_issue->cause == ninfer::ToolGrammarIssue::SchemaInvalid &&
                  bad_escape.tool_issue->parameter == "action" &&
                  invalid_branch.tool_calls().empty(),
              "a structurally different branch cannot bypass a referenced decoded assertion");

        auto unknown =
            make_session(R"({"type":"string","format":"vendor-annotation","minLength":1})");
        const auto relaxed =
            run_masked(unknown, concat({tokenizer.encode_trusted(head + "true\">ready" + tail),
                                        Tokens{fi::kEosToken}}));
        check(relaxed.finish == ninfer::FinishReason::StopToken && unknown.tool_calls().size() == 1,
              "unknown formats are relaxed before checking assertion combinations");

        auto email = make_session(R"({"type":"array","items":{"type":"string","format":"email"}})");
        const auto email_result =
            run_masked(email, concat({nested_wire(R"(["\u0022first last\u0022@example.com"])"),
                                      Tokens{fi::kEosToken}}));
        check(email_result.finish == ninfer::FinishReason::StopToken &&
                  email.tool_calls().size() == 1,
              "recognized formats match the decoded nested string, including quoted email values");
        auto invalid_uuid =
            make_session(R"({"type":"array","items":{"type":"string","format":"uuid"}})");
        const auto uuid_suffix = run_masked(
            invalid_uuid, nested_wire(R"(["123e4567-e89b-12d3-a456-426614174000\u0078"])"));
        check(uuid_suffix.tool_issue &&
                  uuid_suffix.tool_issue->cause == ninfer::ToolGrammarIssue::SchemaInvalid &&
                  invalid_uuid.tool_calls().empty(),
              "recognized formats must match the whole decoded string, not a substring");

        auto duplicate              = make_session(R"({"type":"string","minLength":1})", true);
        const auto duplicate_result = run_masked(
            duplicate,
            tokenizer.encode_trusted(
                head +
                "true\">status</｜DSML｜ parameter>\n"
                "<｜DSML｜ parameter name=\"extra\" string=\"true\">one</｜DSML｜ parameter>\n"
                "<｜DSML｜ parameter name=\"extra\" string=\"true\">two" +
                tail));
        check(duplicate_result.tool_issue &&
                  duplicate_result.tool_issue->cause == ninfer::ToolGrammarIssue::SchemaInvalid &&
                  duplicate_result.tool_issue->parameter == "extra" &&
                  duplicate_result.tool_issue->mask_admitted == true &&
                  duplicate.tool_calls().empty(),
              "repeated dynamic names are deferred schema rejections, not framing errors");

        auto malformed = make_session(R"({"type":"string","minLength":1})");
        const Tokens broken =
            tokenizer.encode_trusted(head + "false\">\"\">status</｜DSML｜ parameter id=\"" + tail);
        const auto bad_block = malformed.preview(broken, 1000, ninfer::FinishReason::OutputLimit);
        check(bad_block.invalid_tool_output &&
                  bad_block.finish_reason == ninfer::FinishReason::None &&
                  malformed.tool_calls().empty(),
              "even an injected malformed DSML block cannot finish as plain answer text");
        malformed.discard_preview();
        const auto malformed_json = "[\"" + std::string(6000, 'x') + "\",0x]";
        const auto large_tokens   = nested_wire(malformed_json);
        (void)malformed.preview(large_tokens, static_cast<std::uint32_t>(large_tokens.size() + 1),
                                ninfer::FinishReason::OutputLimit);
        const auto large_issue = malformed.take_tool_grammar_diagnostic();
        check(large_issue && large_issue->cause == ninfer::ToolGrammarIssue::FramingMismatch &&
                  large_issue->detail == "invalid embedded JSON syntax" &&
                  large_issue->excerpt.size() <= 2048 &&
                  large_issue->byte_offset == head.size() + std::string_view("false\">").size() +
                                                  malformed_json.find("0x") + 1,
              "malformed embedded JSON records only its reason and source offset");
        malformed.discard_preview();

        auto truncated = make_session(R"({"type":"string","minLength":1})");
        static_cast<void>(run_masked(truncated, tokenizer.encode_trusted(head + "true\">sta")));
        const auto limit = truncated.preview_terminal(ninfer::FinishReason::OutputLimit);
        check(limit.finish_reason == ninfer::FinishReason::OutputLimit &&
                  truncated.commit_preview().empty() && truncated.tool_calls().empty(),
              "an output limit withholds an incomplete block without reporting a framing error");

        const auto trigger        = tokenizer.encode_trusted("\n\n<｜DSML｜");
        auto at_limit             = make_session(R"({"type":"string","minLength":1})");
        const auto limit_decision = at_limit.preview(
            trigger, static_cast<std::uint32_t>(trigger.size()), ninfer::FinishReason::OutputLimit);
        const auto limit_issue = at_limit.take_tool_grammar_diagnostic();
        check(limit_decision.finish_reason == ninfer::FinishReason::OutputLimit && limit_issue &&
                  limit_issue->cause == ninfer::ToolGrammarIssue::Truncated &&
                  at_limit.commit_preview().empty() && at_limit.tool_calls().empty(),
              "the complete reserved trigger is withheld at the output limit");
        const auto stop_id = tokenizer.encode_trusted(" calls").front();
        ninfer::StopPolicy stop;
        stop.token_ids.push_back(stop_id);
        stop.publish_stop_token = true;
        auto stopped            = make_session(R"({"type":"string","minLength":1})", false, stop);
        static_cast<void>(run_masked(stopped, trigger));
        const auto stopped_at_trigger = run_masked(stopped, Tokens{stop_id});
        check(stopped_at_trigger.finish == ninfer::FinishReason::StopToken &&
                  stopped_at_trigger.tool_issue &&
                  stopped_at_trigger.tool_issue->cause == ninfer::ToolGrammarIssue::Truncated &&
                  stopped_at_trigger.content.empty() && stopped.tool_calls().empty(),
              "a caller token stop at the reserved trigger cannot flush DSML markup");

        stop.token_ids = {fi::kDsmlToken};
        auto stop_completes_trigger =
            make_session(R"({"type":"string","minLength":1})", false, stop);
        const auto stopped_open = run_masked(stop_completes_trigger, trigger);
        check(stopped_open.finish == ninfer::FinishReason::StopToken && stopped_open.tool_issue &&
                  stopped_open.content.empty() && stop_completes_trigger.tool_calls().empty(),
              "a stop token completing the trigger is not published even when requested");

        auto ordinary = make_session(R"({"type":"string","minLength":1})");
        static_cast<void>(run_masked(ordinary, tokenizer.encode_trusted("\n\n")));
        (void)ordinary.preview_terminal(ninfer::FinishReason::OutputLimit);
        const auto ambiguous = ordinary.commit_preview();
        check(ambiguous.size() == 1 && ambiguous.begin()->text == "\n\n",
              "an ambiguous ordinary suffix without the complete trigger still publishes");
    }
    {
        ninfer::PromptInput input = user_prompt("Read main.cpp.", false);
        input.options.tool_jsons  = {read_file};
        const auto prompt         = frontend.prepare(std::move(input));
        auto session              = frontend.make_output_session(prompt, {}, {});
        const auto opener         = tokenizer.encode_trusted("\n\n<｜DSML｜ calls>\n");
        check(!session.arm_content_loop_tool_call(static_cast<std::uint32_t>(opener.size())),
              "forcing an opener requires output budget for a call after it");
        check(session.arm_content_loop_tool_call(200), "tool grammar admits the forced opener");

        Tokens hypotheses{0};
        hypotheses.insert(hypotheses.end(), opener.begin(), opener.end());
        hypotheses.push_back(fi::kEosToken);
        std::vector<std::int32_t> parents{-1};
        for (std::size_t i = 0; i < opener.size(); ++i) {
            parents.push_back(static_cast<std::int32_t>(i));
        }
        parents.push_back(0);
        constexpr auto mask_words = (ds::kFrontendTokenDomain + 31) / 32;
        std::vector<std::uint32_t> masks(hypotheses.size() * mask_words);
        session.fill_token_masks(hypotheses, parents, masks);
        for (std::size_t i = 0; i < opener.size(); ++i) {
            const auto row = std::span(masks).subspan(i * mask_words, mask_words);
            check(admits(row, opener[i]) &&
                      std::ranges::count_if(row, [](std::uint32_t word) { return word != 0; }) ==
                          1 &&
                      std::has_single_bit(row[static_cast<std::size_t>(opener[i]) / 32]),
                  "every reachable proposal position forces exactly the next opener token");
        }
        const auto body = std::span(masks).subspan(opener.size() * mask_words, mask_words);
        check(!admits(body, fi::kEosToken) &&
                  std::ranges::any_of(body, [](auto word) { return word != 0; }),
              "after the opener the tool grammar requires a call, not an EOS");
        check(std::ranges::all_of(std::span(masks).last(mask_words),
                                  [](auto word) { return word == 0; }),
              "a hypothetical token outside the forced path has no continuation");

        static_cast<void>(
            session.preview(std::span(opener).first(2), 200, ninfer::FinishReason::OutputLimit));
        check(std::ranges::none_of(session.preview_token_channels(),
                                   [](auto channel) { return channel.has_value(); }),
              "the forced prefix is unscored tool framing even before the parser enters DSML");
        session.discard_preview();
        check(admits(root_mask(session), opener.front()),
              "discarded proposals do not advance the forced opener");
        const auto published = run_masked(session, opener);
        check(published.content.empty() && !published.invalid_tool_output &&
                  !admits(root_mask(session), fi::kEosToken),
              "committed forced framing stays private and advances the grammar into the call");

        auto visible = frontend.make_output_session(prompt, {}, {});
        static_cast<void>(run_masked(visible, tokenizer.encode_trusted("Checking.")));
        check(admits(root_mask(visible), fi::kThinkCloseToken),
              "visible answer text makes the content close eligible");
        check(visible.arm_content_loop_tool_call(200), "tool grammar admits the forced opener");
        const auto forced_root = root_mask(visible);
        check(admits(forced_root, opener.front()) && !admits(forced_root, fi::kThinkCloseToken) &&
                  !admits(forced_root, fi::kEosToken),
              "a forced opener takes precedence over both turn terminators");

        auto interrupted = frontend.make_output_session(prompt, {}, {});
        check(interrupted.arm_content_loop_tool_call(200), "tool grammar admits the forced opener");
        const auto partial   = run_masked(interrupted, Tokens{opener.front()});
        const auto cancelled = interrupted.preview_terminal(ninfer::FinishReason::Cancelled);
        check(partial.content.empty() &&
                  cancelled.finish_reason == ninfer::FinishReason::Cancelled &&
                  interrupted.commit_preview().empty() && interrupted.tool_calls().empty(),
              "cancellation before the forced trigger must not publish its prefix");
    }
    {
        // The string flag of an integer parameter is outside the grammar.
        ninfer::PromptInput input = user_prompt("Read main.cpp.", false);
        input.options.tool_jsons  = {read_file};
        auto session = frontend.make_output_session(frontend.prepare(std::move(input)), {}, {});
        const Tokens prefix =
            tokenizer.encode_trusted("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n"
                                     "<｜DSML｜ parameter name=\"limit\" string=\"");
        static_cast<void>(run_masked(session, prefix));
        check(!admits(root_mask(session), tokenizer.encode_trusted("true")[0]),
              "an integer parameter cannot take the raw string flag");
    }
    {
        ninfer::PromptInput input = user_prompt("Both.", false);
        input.options.tool_jsons  = {read_file};
        input.options.output_constraint =
            ninfer::OutputConstraint{ninfer::OutputConstraintKind::JsonObject, {}};
        bool rejected = false;
        try {
            static_cast<void>(frontend.prepare(std::move(input)));
        } catch (const ninfer::RequestError& error) {
            rejected = error.kind() == ninfer::RequestErrorKind::InvalidOutputConstraint;
        }
        check(rejected, "tools with an output constraint are rejected");
        ninfer::PromptInput bad = user_prompt("Bad.", false);
        bad.options.output_constraint =
            ninfer::OutputConstraint{ninfer::OutputConstraintKind::JsonSchema,
                                     R"({"type":"object","patternProperties":{"a":{}}})"};
        bool unsupported = false;
        try {
            static_cast<void>(frontend.prepare(std::move(bad)));
        } catch (const ninfer::RequestError& error) {
            unsupported = error.kind() == ninfer::RequestErrorKind::InvalidOutputConstraint;
        }
        check(unsupported, "an unsupported schema is a request error");
    }
}

// A close that a thinking-off request with tools samples in its answer text is hidden once, and the
// text after it waits for a call. Every other ending publishes what ending at the close would have.
void hidden_content_close(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    using Action = ninfer::runtime::ContentCloseAction;
    using ninfer::FinishReason;
    using ninfer::StopTokenKind;
    const std::string check_tool =
        R"({"type":"function","function":{"name":"check","parameters":{"type":"object","properties":{"action":{"type":"string","pattern":"^ready$"}},"required":["action"],"additionalProperties":false}}})";
    const auto make = [&](const ninfer::StopPolicy& stop = {}, bool thinking = false,
                          bool tools = true) {
        ninfer::PromptInput input = user_prompt("Check status.", thinking);
        if (tools) { input.options.tool_jsons = {check_tool}; }
        return frontend.make_output_session(frontend.prepare(std::move(input)), stop, {});
    };
    const auto call = [&](std::string_view action) {
        return tokenizer.encode_trusted(
            "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"check\">\n"
            "<｜DSML｜ parameter name=\"action\" string=\"true\">" +
            std::string(action) + "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>");
    };
    const Tokens close{fi::kThinkCloseToken};
    const Tokens eos{fi::kEosToken};
    const Tokens before = tokenizer.encode_trusted("I will check it.");
    const Tokens after  = tokenizer.encode_trusted(" Checking now.");
    const auto text     = [](const ninfer::runtime::PublishedOutput& output) {
        std::string content;
        for (const auto& delta : output) { content += delta.text; }
        return content;
    };
    const auto preview = [](ds::OutputSession& session, std::span<const ninfer::TokenId> tokens,
                            std::uint32_t budget = 1000) {
        return session.preview(tokens, budget, FinishReason::OutputLimit);
    };
    // Runs `before` and the close, and returns the session withholding what follows.
    const auto hidden = [&](const ninfer::StopPolicy& stop = {}, std::string_view prose = {}) {
        auto session = make(stop);
        static_cast<void>(run_masked(
            session, prose.empty() ? before : tokenizer.encode_trusted(std::string(prose))));
        check(admits(root_mask(session), fi::kThinkCloseToken),
              "the close keeps its ordinary eligibility");
        const auto decision = preview(session, close);
        const auto shown    = text(session.commit_preview());
        const auto update   = session.take_content_close_update();
        check(decision.accepted_tokens == 1 && !decision.finished() && shown.empty() &&
                  session.withholds_content() && update && update->action == Action::Hidden &&
                  !session.take_content_close_update(),
              "the first close is hidden and reported once");
        return session;
    };

    {
        // A close inside a verified draft window settles the round there.
        auto session        = make();
        const Tokens drafts = concat({before, close, after});
        const Tokens nodes  = concat({Tokens{0}, drafts});
        std::vector<std::int32_t> parents(nodes.size());
        std::iota(parents.begin(), parents.end(), -1);
        const std::size_t width = root_mask(session).size();
        std::vector<std::uint32_t> masks(nodes.size() * width);
        session.fill_token_masks(nodes, parents, masks);
        check(admits(std::span(masks).subspan(before.size() * width, width), fi::kThinkCloseToken),
              "the close is eligible after drafted answer text");
        const auto decision = preview(session, drafts);
        const auto channels = session.preview_token_channels();
        check(decision.accepted_tokens == before.size() + 1 && !decision.finished() &&
                  channels.size() == before.size() + 1 && !channels.back(),
              "drafts after a hidden close are discarded and the close has no channel");
        check(text(session.commit_preview()) == "I will check it.",
              "text before the close publishes as usual");
        const Published more = run_masked(session, concat({after, call("ready")}));
        const auto update    = session.take_content_close_update();
        check(more.content == " Checking now." && session.tool_calls().size() == 1 && update &&
                  update->action == Action::Released && !session.withholds_content(),
              "a completed call releases the text after the close");
        check(admits(root_mask(session), fi::kThinkCloseToken), "the call ends the turn as before");
        const auto end = preview(session, close);
        static_cast<void>(session.commit_preview());
        check(end.finish_reason == FinishReason::StopToken &&
                  end.stop_token_kind == StopTokenKind::ContentClose &&
                  !session.take_content_close_update(),
              "a close after the call ends the turn");
    }
    {
        // The parser and grammar read the text around the close as one text: here it
        // separates the two line feeds of the block opener.
        auto session    = hidden({}, "I will check it.\n");
        auto rest       = call("ready");
        const auto line = tokenizer.encode_trusted("\n");
        const auto pair = tokenizer.encode_trusted("\n\n");
        check(rest.front() == pair.front() && pair.size() == 1 && line.size() == 1,
              "the test needs single line-feed tokens");
        rest.front()   = line.front();
        const auto out = run_masked(session, rest);
        check(out.content.empty() && session.tool_calls().size() == 1,
              "a block opener may span the hidden close");
    }

    struct Ending {
        const char* name;
        Tokens tokens;
        std::string_view cause;
        std::uint32_t budget = 1000;
    };

    const Tokens word = tokenizer.encode_trusted(" status");
    for (const auto& ending : {
             Ending{"second close", concat({after, close}), "content_close"},
             Ending{"immediate second close", close, "content_close"},
             Ending{"end of turn", concat({after, eos}), "stop"},
             Ending{"stop string", concat({after, tokenizer.encode_trusted(" HALT"), after}),
                    "stop"},
             Ending{"output limit", after, "output_limit",
                    static_cast<std::uint32_t>(after.size())},
             Ending{"invalid call", concat({after, call("wait")}), "invalid_tool_call"},
             Ending{"truncated call", call("ready"), "output_limit", 6},
             Ending{"token bound", Tokens(300, word.front()), "close_token_bound"},
         }) {
        for (const bool one_round : {false, true}) {
            ninfer::StopPolicy stop;
            stop.strings.push_back({.text = "HALT"});
            // "HA" may begin the stop string, so it is still held when the close comes.
            auto session = hidden(stop, "I will check it. HA");
            std::span<const ninfer::TokenId> rest(ending.tokens);
            std::uint32_t budget = ending.budget;
            ninfer::runtime::OutputDecision decision;
            std::string shown;
            while (!rest.empty() && !decision.finished()) {
                const auto width =
                    std::min<std::size_t>(one_round ? rest.size() : 1, std::size_t{budget});
                decision = preview(session, rest.first(width), budget);
                if (decision.finished()) {
                    check(std::ranges::none_of(
                              session.preview_token_channels(),
                              [](const auto& channel) { return channel.has_value(); }),
                          std::string(ending.name) + ": a dropped round scores no text");
                    shown = text(session.commit_preview());
                } else {
                    static_cast<void>(session.commit_preview());
                    check(session.withholds_content(), "text stays withheld until the turn ends");
                }
                budget -= decision.accepted_tokens;
                rest = rest.subspan(decision.accepted_tokens);
            }
            const auto update = session.take_content_close_update();
            check(decision.finish_reason == FinishReason::StopToken &&
                      decision.stop_token_kind == StopTokenKind::ContentClose &&
                      session.terminal() && session.tool_calls().empty() && shown == "HA",
                  std::string(ending.name) + " must end exactly as at the close: '" + shown + "'");
            check(update && update->action == Action::Dropped && update->cause == ending.cause &&
                      !session.withholds_content(),
                  std::string(ending.name) + ": reported cause " +
                      std::string(update ? update->cause : "none"));
            if (std::string_view(ending.name) == "token bound") {
                check(ending.tokens.size() - rest.size() == 256, "the bound is 256 text tokens");
            }
        }
    }
    {
        // An opener that began inside the bound may finish past it.
        auto session   = hidden();
        const auto out = run_masked(session, concat({Tokens(253, word.front()), call("ready")}));
        check(out.finish == FinishReason::None && session.tool_calls().size() == 1,
              "the bound does not cut a block opener");
    }
    for (const auto reason : {FinishReason::Cancelled, FinishReason::ContextCapacity}) {
        auto session = hidden();
        static_cast<void>(run_masked(session, after));
        const auto decision  = session.preview_terminal(reason);
        const bool cancelled = reason == FinishReason::Cancelled;
        check(decision.finish_reason == (cancelled ? reason : FinishReason::StopToken) &&
                  text(session.commit_preview()).empty() && session.terminal(),
              "a terminal boundary drops withheld text");
        const auto update = session.take_content_close_update();
        check(update && update->cause == (cancelled ? "cancelled" : "context_capacity"),
              "a terminal boundary reports the drop");
    }

    // Everywhere else the close ends the turn as before.
    ninfer::StopPolicy listed;
    listed.token_ids           = {fi::kThinkCloseToken};
    ninfer::PromptInput object = user_prompt("Fill it.", false);
    object.options.output_constraint =
        ninfer::OutputConstraint{ninfer::OutputConstraintKind::JsonObject, {}};
    const auto thought = concat({after, close});

    struct Control {
        const char* name;
        ds::OutputSession session;
        Tokens tokens;
        bool last_token = false;
    };

    std::vector<Control> controls;
    controls.push_back({"thinking on", make({}, true), concat({thought, before})});
    controls.push_back({"no tools", make({}, false, false), before});
    controls.push_back({"caller stop", make(listed), before});
    controls.push_back({"response format",
                        frontend.make_output_session(frontend.prepare(std::move(object)), {}, {}),
                        tokenizer.encode_trusted("{\"a\": 1}")});
    controls.push_back({"after a call", make(), concat({before, call("ready")})});
    controls.push_back({"last budgeted token", make(), before, true});
    ninfer::StopPolicy flushed;
    flushed.strings.push_back({.text = "it.\n"});
    controls.push_back({"stop string", make(flushed), tokenizer.encode_trusted("Check it.\n")});
    for (auto& control : controls) {
        if (std::string_view(control.name) == "no tools") {
            // Without a grammar no mask applies once the answer has text.
            static_cast<void>(preview(control.session, control.tokens));
            static_cast<void>(control.session.commit_preview());
        } else {
            static_cast<void>(run_masked(control.session, control.tokens));
        }
        const auto decision = preview(control.session, close, control.last_token ? 1 : 1000);
        static_cast<void>(control.session.commit_preview());
        const bool string = std::string_view(control.name) == "stop string";
        check(decision.finish_reason ==
                      (string ? FinishReason::StopString : FinishReason::StopToken) &&
                  (string || decision.stop_token_kind == StopTokenKind::ContentClose) &&
                  !control.session.take_content_close_update(),
              std::string(control.name) + ": the close must end the turn at once");
    }
    {
        ninfer::StopPolicy ignored;
        ignored.include_model_defaults = false;
        auto session                   = make(ignored);
        static_cast<void>(run_masked(session, before));
        check(session.suppressed_reasoning_end_token() == fi::kThinkCloseToken,
              "without model stops the close stays suppressed");
    }
    {
        // The qualification switch makes the close the only token after the first sentence.
        auto forcing = frontend;
        forcing.force_content_close();
        ninfer::PromptInput input = user_prompt("Check status.", false);
        input.options.tool_jsons  = {check_tool};
        auto session = forcing.make_output_session(forcing.prepare(std::move(input)), {}, {});
        const auto decision = preview(session, concat({before, after}));
        static_cast<void>(session.commit_preview());
        int set = 0;
        for (const std::uint32_t mask : root_mask(session)) { set += std::popcount(mask); }
        check(decision.accepted_tokens == before.size() && set == 1 &&
                  admits(root_mask(session), fi::kThinkCloseToken),
              "the switch forces the close at the end of the first sentence");
        static_cast<void>(run_masked(session, close));
        const auto more = run_masked(session, after);
        check(session.withholds_content() && more.finish == FinishReason::None &&
                  admits(root_mask(session), fi::kEosToken),
              "the switch forces one close");
    }
}

} // namespace

int main() {
    const auto tokenizer = load_deepseek_tokenizer();
    if (tokenizer == nullptr) { return kSkipExitCode; }
    const ninfer::artifact::Reader reader(std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS"));
    const auto bytes = reader.payload("frontend/bpe_vocabulary.json").data;
    const std::string_view vocabulary(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    const auto checkpoint = ds::artifact_checkpoint(reader);
    const ds::Frontend frontend(vocabulary, checkpoint);
    check_chat_profiles(vocabulary, *tokenizer);

    hidden_content_close(frontend, *tokenizer);

    const Tokens thinking_prompt{fi::kBosToken, fi::kUserToken, 100, fi::kAssistantToken,
                                 fi::kThinkOpenToken};
    const Tokens chat_prompt{fi::kBosToken, fi::kUserToken, 100, fi::kAssistantToken,
                             fi::kThinkCloseToken};
    const Tokens reasoning = tokenizer->encode_trusted("Compare a and b.");
    const Tokens content   = tokenizer->encode_trusted("Hello world, done.");
    const Tokens close{fi::kThinkCloseToken};
    const Tokens eos{fi::kEosToken};

    {
        auto session =
            frontend.make_output_session(frontend.prepare_tokens(thinking_prompt), {}, {});
        check(session.in_reasoning() && !session.model_stop_tokens_allowed() &&
                  !session.suppressed_reasoning_end_token(),
              "a thinking turn starts in reasoning with model stops ineligible");
        const Published out = run(session, concat({reasoning, close, content, eos}));
        check(out.reasoning == "Compare a and b." && out.content == "Hello world, done.",
              "reasoning and content publish on their channels: '" + out.reasoning + "' / '" +
                  out.content + "'");
        check(out.finish == ninfer::FinishReason::StopToken && session.terminal(),
              "EOS finishes the turn");
        check(session.reasoning_tokens() == reasoning.size(), "reasoning tokens exclude the close");
    }
    for (const bool thinking : {true, false}) {
        ninfer::StopPolicy stop;
        stop.publish_stop_token = true;
        stop.strings.push_back(ninfer::StopString{.text = "</think>"});
        stop.strings.push_back(ninfer::StopString{.text = "Hello there"});
        auto session = frontend.make_output_session(
            frontend.prepare_tokens(thinking ? thinking_prompt : chat_prompt), stop, {});
        if (thinking) {
            const Published framing = run(session, close);
            check(framing.finish == ninfer::FinishReason::None && framing.reasoning.empty() &&
                      framing.content.empty() && !session.in_reasoning() && !session.terminal(),
                  "the reasoning close changes channels without ending the turn");
        }
        const auto first = root_mask(session);
        check(admits(first, fi::kEosToken) && !admits(first, fi::kThinkCloseToken),
              thinking ? "a second close immediately after reasoning is masked"
                       : "a thinking-disabled turn masks the close as its first token");
        const Published whitespace = run_masked(session, tokenizer->encode_trusted(" \t\n\u3000"));
        check(whitespace.content == " \t\n\u3000" &&
                  !admits(root_mask(session), fi::kThinkCloseToken),
              "whitespace alone does not admit the close");

        const Tokens draft = concat({Tokens{0}, content});
        std::vector<std::int32_t> parents(draft.size());
        std::iota(parents.begin(), parents.end(), -1);
        std::vector<std::uint32_t> draft_masks(draft.size() * first.size());
        session.fill_token_masks(draft, parents, draft_masks);
        const std::span<const std::uint32_t> masks(draft_masks);
        check(tokenizer->token_bytes(content.front()) == "Hello" &&
                  !admits(masks.subspan(first.size(), first.size()), fi::kThinkCloseToken) &&
                  admits(masks.last(first.size()), fi::kThinkCloseToken),
              "a held stop-string prefix does not admit the close until its text is visible");

        const Tokens round  = concat({content, close, content});
        const auto decision = session.preview(round, 1000, ninfer::FinishReason::OutputLimit);
        const auto channels = session.preview_token_channels();
        check(decision.finish_reason == ninfer::FinishReason::StopToken &&
                  decision.accepted_tokens == content.size() + 1 &&
                  channels.size() == decision.accepted_tokens && !channels.back(),
              "the content close commits once, with no logprob channel or speculative suffix");
        std::string text;
        for (const auto& delta : session.commit_preview()) { text += delta.text; }
        check(session.terminal() && text == "Hello world, done.",
              "the content close stops the turn without publishing its spelling");
    }
    {
        ninfer::StopPolicy stop;
        stop.strings.push_back(ninfer::StopString{.text = "world"});
        auto session = frontend.make_output_session(frontend.prepare_tokens(chat_prompt), stop, {});
        const Published out = run(session, concat({content, close}));
        check(out.finish == ninfer::FinishReason::StopString && out.content == "Hello ",
              "a content stop string cuts the text: '" + out.content + "'");
    }
    {
        ninfer::OutputOptions output;
        output.thinking_token_budget = 2;
        auto session =
            frontend.make_output_session(frontend.prepare_tokens(thinking_prompt), {}, output);
        const Published before = run(session, Tokens(reasoning.begin(), reasoning.begin() + 2));
        check(before.finish == ninfer::FinishReason::None && session.has_token_masks() &&
                  session.reasoning_limit_forced_close_token() == fi::kThinkCloseToken,
              "the budget forces the close after two reasoning tokens");
        std::vector<std::uint32_t> words((ds::kFrontendTokenDomain + 31) / 32);
        const std::array<ninfer::TokenId, 1> root{0};
        const std::array<std::int32_t, 1> parent{-1};
        session.fill_token_masks(root, parent, words);
        std::uint32_t set = 0;
        for (const std::uint32_t word : words) { set += std::popcount(word); }
        const auto at = static_cast<std::size_t>(fi::kThinkCloseToken);
        check(set == 1 && (words[at / 32] >> (at % 32) & 1U) != 0,
              "the forced mask admits only the close");
        bool crossed = false;
        try {
            static_cast<void>(session.preview(std::span(&reasoning[2], 1), 1000,
                                              ninfer::FinishReason::OutputLimit));
        } catch (const std::logic_error&) { crossed = true; }
        check(crossed, "a reasoning token past the budget is rejected");
        static_cast<void>(run(session, close));
        const ninfer::ReasoningLimitStats stats = session.reasoning_limit_stats();
        check(stats.forced_closes == 1 && stats.used_tokens == 2 && stats.limit_reached &&
                  !session.in_reasoning() && !admits(root_mask(session), fi::kThinkCloseToken),
              "the forced close ends reasoning and is counted, but does not admit another");
    }
    {
        // With model stops disabled, EOS is an ordinary generated token: it publishes no text and
        // the turn continues, whether it arrives in a round of its own or inside a multi-token
        // (speculative) round.
        ninfer::StopPolicy stop;
        stop.include_model_defaults = false;
        auto single = frontend.make_output_session(frontend.prepare_tokens(chat_prompt), stop, {});
        check(single.suppressed_reasoning_end_token() == fi::kThinkCloseToken,
              "disabling model stops without an explicit close stop suppresses the content close");
        const Published one = run(single, concat({content, eos, content}));
        check(one.finish == ninfer::FinishReason::None && !single.terminal() &&
                  one.content == "Hello world, done.Hello world, done.",
              "a disabled EOS continues the turn: '" + one.content + "'");
        auto chained = frontend.make_output_session(frontend.prepare_tokens(chat_prompt), stop, {});
        const Tokens round = concat({content, eos, content});
        const ninfer::runtime::OutputDecision decision =
            chained.preview(round, 1000, ninfer::FinishReason::OutputLimit);
        const auto channels = chained.preview_token_channels();
        check(channels.size() == round.size() && !channels[content.size()].has_value(),
              "a disabled EOS takes one channel entry and publishes to none");
        std::string text;
        for (const ninfer::OutputDelta& delta : chained.commit_preview()) { text += delta.text; }
        check(decision.accepted_tokens == round.size() && !decision.finished() &&
                  text == "Hello world, done.Hello world, done.",
              "a disabled EOS inside one round continues the turn: '" + text + "'");
    }
    constrained_output(frontend, *tokenizer);
    generation_recovery(
        frontend, *tokenizer,
        R"({"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer","minimum":1}},"required":["path"]}}})");
    system_prefix(frontend);
    turn_frontier(frontend, *tokenizer);
    xhigh_effort(frontend);
    if (failures == 0) { std::cout << "PASS\n"; }
    return failures == 0 ? 0 : 1;
}
