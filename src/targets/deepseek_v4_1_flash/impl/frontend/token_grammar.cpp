#include "targets/deepseek_v4_1_flash/impl/frontend/token_grammar.h"

#include "targets/deepseek_v4_1_flash/impl/frontend/chat_encoding.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal {
namespace {

using Json = nlohmann::ordered_json;

constexpr std::string_view kBlockOpen = "\n\n<｜DSML｜ calls>\n";
// The opener's prefix through its first reserved string: once free text reaches it, only the
// opener may follow, so no other DSML markup escapes through a partial opener.
constexpr std::string_view kBlockTrigger = "\n\n<｜DSML｜";
constexpr std::string_view kBlockClose   = "\n</｜DSML｜ calls>";

// Whitespace a JSON parameter value may hold per gap, the response documents' bound.
constexpr int kMaxGapCharacters = 65;

runtime::grammar::ReasoningPrologue reasoning_prologue(std::uint32_t framing_line_feeds) {
    return {.close = runtime::grammar::TokenReasoningClose{.close         = kThinkCloseToken,
                                                           .excluded      = {kEosToken},
                                                           .tool_excluded = {kDsmlToken}},
            .framing_line_feeds = framing_line_feeds};
}

// The wire grammar escapes U+FF5C even in JSON keys and literals. Restore that single
// spelling for the existing JSON validator without rewriting number lexemes or confusing
// a literal backslash followed by "uff5c" with a Unicode escape.
std::string restore_dsml_bars(std::string_view json) {
    std::string result;
    result.reserve(json.size());
    while (!json.empty()) {
        const std::size_t escape = json.find('\\');
        result.append(json.substr(0, escape));
        if (escape == std::string_view::npos) { break; }
        json.remove_prefix(escape);
        if (json.size() >= 6 && json.starts_with("\\u") && (json[2] == 'f' || json[2] == 'F') &&
            (json[3] == 'f' || json[3] == 'F') && json[4] == '5' &&
            (json[5] == 'c' || json[5] == 'C')) {
            result.append("｜");
            json.remove_prefix(6);
        } else {
            const auto length = std::min<std::size_t>(2, json.size());
            result.append(json.substr(0, length));
            json.remove_prefix(length);
        }
    }
    return result;
}

} // namespace

TokenGrammarCompiler::TokenGrammarCompiler(std::shared_ptr<const Tokenizer> tokenizer)
    : compiler_(kTokenDomain,
                [tokenizer = std::move(tokenizer)] { return tokenizer->grammar_vocabulary(); }) {}

std::shared_ptr<const TokenGrammarData>
TokenGrammarCompiler::compile(std::span<const std::string> tools, bool starts_in_reasoning,
                              const std::optional<OutputConstraint>& constraint) {
    if (tools.empty() && !constraint) { return {}; }
    if (!tools.empty() && constraint) {
        throw RequestError(RequestErrorKind::InvalidOutputConstraint,
                           "output constraints cannot be combined with tools");
    }
    if (constraint) {
        const auto prologue = starts_in_reasoning
                                  ? std::optional(reasoning_prologue(kResponseFramingLineFeeds))
                                  : std::nullopt;
        return compiler_.compile_response(*constraint, prologue);
    }

    std::vector<runtime::grammar::ToolDefinition> definitions;
    auto invokes = Json::array();
    std::set<std::string> names;
    for (const std::string& text : tools) {
        runtime::grammar::ToolDefinition definition = runtime::grammar::parse_tool_declaration(
            text, runtime::grammar::ToolFormatAssertions::ValidateOnCompletion);
        // Calls carry the name the prompt declares, qualified by the declaration's namespace.
        try {
            definition.name = declared_tool_name(text);
        } catch (const std::invalid_argument& error) {
            throw RequestError(RequestErrorKind::InvalidToolSchema, error.what());
        }
        const std::string& name = definition.name;
        // The parser reads a name up to its closing quote and the line feed after it.
        if (name.empty() || name.find_first_of("\"\r\n") != std::string::npos ||
            name.find("｜DSML｜") != std::string::npos || !names.insert(name).second) {
            throw RequestError(RequestErrorKind::InvalidToolSchema,
                               "invalid or duplicate tool name: " + name);
        }
        invokes.push_back(Json{{"type", "tag"},
                               {"begin", "<｜DSML｜ invoke name=\"" + name + "\">\n"},
                               {"content", Json{{"type", "json_schema"},
                                                {"style", "deepseek_xml"},
                                                {"any_order", true},
                                                {"max_whitespace_cnt", kMaxGapCharacters},
                                                {"json_schema", definition.parameters}}},
                               {"end", "</｜DSML｜ invoke>"}});
        definitions.push_back(std::move(definition));
    }
    const Json block{{"type", "tag"},
                     {"begin", std::string(kBlockOpen)},
                     {"content", Json{{"type", "tags_with_separator"},
                                      {"tags", std::move(invokes)},
                                      {"separator", "\n"},
                                      {"at_least_one", true}}},
                     {"end", std::string(kBlockClose)}};
    // The trigger takes precedence over the "<｜DSML｜" exclusion it ends with. After the block
    // only the end of the turn follows, as `encoding.py` parses it.
    Json dispatch{{"type", "triggered_tags"},
                  {"triggers", {std::string(kBlockTrigger)}},
                  {"tags", {block}},
                  {"excludes", {"<｜DSML｜", "</｜DSML｜", "</think>"}},
                  {"stop_after_first", true}};
    const auto prologue = starts_in_reasoning ? std::optional(reasoning_prologue(0)) : std::nullopt;
    return compiler_.compile_tools(std::move(definitions), std::move(dispatch), prologue);
}

std::shared_ptr<const TokenGrammarData> TokenGrammarCompiler::compile_tool_free() {
    return compiler_.compile_tool_free({"<｜DSML｜", "</｜DSML｜", "<think>", "</think>"});
}

bool valid_tool_arguments(const TokenGrammarData& grammar, std::string_view name,
                          std::string_view arguments_json) {
    const auto definition = std::find_if(
        grammar.definitions.begin(), grammar.definitions.end(),
        [&](const runtime::grammar::ToolDefinition& item) { return item.name == name; });
    if (definition == grammar.definitions.end() || !definition->arguments_validator) {
        return false;
    }
    xgrammar::GrammarMatcher validator(*definition->arguments_validator, std::nullopt, true);
    return validator.AcceptString(restore_dsml_bars(arguments_json)) && validator.IsCompleted();
}

} // namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal
