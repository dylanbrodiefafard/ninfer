#include "targets/qwen3_6/impl/frontend/token_grammar.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen3_6::frontend_internal {
namespace {
using Json = nlohmann::ordered_json;

// Qwen closes reasoning with </think> and two framing line feeds. A tool envelope belongs to the
// content/call phase; without excluding its opener, the model could rehearse complete calls
// indefinitely inside reasoning, where they must never be published as calls.
runtime::grammar::ReasoningPrologue qwen_reasoning_prologue() {
    return {.close = runtime::grammar::TextReasoningClose{.close         = "</think>",
                                                          .tool_excludes = {"<tool_call"}},
            .framing_line_feeds = 2};
}

} // namespace

TokenGrammarCompiler::TokenGrammarCompiler(std::shared_ptr<const Tokenizer> tokenizer)
    : compiler_(kTokenDomain, [tokenizer = std::move(tokenizer)] {
          runtime::grammar::GrammarVocabulary vocabulary;
          vocabulary.token_bytes.resize(kTokenDomain);
          for (std::size_t id = 0; id < kTokenDomain; ++id) {
              if (tokenizer->is_valid_token(static_cast<int>(id))) {
                  vocabulary.token_bytes[id] = tokenizer->decode_token_bytes(static_cast<int>(id));
              }
          }
          vocabulary.stop_token_ids = tokenizer->default_stop_token_ids();
          return vocabulary;
      }) {}

std::shared_ptr<const TokenGrammarData>
TokenGrammarCompiler::compile(std::span<const std::string> tools, bool starts_in_reasoning,
                              const std::optional<OutputConstraint>& constraint) {
    if (tools.empty() && !constraint) { return {}; }
    if (!tools.empty() && constraint) {
        throw RequestError(RequestErrorKind::InvalidOutputConstraint,
                           "output constraints cannot be combined with tools");
    }
    std::optional<runtime::grammar::ReasoningPrologue> prologue;
    if (starts_in_reasoning) { prologue = qwen_reasoning_prologue(); }
    if (constraint) { return compiler_.compile_response(*constraint, prologue); }

    std::vector<runtime::grammar::ToolDefinition> definitions;
    auto tags = Json::array();
    std::set<std::string> names;
    for (const auto& text : tools) {
        auto definition  = runtime::grammar::parse_tool_declaration(text);
        const auto& name = definition.name;
        if (name.empty() || name.find_first_of("<>\r\n") != std::string::npos ||
            !names.insert(name).second) {
            throw RequestError(RequestErrorKind::InvalidToolSchema,
                               "invalid or duplicate tool name: " + name);
        }
        tags.push_back(Json{{"type", "tag"},
                            {"begin", "<tool_call>\n<function=" + name + ">\n"},
                            {"content", Json{{"type", "json_schema"},
                                             {"style", "qwen_xml"},
                                             {"any_order", true},
                                             {"json_schema", definition.parameters}}},
                            {"end", "\n</function>\n</tool_call>"}});
        definitions.push_back(std::move(definition));
    }
    // After a complete call, triggered_tags returns to free text. Reserve protocol prefixes, not
    // only complete tags: otherwise malformed variants such as </invoke\n or </function = null>
    // escape as "prose". Exclusions apply only to the dispatch/free-text region, not to
    // schema-constrained argument values or to a call's actual closing frame. The captured legacy
    // </invoke> tail is also protocol debris, not a supported Qwen invocation envelope.
    Json dispatch{{"type", "triggered_tags"},
                  {"triggers", {"<tool_call"}},
                  {"tags", tags},
                  {"excludes",
                   {"</invoke", "</parameter", "</function", "</tool_call", "<invoke", "<parameter",
                    "<function", "</think>"}}};
    return compiler_.compile_tools(std::move(definitions), std::move(dispatch), prologue);
}

std::shared_ptr<const TokenGrammarData> TokenGrammarCompiler::compile_tool_free() {
    return compiler_.compile_tool_free({"<tool_call", "</tool_call", "<invoke", "</invoke",
                                        "<function", "</function", "<parameter", "</parameter",
                                        "<think>", "</think>"});
}

} // namespace ninfer::targets::qwen3_6::frontend_internal

namespace ninfer::targets::qwen3_6 {
namespace {
using Json = nlohmann::ordered_json;

std::string_view trim_parameter(std::string_view text) {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) {
        text.remove_prefix(1);
    }
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
        text.remove_suffix(1);
    }
    return text;
}

Json parse_parameter_json(std::string_view text) {
    // nlohmann otherwise overwrites duplicate object keys before the grammar
    // sees the serialized value. Preserve the raw-string alternative, but do
    // not let this lossy parse turn invalid nested JSON into a valid argument.
    std::vector<std::set<std::string>> objects;
    bool duplicate    = false;
    const auto result = Json::parse(
        text,
        [&](int, Json::parse_event_t event, Json& value) {
            if (event == Json::parse_event_t::object_start) { objects.emplace_back(); }
            if (event == Json::parse_event_t::key &&
                !objects.back().insert(value.get<std::string>()).second) {
                duplicate = true;
            }
            if (event == Json::parse_event_t::object_end) { objects.pop_back(); }
            return true;
        },
        false);
    return duplicate ? Json(Json::value_t::discarded) : result;
}

} // namespace

std::optional<ToolCall> decode_tool_call(const TokenGrammarData& grammar, std::string_view text) {
    const auto& definitions = grammar.definitions;
    auto consume            = [&](std::string_view literal) {
        if (!text.starts_with(literal)) { return false; }
        text.remove_prefix(literal.size());
        return true;
    };
    text = trim_parameter(text);
    if (!consume("<tool_call>")) { return std::nullopt; }
    text = trim_parameter(text);
    if (!consume("<function=")) { return std::nullopt; }
    auto end = text.find('>');
    if (end == std::string_view::npos) { return std::nullopt; }
    const std::string name(text.substr(0, end));
    auto definition = std::find_if(
        definitions.begin(), definitions.end(),
        [&](const runtime::grammar::ToolDefinition& item) { return item.name == name; });
    if (definition == definitions.end()) { return std::nullopt; }
    text.remove_prefix(end + 1);
    // Qwen strings are raw; other values use JSON. The compiled argument
    // grammar resolves types and ambiguous literal delimiters together. A raw
    // string may contain "</parameter>", so a lexical first-close parser is
    // insufficient even when generation obeyed its declared schema.
    xgrammar::GrammarMatcher validator(*definition->arguments_validator, std::nullopt, true);
    if (!validator.AcceptString("{")) { return std::nullopt; }
    std::set<std::string> keys;
    auto decode = [&](auto&& self, std::string_view remaining, xgrammar::GrammarMatcher matcher,
                      std::string serialized, std::size_t count) -> std::optional<ToolCall> {
        remaining                                 = trim_parameter(remaining);
        constexpr std::string_view function_close = "</function>";
        constexpr std::string_view tool_close     = "</tool_call>";
        if (remaining.starts_with(function_close)) {
            remaining = trim_parameter(remaining.substr(function_close.size()));
            if (!remaining.starts_with(tool_close) ||
                !trim_parameter(remaining.substr(tool_close.size())).empty() ||
                !matcher.AcceptString("}") || !matcher.IsCompleted()) {
                return std::nullopt;
            }
            serialized += '}';
            return ToolCall{.id = {}, .name = name, .arguments_json = std::move(serialized)};
        }
        constexpr std::string_view parameter_open  = "<parameter=";
        constexpr std::string_view parameter_close = "</parameter>";
        if (!remaining.starts_with(parameter_open)) { return std::nullopt; }
        remaining.remove_prefix(parameter_open.size());
        const auto key_end = remaining.find('>');
        if (key_end == 0 || key_end == std::string_view::npos) { return std::nullopt; }
        const std::string key(remaining.substr(0, key_end));
        if (keys.contains(key)) { return std::nullopt; }
        remaining.remove_prefix(key_end + 1);
        const auto prefix = (count ? "," : "") + Json(key).dump() + ":";
        if (!matcher.AcceptString(prefix)) { return std::nullopt; }
        serialized += prefix;
        keys.insert(key);
        for (auto close = remaining.find(parameter_close); close != std::string_view::npos;
             close      = remaining.find(parameter_close, close + parameter_close.size())) {
            auto raw = remaining.substr(0, close);
            // Only the two canonical framing LFs are removed; string whitespace
            // and embedded XML-looking text remain data.
            if (raw.size() < 2 || raw.front() != '\n' || raw.back() != '\n') { continue; }
            raw.remove_prefix(1);
            raw.remove_suffix(1);
            const auto parsed = parse_parameter_json(raw);
            for (int interpretation = 0; interpretation < 2; ++interpretation) {
                if (interpretation && (parsed.is_discarded() || parsed == Json(raw))) { continue; }
                const auto value = interpretation ? parsed.dump() : Json(raw).dump();
                auto candidate   = matcher.Fork();
                if (candidate.AcceptString(value)) {
                    if (auto call = self(self, remaining.substr(close + parameter_close.size()),
                                         std::move(candidate), serialized + value, count + 1)) {
                        return call;
                    }
                }
            }
        }
        keys.erase(key);
        return std::nullopt;
    };
    return decode(decode, text, std::move(validator), "{", 0);
}

} // namespace ninfer::targets::qwen3_6
