#include "targets/deepseek_v4_1_flash/impl/frontend/token_grammar.h"

#include "targets/deepseek_v4_1_flash/impl/frontend/chat_encoding.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <syncstream>
#include <utility>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal {
namespace {

using Json = nlohmann::ordered_json;

constexpr std::string_view kBlockClose = "\n</｜DSML｜ calls>";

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

// The structural matcher sees original number lexemes. The walker only decodes JSON keys
// and string values, using the byte ranges of the already parsed argument document.
struct Value {
    std::string_view wire;
    std::string decoded;
    std::map<std::string, Value, std::less<>> properties;
    std::vector<Value> items;
};

void skip_space(std::string_view& text) {
    text.remove_prefix(std::min(text.size(), text.find_first_not_of(" \r\n\t")));
}

std::string read_string(std::string_view& text) {
    std::size_t end = 1;
    while (text[end] != '"') { end += text[end] == '\\' ? 2 : 1; }
    auto decoded = Json::parse(text.substr(0, end + 1)).get<std::string>();
    text.remove_prefix(end + 1);
    return decoded;
}

Value read_value(std::string_view& text) {
    skip_space(text);
    const auto start = text;
    Value value;
    switch (text.front()) {
    case '"':
        value.decoded = read_string(text);
        break;
    case '{':
    case '[': {
        const bool object = text.front() == '{';
        const char close  = object ? '}' : ']';
        text.remove_prefix(1);
        skip_space(text);
        while (text.front() != close) {
            if (object) {
                auto key = read_string(text);
                skip_space(text);
                text.remove_prefix(1); // Colon.
                value.properties.insert_or_assign(std::move(key), read_value(text));
            } else {
                value.items.push_back(read_value(text));
            }
            skip_space(text);
            if (text.front() != ',') { break; }
            text.remove_prefix(1);
            skip_space(text);
        }
        text.remove_prefix(1);
        break;
    }
    default:
        text.remove_prefix(std::min(text.size(), text.find_first_of(",}] \r\n\t")));
        break;
    }
    value.wire = start.substr(0, start.size() - text.size());
    return value;
}

bool matches(const xgrammar::CompiledGrammar& grammar, std::string_view value) {
    xgrammar::GrammarMatcher matcher(grammar, std::nullopt, true);
    return matcher.AcceptString(std::string(value)) && matcher.IsCompleted();
}

// Visit only schema nodes, not arbitrary JSON values inside const/enum/annotations.
void schema_children(auto& schema, const auto& visit) {
    for (const char* key : {"properties", "$defs", "definitions", "prefixItems", "anyOf"}) {
        if (auto it = schema.find(key); it != schema.end()) {
            for (auto& child : *it) { visit(child); }
        }
    }
    for (const char* key : {"additionalProperties", "items"}) {
        if (auto it = schema.find(key); it != schema.end()) { visit(*it); }
    }
}

bool has_assertions(const Json& schema) {
    if (!schema.is_object()) { return false; }
    bool found = schema.contains("pattern") || schema.contains("format") ||
                 schema.contains("minLength") || schema.contains("maxLength");
    schema_children(schema, [&](const Json& child) { found |= has_assertions(child); });
    return found;
}

constexpr std::string_view kBranchRoot = "#/$defs/ninfer_root";

void structural_schema(Json& schema, bool wrap_refs = false) {
    if (!schema.is_object()) { return; }
    for (const char* key : {"pattern", "format", "minLength", "maxLength"}) { schema.erase(key); }
    if (wrap_refs && schema.contains("$ref")) {
        const auto ref = schema["$ref"].get<std::string>();
        schema["$ref"] = std::string(kBranchRoot) + ref.substr(1);
    }
    schema_children(schema, [&](Json& child) { structural_schema(child, wrap_refs); });
}

// XGrammar drops regex anchors. Lower top-level alternatives to whole-value matches
// with explicit search padding, or strip the boundary anchors of one enclosing group.
// Reject any assertion that neither transformation can account for.
std::string decoded_pattern(std::string_view pattern) {
    constexpr std::string_view any = R"([\s\S]*)";
    std::string result;
    std::size_t start = 0, depth = 0;
    bool in_class = false, end_anchor = false;
    std::size_t group_body = 1;
    if (pattern.starts_with("(?:")) {
        group_body = 3;
    } else if (pattern.starts_with("(?<") && !pattern.starts_with("(?<=") &&
               !pattern.starts_with("(?<!")) {
        const auto name_end = pattern.find('>', 3);
        if (name_end != std::string_view::npos) { group_body = name_end + 1; }
    }
    const bool grouped =
        pattern.starts_with('(') && group_body < pattern.size() && pattern[group_body] == '^';
    const auto reject_anchor = [] {
        throw std::runtime_error(
            "unsupported pattern anchor: expected a top-level alternative boundary or "
            "the opening ^ and closing $ of a single unquantified group");
    };
    const auto append_branch = [&](std::size_t end) {
        auto branch = pattern.substr(start, end - start);
        if (branch.starts_with('^')) {
            branch.remove_prefix(1);
        } else {
            result.append(any);
        }
        if (end_anchor) { branch.remove_suffix(1); }
        if (!branch.empty()) { result.append("(?:").append(branch).append(")"); }
        if (!end_anchor) { result.append(any); }
    };
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        if (c == '|' && !in_class && depth == 0) {
            append_branch(i);
            result.push_back('|');
            start = i + 1;
        }
        if (grouped && !in_class && c == ')' && depth == 1 &&
            (!end_anchor || i + 1 != pattern.size())) {
            reject_anchor();
        }
        end_anchor = c == '$' && !in_class;
        if (end_anchor) {
            const auto suffix = pattern.substr(i + 1);
            if (grouped ? depth != 1 || suffix != ")"
                        : depth != 0 || (!suffix.empty() && !suffix.starts_with('|'))) {
                reject_anchor();
            }
        } else if (c == '^' && !in_class &&
                   (grouped ? depth != 1 || i != group_body : depth != 0 || i != start)) {
            reject_anchor();
        }
        if (c == '\\') {
            if (++i == pattern.size()) { throw std::runtime_error("unfinished pattern escape"); }
        } else if (in_class) {
            in_class = c != ']';
        } else if (c == '[') {
            in_class = true;
        } else if (c == '(') {
            ++depth;
        } else if (c == ')') {
            if (depth == 0) { throw std::runtime_error("unmatched pattern parenthesis"); }
            --depth;
        }
    }
    if (in_class || depth != 0) { throw std::runtime_error("unclosed pattern class or group"); }
    if (grouped) {
        const auto body = pattern.substr(group_body + 1, pattern.size() - group_body - 3);
        return std::string(pattern.substr(0, group_body)).append(body).append(")");
    }
    append_branch(pattern.size());
    return result;
}

struct Node {
    std::optional<xgrammar::CompiledGrammar> pattern;
    std::optional<xgrammar::CompiledGrammar> format_matcher;
    std::string format;
    std::optional<std::size_t> min_length;
    std::optional<std::size_t> max_length;
    std::optional<std::size_t> ref;
    std::map<std::string, std::size_t, std::less<>> properties;
    std::optional<std::size_t> additional;
    std::vector<std::size_t> prefix_items;
    std::optional<std::size_t> items;
    std::vector<std::pair<xgrammar::CompiledGrammar, std::size_t>> branches;
};

class Assertions {
public:
    Assertions(const runtime::grammar::ToolDefinition& definition,
               xgrammar::GrammarCompiler& compiler) {
        const auto& schema = definition.parameters;
        if (!has_assertions(schema)) { return; }
        auto wrapped = schema;
        structural_schema(wrapped, true);
        std::map<const Json*, std::size_t> seen;
        std::vector<std::pair<const Json*, std::string_view>> definitions;
        const auto regex = [&](const Json& pattern, std::string_view parameter) {
            try {
                return decoded_pattern(pattern.get_ref<const std::string&>());
            } catch (const std::runtime_error& error) {
                throw std::runtime_error(
                    "tool '" + definition.name + "' parameter '" +
                    std::string(parameter.empty() ? "<arguments>" : parameter) +
                    "': " + error.what());
            }
        };
        const auto compile = [&](auto&& self, const Json& current,
                                 std::string_view parameter) -> std::size_t {
            if (const auto it = seen.find(&current); it != seen.end()) { return it->second; }
            const auto index = nodes_.size();
            seen.emplace(&current, index);
            nodes_.emplace_back();
            if (!current.is_object()) { return index; }
            for (const char* key : {"$defs", "definitions"}) {
                if (const auto defs = current.find(key); defs != current.end()) {
                    for (const auto& child : *defs) { definitions.emplace_back(&child, parameter); }
                }
            }
            Node node;
            if (current.contains("pattern")) {
                node.pattern = compiler.CompileGrammar(
                    xgrammar::Grammar::FromRegex(regex(current["pattern"], parameter)));
            } else if (current.contains("format")) {
                node.format         = current["format"].get<std::string>();
                node.format_matcher = compiler.CompileGrammar(xgrammar::Grammar::FromRegex(
                    xgrammar::Grammar::DecodedJSONFormatPattern(node.format).value()));
            }
            if (current.contains("minLength")) {
                node.min_length = current["minLength"].get<std::size_t>();
            }
            if (current.contains("maxLength")) {
                node.max_length = current["maxLength"].get<std::size_t>();
            }
            if (current.contains("$ref")) {
                const auto ref = current["$ref"].get<std::string>();
                node.ref = self(self, schema.at(Json::json_pointer(ref.substr(1))), parameter);
            }
            if (current.contains("properties")) {
                for (const auto& [key, child] : current["properties"].items()) {
                    node.properties.emplace(key,
                                            self(self, child, parameter.empty() ? key : parameter));
                }
            }
            if (current.contains("additionalProperties")) {
                node.additional = self(self, current["additionalProperties"],
                                       parameter.empty() ? "*" : parameter);
            }
            if (current.contains("prefixItems")) {
                for (const auto& child : current["prefixItems"]) {
                    node.prefix_items.push_back(self(self, child, parameter));
                }
            }
            if (current.contains("items")) { node.items = self(self, current["items"], parameter); }
            if (current.contains("anyOf")) {
                for (const auto& branch : current["anyOf"]) {
                    auto shape = branch;
                    structural_schema(shape, true);
                    // The branch retains its reference scope even when matched as a standalone
                    // value. Test it with the same converter as the root structural matcher.
                    if (shape.is_boolean()) {
                        if (!shape.get<bool>()) { continue; }
                        shape = Json::object();
                    }
                    shape["$defs"]["ninfer_root"] = wrapped;
                    node.branches.emplace_back(
                        compiler.CompileGrammar(xgrammar::Grammar::FromJSONSchema(
                            shape.dump(), true, std::nullopt, std::nullopt, false, std::nullopt,
                            false, true, true)),
                        self(self, branch, parameter));
                }
            }
            nodes_[index] = std::move(node);
            return index;
        };
        (void)compile(compile, schema, {});
        // Check anchors in unused definitions too, without compiling their matchers.
        // Referenced definitions were checked above in the context of their owning parameter.
        const auto check_unused = [&](auto&& self, const Json& current,
                                      std::string_view parameter) -> void {
            if (!current.is_object() || seen.contains(&current)) { return; }
            if (const auto pattern = current.find("pattern"); pattern != current.end()) {
                (void)regex(*pattern, parameter);
            }
            schema_children(current, [&](const Json& child) { self(self, child, parameter); });
        };
        for (const auto& [schema_node, parameter] : definitions) {
            check_unused(check_unused, *schema_node, parameter);
        }
    }

    [[nodiscard]] std::optional<ArgumentError> check(std::string_view wire) const {
        if (nodes_.empty()) { return {}; }
        const Value value = read_value(wire);
        std::vector<std::pair<std::size_t, const Value*>> stack;
        return check_node(0, value, {}, stack);
    }

private:
    using Visit = std::pair<std::size_t, const Value*>;

    [[nodiscard]] std::optional<ArgumentError> check_node(std::size_t index, const Value& value,
                                                          std::string_view parameter,
                                                          std::vector<Visit>& stack) const {
        const auto error = [&](std::string detail) {
            return ArgumentError{
                .parameter = std::string(parameter), .detail = std::move(detail), .deferred = true};
        };
        const auto& node = nodes_[index];
        if (value.wire.front() == '"') {
            if (node.pattern && !matches(*node.pattern, value.decoded)) {
                return error("decoded string fails pattern");
            }
            if (node.format_matcher && !matches(*node.format_matcher, value.decoded)) {
                return error("decoded string fails format " + node.format);
            }
            if (node.min_length || node.max_length) {
                const auto scalars = static_cast<std::size_t>(
                    std::count_if(value.decoded.begin(), value.decoded.end(),
                                  [](unsigned char byte) { return (byte & 0xc0U) != 0x80U; }));
                if (node.min_length && scalars < *node.min_length) {
                    return error("decoded string is shorter than minLength");
                }
                if (node.max_length && scalars > *node.max_length) {
                    return error("decoded string is longer than maxLength");
                }
            }
        }
        if (node.ref) {
            const Visit visit{index, &value};
            if (std::ranges::find(stack, visit) != stack.end()) {
                return error("reference recurs without consuming an argument value");
            }
            stack.push_back(visit);
            auto failure = check_node(*node.ref, value, parameter, stack);
            stack.pop_back();
            return failure;
        }
        if (!node.branches.empty()) {
            std::optional<ArgumentError> rejection;
            for (const auto& [shape, branch] : node.branches) {
                if (!matches(shape, value.wire)) { continue; }
                auto failure = check_node(branch, value, parameter, stack);
                if (!failure) { return {}; }
                rejection = std::move(failure);
            }
            return rejection ? std::move(*rejection) : error("no matching anyOf branch");
        }
        for (const auto& [key, child] : value.properties) {
            const auto property = node.properties.find(key);
            const auto sub = property != node.properties.end() ? std::optional(property->second)
                                                               : node.additional;
            if (sub) {
                if (auto failure =
                        check_node(*sub, child, parameter.empty() ? key : parameter, stack)) {
                    return failure;
                }
            }
        }
        for (std::size_t i = 0; i < value.items.size(); ++i) {
            const auto sub =
                i < node.prefix_items.size() ? std::optional(node.prefix_items[i]) : node.items;
            if (sub) {
                if (auto failure = check_node(*sub, value.items[i], parameter, stack)) {
                    return failure;
                }
            }
        }
        return {};
    }

    std::vector<Node> nodes_;
};

// Describe the same schema traversal used by the mask, following references at their use
// site; recursive schemas stop at the first back-edge.
void describe_schema(Json& out, const Json& schema, const Json& root, const std::string& path,
                     bool raw_parameter, std::vector<const Json*> refs) {
    if (!schema.is_object()) { return; }
    if (std::ranges::find(refs, &schema) != refs.end()) { return; }
    refs.push_back(&schema);
    for (const auto& [key, value] : schema.items()) {
        if (key == "properties") {
            for (const auto& [name, child] : value.items()) {
                describe_schema(out, child, root, std::string(path).append(".").append(name),
                                path.empty(), refs);
            }
        } else if (key == "additionalProperties") {
            if (value != Json(false)) { out[path + ".*"]["uniqueName"] = "deferred"; }
            describe_schema(out, value, root, path + ".*", path.empty(), refs);
        } else if (key == "items") {
            describe_schema(out, value, root, path + "[]", false, refs);
        } else if (key == "prefixItems" || key == "anyOf") {
            for (std::size_t i = 0; i < value.size(); ++i) {
                const auto branch =
                    path + (key == "anyOf" ? "/anyOf/" : "/prefixItems/") + std::to_string(i);
                describe_schema(out, value[i], root, branch, key == "anyOf" && raw_parameter, refs);
            }
        } else if (key == "$ref") {
            const auto ref = value.get<std::string>();
            describe_schema(out, root.at(Json::json_pointer(ref.substr(1))), root, path,
                            raw_parameter, refs);
        } else if (key == "pattern" || key == "format") {
            out[path][key] = "deferred";
        } else if (key == "minLength" || key == "maxLength") {
            const bool bounded_raw = schema.contains("maxLength") && schema["maxLength"] <= 16;
            out[path][key] = !raw_parameter || bounded_raw || (key == "minLength" && value <= 1)
                                 ? "online"
                             : key == "minLength" ? "online nonempty; deferred full bound"
                                                  : "deferred";
        } else if (key == "type" || key == "required" || key == "enum" || key == "const" ||
                   key == "minimum" || key == "maximum" || key == "exclusiveMinimum" ||
                   key == "exclusiveMaximum" || key == "minItems" || key == "maxItems" ||
                   key == "minProperties" || key == "maxProperties") {
            out[path][key] = "online";
        }
    }
}

} // namespace

struct ToolCompletion {
    std::vector<Assertions> assertions;
};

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
        return std::make_shared<const TokenGrammarData>(
            TokenGrammarData{compiler_.compile_response(*constraint, prologue), {}});
    }

    const std::scoped_lock lock(mutex_);
    const bool cached_set = std::ranges::equal(tools, tools_);
    auto& cached          = tool_grammars_.at(starts_in_reasoning ? 1 : 0);
    if (cached_set && cached) { return cached; }
    auto completion =
        cached_set ? tool_grammars_.at(starts_in_reasoning ? 0 : 1)->completion : nullptr;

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
                     {"begin", std::string(kBlockOpen) + ">\n"},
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
    Json description    = Json::object();
    if (!completion) {
        auto plan = std::make_shared<ToolCompletion>();
        xgrammar::GrammarCompiler bytes(xgrammar::TokenizerInfo({}, xgrammar::VocabType::RAW, 0), 1,
                                        false);
        try {
            for (const auto& definition : definitions) {
                plan->assertions.emplace_back(definition, bytes);
                describe_schema(description[definition.name], definition.parameters,
                                definition.parameters, {}, false, {});
            }
        } catch (const Json::exception& error) {
            throw RequestError(RequestErrorKind::InvalidToolSchema, error.what());
        } catch (const std::runtime_error& error) {
            throw RequestError(RequestErrorKind::InvalidToolSchema, error.what());
        }
        completion = std::move(plan);
    }
    for (auto& definition : definitions) { structural_schema(definition.parameters); }
    auto result = std::make_shared<const TokenGrammarData>(
        TokenGrammarData{compiler_.compile_tools(std::move(definitions), std::move(dispatch),
                                                 prologue, runtime::grammar::ToolJsonKeys::Decoded),
                         std::move(completion)});
    if (!cached_set) {
        const auto hash = std::hash<std::string>{}(Json(tools).dump());
        std::osyncstream(std::clog) << "[tool_grammar] "
                                    << Json{{"schema_hash", hash},
                                            {"tool_count", tools.size()},
                                            {"constraints", std::move(description)}}
                                           .dump()
                                    << '\n';
        tools_.assign(tools.begin(), tools.end());
        tool_grammars_ = {};
    }
    cached = result;
    return result;
}

std::shared_ptr<const TokenGrammarData> TokenGrammarCompiler::compile_tool_free() {
    return std::make_shared<const TokenGrammarData>(TokenGrammarData{
        compiler_.compile_tool_free({"<｜DSML｜", "</｜DSML｜", "<think>", "</think>"}), {}});
}

std::optional<ArgumentError> check_tool_arguments(const TokenGrammarData& grammar,
                                                  std::string_view name,
                                                  std::string_view arguments_json) {
    const auto& definitions = grammar.mask->definitions;
    for (std::size_t i = 0; i < definitions.size(); ++i) {
        const auto& definition = definitions[i];
        if (definition.name != name) { continue; }
        const auto wire = restore_dsml_bars(arguments_json);
        if (!matches(definition.arguments_validator.value(), wire)) {
            return ArgumentError{.parameter = {},
                                 .detail    = "argument object violates structural schema"};
        }
        return grammar.completion->assertions.at(i).check(wire);
    }
    return ArgumentError{.parameter = {}, .detail = "undeclared tool"};
}

bool declared_parameter(const TokenGrammarData& grammar, std::string_view tool,
                        std::string_view parameter) {
    const auto& definitions = grammar.mask->definitions;
    for (const auto& definition : definitions) {
        if (definition.name == tool) {
            return definition.parameters.contains("properties") &&
                   definition.parameters["properties"].contains(parameter);
        }
    }
    return false;
}

} // namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal
