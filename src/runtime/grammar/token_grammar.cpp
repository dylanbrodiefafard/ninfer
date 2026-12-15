#include "runtime/grammar/token_grammar.h"

#include "text/json_input.h"

#include <algorithm>
#include <cmath>
#include <future>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

#if defined(__GLIBC__)
#    include <malloc.h>
#endif

namespace ninfer::runtime::grammar {
namespace {
using Json = nlohmann::ordered_json;

bool annotation(std::string_view key) {
    return key == "$schema" || key == "$id" || key == "title" || key == "description" ||
           key == "default" || key == "examples" || key == "deprecated" || key == "readOnly" ||
           key == "writeOnly" || key == "$comment";
}

// Rewrites a client schema into one the grammar compiler enforces, accepting a superset of the
// client's instances so a valid call is never masked out; the client still validates the
// arguments it receives. The DSML frontend opts into completed-call format assertions.
// Other narrowing assertions are dropped, `oneOf` widens to `anyOf`, and a single-branch
// `allOf` with annotation-only siblings is inlined. Keywords that grant instances
// (`patternProperties`, a multi-branch `allOf`) stay and are rejected by check_schema.
void relax_schema(Json& schema, ToolFormatAssertions formats) {
    if (!schema.is_object()) { return; }
    if (const auto format = schema.find("format");
        format != schema.end() &&
        (formats == ToolFormatAssertions::Annotations ||
         (format->is_string() &&
          !xgrammar::Grammar::DecodedJSONFormatPattern(format->get_ref<const std::string&>())))) {
        schema.erase(format);
    }
    // Inline before relaxing the other assertions. A nested format is handled below.
    if (schema.contains("allOf") && schema["allOf"].is_array() && schema["allOf"].size() == 1 &&
        schema["allOf"][0].is_object()) {
        const bool annotation_siblings =
            std::all_of(schema.items().begin(), schema.items().end(), [](const auto& item) {
                return item.key() == "allOf" || annotation(item.key());
            });
        if (annotation_siblings) {
            Json inner = std::move(schema["allOf"][0]);
            schema.erase("allOf");
            for (auto it = inner.begin(); it != inner.end(); ++it) {
                schema[it.key()] = it.value();
            }
            relax_schema(schema, formats);
            return;
        }
    }
    for (const char* key :
         {"contentEncoding", "contentMediaType", "contentSchema", "uniqueItems", "multipleOf",
          "propertyNames", "not", "contains", "minContains", "maxContains", "dependentRequired",
          "dependentSchemas", "if", "then", "else", "unevaluatedProperties", "unevaluatedItems"}) {
        schema.erase(key);
    }
    if (schema.contains("oneOf") && !schema.contains("anyOf")) {
        schema["anyOf"] = std::move(schema["oneOf"]);
        schema.erase("oneOf");
    }
    for (const char* map : {"properties", "$defs", "definitions"}) {
        if (schema.contains(map) && schema[map].is_object()) {
            for (auto& child : schema[map]) { relax_schema(child, formats); }
        }
    }
    for (const char* child : {"items", "additionalProperties"}) {
        if (schema.contains(child)) { relax_schema(schema[child], formats); }
    }
    for (const char* list : {"prefixItems", "anyOf", "allOf"}) {
        if (schema.contains(list) && schema[list].is_array()) {
            for (auto& child : schema[list]) { relax_schema(child, formats); }
        }
    }
}

void check_schema(const Json& schema) {
    if (schema.is_boolean()) { return; }
    if (!schema.is_object()) {
        throw std::invalid_argument("tool schema must be an object or boolean");
    }
    // XGrammar warns and ignores several JSON Schema assertions. Reject them at
    // admission instead of claiming that a successful grammar compile enforces them.
    static const std::set<std::string_view> supported{"type",
                                                      "properties",
                                                      "required",
                                                      "additionalProperties",
                                                      "items",
                                                      "prefixItems",
                                                      "minItems",
                                                      "maxItems",
                                                      "minProperties",
                                                      "maxProperties",
                                                      "minimum",
                                                      "maximum",
                                                      "exclusiveMinimum",
                                                      "exclusiveMaximum",
                                                      "minLength",
                                                      "maxLength",
                                                      "pattern",
                                                      "format",
                                                      "enum",
                                                      "const",
                                                      "$ref",
                                                      "$defs",
                                                      "definitions",
                                                      "anyOf"};
    for (auto it = schema.begin(); it != schema.end(); ++it) {
        if (!annotation(it.key()) && !supported.contains(it.key())) {
            throw std::invalid_argument("unsupported tool schema assertion: " + it.key());
        }
    }
    if (schema.contains("format") &&
        (!schema["format"].is_string() || schema.contains("pattern") ||
         schema.contains("minLength") || schema.contains("maxLength"))) {
        throw std::invalid_argument(
            "unsupported tool schema format: expected a string without pattern or length bounds");
    }
    if (schema.contains("pattern") &&
        (schema.contains("minLength") || schema.contains("maxLength"))) {
        throw std::invalid_argument(
            "unsupported tool schema combination: pattern with string length bounds");
    }
    // These converter branches take precedence over sibling assertions. Only
    // annotations/definitions may accompany them; silently dropping siblings
    // would accept data that the client's schema rejects.
    for (const char* branch : {"$ref", "enum", "const", "anyOf"}) {
        if (!schema.contains(branch)) { continue; }
        for (auto it = schema.begin(); it != schema.end(); ++it) {
            if (it.key() != branch && it.key() != "$defs" && it.key() != "definitions" &&
                !annotation(it.key())) {
                // Common typed enums are checked independently before compilation.
                if ((std::string_view(branch) == "enum" || std::string_view(branch) == "const") &&
                    it.key() == "type") {
                    continue;
                }
                throw std::invalid_argument("unsupported tool schema assertion sibling of " +
                                            std::string(branch) + ": " + it.key());
            }
        }
    }
    if (schema.contains("$ref") &&
        (!schema["$ref"].is_string() || !schema["$ref"].get<std::string>().starts_with("#"))) {
        throw std::invalid_argument("tool schema references must be local");
    }
    auto matches_type = [&](const Json& value) {
        const auto& type = schema.at("type");
        auto one         = [&](const std::string& name) {
            return (name == "string" && value.is_string()) ||
                   (name == "integer" &&
                    (value.is_number_integer() ||
                     (value.is_number_float() &&
                      std::floor(value.get<double>()) == value.get<double>()))) ||
                   (name == "number" && value.is_number()) ||
                   (name == "boolean" && value.is_boolean()) ||
                   (name == "null" && value.is_null()) || (name == "object" && value.is_object()) ||
                   (name == "array" && value.is_array());
        };
        if (type.is_string()) { return one(type.get<std::string>()); }
        if (!type.is_array()) { return false; }
        return std::any_of(type.begin(), type.end(), [&](const Json& t) {
            return t.is_string() && one(t.get<std::string>());
        });
    };
    if (schema.contains("type")) {
        if (schema.contains("const") && !matches_type(schema["const"])) {
            throw std::invalid_argument("tool schema const conflicts with type");
        }
        if (schema.contains("enum")) {
            if (!schema["enum"].is_array() || schema["enum"].empty()) {
                throw std::invalid_argument("tool schema enum must be a nonempty array");
            }
            for (const auto& value : schema["enum"]) {
                if (!matches_type(value)) {
                    throw std::invalid_argument("tool schema enum conflicts with type");
                }
            }
        }
    }
    for (const char* map : {"properties", "$defs", "definitions"}) {
        if (!schema.contains(map)) { continue; }
        if (!schema[map].is_object()) {
            throw std::invalid_argument("tool schema map must be an object");
        }
        for (const auto& child : schema[map]) { check_schema(child); }
    }
    for (const char* child : {"items", "additionalProperties"}) {
        if (schema.contains(child)) { check_schema(schema[child]); }
    }
    for (const char* list : {"prefixItems", "anyOf"}) {
        if (!schema.contains(list)) { continue; }
        if (!schema[list].is_array()) {
            throw std::invalid_argument("tool schema list must be an array");
        }
        for (const auto& child : schema[list]) { check_schema(child); }
    }
}

// The converter only evaluates type-specific assertions on an explicit/inferred type.
// Reject untyped assertions instead of silently compiling an unrestricted JSON value.
void check_response_schema(const Json& schema) {
    check_schema(schema);
    if (!schema.is_object()) { return; }
    if (schema.contains("pattern")) {
        throw std::invalid_argument(
            "output schema pattern is unsupported: JSON escaping is not enforced by the converter");
    }
    if (schema.contains("$ref")) {
        const auto reference = schema["$ref"].get<std::string>();
        if (reference != "#" && !reference.starts_with("#/")) {
            throw std::invalid_argument("output schema references must use local JSON pointers");
        }
    }
    for (const char* key :
         {"minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"}) {
        if (schema.contains(key) && (!schema[key].is_number_integer() || schema[key] < 0 ||
                                     schema[key] > std::numeric_limits<int>::max())) {
            throw std::invalid_argument(
                std::string("output schema bound must be a nonnegative 32-bit integer: ") + key);
        }
    }
    if (schema.contains("minProperties") && schema["minProperties"] > 1 &&
        schema.value("additionalProperties", Json(true)) != Json(false)) {
        const auto required = schema.value("required", Json::array());
        if (!required.is_array() || required.size() < schema["minProperties"].get<std::size_t>()) {
            throw std::invalid_argument(
                "minProperties with additional keys requires enough distinct required properties");
        }
    }
    if (schema.contains("required") && schema["required"].is_array()) {
        std::set<std::string> required;
        for (const auto& key : schema["required"]) {
            if (!key.is_string() || !required.insert(key.get<std::string>()).second) {
                throw std::invalid_argument("required must contain distinct string property names");
            }
        }
    }
    if (!schema.contains("type")) {
        for (const char* key : {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
                                "minLength", "maxLength", "pattern", "minItems", "maxItems",
                                "minProperties", "maxProperties", "required"}) {
            if (schema.contains(key)) {
                throw std::invalid_argument(std::string("output schema assertion requires type: ") +
                                            key);
            }
        }
    }
    for (const char* map : {"properties", "$defs", "definitions"}) {
        if (schema.contains(map)) {
            for (const auto& child : schema[map]) { check_response_schema(child); }
        }
    }
    for (const char* child : {"items", "additionalProperties"}) {
        if (schema.contains(child)) { check_response_schema(schema[child]); }
    }
    for (const char* list : {"prefixItems", "anyOf"}) {
        if (schema.contains(list)) {
            for (const auto& child : schema[list]) { check_response_schema(child); }
        }
    }
}

// A required key need not also occur in properties. Give the grammar an
// explicit named transition for it using its additional-property schema.
// Otherwise even an unordered converter can mistake another key for it.
void name_required_properties(Json& schema) {
    if (!schema.is_object()) { return; }
    for (const char* map : {"properties", "$defs", "definitions"}) {
        if (schema.contains(map)) {
            for (auto& child : schema[map]) { name_required_properties(child); }
        }
    }
    for (const char* child : {"items", "additionalProperties"}) {
        if (schema.contains(child)) { name_required_properties(schema[child]); }
    }
    for (const char* list : {"prefixItems", "anyOf"}) {
        if (schema.contains(list)) {
            for (auto& child : schema[list]) { name_required_properties(child); }
        }
    }
    if (!schema.contains("required")) { return; }
    if (!schema["required"].is_array()) {
        throw std::invalid_argument("tool schema required must be an array");
    }
    // Inserting properties can reallocate ordered_json's parent object. Keep
    // the iteration independent of that object's storage.
    const auto required = schema["required"];
    for (const auto& value : required) {
        if (!value.is_string()) {
            throw std::invalid_argument("tool schema required keys must be strings");
        }
        const auto key = value.get<std::string>();
        if (schema.contains("properties") && schema["properties"].contains(key)) { continue; }
        const auto additional = schema.value("additionalProperties", Json(true));
        if (additional == Json(false)) {
            throw std::invalid_argument("required tool property is forbidden: " + key);
        }
        schema["properties"][key] = additional;
    }
}

// Compile temporaries are freed before a compilation returns, including a rejected schema.
// malloc_trim releases the free space at the top of each glibc arena and leaves the compiler
// caches in place.
struct ReleaseCompileHeap {
    ReleaseCompileHeap()                                     = default;
    ReleaseCompileHeap(const ReleaseCompileHeap&)            = delete;
    ReleaseCompileHeap& operator=(const ReleaseCompileHeap&) = delete;

    ~ReleaseCompileHeap() noexcept {
#if defined(__GLIBC__)
        ::malloc_trim(0);
#endif
    }
};

// The reasoning phase as a structural tag up to the close; a tool grammar's reasoning also
// excludes its call envelope.
enum class ReasoningRole : std::uint8_t { Response, Tools };

Json reasoning_tag(const ReasoningPrologue& prologue, ReasoningRole role) {
    if (const auto* text = std::get_if<TextReasoningClose>(&prologue.close)) {
        return Json{{"type", "tag"},
                    {"begin", ""},
                    {"content",
                     Json{{"type", "any_text"},
                          {"excludes", role == ReasoningRole::Tools ? text->tool_excludes
                                                                    : std::vector<std::string>{}}}},
                    {"end", text->close}};
    }
    const auto& token = std::get<TokenReasoningClose>(prologue.close);
    // The close itself is excluded from the body, so it always ends the phase.
    std::vector<TokenId> excluded{token.close};
    excluded.insert(excluded.end(), token.excluded.begin(), token.excluded.end());
    if (role == ReasoningRole::Tools) {
        excluded.insert(excluded.end(), token.tool_excluded.begin(), token.tool_excluded.end());
    }
    return Json{{"type", "tag"},
                {"begin", ""},
                {"content", Json{{"type", "any_tokens"}, {"exclude_tokens", excluded}}},
                {"end", Json{{"type", "token"}, {"token", token.close}}}};
}

} // namespace

ToolDefinition parse_tool_declaration(std::string_view json, ToolFormatAssertions formats) {
    try {
        const auto parsed = text::parse_json_numbers(json);
        if (const auto location = text::inexact_schema_number(parsed, "/function/parameters")) {
            throw std::invalid_argument("schema numeric value cannot be preserved at " + *location);
        }
        const auto& function = parsed.value.at("function");
        auto name            = function.at("name").get<std::string>();
        Json schema          = function.value("parameters", Json{{"type", "object"}});
        relax_schema(schema, formats);
        check_schema(schema);
        name_required_properties(schema);
        return ToolDefinition{std::move(name), std::move(schema), std::nullopt};
    } catch (const Json::exception& error) {
        throw RequestError(RequestErrorKind::InvalidToolSchema,
                           std::string("invalid tool declaration: ") + error.what());
    } catch (const std::invalid_argument& error) {
        throw RequestError(RequestErrorKind::InvalidToolSchema, error.what());
    }
}

TokenGrammarState::TokenGrammarState(std::shared_ptr<const TokenGrammarData> grammar,
                                     std::vector<TokenId> ignored_model_stops)
    : grammar_(std::move(grammar)), ignored_model_stops_(std::move(ignored_model_stops)),
      committed_(grammar_->compiled) {}

bool TokenGrammarState::advance(xgrammar::GrammarMatcher& matcher, TokenId token,
                                int& history) const {
    if (std::find(ignored_model_stops_.begin(), ignored_model_stops_.end(), token) !=
        ignored_model_stops_.end()) {
        // Preserve the caller's disabled model-stop semantics. Such a token is
        // still forbidden inside an incomplete envelope, but an eligible EOS
        // must not permanently terminate the grammar while generation continues.
        if (!matcher.AcceptToken(token)) { return false; }
        matcher.Rollback(1);
        return true;
    }
    if (!matcher.AcceptToken(token)) { return false; }
    ++history;
    return true;
}

namespace {

// Rolls a walked matcher back by the tokens its scope accepted, also on unwinding.
struct MatcherRollback {
    xgrammar::GrammarMatcher& matcher;
    int tokens = 0;

    ~MatcherRollback() {
        if (tokens != 0) { matcher.Rollback(tokens); }
    }
};

void fill_mask_bits(xgrammar::GrammarMatcher& matcher, std::span<std::uint32_t> words) {
    auto shape = static_cast<std::int64_t>(words.size());
    DLTensor mask{.data        = words.data(),
                  .device      = {kDLCPU, 0},
                  .ndim        = 1,
                  .dtype       = {kDLInt, 32, 1},
                  .shape       = &shape,
                  .strides     = nullptr,
                  .byte_offset = 0};
    (void)matcher.FillNextTokenBitmask(&mask);
}

} // namespace

void TokenGrammarState::preview(std::span<const TokenId> tokens,
                                std::span<const std::uint8_t> ignored_framing,
                                std::span<const std::uint8_t> reasoning_closes) {
    if (preview_) { throw std::logic_error("token grammar already has a preview"); }
    if (!ignored_framing.empty() && ignored_framing.size() != tokens.size()) {
        throw std::invalid_argument("token grammar framing shape mismatch");
    }
    if (!reasoning_closes.empty() && reasoning_closes.size() != tokens.size()) {
        throw std::invalid_argument("token grammar reasoning-close shape mismatch");
    }
    Preview result;
    // Validation advances committed_; a rejected token rolls it back here, an accepted preview
    // stays applied until commit keeps it or discard rolls it back.
    MatcherRollback validated{.matcher = committed_};
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (!ignored_framing.empty() && ignored_framing[i]) { continue; }
        if (!reasoning_closes.empty() && reasoning_closes[i]) {
            if (!grammar_->starts_in_reasoning) {
                throw std::logic_error("reasoning close requires an initial reasoning grammar");
            }
            // The already qualified any_text body may end in a byte/marker prefix.
            // Finish that semantic phase with the actual committed close token.
            result.replacement.emplace(grammar_->compiled);
        }
        int history = 0;
        if (!advance(result.replacement ? *result.replacement : committed_, tokens[i], history)) {
            throw std::logic_error("generated token violates the declared token grammar");
        }
        if (!result.replacement) { validated.tokens += history; }
    }
    preview_.emplace(std::move(result));
    preview_->applied_steps = validated.tokens;
    validated.tokens        = 0;
}

bool TokenGrammarState::admits_prefix(std::span<const TokenId> tokens) {
    if (preview_) { throw std::logic_error("cannot replay a pending token grammar preview"); }
    MatcherRollback rollback{.matcher = committed_};
    std::vector<std::uint32_t> bits(mask_words());
    for (const TokenId token : tokens) {
        const auto index = static_cast<std::size_t>(token);
        if (index >= grammar_->token_domain) { return false; }
        fill_mask_bits(committed_, bits);
        if ((bits[index / 32] & (std::uint32_t{1} << (index % 32))) == 0 ||
            !advance(committed_, token, rollback.tokens)) {
            return false;
        }
    }
    return true;
}

void TokenGrammarState::commit_preview() noexcept {
    if (!preview_) { std::terminate(); }
    if (preview_->replacement) { committed_ = std::move(*preview_->replacement); }
    preview_.reset();
}

void TokenGrammarState::discard_preview() noexcept {
    if (!preview_) { return; }
    if (preview_->applied_steps != 0) { committed_.Rollback(preview_->applied_steps); }
    preview_.reset();
}

void TokenGrammarState::fill_masks(std::span<const TokenId> tokens,
                                   std::span<const std::int32_t> parents,
                                   std::span<std::uint32_t> words, TokenId replay_close,
                                   std::span<const std::uint8_t> replay_close_allowed,
                                   std::span<const std::uint8_t> reasoning_close_allowed) {
    // A pending preview has advanced committed_ past the committed publication.
    if (preview_) { throw std::logic_error("token grammar masks requested during a preview"); }
    const std::size_t row_words = mask_words();
    if (tokens.empty() || tokens.size() != parents.size() ||
        words.size() != tokens.size() * row_words) {
        throw std::invalid_argument("invalid token grammar verification mask shape");
    }
    if (!replay_close_allowed.empty() &&
        (replay_close_allowed.size() != tokens.size() || replay_close < 0 ||
         static_cast<std::size_t>(replay_close) >= grammar_->token_domain)) {
        throw std::invalid_argument("invalid replay framing mask shape");
    }
    if (!reasoning_close_allowed.empty() &&
        (reasoning_close_allowed.size() != tokens.size() || replay_close < 0 ||
         static_cast<std::size_t>(replay_close) >= grammar_->token_domain ||
         !grammar_->starts_in_reasoning)) {
        throw std::invalid_argument("invalid semantic reasoning-close mask shape");
    }
    std::vector<std::vector<std::size_t>> children(tokens.size());
    for (std::size_t node = 1; node < tokens.size(); ++node) {
        const auto parent = parents[node];
        if (parent < 0 || static_cast<std::size_t>(parent) >= node) {
            throw std::invalid_argument("token grammar tree parent must precede child");
        }
        children[static_cast<std::size_t>(parent)].push_back(node);
    }
    std::vector<std::uint8_t> reached(tokens.size());
    bool close_checked   = false;
    const auto set_close = [&](std::span<std::uint32_t> output) {
        output[static_cast<std::size_t>(replay_close) / 32] |=
            std::uint32_t{1} << (static_cast<unsigned>(replay_close) % 32);
    };
    const auto fill = [&](std::size_t node, xgrammar::GrammarMatcher& matcher) {
        auto output = words.subspan(node * row_words, row_words);
        fill_mask_bits(matcher, output);
        if (!reasoning_close_allowed.empty() && reasoning_close_allowed[node]) {
            if (!close_checked) {
                auto closed = xgrammar::GrammarMatcher(grammar_->compiled);
                if (!closed.AcceptToken(replay_close)) {
                    throw std::logic_error("initial reasoning grammar rejects its canonical close");
                }
                close_checked = true;
            }
            set_close(output);
        }
        if (!replay_close_allowed.empty() && replay_close_allowed[node]) { set_close(output); }
        reached[node] = 1;
    };
    // Depth-first walk: `matcher` is in the state after `node`'s token on entry and on return.
    // Each child advances it and rolls back, so the walk costs the tree's tokens, not the
    // committed history a fork would copy.
    const auto visit = [&](const auto& self, std::size_t node,
                           xgrammar::GrammarMatcher& matcher) -> void {
        fill(node, matcher);
        for (const auto child : children[node]) {
            const bool framing = !replay_close_allowed.empty() && replay_close_allowed[node] &&
                                 tokens[child] == replay_close;
            int history        = 0;
            if (!reasoning_close_allowed.empty() && reasoning_close_allowed[node] &&
                tokens[child] == replay_close) {
                xgrammar::GrammarMatcher restarted(grammar_->compiled);
                if ((framing || advance(restarted, tokens[child], history)) &&
                    !restarted.IsTerminated()) {
                    self(self, child, restarted);
                }
                continue;
            }
            if (framing) {
                self(self, child, matcher);
                continue;
            }
            if (!advance(matcher, tokens[child], history)) { continue; }
            const MatcherRollback rollback{.matcher = matcher, .tokens = history};
            if (!matcher.IsTerminated()) { self(self, child, matcher); }
        }
    };
    visit(visit, 0, committed_);
    for (std::size_t node = 0; node < tokens.size(); ++node) {
        if (!reached[node]) {
            std::fill_n(words.begin() + static_cast<std::ptrdiff_t>(node * row_words), row_words,
                        ~std::uint32_t{0});
        }
    }
}

TokenGrammarCompiler::TokenGrammarCompiler(std::size_t token_domain,
                                           std::function<GrammarVocabulary()> vocabulary)
    : token_domain_(token_domain), vocabulary_(std::move(vocabulary)) {
    if (token_domain_ == 0 ||
        token_domain_ > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        !vocabulary_) {
        throw std::invalid_argument("token grammar compiler requires a nonempty vocabulary");
    }
}

xgrammar::GrammarCompiler& TokenGrammarCompiler::vocabulary_compiler() {
    if (!compiler_) {
        const GrammarVocabulary vocabulary = vocabulary_();
        if (vocabulary.token_bytes.size() != token_domain_) {
            throw std::logic_error("token grammar vocabulary does not match its token domain");
        }
        xgrammar::TokenizerInfo info(vocabulary.token_bytes, xgrammar::VocabType::RAW,
                                     static_cast<int>(token_domain_), vocabulary.stop_token_ids);
        // Cold vocabulary preprocessing uses the target host's sixteen physical cores.
        compiler_.emplace(info, 16, true, 128 * 1024 * 1024);
    }
    return *compiler_;
}

std::shared_ptr<const TokenGrammarData>
TokenGrammarCompiler::compile_response(const OutputConstraint& constraint,
                                       const std::optional<ReasoningPrologue>& prologue) {
    std::optional<Json> schema;
    try {
        if (constraint.kind == OutputConstraintKind::Grammar) {
            if (constraint.source.empty()) {
                throw std::invalid_argument("grammar must not be empty");
            }
        } else if (constraint.kind == OutputConstraintKind::JsonObject) {
            schema = Json{{"type", "object"}, {"additionalProperties", true}};
        } else {
            const auto parsed = text::parse_json_numbers(constraint.source);
            if (const auto location = text::inexact_schema_number(parsed)) {
                throw std::invalid_argument("schema numeric value cannot be preserved at " +
                                            *location);
            }
            schema = parsed.value;
        }
        if (schema) {
            // Response constraints enforce assertions; tool-schema relaxation does not apply.
            check_response_schema(*schema);
            name_required_properties(*schema);
        }
    } catch (const Json::exception& error) {
        throw RequestError(RequestErrorKind::InvalidOutputConstraint, error.what());
    } catch (const std::invalid_argument& error) {
        throw RequestError(RequestErrorKind::InvalidOutputConstraint, error.what());
    }

    std::scoped_lock lock(mutex_);
    const ReleaseCompileHeap release_compile_heap;
    auto& compiler = vocabulary_compiler();
    try {
        auto compiled = [&] {
            if (!schema) { return compiler.CompileGrammar(constraint.source); }
            // Leave room for a newline plus sixteen levels of four-space indentation, and keep
            // space-plus-quote tokens at free-form string boundaries.
            constexpr int max_gap_chars = 65;
            const auto json = xgrammar::Grammar::FromJSONSchema(schema->dump(), true, std::nullopt,
                                                                std::nullopt, false, max_gap_chars);
            // Allow tokens that fuse the document close with a short whitespace suffix.
            const auto tail = xgrammar::Grammar::FromEBNF(R"(root ::= [ \t\r\n]{0,4})");
            if (prologue && prologue->framing_line_feeds > 0) {
                const auto framing = xgrammar::Grammar::FromEBNF(
                    "root ::= \"\\n\"{0," + std::to_string(prologue->framing_line_feeds) + "}");
                return compiler.CompileGrammar(xgrammar::Grammar::Concat({framing, json, tail}));
            }
            return compiler.CompileGrammar(xgrammar::Grammar::Concat({json, tail}));
        }();
        if (prologue) {
            const auto reasoning = compiler.CompileStructuralTag(Json{
                {"type", "structural_tag"},
                {"format",
                 reasoning_tag(*prologue, ReasoningRole::Response)}}.dump());
            compiled             = compiler.CompileGrammar(
                xgrammar::Grammar::Concat({reasoning.GetGrammar(), compiled.GetGrammar()}));
        }
        return std::make_shared<const TokenGrammarData>(
            TokenGrammarData{{}, std::move(compiled), token_domain_, prologue.has_value()});
    } catch (const std::runtime_error& error) {
        // The pinned compiler reports malformed patterns/references through runtime_error,
        // including its non-public LogFatalError. Translate only the client-schema compilation
        // boundary; allocation and matcher-initialization failures keep their original type.
        throw RequestError(RequestErrorKind::InvalidOutputConstraint,
                           std::string("invalid or unsupported output constraint: ") +
                               error.what());
    }
}

std::shared_ptr<const TokenGrammarData>
TokenGrammarCompiler::compile_tools(std::vector<ToolDefinition> definitions, Json dispatch,
                                    const std::optional<ReasoningPrologue>& prologue,
                                    ToolJsonKeys keys) {
    if (definitions.empty()) {
        throw std::invalid_argument("tool grammar requires at least one definition");
    }
    Json format = std::move(dispatch);
    if (prologue) {
        format = Json{
            {"type", "sequence"},
            {"elements", Json::array({reasoning_tag(*prologue, ReasoningRole::Tools), format})}};
    }

    std::scoped_lock lock(mutex_);
    const ReleaseCompileHeap release_compile_heap;
    if (!arguments_compiler_) {
        arguments_compiler_.emplace(xgrammar::TokenizerInfo({}, xgrammar::VocabType::RAW, 0), 1,
                                    true, 32 * 1024 * 1024);
    }
    // The byte validators and vocabulary masks have independent compilers. One joined worker
    // overlaps their cold builds; the outer lock bounds compilation to one request and protects
    // both caches until it joins. A std::async future joins its worker on destruction, so the
    // worker never outlives the lock even when the vocabulary compilation throws.
    auto arguments = std::async(
        std::launch::async, [this, keys, definitions = std::move(definitions)]() mutable {
            for (auto& definition : definitions) {
                const auto schema = definition.parameters.dump();
                if (keys == ToolJsonKeys::Decoded) {
                    definition.arguments_validator = arguments_compiler_->CompileGrammar(
                        xgrammar::Grammar::FromJSONSchema(schema, true, std::nullopt, std::nullopt,
                                                          false, std::nullopt, false, true, true));
                } else {
                    definition.arguments_validator = arguments_compiler_->CompileJSONSchema(
                        schema, true, std::nullopt, std::nullopt, false, std::nullopt, true);
                }
            }
            return std::move(definitions);
        });
    // Built outside the translation below: vocabulary failures are not client schema errors.
    auto& compiler = vocabulary_compiler();
    try {
        auto compiled = compiler.CompileStructuralTag(
            Json{{"type", "structural_tag"}, {"format", format}}.dump());
        return std::make_shared<const TokenGrammarData>(
            TokenGrammarData{arguments.get(), std::move(compiled), token_domain_,
                             prologue.has_value(), TokenGrammarKind::Tools});
    } catch (const std::runtime_error& error) {
        throw RequestError(RequestErrorKind::InvalidToolSchema,
                           std::string("invalid or unsupported tool schema: ") + error.what());
    }
}

std::shared_ptr<const TokenGrammarData>
TokenGrammarCompiler::compile_tool_free(std::vector<std::string> excluded_markup) {
    const Json format{{"type", "any_text"}, {"excludes", std::move(excluded_markup)}};
    std::scoped_lock lock(mutex_);
    const ReleaseCompileHeap release_compile_heap;
    auto compiled = vocabulary_compiler().CompileStructuralTag(
        Json{{"type", "structural_tag"}, {"format", format}}.dump());
    return std::make_shared<const TokenGrammarData>(TokenGrammarData{
        {}, std::move(compiled), token_domain_, false, TokenGrammarKind::ToolFree});
}

} // namespace ninfer::runtime::grammar
