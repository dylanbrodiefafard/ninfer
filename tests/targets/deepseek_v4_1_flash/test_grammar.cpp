// Token masks over the DeepSeek-V4.1-Flash vocabulary through the shared token-grammar owner.
//
// The oracle is independent of XGrammar: a byte-level pushdown recognizer of the documented JSON
// output contract (schema-ordered required properties, counted string scalars with escapes,
// surrogate pairs and UTF-8, at most 65 of [ \t\n] per gap between syntax elements, the root
// value first and at most four of [ \t\r\n] after it). At every checked position, every token's
// bit must equal whether the recognizer stays viable over the token's bytes, and EOS's bit must
// equal completion, on the root and along five-token speculative chains. The thinking-mode
// grammar has its own oracle: a token-level reasoning phase that only the close token ends,
// framing line feeds, then the recognizer. The
// test also prints the per-round CPU fill time of four lanes of K5 chains, the shape of
// Flash-Next's 0.70 ms C4 K5 round; `--bench` runs only that measurement and fails a schema whose
// mean round exceeds 10 ms, the signature of the grammar-rule fallback.

#include "runtime/grammar/token_grammar.h"
#include "targets/deepseek_v4_1_flash/impl/frontend/token_grammar.h"
#include "targets/deepseek_v4_1_flash/vocabulary.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fi      = ninfer::targets::deepseek_v4_1_flash::frontend_internal;
namespace grammar = ninfer::runtime::grammar;
using ninfer::OutputConstraint;
using ninfer::OutputConstraintKind;
using ninfer::TokenId;

int failures = 0;

void check(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// The oracle's schema class: objects of required properties in schema order without additional
// properties, arrays, counted (optionally nullable) strings, string enums and booleans.
struct Schema {
    enum class Kind : std::uint8_t { Object, Array, String, Enum, Boolean } kind = Kind::String;
    std::vector<std::pair<std::string, const Schema*>> properties;
    const Schema* items    = nullptr;
    std::size_t min_items  = 0;
    std::size_t max_items  = std::numeric_limits<std::size_t>::max();
    std::size_t min_length = 0;
    std::optional<std::size_t> max_length;
    bool nullable = false;
    // JSON spellings of the enum values, quotes included.
    std::vector<std::string> values;
};

std::string json_schema(const Schema& schema) {
    switch (schema.kind) {
    case Schema::Kind::Object: {
        std::string properties;
        std::string required;
        for (const auto& [key, child] : schema.properties) {
            if (!properties.empty()) {
                properties += ",";
                required += ",";
            }
            properties += "\"" + key + "\":" + json_schema(*child);
            required += "\"" + key + "\"";
        }
        return R"({"type":"object","properties":{)" + properties + R"(},"required":[)" + required +
               R"(],"additionalProperties":false})";
    }
    case Schema::Kind::Array: {
        std::string bounds = R"(,"minItems":)" + std::to_string(schema.min_items);
        if (schema.max_items != std::numeric_limits<std::size_t>::max()) {
            bounds += R"(,"maxItems":)" + std::to_string(schema.max_items);
        }
        return R"({"type":"array","items":)" + json_schema(*schema.items) + bounds + "}";
    }
    case Schema::Kind::String: {
        std::string text = schema.nullable ? R"({"type":["string","null"])" : R"({"type":"string")";
        if (schema.min_length != 0) {
            text += R"(,"minLength":)" + std::to_string(schema.min_length);
        }
        if (schema.max_length) { text += R"(,"maxLength":)" + std::to_string(*schema.max_length); }
        return text + "}";
    }
    case Schema::Kind::Enum: {
        std::string values;
        for (const auto& value : schema.values) { values += (values.empty() ? "" : ",") + value; }
        return R"({"type":"string","enum":[)" + values + "]}";
    }
    case Schema::Kind::Boolean:
        return R"({"type":"boolean"})";
    }
    return {};
}

// A byte-level pushdown recognizer of the JSON output contract for one Schema. Trivially
// copyable, so a token's bytes are checked on a copy of the committed state.
class Recognizer {
public:
    explicit Recognizer(const Schema* root) : root_(root) {}

    [[nodiscard]] bool viable() const noexcept { return !failed_; }

    [[nodiscard]] bool complete() const noexcept { return !failed_ && done_; }

    void feed(std::string_view bytes) noexcept {
        for (const char c : bytes) {
            if (failed_) { return; }
            step(static_cast<unsigned char>(c));
        }
    }

private:
    static constexpr std::size_t kMaxDepth = 8;
    static constexpr std::size_t kMaxGap   = 65;
    static constexpr std::size_t kMaxTail  = 4;

    enum class Kind : std::uint8_t { Object, Array, String, Literal };
    enum class Phase : std::uint8_t { Open, Key, AfterKey, Colon, AfterValue, Comma };
    enum class Text : std::uint8_t { Plain, Escape, Hex, WantLowBackslash, WantLowU, Utf8 };

    struct Frame {
        Kind kind;
        const Schema* schema;
        Phase phase;
        std::size_t index;  // object: property index; array: item count
        std::size_t offset; // key or literal bytes matched
        std::size_t gap;    // whitespace in the current gap
        // String state.
        std::size_t count;
        Text text;
        std::uint32_t value;
        std::uint32_t minimum;
        unsigned digits;
        unsigned remaining;
        bool low;
        // Literal candidates, one bit per spelling.
        std::uint64_t candidates;
        const std::vector<std::string>* spellings;
    };

    void fail() noexcept { failed_ = true; }

    void push(Frame frame) noexcept {
        if (depth_ == kMaxDepth) {
            fail();
            return;
        }
        stack_[depth_++] = frame;
    }

    [[nodiscard]] static Frame frame(Kind kind, const Schema* schema) noexcept {
        return Frame{kind, schema, Phase::Open, 0, 0,     0, 0,      Text::Plain,
                     0,    0,      0,           0, false, 0, nullptr};
    }

    void start_value(const Schema* schema, unsigned char c) noexcept {
        static const std::vector<std::string> null_spelling{"null"};
        static const std::vector<std::string> booleans{"true", "false"};
        switch (schema->kind) {
        case Schema::Kind::Object:
            if (c != '{') { return fail(); }
            return push(frame(Kind::Object, schema));
        case Schema::Kind::Array:
            if (c != '[') { return fail(); }
            return push(frame(Kind::Array, schema));
        case Schema::Kind::String:
            if (c == '"') { return push(frame(Kind::String, schema)); }
            if (schema->nullable && c == 'n') { return literal(schema, null_spelling, c); }
            return fail();
        case Schema::Kind::Enum:
            return literal(schema, schema->values, c);
        case Schema::Kind::Boolean:
            return literal(schema, booleans, c);
        }
    }

    void literal(const Schema* schema, const std::vector<std::string>& spellings,
                 unsigned char c) noexcept {
        Frame f     = frame(Kind::Literal, schema);
        f.spellings = &spellings;
        f.candidates =
            spellings.size() >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << spellings.size()) - 1;
        push(f);
        if (!failed_) { literal_byte(stack_[depth_ - 1], c); }
    }

    void literal_byte(Frame& f, unsigned char c) noexcept {
        std::uint64_t next = 0;
        bool finished      = false;
        for (std::size_t i = 0; i < f.spellings->size(); ++i) {
            const std::string& spelling = (*f.spellings)[i];
            if ((f.candidates >> i & 1U) != 0 && f.offset < spelling.size() &&
                static_cast<unsigned char>(spelling[f.offset]) == c) {
                next |= std::uint64_t{1} << i;
                finished = finished || f.offset + 1 == spelling.size();
            }
        }
        if (next == 0) { return fail(); }
        f.candidates = next;
        ++f.offset;
        // No spelling is a proper prefix of another, so a finished spelling ends the value.
        if (finished) { pop(); }
    }

    void pop() noexcept {
        --depth_;
        if (depth_ == 0) { done_ = true; }
    }

    // Whitespace of a gap; true when consumed.
    bool gap(Frame& f, unsigned char c) noexcept {
        if (c != ' ' && c != '\t' && c != '\n') {
            f.gap = 0;
            return false;
        }
        if (++f.gap > kMaxGap) { fail(); }
        return true;
    }

    void object_byte(Frame& f, unsigned char c) noexcept {
        const auto& properties = f.schema->properties;
        switch (f.phase) {
        case Phase::Open:
        case Phase::Comma:
            if (gap(f, c)) { return; }
            if (f.phase == Phase::Open && properties.empty() && c == '}') { return pop(); }
            if (c != '"' || properties.empty()) { return fail(); }
            f.phase  = Phase::Key;
            f.offset = 0;
            return;
        case Phase::Key: {
            const std::string& key = properties[f.index].first;
            if (f.offset == key.size()) {
                if (c != '"') { return fail(); }
                f.phase = Phase::AfterKey;
                return;
            }
            if (static_cast<unsigned char>(key[f.offset]) != c) { return fail(); }
            ++f.offset;
            return;
        }
        case Phase::AfterKey:
            if (gap(f, c)) { return; }
            if (c != ':') { return fail(); }
            f.phase = Phase::Colon;
            return;
        case Phase::Colon: {
            if (gap(f, c)) { return; }
            f.phase             = Phase::AfterValue;
            const Schema* child = properties[f.index].second;
            return start_value(child, c);
        }
        case Phase::AfterValue:
            if (gap(f, c)) { return; }
            if (c == ',' && f.index + 1 < properties.size()) {
                ++f.index;
                f.phase = Phase::Comma;
                return;
            }
            if (c == '}' && f.index + 1 == properties.size()) { return pop(); }
            return fail();
        }
    }

    void array_byte(Frame& f, unsigned char c) noexcept {
        switch (f.phase) {
        case Phase::Open:
        case Phase::Comma:
            if (gap(f, c)) { return; }
            if (f.phase == Phase::Open && c == ']') {
                if (f.schema->min_items != 0) { return fail(); }
                return pop();
            }
            if (f.index == f.schema->max_items) { return fail(); }
            ++f.index;
            f.phase = Phase::AfterValue;
            return start_value(f.schema->items, c);
        case Phase::AfterValue:
            if (gap(f, c)) { return; }
            if (c == ',') {
                if (f.index == f.schema->max_items) { return fail(); }
                f.phase = Phase::Comma;
                return;
            }
            if (c == ']' && f.index >= f.schema->min_items) { return pop(); }
            return fail();
        default:
            return fail();
        }
    }

    // A new scalar may start only below the maximum length.
    [[nodiscard]] bool room(const Frame& f) const noexcept {
        return !f.schema->max_length || f.count < *f.schema->max_length;
    }

    static int hex(unsigned char c) noexcept {
        if (c >= '0' && c <= '9') { return c - '0'; }
        if (c >= 'a' && c <= 'f') { return c - 'a' + 10; }
        if (c >= 'A' && c <= 'F') { return c - 'A' + 10; }
        return -1;
    }

    void string_byte(Frame& f, unsigned char c) noexcept {
        switch (f.text) {
        case Text::Plain:
            if (c == '"') {
                if (f.count < f.schema->min_length) { return fail(); }
                return pop();
            }
            if (c < 0x20 || !room(f)) { return fail(); }
            if (c == '\\') {
                f.text = Text::Escape;
                return;
            }
            if (c < 0x80) {
                ++f.count;
                return;
            }
            if (c >= 0xC2 && c <= 0xDF) {
                f.remaining = 1, f.value = c & 0x1FU, f.minimum = 0x80;
            } else if (c >= 0xE0 && c <= 0xEF) {
                f.remaining = 2, f.value = c & 0x0FU, f.minimum = 0x800;
            } else if (c >= 0xF0 && c <= 0xF4) {
                f.remaining = 3, f.value = c & 0x07U, f.minimum = 0x10000;
            } else {
                return fail();
            }
            f.text = Text::Utf8;
            return;
        case Text::Utf8: {
            if ((c & 0xC0U) != 0x80U) { return fail(); }
            f.value = f.value << 6U | (c & 0x3FU);
            // Reject overlong, surrogate and out-of-range encodings as soon as the prefix shows.
            const unsigned shift = 6 * (f.remaining - 1);
            if (((f.value << shift) | ((1U << shift) - 1U)) < f.minimum ||
                (f.value << shift) > 0x10FFFF ||
                ((f.value << shift) >= 0xD800 && (f.value << shift) <= 0xDFFF)) {
                return fail();
            }
            if (--f.remaining == 0) {
                ++f.count;
                f.text = Text::Plain;
            }
            return;
        }
        case Text::Escape:
            if (c == 'u') {
                f.text = Text::Hex, f.digits = 0, f.value = 0, f.low = false;
                return;
            }
            if (std::string_view("\"\\/bfnrt").find(static_cast<char>(c)) ==
                std::string_view::npos) {
                return fail();
            }
            ++f.count;
            f.text = Text::Plain;
            return;
        case Text::Hex: {
            const int digit = hex(c);
            if (digit < 0) { return fail(); }
            f.value = f.value << 4U | static_cast<unsigned>(digit);
            ++f.digits;
            // Fail as soon as the digits so far force an invalid code unit: a low surrogate
            // (DC00-DFFF) where none may stand, or anything else where one must.
            const std::uint32_t lowest  = f.value << (4 * (4 - f.digits));
            const std::uint32_t highest = lowest | ((1U << (4 * (4 - f.digits))) - 1U);
            const bool all_low          = lowest >= 0xDC00 && highest <= 0xDFFF;
            const bool some_low         = highest >= 0xDC00 && lowest <= 0xDFFF;
            if (f.low ? !some_low : all_low) { return fail(); }
            if (f.digits < 4) { return; }
            if (!f.low && f.value >= 0xD800 && f.value <= 0xDBFF) {
                f.text = Text::WantLowBackslash;
                return;
            }
            ++f.count;
            f.text = Text::Plain;
            return;
        }
        case Text::WantLowBackslash:
            if (c != '\\') { return fail(); }
            f.text = Text::WantLowU;
            return;
        case Text::WantLowU:
            if (c != 'u') { return fail(); }
            f.text = Text::Hex, f.digits = 0, f.value = 0, f.low = true;
            return;
        }
    }

    void step(unsigned char c) noexcept {
        if (depth_ == 0) {
            if (!done_) { return start_value(root_, c); }
            const bool space = c == ' ' || c == '\t' || c == '\r' || c == '\n';
            if (!space || ++tail_ > kMaxTail) { fail(); }
            return;
        }
        Frame& f = stack_[depth_ - 1];
        switch (f.kind) {
        case Kind::Object:
            return object_byte(f, c);
        case Kind::Array:
            return array_byte(f, c);
        case Kind::String:
            return string_byte(f, c);
        case Kind::Literal:
            return literal_byte(f, c);
        }
    }

    const Schema* root_;
    std::array<Frame, kMaxDepth> stack_{};
    std::size_t depth_ = 0;
    std::size_t tail_  = 0;
    bool done_         = false;
    bool failed_       = false;
};

struct Fixture {
    std::shared_ptr<const fi::Tokenizer> tokenizer;
    grammar::GrammarVocabulary vocabulary;
    std::unique_ptr<grammar::TokenGrammarCompiler> compiler;
};

bool allowed(std::span<const std::uint32_t> row, TokenId token) {
    return (row[static_cast<std::size_t>(token) / 32] >> (static_cast<unsigned>(token) % 32) &
            1U) != 0;
}

// Compares one mask row with the recognizer over every token of the vocabulary.
void compare_row(const Fixture& fx, std::span<const std::uint32_t> row, const Recognizer& state,
                 const std::string& what) {
    std::size_t mismatches = 0;
    for (std::size_t id = 0; id < fi::kTokenDomain; ++id) {
        const auto token        = static_cast<TokenId>(id);
        const std::string& text = fx.vocabulary.token_bytes[id];
        bool expected           = false;
        if (token == fi::kEosToken) {
            expected = state.complete();
        } else if (!text.empty()) {
            Recognizer probe = state;
            probe.feed(text);
            expected = probe.viable();
        }
        if (allowed(row, token) != expected && ++mismatches <= 3) {
            std::cerr << "mask mismatch " << what << " token=" << id << " ("
                      << nlohmann::json(text).dump() << ") expected=" << expected << '\n';
        }
    }
    check(mismatches == 0, "mask equals the recognizer: " + what);
}

// Walks `document` through the production matcher, comparing the root mask at each position in
// `positions` and a K5 chain at every fifth of them.
void walk(const Fixture& fx, const Schema& schema, const std::string& name,
          const std::string& document, std::span<const std::size_t> positions) {
    const auto data = fx.compiler->compile_response(
        OutputConstraint{OutputConstraintKind::JsonSchema, json_schema(schema)}, std::nullopt);
    const auto ids = fx.tokenizer->encode_trusted(document);
    grammar::TokenGrammarState state(data);
    Recognizer oracle(&schema);
    const std::size_t words = state.mask_words();
    std::vector<std::uint32_t> masks;
    std::size_t checked = 0;
    for (std::size_t pos = 0; pos <= ids.size(); ++pos) {
        if (std::binary_search(positions.begin(), positions.end(), pos)) {
            const std::size_t width =
                (checked++ % 5 == 0) ? std::min<std::size_t>(6, ids.size() - pos + 1) : 1;
            std::vector<TokenId> nodes(width, 0);
            std::vector<std::int32_t> parents(width, -1);
            for (std::size_t n = 1; n < width; ++n) {
                nodes[n]   = ids[pos + n - 1];
                parents[n] = static_cast<std::int32_t>(n - 1);
            }
            masks.assign(width * words, 0);
            state.fill_masks(nodes, parents, masks);
            Recognizer chain = oracle;
            for (std::size_t n = 0; n < width; ++n) {
                if (n != 0) {
                    chain.feed(fx.vocabulary.token_bytes[static_cast<std::size_t>(nodes[n])]);
                }
                compare_row(fx, std::span(masks).subspan(n * words, words), chain,
                            name + " at token " + std::to_string(pos) + " node " +
                                std::to_string(n));
            }
        }
        if (pos == ids.size()) { break; }
        state.preview(std::span(&ids[pos], 1));
        state.commit_preview();
        oracle.feed(fx.vocabulary.token_bytes[static_cast<std::size_t>(ids[pos])]);
        check(oracle.viable(), name + " document stays in the recognizer's language");
    }
    check(oracle.complete(), name + " document completes");
}

// Every position within `margin` tokens of each string boundary of `document`, plus the ends.
std::vector<std::size_t> boundary_positions(const Fixture& fx, const std::string& document,
                                            std::size_t margin) {
    const auto ids = fx.tokenizer->encode_trusted(document);
    std::vector<std::size_t> positions{0, ids.size()};
    for (std::size_t pos = 0; pos < ids.size(); ++pos) {
        const auto text = fx.tokenizer->token_bytes(ids[pos]);
        if (text.find('"') != std::string_view::npos) {
            for (std::size_t p = pos > margin ? pos - margin : 0;
                 p <= std::min(ids.size(), pos + margin); ++p) {
                positions.push_back(p);
            }
        }
    }
    std::sort(positions.begin(), positions.end());
    positions.erase(std::unique(positions.begin(), positions.end()), positions.end());
    return positions;
}

std::vector<std::size_t> all_positions(const Fixture& fx, const std::string& document) {
    std::vector<std::size_t> positions(fx.tokenizer->encode_trusted(document).size() + 1);
    for (std::size_t i = 0; i < positions.size(); ++i) { positions[i] = i; }
    return positions;
}

// `count` decoded scalars of varied text: ASCII words, an escape, two-byte, three-byte and
// four-byte UTF-8 and a surrogate-pair escape.
std::string body(std::size_t count) {
    static const std::vector<std::pair<std::string, std::size_t>> pieces{
        {"lorem ", 6},       {"ipsum ", 6},     {"\xc3\xa9t\xc3\xa9 ", 4}, {"\\n", 1},
        {"\xe6\xbc\xa2", 1}, {"\\\"q\\\" ", 4}, {"\xf0\x9f\x98\x80", 1},   {"\\ud83d\\ude00", 1},
        {"dolor, ", 7}};
    std::string out;
    std::size_t scalars = 0;
    for (std::size_t i = 0; scalars < count; ++i) {
        const auto& [text, length] = pieces[i % pieces.size()];
        if (scalars + length > count) {
            out.append(count - scalars, 'x');
            break;
        }
        out += text;
        scalars += length;
    }
    return out;
}

Schema string_schema(std::size_t min, std::optional<std::size_t> max, bool nullable = false) {
    Schema s;
    s.kind       = Schema::Kind::String;
    s.min_length = min;
    s.max_length = max;
    s.nullable   = nullable;
    return s;
}

Schema object_schema(std::vector<std::pair<std::string, const Schema*>> properties) {
    Schema s;
    s.kind       = Schema::Kind::Object;
    s.properties = std::move(properties);
    return s;
}

void mask_oracle(const Fixture& fx) {
    // Counted strings at the news-app bounds, pretty-printed so gaps hold whitespace.
    for (const std::size_t max : {std::size_t{120}, std::size_t{500}, std::size_t{4096}}) {
        const Schema text = string_schema(1, max);
        const Schema root = object_schema({{"text", &text}});
        for (const std::size_t length : {max, max - 1}) {
            const std::string document = "{\n  \"text\": \"" + body(length) + "\"\n}";
            const std::string name =
                "maxLength " + std::to_string(max) + " length " + std::to_string(length);
            walk(fx, root, name, document, boundary_positions(fx, document, 8));
        }
    }
    // Nullable minLength 30, both alternatives, and a string closing below its minimum.
    const Schema topic  = string_schema(30, std::nullopt, true);
    const Schema topics = object_schema({{"topic", &topic}});
    walk(fx, topics, "nullable null", R"({"topic": null})",
         all_positions(fx, R"({"topic": null})"));
    const std::string topic_doc = "{\"topic\": \"" + body(31) + "\"}";
    walk(fx, topics, "nullable minLength 30", topic_doc, all_positions(fx, topic_doc));

    // Gate-shaped: two bounded strings, an enum and a boolean.
    Schema form;
    form.kind   = Schema::Kind::Enum;
    form.values = {"\"news_report\"", "\"opinion_labeled\"", "\"review_or_advice\"", "\"other\""};
    Schema flag;
    flag.kind          = Schema::Kind::Boolean;
    const Schema cue   = string_schema(0, 120);
    const Schema issue = string_schema(0, 120);
    const Schema gate =
        object_schema({{"cue", &cue}, {"form", &form}, {"issue", &issue}, {"supported", &flag}});
    const std::string gate_doc = "{\"cue\": \"" + body(120) +
                                 "\", \"form\": \"review_or_advice\", "
                                 "\"issue\": \"" +
                                 body(7) + "\", \"supported\": true}";
    walk(fx, gate, "gate", gate_doc, all_positions(fx, gate_doc));

    // Bounded whitespace: gaps at and below the 65-character limit, and a four-space tail.
    const Schema s           = string_schema(0, std::nullopt);
    const Schema flat        = object_schema({{"s", &s}});
    const std::string spaced = "{" + std::string(65, ' ') + "\"s\"" + std::string(64, '\n') + ":" +
                               std::string(65, '\t') + "\"x\"" + std::string(65, ' ') + "}    ";
    walk(fx, flat, "bounded whitespace", spaced, all_positions(fx, spaced));
}

// The oracle of a thinking-mode response grammar: reasoning admits every token with grammar bytes
// except EOS, and only the close token 128822 ends it (text spelling "</think>" with other tokens
// stays reasoning, as in the output parser); then kResponseFramingLineFeeds (zero) line feeds and
// the document, under the byte-level recognizer.
class PrologueOracle {
public:
    explicit PrologueOracle(const Schema* root) : document_(root) {}

    void feed(const Fixture& fx, TokenId token) {
        if (reasoning_) {
            if (token == fi::kThinkCloseToken) { reasoning_ = false; }
            return;
        }
        for (const char c : fx.vocabulary.token_bytes[static_cast<std::size_t>(token)]) {
            if (!started_ && c == '\n' && framing_ < fi::kResponseFramingLineFeeds) {
                ++framing_;
                continue;
            }
            started_ = true;
            document_.feed(std::string_view(&c, 1));
        }
    }

    [[nodiscard]] bool admits(const Fixture& fx, TokenId token) const {
        const std::string& bytes = fx.vocabulary.token_bytes[static_cast<std::size_t>(token)];
        if (reasoning_) { return token != fi::kEosToken && !bytes.empty(); }
        if (token == fi::kEosToken) { return document_.complete(); }
        if (bytes.empty()) { return false; }
        PrologueOracle probe = *this;
        probe.feed(fx, token);
        return probe.document_.viable();
    }

private:
    bool reasoning_        = true;
    bool started_          = false;
    std::uint32_t framing_ = 0;
    Recognizer document_;
};

void reasoning_prologue(const Fixture& fx) {
    Schema a          = string_schema(0, 3);
    const Schema root = object_schema({{"a", &a}});
    fi::TokenGrammarCompiler compiler(fx.tokenizer);
    const auto data = compiler.compile(
        {}, true, OutputConstraint{OutputConstraintKind::JsonSchema, json_schema(root)});
    // Reasoning that spells the close with ordinary tokens and ends inside a UTF-8 sequence.
    const std::string reasoning = "Plan: no </think> yet, answer with a. ";
    const std::vector<fi::ByteSpan> literal{fi::ByteSpan{0, reasoning.size()}};
    std::vector<TokenId> ids = fx.tokenizer->encode(reasoning, literal);
    const auto lead = std::find(fx.vocabulary.token_bytes.begin(), fx.vocabulary.token_bytes.end(),
                                std::string("\xe6"));
    check(lead != fx.vocabulary.token_bytes.end(), "the vocabulary has a lone lead-byte token");
    ids.push_back(static_cast<TokenId>(lead - fx.vocabulary.token_bytes.begin()));
    const std::size_t close_at = ids.size();
    ids.push_back(fi::kThinkCloseToken);
    const auto document = fx.tokenizer->encode_trusted("{\"a\": \"xyz\"}");
    ids.insert(ids.end(), document.begin(), document.end());
    check(std::find(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(close_at),
                    fi::kThinkCloseToken) == ids.begin() + static_cast<std::ptrdiff_t>(close_at),
          "the reasoning text spells the close with ordinary tokens");

    grammar::TokenGrammarState state(data->mask);
    PrologueOracle oracle(&root);
    const std::size_t words = state.mask_words();
    for (std::size_t pos = 0; pos <= ids.size(); ++pos) {
        // A chain of up to five drafts from every position, crossing the close where it lies
        // ahead.
        const std::size_t width = std::min<std::size_t>(6, ids.size() - pos + 1);
        std::vector<TokenId> nodes(width, 0);
        std::vector<std::int32_t> parents(width, -1);
        for (std::size_t n = 1; n < width; ++n) {
            nodes[n]   = ids[pos + n - 1];
            parents[n] = static_cast<std::int32_t>(n - 1);
        }
        std::vector<std::uint32_t> masks(width * words);
        state.fill_masks(nodes, parents, masks);
        PrologueOracle chain = oracle;
        for (std::size_t n = 0; n < width; ++n) {
            if (n != 0) { chain.feed(fx, nodes[n]); }
            const std::span<const std::uint32_t> row = std::span(masks).subspan(n * words, words);
            std::size_t mismatches                   = 0;
            for (std::size_t id = 0; id < fi::kTokenDomain; ++id) {
                const auto token = static_cast<TokenId>(id);
                if (allowed(row, token) != chain.admits(fx, token) && ++mismatches <= 3) {
                    std::cerr << "prologue mismatch at " << pos << " node " << n << " token " << id
                              << '\n';
                }
            }
            check(mismatches == 0, "prologue mask equals the oracle at " + std::to_string(pos) +
                                       " node " + std::to_string(n));
        }
        if (pos == ids.size()) { break; }
        state.preview(std::span(&ids[pos], 1));
        state.commit_preview();
        oracle.feed(fx, ids[pos]);
    }
    check(oracle.admits(fx, fi::kEosToken), "the constrained document completes");
}

// An independent prefix recognizer of the DSML tool-call language of two declared tools:
// read_file {path: string (required), limit: integer, mode: "text" | "bytes", follow: boolean}
// and ls {}. Free content text excludes "<｜DSML｜", "</｜DSML｜" and "</think>" except as part
// of the block opener "\n\n<｜DSML｜ calls>\n", which starts the block; the block holds invokes
// separated by "\n" and closes with "\n</｜DSML｜ calls>", after which only EOS follows. Each
// parameter appears at most once, in any order, ends with a line feed, and a raw string excludes
// "/｜DSML｜ parameter". Written in continuation-passing style: a matcher consumes a prefix of
// the text and calls its continuation at each position it can end at; running out of text inside
// a matcher makes the text viable.
class DsmlOracle {
public:
    struct Verdict {
        bool viable   = false;
        bool complete = false;

        Verdict& operator|=(const Verdict& other) {
            viable   = viable || other.viable;
            complete = complete || other.complete;
            return *this;
        }
    };

    explicit DsmlOracle(std::string_view text) : s_(text) {}

    [[nodiscard]] Verdict run() const { return free(0); }

private:
    using K = std::function<Verdict(std::size_t)>;

    static constexpr std::string_view kOpener     = "\n\n<｜DSML｜ calls>\n";
    static constexpr std::string_view kBlockClose = "\n</｜DSML｜ calls>";
    static constexpr std::string_view kParamClose = "</｜DSML｜ parameter>\n";
    static constexpr std::string_view kRawStop    = "/｜DSML｜ parameter";
    static constexpr std::array<std::string_view, 3> kExcluded{"<｜DSML｜", "</｜DSML｜",
                                                               "</think>"};

    struct Param {
        std::string_view name;
        enum class Type : std::uint8_t { String, Integer, Mode, Boolean } type;
        bool required;
    };

    static constexpr std::array<Param, 4> kReadFile{{{"path", Param::Type::String, true},
                                                     {"limit", Param::Type::Integer, false},
                                                     {"mode", Param::Type::Mode, false},
                                                     {"follow", Param::Type::Boolean, false}}};

    // `literal` at i: its continuation, or viable when the text ends inside it.
    Verdict lit(std::size_t i, std::string_view literal, const K& k) const {
        const std::string_view rest = s_.substr(std::min(i, s_.size()));
        if (rest.size() >= literal.size()) {
            return rest.starts_with(literal) ? k(i + literal.size()) : Verdict{};
        }
        return literal.starts_with(rest) ? Verdict{.viable = true} : Verdict{};
    }

    // A prefix of the text that is also a prefix of `literal` ending at the text's end.
    [[nodiscard]] bool partial(std::size_t i, std::string_view literal) const {
        const std::string_view rest = s_.substr(i);
        return rest.size() < literal.size() && literal.starts_with(rest);
    }

    Verdict end(std::size_t i) const {
        return i == s_.size() ? Verdict{.viable = true, .complete = true} : Verdict{};
    }

    // Free text up to the first opener. An excluded string ends it, unless the text from an
    // earlier position is still a prefix of the opener.
    Verdict free(std::size_t i) const {
        bool opener_ahead = false;
        for (std::size_t j = i;; ++j) {
            if (j == s_.size()) { return Verdict{.viable = true, .complete = true}; }
            const std::string_view rest = s_.substr(j);
            if (rest.starts_with(kOpener)) { return block(j + kOpener.size()); }
            opener_ahead = opener_ahead || partial(j, kOpener);
            for (const std::string_view excluded : kExcluded) {
                if (rest.starts_with(excluded)) { return Verdict{.viable = opener_ahead}; }
            }
        }
    }

    Verdict block(std::size_t i) const {
        return invoke(i, [this](std::size_t j) { return after_invoke(j); });
    }

    Verdict after_invoke(std::size_t i) const {
        Verdict v = lit(i, kBlockClose, [this](std::size_t j) { return end(j); });
        v |= lit(i, "\n", [this](std::size_t j) {
            return invoke(j, [this](std::size_t m) { return after_invoke(m); });
        });
        return v;
    }

    Verdict invoke(std::size_t i, const K& k) const {
        Verdict v = lit(i, "<｜DSML｜ invoke name=\"read_file\">\n",
                        [&](std::size_t j) { return params(j, 0, k); });
        v |= lit(i, "<｜DSML｜ invoke name=\"ls\">\n</｜DSML｜ invoke>", k);
        return v;
    }

    Verdict params(std::size_t i, unsigned used, const K& k) const {
        Verdict v;
        if ((used & 1U) != 0) { v |= lit(i, "</｜DSML｜ invoke>", k); }
        for (std::size_t p = 0; p < kReadFile.size(); ++p) {
            if ((used >> p & 1U) != 0) { continue; }
            const Param& param = kReadFile[p];
            const std::string head =
                "<｜DSML｜ parameter name=\"" + std::string(param.name) + "\" string=\"";
            v |= lit(i, head, [&, p](std::size_t j) {
                return value(j, param.type, [&, p](std::size_t m) {
                    return lit(m, kParamClose,
                               [&, p](std::size_t r) { return params(r, used | 1U << p, k); });
                });
            });
        }
        return v;
    }

    Verdict value(std::size_t i, Param::Type type, const K& k) const {
        switch (type) {
        case Param::Type::String:
            return lit(i, "true\">", [&](std::size_t j) { return raw(j, k); });
        case Param::Type::Mode: {
            Verdict v = lit(i, "true\">text", k);
            v |= lit(i, "true\">bytes", k);
            return v;
        }
        case Param::Type::Boolean: {
            Verdict v = lit(i, "false\">true", k);
            v |= lit(i, "false\">false", k);
            return v;
        }
        case Param::Type::Integer:
            return lit(i, "false\">", [&](std::size_t j) { return integer(j, k); });
        }
        return {};
    }

    Verdict raw(std::size_t i, const K& k) const {
        Verdict v;
        for (std::size_t j = i;;) {
            v |= k(j);
            if (j == s_.size()) {
                v.viable = true;
                return v;
            }
            if (s_.substr(j).starts_with(kRawStop)) { return v; }
            const auto lead = static_cast<unsigned char>(s_[j++]);
            if (lead < 0x80) { continue; }
            const std::size_t rest = lead >= 0xC2 && lead <= 0xDF   ? 1
                                     : lead >= 0xE0 && lead <= 0xEF ? 2
                                     : lead >= 0xF0 && lead <= 0xF4 ? 3
                                                                    : 0;
            if (rest == 0) { return v; }
            for (std::size_t c = 0; c < rest; ++c) {
                if (j == s_.size()) {
                    v.viable = true;
                    return v;
                }
                const auto byte = static_cast<unsigned char>(s_[j++]);
                if (byte < 0x80 || byte > 0xBF ||
                    (c == 0 && ((lead == 0xE0 && byte < 0xA0) || (lead == 0xED && byte > 0x9F) ||
                                (lead == 0xF0 && byte < 0x90) || (lead == 0xF4 && byte > 0x8F)))) {
                    return v;
                }
            }
        }
    }

    Verdict integer(std::size_t i, const K& k) const {
        std::size_t j = i;
        if (j < s_.size() && s_[j] == '-') { ++j; }
        if (j == s_.size()) { return Verdict{.viable = true}; }
        if (s_[j] == '0') { return k(j + 1); }
        if (s_[j] < '1' || s_[j] > '9') { return {}; }
        Verdict v;
        for (++j;; ++j) {
            v |= k(j);
            if (j == s_.size()) {
                v.viable = true;
                return v;
            }
            if (s_[j] < '0' || s_[j] > '9') { return v; }
        }
    }

    std::string_view s_;
};

std::string declared_tool(std::string_view name, std::string_view parameters) {
    return R"({"type":"function","function":{"name":")" + std::string(name) + R"(","parameters":)" +
           std::string(parameters) + "}}";
}

const std::vector<std::string>& dsml_tools() {
    static const std::vector<std::string> tools{
        declared_tool(
            "read_file",
            R"({"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"},"mode":{"enum":["text","bytes"]},"follow":{"type":"boolean"}},"required":["path"],"additionalProperties":false})"),
        declared_tool("ls", R"({"type":"object","properties":{},"additionalProperties":false})")};
    return tools;
}

// Chat-mode tool masks (content from the first token) against the oracle over every token at
// every position of a response with free text, a two-invoke block and EOS.
void dsml_tool_masks(const Fixture& fx) {
    fi::TokenGrammarCompiler compiler(fx.tokenizer);
    const auto data = compiler.compile(dsml_tools(), false, std::nullopt);
    const std::string response =
        "Reading it now.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n"
        "<｜DSML｜ parameter name=\"limit\" string=\"false\">120</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"path\" string=\"true\">src/a <b>.cpp</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"mode\" string=\"true\">text</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"ls\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    // The model writes the markup with the DSML token; the encoder's framing spells it so.
    const std::vector<TokenId> ids = fx.tokenizer->encode_trusted(response);
    grammar::TokenGrammarState state(data->mask);
    std::string prefix;
    const std::size_t words = state.mask_words();
    std::vector<std::uint32_t> mask(words);
    for (std::size_t pos = 0; pos <= ids.size(); ++pos) {
        const std::array<TokenId, 1> root{0};
        const std::array<std::int32_t, 1> parent{-1};
        state.fill_masks(root, parent, mask);
        std::size_t mismatches = 0;
        for (std::size_t id = 0; id < fi::kTokenDomain; ++id) {
            const auto token         = static_cast<TokenId>(id);
            const std::string& bytes = fx.vocabulary.token_bytes[id];
            bool expected            = false;
            if (token == fi::kEosToken) {
                expected = DsmlOracle(prefix).run().complete;
            } else if (!bytes.empty()) {
                expected = DsmlOracle(prefix + bytes).run().viable;
            }
            if (allowed(mask, token) != expected && ++mismatches <= 3) {
                std::cerr << "dsml mismatch at " << pos << " token " << id << " ("
                          << nlohmann::json(bytes).dump(-1, ' ', false,
                                                        nlohmann::json::error_handler_t::replace)
                          << ") expected=" << expected << '\n';
            }
        }
        check(mismatches == 0, "DSML mask equals the oracle at " + std::to_string(pos) + " after " +
                                   nlohmann::json(prefix).dump());
        if (pos == ids.size()) { break; }
        state.preview(std::span(&ids[pos], 1));
        state.commit_preview();
        prefix += fx.vocabulary.token_bytes[static_cast<std::size_t>(ids[pos])];
    }

    // The thinking-mode prologue keeps the DSML token out of reasoning; the close ends it.
    const auto thinking = compiler.compile(dsml_tools(), true, std::nullopt);
    grammar::TokenGrammarState reasoning(thinking->mask);
    const std::array<TokenId, 1> root{0};
    const std::array<std::int32_t, 1> parent{-1};
    reasoning.fill_masks(root, parent, mask);
    check(!allowed(mask, fi::kDsmlToken) && allowed(mask, fi::kThinkCloseToken) &&
              !allowed(mask, fi::kEosToken),
          "tool reasoning excludes the DSML token and EOS and admits the close");

    // Tool grammars are compiled once: the same declarations hit the compiler's cache.
    const auto again_begin = std::chrono::steady_clock::now();
    static_cast<void>(compiler.compile(dsml_tools(), false, std::nullopt));
    const double again_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - again_begin)
            .count();
    std::cout << "dsml tool grammar recompile_ms=" << again_ms << '\n';
    check(again_ms < 50.0, "a repeated tool declaration set compiles from the cache");
}

// Content-mode DSML rules are byte grammars. All segmentations at a reachable offset have
// the same matcher state, so token-prefix reachability covers the special DSML token, ordinary
// BPE, byte splits, and tokens straddling syntax boundaries without enumerating duplicate paths.
using ByteTokenIndex = std::array<std::vector<TokenId>, 256>;

bool has_accepted_encoding(const Fixture& fx, const ByteTokenIndex& by_first_byte,
                           const fi::TokenGrammarData& grammar_data, const std::string& text) {
    xgrammar::GrammarMatcher matcher(grammar_data.mask->compiled);
    std::vector<bool> reachable(text.size() + 1);
    reachable.front()   = true;
    std::size_t current = 0;
    for (std::size_t pos = 0; pos <= text.size(); ++pos) {
        if (!reachable[pos]) { continue; }
        if (pos != current && !matcher.AcceptString(text.substr(current, pos - current))) {
            throw std::logic_error("token and byte DSML matchers disagree");
        }
        current = pos;
        if (pos == text.size()) { return matcher.AcceptToken(fi::kEosToken); }
        for (const TokenId token : by_first_byte[static_cast<unsigned char>(text[pos])]) {
            const auto& bytes     = fx.vocabulary.token_bytes.at(static_cast<std::size_t>(token));
            const std::size_t end = pos + bytes.size();
            if (end <= text.size() && !reachable[end] &&
                std::string_view(text).substr(pos).starts_with(bytes) &&
                matcher.AcceptToken(token)) {
                reachable[end] = true;
                matcher.Rollback(1);
            }
        }
    }
    return false;
}

void dsml_parameter_masks(const Fixture& fx) {
    fi::TokenGrammarCompiler compiler(fx.tokenizer);
    const auto compile = [&](std::string_view value) {
        const std::array tools{declared_tool(
            "check", R"({"type":"object","properties":{"action":)" + std::string(value) +
                         R"(},"required":["action"],"additionalProperties":false})")};
        return compiler.compile(tools, false, std::nullopt);
    };
    const auto raw     = compile(R"({"type":"string","minLength":1})");
    const auto small   = compile(R"({"type":"string","minLength":2,"maxLength":3})");
    const auto json    = compile(R"({"type":"array","items":{"type":"object"}})");
    const auto counted = compile(R"({"type":"array","items":{"type":"string","minLength":1}})");
    ByteTokenIndex by_first_byte;
    for (std::size_t id = 0; id < fi::kTokenDomain; ++id) {
        const auto& bytes = fx.vocabulary.token_bytes[id];
        if (!bytes.empty() && static_cast<TokenId>(id) != fi::kEosToken) {
            by_first_byte[static_cast<unsigned char>(bytes.front())].push_back(
                static_cast<TokenId>(id));
        }
    }
    const auto block = [](std::string_view flag_and_body) {
        return "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"check\">\n"
               "<｜DSML｜ parameter name=\"action\" string=\"" +
               std::string(flag_and_body) +
               "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    };
    const auto accepts = [&](const fi::TokenGrammarData& data, std::string_view flag_and_body) {
        return has_accepted_encoding(fx, by_first_byte, data, block(flag_and_body));
    };
    std::string almost_stop = R"(true">/｜DSML｜ parameter)";
    almost_stop.pop_back();
    check(accepts(*raw, R"(true">status)") && accepts(*raw, almost_stop) &&
              !accepts(*raw, R"(true">)") && !accepts(*raw, R"(true">/｜DSML｜ parameter)") &&
              !accepts(*raw, R"(false">"">status</｜DSML｜ parameter id=")"),
          "raw minLength masks admit native text and reject an empty value, a stop, and the "
          "malformed JSON spelling");
    check(accepts(*small, R"(true">😀x)") && !accepts(*small, R"(true">😀)") &&
              !accepts(*small, R"(true">😀xyz)"),
          "small raw length bounds count Unicode scalars");
    check(!accepts(*json, R"(false">[{"text":"</｜DSML｜ parameter"}])") &&
              !accepts(*json, R"(false">[{"｜DSML｜":"text"}])") &&
              accepts(*json, R"(false">[{"\uFF5CDSML\uff5c":"，</\uFF5CDSML\uff5c parameter"}])") &&
              !accepts(*counted, R"(false">["｜DSML｜"])") &&
              accepts(*counted, R"(false">["\uff5cDSML\uff5c"])"),
          "nested JSON masks require escaped marks in keys, generic and counted strings");

    const auto number = compile(R"({"type":"number"})");
    check(accepts(*number, R"(false">1.7976931348623158e308)") &&
              accepts(*number, R"(false">17e307)") && accepts(*number, R"(false">0.0e400)") &&
              accepts(*number, R"(false">-4.9e-324)") &&
              !accepts(*number, R"(false">1.7976931348623159e308)") &&
              !accepts(*number, R"(false">18e307)") && !accepts(*number, R"(false">1e400)"),
          "numeric masks admit finite doubles but not overflowing scientific spellings");
    const auto nested_numbers = compile(R"({"type":"array","items":{}})");
    check(accepts(*nested_numbers, R"(false">[18446744073709551615,-9223372036854775808,1e308])") &&
              !accepts(*nested_numbers, R"(false">[{"n":1e400}])") &&
              !accepts(*nested_numbers, R"(false">[18446744073709551616])") &&
              !accepts(*nested_numbers, R"(false">[-9223372036854775809])"),
          "untyped nested JSON applies the finite-double and native integer limits");
    const auto bounded = compile(R"({"type":"number","minimum":1})");
    const auto integer = compile(R"({"type":"integer","maximum":0})");
    check(accepts(*bounded, R"(false">18446744073709551615)") &&
              !accepts(*bounded, R"(false">18446744073709551616)") &&
              !accepts(*bounded, R"(false">0.5)") &&
              accepts(*integer, R"(false">-9223372036854775808)") &&
              !accepts(*integer, R"(false">-9223372036854775809)"),
          "one-sided schema bounds do not bypass the native numeric domain");

    const std::array tools{declared_tool(
        "check",
        R"({"type":"object","properties":{"action":{"type":"string","minLength":1}},"required":["action"],"additionalProperties":true})")};
    std::ostringstream messages;

    struct ScopedCapture {
        std::streambuf* original;

        ~ScopedCapture() { std::clog.rdbuf(original); }
    };

    const auto open = [&] {
        const ScopedCapture capture{std::clog.rdbuf(messages.rdbuf())};
        const auto grammar = compiler.compile(tools, false, std::nullopt);
        (void)compiler.compile(tools, true, std::nullopt);
        (void)compiler.compile(tools, false, std::nullopt);
        return grammar;
    }();
    constexpr std::string_view record_prefix = "[tool_grammar] ";
    const auto log                           = messages.str();
    check(log.starts_with(record_prefix) && std::ranges::count(log, '\n') == 1,
          "one tool-set record covers repeated and reasoning-variant compilation");
    if (log.starts_with(record_prefix)) {
        const auto record = nlohmann::json::parse(log.substr(record_prefix.size()));
        check(record.contains("schema_hash") && record.at("tool_count") == 1 &&
                  record.at("constraints").at("check").at(".action").at("minLength") == "online" &&
                  record.at("constraints").at("check").at(".*").at("uniqueName") == "deferred",
              "the tool-set record identifies the schema and lists assertion placement");
    }
    check(!accepts(*open, R"(true">ready</｜DSML｜ parameter>
<｜DSML｜ parameter name="action" string="true">again)") &&
              accepts(*open, R"(true">ready</｜DSML｜ parameter>
<｜DSML｜ parameter name="action_extra" string="true">again)"),
          "open DSML schemas mask repeated declared keys without masking similar extra names");
    const auto keyed = compile(
        R"({"type":"object","properties":{"n":{"type":"integer"},"😀":{"type":"boolean"}},"required":["n"],"additionalProperties":true})");
    check(accepts(*keyed, R"(false">{"\u006E":1,"\uD83d\uDe00":true,"\u00E9":2,"file-path":3})") &&
              !accepts(*keyed, R"(false">{"n":1,"\u006e":2})") &&
              !accepts(*keyed, R"(false">{"n":1,"\uD83D\uDE00":42})") &&
              !accepts(*keyed, R"(false">{"n":"not an integer","\u006e":1})"),
          "decoded keys take only their declared transition, including escaped aliases");
}

// Per-round CPU fill time of four lanes of K5 chains (root plus five drafts each) walking a
// document; the drafts are the document's next tokens, the speculative case that matters.
void bench(const Fixture& fx, const std::string& name, const std::string& schema,
           const std::string& document, bool enforce) {
    const auto cold_begin = std::chrono::steady_clock::now();
    const auto data       = fx.compiler->compile_response(
        OutputConstraint{OutputConstraintKind::JsonSchema, schema}, std::nullopt);
    const double compile_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cold_begin)
            .count();
    const auto ids              = fx.tokenizer->encode_trusted(document);
    constexpr std::size_t lanes = 4;
    constexpr std::size_t width = 6;
    std::vector<grammar::TokenGrammarState> states;
    states.reserve(lanes);
    for (std::size_t lane = 0; lane < lanes; ++lane) { states.emplace_back(data); }
    const std::size_t words = states.front().mask_words();
    std::vector<std::uint32_t> masks(width * words);
    std::vector<std::int32_t> parents(width);
    for (std::size_t n = 0; n < width; ++n) { parents[n] = static_cast<std::int32_t>(n) - 1; }
    std::vector<TokenId> nodes(width);
    double total       = 0.0;
    double worst       = 0.0;
    std::size_t rounds = 0;
    for (std::size_t pos = 0; pos + width - 1 <= ids.size(); ++pos) {
        nodes[0] = 0;
        std::copy_n(ids.begin() + static_cast<std::ptrdiff_t>(pos), width - 1, nodes.begin() + 1);
        const auto begin = std::chrono::steady_clock::now();
        for (auto& state : states) { state.fill_masks(nodes, parents, masks); }
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                .count();
        total += ms;
        worst = std::max(worst, ms);
        ++rounds;
        for (auto& state : states) {
            state.preview(std::span(&ids[pos], 1));
            state.commit_preview();
        }
    }
    const double mean = total / static_cast<double>(rounds);
    std::cout << "bench " << name << ": compile_ms=" << compile_ms << " rounds=" << rounds
              << " C4K5_round_mean_ms=" << mean << " max_ms=" << worst << '\n';
    // Far above the measured range; a fallback to the grammar-rule path costs hundreds of ms.
    // Wall-clock bounds are enforced only in the dedicated --bench run, not under sanitizers.
    if (enforce) { check(mean < 10.0, "C4 K5 mask fill stays in the FSM path: " + name); }
}

void benches(const Fixture& fx, bool enforce) {
    const std::string gate =
        R"({"type":"object","properties":{"cue":{"type":"string","maxLength":120},"form":{"type":"string","enum":["news_report","opinion_labeled","review_or_advice","promotional","other"]},"issue":{"type":"string","maxLength":120},"supported":{"type":"boolean"}},"required":["cue","form","issue","supported"],"additionalProperties":false})";
    bench(fx, "gate maxLength 120", gate,
          "{\"cue\": \"" + body(119) + "\", \"form\": \"other\", \"issue\": \"" + body(120) +
              "\", \"supported\": false}",
          enforce);
    const std::string audio =
        R"({"type":"object","properties":{"intro":{"type":"string","minLength":1,"maxLength":120},"outro":{"type":"string","minLength":1,"maxLength":500},"segments":{"type":"array","maxItems":5,"items":{"type":"object","properties":{"title":{"type":"string","minLength":1,"maxLength":120},"narration":{"type":"string","minLength":1,"maxLength":4096}},"required":["title","narration"],"additionalProperties":false}}},"required":["intro","outro","segments"],"additionalProperties":false})";
    bench(fx, "audio maxLength 120/500/4096", audio,
          "{\n  \"intro\": \"" + body(118) + "\",\n  \"outro\": \"" + body(499) +
              "\",\n  \"segments\": [\n    {\"title\": \"" + body(40) + "\", \"narration\": \"" +
              body(4095) + "\"}\n  ]\n}",
          enforce);
    const std::string topics =
        R"({"type":"object","properties":{"topic":{"type":["string","null"],"minLength":30}},"required":["topic"],"additionalProperties":false})";
    bench(fx, "topics minLength 30", topics, "{\"topic\": \"" + body(200) + "\"}", enforce);
}

} // namespace

int main(int argc, char** argv) {
    const bool bench_only = argc == 2 && std::string_view(argv[1]) == "--bench";
    if (argc != 1 && !bench_only) { return 2; }
    Fixture fx;
    fx.tokenizer = load_deepseek_tokenizer();
    if (!fx.tokenizer) { return kSkipExitCode; }
    fx.vocabulary = fx.tokenizer->grammar_vocabulary();
    fx.compiler   = std::make_unique<grammar::TokenGrammarCompiler>(
        fi::kTokenDomain, [tokenizer = fx.tokenizer] { return tokenizer->grammar_vocabulary(); });
    if (!bench_only) {
        mask_oracle(fx);
        reasoning_prologue(fx);
        dsml_tool_masks(fx);
        dsml_parameter_masks(fx);
    }
    benches(fx, bench_only);
    std::cout << "deepseek grammar failures=" << failures << '\n';
    return failures == 0 ? 0 : 1;
}
