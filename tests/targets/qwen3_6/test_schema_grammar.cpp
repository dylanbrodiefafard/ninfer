#include <xgrammar/xgrammar.h>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

xgrammar::CompiledGrammar compile(xgrammar::GrammarCompiler& compiler, const std::string& schema,
                                  bool any_order) {
    return compiler.CompileJSONSchema(schema, false, std::nullopt,
                                      std::pair<std::string, std::string>{",", ":"}, true,
                                      std::nullopt, any_order);
}

int finite_language(bool any_order) {
    const std::string schema = R"({
        "type":"object",
        "properties":{
            "a":{"enum":[0,1]},
            "b":{"enum":["é",null]},
            "c":{"enum":[true]}
        },
        "required":["a"],"minProperties":2,"maxProperties":2,
        "additionalProperties":false
    })";
    std::set<std::string> words;
    for (const std::string a : {"0", "1"}) {
        for (const std::string tail : {"\"b\":\"é\"", "\"b\":null", "\"c\":true"}) {
            std::string ordered("{\"a\":");
            ordered.append(a).append(",").append(tail).append("}");
            words.insert(std::move(ordered));
            if (any_order) {
                std::string reversed("{");
                reversed.append(tail).append(",\"a\":").append(a).append("}");
                words.insert(std::move(reversed));
            }
        }
    }
    const std::vector<std::string> vocab{"{",
                                         "}",
                                         ",",
                                         ":",
                                         "\"",
                                         "a",
                                         "b",
                                         "c",
                                         "0",
                                         "1",
                                         "é",
                                         "null",
                                         "true",
                                         "false",
                                         "\"a\":",
                                         "0,\"b\":",
                                         "\"é\"}",
                                         "null}",
                                         "true,\"a\":1}",
                                         "{\"b\":null,\"a\":",
                                         "{\"a\":0,\"b\":null}",
                                         " ",
                                         "<eos>"};
    const int stop = static_cast<int>(vocab.size() - 1);
    xgrammar::GrammarCompiler compiler(xgrammar::TokenizerInfo(vocab, xgrammar::VocabType::RAW,
                                                               static_cast<int>(vocab.size()),
                                                               std::vector<std::int32_t>{stop}),
                                       1, false);
    const auto grammar      = compile(compiler, schema, any_order);
    const auto can_complete = [&](const std::string& prefix) {
        const auto next = words.lower_bound(prefix);
        return next != words.end() && next->starts_with(prefix);
    };
    std::set<std::string> prefixes{"",
                                   "{}",
                                   "{\"a\":0}",
                                   "{\"b\":null}",
                                   "{\"a\":0,\"a\":1}",
                                   "{\"a\":0,\"d\":null}",
                                   "{\"a\":0,\"b\":null,\"c\":true}",
                                   "{\"b\":null,\"a\":0}"};
    // A finite schema supplies an independent, exhaustive completion oracle.
    // Include every UTF-8 character boundary and token spellings crossing rules.
    for (const auto& word : words) {
        for (std::size_t i = 0; i <= word.size(); ++i) {
            if (i != word.size() && (static_cast<unsigned char>(word[i]) & 0xc0u) == 0x80u) {
                continue;
            }
            prefixes.insert(word.substr(0, i));
        }
    }
    int failures = 0;
    for (const auto& prefix : prefixes) {
        xgrammar::GrammarMatcher matcher(grammar);
        const bool accepted = matcher.AcceptString(prefix);
        const bool complete = words.contains(prefix);
        if (accepted != can_complete(prefix) || (accepted && matcher.IsCompleted()) != complete) {
            std::cerr << "schema language mismatch: order=" << any_order << " " << prefix << '\n';
            ++failures;
        }
        if (!accepted) { continue; }
        std::vector<std::uint32_t> bits((vocab.size() + 31) / 32);
        std::int64_t shape = static_cast<std::int64_t>(bits.size());
        DLTensor mask{.data        = bits.data(),
                      .device      = {kDLCPU, 0},
                      .ndim        = 1,
                      .dtype       = {kDLInt, 32, 1},
                      .shape       = &shape,
                      .strides     = nullptr,
                      .byte_offset = 0};
        (void)matcher.FillNextTokenBitmask(&mask);
        for (int token = 0; token <= stop; ++token) {
            const bool expected = token == stop ? complete : can_complete(prefix + vocab[token]);
            auto branch         = matcher.Fork();
            const bool masked   = (bits[token / 32] & (1u << (token % 32))) != 0;
            if (masked != expected || branch.AcceptToken(token) != expected) {
                std::cerr << "schema token mismatch: order=" << any_order << " " << prefix
                          << " token=" << token << '\n';
                ++failures;
            }
        }
    }
    return failures;
}

// Use XGrammar's mask diagnostic to count the candidates subject to runtime reparsing,
// not wall time. The diagnostic reports one uncertainty count per active parser state.
std::optional<std::size_t> uncertain_mask_candidates(xgrammar::GrammarMatcher& matcher,
                                                     DLTensor& mask) {
    std::ostringstream diagnostics;
    {
        struct RestoreStderr {
            std::streambuf* previous;

            ~RestoreStderr() { std::cerr.rdbuf(previous); }
        } restore{std::cerr.rdbuf(diagnostics.rdbuf())};

        (void)matcher.FillNextTokenBitmask(&mask, 0, true);
    }
    constexpr std::string_view field = ", uncertain_num=";
    const std::string text           = diagnostics.str();
    std::optional<std::size_t> total;
    for (std::size_t pos = text.find(field); pos != std::string::npos;
         pos             = text.find(field, pos)) {
        pos += field.size();
        std::size_t count = 0;
        const auto [end, error] =
            std::from_chars(text.data() + pos, text.data() + text.size(), count);
        if (error != std::errc{} || end == text.data() + text.size() || *end != ',') {
            return std::nullopt;
        }
        total = total.value_or(0) + count;
    }
    return total;
}

class CountedMaskOracle {
public:
    CountedMaskOracle(std::string_view name, const std::string& schema,
                      std::vector<std::string> vocab, bool any_order = false)
        : name_(name), vocab_(with_eos(std::move(vocab))),
          grammar_(build(schema, vocab_, any_order)) {}

    [[nodiscard]] xgrammar::GrammarMatcher matcher() const {
        return xgrammar::GrammarMatcher(grammar_);
    }

    [[nodiscard]] int failures() const { return failures_; }

    void check_mask(xgrammar::GrammarMatcher& matcher, const std::string& prefix,
                    std::optional<std::size_t> uncertainty_budget = std::nullopt,
                    std::initializer_list<std::pair<std::string_view, bool>> language = {}) {
        // Replay text on a fresh matcher so a bad fork or rollback cannot contaminate
        // the oracle. AcceptString checks bytes without consulting the token mask.
        auto oracle = this->matcher();
        if (!oracle.AcceptString(prefix)) {
            throw std::runtime_error("counted-string fixture rejected: " + prefix);
        }
        std::vector<std::uint32_t> bits((vocab_.size() + 31) / 32);
        auto shape = static_cast<std::int64_t>(bits.size());
        DLTensor mask{.data        = bits.data(),
                      .device      = {kDLCPU, 0},
                      .ndim        = 1,
                      .dtype       = {kDLInt, 32, 1},
                      .shape       = &shape,
                      .strides     = nullptr,
                      .byte_offset = 0};
        if (uncertainty_budget) {
            const auto candidates = uncertain_mask_candidates(matcher, mask);
            if (!candidates || *candidates > *uncertainty_budget) {
                std::cerr << "counted-string uncertainty budget exceeded or missing: " << name_
                          << " prefix bytes=" << prefix.size() << " candidates="
                          << (candidates ? std::to_string(*candidates) : "missing") << '\n';
                ++failures_;
            }
        } else {
            (void)matcher.FillNextTokenBitmask(&mask);
        }
        const auto allowed = [&](std::size_t id) {
            return (bits[id / 32] & (1u << (id % 32))) != 0;
        };
        for (std::size_t id = 0; id < vocab_.size(); ++id) {
            auto probe = oracle.Fork();
            const bool expected =
                id == vocab_.size() - 1 ? oracle.IsCompleted() : probe.AcceptString(vocab_[id]);
            if (allowed(id) != expected) {
                std::cerr << "counted-string mask mismatch: " << name_
                          << " prefix bytes=" << prefix.size() << " token=" << id << " ("
                          << vocab_[id] << ") expected=" << expected << '\n';
                ++failures_;
            }
        }
        for (const auto& [piece, expected] : language) {
            if (allowed(token_id(piece)) != expected) {
                std::cerr << "counted-string language mismatch: " << name_
                          << " prefix bytes=" << prefix.size() << " token=" << piece
                          << " expected=" << expected << '\n';
                ++failures_;
            }
        }
    }

    void advance(xgrammar::GrammarMatcher& matcher, std::string_view piece) const {
        if (!matcher.AcceptToken(static_cast<std::int32_t>(token_id(piece)))) {
            throw std::runtime_error("counted-string draft token rejected: " + std::string(piece));
        }
    }

private:
    static std::vector<std::string> with_eos(std::vector<std::string> vocab) {
        vocab.emplace_back("<eos>");
        return vocab;
    }

    static xgrammar::CompiledGrammar build(const std::string& schema,
                                           const std::vector<std::string>& vocab, bool any_order) {
        const auto stop = static_cast<std::int32_t>(vocab.size() - 1);
        xgrammar::GrammarCompiler compiler(
            xgrammar::TokenizerInfo(vocab, xgrammar::VocabType::RAW, stop + 1, std::vector{stop}),
            1, false);
        return compile(compiler, schema, any_order);
    }

    [[nodiscard]] std::size_t token_id(std::string_view piece) const {
        const auto found = std::find(vocab_.begin(), vocab_.end(), piece);
        if (found == vocab_.end()) {
            throw std::runtime_error("counted-string fixture missing token: " + std::string(piece));
        }
        return static_cast<std::size_t>(found - vocab_.begin());
    }

    std::string name_;
    std::vector<std::string> vocab_;
    xgrammar::CompiledGrammar grammar_;
    int failures_{};
};

int counted_string_masks(int minimum, std::optional<int> maximum) {
    auto length = R"("minLength":)" + std::to_string(minimum);
    if (maximum) { length += R"(,"maxLength":)" + std::to_string(*maximum); }
    const std::string schema = R"({"type":"object","properties":{"s":{"type":"string",)" + length +
                               R"(}},"required":["s"],"additionalProperties":false})";
    const std::string open   = "{\"s\":\"";
    // A RAW tokenizer can emit partial UTF-8, partial escapes, and pieces that span
    // both a decoded scalar and the surrounding JSON syntax.
    const std::vector<std::string> vocab{open,
                                         open + "abc",
                                         "a",
                                         "b",
                                         "ab",
                                         "abc",
                                         "abcd",
                                         "with space",
                                         "a\\",
                                         "a\xf0\x9f",
                                         "é",
                                         "😀",
                                         "é漢",
                                         "é😀\"}",
                                         "\xf0\x9f",
                                         "\x98\x80",
                                         "\x98\x80\"}",
                                         "\"",
                                         "}",
                                         "\"}",
                                         "\"}x",
                                         "\n",
                                         "\\",
                                         R"(\n)",
                                         R"(\n"})",
                                         R"(\""})",
                                         R"(\u0041)",
                                         R"(\u00)",
                                         "41",
                                         "41\"}",
                                         R"(\uD83D)",
                                         R"(\uDE00)",
                                         R"(\uDE00"})",
                                         R"(\uD83D\uDE00"})",
                                         R"(a\uD83D\uDE00)",
                                         R"(\uD83D\u0041"})",
                                         R"(\x41)"};
    CountedMaskOracle oracle(length, schema, vocab);
    constexpr std::size_t budget = 10;
    const auto check_mask        = [&](xgrammar::GrammarMatcher& matcher, const std::string& prefix,
                                       bool check_cache = false) {
        oracle.check_mask(matcher, prefix, check_cache ? std::optional{budget} : std::nullopt);
    };
    const auto advance = [&](xgrammar::GrammarMatcher& matcher, std::string_view piece) {
        oracle.advance(matcher, piece);
    };
    const auto check_drafts = [&](xgrammar::GrammarMatcher& committed, const std::string& prefix,
                                  const std::vector<std::vector<std::string>>& drafts) {
        for (const auto& draft : drafts) {
            auto branch = committed.Fork();
            auto text   = prefix;
            for (const auto& piece : draft) {
                advance(branch, piece);
                text += piece;
                check_mask(branch, text);
            }
            for (auto piece = draft.rbegin(); piece != draft.rend(); ++piece) {
                branch.Rollback();
                text.resize(text.size() - piece->size());
                check_mask(branch, text);
            }
            check_mask(committed, prefix);
        }
    };

    auto committed = oracle.matcher();
    advance(committed, open);
    check_mask(committed, open);
    advance(committed, "é");
    const auto prefix = open + "é";
    check_mask(committed, prefix, true);

    if ((maximum && *maximum > 3) || minimum > 2) {
        if (minimum > 1) {
            auto near_min = committed.Fork();
            const std::string padding(static_cast<std::size_t>(minimum - 2), 'a');
            if (!padding.empty() && !near_min.AcceptString(padding)) {
                throw std::runtime_error("counted-string padding rejected: " + length);
            }
            const auto before_min = prefix + padding;
            check_mask(near_min, before_min, true);
            advance(near_min, "a");
            check_mask(near_min, before_min + "a", true);
            near_min.Rollback();
            check_mask(near_min, before_min);
        }
        if (!maximum) { return oracle.failures(); }
        const std::string padding(static_cast<std::size_t>(*maximum - 4), 'a');
        if (!committed.AcceptString(padding)) {
            throw std::runtime_error("counted-string padding rejected: " + length);
        }
        check_mask(committed, prefix + padding, true); // Three slots, below a longer token.
        // One slot left. Finishing an in-flight scalar is legal, starting another
        // (even only the first byte of an escape/UTF-8 sequence) is not.
        advance(committed, "ab");
        const auto near_max = prefix + padding + "ab";
        check_mask(committed, near_max, true);
        const std::vector<std::vector<std::string>> drafts{{"\"}"},
                                                           {"a", "\"}"},
                                                           {"\xf0\x9f", "\x98\x80\"}"},
                                                           {R"(\uD83D)", R"(\uDE00"})"},
                                                           {R"(\u00)", "41", "\"}"}};
        check_drafts(committed, near_max, drafts);
        return oracle.failures();
    }

    // Fork from one scalar, then branch through different counts and partially
    // consumed scalars. Roll back across those same boundaries, including closure.
    std::vector<std::vector<std::string>> drafts{{"é漢", "\"}"},
                                                 {R"(\uD83D)", R"(\uDE00"})"},
                                                 {"\xf0\x9f", "\x98\x80", R"(\n"})"},
                                                 {R"(\u00)", "41", R"(\""})"}};
    if (!maximum) { drafts.push_back({"abc", R"(\uD83D\uDE00"})"}); }
    check_drafts(committed, prefix, drafts);
    auto after_min = committed.Fork();
    advance(after_min, "a");
    const auto min_prefix = prefix + "a";
    check_mask(after_min, min_prefix, true);
    auto finish                         = after_min.Fork();
    const std::string close_with_scalar = R"(\uD83D\uDE00"})";
    advance(finish, close_with_scalar);
    check_mask(finish, min_prefix + close_with_scalar);
    finish.Rollback();
    check_mask(finish, min_prefix);
    committed.Rollback();
    check_mask(committed, open);
    check_mask(after_min, min_prefix);
    return oracle.failures();
}

// These pieces have known decoded lengths, independent of the grammar. In particular,
// neither the UTF-8 byte count nor the number of UTF-16 escapes is the scalar count.
constexpr std::string_view two_scalars = R"(é\uD83D\uDE00)";
constexpr int two_scalars_length       = 2;

bool within_string_bounds(int length, int minimum, std::optional<int> maximum) {
    return length >= minimum && (!maximum || length <= *maximum);
}

std::vector<std::string> shared_scalar_vocab(std::vector<std::string> vocab) {
    // Each multi-scalar body-only token is uncertain on the adaptive fallback.
    // The quote-crossing vocabulary below fits comfortably within the work budget.
    for (const char ch : std::string_view("abcdefghijklmnopqrstuvwxyz")) {
        vocab.emplace_back(2, ch);
    }
    return vocab;
}

constexpr std::size_t shared_scalar_budget = 12;

int nullable_string_masks(int minimum, std::optional<int> maximum) {
    const auto bounds       = maximum ? R"("maxLength":)" + std::to_string(*maximum)
                                      : R"("minLength":)" + std::to_string(minimum);
    const auto schema       = R"({"type":"object","properties":{"s":{"type":["string","null"],)" +
                              bounds + R"(}},"required":["s"],"additionalProperties":false})";
    const std::string key   = R"({"s":)";
    const auto open         = key + '"';
    const std::string close = "\"}";
    const std::string one_then_close = R"(\uD83D\uDE00"})";
    const std::string two_then_close = R"(é\n"})";
    CountedMaskOracle oracle(bounds, schema,
                             shared_scalar_vocab({key, open, "\"", "a", "null}", "nul", "l}", close,
                                                  one_then_close, two_then_close}));
    auto committed = oracle.matcher();
    oracle.check_mask(committed, "", std::nullopt, {{open, true}});
    oracle.advance(committed, key);
    oracle.check_mask(committed, key, std::nullopt, {{"null}", true}, {"\"", true}});
    auto null_branch = committed.Fork();
    oracle.advance(null_branch, "nul");
    oracle.check_mask(null_branch, key + "nul", std::nullopt, {{"l}", true}, {close, false}});
    oracle.advance(null_branch, "l}");
    oracle.check_mask(null_branch, key + "null}", std::nullopt, {{"<eos>", true}});

    auto string_branch = committed.Fork();
    oracle.advance(string_branch, "\"");
    oracle.check_mask(string_branch, open, shared_scalar_budget,
                      {{close, within_string_bounds(0, minimum, maximum)}});
    const int before = maximum.value_or(minimum) - 1;
    const auto body  = std::string(two_scalars) + std::string(before - two_scalars_length, 'a');
    if (!string_branch.AcceptString(body)) {
        throw std::runtime_error("nullable string fixture rejected: " + bounds);
    }
    const auto prefix = open + body;
    oracle.check_mask(string_branch, prefix, shared_scalar_budget,
                      {{close, within_string_bounds(before, minimum, maximum)},
                       {one_then_close, within_string_bounds(before + 1, minimum, maximum)},
                       {two_then_close, within_string_bounds(before + 2, minimum, maximum)}});
    auto finish = string_branch.Fork();
    oracle.advance(finish, one_then_close);
    oracle.check_mask(finish, prefix + one_then_close, std::nullopt, {{"<eos>", true}});
    finish.Rollback();
    oracle.check_mask(finish, prefix, shared_scalar_budget);
    oracle.advance(string_branch, "a");
    oracle.check_mask(string_branch, prefix + 'a', std::nullopt,
                      {{close, within_string_bounds(before + 1, minimum, maximum)},
                       {one_then_close, within_string_bounds(before + 2, minimum, maximum)}});
    oracle.check_mask(committed, key, std::nullopt, {{"null}", true}});
    return oracle.failures();
}

int sibling_string_masks(bool any_order) {
    const std::string schema            = R"({"type":"object","properties":{
        "long":{"type":"string","maxLength":120},"short":{"type":"string","maxLength":5}},
        "required":["long","short"],"additionalProperties":false})";
    constexpr int long_max              = 120;
    constexpr int short_max             = 5;
    const std::string open              = R"({"long":")";
    const std::string cross             = R"(a","short":")";
    const std::string cross_with_scalar = cross + "é";
    const std::string long_over         = "a" + cross;
    const std::string exact             = cross + "abcde\"}";
    const std::string short_over        = cross + "abcdef\"}";
    const std::string draft             = "abcd";
    const std::string close             = "\"}";
    const std::string one_then_close    = R"(\n"})";
    CountedMaskOracle oracle(any_order ? "siblings any order" : "siblings ordered", schema,
                             shared_scalar_vocab({open, cross, cross_with_scalar, long_over, exact,
                                                  short_over, draft, close, one_then_close, "a"}),
                             any_order);
    auto committed = oracle.matcher();
    oracle.advance(committed, open);
    const int before = long_max - 1;
    const auto body  = std::string(before - two_scalars_length, 'a') + std::string(two_scalars);
    if (!committed.AcceptString(body)) { throw std::runtime_error("sibling fixture rejected"); }
    const auto prefix      = open + body;
    const auto check_first = [&](xgrammar::GrammarMatcher& matcher) {
        oracle.check_mask(matcher, prefix, shared_scalar_budget,
                          {{cross, within_string_bounds(before + 1, 0, long_max)},
                           {long_over, within_string_bounds(before + 2, 0, long_max)},
                           {exact, within_string_bounds(before + 1, 0, long_max) &&
                                       within_string_bounds(5, 0, short_max)},
                           {short_over, within_string_bounds(before + 1, 0, long_max) &&
                                            within_string_bounds(6, 0, short_max)}});
    };
    check_first(committed);
    for (const auto& boundary : {cross, cross_with_scalar}) {
        const int initial = boundary == cross ? 0 : 1;
        auto branch       = committed.Fork();
        oracle.advance(branch, boundary);
        oracle.check_mask(branch, prefix + boundary, shared_scalar_budget, {{draft, true}});
        oracle.advance(branch, draft);
        auto next = prefix + boundary;
        next += draft;
        const int length = initial + 4;
        oracle.check_mask(branch, next,
                          length < short_max ? std::optional{shared_scalar_budget} : std::nullopt,
                          {{close, within_string_bounds(length, 0, short_max)},
                           {one_then_close, within_string_bounds(length + 1, 0, short_max)}});
        auto finish = branch.Fork();
        oracle.advance(finish, initial == 0 ? one_then_close : close);
        oracle.check_mask(finish, next + (initial == 0 ? one_then_close : close), std::nullopt,
                          {{"<eos>", true}});
        branch.Rollback(2);
        check_first(branch);
        check_first(committed);
    }
    return oracle.failures();
}

int array_string_masks() {
    const std::string schema         = R"({"type":"object","properties":{"segments":{
        "type":"array","minItems":1,"maxItems":2,"items":{"type":"object","properties":{
        "topic_id":{"type":"integer"},"text":{"type":"string","minLength":1,"maxLength":120}},
        "required":["topic_id","text"],"additionalProperties":false}}},
        "required":["segments"],"additionalProperties":false})";
    constexpr int minimum            = 1;
    constexpr int maximum            = 120;
    const std::string open           = R"({"segments":[{"topic_id":1,"text":")";
    const std::string cross          = R"("},{"topic_id":2,"text":")";
    const std::string wrapped        = "a" + cross;
    const std::string close          = "\"}]}";
    const std::string one_then_close = R"(\uD83D\uDE00"}]})";
    CountedMaskOracle oracle(
        "array item text", schema,
        shared_scalar_vocab({open, cross, wrapped, "a" + wrapped, close, one_then_close,
                             cross + close, wrapped + one_then_close, "a"}));
    auto committed = oracle.matcher();
    oracle.advance(committed, open);
    oracle.check_mask(committed, open, shared_scalar_budget,
                      {{close, within_string_bounds(0, minimum, maximum)},
                       {one_then_close, within_string_bounds(1, minimum, maximum)}});
    const int before = maximum - 1;
    const auto body  = std::string(before - two_scalars_length, 'a') + std::string(two_scalars);
    if (!committed.AcceptString(body)) { throw std::runtime_error("array fixture rejected"); }
    const auto prefix      = open + body;
    const auto check_first = [&](xgrammar::GrammarMatcher& matcher) {
        oracle.check_mask(
            matcher, prefix, shared_scalar_budget,
            {{wrapped, within_string_bounds(before + 1, minimum, maximum)},
             {"a" + wrapped, within_string_bounds(before + 2, minimum, maximum)},
             {cross + close, within_string_bounds(0, minimum, maximum)},
             {wrapped + one_then_close, within_string_bounds(before + 1, minimum, maximum) &&
                                            within_string_bounds(1, minimum, maximum)}});
    };
    check_first(committed);
    auto branch = committed.Fork();
    oracle.advance(branch, wrapped);
    const auto second = prefix + wrapped;
    oracle.check_mask(branch, second, shared_scalar_budget,
                      {{close, within_string_bounds(0, minimum, maximum)},
                       {one_then_close, within_string_bounds(1, minimum, maximum)},
                       {"aa", true}});
    oracle.advance(branch, one_then_close);
    oracle.check_mask(branch, second + one_then_close, std::nullopt, {{"<eos>", true}});
    branch.Rollback(2);
    check_first(branch);
    check_first(committed);
    oracle.advance(committed, cross);
    oracle.check_mask(committed, prefix + cross, shared_scalar_budget, {{close, false}});
    return oracle.failures();
}

int fixtures(const std::string& schema, const std::vector<std::string>& valid,
             const std::vector<std::string>& invalid, bool any_order) {
    xgrammar::GrammarCompiler compiler(xgrammar::TokenizerInfo({}, xgrammar::VocabType::RAW, 0), 1,
                                       false);
    const auto grammar  = compile(compiler, schema, any_order);
    const auto rendered = compiler.CompileGrammar(grammar.GetGrammar().ToString());
    int failures        = 0;
    for (const auto& [examples, expected] : {std::pair{&valid, true}, std::pair{&invalid, false}}) {
        for (const auto& text : *examples) {
            xgrammar::GrammarMatcher matcher(grammar);
            xgrammar::GrammarMatcher diagnostic(rendered);
            const bool complete = matcher.AcceptString(text) && matcher.IsCompleted();
            const bool diagnostic_complete =
                diagnostic.AcceptString(text) && diagnostic.IsCompleted();
            if (complete != expected || diagnostic_complete != expected) {
                std::cerr << "schema fixture mismatch: order=" << any_order
                          << " expected=" << expected << " " << text << '\n';
                ++failures;
            }
        }
    }
    return failures;
}

int compiler_errors() {
    xgrammar::GrammarCompiler compiler(xgrammar::TokenizerInfo({}, xgrammar::VocabType::RAW, 0), 1,
                                       true);
    int failures = 0;
    for (const std::string schema :
         {R"({"$ref":"#/$defs/missing"})", R"({"type":"string","pattern":"["})", "{"}) {
        bool rejected = false;
        try {
            (void)compile(compiler, schema, true);
        } catch (const std::runtime_error&) { rejected = true; }
        const auto recovered = compile(compiler, R"({"const":7})", false);
        xgrammar::GrammarMatcher matcher(recovered);
        if (!rejected || !matcher.AcceptString("7") || !matcher.IsCompleted()) {
            std::cerr << "schema compilation error corrupted subsequent compilation\n";
            ++failures;
        }
    }
    for (const std::string source : {"root ::= \"a\"\nroot ::= \"b\"\n", "root ::= missing\n"}) {
        bool rejected = false;
        try {
            (void)compiler.CompileGrammar(source);
        } catch (const std::runtime_error&) { rejected = true; }
        const auto recovered = compiler.CompileGrammar("root ::= \"ok\"");
        xgrammar::GrammarMatcher matcher(recovered);
        if (!rejected || !matcher.AcceptString("ok") || !matcher.IsCompleted()) {
            std::cerr << "EBNF parser error corrupted subsequent compilation\n";
            ++failures;
        }
    }
    return failures;
}

} // namespace

int main() {
    int failures = finite_language(false) + finite_language(true) + compiler_errors();
    failures += counted_string_masks(2, 3) + counted_string_masks(2, std::nullopt);
    failures += counted_string_masks(0, 120) + counted_string_masks(1, 4096);
    failures += counted_string_masks(130, std::nullopt);
    failures += nullable_string_masks(30, std::nullopt) + nullable_string_masks(0, 5);
    failures += sibling_string_masks(false) + sibling_string_masks(true) + array_string_masks();
    const std::string recursive = R"({
        "$defs":{
            "a1":{"enum":["left"]},
            "a2":{"enum":["right"]},
            "node":{
                "type":"object",
                "properties":{
                    "value":{"enum":[0,1]},
                    "next":{"anyOf":[{"type":"null"},{"$ref":"#/$defs/node"}]}
                },
                "required":["value","next"],"additionalProperties":false
            }
        },
        "type":"object",
        "properties":{
            "left":{"$ref":"#/$defs/a1"},
            "right":{"$ref":"#/$defs/a2"},
            "tree":{"$ref":"#/$defs/node"}
        },
        "required":["left","right","tree"],"additionalProperties":false
    })";
    const std::vector<std::string> recursive_valid{
        R"({"left":"left","right":"right","tree":{"value":0,"next":null}})",
        R"({"left":"left","right":"right","tree":{"value":1,"next":{"value":0,"next":null}}})"};
    const std::vector<std::string> recursive_invalid{
        R"({"left":"right","right":"right","tree":{"value":0,"next":null}})",
        R"({"left":"left","right":"left","tree":{"value":0,"next":null}})",
        R"({"left":"left","right":"right","tree":{"value":0}})",
        R"({"left":"left","right":"right","tree":{"value":0,"next":false}})",
        R"({"left":"left","right":"right","tree":{"value":0,"value":1,"next":null}})"};
    const std::string quantified = R"({
        "type":"object",
        "properties":{
            "text":{"anyOf":[{"type":"string","minLength":1,"maxLength":2},{"type":"null"}]},
            "items":{"type":"array","items":{"enum":[0,1]},"minItems":1,"maxItems":2}
        },
        "required":["text","items"],"additionalProperties":false
    })";
    const std::vector<std::string> quantified_valid{
        R"({"text":"é","items":[0]})", R"({"text":"汉字","items":[0,1]})",
        R"({"text":"aé","items":[1,1]})", R"({"text":null,"items":[1]})"};
    const std::vector<std::string> quantified_invalid{
        R"({"text":"","items":[0]})",      R"({"text":"abc","items":[0]})",
        R"({"text":"汉字é","items":[0]})", R"({"text":"é","items":[]})",
        R"({"text":"é","items":[0,1,0]})", R"({"text":"é","items":[2]})",
        R"({"text":false,"items":[0]})",   R"({"text":null,"items":[0],"extra":0})"};
    for (const bool any_order : {false, true}) {
        failures += fixtures(recursive, recursive_valid, recursive_invalid, any_order);
        failures += fixtures(quantified, quantified_valid, quantified_invalid, any_order);
    }
    failures += fixtures(
        recursive,
        {R"({"tree":{"next":{"next":null,"value":0},"value":1},"right":"right","left":"left"})"},
        {}, true);
    failures += fixtures(quantified, {R"({"items":[1,0],"text":"é"})"}, {}, true);
    // Both finite and unbounded repeats count decoded scalars, not UTF-8 bytes or escapes.
    const std::vector<std::string> two_scalars{R"("\u0041\uD83D\uDE00")", R"("é\n")", R"("😀\"")",
                                               R"("\\\uD700")", R"("\uE000\/")"};
    const std::vector<std::string> too_short_or_invalid{
        R"("")",        R"("\uD83D\uDE00")", R"("é")",     R"("a\uD800")",
        R"("\uDC00a")", R"("\uD800\u0041")", R"("a\x41")", "\"a\nb\""};
    auto more_scalars = two_scalars;
    more_scalars.push_back(R"("\u0041\uD83D\uDE00abc")");
    failures +=
        fixtures(R"({"type":"string","minLength":2})", more_scalars, too_short_or_invalid, false);
    auto finite_invalid = too_short_or_invalid;
    finite_invalid.push_back(R"("a\uD83D\uDE00b")");
    failures += fixtures(R"({"type":"string","minLength":2,"maxLength":2})", two_scalars,
                         finite_invalid, false);
    failures += fixtures(R"({"type":"string","maxLength":0})", {R"("")"}, {R"("é")"}, false);
    failures += fixtures(R"({"type":"string","minLength":65})",
                         {"\"" + std::string(65, 'a') + R"(é\n\uD83D\uDE00")"},
                         {"\"" + std::string(64, 'a') + "\""}, false);
    for (const bool any_order : {false, true}) {
        for (const std::string pattern : {R"(^[\\^a]$)", R"(^[\\x5e\\x61]$)", R"(^[\\u005ea]$)"}) {
            failures += fixtures(R"({"type":"string","pattern":")" + pattern + R"("})",
                                 {R"("^")", R"("a")"}, {R"("b")"}, any_order);
        }
        failures += fixtures(R"({"type":"string","pattern":"^[^a]$"})", {R"("^")", R"("b")"},
                             {R"("a")"}, any_order);
        failures += fixtures(R"({"type":"string","pattern":"^[\\u0080a]$"})",
                             {"\"\u0080\"", R"("a")"}, {"\"\u080a\""}, any_order);
        failures += fixtures(R"({"type":"string","pattern":"^[\\u007fa]$"})",
                             {"\"\x7f\"", R"("a")"}, {"\"\u07fa\""}, any_order);
        failures += fixtures(R"({"type":"string","pattern":"^[\\x80a]$"})", {"\"\u080a\""},
                             {"\"\u0080\"", R"("a")"}, any_order);
        failures += fixtures(R"({"type":"string","pattern":"^\\x414$"})", {"\"\u0414\""},
                             {R"("A4")"}, any_order);
    }
    return failures == 0 ? 0 : 1;
}
