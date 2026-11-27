#include <xgrammar/xgrammar.h>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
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
                                         R"(\x41)",
                                         "<eos>"};
    const auto stop = static_cast<std::int32_t>(vocab.size() - 1);
    xgrammar::GrammarCompiler compiler(
        xgrammar::TokenizerInfo(vocab, xgrammar::VocabType::RAW, stop + 1, std::vector{stop}), 1,
        false);
    const auto grammar    = compile(compiler, schema, false);
    int failures          = 0;
    const auto check_mask = [&](xgrammar::GrammarMatcher& matcher, const std::string& prefix,
                                bool check_cache = false) {
        // Replay text on a fresh matcher so a bad fork or rollback cannot contaminate
        // the oracle. AcceptString checks bytes without consulting the token mask.
        xgrammar::GrammarMatcher oracle(grammar);
        if (!oracle.AcceptString(prefix)) {
            throw std::runtime_error("counted-string fixture rejected: " + prefix);
        }
        std::vector<std::uint32_t> bits((vocab.size() + 31) / 32);
        auto shape = static_cast<std::int64_t>(bits.size());
        DLTensor mask{.data        = bits.data(),
                      .device      = {kDLCPU, 0},
                      .ndim        = 1,
                      .dtype       = {kDLInt, 32, 1},
                      .shape       = &shape,
                      .strides     = nullptr,
                      .byte_offset = 0};
        if (check_cache) {
            // Structural continuations may depend on a caller. Ordinary text pieces
            // must not fill the uncertain list at a string-body position.
            constexpr std::size_t budget = 10;
            const auto candidates        = uncertain_mask_candidates(matcher, mask);
            if (!candidates || *candidates > budget) {
                std::cerr << "counted-string uncertainty budget exceeded or missing: " << length
                          << " prefix bytes=" << prefix.size() << " candidates="
                          << (candidates ? std::to_string(*candidates) : "missing") << '\n';
                ++failures;
            }
        } else {
            (void)matcher.FillNextTokenBitmask(&mask);
        }
        for (std::size_t id = 0; id < vocab.size(); ++id) {
            auto probe = oracle.Fork();
            const bool expected =
                id == vocab.size() - 1 ? oracle.IsCompleted() : probe.AcceptString(vocab[id]);
            const bool allowed = (bits[id / 32] & (1u << (id % 32))) != 0;
            if (allowed != expected) {
                std::cerr << "counted-string mask mismatch: " << length
                          << " prefix bytes=" << prefix.size() << " token=" << id << " ("
                          << vocab[id] << ") expected=" << expected << '\n';
                ++failures;
            }
        }
    };
    const auto advance = [&](xgrammar::GrammarMatcher& matcher, const std::string& piece) {
        const auto found = std::find(vocab.begin(), vocab.end(), piece);
        if (found == vocab.end() ||
            !matcher.AcceptToken(static_cast<std::int32_t>(found - vocab.begin()))) {
            throw std::runtime_error("counted-string draft token rejected: " + piece);
        }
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

    xgrammar::GrammarMatcher committed(grammar);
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
        if (!maximum) { return failures; }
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
        return failures;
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
    return failures;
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
    // Count decoded scalars, not UTF-8 bytes or the number of escape sequences.
    // The same scalar alternatives serve both the looping and finite automata.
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
    return failures == 0 ? 0 : 1;
}
