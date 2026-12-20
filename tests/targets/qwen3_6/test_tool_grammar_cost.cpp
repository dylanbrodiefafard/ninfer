// Host cost of tool grammars at the real vocabulary sizes.
//
// Tool use has regressed through host work before: with pi's coding tools a cold grammar
// compile once took 13.8 s and every repeated one 12.6 s (about 0.2 s and 0.4 ms after the fix),
// its compiled grammar held 3.98 GB, and per-round mask work once grew with the committed
// output. A vocabulary of a few dozen tokens hides each of these, so this test builds a
// synthetic tokenizer of each dialect at its model's vocabulary size (Qwen: 248,000 byte-level
// tokens and the markup pieces in the 248,077-ID domain; Mistral v15: the 1,000 Tekken special
// tokens and 261,144 ranks) and compiles the eight tool declarations pi 1.0.2 sends
// (tests/fixtures/frontend/pi_coding_tools.json, dumped from `createAllToolDefinitions`; strict
// in the Mistral dialect, whose other tools take any object). Each bound sits at least ten times
// above the value measured on the RTX 5090 host or is relative to a measurement of the same run,
// so a check fails on a regression of the kind above rather than on machine noise. `--report`
// prints the measured values.

#include "targets/qwen3_6/impl/frontend/token_grammar.h"
#include "ninfer/targets/qwen3_6/frontend.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

namespace fi      = ninfer::targets::qwen3_6::frontend_internal;
using Json        = nlohmann::ordered_json;
using GrammarData = ninfer::targets::qwen3_6::TokenGrammarData;
using ninfer::TokenId;

std::string read_file(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error(std::string("cannot read ") + path); }
    std::ostringstream contents;
    contents << stream.rdbuf();
    return std::move(contents).str();
}

// The bytes of prose, code, JSON and both dialects' call markup.
constexpr std::string_view kAlphabet = "etaoinsrhldcumfpgwybvkxjqz_ETAOINSRHLDCUMFPGWYBVKXJQZ"
                                       "0123456789 \n\"{}[]:,.<>/=-()";

// `count` strings over kAlphabet: its two-byte strings, then its three-byte strings, in
// lexicographic (alphabet) order.
std::vector<std::string> multibyte_tokens(std::size_t count) {
    std::vector<std::string> tokens;
    tokens.reserve(count);
    for (std::size_t length = 2; tokens.size() < count; ++length) {
        std::vector<std::size_t> digits(length, 0);
        for (std::size_t at = length; at > 0 && tokens.size() < count;) {
            std::string token;
            for (const std::size_t digit : digits) { token += kAlphabet[digit]; }
            tokens.push_back(std::move(token));
            for (at = length; at > 0 && ++digits[at - 1] == kAlphabet.size(); --at) {
                digits[at - 1] = 0;
            }
        }
    }
    return tokens;
}

// A tokenizer with ordinary tokens addressed by their bytes and named structural tokens
// (Qwen markup pieces, Mistral special tokens).
struct Dialect {
    const char* name = "";
    std::shared_ptr<const fi::Tokenizer> tokenizer;
    std::unordered_map<std::string, TokenId> ordinary;
    std::vector<std::pair<std::string, TokenId>> structural;
    std::size_t mask_words = 0;

    [[nodiscard]] TokenId ordinary_id(const std::string& bytes) const {
        const auto found = ordinary.find(bytes);
        if (found == ordinary.end()) { throw std::invalid_argument("not a token: " + bytes); }
        return found->second;
    }

    // Structural tokens where their text starts, otherwise the longest ordinary token of at most
    // three bytes that ends before the next structural text.
    [[nodiscard]] std::vector<TokenId> spell(std::string_view text) const {
        std::vector<TokenId> ids;
        while (!text.empty()) {
            std::size_t next_structural = text.size();
            for (const auto& [piece, id] : structural) {
                const std::size_t at = text.find(piece);
                if (at == 0) {
                    ids.push_back(id);
                    text.remove_prefix(piece.size());
                    next_structural = std::string_view::npos;
                    break;
                }
                next_structural = std::min(next_structural, at);
            }
            if (next_structural == std::string_view::npos) { continue; }
            for (std::size_t length = std::min<std::size_t>(3, next_structural);; --length) {
                const auto found = ordinary.find(std::string(text.substr(0, length)));
                if (found != ordinary.end()) {
                    ids.push_back(found->second);
                    text.remove_prefix(length);
                    break;
                }
                if (length == 1) { throw std::invalid_argument("byte outside the alphabet"); }
            }
        }
        return ids;
    }
};

// GPT-2 byte-level spelling of the alphabet: space and LF are remapped, the rest is printable.
std::string byte_level(std::string_view bytes) {
    std::string spelled;
    for (const char byte : bytes) {
        if (byte == ' ') {
            spelled += "\u0120";
        } else if (byte == '\n') {
            spelled += "\u010a";
        } else {
            spelled += byte;
        }
    }
    return spelled;
}

Dialect qwen_dialect() {
    constexpr std::size_t ordinary_count = 248000;
    Dialect dialect;
    dialect.name = "qwen";
    // A map-backed object: an insertion-ordered one scans its keys on every insert.
    nlohmann::json vocab = nlohmann::json::object();
    std::vector<std::string> tokens;
    tokens.reserve(ordinary_count);
    for (const char byte : kAlphabet) { tokens.emplace_back(1, byte); }
    for (auto& token : multibyte_tokens(ordinary_count - tokens.size())) {
        tokens.push_back(std::move(token));
    }
    for (std::size_t id = 0; id < tokens.size(); ++id) {
        vocab[byte_level(tokens[id])] = id;
        dialect.ordinary.emplace(tokens[id], static_cast<TokenId>(id));
    }
    auto added   = nlohmann::json::array();
    auto decoder = nlohmann::json::object();
    for (const std::string_view piece :
         {"<tool_call>", "</tool_call>", "<think>", "</think>", "<|im_end|>", "<function="}) {
        const auto id = static_cast<TokenId>(ordinary_count + dialect.structural.size());
        nlohmann::json token{{"content", piece},    {"single_word", false},
                             {"lstrip", false},     {"rstrip", false},
                             {"normalized", false}, {"special", piece == "<|im_end|>"}};
        decoder[std::to_string(id)] = token;
        token["id"]                 = id;
        added.push_back(std::move(token));
        dialect.structural.emplace_back(piece, id);
    }
    const TokenId stop = dialect.structural[4].second;
    dialect.tokenizer  = std::make_shared<const fi::Tokenizer>(fi::TokenizerResources{
        nlohmann::json{{"model", nlohmann::json{{"type", "BPE"},
                                                {"vocab", std::move(vocab)},
                                                {"merges", nlohmann::json::array()}}},
                       {"added_tokens", std::move(added)}}
            .dump(),
        nlohmann::json{{"added_tokens_decoder", std::move(decoder)}}.dump(),
        nlohmann::json{{"eos_token_id", nlohmann::json::array({stop})}}.dump()});
    dialect.mask_words = fi::TokenGrammarState::mask_words;
    return dialect;
}

std::string base64(std::string_view bytes) {
    constexpr std::string_view digits =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string encoded;
    for (std::size_t at = 0; at < bytes.size(); at += 3) {
        const std::size_t n = std::min<std::size_t>(3, bytes.size() - at);
        std::uint32_t group = 0;
        for (std::size_t i = 0; i < 3; ++i) {
            const auto byte =
                i < n ? static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[at + i])) : 0U;
            group = (group << 8U) | byte;
        }
        for (std::size_t i = 0; i < 4; ++i) {
            encoded += i <= n ? digits[(group >> (18U - 6U * i)) & 63U] : '=';
        }
    }
    return encoded;
}

// The checkpoint's special tokens and pre-tokenizer from the small Tekken fixture, with 261,144
// ranks: the 256 single bytes the format requires, then strings over kAlphabet.
Dialect mistral_dialect() {
    constexpr std::size_t rank_count = 262144 - 1000;
    Dialect dialect;
    dialect.name = "mistral";
    auto tekken  = nlohmann::json::parse(
        read_file(NINFER_SOURCE_DIR "/tests/fixtures/frontend/mistral5_small_tekken.json"));
    const auto specials = tekken.at("config").at("default_num_special_tokens").get<std::size_t>();
    std::vector<std::string> ranks;
    ranks.reserve(rank_count);
    for (int byte = 0; byte < 256; ++byte) { ranks.emplace_back(1, static_cast<char>(byte)); }
    for (auto& token : multibyte_tokens(rank_count - ranks.size())) {
        ranks.push_back(std::move(token));
    }
    auto vocab = nlohmann::json::array();
    for (std::size_t rank = 0; rank < ranks.size(); ++rank) {
        vocab.push_back({{"rank", rank}, {"token_bytes", base64(ranks[rank])}});
        dialect.ordinary.emplace(ranks[rank], static_cast<TokenId>(specials + rank));
    }
    tekken["vocab"]                        = std::move(vocab);
    tekken["config"]["num_vocab_tokens"]   = specials + rank_count;
    tekken["config"]["default_vocab_size"] = specials + rank_count;
    dialect.tokenizer  = std::make_shared<const fi::Tokenizer>(fi::TekkenResources{tekken.dump()});
    dialect.structural = {{"[TOOL_CALLS]", 9}, {"[ARGS]", 32}, {"[THINK]", 34}, {"[/THINK]", 35}};
    dialect.mask_words = (specials + rank_count + 31) / 32;
    return dialect;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

double median(std::vector<double> samples) {
    std::nth_element(samples.begin(), samples.begin() + samples.size() / 2, samples.end());
    return samples[samples.size() / 2];
}

std::size_t grammar_bytes(const GrammarData& grammar) {
    std::size_t bytes = grammar.compiled.MemorySizeBytes();
    for (const auto& definition : grammar.definitions) {
        if (definition.arguments_validator) {
            bytes += definition.arguments_validator->MemorySizeBytes();
        }
    }
    return bytes;
}

struct Context {
    bool report  = false;
    int failures = 0;

    void check(bool condition, const std::string& label) {
        if (!condition) {
            ++failures;
            std::cerr << "FAIL: " << label << '\n';
        }
    }

    void print(const std::string& label, double value, const char* unit) const {
        if (report) { std::cout << label << ' ' << value << ' ' << unit << '\n'; }
    }
};

// The opening texts of one dialect's measured decode regions.
struct Texts {
    bool starts_in_reasoning = false;
    std::string answer_text;
    std::string write_arguments;
};

void measure(Context& context, const Dialect& dialect, const fi::IdFraming* framing,
             const std::vector<std::string>& tools, const Texts& texts) {
    const std::string prefix = std::string(dialect.name) + "_";
    auto compiler = framing != nullptr ? fi::TokenGrammarCompiler(dialect.tokenizer, *framing)
                                       : fi::TokenGrammarCompiler(dialect.tokenizer);
    const ninfer::ToolChoice required{.kind          = ninfer::ToolChoiceKind::Required,
                                      .function_name = {}};
    const ninfer::ToolChoice named{.kind = ninfer::ToolChoiceKind::Named, .function_name = "write"};

    // Preparation: the first request with a tool set compiles it; every later request with the
    // same set and choice must hit the compiler's caches.
    std::vector<std::shared_ptr<const GrammarData>> grammars;
    for (const auto& [label, choice] :
         {std::pair{"auto", ninfer::ToolChoice{}}, std::pair{"required", required},
          std::pair{"named", named}}) {
        const auto first_start = std::chrono::steady_clock::now();
        grammars.push_back(
            compiler.compile(tools, texts.starts_in_reasoning, std::nullopt, choice));
        const double first = seconds_since(first_start);
        std::vector<double> samples;
        for (int i = 0; i < 5; ++i) {
            const auto start = std::chrono::steady_clock::now();
            (void)compiler.compile(tools, texts.starts_in_reasoning, std::nullopt, choice);
            samples.push_back(seconds_since(start));
        }
        const double cached = median(samples);
        const double bytes  = static_cast<double>(grammar_bytes(*grammars.back()));
        context.print(prefix + "first_compile_" + label, first * 1e3, "ms");
        context.print(prefix + "cached_compile_" + label, cached * 1e3, "ms");
        context.print(prefix + "grammar_" + label, bytes / (1 << 20), "MiB");
        context.check(first < 5.0, prefix + label + ": a first compile of pi's tools exceeded 5 s");
        context.check(cached < first / 4,
                      prefix + label + ": a repeated compile missed the compiler caches");
        context.check(bytes < 64.0 * (1 << 20),
                      prefix + label + ": the compiled tool grammar exceeded 64 MiB");
    }

    // Decode: one round fills the masks of a draft tree (the root alone, or the K7 chain of
    // adaptive speculation), then previews and commits one token. Its host time must not grow
    // with the committed output, a long free-text answer or a long `write` content argument, and
    // stays far below a decode round (about 5 ms at one request).
    const TokenId word       = dialect.ordinary_id("int");
    const TokenId other      = dialect.ordinary_id("val");
    const auto round_seconds = [&](const std::shared_ptr<const GrammarData>& grammar,
                                   const std::string& opening, std::size_t committed,
                                   std::size_t nodes) {
        fi::TokenGrammarState state(grammar);
        auto tokens = dialect.spell(opening);
        for (std::size_t i = 0; i < committed; ++i) { tokens.push_back(i % 2 ? other : word); }
        state.preview(tokens);
        state.commit_preview();
        std::vector<TokenId> tree{0};
        std::vector<std::int32_t> parents{-1};
        for (std::size_t node = 1; node < nodes; ++node) {
            tree.push_back(node % 2 ? word : other);
            parents.push_back(static_cast<std::int32_t>(node - 1));
        }
        std::vector<std::uint32_t> masks(nodes * dialect.mask_words);
        std::vector<double> samples;
        for (int round = 0; round < 64; ++round) {
            const auto start = std::chrono::steady_clock::now();
            state.fill_masks(tree, parents, masks);
            state.preview(std::array{round % 2 ? word : other});
            state.commit_preview();
            samples.push_back(seconds_since(start));
        }
        return median(samples);
    };

    struct Region {
        const char* label;
        std::shared_ptr<const GrammarData> grammar;
        std::string opening;
    };

    const std::array regions{
        Region{"auto_text", grammars[0], texts.answer_text},
        Region{"auto_arguments", grammars[0], texts.write_arguments},
        Region{"required_arguments", grammars[1], texts.write_arguments},
        Region{"named_arguments", grammars[2], texts.write_arguments},
    };
    for (const Region& region : regions) {
        for (const std::size_t nodes : {std::size_t{1}, std::size_t{8}}) {
            const double short_round = round_seconds(region.grammar, region.opening, 64, nodes);
            const double long_round  = round_seconds(region.grammar, region.opening, 16384, nodes);
            const std::string label  = prefix + "round_" + region.label + (nodes == 1 ? "" : "_k7");
            context.print(label + "_short", short_round * 1e6, "us");
            context.print(label + "_long", long_round * 1e6, "us");
            context.check(long_round <= 4 * short_round + 50e-6,
                          label + ": per-round host time grew with the committed output");
            context.check(long_round < (nodes == 1 ? 1e-3 : 4e-3),
                          label + ": a decode round's grammar host time exceeded its bound");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    Context context;
    context.report = argc == 2 && std::strcmp(argv[1], "--report") == 0;
    if (argc != 1 && !context.report) { return 2; }

    std::vector<std::string> pi_tools;
    std::vector<std::string> strict_pi_tools;
    for (auto tool : Json::parse(
             read_file(NINFER_SOURCE_DIR "/tests/fixtures/frontend/pi_coding_tools.json"))) {
        pi_tools.push_back(tool.dump());
        tool["function"]["strict"] = true;
        strict_pi_tools.push_back(tool.dump());
    }
    const std::string qwen_write = "<tool_call>\n<function=write>\n<parameter=path>\n"
                                   "src/main.cpp\n</parameter>\n<parameter=content>\n";
    measure(context, qwen_dialect(), nullptr, pi_tools,
            Texts{.starts_in_reasoning = true,
                  .answer_text         = "Plan the edit.</think>\n\nEditing now. ",
                  .write_arguments     = "Plan the edit.</think>\n\n" + qwen_write});
    const fi::IdFraming framing{
        .reasoning_open = 34, .reasoning_close = 35, .tool_calls = 9, .arguments = 32};
    measure(context, mistral_dialect(), &framing, strict_pi_tools,
            Texts{.starts_in_reasoning = false,
                  .answer_text         = "[THINK]Plan the edit.[/THINK]Editing now. ",
                  .write_arguments     = "[THINK]Plan the edit.[/THINK][TOOL_CALLS]write[ARGS]"
                                         "{\"path\": \"src/main.cpp\", \"content\": \""});
    std::cout << "tool grammar cost failures=" << context.failures << '\n';
    return context.failures ? 1 : 0;
}
