#include "targets/deepseek_v4_1_flash/impl/frontend/tokenizer.h"

#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal {
namespace {

using Json    = nlohmann::json;
namespace uni = text::unicode_internal;

// Added tokens the identity's chat format and output semantics name; the vocabulary must spell
// each exactly so at those ids.
struct NamedToken {
    TokenId id;
    std::string_view content;
};

constexpr std::array<NamedToken, 9> kNamedTokens{{
    {kBosToken, "<｜begin▁of▁sentence｜>"},
    {kEosToken, "<｜end▁of▁sentence｜>"},
    {kSystemToken, "<｜System｜>"},
    {kUserToken, "<｜User｜>"},
    {kAssistantToken, "<｜Assistant｜>"},
    {kThinkOpenToken, "<think>"},
    {kThinkCloseToken, "</think>"},
    {kDsmlToken, "｜DSML｜"},
    {kLatestReminderToken, "<｜latest_reminder｜>"},
}};

// Character classes of the joyai-llm pre-tokenizer patterns, one bit each.
enum CharClass : std::uint16_t {
    kNumber      = 1U << 0U, // \p{N}
    kLetter      = 1U << 1U, // \p{L}
    kMark        = 1U << 2U, // \p{M}
    kPunctuation = 1U << 3U, // \p{P}
    kSymbol      = 1U << 4U, // \p{S}
    kSpace       = 1U << 5U, // \s: the Unicode White_Space property, as Oniguruma matches it
    kLineBreak   = 1U << 6U, // [\r\n]
    kCjk         = 1U << 7U, // [一-龥぀-ゟ゠-ヿ]
    kAsciiLetter = 1U << 8U, // [A-Za-z]
    kAsciiPunct  = 1U << 9U, // [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]
};

[[nodiscard]] bool white_space(std::int32_t cp) noexcept {
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
           cp == 0x205F || cp == 0x3000;
}

[[nodiscard]] std::uint16_t classify(std::int32_t cp) noexcept {
    std::uint16_t bits = 0;
    if (cp < 0x80) {
        const bool letter = (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
        const bool digit  = cp >= '0' && cp <= '9';
        const bool punct  = cp > 0x20 && cp < 0x7F && !letter && !digit;
        if (letter) { bits |= kLetter | kAsciiLetter; }
        if (digit) { bits |= kNumber; }
        // ASCII punctuation splits into the P and S categories exactly as utf8proc reports them.
        if (punct) { bits |= kAsciiPunct; }
    }
    if (uni::is_number(cp)) { bits |= kNumber; }
    if (uni::is_letter(cp)) { bits |= kLetter; }
    if (uni::is_mark(cp)) { bits |= kMark; }
    if (uni::is_punctuation(cp)) { bits |= kPunctuation; }
    if (uni::is_symbol(cp)) { bits |= kSymbol; }
    if (white_space(cp)) { bits |= kSpace; }
    if (cp == '\r' || cp == '\n') { bits |= kLineBreak; }
    if ((cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x30FF)) { bits |= kCjk; }
    return bits;
}

// One codepoint of the text being pre-tokenized: its byte offset, value and class bits.
struct Char {
    std::size_t offset;
    std::int32_t codepoint;
    std::uint16_t bits;
};

[[nodiscard]] bool has(const Char& c, std::uint16_t bits) noexcept { return (c.bits & bits) != 0; }

// Splits chars [begin, end) with "Isolated" behavior: each match and each nonempty run between
// matches is its own piece, in order. `match(i)` returns the end of a match starting at i, or i
// when none starts there; matches are found leftmost-first, scanning past failed positions.
template <class Match, class Emit>
void split_isolated(std::size_t begin, std::size_t end, Match&& match, Emit&& emit) {
    std::size_t gap = begin;
    for (std::size_t i = begin; i < end;) {
        const std::size_t matched = match(i);
        if (matched == i) {
            ++i;
            continue;
        }
        if (gap < i) { emit(gap, i); }
        emit(i, matched);
        gap = i = matched;
    }
    if (gap < end) { emit(gap, end); }
}

// The third split's alternation, tried in order at chars[i] within the piece ending at `end`:
//   [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
//   | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
//   | ' '?[\p{P}\p{S}]+[\r\n]*
//   | \s*[\r\n]+ | \s+(?!\S) | \s+
[[nodiscard]] std::size_t match_word(std::span<const Char> chars, std::size_t i,
                                     std::size_t end) noexcept {
    const auto run = [&](std::size_t j, std::uint16_t bits) {
        while (j < end && has(chars[j], bits)) { ++j; }
        return j;
    };
    if (has(chars[i], kAsciiPunct) && i + 1 < end && has(chars[i + 1], kAsciiLetter)) {
        return run(i + 1, kAsciiLetter);
    }
    const bool optional_prefix = !has(chars[i], kLineBreak | kLetter | kPunctuation | kSymbol);
    if (optional_prefix && i + 1 < end && has(chars[i + 1], kLetter | kMark)) {
        return run(i + 1, kLetter | kMark);
    }
    if (has(chars[i], kLetter | kMark)) { return run(i, kLetter | kMark); }
    const bool space_prefix =
        chars[i].codepoint == ' ' && i + 1 < end && has(chars[i + 1], kPunctuation | kSymbol);
    if (space_prefix || has(chars[i], kPunctuation | kSymbol)) {
        const std::size_t symbols =
            run(has(chars[i], kPunctuation | kSymbol) ? i : i + 1, kPunctuation | kSymbol);
        return run(symbols, kLineBreak);
    }
    if (!has(chars[i], kSpace)) { return i; }
    const std::size_t spaces = run(i, kSpace);
    for (std::size_t j = spaces; j > i; --j) {
        if (has(chars[j - 1], kLineBreak)) { return j; } // \s*[\r\n]+
    }
    if (spaces == end || spaces - i < 2) { return spaces; } // \s+(?!\S) at the end, or \s+
    return spaces - 1;                                      // \s+(?!\S) backs off one space
}

} // namespace

struct Tokenizer::Parsed {
    std::vector<std::string> tokens;
    std::vector<TokenType> types;
    std::unordered_map<std::string, int> normal;
    std::vector<text::BpeMerge> merges;
};

Tokenizer::Parsed Tokenizer::parse(std::string_view json) {
    Json root;
    try {
        root = Json::parse(json);
    } catch (const Json::exception& error) {
        throw std::invalid_argument(std::string("malformed bpe_vocabulary.json: ") + error.what());
    }
    try {
        if (!root.is_object() || root.size() != 3 || !root.contains("tokens") ||
            !root.contains("token_types") || !root.contains("merges")) {
            throw std::invalid_argument(
                "bpe_vocabulary.json must hold exactly tokens, token_types and merges");
        }
        Parsed parsed;
        parsed.tokens         = root.at("tokens").get<std::vector<std::string>>();
        const auto types      = root.at("token_types").get<std::vector<int>>();
        const auto merge_list = root.at("merges").get<std::vector<std::string>>();
        if (parsed.tokens.size() != kTokenDomain || types.size() != kTokenDomain) {
            throw std::invalid_argument("bpe_vocabulary.json must hold exactly 129280 tokens");
        }
        if (merge_list.size() != kMergeCount) {
            throw std::invalid_argument("bpe_vocabulary.json must hold exactly 127741 merges");
        }
        std::unordered_set<std::string_view> seen;
        seen.reserve(kTokenDomain);
        parsed.types.reserve(kTokenDomain);
        parsed.normal.reserve(kTokenDomain);
        for (std::size_t id = 0; id < kTokenDomain; ++id) {
            const int type = types[id];
            if (type != static_cast<int>(TokenType::Normal) &&
                type != static_cast<int>(TokenType::Control) &&
                type != static_cast<int>(TokenType::UserDefined)) {
                throw std::invalid_argument("bpe_vocabulary.json token " + std::to_string(id) +
                                            " has unsupported type " + std::to_string(type));
            }
            if (parsed.tokens[id].empty() || !seen.insert(parsed.tokens[id]).second) {
                throw std::invalid_argument("bpe_vocabulary.json token " + std::to_string(id) +
                                            " is empty or duplicated");
            }
            parsed.types.push_back(static_cast<TokenType>(type));
            if (parsed.types.back() == TokenType::Normal) {
                parsed.normal.emplace(parsed.tokens[id], static_cast<int>(id));
            }
        }
        for (const NamedToken& named : kNamedTokens) {
            const auto id = static_cast<std::size_t>(named.id);
            if (parsed.tokens[id] != named.content || parsed.types[id] == TokenType::Normal) {
                throw std::invalid_argument("bpe_vocabulary.json token " + std::to_string(id) +
                                            " is not the added token " +
                                            std::string(named.content));
            }
        }
        parsed.merges.reserve(merge_list.size());
        for (const std::string& merge : merge_list) {
            const std::size_t space = merge.find(' ');
            if (space == std::string::npos || space == 0 || space + 1 == merge.size() ||
                merge.find(' ', space + 1) != std::string::npos) {
                throw std::invalid_argument("malformed bpe_vocabulary.json merge: " + merge);
            }
            parsed.merges.push_back({merge.substr(0, space), merge.substr(space + 1)});
        }
        return parsed;
    } catch (const Json::exception& error) {
        throw std::invalid_argument(std::string("invalid bpe_vocabulary.json: ") + error.what());
    }
}

Tokenizer::Tokenizer(TokenizerResources resources)
    : Tokenizer(parse(resources.bpe_vocabulary_json)) {}

Tokenizer::Tokenizer(Parsed parsed)
    : types_(std::move(parsed.types)), bpe_(parsed.normal, parsed.merges) {
    offsets_.reserve(kTokenDomain + 1);
    added_trie_.emplace_back();
    for (std::size_t id = 0; id < kTokenDomain; ++id) {
        offsets_.push_back(bytes_.size());
        const std::string& token = parsed.tokens[id];
        if (types_[id] == TokenType::Normal) {
            text::append_byte_level_bytes(bytes_, token);
            continue;
        }
        bytes_.append(token);
        added_start_bytes_[static_cast<unsigned char>(token.front())] = true;
        std::size_t node                                              = 0;
        for (const unsigned char byte : token) {
            auto child = added_trie_[node].next[byte];
            if (child < 0) {
                child                        = static_cast<std::int32_t>(added_trie_.size());
                added_trie_[node].next[byte] = child;
                added_trie_.emplace_back();
            }
            node = static_cast<std::size_t>(child);
        }
        added_trie_[node].token = static_cast<TokenId>(id);
    }
    offsets_.push_back(bytes_.size());
}

std::vector<TokenId> Tokenizer::encode(std::string_view text,
                                       std::span<const ByteSpan> literal_spans) const {
    std::size_t previous_end = 0;
    for (const ByteSpan span : literal_spans) {
        if (span.begin >= span.end || span.end > text.size() || span.begin < previous_end) {
            throw std::invalid_argument(
                "literal byte spans must be sorted, disjoint, nonempty and in range");
        }
        previous_end = span.end;
    }
    std::vector<TokenId> ids;
    text::ByteLevelBpe::Scratch scratch;
    std::size_t plain   = 0;
    std::size_t literal = 0; // the first span that ends after i
    for (std::size_t i = 0; i < text.size(); ++i) {
        while (literal < literal_spans.size() && literal_spans[literal].end <= i) { ++literal; }
        std::size_t limit = text.size();
        if (literal < literal_spans.size()) {
            if (literal_spans[literal].begin <= i) {
                i = literal_spans[literal].end - 1;
                continue;
            }
            limit = literal_spans[literal].begin;
        }
        if (!added_start_bytes_[static_cast<unsigned char>(text[i])]) { continue; }
        // Leftmost-longest: the first position where an added token starts wins, with the
        // longest token starting there that ends before the next literal span.
        std::size_t node        = 0;
        TokenId longest         = -1;
        std::size_t longest_end = i;
        for (std::size_t j = i; j < limit; ++j) {
            const auto child = added_trie_[node].next[static_cast<unsigned char>(text[j])];
            if (child < 0) { break; }
            node = static_cast<std::size_t>(child);
            if (added_trie_[node].token >= 0) {
                longest     = added_trie_[node].token;
                longest_end = j + 1;
            }
        }
        if (longest < 0) { continue; }
        append_plain(text.substr(plain, i - plain), scratch, ids);
        ids.push_back(longest);
        plain = longest_end;
        i     = longest_end - 1;
    }
    append_plain(text.substr(plain), scratch, ids);
    return ids;
}

void Tokenizer::append_plain(std::string_view text, text::ByteLevelBpe::Scratch& scratch,
                             std::vector<TokenId>& ids) const {
    if (text.empty()) { return; }
    std::vector<Char> chars;
    chars.reserve(text.size());
    for (const uni::CodepointSpan& cp : uni::utf8_codepoints(text, "DeepSeek tokenizer input")) {
        chars.push_back({cp.offset, cp.value, classify(cp.value)});
    }
    const std::span<const Char> view(chars);
    const auto bytes = [&](std::size_t begin, std::size_t end) {
        const std::size_t first = view[begin].offset;
        const std::size_t last  = end == view.size() ? text.size() : view[end].offset;
        return text.substr(first, last - first);
    };
    const auto words = [&](std::size_t begin, std::size_t end) {
        split_isolated(
            begin, end, [&](std::size_t i) { return match_word(view, i, end); },
            [&](std::size_t b, std::size_t e) { bpe_.encode_word(bytes(b, e), scratch, ids); });
    };
    const auto cjk = [&](std::size_t begin, std::size_t end) {
        split_isolated(
            begin, end,
            [&](std::size_t i) {
                while (i < end && has(view[i], kCjk)) { ++i; }
                return i;
            },
            words);
    };
    split_isolated(
        0, view.size(),
        [&](std::size_t i) {
            const std::size_t limit = std::min(view.size(), i + 3);
            while (i < limit && has(view[i], kNumber)) { ++i; }
            return i;
        },
        cjk);
}

std::optional<std::size_t> Tokenizer::tokens_before_line_break(std::span<const TokenId> ids) const {
    // The last run between added tokens, with the end offset of each of its tokens.
    std::size_t first = ids.size();
    while (first != 0 && types_.at(static_cast<std::size_t>(ids[first - 1])) == TokenType::Normal) {
        --first;
    }
    std::string text;
    std::vector<std::size_t> ends;
    for (const TokenId id : ids.subspan(first)) {
        text.append(token_bytes(id));
        ends.push_back(text.size());
    }
    // `ids` may start inside a codepoint.
    std::size_t lead = 0;
    while (lead < text.size() && (static_cast<unsigned char>(text[lead]) & 0xC0U) == 0x80U) {
        ++lead;
    }
    std::vector<Char> chars;
    for (const uni::CodepointSpan& cp :
         uni::utf8_codepoints(std::string_view(text).substr(lead), "DeepSeek tokenizer input")) {
        chars.push_back({lead + cp.offset, cp.value, classify(cp.value)});
    }
    // Words of letters, digits or CJK end at a line break. Any other word that can reach the end
    // lies in the trailing characters of these classes, which start with a word of their own.
    std::size_t begin = chars.size();
    while (begin != 0 && has(chars[begin - 1], kPunctuation | kSymbol | kSpace) &&
           !has(chars[begin - 1], kNumber | kCjk)) {
        --begin;
    }
    if (begin == chars.size()) { return ids.size(); }
    if (begin == 0 && first == 0) { return std::nullopt; }
    std::size_t word = begin;
    bool blank       = false; // the word before i is whitespace only
    for (std::size_t i = begin; i < chars.size();) {
        const std::size_t after = std::max(match_word(chars, i, chars.size()), i + 1);
        const bool was_blank =
            std::exchange(blank, std::all_of(chars.begin() + static_cast<std::ptrdiff_t>(i),
                                             chars.begin() + static_cast<std::ptrdiff_t>(after),
                                             [](const Char& c) { return has(c, kSpace); }));
        // A line break behind a run of whitespace words joins them into one.
        if (!(blank && was_blank)) { word = i; }
        i = after;
    }
    const auto before = std::ranges::upper_bound(ends, chars[word].offset);
    return first + static_cast<std::size_t>(before - ends.begin());
}

std::string_view Tokenizer::token_bytes(TokenId token) const {
    if (token < 0 || static_cast<std::size_t>(token) >= kTokenDomain) {
        throw std::out_of_range("DeepSeek token id " + std::to_string(token) +
                                " is outside the vocabulary");
    }
    const auto id = static_cast<std::size_t>(token);
    return std::string_view(bytes_).substr(offsets_[id], offsets_[id + 1] - offsets_[id]);
}

runtime::grammar::GrammarVocabulary Tokenizer::grammar_vocabulary() const {
    runtime::grammar::GrammarVocabulary vocabulary;
    vocabulary.token_bytes.resize(kTokenDomain);
    for (std::size_t id = 0; id < kTokenDomain; ++id) {
        if (types_[id] != TokenType::Control || static_cast<TokenId>(id) == kEosToken) {
            vocabulary.token_bytes[id] = token_bytes(static_cast<TokenId>(id));
        }
    }
    vocabulary.stop_token_ids = {kEosToken};
    return vocabulary;
}

} // namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal
