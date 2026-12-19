#include "targets/qwen3_6/impl/frontend/tokenizer.h"

#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__GLIBC__)
#    include <malloc.h>
#endif

namespace ninfer::targets::qwen3_6::frontend_internal {
namespace {

using Json    = nlohmann::json;
namespace uni = ninfer::text::unicode_internal;

constexpr std::int64_t kMaxTokenId = 1'000'000;

struct VocabMetadata {
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_set<int> occupied_ids;
};

Json read_json_asset(std::string_view contents, std::string_view label) {
    try {
        return Json::parse(contents);
    } catch (const nlohmann::json::exception& ex) {
        throw std::invalid_argument("malformed " + std::string(label) + ": " + ex.what());
    }
}

const Json& require_object_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_object()) {
        throw std::invalid_argument("field " + std::string(field) + " must be object in " +
                                    std::string(label));
    }
    return value;
}

const Json& require_array_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_array()) {
        throw std::invalid_argument("field " + std::string(field) + " must be array in " +
                                    std::string(label));
    }
    return value;
}

int parse_token_id(const Json& value, const char* field, std::string_view label) {
    if (!value.is_number_integer()) {
        throw std::invalid_argument("field " + std::string(field) + " must be integer in " +
                                    std::string(label));
    }
    if (value.is_number_unsigned()) {
        const std::uint64_t id = value.get<std::uint64_t>();
        if (id > static_cast<std::uint64_t>(kMaxTokenId)) {
            throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                        std::string(label));
        }
        return static_cast<int>(id);
    }

    const std::int64_t id = value.get<std::int64_t>();
    if (id < 0) {
        throw std::invalid_argument("field " + std::string(field) + " has negative id in " +
                                    std::string(label));
    }
    if (id > kMaxTokenId) {
        throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                    std::string(label));
    }
    return static_cast<int>(id);
}

std::string require_string_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_string()) {
        throw std::invalid_argument("field " + std::string(field) + " must be string in " +
                                    std::string(label));
    }
    return object.at(field).get<std::string>();
}

bool require_bool_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_boolean()) {
        throw std::invalid_argument("field " + std::string(field) + " must be boolean in " +
                                    std::string(label));
    }
    return object.at(field).get<bool>();
}

VocabMetadata load_vocab(const Json& model, std::string_view label) {
    if (!model.contains("type") || !model.at("type").is_string() ||
        model.at("type").get<std::string>() != "BPE") {
        throw std::invalid_argument("field model.type must be BPE in " + std::string(label));
    }
    const Json& vocab = require_object_field(model, "vocab", label);
    if (vocab.empty()) {
        throw std::invalid_argument("field model.vocab must not be empty in " + std::string(label));
    }

    int max_id = -1;
    VocabMetadata metadata;
    for (const auto& item : vocab.items()) {
        const int id = parse_token_id(item.value(), "model.vocab", label);
        if (!metadata.occupied_ids.insert(id).second) {
            throw std::invalid_argument("field model.vocab has duplicate id in " +
                                        std::string(label));
        }
        max_id = std::max(max_id, id);
    }

    metadata.id_to_token.resize(static_cast<std::size_t>(max_id) + 1);
    for (const auto& item : vocab.items()) {
        const int id = parse_token_id(item.value(), "model.vocab", label);
        metadata.id_to_token.at(static_cast<std::size_t>(id)) = item.key();
        metadata.token_to_id.emplace(item.key(), id);
    }
    return metadata;
}

AddedToken parse_added_token(const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    if (!item.contains("id")) {
        throw std::invalid_argument("missing field added_tokens.id in " + std::string(label));
    }
    token.id          = parse_token_id(item.at("id"), "added_tokens.id", label);
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

AddedToken parse_added_token_decoder_entry(int id, const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens_decoder item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    token.id          = id;
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

void validate_supported_added_token(const AddedToken& token, std::string_view label) {
    if (token.content.empty()) {
        throw std::invalid_argument("added token content must not be empty in " +
                                    std::string(label));
    }
    if (token.single_word || token.lstrip || token.rstrip || token.normalized) {
        throw std::invalid_argument("Tokenizer only supports added tokens with single_word=false, "
                                    "lstrip=false, rstrip=false, and normalized=false in " +
                                    std::string(label));
    }
}

bool same_added_token(const AddedToken& lhs, const AddedToken& rhs) noexcept {
    return lhs.id == rhs.id && lhs.content == rhs.content && lhs.single_word == rhs.single_word &&
           lhs.lstrip == rhs.lstrip && lhs.rstrip == rhs.rstrip &&
           lhs.normalized == rhs.normalized && lhs.special == rhs.special;
}

int parse_added_token_decoder_id(std::string_view key, std::string_view label) {
    std::int64_t parsed     = -1;
    const auto [end, error] = std::from_chars(key.data(), key.data() + key.size(), parsed);
    if (error != std::errc{} || end != key.data() + key.size() || parsed < 0 ||
        parsed > kMaxTokenId || std::to_string(parsed) != key) {
        throw std::invalid_argument("added_tokens_decoder key must be a nonnegative token id in " +
                                    std::string(label));
    }
    return static_cast<int>(parsed);
}

std::vector<AddedToken>
load_added_tokens(const Json& root, std::string_view label, std::vector<std::string>& id_to_token,
                  const std::unordered_set<int>& occupied_vocab_ids,
                  const std::unordered_map<std::string, int>& occupied_vocab_tokens) {
    const Json& added = require_array_field(root, "added_tokens", label);
    std::vector<AddedToken> tokens;
    tokens.reserve(added.size());
    std::unordered_set<int> seen_added_ids;
    std::unordered_map<std::string, int> seen_added_contents;
    for (const Json& item : added) {
        AddedToken token = parse_added_token(item, label);
        validate_supported_added_token(token, label);
        const auto index = static_cast<std::size_t>(token.id);
        if (occupied_vocab_ids.contains(token.id)) {
            throw std::invalid_argument("field added_tokens overlaps existing id in " +
                                        std::string(label));
        }
        if (!seen_added_ids.insert(token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate id in " +
                                        std::string(label));
        }
        if (occupied_vocab_tokens.contains(token.content) ||
            !seen_added_contents.emplace(token.content, token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate content mapping in " +
                                        std::string(label));
        }
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        id_to_token.at(static_cast<std::size_t>(token.id)) = token.content;
        tokens.push_back(std::move(token));
    }
    return tokens;
}

void merge_added_tokens_decoder(const Json& root, std::string_view label,
                                std::vector<std::string>& id_to_token,
                                const std::unordered_set<int>& occupied_vocab_ids,
                                const std::unordered_map<std::string, int>& occupied_vocab_tokens,
                                std::vector<AddedToken>& tokens) {
    const Json& decoder = require_object_field(root, "added_tokens_decoder", label);
    std::unordered_map<int, std::size_t> token_by_id;
    std::unordered_map<std::string, int> token_by_content;
    std::unordered_set<int> decoder_ids;
    token_by_id.reserve(tokens.size() + decoder.size());
    token_by_content.reserve(tokens.size() + decoder.size());
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        token_by_id.emplace(tokens[index].id, index);
        token_by_content.emplace(tokens[index].content, tokens[index].id);
    }

    for (const auto& item : decoder.items()) {
        const int id = parse_added_token_decoder_id(item.key(), label);
        if (!decoder_ids.insert(id).second) {
            throw std::invalid_argument("added_tokens_decoder has duplicate id mapping in " +
                                        std::string(label));
        }
        AddedToken token = parse_added_token_decoder_entry(id, item.value(), label);
        validate_supported_added_token(token, label);

        const auto existing_id = token_by_id.find(id);
        if (existing_id != token_by_id.end()) {
            if (!same_added_token(tokens.at(existing_id->second), token)) {
                throw std::invalid_argument("conflicting added-token definition for id " +
                                            std::to_string(id) +
                                            " between tokenizer.json and tokenizer_config.json");
            }
            continue;
        }
        if (occupied_vocab_ids.contains(id)) {
            throw std::invalid_argument("added_tokens_decoder overlaps vocabulary id " +
                                        std::to_string(id));
        }
        if (token_by_content.contains(token.content) ||
            occupied_vocab_tokens.contains(token.content)) {
            throw std::invalid_argument("conflicting added-token content mapping for " +
                                        token.content);
        }

        const auto index = static_cast<std::size_t>(id);
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        if (!id_to_token[index].empty()) {
            throw std::invalid_argument("duplicate tokenizer mapping for id " + std::to_string(id));
        }
        id_to_token[index] = token.content;
        token_by_id.emplace(id, tokens.size());
        token_by_content.emplace(token.content, id);
        tokens.push_back(std::move(token));
    }
    std::sort(tokens.begin(), tokens.end(),
              [](const AddedToken& lhs, const AddedToken& rhs) { return lhs.id < rhs.id; });
}

std::vector<int> load_default_stop_token_ids(std::string_view contents) {
    constexpr std::string_view label = "generation_config.json";
    const Json root                  = read_json_asset(contents, label);
    if (!root.is_object() || !root.contains("eos_token_id")) {
        throw std::invalid_argument("missing field eos_token_id in generation_config.json");
    }

    const Json& eos = root.at("eos_token_id");
    if (eos.is_number_integer()) { return {parse_token_id(eos, "eos_token_id", label)}; }
    if (eos.is_array()) {
        if (eos.empty()) {
            throw std::invalid_argument(
                "field eos_token_id must not be empty in generation_config.json");
        }
        std::vector<int> ids;
        ids.reserve(eos.size());
        for (const Json& item : eos) { ids.push_back(parse_token_id(item, "eos_token_id", label)); }
        return ids;
    }
    throw std::invalid_argument(
        "field eos_token_id must be integer or array in generation_config.json");
}

constexpr std::uint64_t kEmptyBpeKey = ~std::uint64_t{0};

[[nodiscard]] constexpr std::uint64_t pack_bpe_pair(int left, int right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

[[nodiscard]] constexpr std::uint64_t hash_bpe_key(std::uint64_t key) noexcept {
    key ^= key >> 30U;
    key *= 0xbf58476d1ce4e5b9ULL;
    key ^= key >> 27U;
    key *= 0x94d049bb133111ebULL;
    key ^= key >> 31U;
    return key;
}

std::size_t bpe_table_size(std::size_t pair_count) {
    std::size_t size         = 8;
    const std::size_t needed = pair_count * 2 + 1;
    while (size < needed) { size *= 2; }
    return size;
}

void insert_bpe_pair(BpePairTable& table, std::uint64_t key, int rank, int result) {
    std::size_t index = hash_bpe_key(key) & table.mask;
    for (std::size_t probe = 0; probe < table.slots.size(); ++probe) {
        BpePairSlot& slot = table.slots[index];
        if (slot.key == kEmptyBpeKey) {
            slot.key    = key;
            slot.rank   = rank;
            slot.result = result;
            return;
        }
        if (slot.key == key) {
            throw std::invalid_argument("duplicate merge pair in model.merges");
        }
        index = (index + 1) & table.mask;
    }
    throw std::logic_error("BPE pair table is full");
}

const BpePairSlot* find_bpe_pair(const BpePairTable& table, int left, int right) noexcept {
    if (table.slots.empty()) { return nullptr; }
    const std::uint64_t key = pack_bpe_pair(left, right);
    std::size_t index       = hash_bpe_key(key) & table.mask;
    for (std::size_t probe = 0; probe < table.slots.size(); ++probe) {
        const BpePairSlot& slot = table.slots[index];
        if (slot.key == key) { return &slot; }
        if (slot.key == kEmptyBpeKey) { return nullptr; }
        index = (index + 1) & table.mask;
    }
    return nullptr;
}

struct BpeMergeSpec {
    std::string left;
    std::string right;
    int rank = 0;
};

std::vector<BpeMergeSpec> load_bpe_merges(const Json& model, std::string_view label) {
    const Json& merges = require_array_field(model, "merges", label);
    std::vector<BpeMergeSpec> specs;
    specs.reserve(merges.size());
    int rank = 0;
    for (const Json& item : merges) {
        BpeMergeSpec spec;
        spec.rank = rank++;
        if (item.is_array() && item.size() == 2 && item[0].is_string() && item[1].is_string()) {
            spec.left  = item[0].get<std::string>();
            spec.right = item[1].get<std::string>();
        } else if (item.is_string()) {
            const std::string pair  = item.get<std::string>();
            const std::size_t space = pair.find(' ');
            if (space == std::string::npos || space == 0 || space + 1 >= pair.size() ||
                pair.find(' ', space + 1) != std::string::npos) {
                throw std::invalid_argument("malformed model.merges entry in " +
                                            std::string(label));
            }
            spec.left  = pair.substr(0, space);
            spec.right = pair.substr(space + 1);
        } else {
            throw std::invalid_argument("field model.merges must contain symbol pairs in " +
                                        std::string(label));
        }
        specs.push_back(std::move(spec));
    }
    return specs;
}

std::unordered_map<std::uint32_t, char> build_byte_level_decoder() {
    std::unordered_map<std::uint32_t, char> decoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        decoder.emplace(codepoint, static_cast<char>(static_cast<unsigned char>(byte)));
    }
    return decoder;
}

std::unordered_map<unsigned char, std::string> build_byte_level_encoder() {
    std::unordered_map<unsigned char, std::string> encoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        encoder.emplace(static_cast<unsigned char>(byte),
                        uni::codepoint_to_utf8(static_cast<std::int32_t>(codepoint)));
    }
    return encoder;
}

bool is_newline(std::int32_t codepoint) noexcept { return codepoint == '\r' || codepoint == '\n'; }

bool is_letter_or_mark(std::int32_t codepoint) noexcept {
    return uni::is_letter(codepoint) || uni::is_mark(codepoint);
}

bool is_non_newline_non_letter_non_number(std::int32_t codepoint) noexcept {
    return !is_newline(codepoint) && !uni::is_letter(codepoint) && !uni::is_number(codepoint);
}

bool is_non_space_non_letter_mark_number(std::int32_t codepoint) noexcept {
    return !uni::is_whitespace(codepoint) && !uni::is_letter(codepoint) &&
           !uni::is_mark(codepoint) && !uni::is_number(codepoint);
}

bool ascii_ci_matches(std::string_view text, std::size_t offset, std::string_view suffix) {
    if (offset + suffix.size() > text.size()) { return false; }
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        const unsigned char lhs = static_cast<unsigned char>(text[offset + i]);
        const unsigned char rhs = static_cast<unsigned char>(suffix[i]);
        if (std::tolower(lhs) != std::tolower(rhs)) { return false; }
    }
    return true;
}

std::size_t span_end_offset(std::string_view text, const std::vector<uni::CodepointSpan>& spans,
                            std::size_t end) {
    if (end == spans.size()) { return text.size(); }
    return spans.at(end).offset;
}

bool ascii_letter(std::int32_t cp) noexcept {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

bool ascii_number(std::int32_t cp) noexcept { return cp >= '0' && cp <= '9'; }

bool ascii_whitespace(std::int32_t cp) noexcept {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f';
}

template <class Emit>
void for_each_ascii_qwen_word(std::string_view text, Emit&& emit) {
    const std::size_t n = text.size();
    for (std::size_t i = 0; i < n;) {
        const std::size_t begin = i;
        const std::int32_t cp   = static_cast<unsigned char>(text[i]);

        if (cp == '\'') {
            constexpr std::string_view suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
            bool matched                          = false;
            for (std::string_view suffix : suffixes) {
                if (ascii_ci_matches(text, begin + 1, suffix)) {
                    i = begin + 1 + suffix.size();
                    emit(text.substr(begin, i - begin));
                    matched = true;
                    break;
                }
            }
            if (matched) { continue; }
        }

        if (ascii_letter(cp) ||
            (cp != '\r' && cp != '\n' && !ascii_letter(cp) && !ascii_number(cp) && i + 1 < n &&
             ascii_letter(static_cast<unsigned char>(text[i + 1])))) {
            if (!ascii_letter(cp)) { ++i; }
            while (i < n && ascii_letter(static_cast<unsigned char>(text[i]))) { ++i; }
            emit(text.substr(begin, i - begin));
            continue;
        }

        if (ascii_number(cp)) {
            emit(text.substr(begin, 1));
            ++i;
            continue;
        }

        const bool punct = !ascii_whitespace(cp) && !ascii_letter(cp) && !ascii_number(cp);
        if ((cp == ' ' && i + 1 < n && !ascii_whitespace(static_cast<unsigned char>(text[i + 1])) &&
             !ascii_letter(static_cast<unsigned char>(text[i + 1])) &&
             !ascii_number(static_cast<unsigned char>(text[i + 1]))) ||
            punct) {
            if (cp == ' ') { ++i; }
            while (i < n) {
                const std::int32_t next = static_cast<unsigned char>(text[i]);
                if (ascii_whitespace(next) || ascii_letter(next) || ascii_number(next)) { break; }
                ++i;
            }
            while (i < n && (text[i] == '\r' || text[i] == '\n')) { ++i; }
            emit(text.substr(begin, i - begin));
            continue;
        }

        if (ascii_whitespace(cp)) {
            std::size_t run_end      = i;
            std::size_t last_newline = std::string_view::npos;
            while (run_end < n && ascii_whitespace(static_cast<unsigned char>(text[run_end]))) {
                if (text[run_end] == '\r' || text[run_end] == '\n') { last_newline = run_end; }
                ++run_end;
            }
            if (last_newline != std::string_view::npos) {
                i = last_newline + 1;
                emit(text.substr(begin, i - begin));
                continue;
            }
            if (run_end == n) {
                emit(text.substr(begin));
                break;
            }
            if (run_end - i >= 2) {
                i = run_end - 1;
                emit(text.substr(begin, i - begin));
                continue;
            }
            i = run_end;
            emit(text.substr(begin, i - begin));
            continue;
        }

        emit(text.substr(begin, 1));
        ++i;
    }
}

template <class Emit>
void for_each_unicode_qwen_word(std::string_view text, Emit&& emit) {
    const std::vector<uni::CodepointSpan> spans =
        uni::utf8_codepoints(text, "Tokenizer::encode input");
    for (std::size_t i = 0; i < spans.size();) {
        const std::size_t begin_offset = spans[i].offset;
        const std::int32_t cp          = spans[i].value;

        if (cp == '\'') {
            constexpr std::string_view suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
            bool matched                          = false;
            for (std::string_view suffix : suffixes) {
                if (ascii_ci_matches(text, begin_offset + 1, suffix)) {
                    std::size_t end = i + 1;
                    while (end < spans.size() &&
                           spans[end].offset < begin_offset + 1 + suffix.size()) {
                        ++end;
                    }
                    emit(text.substr(begin_offset,
                                     span_end_offset(text, spans, end) - begin_offset));
                    i       = end;
                    matched = true;
                    break;
                }
            }
            if (matched) { continue; }
        }

        if (is_letter_or_mark(cp) ||
            (is_non_newline_non_letter_non_number(cp) && i + 1 < spans.size() &&
             is_letter_or_mark(spans[i + 1].value))) {
            std::size_t end = i;
            if (!is_letter_or_mark(spans[end].value)) { ++end; }
            while (end < spans.size() && is_letter_or_mark(spans[end].value)) { ++end; }
            emit(text.substr(begin_offset, span_end_offset(text, spans, end) - begin_offset));
            i = end;
            continue;
        }

        if (uni::is_number(cp)) {
            emit(text.substr(begin_offset, spans[i].length));
            ++i;
            continue;
        }

        if ((cp == ' ' && i + 1 < spans.size() &&
             is_non_space_non_letter_mark_number(spans[i + 1].value)) ||
            is_non_space_non_letter_mark_number(cp)) {
            std::size_t end = i;
            if (spans[end].value == ' ') { ++end; }
            while (end < spans.size() && is_non_space_non_letter_mark_number(spans[end].value)) {
                ++end;
            }
            while (end < spans.size() && is_newline(spans[end].value)) { ++end; }
            emit(text.substr(begin_offset, span_end_offset(text, spans, end) - begin_offset));
            i = end;
            continue;
        }

        if (uni::is_whitespace(cp)) {
            std::size_t run_end      = i;
            std::size_t last_newline = std::string_view::npos;
            while (run_end < spans.size() && uni::is_whitespace(spans[run_end].value)) {
                if (is_newline(spans[run_end].value)) { last_newline = run_end; }
                ++run_end;
            }
            if (last_newline != std::string_view::npos) {
                const std::size_t end = last_newline + 1;
                emit(text.substr(begin_offset, span_end_offset(text, spans, end) - begin_offset));
                i = end;
                continue;
            }

            if (run_end == spans.size()) {
                emit(text.substr(begin_offset));
                break;
            }

            if (run_end - i >= 2) {
                const std::size_t end = run_end - 1;
                emit(text.substr(begin_offset, span_end_offset(text, spans, end) - begin_offset));
                i = end;
                continue;
            }

            emit(text.substr(begin_offset, span_end_offset(text, spans, run_end) - begin_offset));
            i = run_end;
            continue;
        }

        emit(text.substr(begin_offset, spans[i].length));
        ++i;
    }
}

bool is_ascii(std::string_view text) noexcept {
    for (const unsigned char byte : text) {
        if (byte >= 128U) { return false; }
    }
    return true;
}

template <class Emit>
void for_each_qwen_word(std::string_view text, Emit&& emit) {
    if (is_ascii(text)) {
        for_each_ascii_qwen_word(text, emit);
    } else {
        for_each_unicode_qwen_word(text, emit);
    }
}

// Tekken v15's `config.pattern`, which tekken_json must carry verbatim; for_each_tekken_word
// implements exactly this expression.
constexpr std::string_view kTekkenV15Pattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|)"
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|)"
    R"(\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|)"
    R"(\s*[\r\n]+|\s+(?!\S)|\s+)";

// Character classes of the Tekken pattern, one bit each. kUpperSet is [\p{Lu}\p{Lt}\p{Lm}\p{Lo}
// \p{M}] and kLowerSet is [\p{Ll}\p{Lm}\p{Lo}\p{M}]; marks are in both but are not letters.
enum TekkenClass : std::uint8_t {
    kTekkenLetter   = 1U << 0U,
    kTekkenUpperSet = 1U << 1U,
    kTekkenLowerSet = 1U << 2U,
    kTekkenNumber   = 1U << 3U,
    kTekkenSpace    = 1U << 4U,
    kTekkenNewline  = 1U << 5U,
};

std::uint8_t tekken_class(std::int32_t codepoint) noexcept {
    std::uint8_t bits = 0;
    switch (uni::letter_case(codepoint)) {
    case uni::LetterCase::Upper:
        bits = kTekkenLetter | kTekkenUpperSet;
        break;
    case uni::LetterCase::Lower:
        bits = kTekkenLetter | kTekkenLowerSet;
        break;
    case uni::LetterCase::Uncased:
        bits = kTekkenLetter | kTekkenUpperSet | kTekkenLowerSet;
        break;
    case uni::LetterCase::None:
        if (uni::is_mark(codepoint)) { bits = kTekkenUpperSet | kTekkenLowerSet; }
        break;
    }
    if (uni::is_number(codepoint)) { bits |= kTekkenNumber; }
    // tiktoken's regex engine takes \s as the Unicode White_Space property, which adds U+0085 to
    // the separators and ASCII whitespace that is_whitespace covers.
    if (uni::is_whitespace(codepoint) || codepoint == 0x85) { bits |= kTekkenSpace; }
    if (is_newline(codepoint)) { bits |= kTekkenNewline; }
    return bits;
}

// Splits text as Tekken's regex does: at each position the first alternative that matches, with
// the backtracking a greedy regex engine applies. Every codepoint starts a match of some
// alternative, so the words partition the text.
template <class Emit>
void for_each_tekken_word(std::string_view text, Emit&& emit) {
    const std::vector<uni::CodepointSpan> spans =
        uni::utf8_codepoints(text, "Tokenizer::encode input");
    const std::size_t n = spans.size();
    std::vector<std::uint8_t> classes(n);
    for (std::size_t i = 0; i < n; ++i) { classes[i] = tekken_class(spans[i].value); }

    const auto run_with = [&](std::size_t i, std::uint8_t mask) {
        while (i < n && (classes[i] & mask) != 0) { ++i; }
        return i;
    };
    const auto run_without = [&](std::size_t i, std::uint8_t mask) {
        while (i < n && (classes[i] & mask) == 0) { ++i; }
        return i;
    };
    // [^\r\n\p{L}\p{N}], the optional prefix of the two letter alternatives.
    const auto letter_prefix = [&](std::size_t i) {
        return (classes[i] & (kTekkenNewline | kTekkenLetter | kTekkenNumber)) == 0;
    };
    // [Upper]*[Lower]+ from `begin`. The greedy upper run gives characters back until one can
    // start the lower run, which then extends greedily.
    const auto upper_then_lower = [&](std::size_t begin) -> std::optional<std::size_t> {
        const std::size_t upper_end = run_with(begin, kTekkenUpperSet);
        if (upper_end < n && (classes[upper_end] & kTekkenLowerSet) != 0) {
            return run_with(upper_end, kTekkenLowerSet);
        }
        for (std::size_t split = upper_end; split > begin; --split) {
            if ((classes[split - 1] & kTekkenLowerSet) != 0) {
                return run_with(split - 1, kTekkenLowerSet);
            }
        }
        return std::nullopt;
    };
    // [Upper]+[Lower]* from `begin`.
    const auto upper_then_any_lower = [&](std::size_t begin) -> std::optional<std::size_t> {
        const std::size_t upper_end = run_with(begin, kTekkenUpperSet);
        if (upper_end == begin) { return std::nullopt; }
        return run_with(upper_end, kTekkenLowerSet);
    };
    const auto letter_alternative = [&](std::size_t i, const auto& body) {
        if (letter_prefix(i)) {
            if (const auto end = body(i + 1)) { return end; }
        }
        return body(i);
    };

    const auto match_end = [&](std::size_t i) -> std::size_t {
        if (const auto end = letter_alternative(i, upper_then_lower)) { return *end; }
        if (const auto end = letter_alternative(i, upper_then_any_lower)) { return *end; }
        if ((classes[i] & kTekkenNumber) != 0) {
            // \p{N}{1,3} followed by a multiple of three digits: the first group holds the
            // run's remainder modulo three, so later groups align to its end. \p{N}{1,2} can
            // therefore never match.
            const std::size_t digits = run_with(i, kTekkenNumber) - i;
            return i + (digits % 3 != 0 ? digits % 3 : 3);
        }
        // ` ?[^\s\p{L}\p{N}]+[\r\n/]*`.
        constexpr std::uint8_t kSymbolExcluded = kTekkenSpace | kTekkenLetter | kTekkenNumber;
        std::size_t symbols                    = i;
        if (spans[i].value == ' ' && i + 1 < n && (classes[i + 1] & kSymbolExcluded) == 0) {
            symbols = i + 1;
        }
        if ((classes[symbols] & kSymbolExcluded) == 0) {
            std::size_t end = run_without(symbols, kSymbolExcluded);
            while (end < n && (is_newline(spans[end].value) || spans[end].value == '/')) { ++end; }
            return end;
        }
        // Whitespace. `\s*[\r\n]+` ends after the run's last newline; `\s+(?!\S)` leaves the
        // run's last character to prefix the following word; `\s+` takes a lone space.
        const std::size_t space_end = run_with(i, kTekkenSpace);
        if (space_end > i) {
            for (std::size_t end = space_end; end > i; --end) {
                if ((classes[end - 1] & kTekkenNewline) != 0) { return end; }
            }
            if (space_end == n || space_end - 1 == i) { return space_end; }
            return space_end - 1;
        }
        // Unreachable: a codepoint that is neither letter, mark, number nor whitespace is a
        // symbol. One codepoint keeps the split total if the class tables ever disagree.
        return i + 1;
    };

    for (std::size_t i = 0; i < n;) {
        const std::size_t end = match_end(i);
        const std::size_t to  = end < n ? spans[end].offset : text.size();
        emit(text.substr(spans[i].offset, to - spans[i].offset));
        i = end;
    }
}

bool is_stop_token_id(std::span<const int> stop_token_ids, int id) {
    return std::find(stop_token_ids.begin(), stop_token_ids.end(), id) != stop_token_ids.end();
}

// Per-encode scratch keeps concurrent calls independent and amortizes word allocations.
struct BpeScratch {
    struct Node {
        int intern_id          = -1;
        int prev               = -1;
        int next               = -1;
        std::size_t generation = 0;
    };

    struct Candidate {
        int rank;
        int left;
        int right;
        int result;
        std::size_t left_generation;
        std::size_t right_generation;
    };

    struct Later {
        bool operator()(const Candidate& a, const Candidate& b) const noexcept {
            return a.rank > b.rank || (a.rank == b.rank && a.left > b.left);
        }
    };

    std::vector<Node> nodes;
    std::vector<Candidate> candidates;
};

void append_bpe_word(std::vector<int>& ids, std::string_view word, const BpePairTable& pair_table,
                     const std::array<int, 256>& byte_to_intern_id,
                     const std::vector<int>& intern_emit_ids,
                     const std::vector<std::size_t>& intern_emit_offsets, BpeScratch& scratch) {
    if (word.empty()) return;
    auto& nodes      = scratch.nodes;
    auto& candidates = scratch.candidates;
    nodes.clear();
    candidates.clear();
    nodes.reserve(word.size());
    for (const unsigned char byte : word) {
        const int intern_id = byte_to_intern_id[byte];
        if (intern_id < 0) {
            throw std::invalid_argument("Tokenizer::encode produced byte outside vocabulary");
        }
        const int index = static_cast<int>(nodes.size());
        nodes.push_back({intern_id, index - 1, -1, 0});
        if (index > 0) nodes[static_cast<std::size_t>(index - 1)].next = index;
    }
    // Short words fit in cache; a linear rank scan avoids heap bookkeeping. Long
    // words use a heap so merge selection cannot become quadratic in prompt length.
    if (word.size() <= 64U) {
        for (;;) {
            int best_left           = -1;
            int best_rank           = std::numeric_limits<int>::max();
            const BpePairSlot* best = nullptr;
            for (int index = 0; index >= 0; index = nodes[static_cast<std::size_t>(index)].next) {
                const auto& left = nodes[static_cast<std::size_t>(index)];
                if (left.next < 0) break;
                const auto* pair =
                    find_bpe_pair(pair_table, left.intern_id,
                                  nodes[static_cast<std::size_t>(left.next)].intern_id);
                if (pair != nullptr && pair->rank < best_rank) {
                    best_rank = pair->rank;
                    best      = pair;
                    best_left = index;
                }
            }
            if (best == nullptr) break;
            auto& left     = nodes[static_cast<std::size_t>(best_left)];
            left.intern_id = best->result;
            left.next      = nodes[static_cast<std::size_t>(left.next)].next;
            if (left.next >= 0) nodes[static_cast<std::size_t>(left.next)].prev = best_left;
        }
    } else {
        candidates.reserve(word.size());
        const auto candidate = [&](int left) {
            if (left < 0) return;
            const auto& a   = nodes[static_cast<std::size_t>(left)];
            const int right = a.next;
            if (right < 0) return;
            const auto& b = nodes[static_cast<std::size_t>(right)];
            if (const auto* pair = find_bpe_pair(pair_table, a.intern_id, b.intern_id)) {
                candidates.push_back(
                    {pair->rank, left, right, pair->result, a.generation, b.generation});
            }
        };
        for (std::size_t index = 0; index + 1 < nodes.size(); ++index)
            candidate(static_cast<int>(index));
        std::make_heap(candidates.begin(), candidates.end(), BpeScratch::Later{});
        while (!candidates.empty()) {
            std::pop_heap(candidates.begin(), candidates.end(), BpeScratch::Later{});
            const auto merge = candidates.back();
            candidates.pop_back();
            auto& left  = nodes[static_cast<std::size_t>(merge.left)];
            auto& right = nodes[static_cast<std::size_t>(merge.right)];
            if (left.next != merge.right || left.generation != merge.left_generation ||
                right.generation != merge.right_generation)
                continue;
            left.intern_id = merge.result;
            left.next      = right.next;
            ++left.generation;
            ++right.generation;
            if (left.next >= 0) nodes[static_cast<std::size_t>(left.next)].prev = merge.left;
            const auto append = [&](int index) {
                const auto before = candidates.size();
                candidate(index);
                if (candidates.size() != before)
                    std::push_heap(candidates.begin(), candidates.end(), BpeScratch::Later{});
            };
            append(left.prev);
            append(merge.left);
        }
    }
    for (int index = 0; index >= 0; index = nodes[static_cast<std::size_t>(index)].next) {
        const int intern_id = nodes[static_cast<std::size_t>(index)].intern_id;
        if (intern_id < 0 ||
            static_cast<std::size_t>(intern_id) + 1 >= intern_emit_offsets.size()) {
            throw std::invalid_argument("Tokenizer::encode produced a symbol outside vocabulary");
        }
        const std::size_t emit_begin = intern_emit_offsets[static_cast<std::size_t>(intern_id)];
        const std::size_t emit_end   = intern_emit_offsets[static_cast<std::size_t>(intern_id) + 1];
        if (emit_begin >= emit_end || emit_end > intern_emit_ids.size()) {
            throw std::invalid_argument("Tokenizer::encode produced a symbol outside vocabulary");
        }
        ids.insert(ids.end(), intern_emit_ids.begin() + static_cast<std::ptrdiff_t>(emit_begin),
                   intern_emit_ids.begin() + static_cast<std::ptrdiff_t>(emit_end));
    }
}

using MergeExceptionIds =
    std::unordered_map<std::string, int, TransparentStringHash, std::equal_to<>>;

// Borrowed views of one Tokenizer's ordinary-text encoding tables.
struct BpeTables {
    bool has_bpe_merges        = false;
    bool nfc_normalize         = false;
    PreTokenizer pre_tokenizer = PreTokenizer::Qwen2;
    const BpePairTable& pair_table;
    const std::array<int, 256>& byte_to_intern_id;
    const std::vector<int>& intern_emit_ids;
    const std::vector<std::size_t>& intern_emit_offsets;
    const MergeExceptionIds& merge_exception_ids;
};

void append_bpe_ids(std::vector<int>& ids, std::string_view text, const BpeTables& tables,
                    BpeScratch& scratch) {
    if (text.empty()) { return; }
    if (!tables.has_bpe_merges) {
        throw std::invalid_argument(
            "Tokenizer::encode ordinary BPE text requires embedded merges.txt");
    }

    std::string normalized_storage;
    std::string_view normalized = text;
    if (tables.nfc_normalize && !is_ascii(text)) {
        normalized_storage = uni::normalize_nfc(text);
        normalized         = normalized_storage;
    }
    const auto encode_word = [&](std::string_view word) {
        if (!tables.merge_exception_ids.empty()) {
            const auto exception = tables.merge_exception_ids.find(word);
            if (exception != tables.merge_exception_ids.end()) {
                ids.push_back(exception->second);
                return;
            }
        }
        append_bpe_word(ids, word, tables.pair_table, tables.byte_to_intern_id,
                        tables.intern_emit_ids, tables.intern_emit_offsets, scratch);
    };
    switch (tables.pre_tokenizer) {
    case PreTokenizer::Qwen2:
        for_each_qwen_word(normalized, encode_word);
        return;
    case PreTokenizer::TekkenV15:
        for_each_tekken_word(normalized, encode_word);
        return;
    }
    throw std::logic_error("unknown pre-tokenizer");
}

// tokenizer.json `normalizer`: absent or null applies none; only NFC is otherwise supported.
bool load_nfc_normalizer(const Json& root, std::string_view label) {
    const auto normalizer = root.find("normalizer");
    if (normalizer == root.end() || normalizer->is_null()) { return false; }
    if (normalizer->is_object() && normalizer->size() == 1 &&
        require_string_field(*normalizer, "type", label) == "NFC") {
        return true;
    }
    throw std::invalid_argument("Tokenizer supports only a null or NFC normalizer in " +
                                std::string(label));
}

bool load_ignore_merges(const Json& model, std::string_view label) {
    if (!model.contains("ignore_merges")) { return false; }
    return require_bool_field(model, "ignore_merges", label);
}

// Decodes padded standard base64 (RFC 4648 Section 4), rejecting any other form.
std::string decode_base64(std::string_view encoded, std::string_view label) {
    const auto value = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') { return c - 'A'; }
        if (c >= 'a' && c <= 'z') { return c - 'a' + 26; }
        if (c >= '0' && c <= '9') { return c - '0' + 52; }
        if (c == '+') { return 62; }
        if (c == '/') { return 63; }
        return -1;
    };
    if (encoded.empty() || encoded.size() % 4 != 0) {
        throw std::invalid_argument("malformed base64 in " + std::string(label));
    }
    std::string decoded;
    decoded.reserve(encoded.size() / 4 * 3);
    for (std::size_t group = 0; group < encoded.size(); group += 4) {
        const bool last           = group + 4 == encoded.size();
        const std::size_t padding = last ? static_cast<std::size_t>(encoded[group + 3] == '=') +
                                               static_cast<std::size_t>(encoded[group + 2] == '=')
                                         : 0;
        if (padding == 1 && encoded[group + 2] == '=') {
            throw std::invalid_argument("malformed base64 in " + std::string(label));
        }
        std::uint32_t bits = 0;
        for (std::size_t index = 0; index < 4; ++index) {
            const int sextet = index >= 4 - padding ? 0 : value(encoded[group + index]);
            if (sextet < 0) {
                throw std::invalid_argument("malformed base64 in " + std::string(label));
            }
            bits = (bits << 6U) | static_cast<std::uint32_t>(sextet);
        }
        const char bytes[3] = {static_cast<char>(bits >> 16U), static_cast<char>(bits >> 8U),
                               static_cast<char>(bits)};
        decoded.append(bytes, 3 - padding);
    }
    return decoded;
}

std::int64_t require_integer_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_number_integer()) {
        throw std::invalid_argument("field " + std::string(field) + " must be integer in " +
                                    std::string(label));
    }
    return object.at(field).get<std::int64_t>();
}

// The ranks of a Tekken vocabulary as raw byte strings, rank r at index r.
std::vector<std::string> load_tekken_ranks(const Json& root, std::size_t rank_count,
                                           std::string_view label) {
    const Json& vocab = require_array_field(root, "vocab", label);
    if (vocab.size() != rank_count) {
        throw std::invalid_argument("tekken.json vocab size does not match its configuration");
    }
    std::vector<std::string> ranks;
    ranks.reserve(rank_count);
    for (const Json& item : vocab) {
        if (require_integer_field(item, "rank", label) != static_cast<std::int64_t>(ranks.size())) {
            throw std::invalid_argument("tekken.json vocab ranks must be consecutive from 0");
        }
        std::string bytes = decode_base64(require_string_field(item, "token_bytes", label), label);
        ranks.push_back(std::move(bytes));
    }
    return ranks;
}

} // namespace

Tokenizer::Tokenizer(TokenizerResources resources, TokenizerOptions options)
    : literal_span_tokenization_(options.literal_spans) {
    if (resources.tokenizer_json.empty() || resources.tokenizer_config_json.empty() ||
        resources.generation_config_json.empty()) {
        throw std::invalid_argument("embedded tokenizer resources are empty");
    }

    // JSON, vocab strings, and the hash map are freed as this function returns.
    // malloc_trim releases the free space at the top of each glibc arena.
    struct ReleaseLoadHeap {
        ~ReleaseLoadHeap() noexcept {
#if defined(__GLIBC__)
            ::malloc_trim(0);
#endif
        }
    } release_load_heap;

    constexpr std::string_view tokenizer_label        = "tokenizer.json";
    constexpr std::string_view tokenizer_config_label = "tokenizer_config.json";
    const Json root = read_json_asset(resources.tokenizer_json, tokenizer_label);
    const Json tokenizer_config =
        read_json_asset(resources.tokenizer_config_json, tokenizer_config_label);
    const Json& model        = require_object_field(root, "model", tokenizer_label);
    nfc_normalize_           = load_nfc_normalizer(root, tokenizer_label);
    const bool ignore_merges = load_ignore_merges(model, tokenizer_label);

    VocabMetadata vocab_metadata                           = load_vocab(model, tokenizer_label);
    std::vector<std::string> id_to_token                   = std::move(vocab_metadata.id_to_token);
    std::unordered_map<std::string, int> vocab_token_to_id = std::move(vocab_metadata.token_to_id);
    valid_token_ids_.resize(id_to_token.size());
    for (const int id : vocab_metadata.occupied_ids) {
        valid_token_ids_.at(static_cast<std::size_t>(id)) = true;
    }
    added_tokens_ = load_added_tokens(root, tokenizer_label, id_to_token,
                                      vocab_metadata.occupied_ids, vocab_token_to_id);
    merge_added_tokens_decoder(tokenizer_config, tokenizer_config_label, id_to_token,
                               vocab_metadata.occupied_ids, vocab_token_to_id, added_tokens_);
    if (valid_token_ids_.size() < id_to_token.size()) {
        valid_token_ids_.resize(id_to_token.size());
    }
    for (const AddedToken& token : added_tokens_) {
        valid_token_ids_.at(static_cast<std::size_t>(token.id)) = 1;
    }

    const std::vector<BpeMergeSpec> merges = load_bpe_merges(model, tokenizer_label);
    std::unordered_map<std::string, int> intern_ids;
    intern_ids.reserve(merges.size() + 256);
    std::vector<std::string> intern_str;
    intern_str.reserve(merges.size() + 256);
    std::vector<int> intern_to_vocab;
    intern_to_vocab.reserve(merges.size() + 256);
    auto intern_symbol = [&](const std::string& symbol) {
        const auto existing = intern_ids.find(symbol);
        if (existing != intern_ids.end()) { return existing->second; }
        const int intern_id = static_cast<int>(intern_str.size());
        intern_str.push_back(symbol);
        const auto vocab = vocab_token_to_id.find(symbol);
        intern_to_vocab.push_back(vocab == vocab_token_to_id.end() ? -1 : vocab->second);
        intern_ids.emplace(symbol, intern_id);
        return intern_id;
    };
    std::vector<std::tuple<int, int, int, int>> interned_pairs;
    interned_pairs.reserve(merges.size());
    for (const BpeMergeSpec& spec : merges) {
        interned_pairs.emplace_back(intern_symbol(spec.left), intern_symbol(spec.right),
                                    intern_symbol(spec.left + spec.right), spec.rank);
    }
    bpe_pair_table_.slots.assign(bpe_table_size(interned_pairs.size()), BpePairSlot{});
    bpe_pair_table_.mask = bpe_pair_table_.slots.empty() ? 0 : bpe_pair_table_.slots.size() - 1;
    for (const auto& [left, right, result, rank] : interned_pairs) {
        insert_bpe_pair(bpe_pair_table_, pack_bpe_pair(left, right), rank, result);
    }
    has_bpe_merges_ = true;

    const auto byte_encoder = build_byte_level_encoder();
    byte_to_intern_id_.fill(-1);
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        byte_to_intern_id_[static_cast<std::size_t>(byte)] =
            intern_symbol(byte_encoder.at(static_cast<unsigned char>(byte)));
    }

    intern_emit_offsets_.reserve(intern_str.size() + 1);
    intern_emit_offsets_.push_back(0);
    for (std::size_t intern_id = 0; intern_id < intern_str.size(); ++intern_id) {
        const std::size_t emit_begin = intern_emit_ids_.size();
        if (intern_to_vocab[intern_id] >= 0) {
            intern_emit_ids_.push_back(intern_to_vocab[intern_id]);
        } else {
            const std::vector<uni::CodepointSpan> pieces =
                uni::utf8_codepoints(intern_str[intern_id], "Tokenizer intern emit");
            if (pieces.size() > 1) {
                bool ok = true;
                for (const uni::CodepointSpan& piece : pieces) {
                    const auto vocab = vocab_token_to_id.find(
                        intern_str[intern_id].substr(piece.offset, piece.length));
                    if (vocab == vocab_token_to_id.end()) {
                        ok = false;
                        break;
                    }
                    intern_emit_ids_.push_back(vocab->second);
                }
                if (!ok) { intern_emit_ids_.resize(emit_begin); }
            }
        }
        intern_emit_offsets_.push_back(intern_emit_ids_.size());
    }

    build_added_token_tables(id_to_token.size(), options);

    const auto byte_decoder = build_byte_level_decoder();
    decoded_bytes_.clear();
    decoded_offsets_.assign(id_to_token.size() + 1, 0);
    for (std::size_t id = 0; id < id_to_token.size(); ++id) {
        decoded_offsets_[id] = decoded_bytes_.size();
        if (valid_token_ids_[id] == 0) { continue; }
        if (added_token_ids_[id] != 0) {
            decoded_bytes_.append(id_to_token[id]);
            continue;
        }
        const std::vector<uni::CodepointSpan> codepoints =
            uni::utf8_codepoints(id_to_token[id], "Tokenizer decode table");
        for (const uni::CodepointSpan& codepoint : codepoints) {
            const auto byte = byte_decoder.find(static_cast<std::uint32_t>(codepoint.value));
            if (byte == byte_decoder.end()) {
                throw std::invalid_argument(
                    "Tokenizer vocabulary contains a character outside the byte-level alphabet");
            }
            decoded_bytes_.push_back(byte->second);
        }
    }
    decoded_offsets_.back() = decoded_bytes_.size();

    if (ignore_merges) { build_merge_exceptions(); }

    default_stop_token_ids_ = load_default_stop_token_ids(resources.generation_config_json);
}

Tokenizer::Tokenizer(TekkenResources resources, TokenizerOptions options)
    : nfc_normalize_(false), pre_tokenizer_(PreTokenizer::TekkenV15),
      literal_span_tokenization_(options.literal_spans) {
    if (resources.tekken_json.empty()) {
        throw std::invalid_argument("embedded tokenizer resources are empty");
    }

    struct ReleaseLoadHeap {
        ~ReleaseLoadHeap() noexcept {
#if defined(__GLIBC__)
            ::malloc_trim(0);
#endif
        }
    } release_load_heap;

    constexpr std::string_view label = "tekken.json";
    const Json root                  = read_json_asset(resources.tekken_json, label);
    const Json& config               = require_object_field(root, "config", label);
    if (require_string_field(config, "version", label) != "v15") {
        throw std::invalid_argument("Tokenizer supports only Tekken version v15");
    }
    if (require_string_field(config, "pattern", label) != kTekkenV15Pattern) {
        throw std::invalid_argument("tekken.json carries an unsupported pre-tokenizer pattern");
    }
    const std::int64_t vocabulary_size = require_integer_field(config, "num_vocab_tokens", label);
    const std::int64_t special_count =
        require_integer_field(config, "default_num_special_tokens", label);
    if (special_count <= 0 || vocabulary_size <= special_count + 256 ||
        vocabulary_size > kMaxTokenId) {
        throw std::invalid_argument("tekken.json declares an invalid vocabulary size");
    }
    const auto specials   = static_cast<std::size_t>(special_count);
    const auto rank_count = static_cast<std::size_t>(vocabulary_size - special_count);

    const Json& special_tokens = require_array_field(root, "special_tokens", label);
    if (special_tokens.size() != specials) {
        throw std::invalid_argument("tekken.json special token count does not match its "
                                    "configuration");
    }
    added_tokens_.reserve(specials);
    std::unordered_set<std::string_view> special_contents;
    for (const Json& item : special_tokens) {
        const auto id = static_cast<int>(added_tokens_.size());
        if (require_integer_field(item, "rank", label) != id) {
            throw std::invalid_argument("tekken.json special token ranks must be consecutive");
        }
        AddedToken token;
        token.id      = id;
        token.content = require_string_field(item, "token_str", label);
        token.special = true;
        validate_supported_added_token(token, label);
        added_tokens_.push_back(std::move(token));
    }
    for (const AddedToken& token : added_tokens_) {
        if (!special_contents.insert(token.content).second) {
            throw std::invalid_argument("tekken.json has duplicate special token content");
        }
    }

    const std::vector<std::string> ranks = load_tekken_ranks(root, rank_count, label);
    const auto rank_id = [&](std::size_t rank) { return static_cast<int>(specials + rank); };

    // Interned symbols are ranks: every BPE intermediate of a tiktoken merge is a rank.
    std::unordered_map<std::string_view, int> rank_of;
    rank_of.reserve(rank_count);
    for (std::size_t rank = 0; rank < rank_count; ++rank) {
        if (ranks[rank].empty() || !rank_of.emplace(ranks[rank], static_cast<int>(rank)).second) {
            throw std::invalid_argument("tekken.json vocab has an empty or duplicate token");
        }
    }
    byte_to_intern_id_.fill(-1);
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const char symbol = static_cast<char>(static_cast<unsigned char>(byte));
        const auto found  = rank_of.find(std::string_view(&symbol, 1));
        if (found == rank_of.end()) {
            throw std::invalid_argument("tekken.json vocab lacks a single-byte token");
        }
        byte_to_intern_id_[static_cast<std::size_t>(byte)] = found->second;
    }

    // A pair (a, b) merges with the rank of a + b when that concatenation is a rank. Every split
    // of every rank into two ranks is such a pair, and each pair names exactly one concatenation.
    std::vector<std::tuple<int, int, int>> pairs;
    for (std::size_t rank = 0; rank < rank_count; ++rank) {
        const std::string_view token = ranks[rank];
        for (std::size_t split = 1; split < token.size(); ++split) {
            const auto left  = rank_of.find(token.substr(0, split));
            const auto right = rank_of.find(token.substr(split));
            if (left != rank_of.end() && right != rank_of.end()) {
                pairs.emplace_back(left->second, right->second, static_cast<int>(rank));
            }
        }
    }
    bpe_pair_table_.slots.assign(bpe_table_size(pairs.size()), BpePairSlot{});
    bpe_pair_table_.mask = bpe_pair_table_.slots.size() - 1;
    for (const auto& [left, right, rank] : pairs) {
        insert_bpe_pair(bpe_pair_table_, pack_bpe_pair(left, right), rank, rank);
    }
    has_bpe_merges_ = true;

    intern_emit_ids_.resize(rank_count);
    intern_emit_offsets_.resize(rank_count + 1);
    for (std::size_t rank = 0; rank < rank_count; ++rank) {
        intern_emit_ids_[rank]     = rank_id(rank);
        intern_emit_offsets_[rank] = rank;
    }
    intern_emit_offsets_.back() = rank_count;

    const auto vocabulary = static_cast<std::size_t>(vocabulary_size);
    valid_token_ids_.assign(vocabulary, 1);
    decoded_offsets_.resize(vocabulary + 1);
    for (std::size_t id = 0; id < vocabulary; ++id) {
        decoded_offsets_[id] = decoded_bytes_.size();
        decoded_bytes_.append(id < specials ? std::string_view(added_tokens_[id].content)
                                            : std::string_view(ranks[id - specials]));
    }
    decoded_offsets_.back() = decoded_bytes_.size();
    build_added_token_tables(vocabulary, options);
    build_merge_exceptions();

    const auto eos = std::find_if(added_tokens_.begin(), added_tokens_.end(),
                                  [](const AddedToken& token) { return token.content == "</s>"; });
    if (eos == added_tokens_.end()) {
        throw std::invalid_argument("tekken.json has no </s> special token");
    }
    default_stop_token_ids_ = {eos->id};
}

void Tokenizer::build_added_token_tables(std::size_t vocabulary_size,
                                         const TokenizerOptions& options) {
    special_token_ids_.assign(vocabulary_size, 0);
    added_token_ids_.assign(vocabulary_size, 0);
    for (const AddedToken& token : added_tokens_) {
        const auto index           = static_cast<std::size_t>(token.id);
        added_token_ids_.at(index) = 1;
        const bool visible =
            std::find(options.visible_added_tokens.begin(), options.visible_added_tokens.end(),
                      token.content) != options.visible_added_tokens.end();
        if (token.special && !visible) { special_token_ids_.at(index) = 1; }
    }

    added_trie_.clear();
    added_trie_.emplace_back();
    added_start_bytes_.fill(0);
    for (std::size_t token_index = 0; token_index < added_tokens_.size(); ++token_index) {
        const std::string& content = added_tokens_[token_index].content;
        if (content.empty()) { continue; }
        added_start_bytes_[static_cast<unsigned char>(content[0])] = 1;
        int node                                                   = 0;
        for (const unsigned char byte : content) {
            int child = added_trie_[static_cast<std::size_t>(node)].next[byte];
            if (child < 0) {
                child = static_cast<int>(added_trie_.size());
                added_trie_[static_cast<std::size_t>(node)].next[byte] = child;
                added_trie_.emplace_back();
            }
            node = child;
        }
        int& first = added_trie_[static_cast<std::size_t>(node)].token_index;
        if (first < 0) { first = static_cast<int>(token_index); }
    }
}

void Tokenizer::build_merge_exceptions() {
    BpeScratch scratch;
    std::vector<int> merged;
    for (std::size_t id = 0; id < valid_token_ids_.size(); ++id) {
        if (valid_token_ids_[id] == 0 || added_token_ids_[id] != 0) { continue; }
        const std::string_view word(decoded_bytes_.data() + decoded_offsets_[id],
                                    decoded_offsets_[id + 1] - decoded_offsets_[id]);
        merged.clear();
        append_bpe_word(merged, word, bpe_pair_table_, byte_to_intern_id_, intern_emit_ids_,
                        intern_emit_offsets_, scratch);
        if (merged.size() != 1 || merged.front() != static_cast<int>(id)) {
            merge_exception_ids_.emplace(word, static_cast<int>(id));
        }
    }
}

std::optional<std::pair<std::size_t, int>>
Tokenizer::find_leftmost_added(std::string_view text, std::size_t pos,
                               std::span<const ByteSpan> literal_spans) const {
    std::size_t literal = static_cast<std::size_t>(
        std::partition_point(literal_spans.begin(), literal_spans.end(),
                             [pos](const ByteSpan& span) { return span.end <= pos; }) -
        literal_spans.begin());
    for (std::size_t i = pos; i < text.size(); ++i) {
        if (added_start_bytes_[static_cast<unsigned char>(text[i])] == 0) { continue; }
        while (literal < literal_spans.size() && literal_spans[literal].end <= i) { ++literal; }
        // A match may neither start inside a literal span nor extend into the next one.
        std::size_t limit = text.size();
        if (literal < literal_spans.size()) {
            if (literal_spans[literal].begin <= i) {
                i = literal_spans[literal].end - 1;
                continue;
            }
            limit = literal_spans[literal].begin;
        }
        int node             = 0;
        int best             = -1;
        std::size_t best_len = 0;
        for (std::size_t j = i; j < limit; ++j) {
            const int child = added_trie_[static_cast<std::size_t>(node)]
                                  .next[static_cast<unsigned char>(text[j])];
            if (child < 0) { break; }
            node                  = child;
            const int token_index = added_trie_[static_cast<std::size_t>(node)].token_index;
            if (token_index >= 0 && (best < 0 || token_index < best)) {
                best     = token_index;
                best_len = j - i + 1;
            }
        }
        if (best >= 0) {
            (void)best_len;
            return std::pair<std::size_t, int>{i, best};
        }
    }
    return std::nullopt;
}

namespace {

void validate_literal_spans(std::string_view text, std::span<const ByteSpan> literal_spans) {
    std::size_t previous_end = 0;
    for (const ByteSpan span : literal_spans) {
        if (span.begin >= span.end || span.end > text.size() || span.begin < previous_end) {
            throw std::invalid_argument(
                "Tokenizer literal byte spans must be ordered, disjoint, nonempty, and in range");
        }
        previous_end = span.end;
    }
}

} // namespace

std::vector<int> Tokenizer::encode(std::string_view text, EncodeOptions options,
                                   std::span<const ByteSpan> literal_spans) const {
    return encode(text, std::nullopt, options, literal_spans).ids;
}

bool Tokenizer::is_encode_loop_pos(std::string_view text, std::size_t n, EncodeOptions options,
                                   std::span<const ByteSpan> literal_spans) const {
    if (n == 0 || n == text.size()) { return true; }
    if (n > text.size()) { return false; }
    if (!options.parse_added_tokens) { return false; }
    std::size_t pos = 0;
    validate_literal_spans(text, literal_spans);
    while (pos < text.size()) {
        const auto match = find_leftmost_added(text, pos, literal_spans);
        if (!match) { return false; }
        const std::size_t match_pos = match->first;
        const int match_index       = match->second;
        if (match_pos > pos) {
            if (n == match_pos) { return true; }
            if (n < match_pos) { return false; }
        }
        pos = match_pos + added_tokens_[static_cast<std::size_t>(match_index)].content.size();
        if (n == pos) { return true; }
        if (n < pos) { return false; }
    }
    return false;
}

EncodedText Tokenizer::encode(std::string_view text, std::optional<std::size_t> prefix_byte_end,
                              EncodeOptions options,
                              std::span<const ByteSpan> literal_spans) const {
    BpeScratch scratch;
    const BpeTables tables{.has_bpe_merges      = has_bpe_merges_,
                           .nfc_normalize       = nfc_normalize_,
                           .pre_tokenizer       = pre_tokenizer_,
                           .pair_table          = bpe_pair_table_,
                           .byte_to_intern_id   = byte_to_intern_id_,
                           .intern_emit_ids     = intern_emit_ids_,
                           .intern_emit_offsets = intern_emit_offsets_,
                           .merge_exception_ids = merge_exception_ids_};
    EncodedText encoded;
    if (text.empty()) { return encoded; }
    auto mark_prefix = [&](std::size_t byte_pos) {
        if (prefix_byte_end && !encoded.prefix_tokens && byte_pos == *prefix_byte_end) {
            encoded.prefix_tokens = static_cast<std::uint32_t>(encoded.ids.size());
        }
    };
    mark_prefix(0);
    if (!options.parse_added_tokens) {
        append_bpe_ids(encoded.ids, text, tables, scratch);
        mark_prefix(text.size());
        return encoded;
    }

    validate_literal_spans(text, literal_spans);
    // Encodes text[begin, end), which holds no added-token match. A match never lies inside a
    // literal span, so every span is wholly inside one such run; segmented spans split it.
    std::size_t literal         = 0;
    const auto append_unmatched = [&](std::size_t begin, std::size_t end) {
        if (literal_span_tokenization_ == LiteralSpanTokenization::Contiguous) {
            append_bpe_ids(encoded.ids, text.substr(begin, end - begin), tables, scratch);
            return;
        }
        std::size_t cursor = begin;
        while (cursor < end) {
            while (literal < literal_spans.size() && literal_spans[literal].end <= cursor) {
                ++literal;
            }
            std::size_t cut = end;
            if (literal < literal_spans.size()) {
                const ByteSpan span = literal_spans[literal];
                cut                 = std::min(end, span.begin > cursor ? span.begin : span.end);
            }
            append_bpe_ids(encoded.ids, text.substr(cursor, cut - cursor), tables, scratch);
            cursor = cut;
        }
    };
    std::size_t pos = 0;
    while (pos < text.size()) {
        const auto match = find_leftmost_added(text, pos, literal_spans);
        if (!match) {
            append_unmatched(pos, text.size());
            mark_prefix(text.size());
            break;
        }
        const std::size_t match_pos   = match->first;
        const int match_index         = match->second;
        const AddedToken& match_token = added_tokens_[static_cast<std::size_t>(match_index)];
        if (match_pos > pos) {
            append_unmatched(pos, match_pos);
            mark_prefix(match_pos);
        }

        encoded.ids.push_back(match_token.id);
        pos = match_pos + match_token.content.size();
        mark_prefix(pos);
    }
    return encoded;
}

std::string Tokenizer::decode(std::span<const int> ids, DecodeOptions options) const {
    std::string text;
    const std::size_t terminal_stop_index =
        (!ids.empty() && is_stop_token_id(options.stop_token_ids, ids.back())) ? ids.size() - 1
                                                                               : ids.size();

    for (std::size_t i = 0; i < ids.size(); ++i) {
        const int id = ids[i];
        if (i == terminal_stop_index) { continue; }
        text += decode_token_bytes(id, options.skip_special_tokens);
    }
    (void)uni::utf8_codepoints(text, "Tokenizer::decode reconstructed output");
    return text;
}

std::string_view Tokenizer::decode_token_bytes(int id, bool skip_special_tokens) const {
    if (skip_special_tokens && is_special_token(id)) { return {}; }
    if (id < 0) {
        throw std::invalid_argument("Tokenizer::decode received negative token id " +
                                    std::to_string(id));
    }
    const auto index = static_cast<std::size_t>(id);
    if (index + 1 >= decoded_offsets_.size() || index >= valid_token_ids_.size() ||
        valid_token_ids_[index] == 0) {
        throw std::out_of_range("Tokenizer::decode token id " + std::to_string(id) +
                                " is outside loaded vocabulary");
    }
    const std::size_t begin = decoded_offsets_[index];
    const std::size_t end   = decoded_offsets_[index + 1];
    if (begin > end || end > decoded_bytes_.size()) {
        throw std::logic_error("Tokenizer decode table is corrupt");
    }
    if (begin == end) { return {}; }
    return std::string_view(decoded_bytes_.data() + begin, end - begin);
}

bool Tokenizer::is_special_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < special_token_ids_.size() &&
           special_token_ids_[static_cast<std::size_t>(id)] != 0;
}

bool Tokenizer::is_valid_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < valid_token_ids_.size() &&
           valid_token_ids_[static_cast<std::size_t>(id)] != 0;
}

bool Tokenizer::has_exact_token_domain(std::size_t size) const noexcept {
    return valid_token_ids_.size() == size &&
           std::find(valid_token_ids_.begin(), valid_token_ids_.end(), 0) == valid_token_ids_.end();
}

} // namespace ninfer::targets::qwen3_6::frontend_internal
