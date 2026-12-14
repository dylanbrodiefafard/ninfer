#pragma once

#include "text/byte_level_bpe.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen3_6::frontend_internal {

struct EncodeOptions {
    bool parse_added_tokens = true;
};

// Half-open byte range [begin, end) of text that is literal content. Added tokens never match
// inside or across a literal span, so client-supplied text containing control markers such as
// `<tool_call>` or `<|im_end|>` encodes as ordinary byte-level BPE. Spans passed to the encoder
// are sorted, disjoint, nonempty and in range.
struct ByteSpan {
    std::size_t begin = 0;
    std::size_t end   = 0;

    friend bool operator==(const ByteSpan&, const ByteSpan&) = default;
};

struct DecodeOptions {
    bool skip_special_tokens = false;
    std::vector<int> stop_token_ids;
};

struct AddedToken {
    int id = -1;
    std::string content;
    bool single_word = false;
    bool lstrip      = false;
    bool rstrip      = false;
    bool normalized  = false;
    bool special     = false;
};

struct TokenizerResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::string_view generation_config_json;
};

struct EncodedText {
    std::vector<int> ids;
    std::optional<std::uint32_t> prefix_tokens;
};

struct AddedTrieNode {
    std::array<int, 256> next{};
    int token_index = -1;

    AddedTrieNode() { next.fill(-1); }
};

class Tokenizer {
public:
    explicit Tokenizer(TokenizerResources resources);

    std::vector<int> encode(std::string_view text, EncodeOptions options = {},
                            std::span<const ByteSpan> literal_spans = {}) const;
    EncodedText encode(std::string_view text, std::optional<std::size_t> prefix_byte_end,
                       EncodeOptions options                   = {},
                       std::span<const ByteSpan> literal_spans = {}) const;
    // True iff `n` is a mark_prefix site of encode(text): 0, each added-token
    // match_pos, each post-match pos (advanced by content.size(), not best_len),
    // or text.size() after leftover BPE. Interior gap/special cuts are false.
    [[nodiscard]] bool is_encode_loop_pos(std::string_view text, std::size_t n,
                                          EncodeOptions options                   = {},
                                          std::span<const ByteSpan> literal_spans = {}) const;
    std::string decode(std::span<const int> ids, DecodeOptions options = {}) const;
    std::string_view decode_token_bytes(int id, bool skip_special_tokens = false) const;

    [[nodiscard]] const std::vector<int>& default_stop_token_ids() const noexcept {
        return default_stop_token_ids_;
    }

    [[nodiscard]] bool is_special_token(int id) const noexcept;
    [[nodiscard]] bool is_valid_token(int id) const noexcept;

    [[nodiscard]] std::size_t token_domain_size() const noexcept { return valid_token_ids_.size(); }

    [[nodiscard]] bool has_exact_token_domain(std::size_t size) const noexcept;

private:
    [[nodiscard]] std::optional<std::pair<std::size_t, int>>
    find_leftmost_added(std::string_view text, std::size_t pos,
                        std::span<const ByteSpan> literal_spans) const;

    // One byte blob and one id blob. Per-token strings and the vocab hash
    // exist only while the constructor is building these tables.
    std::string decoded_bytes_;
    std::vector<std::size_t> decoded_offsets_;
    std::vector<std::uint8_t> valid_token_ids_;
    std::vector<std::uint8_t> special_token_ids_;
    std::vector<std::uint8_t> added_token_ids_;
    // Shared, immutable: copies of a Tokenizer encode with the same engine.
    std::shared_ptr<const text::ByteLevelBpe> bpe_;
    std::vector<AddedToken> added_tokens_;
    std::vector<AddedTrieNode> added_trie_;
    std::array<std::uint8_t, 256> added_start_bytes_{};
    std::vector<int> default_stop_token_ids_;
};

} // namespace ninfer::targets::qwen3_6::frontend_internal
