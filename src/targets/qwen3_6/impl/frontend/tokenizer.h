#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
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

// How literal spans bound the byte-level BPE runs between added tokens.
enum class LiteralSpanTokenization : std::uint8_t {
    // Literal spans only suppress added-token matching. Each run between added tokens is
    // pretokenized as one text, as a chat template's rendered string is.
    Contiguous,
    // Each literal span is also its own pretokenization run: BPE restarts at its begin and end, as
    // a chat encoder that tokenizes every data segment separately produces.
    Segmented,
};

struct TokenizerOptions {
    LiteralSpanTokenization literal_spans = LiteralSpanTokenization::Contiguous;
    // Contents of added tokens that decode as text even when tokenizer.json marks them special.
    // Contents that name no added token are ignored.
    std::span<const std::string_view> visible_added_tokens;
};

struct TransparentStringHash {
    using is_transparent = void;

    [[nodiscard]] std::size_t operator()(std::string_view text) const noexcept {
        return std::hash<std::string_view>{}(text);
    }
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

// A Hugging Face tokenizer: byte-level BPE with merges and the Qwen2 pre-tokenizer.
struct TokenizerResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::string_view generation_config_json;
};

// A Mistral Tekken tokenizer (`tekken.json`, version v15): the special tokens take ids
// [0, specials), and BPE rank r takes id specials + r. Ranks are raw byte strings, merged
// tiktoken-style: the adjacent pair whose concatenation has the lowest rank merges first, and a
// pre-tokenized word that is itself a rank encodes as that rank.
struct TekkenResources {
    std::string_view tekken_json;
};

struct EncodedText {
    std::vector<int> ids;
    std::optional<std::uint32_t> prefix_tokens;
};

struct BpePairSlot {
    std::uint64_t key = ~std::uint64_t{0};
    int rank          = 0;
    int result        = -1;
};

struct BpePairTable {
    std::vector<BpePairSlot> slots;
    std::size_t mask = 0;
};

struct AddedTrieNode {
    std::array<int, 256> next{};
    int token_index = -1;

    AddedTrieNode() { next.fill(-1); }
};

// The pre-tokenizer splitting ordinary text into the words BPE encodes independently.
enum class PreTokenizer : std::uint8_t {
    // The Qwen2 split pattern of the Hugging Face tokenizers.
    Qwen2,
    // Tekken v15's `config.pattern`: case-aware letter runs and right-aligned three-digit groups.
    TekkenV15,
};

class Tokenizer {
public:
    explicit Tokenizer(TokenizerResources resources, TokenizerOptions options = {});
    explicit Tokenizer(TekkenResources resources, TokenizerOptions options = {});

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

    // The token ID extent includes any gaps in the vocabulary.
    [[nodiscard]] std::size_t token_domain_size() const noexcept { return valid_token_ids_.size(); }

    [[nodiscard]] bool has_exact_token_domain(std::size_t size) const noexcept;

private:
    // Builds the added-token classification and match trie from added_tokens_ over a vocabulary
    // of `vocabulary_size` ids.
    void build_added_token_tables(std::size_t vocabulary_size, const TokenizerOptions& options);
    // Records every vocabulary entry whose bytes BPE merges do not reproduce, so that a word equal
    // to an entry encodes as that entry. Requires the decode and BPE tables.
    void build_merge_exceptions();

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
    BpePairTable bpe_pair_table_;
    std::vector<int> intern_emit_ids_;
    std::vector<std::size_t> intern_emit_offsets_;
    std::array<int, 256> byte_to_intern_id_{};
    bool has_bpe_merges_ = true;
    // tokenizer.json `normalizer`: null applies no normalization, NFC applies NFC.
    bool nfc_normalize_                                = true;
    PreTokenizer pre_tokenizer_                        = PreTokenizer::Qwen2;
    LiteralSpanTokenization literal_span_tokenization_ = LiteralSpanTokenization::Contiguous;
    // With `model.ignore_merges`, and always for Tekken, a pretokenized word that is a vocabulary
    // entry encodes as that entry. Only the entries whose bytes BPE merges do not reproduce are
    // stored, keyed by their bytes; every other entry encodes identically through merges.
    std::unordered_map<std::string, int, TransparentStringHash, std::equal_to<>>
        merge_exception_ids_;
    std::vector<AddedToken> added_tokens_;
    std::vector<AddedTrieNode> added_trie_;
    std::array<std::uint8_t, 256> added_start_bytes_{};
    std::vector<int> default_stop_token_ids_;
};

} // namespace ninfer::targets::qwen3_6::frontend_internal
