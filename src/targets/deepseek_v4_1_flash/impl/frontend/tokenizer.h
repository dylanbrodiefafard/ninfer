#pragma once

#include "ninfer/types.h"
#include "runtime/grammar/vocabulary.h"
#include "text/byte_level_bpe.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal {

// The identity's vocabulary is a compile-time constant; the artifact's vocabulary must match it.
inline constexpr std::size_t kTokenDomain = 129280;
// The ranked byte-level BPE merges of this vocabulary.
inline constexpr std::size_t kMergeCount = 127741;

inline constexpr TokenId kBosToken            = 0;
inline constexpr TokenId kEosToken            = 1;
inline constexpr TokenId kSystemToken         = 128799;
inline constexpr TokenId kUserToken           = 128803;
inline constexpr TokenId kAssistantToken      = 128804;
inline constexpr TokenId kThinkOpenToken      = 128821;
inline constexpr TokenId kThinkCloseToken     = 128822;
inline constexpr TokenId kDsmlToken           = 128825;
inline constexpr TokenId kLatestReminderToken = 128828;

// GGUF token types of this vocabulary. Control and user-defined tokens are added tokens: they
// are matched in text before pre-tokenization and decode to their literal UTF-8 text.
enum class TokenType : std::uint8_t {
    Normal      = 1,
    Control     = 3,
    UserDefined = 4,
};

// A half-open byte range [begin, end) of literal (client-supplied) text.
struct ByteSpan {
    std::size_t begin = 0;
    std::size_t end   = 0;

    friend bool operator==(const ByteSpan&, const ByteSpan&) = default;
};

// The artifact's `frontend/bpe_vocabulary.json` resource (deepseek-v4.1-flash-artifact.md
// Section 4): one JSON object with exactly the members tokens (the token strings by id),
// token_types (their GGUF token types) and merges ("left right" strings in rank order). Normal
// tokens and merges use the GPT-2 byte-level spelling; added tokens are literal text. The
// pre-tokenizer and the special-token ids are this frontend's code.
struct TokenizerResources {
    std::string_view bpe_vocabulary_json;
};

// DeepSeek-V4.1's byte-level BPE tokenizer. Encoding splits out every added token by
// leftmost-longest match on the raw text, then pre-tokenizes each remaining run with the
// `joyai-llm` sequence (three isolated regex splits: digit runs of at most three, CJK and kana
// runs, then the GPT-2-style word/punctuation/whitespace split) and merges each piece with the
// shared byte-level BPE engine. There is no normalizer and no automatic BOS. Immutable after
// construction and safe to share across threads.
class Tokenizer {
public:
    // Throws std::invalid_argument when the resource is malformed or is not exactly this
    // identity's vocabulary (domain, merge count, token types and named special tokens).
    explicit Tokenizer(TokenizerResources resources);

    // Added-token text in `text` encodes as its added token, except within the literal spans:
    // an added token never starts inside a span or extends into one, so client-supplied text
    // there encodes as ordinary byte-level BPE. Pre-tokenization still runs over each whole run
    // between added tokens, spans included. Throws std::invalid_argument for invalid UTF-8 and for
    // spans that are not sorted, disjoint, nonempty and in range.
    [[nodiscard]] std::vector<TokenId> encode(std::string_view text,
                                              std::span<const ByteSpan> literal_spans) const;

    // `encode` with no literal spans: every added-token spelling in `text` encodes as its added
    // token, as HF `tokenizers` encodes. Only for text the frontend itself produced; a prompt
    // with client text goes through `encode` with its spans.
    [[nodiscard]] std::vector<TokenId> encode_trusted(std::string_view text) const {
        return encode(text, {});
    }

    // `ids` is the encoding of a text, or its last tokens. Returns how many of them stay the same
    // when that text continues with a line break, as it does where another message joins the last
    // one's turn ("\n\n"): the continuation can only change the last pre-tokenizer word, which
    // absorbs the line break when it is punctuation, symbols or whitespace, and any whitespace
    // words directly before it. nullopt when those words start before `ids`. Text after an added
    // token is a run of its own, so an added token always stays. Throws std::out_of_range for an id
    // outside the vocabulary.
    [[nodiscard]] std::optional<std::size_t>
    tokens_before_line_break(std::span<const TokenId> ids) const;

    // The exact bytes of one token, added tokens included. Throws std::out_of_range outside the
    // vocabulary.
    [[nodiscard]] std::string_view token_bytes(TokenId token) const;

    // The vocabulary for constrained decoding: normal and user-defined tokens keep their bytes,
    // control tokens other than EOS are never admitted, and EOS is the stop token.
    [[nodiscard]] runtime::grammar::GrammarVocabulary grammar_vocabulary() const;

private:
    // The validated resource, consumed by construction.
    struct Parsed;
    [[nodiscard]] static Parsed parse(std::string_view json);
    explicit Tokenizer(Parsed parsed);

    void append_plain(std::string_view text, text::ByteLevelBpe::Scratch& scratch,
                      std::vector<TokenId>& ids) const;

    struct TrieNode {
        std::array<std::int32_t, 256> next{};
        // The added token whose content ends at this node, or -1.
        TokenId token = -1;

        TrieNode() { next.fill(-1); }
    };

    // One byte blob with per-token offsets: token t is bytes_[offsets_[t], offsets_[t + 1]).
    std::string bytes_;
    std::vector<std::size_t> offsets_;
    std::vector<TokenType> types_;
    text::ByteLevelBpe bpe_;
    std::vector<TrieNode> added_trie_;
    std::array<bool, 256> added_start_bytes_{};
};

} // namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal
