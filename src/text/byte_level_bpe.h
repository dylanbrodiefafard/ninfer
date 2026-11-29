#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer::text {

// The GPT-2 byte-level alphabet: printable Latin-1 bytes (0x21-0x7E, 0xA1-0xAC, 0xAE-0xFF) spell
// themselves and the other 68 bytes spell U+0100 upward in byte order. Vocabulary and merge
// strings of a byte-level BPE model use these spellings; decoded token bytes do not.
[[nodiscard]] const std::array<std::string, 256>& byte_level_spellings();

// Appends the raw bytes a byte-level-spelled string denotes. Throws std::invalid_argument for
// malformed UTF-8 or a character outside the alphabet.
void append_byte_level_bytes(std::string& out, std::string_view spelled);

// One merge rule of a byte-level BPE model, spelled in the byte-level alphabet. A rule's rank is
// its index in the merge list; lower ranks merge first.
struct BpeMerge {
    std::string left;
    std::string right;
};

// The rank-ordered byte-level BPE merge engine shared by the tokenizers that use it. Words are
// pre-tokenized raw bytes; each byte starts as its own symbol, and the lowest-ranked adjacent pair
// merges first, the leftmost on equal ranks, until no adjacent pair has a rule. A final symbol
// that is not a vocabulary token emits the ids of its individual characters when each is one,
// and the word fails otherwise. Immutable after construction and safe to share across threads;
// each concurrent caller passes its own Scratch.
class ByteLevelBpe {
public:
    // `vocabulary` maps byte-level-spelled tokens to ids. Throws std::invalid_argument for a
    // duplicate merge pair or a merge list longer than the int rank range.
    ByteLevelBpe(const std::unordered_map<std::string, int>& vocabulary,
                 std::span<const BpeMerge> merges);

    // Per-call working storage, reused across words to amortize allocation.
    class Scratch {
    public:
        Scratch() = default;

    private:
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

        std::vector<Node> nodes_;
        std::vector<Candidate> candidates_;

        friend class ByteLevelBpe;
    };

    // Appends the ids of one pre-tokenized word of raw bytes. Throws std::invalid_argument when a
    // final symbol, a lone byte included, has no vocabulary spelling.
    void encode_word(std::string_view word, Scratch& scratch, std::vector<int>& ids) const;

private:
    struct PairSlot {
        std::uint64_t key = ~std::uint64_t{0};
        int rank          = 0;
        int result        = -1;
    };

    [[nodiscard]] const PairSlot* find_pair(int left, int right) const noexcept;
    void insert_pair(std::uint64_t key, int rank, int result);

    // Open-addressed (left, right) -> (rank, merged symbol) table over interned symbol ids, at
    // most half full, sized to a power of two.
    std::vector<PairSlot> pairs_;
    std::size_t pair_mask_ = 0;
    // Each interned symbol's emitted vocabulary ids are intern_emit_ids_[offsets[i], offsets[i+1]).
    std::vector<int> intern_emit_ids_;
    std::vector<std::size_t> intern_emit_offsets_;
    std::array<int, 256> byte_to_intern_id_{};
};

} // namespace ninfer::text
