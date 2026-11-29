#include "text/byte_level_bpe.h"

#include "text/unicode.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace ninfer::text {
namespace {

namespace uni = unicode_internal;

constexpr std::uint64_t kEmptyPairKey = ~std::uint64_t{0};

[[nodiscard]] constexpr bool spells_itself(int byte) noexcept {
    return (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
           (byte >= 174 && byte <= 255);
}

// The codepoint spelling each byte, in byte order.
[[nodiscard]] std::array<std::uint32_t, 256> byte_level_codepoints() noexcept {
    std::array<std::uint32_t, 256> codepoints{};
    std::uint32_t next = 256;
    for (int byte = 0; byte < 256; ++byte) {
        codepoints[static_cast<std::size_t>(byte)] =
            spells_itself(byte) ? static_cast<std::uint32_t>(byte) : next++;
    }
    return codepoints;
}

[[nodiscard]] constexpr std::uint64_t pack_pair(int left, int right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

[[nodiscard]] constexpr std::uint64_t hash_pair(std::uint64_t key) noexcept {
    key ^= key >> 30U;
    key *= 0xbf58476d1ce4e5b9ULL;
    key ^= key >> 27U;
    key *= 0x94d049bb133111ebULL;
    key ^= key >> 31U;
    return key;
}

[[nodiscard]] std::size_t pair_table_size(std::size_t pair_count) {
    std::size_t size         = 8;
    const std::size_t needed = pair_count * 2 + 1;
    while (size < needed) { size *= 2; }
    return size;
}

} // namespace

const std::array<std::string, 256>& byte_level_spellings() {
    static const std::array<std::string, 256> spellings = [] {
        std::array<std::string, 256> result;
        const auto codepoints = byte_level_codepoints();
        for (std::size_t byte = 0; byte < result.size(); ++byte) {
            result[byte] = uni::codepoint_to_utf8(static_cast<std::int32_t>(codepoints[byte]));
        }
        return result;
    }();
    return spellings;
}

void append_byte_level_bytes(std::string& out, std::string_view spelled) {
    // Spellings occupy U+0021-U+0143; index the inverse by codepoint.
    static const std::array<int, 0x144> inverse = [] {
        std::array<int, 0x144> result{};
        result.fill(-1);
        const auto codepoints = byte_level_codepoints();
        for (std::size_t byte = 0; byte < codepoints.size(); ++byte) {
            result.at(codepoints[byte]) = static_cast<int>(byte);
        }
        return result;
    }();
    for (const uni::CodepointSpan& codepoint :
         uni::utf8_codepoints(spelled, "byte-level token spelling")) {
        const auto value = static_cast<std::size_t>(codepoint.value);
        if (value >= inverse.size() || inverse[value] < 0) {
            throw std::invalid_argument(
                "byte-level token spelling contains a character outside the byte-level alphabet");
        }
        out.push_back(static_cast<char>(static_cast<unsigned char>(inverse[value])));
    }
}

ByteLevelBpe::ByteLevelBpe(const std::unordered_map<std::string, int>& vocabulary,
                           std::span<const BpeMerge> merges) {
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
        const auto vocab = vocabulary.find(symbol);
        intern_to_vocab.push_back(vocab == vocabulary.end() ? -1 : vocab->second);
        intern_ids.emplace(symbol, intern_id);
        return intern_id;
    };
    if (merges.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("byte-level BPE merge list exceeds the rank range");
    }
    std::vector<std::tuple<int, int, int, int>> interned_pairs;
    interned_pairs.reserve(merges.size());
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const BpeMerge& merge = merges[rank];
        interned_pairs.emplace_back(intern_symbol(merge.left), intern_symbol(merge.right),
                                    intern_symbol(merge.left + merge.right),
                                    static_cast<int>(rank));
    }
    pairs_.assign(pair_table_size(interned_pairs.size()), PairSlot{});
    pair_mask_ = pairs_.size() - 1;
    for (const auto& [left, right, result, rank] : interned_pairs) {
        insert_pair(pack_pair(left, right), rank, result);
    }

    const auto& spellings = byte_level_spellings();
    for (std::size_t byte = 0; byte < spellings.size(); ++byte) {
        byte_to_intern_id_[byte] = intern_symbol(spellings[byte]);
    }

    intern_emit_offsets_.reserve(intern_str.size() + 1);
    intern_emit_offsets_.push_back(0);
    for (std::size_t intern_id = 0; intern_id < intern_str.size(); ++intern_id) {
        const std::size_t emit_begin = intern_emit_ids_.size();
        if (intern_to_vocab[intern_id] >= 0) {
            intern_emit_ids_.push_back(intern_to_vocab[intern_id]);
        } else {
            // A merged symbol outside the vocabulary emits its characters when each is a token.
            const std::vector<uni::CodepointSpan> pieces =
                uni::utf8_codepoints(intern_str[intern_id], "byte-level BPE symbol");
            if (pieces.size() > 1) {
                bool ok = true;
                for (const uni::CodepointSpan& piece : pieces) {
                    const auto vocab =
                        vocabulary.find(intern_str[intern_id].substr(piece.offset, piece.length));
                    if (vocab == vocabulary.end()) {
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
}

void ByteLevelBpe::insert_pair(std::uint64_t key, int rank, int result) {
    std::size_t index = hash_pair(key) & pair_mask_;
    for (std::size_t probe = 0; probe < pairs_.size(); ++probe) {
        PairSlot& slot = pairs_[index];
        if (slot.key == kEmptyPairKey) {
            slot.key    = key;
            slot.rank   = rank;
            slot.result = result;
            return;
        }
        if (slot.key == key) { throw std::invalid_argument("duplicate byte-level BPE merge pair"); }
        index = (index + 1) & pair_mask_;
    }
    throw std::logic_error("byte-level BPE pair table is full");
}

const ByteLevelBpe::PairSlot* ByteLevelBpe::find_pair(int left, int right) const noexcept {
    const std::uint64_t key = pack_pair(left, right);
    std::size_t index       = hash_pair(key) & pair_mask_;
    for (std::size_t probe = 0; probe < pairs_.size(); ++probe) {
        const PairSlot& slot = pairs_[index];
        if (slot.key == key) { return &slot; }
        if (slot.key == kEmptyPairKey) { return nullptr; }
        index = (index + 1) & pair_mask_;
    }
    return nullptr;
}

void ByteLevelBpe::encode_word(std::string_view word, Scratch& scratch,
                               std::vector<int>& ids) const {
    if (word.empty()) { return; }
    if (word.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("byte-level BPE word exceeds the node index range");
    }
    auto& nodes      = scratch.nodes_;
    auto& candidates = scratch.candidates_;
    nodes.clear();
    candidates.clear();
    nodes.reserve(word.size());
    for (const unsigned char byte : word) {
        const int index = static_cast<int>(nodes.size());
        nodes.push_back({byte_to_intern_id_[byte], index - 1, -1, 0});
        if (index > 0) { nodes[static_cast<std::size_t>(index - 1)].next = index; }
    }
    // Short words fit in cache; a linear rank scan avoids heap bookkeeping. Long words use a heap
    // so merge selection cannot become quadratic in the word length. Both select the lowest rank
    // and, on equal ranks, the leftmost pair.
    if (word.size() <= 64U) {
        for (;;) {
            int best_left        = -1;
            int best_rank        = std::numeric_limits<int>::max();
            const PairSlot* best = nullptr;
            for (int index = 0; index >= 0; index = nodes[static_cast<std::size_t>(index)].next) {
                const auto& left = nodes[static_cast<std::size_t>(index)];
                if (left.next < 0) { break; }
                const auto* pair =
                    find_pair(left.intern_id, nodes[static_cast<std::size_t>(left.next)].intern_id);
                if (pair != nullptr && pair->rank < best_rank) {
                    best_rank = pair->rank;
                    best      = pair;
                    best_left = index;
                }
            }
            if (best == nullptr) { break; }
            auto& left     = nodes[static_cast<std::size_t>(best_left)];
            left.intern_id = best->result;
            left.next      = nodes[static_cast<std::size_t>(left.next)].next;
            if (left.next >= 0) { nodes[static_cast<std::size_t>(left.next)].prev = best_left; }
        }
    } else {
        const auto later = [](const Scratch::Candidate& a, const Scratch::Candidate& b) noexcept {
            return a.rank > b.rank || (a.rank == b.rank && a.left > b.left);
        };
        candidates.reserve(word.size());
        const auto candidate = [&](int left) {
            if (left < 0) { return; }
            const auto& a   = nodes[static_cast<std::size_t>(left)];
            const int right = a.next;
            if (right < 0) { return; }
            const auto& b = nodes[static_cast<std::size_t>(right)];
            if (const auto* pair = find_pair(a.intern_id, b.intern_id)) {
                candidates.push_back(
                    {pair->rank, left, right, pair->result, a.generation, b.generation});
            }
        };
        for (std::size_t index = 0; index + 1 < nodes.size(); ++index) {
            candidate(static_cast<int>(index));
        }
        std::make_heap(candidates.begin(), candidates.end(), later);
        while (!candidates.empty()) {
            std::pop_heap(candidates.begin(), candidates.end(), later);
            const auto merge = candidates.back();
            candidates.pop_back();
            auto& left  = nodes[static_cast<std::size_t>(merge.left)];
            auto& right = nodes[static_cast<std::size_t>(merge.right)];
            // A merge invalidates stale candidates that name either node.
            if (left.next != merge.right || left.generation != merge.left_generation ||
                right.generation != merge.right_generation) {
                continue;
            }
            left.intern_id = merge.result;
            left.next      = right.next;
            ++left.generation;
            ++right.generation;
            if (left.next >= 0) { nodes[static_cast<std::size_t>(left.next)].prev = merge.left; }
            const auto append = [&](int index) {
                const auto before = candidates.size();
                candidate(index);
                if (candidates.size() != before) {
                    std::push_heap(candidates.begin(), candidates.end(), later);
                }
            };
            append(left.prev);
            append(merge.left);
        }
    }
    for (int index = 0; index >= 0; index = nodes[static_cast<std::size_t>(index)].next) {
        const auto intern_id =
            static_cast<std::size_t>(nodes[static_cast<std::size_t>(index)].intern_id);
        const std::size_t emit_begin = intern_emit_offsets_[intern_id];
        const std::size_t emit_end   = intern_emit_offsets_[intern_id + 1];
        if (emit_begin == emit_end) {
            throw std::invalid_argument("byte-level BPE produced a symbol outside the vocabulary");
        }
        ids.insert(ids.end(), intern_emit_ids_.begin() + static_cast<std::ptrdiff_t>(emit_begin),
                   intern_emit_ids_.begin() + static_cast<std::ptrdiff_t>(emit_end));
    }
}

} // namespace ninfer::text
