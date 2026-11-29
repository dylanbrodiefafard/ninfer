#pragma once

// The DeepSeek-V4.1-Flash Engram n-gram hash: the 24 table rows per Engram layer that a token
// position reads, computed on the host from the raw token ids of the position and its three
// predecessors.

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

inline constexpr int kEngramLayers                    = 2;
inline constexpr int kEngramMaxNgram                  = 4; // orders 2, 3 and 4
inline constexpr int kEngramHeads                     = 8; // heads per order
inline constexpr int kEngramColumns                   = (kEngramMaxNgram - 1) * kEngramHeads; // 24
inline constexpr std::int32_t kEngramPadTokenId       = 2;
inline constexpr std::int64_t kEngramCompressedTokens = 99'092;

/**
 * The artifact's hash constants (the text/engram tensors): token_map maps a raw token id to its
 * compressed id in [0, 99092); multipliers[e][n] is the odd multiplier of n-gram position n of
 * Engram layer e, at most (2^63 - 1) / 99092 so every product fits int64; head_sizes[e][c] and
 * head_offsets[e][c] are the row count and the absolute first row of column c = (n - 2) * 8 + h
 * (order n, head h). The constructor validates these bounds and throws std::invalid_argument
 * otherwise.
 */
class EngramHash {
public:
    using Table = std::array<std::array<std::int64_t, kEngramColumns>, kEngramLayers>;

    EngramHash(
        std::vector<std::int32_t> token_map,
        const std::array<std::array<std::int64_t, kEngramMaxNgram>, kEngramLayers>& multipliers,
        const Table& head_sizes, const Table& head_offsets);

    /**
     * Rows of positions |history| .. |history| + T - 1 of the sequence history ++ tokens, where
     * T = tokens.size(). `history` holds the raw ids of the earlier tokens (only its last three
     * are read; an empty history means `tokens` starts the sequence, and a position whose n-gram
     * reaches before the sequence start reads the compressed pad id there). rows[e] receives layer
     * e's I64 [24, T] row ids, column t's 24 rows contiguous in column order. Every token id must
     * index token_map, and each rows[e] must hold 24 T values; otherwise std::invalid_argument is
     * thrown before any output is written.
     */
    void rows(std::span<const std::int32_t> history, std::span<const std::int32_t> tokens,
              const std::array<std::span<std::int64_t>, kEngramLayers>& rows) const;

private:
    [[nodiscard]] std::int64_t compressed(std::int32_t token) const;

    std::vector<std::int32_t> token_map_;
    std::array<std::array<std::int64_t, kEngramMaxNgram>, kEngramLayers> multipliers_;
    Table head_sizes_;
    Table head_offsets_;
    std::int64_t pad_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
