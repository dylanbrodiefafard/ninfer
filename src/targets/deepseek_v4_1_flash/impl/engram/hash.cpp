#include "targets/deepseek_v4_1_flash/impl/engram/hash.h"

#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::deepseek_v4_1_flash {

EngramHash::EngramHash(
    std::vector<std::int32_t> token_map,
    const std::array<std::array<std::int64_t, kEngramMaxNgram>, kEngramLayers>& multipliers,
    const Table& head_sizes, const Table& head_offsets)
    : token_map_(std::move(token_map)), multipliers_(multipliers), head_sizes_(head_sizes),
      head_offsets_(head_offsets), pad_(0) {
    for (const std::int32_t id : token_map_) {
        if (id < 0 || id >= kEngramCompressedTokens) {
            throw std::invalid_argument("Engram token_map entry " + std::to_string(id) +
                                        " is outside [0, 99092)");
        }
    }
    if (std::cmp_less_equal(token_map_.size(), kEngramPadTokenId)) {
        throw std::invalid_argument("Engram token_map does not cover the pad token id");
    }
    pad_ = token_map_[kEngramPadTokenId];
    constexpr std::int64_t kMaxMultiplier =
        std::numeric_limits<std::int64_t>::max() / kEngramCompressedTokens;
    for (const auto& layer : multipliers_) {
        for (const std::int64_t m : layer) {
            if (m <= 0 || m % 2 == 0 || m > kMaxMultiplier) {
                throw std::invalid_argument("Engram multiplier " + std::to_string(m) +
                                            " is not odd in (0, (2^63 - 1) / 99092]");
            }
        }
    }
    for (int e = 0; e < kEngramLayers; ++e) {
        for (int c = 0; c < kEngramColumns; ++c) {
            if (head_sizes_[e][c] <= 0 || head_offsets_[e][c] < 0 ||
                head_offsets_[e][c] >
                    std::numeric_limits<std::int64_t>::max() - head_sizes_[e][c]) {
                throw std::invalid_argument("Engram head size or offset out of range");
            }
        }
    }
}

std::int64_t EngramHash::compressed(std::int32_t token) const {
    return token_map_[static_cast<std::size_t>(token)];
}

void EngramHash::rows(std::span<const std::int32_t> history, std::span<const std::int32_t> tokens,
                      const std::array<std::span<std::int64_t>, kEngramLayers>& rows) const {
    const auto valid = [&](std::int32_t token) {
        return token >= 0 && std::cmp_less(token, token_map_.size());
    };
    constexpr std::size_t kContext = kEngramMaxNgram - 1;
    if (history.size() > kContext) { history = history.subspan(history.size() - kContext); }
    for (const std::int32_t token : history) {
        if (!valid(token)) { throw std::invalid_argument("Engram history token id out of range"); }
    }
    for (const std::int32_t token : tokens) {
        if (!valid(token)) { throw std::invalid_argument("Engram token id out of range"); }
    }
    for (const auto& out : rows) {
        if (out.size() != tokens.size() * kEngramColumns) {
            throw std::invalid_argument("Engram rows output must hold 24 values per token");
        }
    }
    // Before position t's shift, window[n] is the compressed id of the token n + 1 positions
    // before t (pad before the sequence start); after it, window[n] is n positions back.
    std::array<std::int64_t, kEngramMaxNgram> window{};
    window.fill(pad_);
    for (std::size_t i = 0; i < history.size(); ++i) {
        window[history.size() - 1 - i] = compressed(history[i]);
    }
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        for (int n = kEngramMaxNgram - 1; n > 0; --n) { window[n] = window[n - 1]; }
        window[0] = compressed(tokens[t]);
        for (int e = 0; e < kEngramLayers; ++e) {
            // Products are below 2^63 by the multiplier bound; XOR of non-negative values stays
            // non-negative, so % is the mathematical remainder.
            std::int64_t rolling = window[0] * multipliers_[e][0];
            std::int64_t* out    = rows[e].data() + t * kEngramColumns;
            for (int n = 1; n < kEngramMaxNgram; ++n) {
                rolling ^= window[n] * multipliers_[e][n];
                for (int h = 0; h < kEngramHeads; ++h) {
                    const int c = (n - 1) * kEngramHeads + h;
                    out[c]      = rolling % head_sizes_[e][c] + head_offsets_[e][c];
                }
            }
        }
    }
}

} // namespace ninfer::targets::deepseek_v4_1_flash
