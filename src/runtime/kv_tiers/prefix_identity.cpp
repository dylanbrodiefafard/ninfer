#include "runtime/kv_tiers/prefix_identity.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::runtime::kv_tiers {
namespace {

constexpr std::uint64_t kFnvPrime64  = 1099511628211ULL;
constexpr std::uint64_t kFnvOffset64 = 14695981039346656037ULL;
// Seeds the high lane apart from the low one, so the two FNV-1a lanes form one 128-bit digest.
constexpr std::uint64_t kHighLaneXor = 0xA5A5A5A5A5A5A5A5ULL;

constexpr PrefixHash128 kEmptyPrefixHash{kFnvOffset64, kFnvOffset64 ^ kHighLaneXor};

// Mixes one token id as four little-endian bytes into both lanes.
void mix_token(PrefixHash128& hash, TokenId token) noexcept {
    const auto value = static_cast<std::uint32_t>(token);
    for (unsigned shift = 0; shift < 32; shift += 8) {
        const std::uint64_t byte = (value >> shift) & 0xFFU;
        hash.lo                  = (hash.lo ^ byte) * kFnvPrime64;
        hash.hi                  = (hash.hi ^ byte) * kFnvPrime64;
    }
}

} // namespace

std::vector<PrefixHash128> token_prefix_hash_chain(std::span<const TokenId> tokens) {
    std::vector<PrefixHash128> chain(tokens.size() + 1);
    chain[0] = kEmptyPrefixHash;
    for (std::size_t k = 0; k < tokens.size(); ++k) {
        chain[k + 1] = chain[k];
        mix_token(chain[k + 1], tokens[k]);
    }
    return chain;
}

PrefixHash128 token_prefix_hash_at(std::span<const TokenId> tokens, std::size_t count) {
    if (count > tokens.size()) { throw std::out_of_range("prefix hash count exceeds the tokens"); }
    PrefixHash128 hash = kEmptyPrefixHash;
    for (const TokenId token : tokens.first(count)) { mix_token(hash, token); }
    return hash;
}

bool stored_identity_valid(const PrefixIdentityCodec* codec, std::span<const std::byte> identity,
                           std::size_t tokens) noexcept {
    return codec != nullptr ? codec->valid(identity, tokens) : identity.empty();
}

PrefixHash128 stored_prefix_hash_at(const PrefixIdentityCodec* codec, StoredPrefix prefix,
                                    std::size_t count) {
    return codec != nullptr ? codec->hash_at(prefix, count)
                            : token_prefix_hash_at(prefix.tokens, count);
}

std::size_t stored_longest_matching_prefix(const PrefixIdentityCodec* codec, StoredPrefix left,
                                           StoredPrefix right, std::size_t limit) {
    if (codec != nullptr) { return codec->longest_matching_prefix(left, right, limit); }
    const std::size_t count = std::min({limit, left.tokens.size(), right.tokens.size()});
    const auto mismatch =
        std::mismatch(left.tokens.begin(), left.tokens.begin() + static_cast<std::ptrdiff_t>(count),
                      right.tokens.begin());
    return static_cast<std::size_t>(mismatch.first - left.tokens.begin());
}

bool query_matches(const PrefixQuery& query, StoredPrefix stored, std::size_t count) {
    if (count > query.tokens.size() || count > stored.tokens.size()) { return false; }
    if (!std::equal(query.tokens.begin(), query.tokens.begin() + static_cast<std::ptrdiff_t>(count),
                    stored.tokens.begin())) {
        return false;
    }
    return !query.identity_matches || query.identity_matches(stored.identity, count);
}

} // namespace ninfer::runtime::kv_tiers
