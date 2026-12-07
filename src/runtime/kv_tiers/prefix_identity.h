#pragma once

// Prefix identities of the host KV tiers. A tier entry is found by the 128-bit digest of the
// prefix it continues and is reused only after an exact comparison of that prefix's represented
// inputs: its token ids and, for a target that binds more inputs to a position (the Qwen3.6
// family's token types, MRoPE positions and Vision items), the target's identity, which the
// tiers store and compare only as an opaque packed image through the interfaces below. A target
// without such inputs passes none: its identity is its token ids, hashed by token_prefix_hash_at.

#include "runtime/kv_tiers/reuse_readiness.h"

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace ninfer::runtime::kv_tiers {

struct PrefixHash128 {
    std::uint64_t lo = 0;
    std::uint64_t hi = 0;

    [[nodiscard]] friend bool operator==(const PrefixHash128& a, const PrefixHash128& b) noexcept {
        return a.lo == b.lo && a.hi == b.hi;
    }

    [[nodiscard]] friend bool operator!=(const PrefixHash128& a, const PrefixHash128& b) noexcept {
        return !(a == b);
    }
};

// A stored prefix: token ids and the target's packed identity image (empty without one).
struct StoredPrefix {
    std::span<const TokenId> tokens;
    std::span<const std::byte> identity;
};

// The capture side of a target identity: a resident prefix's identity, which a tier copies into
// its entry as the packed image. pack writes exactly packed_bytes() bytes.
class PrefixIdentityImage {
public:
    [[nodiscard]] virtual std::size_t packed_bytes() const = 0;
    virtual void pack(void* dst) const                     = 0;

protected:
    PrefixIdentityImage()                                      = default;
    PrefixIdentityImage(const PrefixIdentityImage&)            = default;
    PrefixIdentityImage(PrefixIdentityImage&&)                 = default;
    PrefixIdentityImage& operator=(const PrefixIdentityImage&) = default;
    PrefixIdentityImage& operator=(PrefixIdentityImage&&)      = default;
    // Never owned or destroyed through this interface.
    ~PrefixIdentityImage() = default;
};

// The stored-entry side of a target identity, used by the disk tier to validate the images it
// reads back, to hash a stored prefix and to find the prefix two stored entries share. A target
// supplies one immutable codec that outlives every tier using it.
class PrefixIdentityCodec {
public:
    // Whether `identity` is a well-formed packed image of exactly `tokens` positions.
    [[nodiscard]] virtual bool valid(std::span<const std::byte> identity,
                                     std::size_t tokens) const noexcept = 0;
    // The target's prefix hash of the first `count` positions of `prefix`; equal to the hash
    // chain the target computes for a prompt with the same represented inputs.
    [[nodiscard]] virtual PrefixHash128 hash_at(StoredPrefix prefix, std::size_t count) const = 0;
    // The longest identical represented prefix of at most `limit` positions that the target can
    // resume from (for the Qwen3.6 family, one that does not divide a Vision item).
    [[nodiscard]] virtual std::size_t longest_matching_prefix(StoredPrefix left, StoredPrefix right,
                                                              std::size_t limit) const = 0;

protected:
    PrefixIdentityCodec()                                      = default;
    PrefixIdentityCodec(const PrefixIdentityCodec&)            = default;
    PrefixIdentityCodec& operator=(const PrefixIdentityCodec&) = default;
    ~PrefixIdentityCodec()                                     = default;
};

// One prompt's side of a tier lookup.
struct PrefixQuery {
    std::span<const TokenId> tokens;
    // The target's prefix hashes of the prompt: hash_chain[k] covers its first k positions.
    std::span<const PrefixHash128> hash_chain;
    ReuseBackendPolicy policy;
    // Exact comparison of the prompt's represented inputs beyond its token ids with a stored
    // packed identity over the first `count` positions; empty for a token-only identity. It
    // runs under the tier's index lock and must not call back into the tier.
    std::function<bool(std::span<const std::byte> identity, std::size_t count)> identity_matches;
};

// Token-only prefix hashes: chain[k] (and token_prefix_hash_at(tokens, k)) digests tokens[0, k).
[[nodiscard]] std::vector<PrefixHash128> token_prefix_hash_chain(std::span<const TokenId> tokens);
[[nodiscard]] PrefixHash128 token_prefix_hash_at(std::span<const TokenId> tokens,
                                                 std::size_t count);

// The stored-entry operations under `codec`, or under the token-only identity when it is null.
[[nodiscard]] bool stored_identity_valid(const PrefixIdentityCodec* codec,
                                         std::span<const std::byte> identity,
                                         std::size_t tokens) noexcept;
[[nodiscard]] PrefixHash128 stored_prefix_hash_at(const PrefixIdentityCodec* codec,
                                                  StoredPrefix prefix, std::size_t count);
[[nodiscard]] std::size_t stored_longest_matching_prefix(const PrefixIdentityCodec* codec,
                                                         StoredPrefix left, StoredPrefix right,
                                                         std::size_t limit);

// Whether the query's first `count` represented inputs equal the stored prefix's.
[[nodiscard]] bool query_matches(const PrefixQuery& query, StoredPrefix stored, std::size_t count);

} // namespace ninfer::runtime::kv_tiers
