#pragma once

// Compact host identity for the model inputs licensed by the resident KV/GDN state.

#include "runtime/kv_tiers/prefix_identity.h"
#include "runtime/kv_tiers/reuse_readiness.h"

#include <ninfer/targets/qwen3_6/prepared_prompt.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::targets::qwen3_6::detail {

using ::ninfer::runtime::kv_tiers::PrefixHash128;

// The resident represented inputs beyond token ids: token types, the three MRoPE position axes
// and the Vision items. The KV tiers store its packed image (pack/unpack) opaquely.
class ResidentPrefixIdentity final : public ::ninfer::runtime::kv_tiers::PrefixIdentityImage {
public:
    void reserve(std::size_t tokens);
    void clear() noexcept;
    void assign(const PreparedPromptData& prompt);
    void append_generated(std::size_t count, std::int32_t rope_delta);
    void truncate(std::size_t tokens);

    [[nodiscard]] std::size_t size() const noexcept { return token_types_.size(); }

    [[nodiscard]] bool matches(const PreparedPromptData& prompt, std::size_t count) const;

    [[nodiscard]] std::span<const std::uint8_t> token_types() const noexcept {
        return token_types_;
    }

    [[nodiscard]] std::span<const std::int32_t> positions(std::size_t axis) const {
        return positions_.at(axis);
    }

    [[nodiscard]] std::span<const VisionItem> vision_items() const noexcept {
        return vision_items_;
    }

    [[nodiscard]] std::size_t packed_bytes() const override;
    void pack(void* dst) const override;
    void unpack(const void* src, std::size_t bytes);

    void test_tamper_content_digest(std::size_t item, std::uint8_t byte);

private:
    std::vector<std::uint8_t> token_types_;
    std::array<std::vector<std::int32_t>, 3> positions_;
    std::vector<VisionItem> vision_items_;
};

[[nodiscard]] bool prefix_items_complete_at(const std::vector<VisionItem>& items,
                                            std::size_t tokens);

[[nodiscard]] bool prefix_matches(const PreparedPromptData& prompt,
                                  const std::vector<TokenId>& resident_tokens,
                                  const ResidentPrefixIdentity& resident_identity,
                                  std::size_t count);

// Longest identical represented input prefix, ending outside any Vision item.
[[nodiscard]] std::size_t longest_matching_prefix(std::span<const TokenId> left_tokens,
                                                  const ResidentPrefixIdentity& left,
                                                  std::span<const TokenId> right_tokens,
                                                  const ResidentPrefixIdentity& right,
                                                  std::size_t limit);

[[nodiscard]] std::vector<PrefixHash128> prefix_hash_chain(const PreparedPromptData& prompt);

// Whether the prompt's first `count` represented inputs beyond token ids equal those of a packed
// ResidentPrefixIdentity image, compared in place. A malformed image throws std::logic_error.
[[nodiscard]] bool packed_identity_matches(const PreparedPromptData& prompt,
                                           std::span<const std::byte> packed, std::size_t count);

// The KV tiers' lookup of `prompt`: its token ids, `hash_chain` (prefix_hash_chain(prompt)) and
// the in-place identity comparison. The query refers to both arguments, which outlive it.
[[nodiscard]] ::ninfer::runtime::kv_tiers::PrefixQuery
prefix_query(const PreparedPromptData& prompt, std::span<const PrefixHash128> hash_chain,
             const ::ninfer::runtime::kv_tiers::ReuseBackendPolicy& policy = {});

// The family's packed-identity codec for the disk tier (a static immutable object).
[[nodiscard]] const ::ninfer::runtime::kv_tiers::PrefixIdentityCodec&
prefix_identity_codec() noexcept;

[[nodiscard]] PrefixHash128 prefix_hash_at(std::span<const TokenId> tokens,
                                           const ResidentPrefixIdentity& identity,
                                           std::size_t count);

// prefix_hash_at values of one resident ledger/identity pair, kept so a capture does not rehash
// the whole context. at(k) == prefix_hash_at(tokens, identity, k); entries past the cached
// extent are derived from the resident inputs on demand, so appending to the ledger and
// identity needs no notice. The owner truncates to at most p before changing any token,
// identity entry, or Vision item at or after position p, and assigns a prompt's
// prefix_hash_chain together with that prompt.
class ResidentPrefixHashes {
public:
    void reserve(std::size_t tokens);

    void clear() noexcept { hashes_.clear(); }

    void assign(std::span<const PrefixHash128> chain);

    void truncate(std::size_t tokens) noexcept {
        if (tokens + 1 < hashes_.size()) { hashes_.resize(tokens + 1); }
    }

    [[nodiscard]] PrefixHash128 at(std::span<const TokenId> tokens,
                                   const ResidentPrefixIdentity& identity, std::size_t count);

private:
    std::vector<PrefixHash128> hashes_;
};

} // namespace ninfer::targets::qwen3_6::detail
